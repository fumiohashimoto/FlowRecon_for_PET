import parallelproj
import array_api_compat.torch as torch
from array_api_compat import device

dev = "cuda" if parallelproj.cuda_present else "cpu"

# Siemens Biograph mMR
radius = 330.0
num_sides = 56
num_lor_endpoints_per_side = 8
lor_spacing = 4.0
ring_positions = torch.zeros(1)
radial_trim = 160
max_ring_difference = 0
img_shape = (128, 1, 128)
voxel_size = (2.0863, 2.0312, 2.0863)


class LinearSingleChannelOperator(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, operator: parallelproj.LinearOperator
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.operator = operator

        batch_size = x.shape[0]
        y = torch.zeros(
            (batch_size,) + operator.out_shape, dtype=x.dtype, device=device(x)
        )

        for i in range(batch_size):
            y[i, ...] = operator(x[i, 0, ...].detach())

        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        if grad_output is None:
            return None, None
        else:
            operator = ctx.operator

            batch_size = grad_output.shape[0]
            x = torch.zeros(
                (batch_size, 1) + operator.in_shape,
                dtype=grad_output.dtype,
                device=device(grad_output),
            )

            for i in range(batch_size):
                x[i, 0, ...] = operator.adjoint(grad_output[i, ...].detach())

            return x, None


class AdjointLinearSingleChannelOperator(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, operator: parallelproj.LinearOperator
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.operator = operator

        batch_size = x.shape[0]
        y = torch.zeros(
            (batch_size, 1) + operator.in_shape, dtype=x.dtype, device=device(x)
        )

        for i in range(batch_size):
            y[i, 0, ...] = operator.adjoint(x[i, ...].detach())

        return y

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None
        else:
            operator = ctx.operator

            batch_size = grad_output.shape[0]
            x = torch.zeros(
                (batch_size,) + operator.out_shape,
                dtype=grad_output.dtype,
                device=device(grad_output),
            )

            for i in range(batch_size):
                x[i, ...] = operator(grad_output[i, 0, ...].detach())

            return x, None


def create_projector():
    scanner = parallelproj.RegularPolygonPETScannerGeometry(
        torch, dev, radius=radius, num_sides=num_sides,
        num_lor_endpoints_per_side=num_lor_endpoints_per_side,
        lor_spacing=lor_spacing, ring_positions=ring_positions, symmetry_axis=1
    )
    lor_desc = parallelproj.RegularPolygonPETLORDescriptor(
        scanner, radial_trim=radial_trim, max_ring_difference=max_ring_difference,
        sinogram_order=parallelproj.SinogramSpatialAxisOrder.RVP
    )
    return parallelproj.RegularPolygonPETProjector(
        lor_desc, img_shape=img_shape, voxel_size=voxel_size
    )


class PETProjector:
    def __init__(self, device):
        if str(dev) != str(device):
            raise RuntimeError(f'PET projector selects {dev}, requested {device}')
        self.projector = create_projector()
        self.forward_layer = LinearSingleChannelOperator.apply
        self.back_layer = AdjointLinearSingleChannelOperator.apply
        if tuple(self.projector.in_shape) != img_shape or tuple(self.projector.out_shape) != (129, 224, 1):
            raise ValueError('Unexpected PET projector geometry')

    def forward(self, image):
        return self.forward_layer(image, self.projector)

    def back(self, sino):
        return self.back_layer(sino, self.projector)


class AttenuatedProjection:
    def __init__(self, base, factors):
        if factors.shape not in ((1, 129, 224, 1), (3, 129, 224, 1)):
            raise ValueError('Invalid attenuation shape')
        self.base = base
        self.factors = factors

    def forward(self, x):
        return self.base.forward(x).reshape_as(self.factors) * self.factors

    def back(self, y):
        return self.base.back(y.reshape_as(self.factors) * self.factors)

    @torch.no_grad()
    def verify(self):
        device = self.factors.device
        gen = torch.Generator(device=device).manual_seed(234)
        x = torch.rand((len(self.factors), 1, 128, 1, 128), device=device, generator=gen)
        y = torch.rand(self.factors.shape, device=device, generator=gen)
        lhs = (self.forward(x).double() * y.double()).sum().item()
        rhs = (x.double() * self.back(y).double()).sum().item()
        err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
        sensitivity = self.back(torch.ones_like(y))
        if err > 5e-5 or not torch.isfinite(sensitivity).all() or torch.any(sensitivity <= 0):
            raise ValueError('Attenuated projector verification failed')
        return dict(adjoint_relative_error=err, sensitivity_min=float(sensitivity.min()),
                    sensitivity_max=float(sensitivity.max()), forward='a*A(x)', back='A^T(a*y)',
                    sensitivity='A^T(a)', extra_psf=False)
