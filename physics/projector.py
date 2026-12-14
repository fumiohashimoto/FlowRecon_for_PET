from pathlib import Path

import parallelproj
import array_api_compat.torch as torch
from array_api_compat import device

if parallelproj.cuda_present:
    dev = "cuda"
else:
    dev = "cpu"

#Siemens Biograph mMR
radius = 330.0  # mm
num_sides = 56  # Crystal block
num_lor_endpoints_per_side = 8
lor_spacing = 4.0  # mm crystal size
num_rings = 1  # z-rig size # 64
ring_spacing = 4.03  # mm
fov_xy = 595.0  # mm
fov_z = 2.  # mm # 258.0

radial_trim=160
max_ring_difference=0

img_shape=(128, 1, 128)
voxel_size=(2.0863, 2.0312, 2.0863)


# ring_positions = torch.linspace(-fov_z/2, fov_z/2, num_rings) # For 3D
ring_positions = torch.zeros(1) # For 2D

class LinearSingleChannelOperator(torch.autograd.Function):
    """
    Function representing a linear operator acting on a mini batch of single channel images
    """

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, operator: parallelproj.LinearOperator
    ) -> torch.Tensor:
        """forward pass of the linear operator

        Parameters
        ----------
        ctx : context object
            that can be used to store information for the backward pass
        x : torch.Tensor
            mini batch of 3D images with dimension (batch_size, 1, num_voxels_x, num_voxels_y, num_voxels_z)
        operator : parallelproj.LinearOperator
            linear operator that can act on a single 3D image

        Returns
        -------
        torch.Tensor
            mini batch of 3D images with dimension (batch_size, opertor.out_shape)
        """

        # https://pytorch.org/docs/stable/notes/extending.html#how-to-use
        ctx.set_materialize_grads(False)
        ctx.operator = operator

        batch_size = x.shape[0]
        y = torch.zeros(
            (batch_size,) + operator.out_shape, dtype=x.dtype, device=device(x)
        )

        # loop over all samples in the batch and apply linear operator
        # to the first channel
        for i in range(batch_size):
            y[i, ...] = operator(x[i, 0, ...].detach())

        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        """backward pass of the forward pass

        Parameters
        ----------
        ctx : context object
            that can be used to obtain information from the forward pass
        grad_output : torch.Tensor
            mini batch of dimension (batch_size, operator.out_shape)

        Returns
        -------
        torch.Tensor, None
            mini batch of 3D images with dimension (batch_size, 1, opertor.in_shape)
        """

        # For details on how to implement the backward pass, see
        # https://pytorch.org/docs/stable/notes/extending.html#how-to-use

        # since forward takes two input arguments (x, operator)
        # we have to return two arguments (the latter is None)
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

            # loop over all samples in the batch and apply linear operator
            # to the first channel
            for i in range(batch_size):
                x[i, 0, ...] = operator.adjoint(grad_output[i, ...].detach())

            return x, None
        

class AdjointLinearSingleChannelOperator(torch.autograd.Function):
    """
    Function representing the adjoint of a linear operator acting on a mini batch of single channel images
    """

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, operator: parallelproj.LinearOperator
    ) -> torch.Tensor:
        """forward pass of the adjoint of the linear operator

        Parameters
        ----------
        ctx : context object
            that can be used to store information for the backward pass
        x : torch.Tensor
            mini batch of 3D images with dimension (batch_size, 1, operator.out_shape)
        operator : parallelproj.LinearOperator
            linear operator that can act on a single 3D image

        Returns
        -------
        torch.Tensor
            mini batch of 3D images with dimension (batch_size, 1, opertor.in_shape)
        """

        ctx.set_materialize_grads(False)
        ctx.operator = operator

        batch_size = x.shape[0]
        y = torch.zeros(
            (batch_size, 1) + operator.in_shape, dtype=x.dtype, device=device(x)
        )

        # loop over all samples in the batch and apply linear operator
        # to the first channel
        for i in range(batch_size):
            y[i, 0, ...] = operator.adjoint(x[i, ...].detach())

        return y

    @staticmethod
    def backward(ctx, grad_output):
        """backward pass of the forward pass

        Parameters
        ----------
        ctx : context object
            that can be used to obtain information from the forward pass
        grad_output : torch.Tensor
            mini batch of dimension (batch_size, 1, operator.in_shape)

        Returns
        -------
        torch.Tensor, None
            mini batch of 3D images with dimension (batch_size, 1, opertor.out_shape)
        """

        # For details on how to implement the backward pass, see
        # https://pytorch.org/docs/stable/notes/extending.html#how-to-use

        # since forward takes two input arguments (x, operator)
        # we have to return two arguments (the latter is None)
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

            # loop over all samples in the batch and apply linear operator
            # to the first channel
            for i in range(batch_size):
                x[i, ...] = operator(grad_output[i, 0, ...].detach())

            return x, None

def create_projector():
    scanner = parallelproj.RegularPolygonPETScannerGeometry(torch, dev, radius=radius, num_sides=num_sides, num_lor_endpoints_per_side=num_lor_endpoints_per_side, lor_spacing=lor_spacing, ring_positions=ring_positions, symmetry_axis=1)
    lor_desc = parallelproj.RegularPolygonPETLORDescriptor(scanner, radial_trim=radial_trim, max_ring_difference=max_ring_difference, sinogram_order=parallelproj.SinogramSpatialAxisOrder.RVP,)
    proj = parallelproj.RegularPolygonPETProjector(lor_desc, img_shape=img_shape, voxel_size=voxel_size)
    return proj
    
def create_fwd_proj_layer():
    fwd_op_layer = LinearSingleChannelOperator.apply
    return fwd_op_layer

def create_back_proj_layer():
    adjoint_op_layer = AdjointLinearSingleChannelOperator.apply
    return adjoint_op_layer


class DDIPProjector:
    """Direct calls to the DDIP forward/back projection autograd layers.

    Network (1,3,128,128) -> DDIP image (3,1,128,1,128).
    Layer output (3,129,224,1) -> DDIP EM view (3,1,129,1,224).
    Singleton dimensions move by view only, exactly as in the original solver.
    """
    def __init__(self, device):
        from physics import projector as module
        if str(module.dev) != str(device):
            raise RuntimeError(f'DDIP projector selects {module.dev}, requested {device}')
        self.module = module
        self.projector = module.create_projector()
        self.forward_layer = module.create_fwd_proj_layer()
        self.back_layer = module.create_back_proj_layer()
        if tuple(self.projector.in_shape) != (128, 1, 128) or tuple(self.projector.out_shape) != (129, 224, 1):
            raise ValueError('Unexpected DDIP projector geometry')

    def forward(self, image):
        return self.forward_layer(image, self.projector)

    def back(self, sino):
        return self.back_layer(sino, self.projector)

    def metadata(self):
        m = self.module
        return dict(source=str(Path(m.__file__).resolve()),
                    image_shape=list(self.projector.in_shape),
                    sinogram_shape=list(self.projector.out_shape),
                    voxel_size=list(m.voxel_size), radius=m.radius,
                    num_sides=m.num_sides, num_lor_endpoints_per_side=m.num_lor_endpoints_per_side,
                    lor_spacing=m.lor_spacing, radial_trim=m.radial_trim,
                    sinogram_order='RVP', symmetry_axis=1, num_rings=1,
                    extra_psf=False, attenuation=False, random_scatter=False)


class AttenuatedProjection:
    def __init__(self,base,factors):
        if factors.shape not in ((1,129,224,1),(3,129,224,1)):
            raise ValueError('Invalid attenuation shape')
        self.base=base;self.factors=factors

    def forward(self,x):
        return self.base.forward(x).reshape_as(self.factors)*self.factors

    def back(self,y):
        # Accept both historical singleton layouts without broadcasting across slices.
        return self.base.back(y.reshape_as(self.factors)*self.factors)

    @torch.no_grad()
    def verify(self):
        device=self.factors.device
        gen=torch.Generator(device=device).manual_seed(234)
        x=torch.rand((len(self.factors),1,128,1,128),device=device,generator=gen)
        y=torch.rand(self.factors.shape,device=device,generator=gen)
        lhs=(self.forward(x).double()*y.double()).sum().item()
        rhs=(x.double()*self.back(y).double()).sum().item()
        err=abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-30)
        sensitivity=self.back(torch.ones_like(y))
        if err>5e-5 or not torch.isfinite(sensitivity).all() or torch.any(sensitivity<=0):
            raise ValueError('Attenuated projector verification failed')
        return dict(adjoint_relative_error=err,sensitivity_min=float(sensitivity.min()),
                    sensitivity_max=float(sensitivity.max()),forward='a*A(x)',back='A^T(a*y)',
                    sensitivity='A^T(a)',extra_psf=False)
