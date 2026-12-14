"""Network settings and PET updates from the single-slice FDG simulation."""
import math

import torch
from guided_diffusion.unet import UNetModel


MODEL = dict(image_size=192, in_channels=3, out_channels=3, model_channels=128,
             num_res_blocks=2, channel_mult=(1, 1, 2, 2, 4, 4), dropout=.1,
             attention_resolutions=(6, 12), num_head_channels=64,
             resblock_updown=True, use_scale_shift_norm=True)


def model_config(slices):
    return dict(MODEL, in_channels=slices, out_channels=slices)


def build_model(slices=3):
    return UNetModel(**model_config(slices))


class Velocity(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, times):
        return self.net(x,999*times)


@torch.no_grad()
def mlem(sino, initial, iterations, forward, back):
    """Original simulation DDIP MLEM arithmetic (including eps=1e-10)."""
    sensitivity = back(torch.ones_like(sino))
    if not torch.isfinite(sensitivity).all() or torch.any(sensitivity <= 0):
        raise ValueError('DDIP sensitivity must be finite and positive')
    image = initial.clamp_min(0)
    for _ in range(iterations):
        projected = forward(image).reshape_as(sino)
        ratio = sino/(projected+1e-10)
        image *= back(ratio)/sensitivity
    return image


@torch.no_grad()
def penalized_em(sino, prediction, iterations, forward, back, beta):
    """Same quadratic root and operation order as simulation DDIP.

    Keep the reference float32 arithmetic for comparison. A cancellation-safe
    reformulation is intentionally not substituted silently.
    """
    if not math.isfinite(beta) or beta <= 0 or iterations < 1:
        raise ValueError('Need beta>0 and at least one EM iteration')
    sensitivity = back(torch.ones_like(sino))
    anchor = prediction.clamp_min(0)
    image = anchor
    for _ in range(iterations):
        image = mlem(sino, image, 1, forward, back)
        first = anchor-sensitivity/beta
        second = (anchor-sensitivity/beta).pow(2)+4*image*sensitivity/beta
        image = (first+second.sqrt())/2
    if not torch.isfinite(image).all():
        raise RuntimeError('Nonfinite penalized-EM target')
    return image


K, N = 50, 10


def sample_beta(flow, projector, measured, beta, seed, *, n_iter=N, steps=K):
    torch.manual_seed(seed)
    initial = torch.randn((1,3,128,128),device='cuda')[:,1:2].contiguous()
    def update(v):
        return penalized_em(measured,v.reshape(1,1,128,1,128),n_iter,projector.forward,
                            projector.back,beta).reshape_as(v)
    return flow.sample_flowrecon(steps=steps,data_shape=initial.shape[1:],noise=initial,
                                 pem_fn=update,use_ema=False)[0].cpu().numpy()
