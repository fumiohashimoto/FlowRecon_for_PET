"""Inference subset of the RectifiedFlow implementation used in the PET simulation."""
from __future__ import annotations

import torch
from torch import Tensor, stack
from torch.nn import Module
from einops import rearrange, repeat


def exists(v):
    return v is not None


def default(v, d):
    return v if exists(v) else d


def identity(t):
    return t


def append_dims(t, ndims):
    shape = t.shape
    return t.reshape(*shape, *((1,) * ndims))


class RectifiedFlow(Module):
    """Fixed velocity prediction and identity PET scaling for flowrecon."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.predict = 'flow'
        self.time_cond_kwarg = 'times'
        self.data_shape = None
        self.data_normalize_fn = self.data_unnormalize_fn = identity
        self.mean_variance_net = self.use_consistency = False
        self.clip_during_sampling = self.clip_flow_during_sampling = False
        self.noise_schedule = identity
        self.eps = 5e-3

    @property
    def device(self):
        return next(self.model.parameters()).device


    def predict_flow(self, model: Module, noised, *, times, **model_kwargs):
        """
        returns the model output as well as the derived flow, depending on the `predict` objective
        """

        batch = noised.shape[0]

        # prepare maybe time conditioning for model

        time_kwarg = self.time_cond_kwarg

        if exists(time_kwarg):
            times = rearrange(times, '... -> (...)')

            if times.numel() == 1:
                times = repeat(times, '1 -> b', b = batch)

            model_kwargs.update(**{time_kwarg: times})

        # output = self.model(noised, **model_kwargs)
        output = model(noised, **model_kwargs)

        # depending on objective, derive flow

        if self.predict == 'flow':
            flow = output

        elif self.predict == 'noise':
            assert not self.mean_variance_net, f'cannot be probabilistic'

            noise = output
            padded_times = append_dims(times, noised.ndim - 1)

            flow = (noised - noise) / padded_times.clamp_min(self.eps)

        elif self.predict == 'clean':

            clean = output

            padded_times = append_dims(times, noised.ndim - 1)
            scale = 1. / (1. - padded_times).clamp_min(self.eps)

            if self.mean_variance_net:
                mean, std = clean
                new_mean = (mean - noised) * scale
                new_std = std * scale
                flow = stack((new_mean, new_std))
            else:
                flow = (clean - noised) * scale
        else:
            raise ValueError(f'unknown objective {self.predict}')

        return output, flow


    @torch.no_grad()
    def sample_flowrecon(
        self,
        batch_size: int = 1,
        steps: int = 16,
        data_shape = None,
        noise = None,
        pem_fn = None,          # grad tensor: shape == x
        beta_schedule = False,
        use_ema: bool = False,
        apply_noise_schedule: bool = False,
        eps: float = 1e-8,
        return_trajectory: bool = False,
        temperature: float = 1.0,
        show_progress: bool = False,
        progress_desc: str | None = None,
        **model_kwargs
    ):
        assert pem_fn is not None, "pem_fn(x) must be provided (returns grad tensor)."
        if steps < 1:
            raise ValueError("steps must be >= 1.")

        # which model to use
        use_ema = default(use_ema, self.use_consistency)
        model = self.ema_model if use_ema else self.model

        was_training = self.training
        self.eval()

        data_shape = default(data_shape, self.data_shape)
        assert exists(data_shape), "pass data_shape or train once so self.data_shape is set."

        # clipping (consistent with your sample/sample_discrete)
        maybe_clip = (lambda t: t.clamp_(*self.clip_values)) if self.clip_during_sampling else identity
        maybe_clip_flow = (lambda t: t.clamp_(*self.clip_flow_values)) if self.clip_flow_during_sampling else identity

        # init
        x = default(noise, torch.randn((batch_size, *data_shape), device=self.device))
        if beta_schedule:
            times = torch.linspace(1e-3, 1., steps + 1, device=self.device)
        else:
            times = torch.linspace(0., 1., steps + 1, device=self.device)

        traj = [x.clone()] if return_trajectory else None

        # helper: reshape (B,) -> (B,1,1,1,...)
        def _batch_reshape(v, ref):
            shape = (v.shape[0],) + (1,) * (ref.ndim - 1)
            return v.view(*shape)

        def eval_flow(x_in, t_in):
            x_in = maybe_clip(x_in)

            t_model = self.noise_schedule(t_in) if apply_noise_schedule else t_in
            _, out = self.predict_flow(model, x_in, times=t_model, **model_kwargs)

            flow = out
            if self.mean_variance_net:
                mean, std = out
                flow = torch.normal(mean, std * temperature)

            return maybe_clip_flow(flow)

        step_iter = range(steps)
        if show_progress:
            from tqdm.auto import tqdm

            step_iter = tqdm(
                step_iter,
                total = steps,
                desc = default(progress_desc, 'flowrecon steps'),
                unit = 'step'
            )

        for i in step_iter:
            t = times[i]
            t_next = times[i + 1]

            # 1) velocity field v(x,t)
            v = eval_flow(x, t)

            # 2) Tweedie-style decomposition for stochastic mixing
            noise_hat = x - t * v
            data_hat = x + (1.0 - t) * v

            # 3) penalized EM reconstruction in data space, then map back
            data_hat_data = self.data_unnormalize_fn(data_hat)
            data_tilde_data = pem_fn(data_hat_data)
            if not isinstance(data_tilde_data, Tensor):
                raise TypeError("pem_fn must return a torch.Tensor")
            data_tilde = self.data_normalize_fn(data_tilde_data)

            # 4) time progression with fresh Gaussian noise
            stochastic_mixing = False
            if stochastic_mixing:
                z0 =  t_next.sqrt() * torch.randn_like(x) + (1.0 - t_next).sqrt() * noise_hat
                x = z0.lerp(data_tilde, t_next)
            else:
                z0 = torch.randn_like(x)
                x = z0.lerp(data_tilde, t_next)

            if return_trajectory:
                traj.append(x.clone())

        self.train(was_training)

        x = self.data_unnormalize_fn(x)
        if return_trajectory:
            traj = torch.stack([self.data_unnormalize_fn(xx) for xx in traj], dim=0)
            return x, traj
        return x
