from contextlib import nullcontext
from functools import partial

import torch

from src.guidance import cfg_velocity
from src.noise import euler_timesteps


def _cached_velocity(model, context, actions, guidance_scale):
    context_frames = context.shape[2]
    future_actions = actions[:, context_frames:]

    def prefill(drop_actions: bool | None):
        mask = None
        if drop_actions is not None:
            mask = torch.full((actions.shape[0], 1, 1), drop_actions, dtype=torch.bool, device=actions.device)
        cache = model.prefill_history(context, actions[:, :context_frames], action_drop_mask=mask)

        def predict(future, timesteps):
            return model.forward_with_history_cache(future, timesteps, future_actions, cache)

        return predict

    if guidance_scale is None:
        return prefill(None)
    if guidance_scale in (0.0, 1.0):
        return prefill(guidance_scale == 0.0)

    unconditional = prefill(True)
    conditional = prefill(False)

    def guided(future, timesteps):
        uncond = unconditional(future, timesteps).float()
        cond = conditional(future, timesteps).float()
        return uncond + guidance_scale * (cond - uncond)

    return guided


def forecast_latents(
    model: torch.nn.Module,
    context: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    sampling_steps: int,
    dtype: torch.dtype,
    *,
    guidance_scale: float | None = None,
    kv_cache: bool = False,
    measure_phase=nullcontext,
) -> torch.Tensor:
    """Forecast one Euler window from a fixed history and initial future noise."""
    step_size = 1.0 / sampling_steps
    grid = euler_timesteps(sampling_steps)
    context_frames = context.shape[2]

    with torch.amp.autocast(device_type=noise.device.type, dtype=dtype, enabled=dtype != torch.float32):
        if kv_cache:
            with measure_phase("prefill"):
                predict = _cached_velocity(model, context, actions, guidance_scale)
            future = noise.clone()
            times = future.new_empty((future.shape[0], future.shape[2]))
            with measure_phase("denoise"):
                for timestep in grid:
                    times.fill_(timestep)
                    future.sub_(predict(future, times).float(), alpha=step_size)
        else:
            latent = torch.cat((context, noise), dim=2)
            times = latent.new_zeros((latent.shape[0], latent.shape[2]))
            future = latent[:, :, context_frames:]
            predict = model if guidance_scale is None else partial(cfg_velocity, model, scale=guidance_scale)
            # The flow target points from clean latents to noise, so generation steps backward.
            with measure_phase("denoise"):
                for timestep in grid:
                    times[:, context_frames:] = timestep
                    velocity = predict(latent, times, actions)
                    future.sub_(velocity[:, :, context_frames:].float(), alpha=step_size)
    return future
