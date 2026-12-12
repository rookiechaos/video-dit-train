from collections.abc import Callable
from contextlib import nullcontext
from functools import partial

import torch

from src.guidance import cfg_velocity
from src.model import CausalVideoDiT, TemporalKVCache
from src.noise import euler_timesteps


Forecast = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _cached_velocity(model, context, actions, guidance_scale):
    context_frames = context.shape[2]
    future_actions = actions[:, context_frames:]

    def prefill(drop_actions: bool | None):
        mask = None
        if drop_actions is not None:
            mask = torch.full((actions.shape[0], 1, 1), drop_actions, dtype=torch.bool, device=actions.device)
        cache = model.prefill_history(context, actions[:, :context_frames], action_drop_mask=mask)
        return partial(model.forward_with_history_cache, future_actions=future_actions, cache=cache)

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


def _euler_denoise(future, velocity_at, grid, measure_phase):
    step_size = 1.0 / len(grid)
    # The flow points from clean latents to noise, so generation steps backward.
    with measure_phase("denoise"):
        for timestep in grid:
            future.sub_(velocity_at(timestep).float(), alpha=step_size)
    return future


def _forecast_future(predict, noise, grid, measure_phase):
    future = noise.clone()
    times = future.new_empty((future.shape[0], future.shape[2]))

    def velocity_at(timestep):
        times.fill_(timestep)
        return predict(future, times)

    return _euler_denoise(future, velocity_at, grid, measure_phase)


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
    grid = euler_timesteps(sampling_steps)
    context_frames = context.shape[2]

    with torch.amp.autocast(device_type=noise.device.type, dtype=dtype, enabled=dtype != torch.float32):
        if kv_cache:
            with measure_phase("prefill"):
                predict = _cached_velocity(model, context, actions, guidance_scale)
            return _forecast_future(predict, noise, grid, measure_phase)

        latent = torch.cat((context, noise), dim=2)
        times = latent.new_zeros((latent.shape[0], latent.shape[2]))
        future = latent[:, :, context_frames:]
        predict = model if guidance_scale is None else partial(cfg_velocity, model, scale=guidance_scale)

        def velocity_at(timestep):
            times[:, context_frames:] = timestep
            return predict(latent, times, actions)[:, :, context_frames:]

        return _euler_denoise(future, velocity_at, grid, measure_phase)


@torch.no_grad()
def forecast_cached_block(
    model: CausalVideoDiT,
    cache: TemporalKVCache,
    future_actions: torch.Tensor,
    noise: torch.Tensor,
    sampling_steps: int,
    dtype: torch.dtype,
    *,
    measure_phase=nullcontext,
) -> torch.Tensor:
    """Forecast a block with a clean prefix cache prefilled in the same precision."""
    grid = euler_timesteps(sampling_steps)
    predict = partial(model.forward_with_history_cache, future_actions=future_actions, cache=cache)
    with torch.amp.autocast(device_type=noise.device.type, dtype=dtype, enabled=dtype != torch.float32):
        return _forecast_future(predict, noise, grid, measure_phase)


def rollout_latents(
    forecast: Forecast,
    latents: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    first_block: torch.Tensor,
    context_frames: int,
    *,
    generated: bool,
) -> torch.Tensor:
    """Continue a sliding-window rollout, reusing its already forecast first block."""
    block_size = first_block.shape[2]
    blocks = [first_block]
    context = latents[:, :, :context_frames]
    if generated:
        context = torch.cat((context, first_block), dim=2)[:, :, -context_frames:]

    for start in range(block_size, noise.shape[2], block_size):
        context_end = start + context_frames
        block_noise = noise[:, :, start : start + block_size]
        window_actions = actions[:, start : context_end + block_noise.shape[2]]
        if not generated:
            context = latents[:, :, start:context_end]
        block = forecast(context, window_actions, block_noise)
        blocks.append(block)
        if generated:
            context = torch.cat((context, block), dim=2)[:, :, -context_frames:]

    return torch.cat(blocks, dim=2)


def rollout_growing_prefix(
    forecast: Forecast,
    latents: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    first_block: torch.Tensor,
    context_frames: int,
    *,
    generated: bool,
) -> torch.Tensor:
    """Reuse the first block and keep the full clean history at its original positions."""
    block_frames = first_block.shape[2]
    observed = latents[:, :, :context_frames]
    blocks = [first_block]
    for start in range(block_frames, noise.shape[2], block_frames):
        end = min(start + block_frames, noise.shape[2])
        history = torch.cat((observed, *blocks), dim=2) if generated else latents[:, :, :context_frames + start]
        blocks.append(forecast(history, actions[:, :context_frames + end], noise[:, :, start:end]))
    return torch.cat(blocks, dim=2)


def rollout_two_blocks(
    forecast: Forecast,
    latents: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    first_block: torch.Tensor,
    context_frames: int,
    *,
    generated: bool,
) -> torch.Tensor:
    """Forecast two blocks with the full clean history."""
    return rollout_growing_prefix(
        forecast, latents, actions, noise[:, :, :2 * first_block.shape[2]], first_block, context_frames,
        generated=generated,
    )


@torch.no_grad()
def rollout_cached_blocks(
    model: CausalVideoDiT,
    context: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    sampling_steps: int,
    dtype: torch.dtype,
    *,
    block_frames: int,
    action_drop_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forecast with a growing clean prefix that fits the model's frame capacity."""
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError("block_frames must be a positive integer.")
    if context.ndim != 5 or noise.ndim != 5 or context.shape[:2] != noise.shape[:2] or context.shape[3:] != noise.shape[3:]:
        raise ValueError("Context and noise must share batch and latent dimensions.")
    context_frames, future_frames = context.shape[2], noise.shape[2]
    total_frames = context_frames + future_frames
    if not context_frames or not future_frames or total_frames > model.cfg.num_frames:
        raise ValueError("Cached rollout needs nonempty context and future within the model's frame capacity.")
    if actions.shape != (context.shape[0], total_frames, model.cfg.action_dim):
        raise ValueError("Actions must cover every context and forecast frame.")

    grid = euler_timesteps(sampling_steps)
    blocks = []
    with torch.amp.autocast(device_type=noise.device.type, dtype=dtype, enabled=dtype != torch.float32):
        cache = model.prefill_history(context, actions[:, :context_frames], action_drop_mask=action_drop_mask)
        for start in range(context_frames, total_frames, block_frames):
            stop = min(start + block_frames, total_frames)
            future_actions = actions[:, start:stop]
            block_noise = noise[:, :, start - context_frames:stop - context_frames]
            predict = partial(model.forward_with_history_cache, future_actions=future_actions, cache=cache)
            block = _forecast_future(predict, block_noise, grid, nullcontext)
            blocks.append(block)
            if stop < total_frames:
                cache = model.append_history(block, future_actions, cache)
    return torch.cat(blocks, dim=2)
