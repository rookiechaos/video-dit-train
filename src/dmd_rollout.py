import torch

from src.models.dit import CausalVideoDiT
from src.noise import euler_timesteps


def generate_dmd_rollout(
    model: CausalVideoDiT,
    context: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    *,
    block_frames: int,
    sampling_steps: int,
    dtype: torch.dtype,
    gradient_steps: tuple[int, int],
) -> torch.Tensor:
    """Generate two autoregressive blocks with one differentiable Euler step in each."""
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError("block_frames must be a positive integer.")
    if context.ndim != 5 or noise.ndim != 5 or context.shape[:2] != noise.shape[:2] or context.shape[3:] != noise.shape[3:]:
        raise ValueError("Context and noise must share batch and latent dimensions.")
    context_frames = context.shape[2]
    total_frames = context_frames + 2 * block_frames
    if noise.shape[2] != 2 * block_frames or context_frames < 1 or total_frames > model.cfg.num_frames:
        raise ValueError("DMD needs a nonempty context and noise for exactly two in-capacity forecast blocks.")
    if actions.shape != (context.shape[0], total_frames, model.cfg.action_dim):
        raise ValueError("Actions must cover the full context and both forecast blocks.")
    if context.device != noise.device or actions.device != noise.device:
        raise ValueError("Context, actions, and noise must be on the same device.")

    grid = euler_timesteps(sampling_steps)
    if len(gradient_steps) != 2 or any(type(index) is not int or not 0 <= index < len(grid) for index in gradient_steps):
        raise ValueError("Choose one zero-based gradient step per forecast block.")

    # The generator uses the same conditional branch throughout the deployment rollout.
    drop_mask = torch.zeros((context.shape[0], 1, 1), dtype=torch.bool, device=noise.device)
    step_size = 1.0 / len(grid)
    blocks = []
    # No-grad forwards must not populate a shared cache of detached autocast weights.
    with torch.amp.autocast(noise.device.type, dtype=dtype, enabled=dtype != torch.float32, cache_enabled=False):
        cache = model.prefill_history(context, actions[:, :context_frames], action_drop_mask=drop_mask)
        for block_index, gradient_step in enumerate(gradient_steps):
            start = block_index * block_frames
            end = start + block_frames
            block_actions = actions[:, context_frames + start:context_frames + end]
            future = noise[:, :, start:end].detach()
            for step, timestep in enumerate(grid):
                times = future.new_full((future.shape[0], block_frames), timestep)
                with torch.set_grad_enabled(torch.is_grad_enabled() and step == gradient_step):
                    velocity = model(future, times, block_actions, history_cache=cache)
                # Keep the identity gradient through subsequent Euler updates.
                future = torch.sub(future, velocity.float(), alpha=step_size).to(noise.dtype)
            blocks.append(future)
            if block_index == 0:
                cache = model.append_history(future.detach(), block_actions, cache)
    return torch.cat(blocks, dim=2)
