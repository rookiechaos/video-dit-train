import math

import torch


DEFAULT_CFG_GUIDANCE_SCALE = 3.0


def validate_guidance_scale(value, name: str) -> float:
    """Return a finite, nonnegative scale from a numeric config value."""
    message = f"{name} must be a finite nonnegative number."
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)
    try:
        scale = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(message)
    return scale


def cfg_velocity(
    model: torch.nn.Module,
    latent: torch.Tensor,
    timesteps: torch.Tensor,
    actions: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Predict the guided velocity while holding the latent and timesteps fixed."""
    keep_actions = torch.zeros((actions.shape[0], 1, 1), device=actions.device, dtype=torch.bool)
    if scale == 1.0:
        return model(latent, timesteps, actions, action_drop_mask=keep_actions).float()

    uncond = model(latent, timesteps, actions, action_drop_mask=~keep_actions).float()
    if scale == 0.0:
        return uncond

    cond = model(latent, timesteps, actions, action_drop_mask=keep_actions).float()
    return uncond + scale * (cond - uncond)
