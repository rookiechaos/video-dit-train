"""Action guidance for full-sequence and history-prefilled velocity predictions."""

import math
from collections.abc import Callable
from functools import partial

import torch


DEFAULT_CFG_GUIDANCE_SCALE = 3.0


def validate_guidance_branches(dropout: float, scale: float, context: str) -> None:
    """Check only the action branches that cfg_velocity will execute."""
    if type(dropout) not in (float, int) or not 0 <= dropout <= 1:
        raise ValueError(f"{context} has an invalid effective action_dropout.")
    if scale != 0.0 and dropout == 1.0:
        raise ValueError(
            f"{context} needs a conditional branch, but action_dropout=1 dropped every action. "
            "Use CFG with guidance_scale=0 for unconditional inference."
        )
    if scale != 1.0 and dropout == 0.0:
        raise ValueError(
            f"{context} needs a null-action branch trained with action dropout (action_dropout > 0)."
        )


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


def cached_velocity(
    model: torch.nn.Module,
    context: torch.Tensor,
    actions: torch.Tensor,
    guidance_scale: float | None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Prefill each required action branch once per forecast window."""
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
