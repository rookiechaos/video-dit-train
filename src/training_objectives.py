from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from src.data import simulate_blob


def temporal_delta_loss(
    xt: torch.Tensor,
    t: torch.Tensor,
    velocity: torch.Tensor,
    x0: torch.Tensor,
    frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average the supervised adjacent-frame loss within each clip, then across clips."""
    if xt.ndim != 5 or xt.shape != velocity.shape or xt.shape != x0.shape:
        raise ValueError("Noisy latents, velocities, and clean latents must share [B, C, T, H, W] shape.")
    if t.shape != (xt.shape[0], xt.shape[2]):
        raise ValueError("Timesteps must have shape [B, T].")
    if frame_mask is not None and (frame_mask.shape != t.shape or frame_mask.dtype != torch.bool):
        raise ValueError("The frame mask must have boolean shape [B, T].")

    clean_error = xt.float() - t[:, None, :, None, None].float() * velocity.float() - x0.float()
    delta_error = clean_error[:, :, 1:] - clean_error[:, :, :-1]
    if frame_mask is not None:
        valid_pairs = frame_mask[:, 1:] & frame_mask[:, :-1]
        delta_error = delta_error.masked_fill(~valid_pairs[:, None, :, None, None], 0.0)
    pair_losses = F.smooth_l1_loss(delta_error, torch.zeros_like(delta_error), reduction="none").mean(dim=(1, 3, 4))
    if frame_mask is None:
        clip_losses = pair_losses.sum(dim=1) / max(1, pair_losses.shape[1])
    else:
        clip_losses = pair_losses.sum(dim=1) / valid_pairs.sum(dim=1, dtype=pair_losses.dtype).clamp_min(1)
    return clip_losses.sum() / max(1, xt.shape[0])


@dataclass(frozen=True)
class CounterfactualPairLoss:
    flow: torch.Tensor
    effect: torch.Tensor


def _opposite_blob_actions(history: torch.Tensor, frames: int, generator: torch.Generator) -> torch.Tensor:
    batch, _, action_dim = history.shape
    magnitude = torch.rand((batch, 1), generator=generator, device="cpu", dtype=torch.float32) * 0.75 + 0.25
    if action_dim == 1:
        direction = 1 - 2 * torch.randint(2, (batch, 1), generator=generator, device="cpu")
    else:
        angle = torch.rand(batch, generator=generator, device="cpu", dtype=torch.float32) * math.tau
        direction = torch.stack((angle.cos(), angle.sin()), dim=-1)
    plan = history.new_zeros((batch, frames, action_dim))
    plan[:, :, :direction.shape[-1]] = (magnitude * direction).unsqueeze(1)
    return torch.cat((torch.cat((history, plan), dim=1), torch.cat((history, -plan), dim=1)), dim=0)


def counterfactual_pair_loss(
    model: torch.nn.Module,
    context: torch.Tensor,
    history_actions: torch.Tensor,
    noise: torch.Tensor,
    *,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> CounterfactualPairLoss:
    """Train paired blob futures from a shared recorded prefix and the same noise."""
    if context.ndim != 5 or noise.ndim != 5 or context.shape[:2] != noise.shape[:2] or context.shape[3:] != noise.shape[3:]:
        raise ValueError("Counterfactual context and noise must share batch and latent dimensions.")
    batch, channels, context_frames, height, width = context.shape
    prediction_frames = noise.shape[2]
    if not batch or not channels or not context_frames or not height or height != width or prediction_frames < 2:
        raise ValueError("Counterfactual pairs require a nonempty square blob history and at least two forecast frames.")
    if history_actions.ndim != 3 or history_actions.shape[:2] != (batch, context_frames) or not history_actions.shape[2]:
        raise ValueError("History actions must cover the recorded prefix.")
    if context.device != noise.device or generator.device.type != "cpu":
        raise ValueError("Context and noise must share a device and the counterfactual generator must be on CPU.")

    history = history_actions.detach().to(device="cpu", dtype=torch.float32)
    branch_actions = _opposite_blob_actions(history, prediction_frames, generator)
    # Synthetic clips start at the origin. Replaying their actions reconstructs the same branch state.
    future_targets = torch.stack([
        simulate_blob(actions, height, channels)[:, context_frames:] for actions in branch_actions
    ]).to(context.device)
    shared_latents = torch.cat((context.detach(), noise.detach()), dim=2)
    inputs = torch.cat((shared_latents, shared_latents), dim=0)
    times = torch.cat((
        inputs.new_zeros((2 * batch, context_frames)),
        inputs.new_ones((2 * batch, prediction_frames)),
    ), dim=1)
    keep_actions = torch.zeros((2 * batch, 1, 1), dtype=torch.bool, device=context.device)
    with torch.amp.autocast(context.device.type, dtype=dtype, enabled=dtype != torch.float32):
        velocity = model(inputs, times, branch_actions.to(context.device), action_drop_mask=keep_actions)
    velocity = velocity[:, :, context_frames:].float()

    shared_noise = torch.cat((noise.detach(), noise.detach()), dim=0).float()
    flow_loss = F.mse_loss(velocity, shared_noise - future_targets)
    first_velocity, second_velocity = velocity.chunk(2)
    first_target, second_target = future_targets.chunk(2)
    # The shared noise cancels from the velocity target difference.
    effect_loss = F.mse_loss(first_velocity - second_velocity, second_target - first_target)
    return CounterfactualPairLoss(flow_loss, effect_loss)
