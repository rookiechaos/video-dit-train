from collections.abc import Callable, Sequence

import torch

from src.data import simulate_blob


COUNTERFACTUAL_METRICS = ("direction_accuracy", "amplitude_mae", "zero_action_drift", "latent_mse")


def _blob_centroids(latents: torch.Tensor) -> torch.Tensor:
    """Read blob motion from the nonnegative, channel-averaged latent heatmap."""
    weights = latents.float().mean(dim=1).clamp_min(0)
    size = weights.shape[-1]
    grid = torch.linspace(-1, 1, size, dtype=weights.dtype, device=weights.device)
    mass = weights.sum(dim=(-2, -1)).clamp_min(torch.finfo(weights.dtype).eps)
    x = (weights.sum(dim=-2) * grid).sum(dim=-1) / mass
    y = (weights.sum(dim=-1) * grid).sum(dim=-1) / mass
    return torch.stack((x, y), dim=-1)


def counterfactual_action_metrics(
    forecast: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    context: torch.Tensor,
    history_actions: torch.Tensor,
    noise: torch.Tensor,
    case_indices: Sequence[int],
) -> torch.Tensor:
    """Return paired motion and per-branch fidelity metrics for each synthetic case."""
    batch, channels, context_length, spatial_size, _ = context.shape
    prediction_length = noise.shape[2]
    action_dim = history_actions.shape[-1]
    axes = torch.tensor([index % min(action_dim, 2) for index in case_indices])
    examples = torch.arange(batch)
    # Use the same historical actions and starting state for all three branches.
    plan = history_actions.new_zeros((batch, prediction_length, action_dim))
    predicted_centers, target_centers, latent_errors = [], [], []
    for direction in (1.0, -1.0, 0.0):
        plan[examples, :, axes] = direction
        actions = torch.cat((history_actions, plan), dim=1)
        targets = torch.stack([
            simulate_blob(sequence, spatial_size, channels)[:, context_length:]
            for sequence in actions
        ]).to(context.device)
        predicted = forecast(context, actions.to(context.device), noise)
        predicted_centers.append(_blob_centroids(predicted))
        target_centers.append(_blob_centroids(targets))
        # The first forecast frame is rendered before any branching action.
        latent_errors.append((predicted[:, :, 1:] - targets[:, :, 1:]).square().mean(dim=(1, 2, 3, 4)))

    positive, negative, neutral = predicted_centers
    # Subtract any branch-dependent jump in the shared, pre-action frame.
    predicted_separation = positive - negative
    predicted_displacement = predicted_separation[:, -1] - predicted_separation[:, 0]
    target_separation = target_centers[0] - target_centers[1]
    target_displacement = target_separation[:, -1] - target_separation[:, 0]
    direction_correct = (predicted_displacement * target_displacement).sum(dim=-1) > 0
    amplitude_error = (predicted_displacement.norm(dim=-1) - target_displacement.norm(dim=-1)).abs()
    zero_drift = (neutral[:, 1:] - neutral[:, :1]).norm(dim=-1).mean(dim=-1)
    return torch.stack((direction_correct.float(), amplitude_error, zero_drift, torch.stack(latent_errors).mean(0)), dim=-1)
