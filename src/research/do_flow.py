import math

import torch

from src.guidance import validate_guidance_scale
from src.noise import euler_timesteps


def orthogonal_guidance(signal: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Project each example away from its numerically independent confounder directions."""
    projected = signal.float().flatten(1)
    rank = torch.zeros(signal.shape[0], device=signal.device, dtype=torch.int64)
    basis = []
    for offset in offsets:
        vector = offset.float().flatten(1)
        cutoff = vector.norm(dim=1, keepdim=True) * 1e-5 + 1e-8
        for _ in range(2):
            for direction in basis:
                vector = vector - (vector * direction).sum(dim=1, keepdim=True) * direction
        norm = vector.norm(dim=1, keepdim=True)
        independent = norm > cutoff
        rank += independent.squeeze(1)
        direction = torch.where(independent, vector / norm.clamp_min(1e-8), 0.0)
        basis.append(direction)
        projected = projected - (projected * direction).sum(dim=1, keepdim=True) * direction
    return projected.reshape_as(signal), rank


def _velocity_branches(model, latent, times, actions, drop_actions, history: int) -> torch.Tensor:
    branches, batch = actions.shape[:2]
    mask = drop_actions.repeat_interleave(batch).view(-1, 1, 1)
    values = model(
        latent.repeat(branches, 1, 1, 1, 1), times.repeat(branches, 1),
        actions.flatten(0, 1), action_drop_mask=mask,
    )[:, :, history:]
    return values.unflatten(0, (branches, batch)).float()


def _mixture_weights(prior: torch.Tensor, likelihood: torch.Tensor | None, batch: int) -> torch.Tensor:
    if likelihood is None:
        return prior.expand(batch, -1)
    return (prior.log() + likelihood.float()).softmax(dim=-1)


@torch.inference_mode()
def forecast_do_flow(
    model: torch.nn.Module,
    context: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    confounder_actions: torch.Tensor,
    joint_actions: torch.Tensor,
    prior_weights: torch.Tensor,
    *,
    sampling_steps: int = 8,
    guidance_scale: float = 3.0,
    intervention_min_time: float = 0.75,
    max_extra_eval_fraction: float = 0.25,
    log_likelihoods: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Sample one window with budgeted high-noise mixtures and orthogonal guidance."""
    scale = validate_guidance_scale(guidance_scale, "guidance_scale")
    grid = euler_timesteps(sampling_steps)
    if model.training or not 0 <= intervention_min_time <= 1:
        raise ValueError("Do-Flow requires evaluation mode and an intervention threshold in [0, 1].")
    budget = validate_guidance_scale(max_extra_eval_fraction, "max_extra_eval_fraction")
    if context.ndim != 5 or noise.ndim != 5 or context.shape[:2] != noise.shape[:2] or context.shape[3:] != noise.shape[3:]:
        raise ValueError("Context and noise must be compatible [B,C,T,H,W] tensors.")
    if actions.ndim != 3 or actions.shape[:2] != (noise.shape[0], context.shape[2] + noise.shape[2]):
        raise ValueError("Actions must cover the context and future frames.")
    if confounder_actions.ndim != 4 or confounder_actions.shape[1:] != actions.shape or joint_actions.shape != confounder_actions.shape:
        raise ValueError("Confounder and joint actions must have matching [K,B,T,A] shapes.")
    parameter = next(model.parameters(), None)
    if parameter is not None:
        context, actions, noise, confounder_actions, joint_actions = (
            tensor.to(parameter) for tensor in (context, actions, noise, confounder_actions, joint_actions)
        )
    if not all(noise.shape) or any(not torch.isfinite(tensor).all() for tensor in (context, actions, noise, confounder_actions, joint_actions)):
        raise ValueError("Forecast inputs must be finite and the future noise must have a nonempty shape.")
    count = confounder_actions.shape[0]
    prior = prior_weights.to(device=noise.device, dtype=torch.float32)
    if (count < 1 or prior.shape != (count,) or not torch.isfinite(prior).all() or
            (prior < 0).any() or not torch.isfinite(prior.sum()) or prior.sum() <= 0):
        raise ValueError("Supply one nonnegative prior per confounder, with positive finite total mass.")
    prior = prior / prior.sum()
    if log_likelihoods is not None:
        log_likelihoods = log_likelihoods.to(device=noise.device, dtype=torch.float32)
        if log_likelihoods.shape != (sampling_steps, noise.shape[0], count) or not torch.isfinite(log_likelihoods).all():
            raise ValueError("Log likelihoods must be finite with shape [sampling_steps,B,K].")

    history = context.shape[2]
    latent = torch.cat((context, noise), dim=2)
    times = latent.new_zeros((latent.shape[0], latent.shape[2]))
    future = latent[:, :, history:]
    branch_count = 1 if scale in (0.0, 1.0) else 2
    baseline = sampling_steps * branch_count
    extra_cost = 2 * count + 1 - branch_count
    extra_budget = math.floor(min(budget, extra_cost) * baseline + 1e-9)
    standard_actions = actions.unsqueeze(0).expand(branch_count, -1, -1, -1)
    standard_mask = torch.tensor([True, False] if branch_count == 2 else [scale == 0.0], device=actions.device)
    intervention_actions = torch.cat((actions.unsqueeze(0), confounder_actions, joint_actions))
    intervention_mask = torch.zeros(2 * count + 1, dtype=torch.bool, device=actions.device)
    intervention_mask[0] = True

    equivalent_evaluations = baseline
    interventions = []
    for index, time in enumerate(grid):
        times[:, history:] = time
        if scale > 0 and time >= intervention_min_time and extra_budget >= extra_cost:
            values = _velocity_branches(model, latent, times, intervention_actions, intervention_mask, history)
            unconditional = values[0]
            weights = _mixture_weights(prior, None if log_likelihoods is None else log_likelihoods[index], latent.shape[0])
            mixture_weights = weights.T.reshape(count, latent.shape[0], *([1] * (unconditional.ndim - 1)))
            mixture = (mixture_weights * values[count + 1:]).sum(dim=0)
            signal = mixture - unconditional
            projected, rank = orthogonal_guidance(signal, values[1:count + 1] - unconditional)
            velocity = unconditional + scale * projected
            extra_budget -= extra_cost
            equivalent_evaluations += extra_cost
            interventions.append({"step": index, "time": time, "subspace_rank": rank.tolist(), "weights": weights.tolist()})
        else:
            values = _velocity_branches(model, latent, times, standard_actions, standard_mask, history)
            velocity = values[0] if branch_count == 1 else values[0] + scale * (values[1] - values[0])
        future.sub_(velocity, alpha=1.0 / sampling_steps)

    if not torch.isfinite(future).all():
        raise ValueError("Do-Flow produced nonfinite latents.")
    return future, {
        "model_calls": sampling_steps,
        "branch_equivalent_evaluations": equivalent_evaluations,
        "baseline_branch_equivalent_evaluations": baseline,
        "extra_evaluation_fraction": (equivalent_evaluations - baseline) / baseline,
        "mixture_weights_source": "prior" if log_likelihoods is None else "prior_times_supplied_likelihood",
        "interventions": interventions,
    }
