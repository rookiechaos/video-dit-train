from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from src.model import CausalVideoDiT


@dataclass(frozen=True)
class TwinFlowResult:
    inverted_latent: torch.Tensor
    factual_latent: torch.Tensor
    counterfactual_latent: torch.Tensor
    target_mask: torch.Tensor
    descendant_mask: torch.Tensor
    response: torch.Tensor
    report: dict


def _heun_step(
    velocity: Callable[[torch.Tensor, float], torch.Tensor],
    state: torch.Tensor,
    start: float,
    end: float,
) -> torch.Tensor:
    step = end - start
    first = velocity(state, start)
    second = velocity(state + step * first, end)
    return state + (0.5 * step) * (first + second)


def _patch_mask(mask: torch.Tensor, patch_size: int) -> torch.Tensor:
    batch, frames, height, width = mask.shape
    patches = mask.reshape(batch, frames, height // patch_size, patch_size, width // patch_size, patch_size)
    return patches.any(dim=(3, 5))


def _expand_patches(mask: torch.Tensor, patch_size: int) -> torch.Tensor:
    return mask.repeat_interleave(patch_size, dim=-2).repeat_interleave(patch_size, dim=-1)


@contextmanager
def _projection_hooks(model: CausalVideoDiT, spatial: Callable, temporal: Callable) -> Iterator[None]:
    handles = []
    try:
        for block in model.blocks:
            handles.append(block.attn_s.qkv.register_forward_hook(spatial))
            handles.append(block.attn_t.qkv.register_forward_hook(temporal))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _coupled_velocity(
    model: CausalVideoDiT,
    forward: Callable[[torch.Tensor, float, torch.Tensor], torch.Tensor],
    twins: torch.Tensor,
    time: float,
    factual_actions: torch.Tensor,
    counterfactual_actions: torch.Tensor,
    editable_patches: torch.Tensor,
    editable: torch.Tensor,
    preservation: float,
    kv_injection: bool,
) -> torch.Tensor:
    factual, counterfactual = twins.unbind(0)
    if kv_injection:
        captured = {}

        def capture(module, inputs, result):
            width = result.shape[-1] // 3
            captured[module] = result[..., width:].clone()

        def inject(mask):
            def replace(module, inputs, result):
                width = result.shape[-1] // 3
                query, kv = result.split((width, 2 * width), dim=-1)
                restored = torch.where(mask[..., None], captured.pop(module), kv)
                return torch.cat((query, restored), dim=-1)
            return replace

        protected = ~editable_patches.flatten(2)
        spatial = protected.flatten(0, 1)
        temporal = protected.transpose(1, 2).flatten(0, 1)
        with _projection_hooks(model, capture, capture):
            factual_velocity = forward(factual, time, factual_actions)
        with _projection_hooks(model, inject(spatial), inject(temporal)):
            counterfactual_velocity = forward(counterfactual, time, counterfactual_actions)
    else:
        factual_velocity = forward(factual, time, factual_actions)
        counterfactual_velocity = forward(counterfactual, time, counterfactual_actions)

    # Reverse time steps are negative, so adding (counterfactual - factual) damps that difference.
    protected_velocity = factual_velocity + preservation * (counterfactual - factual)
    fused = torch.where(editable[:, None], counterfactual_velocity, protected_velocity)
    return torch.stack((factual_velocity, fused))


def _descendant_response(
    velocity: Callable[[torch.Tensor, float], torch.Tensor],
    snapshots: list[tuple[float, torch.Tensor]],
    target: torch.Tensor,
    patch_size: int,
    epsilon: float,
    seed: int,
) -> tuple[torch.Tensor, int]:
    _, latent = snapshots[-1]
    batch, _, frames, height, width = latent.shape
    patch_height, patch_width = height // patch_size, width // patch_size
    response = latent.new_zeros((batch, frames, patch_height, patch_width))
    # A shared seeded Rademacher direction measures the response to a small input intervention.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(0, 2, latent.shape, generator=rng, device="cpu").to(latent)
    directions = (signs * 2 - 1) * target[:, None]
    evaluations = 0
    for source_frame in range(frames - 1):
        if not torch.any(target[:, source_frame]):
            continue
        delta = torch.zeros_like(latent)
        delta[:, :, source_frame] = epsilon * directions[:, :, source_frame]
        for time, state in snapshots:
            positive = velocity(state + delta, time)
            negative = velocity(state - delta, time)
            evaluations += 2
            squared = ((positive - negative) / (2 * epsilon)).square().mean(dim=1)
            pooled = F.avg_pool2d(squared.reshape(batch * frames, 1, height, width), patch_size)
            rms = pooled.reshape(batch, frames, patch_height, patch_width).sqrt()
            # Compare only future frames to enforce lag direction independently of model attention.
            future = slice(source_frame + 1, None)
            response[:, future] = torch.maximum(response[:, future], rms[:, future])
    return response, evaluations


def _region_mse(delta: torch.Tensor, mask: torch.Tensor) -> float | None:
    count = mask.sum().item() * delta.shape[1]
    if not count:
        return None
    return (delta.square().masked_fill(~mask[:, None], 0).sum() / count).item()


@torch.no_grad()
def twinflow_edit(
    model: CausalVideoDiT,
    latent: torch.Tensor,
    factual_actions: torch.Tensor,
    counterfactual_actions: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    inversion_steps: int = 12,
    denoise_steps: int = 12,
    probe_states: int = 2,
    probe_epsilon: float = 0.05,
    response_threshold: float = 0.02,
    preservation: float = 1.0,
    context_frames: int = 0,
    probe_seed: int = 0,
    kv_injection: bool = True,
) -> TwinFlowResult:
    """Invert and edit one dense Video DiT window with action interventions."""
    if model.training or model.sequence_parallel is not None:
        raise ValueError("TwinFlow requires a dense Video DiT in evaluation mode.")
    if not all(isinstance(value, torch.Tensor) for value in (latent, factual_actions, counterfactual_actions, target_mask)):
        raise ValueError("The latent, actions, and target mask must be tensors.")
    if latent.ndim != 5 or not latent.is_floating_point():
        raise ValueError("latent must be a floating-point tensor with shape [B, C, T, H, W].")
    batch, channels, frames, height, width = latent.shape
    cfg = model.cfg
    if not batch or not 0 < frames <= cfg.num_frames or (channels, height, width) != (
        cfg.in_channels, cfg.spatial_size, cfg.spatial_size,
    ):
        raise ValueError("The latent shape must fit the model configuration and frame capacity.")
    action_shape = (batch, frames, cfg.action_dim)
    if factual_actions.shape != action_shape or counterfactual_actions.shape != action_shape:
        raise ValueError(f"Both action tensors must have shape {action_shape}.")
    if any(type(steps) is not int or steps < 1 for steps in (inversion_steps, denoise_steps, probe_states)):
        raise ValueError("The inversion, denoising, and probe-state counts must be positive integers.")
    if type(context_frames) is not int or not 0 <= context_frames < frames:
        raise ValueError("context_frames must leave at least one frame for editing.")
    if not math.isfinite(probe_epsilon) or probe_epsilon <= 0:
        raise ValueError("probe_epsilon must be finite and positive.")
    if not math.isfinite(response_threshold) or response_threshold < 0:
        raise ValueError("response_threshold must be finite and nonnegative.")
    if not math.isfinite(preservation) or not 0 <= preservation <= 2 * denoise_steps:
        raise ValueError("preservation must be in the stable Heun range [0, 2 * denoise_steps].")

    if target_mask.dtype != torch.bool:
        raise ValueError("target_mask must contain Boolean values.")
    if target_mask.shape == (frames, height, width):
        target_mask = target_mask.unsqueeze(0).expand(batch, -1, -1, -1)
    if target_mask.shape != (batch, frames, height, width):
        raise ValueError("target_mask must have shape [T, H, W] or [B, T, H, W].")
    if torch.any(target_mask[:, :context_frames]):
        raise ValueError("The target mask must exclude the fixed context frames.")
    device = model.pos_temporal.device
    dtype = model.pos_temporal.dtype
    latent = latent.to(device, dtype=torch.float32)
    factual_actions = factual_actions.to(device, dtype=dtype)
    counterfactual_actions = counterfactual_actions.to(device, dtype=dtype)
    if not torch.equal(factual_actions[:, :context_frames], counterfactual_actions[:, :context_frames]):
        raise ValueError("The branches must share their fixed context actions.")
    target_patches = _patch_mask(target_mask.to(device), cfg.patch_size)
    target = _expand_patches(target_patches, cfg.patch_size)
    if not all(torch.isfinite(value).all() for value in (latent, factual_actions, counterfactual_actions)):
        raise ValueError("The latent and actions must be finite.")

    def forward(state: torch.Tensor, time: float, actions: torch.Tensor) -> torch.Tensor:
        timesteps = torch.full((batch, frames), time, device=device, dtype=dtype)
        timesteps[:, :context_frames] = 0
        velocity = model(state.to(dtype), timesteps, actions).float()
        velocity[:, :, :context_frames] = 0
        return velocity

    def factual_velocity(state: torch.Tensor, time: float) -> torch.Tensor:
        return forward(state, time, factual_actions)

    inverted = latent
    snapshots = []
    for index in range(inversion_steps):
        end = (index + 1) / inversion_steps
        inverted = _heun_step(factual_velocity, inverted, index / inversion_steps, end)
        if index >= inversion_steps - probe_states:
            snapshots.append((end, inverted))
    response, probe_evaluations = _descendant_response(
        factual_velocity, snapshots, target, cfg.patch_size, probe_epsilon, probe_seed,
    )
    descendant_patches = (response > response_threshold) & ~target_patches
    editable_patches = target_patches | descendant_patches
    descendants = _expand_patches(descendant_patches, cfg.patch_size)
    editable = target | descendants

    def paired_velocity(twins: torch.Tensor, time: float) -> torch.Tensor:
        return _coupled_velocity(
            model, forward, twins, time, factual_actions, counterfactual_actions,
            editable_patches, editable, preservation, kv_injection,
        )

    twins = torch.stack((inverted, inverted))
    for index in range(denoise_steps, 0, -1):
        twins = _heun_step(paired_velocity, twins, index / denoise_steps, (index - 1) / denoise_steps)
    factual, counterfactual = twins.unbind(0)
    if not all(torch.isfinite(value).all() for value in (inverted, twins, response)):
        raise ValueError("TwinFlow produced nonfinite latents or response scores.")
    non_descendants = ~editable
    if context_frames:
        non_descendants[:, :context_frames] = False
    difference = counterfactual - factual
    inversion_evaluations = 2 * inversion_steps
    reverse_evaluations = 4 * denoise_steps
    report = {
        "scope": "dense_action_conditioned_latent_edit",
        "settings": {
            "inversion_steps": inversion_steps,
            "denoise_steps": denoise_steps,
            "probe_states": len(snapshots),
            "probe_epsilon": probe_epsilon,
            "response_threshold": response_threshold,
            "context_frames": context_frames,
            "probe_seed": probe_seed,
            "preservation": preservation,
            "kv_injection": kv_injection,
        },
        "model_evaluations": {
            "inversion": inversion_evaluations,
            "descendant_probes": probe_evaluations,
            "coupled_reverse": reverse_evaluations,
            "total": inversion_evaluations + probe_evaluations + reverse_evaluations,
        },
        "target_fraction": target[:, context_frames:].float().mean().item(),
        "descendant_fraction": descendants[:, context_frames:].float().mean().item(),
        "factual_reconstruction_mse": _region_mse(factual - latent, torch.ones_like(editable)),
        "non_descendant_source_mse": _region_mse(counterfactual - latent, non_descendants),
        "non_descendant_twin_mse": _region_mse(difference, non_descendants),
        "target_edit_mse": _region_mse(difference, target),
        "descendant_edit_mse": _region_mse(difference, descendants),
    }
    return TwinFlowResult(inverted, factual, counterfactual, target, descendants, response, report)
