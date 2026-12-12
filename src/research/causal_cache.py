from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

from src.model import CausalVideoDiT, modulate
from src.noise import euler_timesteps
from src.runtime import sdpa_attention_context


def _model_inputs(model, context, actions, noise):
    model._check_history_cache_mode()
    if context.ndim != 5 or noise.ndim != 5 or context.shape[:2] != noise.shape[:2] or context.shape[3:] != noise.shape[3:]:
        raise ValueError("Context and noise must share [batch, channel, time, height, width] geometry.")
    batch, channels, history, height, width = context.shape
    future = noise.shape[2]
    expected_geometry = (model.cfg.in_channels, model.cfg.spatial_size, model.cfg.spatial_size)
    if (channels, height, width) != expected_geometry or actions.shape != (batch, history + future, model.cfg.action_dim):
        raise ValueError("Latents and actions must match the model configuration.")
    if not batch or not history or not future or history + future > model.cfg.num_frames or not model.blocks:
        raise ValueError("Use a nonempty in-capacity sequence and a model with temporal attention blocks.")
    if any(not tensor.is_floating_point() or not torch.isfinite(tensor).all() for tensor in (context, actions, noise)):
        raise ValueError("Context, actions, and noise must contain finite floating-point values.")
    return history, future


@contextmanager
def _head_hooks(model, callback, *, layers=None):
    """Access each temporal head's K/V mediator before key normalization."""
    selected = range(len(model.blocks)) if layers is None else layers
    with ExitStack() as stack:
        for index in selected:
            attention = model.blocks[index].attn_t

            def hook(module, inputs, output, index=index, heads=attention.num_heads, dim=attention.head_dim):
                q, k, v = output.unflatten(-1, (3, heads, dim)).unbind(dim=-3)
                replacement = callback(index, torch.cat((k, v), dim=-1))
                if replacement is not None:
                    key, value = replacement.split(dim, dim=-1)
                    return torch.stack((q, key, value), dim=-3).flatten(-3)

            handle = attention.qkv.register_forward_hook(hook)
            stack.callback(handle.remove)
        yield


def _action_mask(actions, drop):
    return actions.new_full((actions.shape[0], 1, 1), drop, dtype=torch.bool)


def _capture(model, x, times, actions, *, drop):
    results = []

    def record(index, value):
        results.append(value)
        return value

    with _head_hooks(model, record):
        velocity = model(x, times, actions, action_drop_mask=_action_mask(actions, drop))
    return velocity, results


@torch.no_grad()
def _patch(model, x, times, actions, conditional, masks):
    def replace(index, value):
        return torch.where(masks[index], conditional[index], value)

    with _head_hooks(model, replace, layers=masks):
        return model(x, times, actions, action_drop_mask=_action_mask(actions, True))


def _motion(velocity, history):
    return velocity.float()[:, :, history:].diff(dim=2)


def _appearance(velocity, history):
    return velocity.float()[:, :, history:].mean(dim=(3, 4))


def _frame_scores(deltas, projector, motion_heads, batch):
    """Apply the offline head-space Jacobian sketches to online branch differences."""
    scores = []
    for delta, basis, mask in zip(deltas, projector, motion_heads, strict=True):
        value = delta.float().unflatten(0, (batch, -1))
        rotated = torch.einsum("bsthd,hde->bsthe", value, basis)
        energy = rotated.square().sum(dim=-1).mean(dim=1)
        scores.append((energy * mask).sum(dim=-1))
    return torch.stack(scores).sum(dim=0).sqrt()


def _spearman(left, right):
    def rank(values):
        _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (counts.cumsum() - (counts + 1) / 2)[indices]

    a, b = rank(left), rank(right)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None


def calibrate_motion(
    model: CausalVideoDiT,
    context: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    *,
    probes: int = 4,
    validation_samples: int = 0,
    motion_fraction: float = 0.5,
    seed: int = 42,
) -> dict:
    """Measure exact head interventions and fit a projected motion proxy at the initial Euler time."""
    history, future = _model_inputs(model, context, actions, noise)
    batch = context.shape[0]
    if future < 2 or probes < 1 or not 0 <= validation_samples < batch or not 0 < motion_fraction <= 1:
        raise ValueError("Calibration needs >=2 future frames, >=1 probe, a training case, and a fraction in (0, 1].")
    layers, heads = len(model.blocks), model.cfg.num_heads
    dim = 2 * model.cfg.hidden_dim // heads
    n_train = batch - validation_samples
    covariance = torch.zeros((2, layers, heads, dim, dim), dtype=torch.float64)
    motion_effect = torch.zeros((layers, heads), dtype=torch.float64)
    appearance_effect = torch.zeros_like(motion_effect)
    generator = torch.Generator().manual_seed(seed)
    times = context.new_zeros((1, history + future))
    times[:, history:] = 1
    calibration_evaluations = 0

    for index in range(n_train):
        x = torch.cat((context[index:index + 1], noise[index:index + 1]), dim=2)
        action = actions[index:index + 1]
        with torch.no_grad():
            _, conditional = _capture(model, x, times, action, drop=False)
        with torch.enable_grad():
            unconditional, activations = _capture(model, x.requires_grad_(), times, action, drop=True)
            motion = _motion(unconditional, history)
            for probe in range(probes):
                signs = torch.randint(2, motion.shape, generator=generator).mul_(2).sub_(1).to(motion)
                gradients = torch.autograd.grad(motion, activations, signs, retain_graph=probe + 1 < probes)
                for layer, value in enumerate(gradients):
                    for region, region_value in enumerate((value[:, :history], value[:, history:])):
                        design = region_value.detach().float().flatten(0, 1).transpose(0, 1)
                        covariance[region, layer] += (design.transpose(1, 2) @ design).cpu()
        calibration_evaluations += 2

        for layer in range(layers):
            for head in range(heads):
                mask = torch.zeros((1, history + future, heads, 1), device=x.device, dtype=torch.bool)
                mask[:, :history, head, :] = True
                patched = _patch(model, x, times, action, conditional, {layer: mask})
                motion_effect[layer, head] += (_motion(patched, history) - motion.detach()).norm().item()
                appearance_effect[layer, head] += (_appearance(patched, history) - _appearance(unconditional.detach(), history)).norm().item()
                calibration_evaluations += 1

    motion_effect /= n_train
    appearance_effect /= n_train
    relative = motion_effect.square() / (motion_effect.square() + appearance_effect.square() + 1e-30)
    # Ties are resolved by the measured motion effect, then by stable layer/head order.
    ordered_heads = sorted(range(layers * heads), key=lambda i: (
        -relative.flatten()[i].item(), -motion_effect.flatten()[i].item(), i,
    ))
    selected = ordered_heads[:math.ceil(layers * heads * motion_fraction)]
    motion_heads = torch.zeros((layers, heads), dtype=torch.bool)
    motion_heads.flatten()[selected] = True
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance / (n_train * probes))
    projectors = (eigenvectors * eigenvalues.clamp_min(0).sqrt().unsqueeze(-2)).float()
    projector, future_projector = projectors.unbind(dim=0)

    rank_checks, future_rank_checks = [], []
    with torch.no_grad():
        for index in range(n_train, batch):
            x = torch.cat((context[index:index + 1], noise[index:index + 1]), dim=2)
            action = actions[index:index + 1]
            _, conditional = _capture(model, x, times, action, drop=False)
            baseline, unconditional = _capture(model, x, times, action, drop=True)
            deltas = [c - u for c, u in zip(conditional, unconditional, strict=True)]
            measured = []
            baseline_motion = _motion(baseline, history)
            selected_heads = motion_heads.to(x.device)
            for frame in range(history + future):
                masks = torch.zeros((layers, 1, history + future, heads, 1), dtype=torch.bool, device=x.device)
                masks[:, :, frame, :, 0] = selected_heads[:, None]
                patched = _patch(model, x, times, action, conditional, dict(enumerate(masks)))
                measured.append((_motion(patched, history) - baseline_motion).norm().item())
            calibration_evaluations += 2 + history + future
            for region, projection, reports in ((slice(None, history), projector, rank_checks),
                                                 (slice(history, None), future_projector, future_rank_checks)):
                predicted = _frame_scores([d[:, region] for d in deltas], projection.to(x.device), selected_heads, 1)[0].tolist()
                exact = measured[region]
                reports.append({"sample": index, "proxy": predicted, "exact": exact,
                                "spearman": _spearman(predicted, exact)})

    return {"version": 2, "projector": projector, "future_projector": future_projector, "motion_heads": motion_heads,
            "motion_nie": motion_effect.float(), "appearance_effect": appearance_effect.float(),
            "calibration_samples": n_train, "calibration_model_evaluations": calibration_evaluations,
            "probes_per_sample": probes, "heldout_frame_rank": rank_checks,
            "heldout_future_frame_rank": future_rank_checks}


@dataclass
class _History:
    seen: int
    positions: torch.Tensor
    scores: torch.Tensor
    branches: tuple


def _attention_mask(frames, count, device):
    positions = torch.arange(frames, device=device)
    local = positions <= positions.unsqueeze(-1)
    return torch.cat((local.new_ones((frames, count)), local), dim=-1)


def _top_blocks(scores, count):
    # Reverse the ranking inputs to resolve ties in favor of newer frames.
    order = scores.flip(dims=(1,)).argsort(dim=1, descending=True, stable=True)
    return (scores.shape[1] - 1 - order[:, :count]).sort(dim=1).values


def _causal_anchors(scores: torch.Tensor, history_scores: torch.Tensor, count: int) -> torch.Tensor:
    """Refresh above-average motion in time order and spend exactly the per-block budget."""
    frames = scores.shape[1]
    positions = torch.arange(frames, device=scores.device)
    # Compare each score only with retained history and the earlier scores in this block.
    prior = torch.cat((history_scores.sum(dim=1, keepdim=True), scores[:, :-1]), dim=1)
    threshold = prior.cumsum(dim=1) / (history_scores.shape[1] + positions)
    candidates = torch.where(scores > threshold, positions, frames).sort(dim=1).values
    # Anchor j must fire by frames - count + j, even if no candidate has arrived.
    # Later candidates can never displace an earlier decision.
    return torch.minimum(candidates[:, :count], positions[-count:])


def _prefix_branch(model, clip, actions, start, history, drop, *, capture):
    end = start + clip.shape[2]
    time = clip.new_zeros((clip.shape[0], clip.shape[2]))
    tokens, condition = model._embed_frames(clip, time, actions, model.pos_temporal[:, start:end], _action_mask(actions, drop))
    previous = [None] * len(model.blocks) if history is None else history
    mask = _attention_mask(clip.shape[2], history[0][0].shape[-2], clip.device) if history is not None else None
    current = []
    activations = []
    with _head_hooks(model, lambda i, value: activations.append(value), layers=None if capture else ()):
        for block, kv in zip(model.blocks, previous, strict=True):
            tokens, local = block(tokens, condition, capture_history=True, history_kv=kv, temporal_mask=mask)
            current.append(local)
    return current, activations


def _evict(kv, indices, old):
    result = []
    for layer, local in enumerate(kv):
        selected = []
        for part, value in enumerate(local):
            batch = indices.shape[0]
            if old is not None:
                value = torch.cat((old[layer][part], value), dim=-2)
            blocks = value.unflatten(0, (batch, -1))
            gather = indices[:, None, None, :, None].expand(*blocks.shape[:3], indices.shape[1], blocks.shape[-1])
            selected.append(blocks.gather(3, gather).flatten(0, 1))
        result.append(tuple(selected))
    return tuple(result)


def _append_history(model, cache, clip, actions, budget, projector, motion_heads, policy):
    batch, _, frames, _, _ = clip.shape
    capture = policy == "causal"
    start = cache.seen
    unconditional, null_hidden = _prefix_branch(model, clip, actions, start, cache.branches[0], True, capture=capture)
    conditional, cond_hidden = _prefix_branch(model, clip, actions, start, cache.branches[1], False, capture=capture)
    candidates = torch.arange(start, start + frames, device=clip.device).expand(batch, -1)
    candidates = torch.cat((cache.positions, candidates), dim=1)
    if capture:
        frame_scores = _frame_scores([c - u for c, u in zip(cond_hidden, null_hidden, strict=True)], projector, motion_heads, batch)
        scores = torch.cat((cache.scores, frame_scores), dim=1)
    else:
        scores = candidates.float()
    retained = _top_blocks(scores, budget)
    return _History(start + frames, candidates.gather(1, retained), scores.gather(1, retained), (
        _evict(unconditional, retained, cache.branches[0]), _evict(conditional, retained, cache.branches[1]),
    ))


def _cached_velocity(model, future, times, actions, cache, *, drop):
    start, frames = cache.seen, future.shape[2]
    mask = _attention_mask(frames, cache.positions.shape[1], future.device)
    tokens, condition = model._embed_frames(future, times, actions, model.pos_temporal[:, start:start + frames], _action_mask(actions, drop))
    for block, history in zip(model.blocks, cache.branches[0 if drop else 1], strict=True):
        tokens = block(tokens, condition, history_kv=history, temporal_mask=mask)
    return model._decode_frames(tokens, condition, future.shape)


def _sparse_attention(attention, x, history, mask, previous, anchors, head_groups, refresh):
    heads, dim = attention.num_heads, attention.head_dim
    q, k, v = attention.qkv(x).unflatten(-1, (3, heads, dim)).unbind(dim=-3)
    mediator = torch.cat((k, v), dim=-1)
    q = attention.q_norm(q.transpose(1, 2))
    k = torch.cat((history[0], attention.k_norm(k.transpose(1, 2))), dim=2)
    v = torch.cat((history[1], v.transpose(1, 2)), dim=2)
    frames = q.shape[2]
    with sdpa_attention_context(x.device.type):
        if previous is None:
            computed = frames * heads
            output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            output = previous.clone()
            computed = 0
            motion, appearance = head_groups
            if refresh and appearance.numel():
                values = F.scaled_dot_product_attention(q[:, appearance], k[:, appearance], v[:, appearance], attn_mask=mask)
                output.index_copy_(1, appearance, values)
                computed += frames * appearance.numel()
            if motion.numel():
                index = anchors[:, None, :, None].expand(q.shape[0], motion.numel(), anchors.shape[1], dim)
                values = F.scaled_dot_product_attention(
                    q[:, motion].gather(2, index), k[:, motion], v[:, motion], attn_mask=mask[anchors][:, None],
                )
                output.index_copy_(1, motion, output[:, motion].scatter_(2, index, values))
                computed += anchors.shape[1] * motion.numel()
    return attention.proj(output.transpose(1, 2).flatten(2)), output, mediator, computed


def _sparse_velocity(model, future, times, actions, cache, previous, anchors, groups, refresh, *, drop):
    start, frames = cache.seen, future.shape[2]
    mask = _attention_mask(frames, cache.positions.shape[1], future.device)
    tokens, condition = model._embed_frames(future, times, actions, model.pos_temporal[:, start:start + frames], _action_mask(actions, drop))
    activations, mediators, exact_queries = [], [], 0
    history = cache.branches[0 if drop else 1]
    batch, _, spatial, dim = tokens.shape
    if anchors is not None:
        anchors = anchors.repeat_interleave(spatial, dim=0)
    for block, kv, prior, head_groups in zip(model.blocks, history, previous, groups, strict=True):
        shift_s, scale_s, gate_s, shift_t, scale_t, gate_t, shift_m, scale_m, gate_m = (
            block.adaLN(condition).unsqueeze(2).chunk(9, dim=-1)
        )
        z = modulate(block.norm_s(tokens), shift_s, scale_s).reshape(batch * frames, spatial, dim)
        tokens = tokens + gate_s * block.attn_s(z).reshape(batch, frames, spatial, dim)
        z = modulate(block.norm_t(tokens), shift_t, scale_t).transpose(1, 2).reshape(batch * spatial, frames, dim)
        output, activations_this_layer, mediator, count = _sparse_attention(block.attn_t, z, kv, mask, prior, anchors, head_groups, refresh)
        tokens = tokens + gate_t * output.reshape(batch, spatial, frames, dim).transpose(1, 2)
        tokens = tokens + gate_m * block.mlp(modulate(block.norm_m(tokens), shift_m, scale_m))
        activations.append(activations_this_layer)
        mediators.append(mediator)
        exact_queries += count
    return model._decode_frames(tokens, condition, future.shape), activations, mediators, exact_queries


@torch.no_grad()
def forecast_stream(
    model: CausalVideoDiT,
    context: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    calibration: dict | None = None,
    *,
    policy: str = "causal",
    budget: int,
    block_size: int,
    steps: int,
    guidance_scale: float = 3.0,
    anchor_fraction: float = 1.0,
    appearance_refresh: int = 1,
) -> tuple[torch.Tensor, dict]:
    """Forecast with bounded temporal K/V retention and immutable original frame positions."""
    history, future = _model_inputs(model, context, actions, noise)
    grid = euler_timesteps(steps)
    if (type(budget) is not int or type(block_size) is not int or min(budget, block_size) < 1 or
            policy not in ("causal", "recent")):
        raise ValueError("Use positive budget and block size, and a causal or recent policy.")
    if not math.isfinite(guidance_scale) or guidance_scale <= 0 or guidance_scale == 1:
        raise ValueError("Use a positive guidance scale other than 1 to exercise both CFG branches.")
    if not 0 < anchor_fraction <= 1 or type(appearance_refresh) is not int or appearance_refresh < 1:
        raise ValueError("Use an anchor fraction in (0, 1] and a positive appearance refresh interval.")
    sparse = anchor_fraction < 1 or appearance_refresh > 1
    if sparse and policy != "causal":
        raise ValueError("Future attention reuse requires the causal calibration policy.")
    projector = motion_heads = None
    if policy == "causal":
        if calibration is None or calibration.get("version") != 2:
            raise ValueError("Causal eviction requires calibration version 2.")
        projector = calibration["projector"].to(device=context.device, dtype=torch.float32)
        future_projector = calibration["future_projector"].to(projector)
        motion_heads = calibration["motion_heads"].to(context.device)
        shape = (len(model.blocks), model.cfg.num_heads)
        dim = 2 * model.cfg.hidden_dim // model.cfg.num_heads
        if (projector.shape != (*shape, dim, dim) or motion_heads.shape != shape or motion_heads.dtype != torch.bool or
                future_projector.shape != projector.shape or not torch.isfinite(projector).all() or
                not torch.isfinite(future_projector).all() or not motion_heads.any()):
            raise ValueError("The calibration does not match model depth and attention head dimensions.")
        if sparse:
            groups = [(row.nonzero(as_tuple=True)[0], (~row).nonzero(as_tuple=True)[0]) for row in motion_heads]

    batch, _, _, height, width = context.shape
    n_spatial = (height // model.cfg.patch_size) * (width // model.cfg.patch_size)
    per_call_multiplier = 2 * batch * n_spatial * model.cfg.num_heads * len(model.blocks)
    positions = torch.empty((batch, 0), device=context.device, dtype=torch.long)
    cache = _History(0, positions, positions.float(), (None, None))
    cache = _append_history(model, cache, context, actions[:, :history], budget, projector, motion_heads, policy)
    prefix_slots = per_call_multiplier * history * history
    future_slots = 0
    reused = 0
    peak_candidates = history
    prefills = 2
    saved_positions = []
    forecasts = []

    for offset in range(0, future, block_size):
        block = noise[:, :, offset:offset + block_size].clone()
        frames = block.shape[2]
        block_actions = actions[:, cache.seen:cache.seen + frames]
        times = block.new_empty((batch, frames))
        kept = cache.positions.shape[1]
        saved_positions.append(cache.positions)
        anchors = None
        null_previous = cond_previous = [None] * len(model.blocks)
        n_anchors = math.ceil(frames * anchor_fraction)
        all_queries = frames * model.cfg.num_heads * len(model.blocks)
        for step, timestep in enumerate(grid):
            times.fill_(timestep)
            if sparse:
                refresh = step % appearance_refresh == 0
                uncond, null_previous, null_mediators, null_count = _sparse_velocity(
                    model, block, times, block_actions, cache, null_previous, anchors, groups, refresh, drop=True,
                )
                cond, cond_previous, cond_mediators, cond_count = _sparse_velocity(
                    model, block, times, block_actions, cache, cond_previous, anchors, groups, refresh, drop=False,
                )
                computed = null_count + cond_count
                future_slots += batch * n_spatial * computed * (kept + frames)
                reused += batch * n_spatial * (2 * all_queries - computed)
                if step + 1 < len(grid):
                    if n_anchors == frames:
                        anchors = torch.arange(frames, device=block.device).expand(batch, -1)
                    else:
                        scores = _frame_scores(
                            [c - u for c, u in zip(cond_mediators, null_mediators, strict=True)],
                            future_projector, motion_heads, batch,
                        )
                        anchors = _causal_anchors(scores, cache.scores, n_anchors)
            else:
                uncond = _cached_velocity(model, block, times, block_actions, cache, drop=True)
                cond = _cached_velocity(model, block, times, block_actions, cache, drop=False)
                future_slots += per_call_multiplier * frames * (kept + frames)
            uncond, cond = uncond.float(), cond.float()
            block.sub_(uncond + guidance_scale * (cond - uncond), alpha=1.0 / steps)
        forecasts.append(block)
        if offset + frames < future:
            cache = _append_history(model, cache, block, block_actions, budget, projector, motion_heads, policy)
            prefills += 2
            prefix_slots += per_call_multiplier * frames * (kept + frames)
            peak_candidates = max(peak_candidates, kept + frames)
    return torch.cat(forecasts, dim=2), {
        "policy": policy, "budget_frames": budget, "retained_frame_ids": [positions.tolist() for positions in saved_positions],
        "max_retained_frames": max(positions.shape[1] for positions in saved_positions),
        "peak_candidate_frames_during_prefill": peak_candidates,
        "prefill_branch_evaluations": prefills, "denoise_branch_evaluations": 2 * steps * len(forecasts),
        "prefill_temporal_query_key_slots": prefix_slots, "denoise_temporal_query_key_slots": future_slots,
        "anchor_fraction": anchor_fraction, "appearance_refresh": appearance_refresh,
        "anchor_policy": "prefix_mean" if anchor_fraction < 1 else "all",
        "reused_temporal_queries": reused,
    }
