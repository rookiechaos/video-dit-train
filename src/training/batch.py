"""Microbatch scheduling and gradient accumulation for one optimizer attempt."""

import contextlib
from dataclasses import dataclass, field
from itertools import islice

import torch

from src.core.runtime import RuntimeContext
from src.objectives.flow_matching import compute_loss, sample_df_timesteps
from src.training.plan import TrainingPlan
from src.training.state import TrainingState
from src.training_objectives import counterfactual_pair_loss


def infinite_batches(loader, sampler, *, consumed_batches: int = 0):
    epoch, skip = divmod(consumed_batches, len(loader)) if consumed_batches else (0, 0)
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        yield from islice(loader, skip, None) if skip else loader
        skip = 0


@dataclass
class BatchTotals:
    """Detached observations. Only pair counts are needed on non-logging steps."""

    num_paired: int = 0
    step_loss: float | torch.Tensor = 0.0
    pair_flow: float | torch.Tensor = 0.0
    pair_effect: float | torch.Tensor = 0.0
    aligned_clips: torch.Tensor | None = None
    generated_clips: int = 0
    on_policy_count: torch.Tensor | None = None
    temporal: torch.Tensor | None = None
    euler: torch.Tensor | None = None
    dmd: dict = field(default_factory=dict)


def _select_batches(plan, rt, step_seed, totals, log):
    grid = None
    if plan.stratified_steps:
        local_size = plan.local_batch_clips
        data_batch = slice(rt.data_rank * local_size, (rt.data_rank + 1) * local_size)
        generator = torch.Generator(device="cpu").manual_seed((step_seed + 173) % (1 << 64))
        indices, selected = plan.sampler_noise.stratified_batch(local_size * rt.data_world_size, generator=generator)
        grid = indices[data_batch], selected[data_batch]
        if log:
            totals.euler = torch.zeros((2, plan.sampler_noise.sampling_steps), dtype=torch.float32, device=rt.device)
    paired = [False] * plan.grad_accum
    if plan.pair_window is not None:
        # All ranks must schedule the same auxiliary forwards.
        generator = torch.Generator(device="cpu").manual_seed((step_seed + 911) % (1 << 64))
        paired = (torch.rand(plan.grad_accum, generator=generator, device="cpu") < plan.pair_probability).tolist()
        totals.num_paired = sum(paired)
    return grid, paired


def _prepare_noise(state, plan, rt, totals, x0, actions, grid, micro_idx):
    sampler = plan.sampler_noise
    if sampler is None:
        return None, None, None, None

    if plan.distillation is None or plan.distillation.student_sampling_steps is None:
        times = sample_df_timesteps(x0.shape[0], x0.shape[2], rt.device, plan.flow.ctx_aug_prob, plan.flow.max_ctx_noise)
    else:
        times = x0.new_zeros((x0.shape[0], plan.training_frames), dtype=torch.float32)
    stats = None
    if grid is None:
        noise = sampler.apply(times)
    else:
        micro = slice(micro_idx * plan.batch_size, (micro_idx + 1) * plan.batch_size)
        indices, selected = grid[0][micro], grid[1][micro]
        noise = sampler.apply(times, step_indices=indices, selected=selected)
        if totals.euler is not None:
            stats = (indices.masked_fill(~selected, -1).to(rt.device), totals.euler)
    if totals.aligned_clips is not None:
        totals.aligned_clips += (~noise[1][:, 0]).sum()

    context, cache = None, None
    if plan.generated_history is not None:
        context = plan.generated_history.generate(x0, actions, noise[1], step=state.step + 1)
        if context is not None:
            totals.generated_clips += context.indices.numel()
    if plan.self_rollout is not None:
        cache = plan.self_rollout.history_cache(state.raw_model, x0, actions)
        totals.generated_clips += x0.shape[0]
    return noise, context, cache, stats


def _counterfactual(model, batch, pair_window, rt, step_seed, micro_idx):
    pair_seed = (step_seed + 912 + micro_idx * rt.data_world_size + rt.data_rank) % (1 << 64)
    pair_generator = torch.Generator(device="cpu").manual_seed(pair_seed)
    observed = pair_window.context_frames
    prefix = batch["latent"][:, :, :observed].to(rt.device, non_blocking=True)
    future_shape = (*prefix.shape[:2], pair_window.prediction_frames, *prefix.shape[3:])
    noise = torch.randn(future_shape, generator=pair_generator, device="cpu", dtype=prefix.dtype).to(rt.device)
    return counterfactual_pair_loss(
        model, prefix, batch["action"][:, :observed], noise,
        dtype=rt.dtype, generator=pair_generator,
    )


def compute_gradients(
    state: TrainingState, plan: TrainingPlan, rt: RuntimeContext, batch_iter, *, log: bool,
) -> BatchTotals:
    state.optimizer.zero_grad(set_to_none=True)
    totals = BatchTotals()
    if plan.dmd is not None:
        plan.dmd.begin_step()
    if log:
        if plan.on_policy_probability:
            totals.on_policy_count = torch.zeros((), dtype=torch.long, device=rt.device)
        if plan.sampler_noise is not None:
            totals.aligned_clips = torch.zeros((), dtype=torch.long, device=rt.device)
        if plan.temporal_delta_weight:
            totals.temporal = torch.zeros(1 + len(plan.temporal_delta_lags), device=rt.device, dtype=torch.float32)
    step_seed = (plan.seed + (state.step + 1) * 1_000_003) % (1 << 64)
    grid, paired = _select_batches(plan, rt, step_seed, totals, log)

    for micro_idx in range(plan.grad_accum):
        batch = next(batch_iter)
        x0, actions = batch["latent"], batch["action"]
        if plan.training_frames < state.raw_model.cfg.num_frames:
            x0 = x0[:, :, :plan.training_frames]
            actions = actions[:, :plan.training_frames]
        x0 = x0.to(rt.device, non_blocking=True)
        actions = actions.to(rt.device, non_blocking=True)
        noise, context, cache, stats = _prepare_noise(state, plan, rt, totals, x0, actions, grid, micro_idx)
        defer_sync = rt.is_dist and rt.device_type != "xla" and micro_idx < plan.grad_accum - 1
        with state.model.no_sync() if defer_sync else contextlib.nullcontext():
            if plan.dmd is not None:
                loss = plan.dmd.student_loss(state.raw_model, x0, actions, log=log)
            else:
                loss = compute_loss(
                    state.model, x0, actions, rt.dtype, plan.flow.ctx_aug_prob, plan.flow.max_ctx_noise,
                    shared_clip_time=plan.flow.shared_clip_time,
                    distillation=plan.distillation, prepared_noise=noise, generated_context=context,
                    history_cache=cache, temporal_delta_weight=plan.temporal_delta_weight,
                    temporal_delta_lags=plan.temporal_delta_lags, temporal_delta_totals=totals.temporal,
                    euler_step_stats=stats, on_policy_count=totals.on_policy_count, branches=state.branches,
                )
                if paired[micro_idx]:
                    pair = _counterfactual(state.model, batch, plan.pair_window, rt, step_seed, micro_idx)
                    loss = loss + pair.flow + plan.pair_weight * pair.effect
                    if log:
                        totals.pair_flow = totals.pair_flow + pair.flow.detach()
                        totals.pair_effect = totals.pair_effect + pair.effect.detach()
            loss = loss / plan.grad_accum
            rt.scaler.scale(loss).backward()
            if log:
                totals.step_loss = totals.step_loss + loss.detach()
    if plan.dmd is not None:
        totals.dmd = plan.dmd.finish_step(log=log)
    return totals
