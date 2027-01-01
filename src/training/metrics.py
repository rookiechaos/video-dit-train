"""Token accounting and sample-weighted reductions over unique data replicas."""

import math
from dataclasses import dataclass

import torch

from src.core.runtime import get_memory_metrics
from src.evaluation.validation import data_replica_sum
from src.training.batch import BatchTotals
from src.training.optimizer import UpdateResult
from src.training.setup import TrainingSession


@dataclass(frozen=True)
class BatchLayout:
    clips: int
    tokens: int
    student_tokens: int
    pair_tokens: int

    @classmethod
    def for_session(cls, run: TrainingSession) -> "BatchLayout":
        model = run.state.raw_model.cfg
        plan = run.plan
        patches = (model.spatial_size // model.patch_size) ** 2
        clips = plan.local_batch_clips * run.rt.data_world_size
        student_frames = plan.training_frames
        if plan.dmd is not None:
            student_frames = 2 * plan.dmd.window.prediction_frames
        elif plan.self_rollout is not None:
            student_frames -= plan.self_rollout.sampler.context_frames
        pair_tokens = 0
        if plan.pair_window is not None:
            frames = plan.pair_window.context_frames + plan.pair_window.prediction_frames
            pair_tokens = 2 * plan.batch_size * run.rt.data_world_size * frames * patches
        return cls(clips, clips * plan.training_frames * patches, clips * student_frames * patches, pair_tokens)


def summarize(
    run: TrainingSession, layout: BatchLayout, totals: BatchTotals, update: UpdateResult, dt: float,
) -> dict:
    rt, plan, state = run.rt, run.plan, run.state
    settings = run.cfg["train"]
    norm, rate = update.log_values(state.device_schedule)
    elapsed = max(dt, 1e-6)
    data_tok_s = round(layout.tokens / elapsed, 1)
    pair_tokens = totals.num_paired * layout.pair_tokens
    student_tokens = layout.student_tokens + pair_tokens

    # Data replicas use equal batch sizes and a shared pair schedule. Send clip
    # counters in the same collective as losses to avoid extra device syncs.
    values = {"train_loss": totals.step_loss}
    if totals.num_paired:
        values["counterfactual_flow_loss"] = totals.pair_flow / totals.num_paired
        values["counterfactual_effect_loss"] = totals.pair_effect / totals.num_paired
    if totals.aligned_clips is not None:
        values["sampler_aligned_clip_fraction"] = totals.aligned_clips
    if totals.on_policy_count is not None:
        values["on_policy_euler_clip_fraction"] = totals.on_policy_count
    if plan.generated_history is not None or plan.self_rollout is not None:
        key = "generated_history_clip_fraction" if plan.generated_history is not None else "self_rollout_clip_fraction"
        values[key] = torch.tensor(totals.generated_clips, device=rt.device, dtype=torch.float32)
    sums = data_replica_sum(torch.stack([value.float() for value in values.values()]), rt).tolist()
    metrics = {
        key: round(value / (layout.clips if key.endswith("_fraction") else rt.data_world_size), 6)
        for key, value in zip(values, sums, strict=True)
    }
    metrics.update({
        "grad_norm": norm, "lr": rate, "step_time_ms": round(dt * 1000.0, 2),
        "data_tokens": layout.tokens, "data_tokens_per_sec": data_tok_s, "tokens_per_sec": data_tok_s,
        "student_training_forward_tokens": student_tokens,
        "student_training_forward_tokens_per_sec": round(student_tokens / elapsed, 1),
        **get_memory_metrics(rt),
    })
    if plan.generated_history is not None and "generated_history_prob_schedule" in settings:
        metrics["generated_history_target_probability"] = plan.generated_history.probability_at(state.step)
    if plan.self_rollout is not None:
        metrics["self_rollout_blocks"] = plan.self_rollout.blocks
    if totals.temporal is not None:
        loss_sum, *pairs = data_replica_sum(totals.temporal, rt).tolist()
        metrics["temporal_delta_loss"] = round(loss_sum / layout.clips, 6)
        metrics["temporal_delta_pair_counts"] = list(map(int, pairs))
    if totals.euler is not None:
        counts, loss_sums = data_replica_sum(totals.euler, rt).tolist()
        metrics["euler_step_counts"] = list(map(int, counts))
        metrics["euler_step_velocity_mse"] = [
            round(loss_sum / count, 6) if count and math.isfinite(loss_sum) else None
            for count, loss_sum in zip(counts, loss_sums, strict=True)
        ]
    if plan.pair_window is not None:
        metrics["counterfactual_pair_fraction"] = round(totals.num_paired / plan.grad_accum, 6)
        metrics["counterfactual_forward_tokens"] = pair_tokens
    if "qat_start_step" in settings or "vsa_top_k_schedule" in settings:
        metrics["train_quantization"] = state.active_compression.quantization
        if state.active_compression.vsa_top_k is not None:
            metrics["train_vsa_top_k"] = state.active_compression.vsa_top_k
    metrics.update(totals.dmd)
    return metrics
