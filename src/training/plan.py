"""Resolve the active objective, forecast windows and effective token counts once per run."""

from dataclasses import dataclass
from pathlib import Path

from src.benchmark import QualityBenchmark
from src.compression_schedule import CompressionSchedule
from src.core.config import FlowSettings
from src.core.runtime import RuntimeContext
from src.distributed_inputs import rank_inputs
from src.dmd_training import DMDTraining
from src.history_training import (
    GeneratedHistory,
    StudentRollout,
    build_generated_history,
    build_student_rollout,
)
from src.models.dit import DiTConfig
from src.noise import SamplerAlignedNoise, build_sampler_aligned_noise
from src.objectives.distillation import (
    VelocityDistillation,
    distilled_guidance_scale,
    distilled_sampling_steps,
    on_policy_euler_probability,
)
from src.objectives.dmd import build_dmd
from src.training.state import TrainingState
from src.training_benchmark import TrainingBenchmark, build_training_benchmark
from src.training_objectives import parse_temporal_delta_lags


@dataclass(frozen=True)
class TrainingPlan:
    seed: int
    batch_size: int
    grad_accum: int
    training_frames: int
    flow: FlowSettings
    temporal_delta_weight: float
    temporal_delta_lags: tuple[int, ...]
    pair_weight: float
    pair_probability: float
    pair_window: SamplerAlignedNoise | None
    sampler_noise: SamplerAlignedNoise | None
    stratified_steps: bool
    generated_history: GeneratedHistory | None
    self_rollout: StudentRollout | None
    distillation: VelocityDistillation | None
    on_policy_probability: float
    dmd: DMDTraining | None
    inference_steps: int | None
    baked_guidance: float | None
    effective_dropout: float
    compression: CompressionSchedule

    @property
    def local_batch_clips(self) -> int:
        return self.batch_size * self.grad_accum

    @property
    def validation_options(self) -> dict:
        return self.flow.validation_options(unconditional=self.effective_dropout == 1.0)

    @property
    def teacher(self):
        return self.dmd.objective if self.dmd is not None else self.distillation


def _windows(
    cfg: dict, m_cfg: DiTConfig, rt: RuntimeContext, state: TrainingState, benchmark: QualityBenchmark | None,
    distillation: VelocityDistillation | None, dmd, resumed_dmd: dict | None, *, resuming: bool,
    inference_steps: int | None, baked_guidance: float | None, three_block_training: bool,
    effective_dropout: float, compression: CompressionSchedule,
) -> TrainingPlan:
    t_cfg = cfg["train"]
    seed = t_cfg.get("seed", 42)
    grad_accum = t_cfg.get("grad_accum", 1)
    pair_probability = t_cfg.get("counterfactual_pair_prob", 0.0)
    temporal_delta_weight = t_cfg.get("temporal_delta_weight", 0.0)
    temporal_delta_lags = parse_temporal_delta_lags(t_cfg.get("temporal_delta_lags", [1]), m_cfg.num_frames)
    euler_step_sampling = t_cfg.get("euler_step_sampling", "uniform")
    student_sampling_steps = distillation.student_sampling_steps if distillation else None
    dmd_training = None
    sampler_options = benchmark.protocol if benchmark is not None else cfg.get("benchmark")
    pair_window = None
    if pair_probability:
        pair_window = build_sampler_aligned_noise(1.0, sampler_options, m_cfg.num_frames)
        if pair_window.prediction_frames < 2:
            raise ValueError("Counterfactual action training requires at least two forecast frames.")
    sampler_probability = t_cfg.get("df_sampler_match_prob", 0.0)
    if dmd is not None:
        rollout = build_sampler_aligned_noise(
            1.0, {**(sampler_options or {}), "sampling_steps": inference_steps}, m_cfg.num_frames,
        )
        dmd_context_frames = rollout.context_frames
        dmd_block_frames = rollout.prediction_frames
        dmd_frames = dmd_context_frames + 2 * dmd_block_frames
        if dmd_frames > m_cfg.num_frames:
            raise ValueError("DMD needs benchmark.context_frames + 2 * benchmark.prediction_frames within model.num_frames.")
        dmd_training = DMDTraining(
            dmd, rollout, rt, weight_decay=float(t_cfg.get("weight_decay", 0.01)), grad_accum=grad_accum,
        )
        if resuming:
            dmd_training.load_state_dict(resumed_dmd)
            del resumed_dmd
        sampler_probability = 0.0
    if "rollout_context_frames" in t_cfg:
        sampler_options = {**(sampler_options or {}), "context_frames": t_cfg["rollout_context_frames"]}
    elif three_block_training:
        window = build_sampler_aligned_noise(1.0, sampler_options, m_cfg.num_frames)
        sampler_options = {**(sampler_options or {}), "context_frames": window.context_frames + 2 * window.prediction_frames}
    if inference_steps is not None:
        sampler_options = {**(sampler_options or {}), "sampling_steps": inference_steps}
    if student_sampling_steps is not None:
        sampler_probability = 1.0
    sampler_noise = build_sampler_aligned_noise(
        sampler_probability, sampler_options, m_cfg.num_frames
    )
    if temporal_delta_weight:
        # Mixed batches can still use longer lags on their full-clip examples.
        supervised_frames = (
            sampler_noise.prediction_frames
            if sampler_noise is not None and sampler_noise.probability == 1.0 else m_cfg.num_frames
        )
        if max(temporal_delta_lags) >= supervised_frames:
            raise ValueError(
                "train.temporal_delta_lags must each be smaller than the supervised window "
                f"({supervised_frames} frames). A longer lag has no supervised frame pairs."
            )
    stratified_steps = euler_step_sampling == "stratified"
    if stratified_steps and sampler_noise is None:
        raise ValueError("Stratified Euler steps require sampler-aligned flow matching or Euler distillation.")
    if sampler_noise is not None and rt.is_main:
        print(
            f"[Sampler-aligned noise] probability={sampler_noise.probability:g} | "
            f"context={sampler_noise.context_frames} | prediction={sampler_noise.prediction_frames} | "
            f"sampling_steps={sampler_noise.sampling_steps}"
        )
    generated_history = build_generated_history(
        t_cfg, sampler_noise, sampler_options, state.ema.ema_model, rt, seed,
        single_pass=baked_guidance is not None or inference_steps is not None,
    )
    self_rollout = build_student_rollout(t_cfg, sampler_noise, rt, seed)
    if self_rollout is not None:
        if distillation is not None or inference_steps != 4:
            raise ValueError("Student self-rollout requires flow-matching post-training of a four-step checkpoint.")
        if benchmark is not None and (benchmark.two_block_rollout or benchmark.three_block_rollout):
            if (benchmark.prediction_frames != sampler_noise.prediction_frames
                    or benchmark.context_frames != self_rollout.observed_frames):
                raise ValueError("Growing-prefix benchmark history must match the observed prefix and block length in self-rollout training.")
        if rt.is_main:
            print(f"[Self rollout] blocks={self_rollout.blocks} | block={sampler_noise.prediction_frames} | sampling_steps={inference_steps}")
    if generated_history is not None and rt.is_main:
        print(
            f"[Generated history] probability={generated_history.probability:g} | "
            f"frames={generated_history.generated_frames} | sampling_steps={generated_history.sampling_steps}"
        )

    flow = FlowSettings.from_train(t_cfg)
    if flow.shared_clip_time and (flow.ctx_aug_prob or sampler_noise is not None or distillation is not None or dmd is not None):
        raise ValueError("train.shared_clip_time requires plain flow matching with df_ctx_aug_prob=0.")

    training_frames = m_cfg.num_frames
    if dmd is not None:
        training_frames = dmd_frames
    elif sampler_noise is not None and sampler_noise.probability == 1.0 and (
        student_sampling_steps is not None or "rollout_context_frames" in t_cfg or three_block_training
    ):
        training_frames = sampler_noise.context_frames + sampler_noise.prediction_frames
    return TrainingPlan(
        seed=seed, batch_size=t_cfg["batch_size"], grad_accum=grad_accum, training_frames=training_frames,
        flow=flow,
        temporal_delta_weight=temporal_delta_weight, temporal_delta_lags=temporal_delta_lags,
        pair_probability=pair_probability, pair_weight=t_cfg.get("counterfactual_weight", 0.1),
        pair_window=pair_window, sampler_noise=sampler_noise, stratified_steps=stratified_steps,
        generated_history=generated_history, self_rollout=self_rollout, distillation=distillation, dmd=dmd_training,
        on_policy_probability=on_policy_euler_probability(cfg.get("distillation")),
        inference_steps=inference_steps, baked_guidance=baked_guidance, effective_dropout=effective_dropout,
        compression=compression,
    )


def build_plan(
    cfg: dict, m_cfg: DiTConfig, rt: RuntimeContext, state: TrainingState, distillation: VelocityDistillation | None,
    *, resuming: bool, resumed_benchmark: dict, resumed_dmd: dict | None, val_batch_size: int,
    compression: CompressionSchedule, effective_dropout: float,
) -> tuple[TrainingPlan, TrainingBenchmark | None]:
    t_cfg = cfg["train"]
    distillation_config = cfg.get("distillation")
    use_dmd = (distillation_config or {}).get("mode") == "dmd"
    three_block_training = t_cfg.get("self_rollout_blocks", 2) == 3 and t_cfg.get("self_rollout_prob", 0) == 1
    if distillation is None:
        inference_steps = distilled_sampling_steps(cfg)
        baked_guidance = distilled_guidance_scale(cfg)
    else:
        inference_steps = distillation.student_sampling_steps
        baked_guidance = distillation.guidance_scale if distillation.mode in ("cfg", "euler") else None
    dmd = None
    if use_dmd:
        if inference_steps != 4:
            raise ValueError("DMD requires a four-step Euler student checkpoint.")
        dmd = build_dmd(distillation_config, state.raw_model, rt, guidance_scale=baked_guidance, student_data=cfg["data"])
        if Path(t_cfg["output_dir"]).resolve() == dmd.checkpoint.parent:
            raise ValueError("train.output_dir must differ from the DMD teacher checkpoint directory.")
        print(
            f"[DMD] teacher={dmd.checkpoint} | weight={dmd.weight:g} | fake_score_lr={dmd.fake_lr:g}"
            f" | fake_updates_per_student_step={dmd.fake_updates_per_student_step}"
        )
    elif resumed_dmd is not None:
        raise ValueError("Resume a DMD checkpoint with its DMD config, or use --init-from to start a new run.")

    with rank_inputs(rt, "benchmark protocol") as inputs:
        evaluation = build_training_benchmark(
            cfg, m_cfg, val_batch_size, rt, state.ema, replay=resumed_benchmark.get("protocol"),
            three_block_training=three_block_training, use_dmd=use_dmd,
            inference_steps=inference_steps, baked_guidance=baked_guidance, effective_dropout=effective_dropout,
        )
        benchmark = evaluation.benchmark if evaluation is not None else None
        inputs["protocol"] = benchmark.protocol if benchmark is not None else None
    plan = _windows(
        cfg, m_cfg, rt, state, benchmark, distillation, dmd, resumed_dmd, resuming=resuming,
        inference_steps=inference_steps, baked_guidance=baked_guidance, three_block_training=three_block_training,
        effective_dropout=effective_dropout, compression=compression,
    )
    return plan, evaluation
