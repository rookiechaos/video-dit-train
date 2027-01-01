"""Construct the training session, validate its parents and bind the data before writing output."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from torch.utils.data import DataLoader, Sampler

from src.checkpoint import (
    archive_resume_tail,
    preserve_best_checkpoint,
    record_training_run,
    restore_checkpoint,
    training_run_id,
    validate_fresh_training_output,
)
from src.compression_schedule import build_compression_schedule
from src.core.config import FlowSettings
from src.core.runtime import RuntimeContext
from src.data import build_dataloader, uses_video_vae
from src.distributed_inputs import rank_inputs
from src.evaluation.validation import dit_validation_protocol
from src.history_training import generated_history_enabled
from src.logger import MetricLogger
from src.models.dit import DiTConfig
from src.objectives.distillation import (
    checkpoint_action_dropout,
    distilled_guidance_scale,
    distilled_sampling_steps,
    load_velocity_distillation,
    on_policy_euler_probability,
    post_training_sampler,
    validate_distillation_resume,
)
from src.data.pusht_provenance import (
    CheckpointSources,
    capture_checkpoint_sources,
    score_windows,
    training_cache_provenance,
)
from src.teacher_evidence import ActionBranchCounts
from src.training.models import initialize_models, training_parent
from src.training.optimizer import build_optimizer
from src.training.plan import TrainingPlan, build_plan
from src.training.scheduler import build_warmup_cosine_scheduler
from src.training.state import TrainingOptionError, TrainingOptions, TrainingState
from src.training_benchmark import TrainingBenchmark
from src.training_probes import training_probes
from src.training_resume import (
    exact_schedule_steps,
    exact_training_identity,
    restore_exact_training,
)
from src.data.video_cache import require_matching_video_space, validate_video_cache
from src.xla_optimizer import XlaLRSchedule


@dataclass
class TrainingInputs:
    train_loader: DataLoader
    train_sampler: Sampler | None
    val_loader: DataLoader
    video_manifest: dict | None
    parent_sources: CheckpointSources | None
    in_place_resume: bool


@dataclass
class ResumeMetadata:
    benchmark: dict
    dmd: dict | None
    exact_state: dict | None
    saved_config: dict | None
    validation: dict | None


@dataclass
class TrainingSession:
    cfg: dict
    rt: RuntimeContext
    state: TrainingState
    plan: TrainingPlan
    inputs: TrainingInputs
    evaluation: TrainingBenchmark | None
    probes: ModuleType | None
    workbench: Any
    validation_protocol: dict
    cache_provenance: dict | None
    logger: MetricLogger

    @property
    def out_dir(self) -> Path:
        return Path(self.cfg["train"]["output_dir"])


def _load_teacher(cfg, m_cfg, rt, args):
    t_cfg = cfg["train"]
    use_generated_history = generated_history_enabled(t_cfg)
    exact_resume = t_cfg.get("resume_mode") == "exact"
    use_xla = rt.device_type == "xla"
    if exact_resume and (rt.is_dist or rt.world_size != 1 or rt.device_type not in ("cpu", "cuda", "mps")):
        raise TrainingOptionError("Exact resume currently requires single-device CPU, CUDA or MPS training.")

    temporal_delta_weight = t_cfg.get("temporal_delta_weight", 0.0)
    pair_probability = t_cfg.get("counterfactual_pair_prob", 0.0)
    if pair_probability and (cfg["data"].get("data_dir") or use_xla):
        raise ValueError("Counterfactual action training requires synthetic blob data on CPU, MPS or CUDA.")
    if pair_probability and m_cfg.action_dropout == 1.0:
        raise ValueError("train.counterfactual_pair_prob requires model.action_dropout below 1 for paired actions.")
    distillation_config = cfg.get("distillation")
    on_policy_probability = on_policy_euler_probability(distillation_config)
    if on_policy_probability and (rt.is_dist or use_xla or use_generated_history or t_cfg.get("self_rollout_prob", 0.0)):
        raise TrainingOptionError("On-policy Euler distillation requires one device and recorded history on CPU, CUDA or MPS.")
    use_dmd = isinstance(distillation_config, dict) and distillation_config.get("mode") == "dmd"
    if isinstance(distillation_config, dict) and "fake_updates_per_student_step" in distillation_config and not use_dmd:
        raise TrainingOptionError("distillation.fake_updates_per_student_step requires DMD.")
    with rank_inputs(rt, "teacher") as inputs:
        distillation = load_velocity_distillation(
            None if use_dmd else distillation_config, m_cfg, rt, student_data=cfg["data"],
        )
        inputs["teacher"] = distillation.identity if distillation is not None else None
        if use_xla:
            # The TPU launcher reads the recipe before the XLA workers join.
            inputs["recipe"] = cfg
    if (temporal_delta_weight or pair_probability) and (distillation is not None or use_dmd):
        raise ValueError("Temporal delta and counterfactual objectives require flow-matching training.")
    if use_dmd:
        if not (args.init_from or args.resume):
            raise TrainingOptionError("DMD requires a four-step student via --init-from or a DMD checkpoint via --resume.")
        if use_generated_history or t_cfg.get("self_rollout_prob", 0.0):
            raise TrainingOptionError("DMD generates both blocks internally. Disable the separate history training options.")
    if args.init_from and distillation is not None:
        raise TrainingOptionError("--init-from supports flow matching or DMD. Use --resume for velocity, CFG or Euler distillation.")
    return distillation, use_dmd


def _initialize(cfg, m_cfg, rt, args, distillation, use_dmd):
    t_cfg = cfg["train"]
    seed = t_cfg.get("seed", 42)
    use_generated_history = generated_history_enabled(t_cfg)
    exact_resume = t_cfg.get("resume_mode") == "exact"
    out_dir = Path(t_cfg["output_dir"])
    resolved_output = out_dir.resolve()
    in_place_resume = args.resume is not None and Path(args.resume).resolve().parent == resolved_output
    parent_sources = None
    ctx_aug_prob = FlowSettings.from_train(t_cfg).ctx_aug_prob
    with rank_inputs(rt, "initial weights and data loaders") as inputs:
        if args.init_from and resolved_output == Path(args.init_from).resolve().parent:
            raise TrainingOptionError("Choose a new output directory when warm-starting weights.")
        if rt.is_main and not in_place_resume:
            validate_fresh_training_output(resolved_output)
        init_state = training_parent(args.init_from, rt, inputs) if args.init_from else None
        if init_state is not None:
            require_matching_video_space(cfg["data"], init_state["config"], source="Warm-start checkpoint")
            parent_sources = capture_checkpoint_sources(args.init_from, init_state)
        if distillation is not None and resolved_output == distillation.checkpoint.parent:
            raise ValueError("train.output_dir must differ from the teacher checkpoint directory.")
        train_loader, train_sampler = build_dataloader(cfg, m_cfg, rt, split="train", exact_resume=exact_resume)
        val_loader, _ = build_dataloader(cfg, m_cfg, rt, split="val", exact_resume=exact_resume)
        video_manifest = validate_video_cache(cfg["data"], m_cfg) if uses_video_vae(cfg["data"]) else None
        # Full-clip temporal convolutions mix future RGB frames into the prefix.
        # This applies even with evaluation disabled and for implicit Euler windows.
        if video_manifest is not None and (
            ctx_aug_prob or t_cfg.get("df_sampler_match_prob") or use_generated_history
            or t_cfg.get("self_rollout_prob") or use_dmd
            or (distillation is not None and distillation.mode == "euler")
        ):
            raise ValueError(
                "History-conditioned training cannot use full-clip Video VAE latents. "
                "Their history may contain future frames. Encode observed prefixes separately, "
                "or use full-clip training with df_ctx_aug_prob=0 and no sampler alignment or rollouts."
            )
        inputs["dataset_sizes"] = [len(train_loader.dataset), len(val_loader.dataset)]
    if init_state is not None:
        validate_distillation_resume(init_state, None)
        if (inherited := post_training_sampler(init_state)) is not None:
            cfg["post_training"] = inherited
    student_sampling_steps = distillation.student_sampling_steps if distillation is not None else None
    baked_guidance = None
    if distillation is not None and distillation.mode in ("cfg", "euler"):
        baked_guidance = distillation.guidance_scale
    if student_sampling_steps is not None:
        cfg["distillation"] = {
            **cfg["distillation"],
            "teacher_sampling_steps": distillation.teacher_sampling_steps,
            "guidance_scale": baked_guidance,
            "init_from_teacher": distillation.init_from_teacher,
        }

    raw_model, model, ema = initialize_models(
        m_cfg, t_cfg, rt, seed=seed, init_state=init_state, resuming=args.resume is not None,
        distillation=distillation,
    )
    effective_dropout = 0.0 if use_dmd else m_cfg.action_dropout
    if distillation is not None:
        effective_dropout = distillation.effective_action_dropout
    branches = ActionBranchCounts(
        rt, effective_dropout, distilling_sampler=student_sampling_steps is not None or baked_guidance is not None,
    )
    if init_state is not None:
        branches.inherit(init_state, warm_start=True)
        ema.initial_dropout = checkpoint_action_dropout(init_state, "ema" if init_state.get("ema") else "model")
        del init_state
        if rt.is_main:
            print(f"[Warm start] Loaded model and EMA weights from {args.init_from}")
    data = TrainingInputs(train_loader, train_sampler, val_loader, video_manifest, parent_sources, in_place_resume)
    return data, raw_model, model, ema, branches, effective_dropout


def _restore(cfg, rt, args, data, raw_model, model, ema, branches, compression, distillation):
    t_cfg = cfg["train"]
    out_dir = Path(t_cfg["output_dir"])
    in_place_resume = data.in_place_resume
    exact_resume = t_cfg.get("resume_mode") == "exact"
    optimizer = build_optimizer(model, t_cfg, rt)
    previous_validation = None
    checkpoint = None
    with rank_inputs(rt if args.resume else None, "resume checkpoint") as inputs:
        if args.resume:
            checkpoint = training_parent(args.resume, rt, inputs)
            require_matching_video_space(cfg["data"], checkpoint["config"], source="Resume checkpoint")
            if rt.is_main and in_place_resume and checkpoint.get("workbench_sha256"):
                training_probes(t_cfg, required=True).require_training_report(Path(args.resume), checkpoint)
            data.parent_sources = capture_checkpoint_sources(args.resume, checkpoint)
        run_id = training_run_id(
            out_dir, in_place=in_place_resume, source_id=checkpoint.get("run_id") if checkpoint else None,
        ) if rt.is_main else None
    max_steps = int(t_cfg["max_steps"])
    schedule_steps = exact_schedule_steps(checkpoint, max_steps) if exact_resume else max_steps
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=int(t_cfg.get("warmup_steps", 100)),
        max_steps=schedule_steps,
    )

    start_step = 0
    resumed_benchmark = {}
    resumed_dmd = None
    exact_state = None
    saved_config = None
    if checkpoint is not None:
        validate_distillation_resume(checkpoint, distillation)
        if distillation is None and (inherited := post_training_sampler(checkpoint)) is not None:
            cfg["post_training"] = inherited
        start_step = restore_checkpoint(
            checkpoint, model, ema, optimizer, scheduler, rt, inherit_ema_interval="ema_update_every" not in t_cfg,
            train_config=t_cfg,
        )
        ema.initial_dropout = checkpoint_action_dropout(checkpoint, "ema")
        resumed_benchmark = checkpoint.get("benchmark") or {}
        resumed_dmd = checkpoint.get("dmd")
        saved_config = checkpoint.get("config", {})
        if exact_resume:
            exact_state = checkpoint["exact_training"]
        previous_validation = checkpoint.get("validation")
        if exact_resume and "validation" in checkpoint and not isinstance(previous_validation, dict):
            raise ValueError("Invalid DiT validation protocol.")
        # Counts for a different sampler cannot qualify a newly distilled student.
        if (distilled_sampling_steps(saved_config), distilled_guidance_scale(saved_config)) == (
            distilled_sampling_steps(cfg), distilled_guidance_scale(cfg),
        ):
            branches.inherit(checkpoint)
        del checkpoint
        if rt.is_main:
            print(f"[Resume] Restored model, EMA & optimizer at step {start_step}")

    if max_steps <= start_step:
        raise ValueError(f"train.max_steps must exceed the starting step ({start_step}).")

    gradient_check = t_cfg.get("xla_gradient_check", "host")
    device_schedule = None
    if gradient_check == "device":
        device_schedule = XlaLRSchedule(scheduler, max_steps - start_step, rt.device)
    state = TrainingState(
        raw_model=raw_model, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler, branches=branches,
        run_id=run_id, step=start_step, active_compression=compression.target, schedule_steps=schedule_steps,
        device_schedule=device_schedule, consumed_batches=start_step * t_cfg.get("grad_accum", 1) if exact_resume else 0,
    )
    return state, ResumeMetadata(resumed_benchmark, resumed_dmd, exact_state, saved_config, previous_validation)


def _bind_inputs(cfg, m_cfg, rt, args, data, state, plan, evaluation, previous):
    t_cfg = cfg["train"]
    train_loader, val_loader = data.train_loader, data.val_loader
    teacher = plan.teacher
    benchmark = evaluation.benchmark if evaluation is not None else None
    workbench = None
    probes = training_probes(t_cfg)
    if probes is not None:
        workbench = probes.TrainingWorkbench(
            cfg, val_loader.dataset, rt, unconditional=plan.effective_dropout == 1.0, video_manifest=data.video_manifest,
        )
    with rank_inputs(rt, "training cache") as inputs:
        cache_provenance = training_cache_provenance(
            train_loader.dataset, parents=(data.parent_sources, teacher.sources if teacher is not None else None),
            benchmark_enabled=evaluation is not None or workbench is not None,
            allow_unverified=args.allow_unverified_splits,
            training_frames=plan.training_frames,
            score_frames=score_windows(benchmark.protocol) if benchmark is not None else (
                m_cfg.num_frames if workbench is not None else None
            ),
        )
        inputs["cache"] = cache_provenance
        validation = dit_validation_protocol(val_loader, cache_provenance=cache_provenance, **plan.validation_options)
        inputs["validation"] = validation

    if t_cfg.get("resume_mode") == "exact":
        state.exact_identity = exact_training_identity(
            rt, (train_loader.dataset, val_loader.dataset), teacher.teacher_sha256 if teacher is not None else None,
        )
        state.exact_generators = {
            name: rollout.generator
            for name, rollout in (("ema_history", plan.generated_history), ("student_history", plan.self_rollout))
            if rollout is not None
        }
        if previous.exact_state is not None:
            restore_exact_training(
                previous.exact_state, previous.saved_config, cfg, rt, state.exact_generators,
                identity=state.exact_identity, consumed_batches=state.consumed_batches,
                saved_validation=previous.validation, current_validation=validation,
            )
    return probes, workbench, validation, cache_provenance if rt.is_main else None


def _open_output(cfg, m_cfg, rt, args, data, state, evaluation, previous, resources):
    out_dir = Path(cfg["train"]["output_dir"])
    max_steps = cfg["train"]["max_steps"]
    start_step, run_id = state.step, state.run_id
    in_place_resume = data.in_place_resume
    resume_model_config = (previous.saved_config or {}).get("model")
    with rank_inputs(rt, "training output"):
        if rt.is_main and args.resume:
            best = None
            if evaluation is not None:
                evaluation.restore_best(
                    previous.benchmark, Path(args.resume), out_dir, m_cfg, resume_model_config or {}, start_step,
                )
                if evaluation.best is not None:
                    best = preserve_best_checkpoint(out_dir, evaluation.best)
            if in_place_resume:
                archive, best = archive_resume_tail(
                    out_dir, Path(args.resume), start_step=start_step, max_steps=max_steps, best_benchmark=best,
                )
                if archive is not None:
                    print(f"[Resume] Archived checkpoints after step {start_step} -> {archive}")
            if evaluation is not None:
                evaluation.best = best
        logger = MetricLogger(
            out_dir, rt, resume_step=start_step if in_place_resume else None,
            new_run=not in_place_resume,
        )
        resources.callback(logger.close)
        if not in_place_resume and run_id is not None:
            record_training_run(out_dir, run_id, rt)
    return logger


def prepare_training(
    cfg: dict, rt: RuntimeContext, args: TrainingOptions, resources: ExitStack,
) -> TrainingSession:
    """Check all inputs and exact replay constraints before archiving an existing run."""
    m_cfg = DiTConfig(**cfg["model"])
    compression = build_compression_schedule(cfg["train"], m_cfg)
    distillation, use_dmd = _load_teacher(cfg, m_cfg, rt, args)
    data, raw_model, model, ema, branches, dropout = _initialize(cfg, m_cfg, rt, args, distillation, use_dmd)
    state, previous = _restore(cfg, rt, args, data, raw_model, model, ema, branches, compression, distillation)
    plan, evaluation = build_plan(
        cfg, m_cfg, rt, state, distillation, resuming=args.resume is not None,
        resumed_benchmark=previous.benchmark, resumed_dmd=previous.dmd, val_batch_size=data.val_loader.batch_size,
        compression=compression, effective_dropout=dropout,
    )
    previous.dmd = None
    probes, workbench, validation, provenance = _bind_inputs(cfg, m_cfg, rt, args, data, state, plan, evaluation, previous)
    if plan.generated_history is not None and plan.generated_history.probability_at(state.step + 1) > 0:
        state.history_verified = plan.generated_history.verify_ema(ema, branches, plan.inference_steps, plan.baked_guidance)
    if args.profile_steps is not None:
        if args.profile_warmup + args.profile_steps > cfg["train"]["max_steps"] - state.step:
            raise TrainingOptionError("The profiling warmup and measurement must fit in the remaining training steps.")
    logger = _open_output(cfg, m_cfg, rt, args, data, state, evaluation, previous, resources)
    return TrainingSession(cfg, rt, state, plan, data, evaluation, probes, workbench, validation, provenance, logger)
