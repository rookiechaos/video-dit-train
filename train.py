import argparse
import contextlib
import math
import time
from itertools import islice
from pathlib import Path

import torch

from src.benchmark_results import write_json
from src.checkpoint import (
    archive_resume_tail, preserve_best_checkpoint, record_training_run, restore_checkpoint,
    save_checkpoint, training_run_id, validate_fresh_training_output,
)
from src.compression_schedule import apply_compression, build_compression_schedule
from src.data import build_dataloader, uses_video_vae
from src.distillation import (
    checkpoint_action_dropout, distilled_guidance_scale, distilled_sampling_steps, load_velocity_distillation,
    on_policy_euler_probability, post_training_sampler, validate_distillation_resume,
)
from src.distributed_inputs import rank_inputs, torchrun_workers
from src.dmd import build_dmd
from src.dmd_training import DMDTraining
from src.guidance import validate_guidance_scale
from src.history_training import build_generated_history, build_student_rollout, generated_history_enabled
from src.logger import MetricLogger, format_training_progress
from src.model import DiTConfig
from src.noise import EULER_STEP_SAMPLERS, build_sampler_aligned_noise
from src.pusht_provenance import capture_checkpoint_sources, score_windows, training_cache_provenance
from src.runtime import (
    RuntimeContext,
    all_reduce_sum,
    cleanup_runtime,
    device_batches,
    dispatch_xla_step,
    get_memory_metrics,
    optimizer_step,
    reduce_gradients,
    setup_runtime,
    sync_device,
)
from src.teacher_evidence import ActionBranchCounts
from src.training_benchmark import build_training_benchmark
from src.training_config import load_recipe_yaml, validate_training_recipe
from src.training_loss import compute_loss, evaluate_val_loss, sample_df_timesteps
from src.training_objectives import counterfactual_pair_loss, parse_temporal_delta_lags
from src.training_resume import (
    capture_exact_training, exact_schedule_steps, exact_training_identity, restore_exact_training,
)
from src.training_setup import build_warmup_cosine_scheduler, initialize_models, training_parent
from src.video_cache import require_matching_video_space, validate_video_cache
from src.training_probes import training_probes
from src.xla_optimizer import XlaAdamW, XlaLRSchedule
from src.xla_profile import XLAProfile


def infinite_batches(loader, sampler, *, consumed_batches: int = 0):
    epoch, skip = divmod(consumed_batches, len(loader)) if consumed_batches else (0, 0)
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        yield from islice(loader, skip, None) if skip else loader
        skip = 0


def main(argv=None, *, tpu_worker: bool = False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    checkpoint_input = parser.add_mutually_exclusive_group()
    checkpoint_input.add_argument("--resume", type=str, help="Restore a training run including optimizer state")
    checkpoint_input.add_argument("--init-from", type=str, help="Warm-start model and EMA weights with a new optimizer")
    parser.add_argument("--microbatch", choices=("4x2", "8x1"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allow-unverified-splits", action="store_true",
                        help="Permit missing parent split evidence for exploratory training")
    parser.add_argument("--gradient-check", choices=("host", "device"))
    parser.add_argument("--profile-warmup-steps", type=int)
    parser.add_argument("--profile-steps", type=int)
    args = parser.parse_args(argv)
    with contextlib.ExitStack() as resources:
        workers = setup_runtime() if torchrun_workers() else None
        if workers is not None:
            resources.callback(cleanup_runtime, workers)
        with rank_inputs(workers, "training recipe") as inputs:
            cfg = _load_recipe(args, parser, tpu_worker=tpu_worker)
            t_cfg = cfg["train"]
            # Worker-local paths can differ. Compare the actual files during the following checks.
            inputs["recipe"] = {
                "model": cfg["model"], "cached": bool(cfg["data"].get("data_dir")), "benchmark": cfg.get("benchmark"),
                "data": {k: v for k, v in cfg["data"].items() if k != "data_dir"},
                "train": {k: v for k, v in t_cfg.items() if k != "output_dir"},
                "distillation": {k: v for k, v in (cfg.get("distillation") or {}).items() if k != "teacher_checkpoint"},
                "resume": bool(args.resume), "init_from": bool(args.init_from),
                "allow_unverified_splits": args.allow_unverified_splits,
            }
        rt = setup_runtime(
            prefer_fp16=t_cfg.get("prefer_fp16", False),
            dist_strategy=t_cfg.get("dist_strategy", "ddp"),
            seed=t_cfg.get("seed", 42),
            sequence_parallel=t_cfg.get("sequence_parallel", "none"),
            sequence_parallel_size=t_cfg.get("sequence_parallel_size", 1),
            ulysses_qkv_pack=t_cfg.get("ulysses_qkv_pack", "torch"),
            accelerator="tpu" if t_cfg.get("device") == "xla" else "auto",
            workers=workers,
        )
        if workers is None:
            resources.callback(cleanup_runtime, rt)
        _train(cfg, args, parser, rt, resources)


def _load_recipe(args: argparse.Namespace, parser: argparse.ArgumentParser, *, tpu_worker: bool) -> dict:
    # Resolve aliases once so legacy manifests and loaded weights share the same parent.
    if args.init_from:
        args.init_from = str(Path(args.init_from).resolve())
    if args.resume:
        args.resume = str(Path(args.resume).resolve())

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = load_recipe_yaml(f)

    if "post_training" in cfg and not (args.init_from or args.resume):
        parser.error("post_training is checkpoint metadata. Remove it or load weights with --init-from or --resume.")
    # A recipe copied from another run cannot establish the loaded weights' sampler.
    cfg.pop("post_training", None)
    validate_training_recipe(cfg, output_override=args.output_dir is not None)
    t_cfg = cfg["train"]
    seed = t_cfg.get("seed", 42)
    device = t_cfg.get("device", "auto")
    gradient_check = args.gradient_check or t_cfg.get("xla_gradient_check", "host")
    if device != "xla" and (any(value is not None for value in (
        args.microbatch, args.gradient_check, args.profile_warmup_steps, args.profile_steps,
    )) or gradient_check == "device"):
        parser.error("Microbatch presets, gradient-check options, and XLA profiling require a TPU config.")
    if args.profile_warmup_steps is not None and (args.profile_steps is None or args.profile_warmup_steps < 0):
        parser.error("--profile-warmup-steps must be non-negative and requires --profile-steps.")
    if args.profile_steps is not None and args.profile_steps < 1:
        parser.error("--profile-steps must be positive.")
    if device == "xla":
        if not tpu_worker:
            parser.error("Start TPU training with scripts/train_tpu.py.")
        if generated_history_enabled(t_cfg):
            parser.error("TPU training does not support EMA generated history.")
        t_cfg["xla_gradient_check"] = gradient_check
    if args.microbatch is not None:
        t_cfg.setdefault("val_batch_size", t_cfg["batch_size"])
        t_cfg["batch_size"], t_cfg["grad_accum"] = map(int, args.microbatch.split("x"))
        # Use the same per-update clip stream as the TPU timing matrix.
        cfg["data"].setdefault("loader_seed", seed)
        cfg["data"]["epoch_clip_multiple"] = t_cfg["batch_size"] * t_cfg["grad_accum"]
        if args.output_dir is None:
            output_dir = Path(t_cfg["output_dir"])
            t_cfg["output_dir"] = str(output_dir.with_name(f"{output_dir.name}_{args.microbatch}"))
    if args.output_dir is not None:
        t_cfg["output_dir"] = str(args.output_dir)
    return cfg


def _train(
    cfg: dict, args: argparse.Namespace, parser: argparse.ArgumentParser,
    rt: RuntimeContext, resources: contextlib.ExitStack,
) -> None:
    t_cfg = cfg["train"]
    seed = t_cfg.get("seed", 42)
    use_generated_history = generated_history_enabled(t_cfg)
    exact_resume = t_cfg.get("resume_mode") == "exact"
    gradient_check = t_cfg.get("xla_gradient_check", "host")
    use_xla = rt.device_type == "xla"
    if exact_resume and (rt.is_dist or rt.world_size != 1 or rt.device_type not in ("cpu", "cuda", "mps")):
        parser.error("Exact resume currently requires single-device CPU, CUDA or MPS training.")

    m_cfg = DiTConfig(**cfg["model"])
    compression = build_compression_schedule(t_cfg, m_cfg)
    compression_scheduled = "qat_start_step" in t_cfg or "vsa_top_k_schedule" in t_cfg
    temporal_delta_weight = validate_guidance_scale(t_cfg.get("temporal_delta_weight", 0.0), "train.temporal_delta_weight")
    temporal_delta_lags = parse_temporal_delta_lags(t_cfg.get("temporal_delta_lags", [1]), m_cfg.num_frames)
    pair_probability = validate_guidance_scale(t_cfg.get("counterfactual_pair_prob", 0.0), "train.counterfactual_pair_prob")
    pair_weight = validate_guidance_scale(t_cfg.get("counterfactual_weight", 0.1), "train.counterfactual_weight")
    if pair_probability > 1:
        raise ValueError("train.counterfactual_pair_prob must be between 0 and 1.")
    if pair_probability and (cfg["data"].get("data_dir") or use_xla):
        raise ValueError("Counterfactual action training requires synthetic blob data on CPU, MPS or CUDA.")
    if pair_probability and m_cfg.action_dropout == 1.0:
        raise ValueError("train.counterfactual_pair_prob requires model.action_dropout below 1 for paired actions.")
    euler_step_sampling = t_cfg.get("euler_step_sampling", "uniform")
    if euler_step_sampling not in EULER_STEP_SAMPLERS:
        raise ValueError("train.euler_step_sampling must be 'uniform' or 'stratified'.")
    self_rollout_blocks = t_cfg.get("self_rollout_blocks", 2)
    three_block_training = self_rollout_blocks == 3 and t_cfg.get("self_rollout_prob", 0.0) == 1.0
    distillation_config = cfg.get("distillation")
    on_policy_probability = on_policy_euler_probability(distillation_config)
    if on_policy_probability and (rt.is_dist or use_xla or use_generated_history or t_cfg.get("self_rollout_prob", 0.0)):
        parser.error("On-policy Euler distillation requires one device and recorded history on CPU, CUDA or MPS.")
    use_dmd = isinstance(distillation_config, dict) and distillation_config.get("mode") == "dmd"
    if isinstance(distillation_config, dict) and "fake_updates_per_student_step" in distillation_config and not use_dmd:
        parser.error("distillation.fake_updates_per_student_step requires DMD.")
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
            parser.error("DMD requires a four-step student via --init-from or a DMD checkpoint via --resume.")
        if use_generated_history or t_cfg.get("self_rollout_prob", 0.0):
            parser.error("DMD generates both blocks internally. Disable the separate history training options.")
    if args.init_from and distillation is not None:
        parser.error("--init-from supports flow matching or DMD. Use --resume for velocity, CFG or Euler distillation.")
    out_dir = Path(t_cfg["output_dir"])
    resolved_output = out_dir.resolve()
    in_place_resume = args.resume is not None and Path(args.resume).resolve().parent == resolved_output
    parent_sources = None
    ctx_aug_prob = float(t_cfg.get("df_ctx_aug_prob", 0.5))
    with rank_inputs(rt, "initial weights and data loaders") as inputs:
        if args.init_from and resolved_output == Path(args.init_from).resolve().parent:
            parser.error("Choose a new output directory when warm-starting weights.")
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
    learning_rate = float(t_cfg["lr"])
    if use_xla and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("TPU training requires a finite, positive train.lr.")
    if not math.isfinite(learning_rate) or learning_rate < 0:
        raise ValueError("Training requires a finite, nonnegative train.lr.")
    optimizer_options = {"capturable": True, "foreach": False} if use_xla else {}
    optimizer_cls = XlaAdamW if gradient_check == "device" else torch.optim.AdamW
    optimizer = optimizer_cls(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        **optimizer_options,
    )
    checkpoint = None
    with rank_inputs(rt if args.resume else None, "resume checkpoint") as inputs:
        if args.resume:
            checkpoint = training_parent(args.resume, rt, inputs)
            require_matching_video_space(cfg["data"], checkpoint["config"], source="Resume checkpoint")
            if rt.is_main and in_place_resume and checkpoint.get("workbench_sha256"):
                training_probes(t_cfg, required=True).require_training_report(Path(args.resume), checkpoint)
            parent_sources = capture_checkpoint_sources(args.resume, checkpoint)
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
    resume_model_config = None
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
        resume_model_config = saved_config.get("model")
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

    inference_steps = student_sampling_steps
    if distillation is None:
        inference_steps = distilled_sampling_steps(cfg)
        baked_guidance = distilled_guidance_scale(cfg)
    grad_accum = int(t_cfg.get("grad_accum", 1))
    if grad_accum < 1:
        raise ValueError("train.grad_accum must be at least 1.")
    dmd = None
    if use_dmd:
        if inference_steps != 4:
            raise ValueError("DMD requires a four-step Euler student checkpoint.")
        dmd = build_dmd(distillation_config, raw_model, rt, guidance_scale=baked_guidance, student_data=cfg["data"])
        if out_dir.resolve() == dmd.checkpoint.parent:
            raise ValueError("train.output_dir must differ from the DMD teacher checkpoint directory.")
        print(
            f"[DMD] teacher={dmd.checkpoint} | weight={dmd.weight:g} | fake_score_lr={dmd.fake_lr:g}"
            f" | fake_updates_per_student_step={dmd.fake_updates_per_student_step}"
        )
    elif resumed_dmd is not None:
        raise ValueError("Resume a DMD checkpoint with its DMD config, or use --init-from to start a new run.")

    with rank_inputs(rt, "benchmark protocol") as inputs:
        evaluation = build_training_benchmark(
            cfg, m_cfg, val_loader.batch_size, rt, ema, replay=resumed_benchmark.get("protocol"),
            three_block_training=three_block_training, use_dmd=use_dmd,
            inference_steps=inference_steps, baked_guidance=baked_guidance, effective_dropout=effective_dropout,
        )
        benchmark = evaluation.benchmark if evaluation is not None else None
        inputs["protocol"] = benchmark.protocol if benchmark is not None else None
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
        if args.resume:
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
        t_cfg, sampler_noise, sampler_options, ema.ema_model, rt, seed,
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

    device_schedule = None
    if gradient_check == "device":
        device_schedule = XlaLRSchedule(scheduler, max_steps - start_step, rt.device)
    profile = None
    profile_warmup = args.profile_warmup_steps if args.profile_warmup_steps is not None else 10
    if args.profile_steps is not None:
        if profile_warmup + args.profile_steps > max_steps - start_step:
            parser.error("The profiling warmup and measurement must fit in the remaining training steps.")

        def count_updates() -> int:
            return int(device_schedule.updates.item()) if device_schedule is not None else scheduler.last_epoch

        profile = XLAProfile(profile_warmup, args.profile_steps, rt, count_updates)
    consumed_batches = start_step * grad_accum if exact_resume else 0
    batch_iter = infinite_batches(
        device_batches(train_loader, rt, batches_per_execution=grad_accum), train_sampler,
        consumed_batches=consumed_batches,
    )
    log_every = int(t_cfg.get("log_every", 10))
    val_every = int(t_cfg.get("val_every", 50))
    val_batches = t_cfg.get("val_batches", 8)
    if val_batches is not None and (type(val_batches) is not int or val_batches < 1):
        raise ValueError("train.val_batches must be a positive integer or null for the full split.")
    save_every = int(t_cfg.get("save_every", 500))
    if min(log_every, val_every, save_every) < 1:
        raise ValueError("Training log, validation, and checkpoint intervals must be positive.")
    shared_clip_time = t_cfg.get("shared_clip_time", False)
    if type(shared_clip_time) is not bool:
        raise ValueError("train.shared_clip_time must be a boolean.")
    if shared_clip_time and (ctx_aug_prob or sampler_noise is not None or distillation is not None or use_dmd):
        raise ValueError("train.shared_clip_time requires plain flow matching with df_ctx_aug_prob=0.")
    max_ctx_noise = float(t_cfg.get("df_max_ctx_noise", 0.15))

    training_frames = m_cfg.num_frames
    if dmd is not None:
        training_frames = dmd_frames
    elif sampler_noise is not None and sampler_noise.probability == 1.0 and (
        student_sampling_steps is not None or "rollout_context_frames" in t_cfg or three_block_training
    ):
        training_frames = sampler_noise.context_frames + sampler_noise.prediction_frames
    teacher = dmd if dmd is not None else distillation
    workbench = None
    probes = training_probes(t_cfg)
    if probes is not None:
        workbench = probes.TrainingWorkbench(
            cfg, val_loader.dataset, rt, unconditional=effective_dropout == 1.0, video_manifest=video_manifest,
        )
    del video_manifest
    with rank_inputs(rt, "training cache") as inputs:
        cache_provenance = training_cache_provenance(
            train_loader.dataset, parents=(parent_sources, teacher.sources if teacher is not None else None),
            benchmark_enabled=evaluation is not None or workbench is not None,
            allow_unverified=args.allow_unverified_splits,
            training_frames=training_frames,
            score_frames=score_windows(benchmark.protocol) if benchmark is not None else (
                m_cfg.num_frames if workbench is not None else None
            ),
        )
        inputs["cache"] = cache_provenance
    del inputs
    if not rt.is_main:
        cache_provenance = None
    if exact_resume:
        exact_identity = exact_training_identity(
            rt, (train_loader.dataset, val_loader.dataset), teacher.teacher_sha256 if teacher is not None else None,
        )
        exact_generators = {
            name: rollout.generator for name, rollout in (("ema_history", generated_history), ("student_history", self_rollout))
            if rollout is not None
        }
        if exact_state is not None:
            restore_exact_training(
                exact_state, saved_config, cfg, rt, exact_generators,
                identity=exact_identity, consumed_batches=consumed_batches,
            )

    # Reject an unusable history source before archiving a previous run or creating output.
    history_verified = False
    if generated_history is not None and generated_history.probability_at(start_step + 1) > 0:
        history_verified = generated_history.verify_ema(ema, branches, inference_steps, baked_guidance)

    with rank_inputs(rt, "training output"):
        if rt.is_main and args.resume:
            best = None
            if evaluation is not None:
                evaluation.restore_best(
                    resumed_benchmark, Path(args.resume), out_dir, m_cfg, resume_model_config or {}, start_step,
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

    patch_tokens_per_frame = (m_cfg.spatial_size // m_cfg.patch_size) ** 2
    local_batch_clips = train_loader.batch_size * grad_accum
    global_batch_clips = local_batch_clips * rt.data_world_size
    global_batch_tokens = global_batch_clips * training_frames * patch_tokens_per_frame
    student_frames = training_frames
    if dmd is not None:
        student_frames = 2 * dmd_block_frames
    elif self_rollout is not None:
        student_frames -= self_rollout.sampler.context_frames
    base_student_forward_tokens = global_batch_clips * student_frames * patch_tokens_per_frame
    pair_forward_tokens_per_micro = 0
    if pair_window is not None:
        pair_frames = pair_window.context_frames + pair_window.prediction_frames
        pair_forward_tokens_per_micro = 2 * train_loader.batch_size * rt.data_world_size * pair_frames * patch_tokens_per_frame
    data_batch = slice(rt.data_rank * local_batch_clips, (rt.data_rank + 1) * local_batch_clips)
    active_compression = compression.target

    model.train()
    for step in range(start_step + 1, max_steps + 1):
        if (generated_history is not None and not history_verified and step > start_step + 1
                and generated_history.probability_at(step) > 0):
            history_verified = generated_history.verify_ema(ema, branches, inference_steps, baked_guidance)
        if compression_scheduled:
            stage = compression.at(step)
            if stage != active_compression:
                apply_compression(raw_model, stage)
                apply_compression(ema.ema_model, stage)
                if dmd is not None:
                    apply_compression(dmd.fake_model, stage)
                active_compression = stage
        run_validation = step % val_every == 0 or step == max_steps
        run_benchmark = benchmark is not None and (step % benchmark.every == 0 or step == max_steps)
        save_step = run_benchmark or step % save_every == 0 or step == max_steps
        if profile is not None:
            profile.begin_step()
        log_train_step = step % log_every == 0 or step == start_step + 1
        measure_step = not use_xla or log_train_step
        if measure_step:
            sync_device(rt)
            t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        if dmd is not None:
            dmd_training.begin_step()
        on_policy_count = torch.zeros((), dtype=torch.long, device=rt.device) if on_policy_probability and log_train_step else None
        aligned_clips = None
        generated_clips = 0
        if sampler_noise is not None and log_train_step and (use_xla or rt.is_main):
            aligned_clips = torch.zeros((), dtype=torch.long, device=rt.device)
        step_seed = (seed + step * 1_000_003) % (1 << 64)
        euler_totals = None
        temporal_delta_totals = None
        if temporal_delta_weight and log_train_step:
            temporal_delta_totals = torch.zeros(1 + len(temporal_delta_lags), device=rt.device, dtype=torch.float32)
        if stratified_steps:
            grid_generator = torch.Generator(device="cpu").manual_seed((step_seed + 173) % (1 << 64))
            grid_indices, grid_selected = sampler_noise.stratified_batch(global_batch_clips, generator=grid_generator)
            grid_indices, grid_selected = grid_indices[data_batch], grid_selected[data_batch]
            if log_train_step:
                euler_totals = torch.zeros((2, sampler_noise.sampling_steps), dtype=torch.float32, device=rt.device)
        paired_micros = None
        pair_flow_total = pair_effect_total = 0.0
        if pair_window is not None:
            # All ranks follow the same auxiliary-forward schedule.
            pair_selection = torch.Generator(device="cpu").manual_seed((step_seed + 911) % (1 << 64))
            paired_micros = (torch.rand(grad_accum, generator=pair_selection, device="cpu") < pair_probability).tolist()

        for micro_idx in range(grad_accum):
            batch = next(batch_iter)
            x0 = batch["latent"]
            actions = batch["action"]
            if training_frames < m_cfg.num_frames:
                x0 = x0[:, :, :training_frames]
                actions = actions[:, :training_frames]
            x0 = x0.to(rt.device, non_blocking=True)
            actions = actions.to(rt.device, non_blocking=True)
            prepared_noise = None
            generated_context = None
            history_cache = None
            euler_step_stats = None
            if sampler_noise is not None:
                if student_sampling_steps is None:
                    timesteps = sample_df_timesteps(
                        x0.shape[0], x0.shape[2], rt.device, ctx_aug_prob, max_ctx_noise
                    )
                else:
                    timesteps = x0.new_zeros((x0.shape[0], training_frames), dtype=torch.float32)
                if stratified_steps:
                    batch_size = train_loader.batch_size
                    micro = slice(micro_idx * batch_size, (micro_idx + 1) * batch_size)
                    indices, selected = grid_indices[micro], grid_selected[micro]
                    prepared_noise = sampler_noise.apply(timesteps, step_indices=indices, selected=selected)
                    if euler_totals is not None:
                        euler_step_stats = (indices.masked_fill(~selected, -1).to(rt.device), euler_totals)
                else:
                    prepared_noise = sampler_noise.apply(timesteps)
                if aligned_clips is not None:
                    frame_mask = prepared_noise[1]
                    aligned_clips += (~frame_mask[:, 0]).sum()
                if generated_history is not None:
                    generated_context = generated_history.generate(x0, actions, prepared_noise[1], step=step)
                    if generated_context is not None:
                        generated_clips += generated_context.indices.numel()
                if self_rollout is not None:
                    history_cache = self_rollout.history_cache(raw_model, x0, actions)
                    generated_clips += x0.shape[0]

            is_last_micro = (micro_idx == grad_accum - 1)
            sync_ctx = model.no_sync() if rt.is_dist and not use_xla and not is_last_micro else contextlib.nullcontext()

            with sync_ctx:
                if dmd is not None:
                    loss = dmd_training.student_loss(raw_model, x0, actions, log=log_train_step)
                else:
                    loss = compute_loss(
                        model, x0, actions, rt.dtype, ctx_aug_prob, max_ctx_noise,
                        shared_clip_time=shared_clip_time,
                        distillation=distillation, prepared_noise=prepared_noise, generated_context=generated_context,
                        history_cache=history_cache, temporal_delta_weight=temporal_delta_weight,
                        temporal_delta_lags=temporal_delta_lags, temporal_delta_totals=temporal_delta_totals,
                        euler_step_stats=euler_step_stats,
                        on_policy_count=on_policy_count, branches=branches,
                    )
                    if paired_micros is not None and paired_micros[micro_idx]:
                        pair_seed = (step_seed + 912 + micro_idx * rt.data_world_size + rt.data_rank) % (1 << 64)
                        pair_generator = torch.Generator(device="cpu").manual_seed(pair_seed)
                        observed = pair_window.context_frames
                        prefix = batch["latent"][:, :, :observed].to(rt.device, non_blocking=True)
                        future_shape = (*prefix.shape[:2], pair_window.prediction_frames, *prefix.shape[3:])
                        noise = torch.randn(future_shape, generator=pair_generator, device="cpu", dtype=prefix.dtype).to(rt.device)
                        pair = counterfactual_pair_loss(
                            model, prefix, batch["action"][:, :observed], noise,
                            dtype=rt.dtype, generator=pair_generator,
                        )
                        loss = loss + pair.flow + pair_weight * pair.effect
                        if log_train_step:
                            pair_flow_total = pair_flow_total + pair.flow.detach()
                            pair_effect_total = pair_effect_total + pair.effect.detach()
                loss = loss / grad_accum
                rt.scaler.scale(loss).backward()
                if log_train_step:
                    step_loss = step_loss + loss.detach()

        if dmd is not None:
            dmd_metrics = dmd_training.finish_step(log=log_train_step)

        rt.scaler.unscale_(optimizer)
        reduce_gradients(optimizer, rt)
        if rt.dist_strategy == "fsdp":
            grad_norm = model.clip_grad_norm_(max_norm=1.0)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # An optimizer step can advance the scheduler and EMA without learning from this batch.
        if device_schedule is not None:
            finite = torch.isfinite(grad_norm)
            rate = device_schedule.rate()
            contributes = (grad_norm > 0) & torch.isfinite(rate) & (rate > 0)
            optimizer.step_if_finite(finite, rate)
            device_schedule.advance(finite)
            ema.update(model, step, rt, finite=finite, global_batch_clips=global_batch_clips)
            updated = finite
        else:
            # Materialize the reduced, clipped gradients together with the norm on XLA.
            dispatch_xla_step(rt)
            gnorm_val = profile.float_grad_norm(grad_norm) if profile is not None else float(grad_norm)
            finite_grad = math.isfinite(gnorm_val)
            # Half the smallest FP32 subnormal still rounds to zero under round-to-nearest-even.
            fp32 = torch.finfo(torch.float32)
            rate = optimizer.param_groups[0]["lr"]
            contributes = gnorm_val > 0 and 0.5 * fp32.tiny * fp32.eps < rate <= fp32.max
            scale_before = rt.scaler.get_scale()
            if finite_grad:
                optimizer_step(optimizer, rt)
            rt.scaler.update()

            updated = finite_grad and rt.scaler.get_scale() >= scale_before
            if updated:
                scheduler.step()
                ema.update(model, step, rt, global_batch_clips=global_batch_clips)
        # Both opposite-action branches keep their actions and have their own supervised flow loss.
        num_paired = sum(paired_micros) if paired_micros is not None else 0
        paired_clips = 2 * num_paired * train_loader.batch_size
        branches.finish_step(
            local_batch_clips + paired_clips, success=updated, ema_due=step % ema.update_every == 0,
            contributes=contributes,
        )

        if measure_step:
            sync_device(rt)
            dt = time.perf_counter() - t0
        else:
            dispatch_xla_step(rt)

        metrics = {}
        if log_train_step:
            if device_schedule is not None:
                gnorm_val = float(grad_norm)
                finite_grad = math.isfinite(gnorm_val)
                updates = device_schedule.sync_host()
                # Reuse the synchronized count instead of transferring another device scalar.
                lr_now = device_schedule.rates[updates - int(finite_grad)]
            else:
                lr_now = rate
            elapsed = max(dt, 1e-6)
            data_tok_s = round(global_batch_tokens / elapsed, 1)
            counterfactual_forward_tokens = num_paired * pair_forward_tokens_per_micro
            student_forward_tokens = base_student_forward_tokens + counterfactual_forward_tokens
            # Every data replica has the same microbatch sizes and pair schedule.
            # Sequence ranks see the same clips and must contribute only once.
            losses = [step_loss]
            if num_paired:
                losses.extend((pair_flow_total / num_paired, pair_effect_total / num_paired))
            values = torch.stack(losses).float()
            if rt.sequence_rank:
                values.zero_()
            means = (all_reduce_sum(values, rt) / rt.data_world_size).tolist()
            metrics.update({
                "train_loss": round(means[0], 6),
                "grad_norm": round(gnorm_val, 4) if finite_grad else -1.0,
                "lr": lr_now,
                "step_time_ms": round(dt * 1000.0, 2),
                "data_tokens": global_batch_tokens,
                "data_tokens_per_sec": data_tok_s,
                "tokens_per_sec": data_tok_s,
                "student_training_forward_tokens": student_forward_tokens,
                "student_training_forward_tokens_per_sec": round(student_forward_tokens / elapsed, 1),
                **get_memory_metrics(rt),
            })
            if aligned_clips is not None:
                metrics["sampler_aligned_clip_fraction"] = round(aligned_clips.item() / local_batch_clips, 6)
            if generated_history is not None:
                metrics["generated_history_clip_fraction"] = round(generated_clips / local_batch_clips, 6)
                if "generated_history_prob_schedule" in t_cfg:
                    metrics["generated_history_target_probability"] = generated_history.probability_at(step)
            if on_policy_count is not None:
                metrics["on_policy_euler_clip_fraction"] = round(on_policy_count.item() / local_batch_clips, 6)
            if self_rollout is not None:
                metrics["self_rollout_clip_fraction"] = round(generated_clips / local_batch_clips, 6)
                metrics["self_rollout_blocks"] = self_rollout.blocks
            if temporal_delta_totals is not None:
                if rt.sequence_rank:
                    temporal_delta_totals.zero_()
                loss_sum, *pairs = all_reduce_sum(temporal_delta_totals, rt).tolist()
                metrics["temporal_delta_loss"] = round(loss_sum / global_batch_clips, 6)
                metrics["temporal_delta_pair_counts"] = list(map(int, pairs))
            if euler_totals is not None:
                if rt.sequence_rank:
                    euler_totals.zero_()
                counts, loss_sums = all_reduce_sum(euler_totals, rt).tolist()
                metrics["euler_step_counts"] = list(map(int, counts))
                metrics["euler_step_velocity_mse"] = [
                    round(loss_sum / count, 6) if count and math.isfinite(loss_sum) else None
                    for count, loss_sum in zip(counts, loss_sums, strict=True)
                ]
            if paired_micros is not None:
                metrics["counterfactual_pair_fraction"] = round(num_paired / grad_accum, 6)
                metrics["counterfactual_forward_tokens"] = counterfactual_forward_tokens
                if num_paired:
                    metrics["counterfactual_flow_loss"] = round(means[1], 6)
                    metrics["counterfactual_effect_loss"] = round(means[2], 6)
            if compression_scheduled:
                metrics["train_quantization"] = active_compression.quantization
                if active_compression.vsa_top_k is not None:
                    metrics["train_vsa_top_k"] = active_compression.vsa_top_k
            if dmd is not None:
                metrics.update(dmd_metrics)

        if profile is not None:
            profile.end_step(synchronize=run_validation or save_step)
            profile_result = profile.report(tokens_per_update=global_batch_tokens)
            if profile_result is not None:
                if rt.is_main:
                    profile_result.update({
                        "step_first": step - args.profile_steps + 1,
                        "step_last": step,
                        "gradient_check": gradient_check,
                        "batch_size": train_loader.batch_size,
                        "grad_accum": grad_accum,
                        "effective_batch_size": local_batch_clips * rt.data_world_size,
                    })
                    write_json(out_dir / "xla_profile.json", profile_result)
                    print(f"[XLA Profile] Saved {out_dir / 'xla_profile.json'}")
                profile = None

        benchmark_result = None
        probe_report = None
        run_probes = save_step and workbench is not None
        if save_step:
            evidence = branches.snapshot(inference_steps, baked_guidance)
        if run_validation or run_benchmark or run_probes:
            with compression.benchmark(step, raw_model, ema.ema_model):
                if run_validation:
                    val_loss, val_ema_loss = evaluate_val_loss(
                        model, ema, val_loader, rt, ctx_aug_prob, max_ctx_noise, max_batches=val_batches,
                        unconditional=effective_dropout == 1.0, shared_clip_time=shared_clip_time,
                    )
                    metrics["val_loss"] = round(val_loss, 6)
                    if val_ema_loss is not None:
                        metrics["val_ema_loss"] = round(val_ema_loss, 6)
                if run_benchmark:
                    benchmark_result = evaluation.evaluate(model, ema, rt, evidence=evidence)
                    metrics.update(benchmark_result.metrics)
                if run_probes:
                    probe_report = workbench.evaluate(
                        ema.ema_model, step, run_id, inherited_dropout=ema.inherited_dropout(),
                    )
                    if cfg["data"].get("data_dir"):
                        # Match the offline evaluator's field order for byte-identical recovery.
                        manifest_sha = (cache_provenance or {}).get("current_manifest_sha256")
                        if manifest_sha is not None:
                            probe_report["cache_manifest_sha256"] = manifest_sha
                        probe_report["training_split_verified"] = (cache_provenance or {}).get("verified", False)
                    metrics.update(probe_report["metrics"])

        if metrics:
            logger.log(step, metrics)
            if rt.is_main:
                print(format_training_progress(step, max_steps, metrics))

        if save_step:
            if device_schedule is not None and not log_train_step:
                device_schedule.sync_host()
            checkpoint_path = out_dir / f"ckpt_{step:06d}.pt"
            if distillation is not None and checkpoint_path.resolve() == distillation.checkpoint:
                raise ValueError("Student checkpoint would overwrite the teacher. Choose a different train.output_dir.")

            benchmark_state = None
            if evaluation is not None:
                benchmark_state = evaluation.checkpoint_state(checkpoint_path, step, benchmark_result)
            dmd_state = dmd_training.state_dict() if dmd is not None else None
            exact_checkpoint = None
            if exact_resume:
                exact_checkpoint = capture_exact_training(
                    rt, exact_generators, identity=exact_identity, schedule_steps=schedule_steps,
                    consumed_batches=step * grad_accum,
                )
            save_checkpoint(
                checkpoint_path, model, ema, optimizer, scheduler, rt, step, cfg,
                benchmark=benchmark_state, dmd=dmd_state, exact_training=exact_checkpoint,
                workbench_sha256=probes.report_digest(probe_report) if probe_report else None,
                cache_provenance=cache_provenance, effective_action_dropout=effective_dropout,
                **evidence,
                distillation_identity=distillation.identity if distillation is not None else None, run_id=run_id,
            )
            if rt.is_main:
                if evaluation is not None:
                    evaluation.write_reports(
                        checkpoint_path, step, benchmark_result, rt, m_cfg.quantization, cache_provenance=cache_provenance,
                    )
                if probe_report is not None:
                    write_json(checkpoint_path.with_suffix(".workbench.json"), probe_report)
                    print(f"[Workbench] {probes.render_training_report(out_dir, verify_weights=False)}")
                print(f"[Checkpoint] Saved step {step} -> {checkpoint_path}")


if __name__ == "__main__":
    main()
