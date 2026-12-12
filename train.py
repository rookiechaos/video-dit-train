import argparse
import contextlib
import math
import os
import time
from itertools import islice
from pathlib import Path
from pickle import UnpicklingError
import yaml
import torch
import torch.nn.functional as F

from src.benchmark import (
    BENCHMARK_DATA_IDENTITY_VERSION, BENCHMARK_PROTOCOL_VERSION, benchmark_required_horizon,
    build_quality_benchmark, resolve_benchmark_selection,
)
from src.benchmark_results import benchmark_record, write_json
from src.checkpoint import (
    archive_resume_tail, preserve_best_checkpoint, read_checkpoint, restore_checkpoint, save_checkpoint,
    validate_fresh_training_output,
)
from src.compression_schedule import apply_compression, build_compression_schedule
from src.data import build_benchmark_dataset, build_dataloader
from src.distillation import (
    VelocityDistillation, distilled_guidance_scale, distilled_sampling_steps,
    euler_distillation_target, load_velocity_distillation, on_policy_euler_inputs, on_policy_euler_probability,
)
from src.dmd import build_dmd
from src.dmd_rollout import generate_dmd_rollout
from src.ema import EMAModel
from src.guidance import DEFAULT_CFG_GUIDANCE_SCALE, cfg_velocity, validate_guidance_scale
from src.history_training import GeneratedContext, build_generated_history, build_student_rollout, generated_history_enabled
from src.logger import MetricLogger
from src.model import CausalVideoDiT, CausalVideoDiTBlock, DiTConfig, TemporalKVCache, sample_action_drop_mask
from src.noise import EULER_STEP_SAMPLERS, build_sampler_aligned_noise
from src.pusht_provenance import checkpoint_run_dir, training_cache_provenance
from src.runtime import (
    all_reduce_sum,
    cleanup_runtime,
    device_batches,
    dispatch_xla_step,
    get_memory_metrics,
    model_initialization_rng,
    optimizer_step,
    reduce_gradients,
    setup_runtime,
    sync_device,
    wrap_model,
)
from src.training_objectives import counterfactual_pair_loss, parse_temporal_delta_lags, temporal_delta_loss
from src.training_resume import (
    capture_exact_training, exact_schedule_steps, exact_training_identity, restore_exact_training,
)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1
):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def sample_df_timesteps(
    batch_size: int,
    num_frames: int,
    device: torch.device,
    ctx_aug_prob: float,
    max_ctx_noise: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    gen_dev = torch.device("cpu") if generator is not None else device
    z = torch.randn((batch_size, num_frames), device=gen_dev, generator=generator)
    t = torch.sigmoid(z)

    if num_frames > 1 and ctx_aug_prob > 0.0:
        aug_mask = torch.rand((batch_size,), device=gen_dev, generator=generator) < ctx_aug_prob
        if gen_dev.type == "xla":
            # Keep the history augmentation graph fixed-shape for XLA compilation.
            lengths = torch.randint(1, num_frames, (batch_size, 1), device=gen_dev)
            prefix = aug_mask[:, None] & (torch.arange(num_frames, device=gen_dev) < lengths)
            history_times = torch.rand_like(t) * max_ctx_noise
            t = torch.where(prefix, history_times, t)
        else:
            for b in torch.nonzero(aug_mask, as_tuple=True)[0]:
                k = int(torch.randint(1, num_frames, (1,), device=gen_dev, generator=generator).item())
                t[b, :k] = torch.rand((k,), device=gen_dev, generator=generator) * max_ctx_noise

    return t.to(device)


def _velocity_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    frame_mask: torch.Tensor | None,
    reduction: str,
) -> torch.Tensor:
    if frame_mask is None:
        return F.mse_loss(prediction, target, reduction=reduction)

    residual = (prediction - target).masked_fill(~frame_mask[:, None, :, None, None], 0.0)
    return _reduce_masked_error(residual.square(), frame_mask, reduction)


def _reduce_masked_error(squared_error: torch.Tensor, frame_mask: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "none":
        return squared_error
    if reduction == "sum":
        return squared_error.sum()
    if reduction != "mean":
        raise ValueError(f"Unsupported MSE reduction: {reduction}")
    frame_error = squared_error.mean(dim=(1, 3, 4))
    # Each clip keeps the same weight even when it supervises fewer frames.
    return (frame_error.sum(dim=1) / frame_mask.sum(dim=1)).mean()


@torch.no_grad()
def _record_euler_step_mse(
    prediction: torch.Tensor, target: torch.Tensor, frame_mask: torch.Tensor,
    step_indices: torch.Tensor, totals: torch.Tensor,
) -> None:
    squared = _velocity_mse(prediction, target, frame_mask, "none")
    per_clip = squared.mean(dim=(1, 3, 4)).sum(dim=1) / frame_mask.sum(dim=1)
    selected = step_indices[:, None] == torch.arange(totals.shape[1], device=step_indices.device)
    totals[0].add_(selected.sum(dim=0))
    totals[1].add_(torch.where(selected, per_clip[:, None], 0.0).sum(dim=0))


def compute_loss(
    model: torch.nn.Module,
    x0: torch.Tensor,
    actions: torch.Tensor,
    dtype: torch.dtype,
    ctx_aug_prob: float,
    max_ctx_noise: float,
    generator: torch.Generator | None = None,
    *,
    distillation: VelocityDistillation | None = None,
    reduction: str = "mean",
    prepared_noise: tuple[torch.Tensor, torch.Tensor] | None = None,
    generated_context: GeneratedContext | None = None,
    history_cache: TemporalKVCache | None = None,
    temporal_delta_weight: float = 0.0,
    temporal_delta_lags: tuple[int, ...] = (1,),
    euler_step_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    on_policy_count: torch.Tensor | None = None,
) -> torch.Tensor:
    B, _, T, _, _ = x0.shape
    if generator is not None:
        x1 = torch.randn(x0.shape, device="cpu", dtype=x0.dtype, generator=generator).to(x0.device)
    else:
        x1 = torch.randn_like(x0)

    if prepared_noise is None:
        t = sample_df_timesteps(B, T, x0.device, ctx_aug_prob, max_ctx_noise, generator=generator)
        frame_mask = None
    else:
        t, frame_mask = prepared_noise
    t_view = t.view(B, 1, T, 1, 1)

    xt = (1.0 - t_view) * x0 + t_view * x1
    on_policy = None
    if distillation is not None and distillation.on_policy_euler_prob:
        if frame_mask is None or generated_context is not None or history_cache is not None:
            raise ValueError("On-policy Euler distillation requires aligned noise and recorded history.")
        xt, on_policy = on_policy_euler_inputs(
            model, xt, x1, t, actions, frame_mask, probability=distillation.on_policy_euler_prob,
            sampling_steps=distillation.student_sampling_steps, dtype=dtype,
        )
        if on_policy_count is not None:
            on_policy_count.add_(on_policy.sum())
    # Augment student conditioning while keeping training targets and teacher inputs unchanged.
    student_xt = generated_context.replace(xt) if generated_context is not None else xt
    with torch.amp.autocast(device_type=x0.device.type, dtype=dtype, enabled=dtype != torch.float32):
        if history_cache is not None:
            future = slice(history_cache.frames, None)
            v_pred = model(student_xt[:, :, future], t[:, future], actions[:, future], history_cache=history_cache)
        elif distillation is None:
            v_pred = model(student_xt, t, actions)
        else:
            cfg_distillation = distillation.mode == "cfg"
            euler_distillation = distillation.mode == "euler"
            drop_mask = sample_action_drop_mask(actions, distillation.effective_action_dropout)
            with torch.no_grad():
                if cfg_distillation:
                    v_teacher = cfg_velocity(distillation.teacher, xt, t, actions, distillation.guidance_scale)
                elif euler_distillation:
                    if frame_mask is None:
                        raise ValueError("Euler distillation requires a sampler-aligned forecast window.")
                    v_teacher = euler_distillation_target(
                        distillation.teacher, xt, t, actions, drop_mask, frame_mask, distillation.teacher_sampling_steps
                    )
                else:
                    v_teacher = distillation.teacher(xt, t, actions, action_drop_mask=drop_mask)
            v_pred = model(student_xt, t, actions, action_drop_mask=drop_mask)

    v_pred = v_pred.float()
    if history_cache is not None:
        x0, x1, xt = x0[:, :, future], x1[:, :, future], xt[:, :, future]
        t = t[:, future]
        frame_mask = frame_mask[:, future]
    if distillation is None or history_cache is not None:
        target = (x1 - x0).float()
        if euler_step_stats is not None:
            _record_euler_step_mse(v_pred, target, frame_mask, *euler_step_stats)
        loss = _velocity_mse(v_pred, target, frame_mask, reduction)
        if temporal_delta_weight:
            loss = loss + temporal_delta_weight * temporal_delta_loss(xt, t, v_pred, x0, frame_mask, lags=temporal_delta_lags)
        return loss

    target = v_teacher.float()
    if euler_step_stats is not None:
        _record_euler_step_mse(v_pred, target, frame_mask, *euler_step_stats)
    if distillation.weight == 1.0:
        return _velocity_mse(v_pred, target, frame_mask, reduction)
    if on_policy is not None:
        # The clean interpolation target is defined only on samples drawn from that interpolation.
        teacher_error = _velocity_mse(v_pred, target, frame_mask, "none")
        flow_error = _velocity_mse(v_pred, (x1 - x0).float(), frame_mask, "none")
        weights = torch.where(on_policy, 1.0, distillation.weight)[:, None, None, None, None]
        return _reduce_masked_error(torch.lerp(flow_error, teacher_error, weights), frame_mask, reduction)
    teacher_loss = _velocity_mse(v_pred, target, frame_mask, reduction)
    flow_loss = _velocity_mse(v_pred, (x1 - x0).float(), frame_mask, reduction)
    return (1.0 - distillation.weight) * flow_loss + distillation.weight * teacher_loss


@torch.no_grad()
def evaluate_val_loss(
    model: torch.nn.Module,
    ema: EMAModel,
    val_loader,
    rt,
    ctx_aug_prob: float,
    max_ctx_noise: float,
    max_batches: int = 8,
) -> tuple[float, float | None]:
    if max_batches < 1:
        raise ValueError("train.val_batches must be at least 1.")
    was_training = model.training
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(2026 + rt.data_rank)
    evaluate_ema = ema.ema_model is not None and rt.dist_strategy != "fsdp"

    total_loss = 0.0
    total_ema_loss = 0.0
    num_samples = 0
    # The unshuffled DistributedSampler appends duplicates to equalize forward counts.
    local_sample_count = len(range(rt.data_rank, len(val_loader.dataset), rt.data_world_size)) if rt.is_dist else None

    for batch in islice(val_loader, max_batches):
        x0 = batch["latent"].to(rt.device, non_blocking=True)
        actions = batch["action"].to(rt.device, non_blocking=True)
        valid_samples = x0.shape[0]
        if local_sample_count is not None:
            valid_samples = min(valid_samples, local_sample_count - num_samples)

        gen_state = gen.get_state()
        loss = compute_loss(
            model, x0, actions, rt.dtype, ctx_aug_prob, max_ctx_noise, generator=gen, reduction="none"
        )
        total_loss += loss[:valid_samples].flatten(1).mean(1).sum().item()

        if evaluate_ema:
            gen.set_state(gen_state)
            ema_loss = compute_loss(
                ema.ema_model, x0, actions, rt.dtype, ctx_aug_prob, max_ctx_noise, generator=gen, reduction="none"
            )
            total_ema_loss += ema_loss[:valid_samples].flatten(1).mean(1).sum().item()

        num_samples += valid_samples

    if rt.is_dist:
        dtype = torch.float32 if rt.device_type == "xla" else torch.float64
        stats = torch.tensor([total_loss, total_ema_loss, num_samples], device=rt.device, dtype=dtype)
        if rt.sequence_rank:
            stats.zero_()
        total_loss, total_ema_loss, num_samples = all_reduce_sum(stats, rt).tolist()

    model.train(was_training)
    if num_samples == 0:
        raise ValueError("Validation selected no samples.")
    return total_loss / num_samples, total_ema_loss / num_samples if evaluate_ema else None


def infinite_batches(loader, sampler, *, consumed_batches: int = 0):
    epoch, skip = divmod(consumed_batches, len(loader)) if consumed_batches else (0, 0)
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        yield from islice(loader, skip, None) if skip else loader
        skip = 0


def _apply_dmd_fake_update(dmd, optimizer, scaler) -> tuple[float, bool]:
    scaler.unscale_(optimizer)
    norm = float(torch.nn.utils.clip_grad_norm_(dmd.fake_model.parameters(), max_norm=1.0))
    finite = math.isfinite(norm)
    scale_before = scaler.get_scale()
    if finite:
        scaler.step(optimizer)
    scaler.update()
    return norm, finite and scaler.get_scale() >= scale_before


def _benchmark_model_settings(config: DiTConfig) -> tuple[str, tuple[str, int, int] | None]:
    if config.spatial_attention == "dense":
        return config.quantization, None
    tiles_per_side = config.spatial_size // config.patch_size // config.vsa_tile_size
    vsa_budget = (config.vsa_backend, config.vsa_tile_size, config.vsa_top_k or tiles_per_side**2)
    return config.quantization, vsa_budget


def main(argv=None, *, tpu_worker: bool = False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    checkpoint_input = parser.add_mutually_exclusive_group()
    checkpoint_input.add_argument("--resume", type=str, help="Restore a training run including optimizer state")
    checkpoint_input.add_argument("--init-from", type=str, help="Warm-start model and EMA weights with a new optimizer")
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if "post_training" in cfg and not (args.init_from or args.resume):
        parser.error("post_training is checkpoint metadata. Remove it or load weights with --init-from or --resume.")
    # A recipe copied from another run cannot establish the loaded weights' sampler.
    cfg.pop("post_training", None)
    t_cfg = cfg["train"]
    seed = int(t_cfg.get("seed", 42))
    use_generated_history = generated_history_enabled(t_cfg)
    resume_mode = t_cfg.get("resume_mode", "restart_stream")
    if resume_mode not in ("restart_stream", "exact"):
        parser.error("train.resume_mode must be 'restart_stream' or 'exact'.")
    exact_resume = resume_mode == "exact"
    device = t_cfg.get("device", "auto")
    if device not in ("auto", "xla"):
        parser.error("train.device must be 'auto' or 'xla'.")
    if device == "xla":
        if not tpu_worker:
            parser.error("Start TPU training with scripts/train_tpu.py.")
        if use_generated_history:
            parser.error("TPU training does not support EMA generated history.")
    rt = setup_runtime(
        prefer_fp16=bool(t_cfg.get("prefer_fp16", False)),
        dist_strategy=str(t_cfg.get("dist_strategy", "ddp")),
        seed=seed,
        sequence_parallel=t_cfg.get("sequence_parallel", "none"),
        sequence_parallel_size=t_cfg.get("sequence_parallel_size", 1),
        ulysses_qkv_pack=t_cfg.get("ulysses_qkv_pack", "torch"),
        accelerator="tpu" if device == "xla" else "auto",
    )
    use_xla = rt.device_type == "xla"
    if exact_resume and (rt.is_dist or rt.world_size != 1 or rt.device_type not in ("cpu", "cuda", "mps")):
        parser.error("Exact resume currently requires single-device CPU, CUDA or MPS training.")

    m_cfg = DiTConfig.from_mapping(cfg["model"])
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
    distillation = load_velocity_distillation(None if use_dmd else distillation_config, m_cfg, rt)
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
    if args.init_from and resolved_output == Path(args.init_from).resolve().parent:
        parser.error("Choose a new output directory when warm-starting weights.")
    in_place_resume = args.resume is not None and Path(args.resume).resolve().parent == resolved_output
    if rt.is_main and not in_place_resume:
        validate_fresh_training_output(resolved_output)
    init_state = read_checkpoint(args.init_from) if args.init_from else None
    if init_state is not None:
        source_cfg = init_state["config"]
        cfg["post_training"] = {
            "sampling_steps": distilled_sampling_steps(source_cfg),
            "guidance_scale": distilled_guidance_scale(source_cfg),
        }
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
    if distillation is not None and out_dir.resolve() == distillation.checkpoint.parent:
        raise ValueError("train.output_dir must differ from the teacher checkpoint directory.")

    train_loader, train_sampler = build_dataloader(cfg, m_cfg, rt, split="train", exact_resume=exact_resume)
    val_loader, _ = build_dataloader(cfg, m_cfg, rt, split="val", exact_resume=exact_resume)

    with model_initialization_rng(rt, seed):
        raw_model = CausalVideoDiT(m_cfg)
    if init_state is not None:
        from_dense = source_cfg.get("model", {}).get("spatial_attention", "dense") == "dense"
        raw_model.load_warm_start(init_state["model"], from_dense=from_dense)
    if student_sampling_steps is not None and distillation.init_from_teacher and args.resume is None:
        try:
            raw_model.load_warm_start(
                distillation.teacher.state_dict(), from_dense=distillation.teacher.cfg.spatial_attention == "dense",
            )
        except RuntimeError as exc:
            raise ValueError("Euler warm-start needs matching teacher and student weights. Set init_from_teacher to false to train a different architecture.") from exc
    if rt.is_main:
        params_m = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(
            f"[Init] device={rt.device} | dtype={rt.dtype} | strategy={rt.dist_strategy} "
            f"(world={rt.world_size}) | params={params_m:.2f}M"
        )
        if rt.sequence_parallel_size > 1:
            print(f"[Sequence parallel] {rt.sequence_parallel} | group={rt.sequence_parallel_size} | data replicas={rt.data_world_size}")
        if rt.sequence_parallel == "ulysses":
            print(f"[Ulysses] QKV packing={rt.ulysses_qkv_pack}")
        if m_cfg.spatial_attention == "vsa":
            print(f"[VSA] backend={m_cfg.vsa_backend} | tile={m_cfg.vsa_tile_size} | top_k={m_cfg.vsa_top_k or 'all'}")
        if m_cfg.quantization != "none":
            print(f"[QAT] fake quantization={m_cfg.quantization}")
        if distillation is not None:
            guidance = f" | scale={baked_guidance:g}" if baked_guidance is not None else ""
            step_schedule = ""
            if student_sampling_steps is not None:
                step_schedule = f" | Euler steps={distillation.teacher_sampling_steps}->{student_sampling_steps}"
            print(
                f"[Distillation] teacher={distillation.checkpoint} | "
                f"weights={distillation.weights_key} | mode={distillation.mode}{guidance}{step_schedule} "
                f"| weight={distillation.weight:g}"
            )

    ema_update_every = int(t_cfg.get("ema_update_every", 10 if rt.dist_strategy == "fsdp" else 1))
    ema = EMAModel(
        unwrapped_model=raw_model,
        rt=rt,
        decay=float(t_cfg.get("ema_decay", 0.9999)),
        warmup_steps=int(t_cfg.get("warmup_steps", 100)),
        update_every=ema_update_every,
        half_life_clips=t_cfg.get("ema_half_life_clips"),
    )
    if init_state is not None:
        if ema.ema_model is not None:
            ema.ema_model.load_warm_start(init_state.get("ema") or init_state["model"], from_dense=from_dense)
        del init_state
        if rt.is_main:
            print(f"[Warm start] Loaded model and EMA weights from {args.init_from}")

    raw_model.set_sequence_parallel(rt)
    if ema.ema_model is not None and rt.dist_strategy != "fsdp":
        ema.ema_model.set_sequence_parallel(rt)
    model = wrap_model(raw_model, rt, block_cls=CausalVideoDiTBlock)
    learning_rate = float(t_cfg["lr"])
    if use_xla and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("TPU training requires a finite, positive train.lr.")
    optimizer_options = {"capturable": True, "foreach": False} if use_xla else {}
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        **optimizer_options,
    )
    checkpoint = read_checkpoint(args.resume) if args.resume else None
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
        start_step = restore_checkpoint(checkpoint, model, ema, optimizer, scheduler, rt)
        resumed_benchmark = checkpoint.get("benchmark") or {}
        resumed_dmd = checkpoint.get("dmd")
        saved_config = checkpoint.get("config", {})
        if exact_resume:
            exact_state = checkpoint["exact_training"]
        resume_model_config = saved_config.get("model")
        if distillation is None:
            if saved_config.get("post_training") is not None:
                cfg["post_training"] = saved_config["post_training"]
            elif distilled_sampling_steps(saved_config) is not None or distilled_guidance_scale(saved_config) is not None:
                cfg["post_training"] = {
                    "sampling_steps": distilled_sampling_steps(saved_config),
                    "guidance_scale": distilled_guidance_scale(saved_config),
                }
        del checkpoint
        if rt.is_main:
            print(f"[Resume] Restored model, EMA & optimizer at step {start_step}")

    inference_steps = student_sampling_steps
    if distillation is None:
        inference_steps = distilled_sampling_steps(cfg)
        baked_guidance = distilled_guidance_scale(cfg)
    dmd = None
    if use_dmd:
        if inference_steps != 4:
            raise ValueError("DMD requires a four-step Euler student checkpoint.")
        dmd = build_dmd(distillation_config, raw_model, rt, guidance_scale=baked_guidance)
        if out_dir.resolve() == dmd.checkpoint.parent:
            raise ValueError("train.output_dir must differ from the DMD teacher checkpoint directory.")
        dmd_optimizer = torch.optim.AdamW(
            dmd.fake_model.parameters(), lr=dmd.fake_lr, betas=(0.9, 0.95),
            weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        )
        dmd_scaler = torch.amp.GradScaler("cuda", enabled=rt.device_type == "cuda" and rt.dtype == torch.float16)
        if args.resume:
            if not isinstance(resumed_dmd, dict) or resumed_dmd.get("identity") != dmd.identity:
                raise ValueError("DMD resume requires matching teacher and score settings. Use --init-from for a new run.")
            dmd.fake_model.load_state_dict(resumed_dmd["fake_model"])
            dmd_optimizer.load_state_dict(resumed_dmd["optimizer"])
            if scaler_state := resumed_dmd.get("scaler"):
                dmd_scaler.load_state_dict(scaler_state)
            del resumed_dmd
        print(
            f"[DMD] teacher={dmd.checkpoint} | weight={dmd.weight:g} | fake_score_lr={dmd.fake_lr:g}"
            f" | fake_updates_per_student_step={dmd.fake_updates_per_student_step}"
        )
    elif resumed_dmd is not None:
        raise ValueError("Resume a DMD checkpoint with its DMD config, or use --init-from to start a new run.")
    benchmark_config = cfg.get("benchmark")
    benchmark_data = val_loader.dataset
    replay_protocol = None
    if isinstance(benchmark_config, dict) and benchmark_config.get("enabled") is True:
        if three_block_training:
            benchmark_config = {"three_block_rollout": True, **benchmark_config}
        replay_protocol = resumed_benchmark.get("protocol")
        if replay_protocol is not None and any(
            flag in benchmark_config and benchmark_config[flag] is not replay_protocol.get(flag, False)
            for flag in ("two_block_rollout", "three_block_rollout")
        ):
            # Changing the history policy starts a new protocol and checkpoint selection.
            replay_protocol = None
        if use_dmd and replay_protocol is None:
            benchmark_config = {"two_block_rollout": True, **benchmark_config}
        if replay_protocol is not None and "counterfactual" in benchmark_config:
            replay_protocol = {**replay_protocol, "counterfactual": benchmark_config["counterfactual"]}
        if baked_guidance is not None or inference_steps is not None:
            mode = "distilled" if baked_guidance is not None else "conditional"
            scale = baked_guidance if baked_guidance is not None else 1.0
            requested_mode = benchmark_config.get("guidance_mode", mode)
            requested_scale = validate_guidance_scale(
                benchmark_config.get("guidance_scale", scale), "benchmark.guidance_scale"
            )
            if requested_mode != mode or requested_scale != scale:
                raise ValueError(f"The student benchmark uses guidance_mode={mode} at scale {scale:g}.")
            sampler_settings = {"guidance_mode": mode, "guidance_scale": scale}
            if inference_steps is not None:
                sampler_settings["sampling_steps"] = inference_steps
            benchmark_config = {**benchmark_config, **sampler_settings}
            if replay_protocol is not None and any(
                replay_protocol.get(key) != value for key, value in sampler_settings.items()
            ):
                replay_protocol = {**replay_protocol, "version": max(2, replay_protocol["version"]), **sampler_settings}
        elif benchmark_config.get("guidance_mode") == "distilled":
            raise ValueError("Training-time distilled benchmark mode requires active CFG distillation.")
        elif replay_protocol is not None and replay_protocol.get("guidance_mode") == "distilled":
            mode = benchmark_config.get("guidance_mode", "conditional")
            replay_protocol = {
                **replay_protocol,
                "version": max(2, replay_protocol["version"]),
                "guidance_mode": mode,
                "guidance_scale": benchmark_config.get("guidance_scale", DEFAULT_CFG_GUIDANCE_SCALE if mode == "cfg" else 1.0),
            }
        options = replay_protocol if replay_protocol is not None else benchmark_config
        benchmark_data = build_benchmark_dataset(
            cfg, m_cfg, "val", benchmark_required_horizon(options), options.get("context_frames", 4)
        )
    benchmark = build_quality_benchmark(
        benchmark_config, benchmark_data, m_cfg, train_loader.batch_size,
        protocol=replay_protocol, upgrade_protocol=True,
    )
    benchmark_protocol = benchmark.protocol if benchmark is not None else None
    selection = None
    saved_selection = None
    if benchmark_protocol is not None:
        selection = resolve_benchmark_selection(benchmark_config, benchmark_protocol)
        if selection["weights"] == "ema" and (
            rt.world_size != 1 or rt.dist_strategy == "fsdp" or ema.ema_model is None
        ):
            raise ValueError("Training-time EMA benchmark selection requires one device with an on-device EMA.")
        if any(key in benchmark_config for key in ("selection_weights", "selection_metric")):
            saved_selection = selection
    sampler_options = benchmark_protocol or benchmark_config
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
        if benchmark_protocol is not None and any(
            benchmark_protocol.get(flag) for flag in ("two_block_rollout", "three_block_rollout")
        ):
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
    best_benchmark = None
    previous_protocol = resumed_benchmark.get("protocol")
    if (previous_protocol is not None and previous_protocol.get("version") == BENCHMARK_DATA_IDENTITY_VERSION
            and previous_protocol.get("three_block_rollout") is True):
        previous_protocol = {**previous_protocol, "version": BENCHMARK_PROTOCOL_VERSION}
    if (rt.is_main and benchmark_protocol is not None and benchmark_protocol == previous_protocol
            and resumed_benchmark.get("best")):
        previous_best = resumed_benchmark["best"]
        previous_selection = resumed_benchmark.get("selection") or resolve_benchmark_selection({}, previous_protocol)
        resume_path = Path(args.resume).resolve()
        best_path = resume_path.parent / previous_best["checkpoint"]
        if previous_best.get("sha256") and not best_path.is_file():
            # A rollback archives later checkpoints while pinned snapshots stay in the run.
            best_path = checkpoint_run_dir(resume_path) / previous_best["checkpoint"]
        active_settings = _benchmark_model_settings(m_cfg)
        resume_settings = _benchmark_model_settings(DiTConfig.from_mapping(resume_model_config or {}))
        same_settings = active_settings == resume_settings and selection == previous_selection
        if same_settings and active_settings != ("none", None) and best_path.resolve() != resume_path:
            try:
                # A best checkpoint may come from an earlier stage with different model settings.
                best_config = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)["config"]["model"]
                same_settings = _benchmark_model_settings(DiTConfig.from_mapping(best_config)) == active_settings
            except (OSError, RuntimeError, KeyError, TypeError, ValueError, EOFError, UnpicklingError):
                same_settings = False
        if same_settings and best_path.is_file():
            best_benchmark = {**previous_best, "checkpoint": os.path.relpath(best_path.resolve(), out_dir.resolve())}
            if saved_selection is not None:
                best_benchmark["weights"] = selection["weights"]

    grad_accum = int(t_cfg.get("grad_accum", 1))
    if grad_accum < 1:
        raise ValueError("train.grad_accum must be at least 1.")
    if exact_resume and max_steps < 1:
        raise ValueError("Exact resume requires train.max_steps of at least 1.")
    consumed_batches = start_step * grad_accum if exact_resume else 0
    batch_iter = infinite_batches(
        device_batches(train_loader, rt, batches_per_execution=grad_accum), train_sampler,
        consumed_batches=consumed_batches,
    )
    log_every = int(t_cfg.get("log_every", 10))
    val_every = int(t_cfg.get("val_every", 50))
    val_batches = int(t_cfg.get("val_batches", 8))
    if val_batches < 1:
        raise ValueError("train.val_batches must be at least 1.")
    save_every = int(t_cfg.get("save_every", 500))
    if min(log_every, val_every, save_every) < 1:
        raise ValueError("Training log, validation, and checkpoint intervals must be positive.")
    ctx_aug_prob = float(t_cfg.get("df_ctx_aug_prob", 0.5))
    max_ctx_noise = float(t_cfg.get("df_max_ctx_noise", 0.15))

    teacher = dmd if dmd is not None else distillation
    teacher_path = teacher.checkpoint if teacher is not None else None
    effective_dropout = 0.0 if dmd is not None else m_cfg.action_dropout
    if distillation is not None:
        effective_dropout = distillation.effective_action_dropout
    cache_provenance = None
    if rt.is_main:
        cache_provenance = training_cache_provenance(
            train_loader.dataset, parents=(args.resume, args.init_from, teacher_path),
        )
    if exact_resume:
        exact_identity = exact_training_identity(
            rt, (train_loader.dataset, val_loader.dataset), teacher_path,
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

    if best_benchmark is not None and max_steps > start_step:
        best_benchmark = preserve_best_checkpoint(out_dir, best_benchmark)
    if in_place_resume and rt.is_main:
        archive, best_benchmark = archive_resume_tail(
            out_dir, Path(args.resume), start_step=start_step, max_steps=max_steps, best_benchmark=best_benchmark,
        )
        if archive is not None:
            print(f"[Resume] Archived checkpoints after step {start_step} -> {archive}")
    logger = MetricLogger(
        out_dir, rt, resume_step=start_step if in_place_resume and max_steps > start_step else None,
        new_run=not in_place_resume,
    )

    training_frames = m_cfg.num_frames
    if dmd is not None:
        training_frames = dmd_frames
    elif sampler_noise is not None and sampler_noise.probability == 1.0 and (
        student_sampling_steps is not None or "rollout_context_frames" in t_cfg or three_block_training
    ):
        training_frames = sampler_noise.context_frames + sampler_noise.prediction_frames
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
        log_train_step = step % log_every == 0 or step == start_step + 1
        measure_step = not use_xla or log_train_step
        if measure_step:
            sync_device(rt)
            t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        if dmd is not None:
            dmd_optimizer.zero_grad(set_to_none=True)
            dmd_fake_loss = 0.0
            fake_score_batches = [] if dmd.fake_updates_per_student_step > 1 else None
        on_policy_count = torch.zeros((), dtype=torch.long, device=rt.device) if on_policy_probability and log_train_step else None
        aligned_clips = None
        generated_clips = 0
        if sampler_noise is not None and log_train_step and (use_xla or rt.is_main):
            aligned_clips = torch.zeros((), dtype=torch.long, device=rt.device)
        step_seed = (seed + step * 1_000_003) % (1 << 64)
        euler_totals = None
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
                    observed = x0[:, :, :dmd_context_frames]
                    noise = torch.randn_like(x0[:, :, dmd_context_frames:])
                    first_step, second_step = torch.randint(inference_steps, (2,), device="cpu").tolist()
                    generated = generate_dmd_rollout(
                        raw_model, observed, actions, noise, block_frames=dmd_block_frames, sampling_steps=inference_steps,
                        dtype=rt.dtype, gradient_steps=(first_step, second_step),
                    )
                    loss, fake_loss = dmd.losses(generated, observed, actions)
                    dmd_scaler.scale(fake_loss / grad_accum).backward()
                    if fake_score_batches is not None:
                        fake_score_batches.append((generated.detach(), observed.detach(), actions.detach()))
                    if log_train_step:
                        dmd_fake_loss += float(fake_loss.detach()) / grad_accum
                    loss = loss * dmd.weight
                else:
                    loss = compute_loss(
                        model, x0, actions, rt.dtype, ctx_aug_prob, max_ctx_noise,
                        distillation=distillation, prepared_noise=prepared_noise, generated_context=generated_context,
                        history_cache=history_cache, temporal_delta_weight=temporal_delta_weight,
                        temporal_delta_lags=temporal_delta_lags, euler_step_stats=euler_step_stats,
                        on_policy_count=on_policy_count,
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
                            pair_flow_total += float(pair.flow.detach())
                            pair_effect_total += float(pair.effect.detach())
                loss = loss / grad_accum
                rt.scaler.scale(loss).backward()
                if use_xla:
                    if log_train_step:
                        step_loss = step_loss + loss.detach()
                else:
                    step_loss += loss.item()

        if dmd is not None:
            fake_grad_norm, fake_updated = _apply_dmd_fake_update(dmd, dmd_optimizer, dmd_scaler)
            fake_updates = int(fake_updated)
            for _ in range(1, dmd.fake_updates_per_student_step):
                dmd_optimizer.zero_grad(set_to_none=True)
                for generated, observed, actions in fake_score_batches:
                    fake_loss = dmd.fake_loss(generated, observed, actions)
                    dmd_scaler.scale(fake_loss / grad_accum).backward()
                    if log_train_step:
                        dmd_fake_loss += float(fake_loss.detach()) / grad_accum
                fake_grad_norm, fake_updated = _apply_dmd_fake_update(dmd, dmd_optimizer, dmd_scaler)
                fake_updates += int(fake_updated)

        rt.scaler.unscale_(optimizer)
        reduce_gradients(optimizer, rt)
        if rt.dist_strategy == "fsdp":
            grad_norm = model.clip_grad_norm_(max_norm=1.0)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Materialize the reduced, clipped gradients together with the norm on XLA.
        dispatch_xla_step(rt)
        gnorm_val = float(grad_norm)
        finite_grad = math.isfinite(gnorm_val)
        scale_before = rt.scaler.get_scale()
        if finite_grad:
            optimizer_step(optimizer, rt)
        rt.scaler.update()

        if finite_grad and rt.scaler.get_scale() >= scale_before:
            scheduler.step()
            ema.update(model, step, rt, global_batch_clips=global_batch_clips)

        if measure_step:
            sync_device(rt)
            dt = time.perf_counter() - t0
        else:
            dispatch_xla_step(rt)

        metrics = {}
        if log_train_step:
            elapsed = max(dt, 1e-6)
            data_tok_s = round(global_batch_tokens / elapsed, 1)
            num_paired = sum(paired_micros) if paired_micros is not None else 0
            counterfactual_forward_tokens = num_paired * pair_forward_tokens_per_micro
            student_forward_tokens = base_student_forward_tokens + counterfactual_forward_tokens
            lr_now = scheduler.get_last_lr()[0]
            metrics.update({
                "train_loss": round(float(step_loss), 6),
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
                    metrics["counterfactual_flow_loss"] = round(pair_flow_total / num_paired, 6)
                    metrics["counterfactual_effect_loss"] = round(pair_effect_total / num_paired, 6)
            if compression_scheduled:
                metrics["train_quantization"] = active_compression.quantization
                if active_compression.vsa_top_k is not None:
                    metrics["train_vsa_top_k"] = active_compression.vsa_top_k
            if dmd is not None:
                metrics["dmd_fake_score_loss"] = round(dmd_fake_loss / dmd.fake_updates_per_student_step, 6)
                metrics["dmd_fake_grad_norm"] = round(fake_grad_norm, 4) if math.isfinite(fake_grad_norm) else -1.0
                metrics["dmd_fake_score_updates"] = fake_updates

        benchmark_result = None
        if run_validation or run_benchmark:
            with compression.benchmark(step, raw_model, ema.ema_model):
                if run_validation:
                    val_loss, val_ema_loss = evaluate_val_loss(
                        model, ema, val_loader, rt, ctx_aug_prob, max_ctx_noise, max_batches=val_batches
                    )
                    metrics["val_loss"] = round(val_loss, 6)
                    if val_ema_loss is not None:
                        metrics["val_ema_loss"] = round(val_ema_loss, 6)
                if run_benchmark:
                    benchmark_model = ema.ema_model if selection["weights"] == "ema" else model
                    benchmark_result = benchmark.evaluate_cases(benchmark_model, rt)
                    metrics.update(benchmark_result.metrics)

        if metrics:
            logger.log(step, metrics)
            if rt.is_main:
                msg = f"step {step:05d}/{max_steps}"
                if "train_loss" in metrics:
                    msg += (
                        f" | loss={metrics['train_loss']:.4f} | gnorm={metrics['grad_norm']:.2f} "
                        f"| data tok/s={metrics['data_tokens_per_sec']:.0f}"
                    )
                    if "peak_mem_mb" in metrics:
                        msg += f" | peak mem={metrics['peak_mem_mb']:.0f} MiB"
                    elif "current_mem_mb" in metrics:
                        msg += f" | current mem={metrics['current_mem_mb']:.0f} MiB"
                    if "sampler_aligned_clip_fraction" in metrics:
                        msg += f" | aligned={metrics['sampler_aligned_clip_fraction']:.0%}"
                    if "generated_history_clip_fraction" in metrics:
                        msg += f" | generated_history={metrics['generated_history_clip_fraction']:.0%}"
                    if "self_rollout_clip_fraction" in metrics:
                        msg += f" | self_rollout={metrics['self_rollout_clip_fraction']:.0%}"
                    if "dmd_fake_score_loss" in metrics:
                        msg += f" | fake_score={metrics['dmd_fake_score_loss']:.4f}"
                if "val_loss" in metrics:
                    msg += f" | val={metrics['val_loss']:.4f}"
                if "val_ema_loss" in metrics:
                    msg += f" (ema={metrics['val_ema_loss']:.4f})"
                if "benchmark_latent_mse" in metrics:
                    msg += (
                        f" | benchmark mse={metrics['benchmark_latent_mse']:.4f}"
                        f" | action gap={metrics['benchmark_action_gap']:+.4f}"
                    )
                print(msg)

        if benchmark_result is not None or step % save_every == 0 or step == max_steps:
            checkpoint_path = out_dir / f"ckpt_{step:06d}.pt"
            if distillation is not None and checkpoint_path.resolve() == distillation.checkpoint:
                raise ValueError("Student checkpoint would overwrite the teacher. Choose a different train.output_dir.")

            if benchmark_result is not None:
                metric = selection["metric"]
                score = benchmark_result.metrics[metric]
                if math.isfinite(score) and (best_benchmark is None or score < best_benchmark["value"]):
                    best_benchmark = {
                        "checkpoint": checkpoint_path.name,
                        "step": step,
                        "split": "val",
                        "metric": metric,
                        "value": score,
                    }
                    if saved_selection is not None:
                        best_benchmark["weights"] = selection["weights"]
            benchmark_state = None
            if benchmark_protocol is not None:
                benchmark_state = {"protocol": benchmark_protocol, "best": best_benchmark}
                if saved_selection is not None:
                    benchmark_state["selection"] = saved_selection
            dmd_state = None
            if dmd is not None:
                dmd_state = {
                    "identity": dmd.identity,
                    "fake_model": dmd.fake_model.state_dict(),
                    "optimizer": dmd_optimizer.state_dict(),
                    "scaler": dmd_scaler.state_dict(),
                }
            exact_checkpoint = None
            if exact_resume:
                exact_checkpoint = capture_exact_training(
                    rt, exact_generators, identity=exact_identity, schedule_steps=schedule_steps,
                    consumed_batches=step * grad_accum,
                )
            save_checkpoint(
                checkpoint_path, model, ema, optimizer, scheduler, rt, step, cfg,
                benchmark=benchmark_state, dmd=dmd_state, exact_training=exact_checkpoint,
                cache_provenance=cache_provenance, effective_action_dropout=effective_dropout,
            )
            if rt.is_main:
                if benchmark_result is not None:
                    write_json(
                        checkpoint_path.with_suffix(".benchmark.json"),
                        benchmark_record(
                            checkpoint_path, step, benchmark, benchmark_result, rt, quantization=m_cfg.quantization,
                            weights=selection["weights"], selection=saved_selection,
                        ),
                    )
                if benchmark_protocol is not None:
                    write_json(out_dir / "best_benchmark.json", best_benchmark)
                print(f"[Checkpoint] Saved step {step} -> {checkpoint_path}")

    logger.close()
    cleanup_runtime(rt)


if __name__ == "__main__":
    main()
