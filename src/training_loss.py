"""Flow and distillation losses shared by training and deterministic validation."""

from functools import partial
from itertools import islice

import torch
import torch.nn.functional as F

from src.data import ValidationSampler
from src.distillation import VelocityDistillation, euler_distillation_target, on_policy_euler_inputs
from src.ema import EMAModel
from src.guidance import cfg_velocity
from src.history_training import GeneratedContext
from src.model import TemporalKVCache, sample_action_drop_mask
from src.runtime import all_reduce_sum
from src.teacher_evidence import ActionBranchCounts
from src.training_objectives import temporal_delta_loss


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
    shared_clip_time: bool = False,
    reduction: str = "mean",
    prepared_noise: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    input_noise: torch.Tensor | None = None,
    generated_context: GeneratedContext | None = None,
    history_cache: TemporalKVCache | None = None,
    temporal_delta_weight: float = 0.0,
    temporal_delta_lags: tuple[int, ...] = (1,),
    temporal_delta_totals: torch.Tensor | None = None,
    euler_step_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    on_policy_count: torch.Tensor | None = None,
    branches: ActionBranchCounts | None = None,
) -> torch.Tensor:
    B, _, T, _, _ = x0.shape
    if input_noise is not None:
        x1 = input_noise
    elif generator is not None:
        x1 = torch.randn(x0.shape, device="cpu", dtype=x0.dtype, generator=generator).to(x0.device)
    else:
        x1 = torch.randn_like(x0)

    if shared_clip_time:
        if prepared_noise is not None or ctx_aug_prob:
            raise ValueError("A shared clip time requires full-clip flow matching without history augmentation.")
        # An unconditional Euler step denoises all latent frames at one common time.
        t = sample_df_timesteps(B, 1, x0.device, 0.0, 0.0, generator=generator).expand(B, T)
        frame_mask = None
    elif prepared_noise is None:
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
            if branches is not None and history_cache.action_drop_mask is not None:
                branches.observe(history_cache.action_drop_mask)
            future = slice(history_cache.frames, None)
            v_pred = model(student_xt[:, :, future], t[:, future], actions[:, future], history_cache=history_cache)
        elif distillation is None:
            if branches is None:
                v_pred = model(student_xt, t, actions)
            else:
                drop_mask = sample_action_drop_mask(actions, branches.dropout)
                branches.observe(drop_mask)
                v_pred = model(student_xt, t, actions, action_drop_mask=drop_mask)
        else:
            cfg_distillation = distillation.mode == "cfg"
            euler_distillation = distillation.mode == "euler"
            drop_mask = sample_action_drop_mask(actions, distillation.effective_action_dropout)
            if branches is not None:
                branches.observe(drop_mask)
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
            loss = loss + temporal_delta_weight * temporal_delta_loss(
                xt, t, v_pred, x0, frame_mask, lags=temporal_delta_lags, totals=temporal_delta_totals,
            )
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


def _validation_draws(
    x0: torch.Tensor, sampler, start: int, ctx_aug_prob: float, max_ctx_noise: float, shared_clip_time: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep validation noise and timesteps tied to each case across batch sizes and replica counts."""
    if shared_clip_time and ctx_aug_prob:
        raise ValueError("A shared clip time requires full-clip flow matching without history augmentation.")
    cpu = torch.device("cpu")
    noise = torch.empty(x0.shape, device=cpu, dtype=x0.dtype)
    times = torch.empty((len(x0), 1 if shared_clip_time else x0.shape[2]), device=cpu)
    generator = torch.Generator(device=cpu)
    for i in range(len(x0)):
        pos = start + i
        generator.manual_seed(sampler.noise_seed(pos) if isinstance(sampler, ValidationSampler) else 2026 + pos)
        noise[i].normal_(generator=generator)
        times[i] = sample_df_timesteps(1, times.shape[1], cpu, ctx_aug_prob, max_ctx_noise, generator=generator)[0]
    return noise.to(x0.device), times.to(x0.device).expand(-1, x0.shape[2])


@torch.no_grad()
def evaluate_val_loss(
    model: torch.nn.Module,
    ema: EMAModel,
    val_loader,
    rt,
    ctx_aug_prob: float,
    max_ctx_noise: float,
    max_batches: int | None = None,
    *, unconditional: bool = False, shared_clip_time: bool = False,
) -> tuple[float, float | None]:
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("train.val_batches must be a positive integer or null for the full split.")
    was_training = model.training
    model.eval()
    sampler = getattr(val_loader, "sampler", None)
    previous_samples = None
    try:
        if isinstance(sampler, ValidationSampler) and max_batches is not None and max_batches < len(val_loader):
            # A caller can request a shorter check than the loader's configured cap.
            previous_samples = len(sampler)
            sampler.set_samples(max_batches * val_loader.batch_size)
        evaluate_ema = ema.ema_model is not None and rt.dist_strategy != "fsdp"
        inherited = ema.inherited_dropout() if evaluate_ema else None
        ema_unconditional = unconditional if inherited is None else inherited == 1.0

        total_loss = 0.0
        total_ema_loss = 0.0
        num_samples = 0
        # Only the unpadded samples contribute to the mean.
        local_sample_count = None
        if rt.is_dist:
            count = sampler.count if isinstance(sampler, ValidationSampler) else len(val_loader.dataset)
            local_sample_count = len(range(rt.data_rank, count, rt.data_world_size))

        for batch in islice(val_loader, max_batches):
            x0 = batch["latent"].to(rt.device, non_blocking=True)
            actions = batch["action"].to(rt.device, non_blocking=True)
            valid_samples = x0.shape[0]
            if local_sample_count is not None:
                valid_samples = min(valid_samples, local_sample_count - num_samples)

            noise, times = _validation_draws(x0, sampler, num_samples, ctx_aug_prob, max_ctx_noise, shared_clip_time)
            # Evaluation mode disables automatic dropout. Keep null-only models on their trained branch.
            mask = None
            if unconditional or ema_unconditional:
                mask = torch.ones((x0.shape[0], 1, 1), dtype=torch.bool, device=rt.device)
            loss = compute_loss(
                partial(model, action_drop_mask=mask) if unconditional else model,
                x0, actions, rt.dtype, ctx_aug_prob, max_ctx_noise, reduction="none",
                prepared_noise=(times, None), input_noise=noise,
            )
            total_loss += loss[:valid_samples].flatten(1).mean(1).sum().item()

            if evaluate_ema:
                ema_loss = compute_loss(
                    partial(ema.ema_model, action_drop_mask=mask) if ema_unconditional else ema.ema_model,
                    x0, actions, rt.dtype, ctx_aug_prob, max_ctx_noise, reduction="none",
                    prepared_noise=(times, None), input_noise=noise,
                )
                total_ema_loss += ema_loss[:valid_samples].flatten(1).mean(1).sum().item()

            num_samples += valid_samples

        if rt.is_dist:
            dtype = torch.float32 if rt.device_type == "xla" else torch.float64
            stats = torch.tensor([total_loss, total_ema_loss, num_samples], device=rt.device, dtype=dtype)
            if rt.sequence_rank:
                stats.zero_()
            total_loss, total_ema_loss, num_samples = all_reduce_sum(stats, rt).tolist()
    finally:
        if previous_samples is not None:
            sampler.set_samples(previous_samples)
        model.train(was_training)
    if num_samples == 0:
        raise ValueError("Validation selected no samples.")
    return total_loss / num_samples, total_ema_loss / num_samples if evaluate_ema else None
