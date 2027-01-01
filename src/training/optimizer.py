"""One optimizer attempt, including gradient overflow, LR and EMA semantics."""

import math
from dataclasses import dataclass

import torch

from src.core.runtime import (
    RuntimeContext,
    dispatch_xla_step,
    optimizer_step,
    reduce_gradients,
)
from src.training.state import TrainingState
from src.xla_optimizer import XlaAdamW, XlaLRSchedule
from src.xla_profile import XLAProfile


def build_optimizer(model: torch.nn.Module, t_cfg: dict, rt: RuntimeContext) -> torch.optim.Optimizer:
    use_xla = rt.device_type == "xla"
    gradient_check = t_cfg.get("xla_gradient_check", "host")
    learning_rate = float(t_cfg["lr"])
    if use_xla and (not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("TPU training requires a finite, positive train.lr.")
    if not math.isfinite(learning_rate) or learning_rate < 0:
        raise ValueError("Training requires a finite, nonnegative train.lr.")
    optimizer_options = {"capturable": True, "foreach": False} if use_xla else {}
    optimizer_cls = XlaAdamW if gradient_check == "device" else torch.optim.AdamW
    return optimizer_cls(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        **optimizer_options,
    )


@dataclass(frozen=True)
class UpdateResult:
    norm: float | torch.Tensor
    rate: float | torch.Tensor

    def log_values(self, device_schedule: XlaLRSchedule | None) -> tuple[float, float]:
        """Materialize XLA scalars only on logging steps."""
        norm = float(self.norm)
        if device_schedule is not None:
            updates = device_schedule.sync_host()
            rate = device_schedule.rates[updates - int(math.isfinite(norm))]
        else:
            rate = self.rate
        return (round(norm, 4) if math.isfinite(norm) else -1.0), rate


def optimizer_attempt(
    state: TrainingState, rt: RuntimeContext, *, global_batch_clips: int, supervised_clips: int,
    profile: XLAProfile | None,
) -> UpdateResult:
    step = state.step + 1
    optimizer, scheduler, device_schedule = state.optimizer, state.scheduler, state.device_schedule
    model, ema = state.model, state.ema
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
    state.branches.finish_step(
        supervised_clips, success=updated, ema_due=step % ema.update_every == 0, contributes=contributes,
    )
    return UpdateResult(grad_norm if device_schedule is not None else gnorm_val, rate)
