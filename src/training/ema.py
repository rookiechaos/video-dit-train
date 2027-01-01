import copy
import math
from collections.abc import Mapping

import torch

from src.core.runtime import RuntimeContext


def ema_history(checkpoint: dict) -> tuple[int, str]:
    """Return successful EMA updates and the source of the initial EMA weights."""
    if "ema_updates" in checkpoint or "ema_initialization" in checkpoint:
        updates = checkpoint.get("ema_updates")
        origin = checkpoint.get("ema_initialization")
        step = checkpoint.get("step")
        if (type(updates) is not int or updates < 0 or (type(step) is int and updates > step)
                or origin not in ("random", "ema", "model", "teacher", "legacy")):
            raise ValueError("Invalid EMA update history in the checkpoint.")
        return updates, origin

    # Old warm starts can already have a trained EMA before the first scheduled update.
    config = checkpoint.get("config") or {}
    train = config.get("train") or {}
    interval = checkpoint.get("ema_update_every", train.get("ema_update_every"))
    step = checkpoint.get("step")
    if type(step) is int and type(interval) is int and step < interval:
        weights = checkpoint.get("ema") or {}
        if not isinstance(weights, Mapping):
            raise ValueError("Invalid EMA weights in legacy checkpoint.")
        head = (weights.get("unpatch.weight"), weights.get("unpatch.bias"))
        if all(torch.is_tensor(tensor) and not torch.count_nonzero(tensor) for tensor in head):
            return 0, "random"
        # An early Euler EMA can have a nonzero projection copied from a finer
        # teacher. Preserve this origin through warm starts until the first sync.
        recipe = config.get("distillation")
        if ("action_branch_counts" not in checkpoint and isinstance(recipe, Mapping)
                and recipe.get("mode") == "euler" and recipe.get("teacher_checkpoint")
                and recipe.get("weight", 1.0) and recipe.get("init_from_teacher", True)):
            return 0, "teacher"
    return 0, "legacy"


class EMAModel:
    def __init__(
        self,
        unwrapped_model: torch.nn.Module,
        rt: RuntimeContext,
        decay: float = 0.9999,
        warmup_steps: int = 100,
        update_every: int = 1,
        *,
        half_life_clips: float | None = None,
    ):
        if half_life_clips is not None:
            if (
                isinstance(half_life_clips, bool) or not isinstance(half_life_clips, (float, int))
                or not math.isfinite(half_life_clips) or half_life_clips <= 0
            ):
                raise ValueError("train.ema_half_life_clips must be a finite positive number.")
            if -math.expm1(-math.log(2) / half_life_clips) < torch.finfo(torch.float32).tiny:
                raise ValueError("train.ema_half_life_clips gives an EMA contribution too small for FP32.")
        if type(update_every) is not int or update_every < 1:
            raise ValueError("train.ema_update_every must be a positive integer.")
        if half_life_clips is None and not 0.0 <= decay < 1.0:
            raise ValueError("train.ema_decay must be finite and in [0, 1).")
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.update_every = update_every
        self.half_life_clips = half_life_clips
        self.initialization = "random"
        self.initial_dropout: float | None = None
        self.updates_at_load = 0
        # Keep the finite-gradient gate on device until a checkpoint is written.
        self.updates = torch.zeros((), device=rt.device, dtype=torch.long) if rt.device_type == "xla" else 0
        self.pending_clips = (
            torch.zeros((), device=rt.device, dtype=torch.long)
            if half_life_clips is not None and rt.device_type == "xla" else 0
        )
        self.enabled = (rt.dist_strategy != "fsdp") or rt.is_main
        self.ema_model = None

        if self.enabled:
            self.ema_model = copy.deepcopy(unwrapped_model).eval()
            target_device = torch.device("cpu") if rt.dist_strategy == "fsdp" else rt.device
            self.ema_model.to(target_device)
            for p in self.ema_model.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update(
        self, model: torch.nn.Module, step: int, rt: RuntimeContext, *,
        finite: torch.Tensor | None = None, global_batch_clips: int | None = None,
    ) -> None:
        if self.half_life_clips is not None:
            if type(global_batch_clips) is not int or global_batch_clips < 1:
                raise ValueError("Sample-based EMA requires a positive global_batch_clips count.")
            if isinstance(self.pending_clips, torch.Tensor):
                count = global_batch_clips if finite is None else finite.to(torch.long) * global_batch_clips
                self.pending_clips.add_(count)
            else:
                if finite is not None and not bool(finite):
                    return
                self.pending_clips += global_batch_clips
        if step % self.update_every != 0:
            return
        if isinstance(self.updates, torch.Tensor):
            self.updates.add_(1 if finite is None else finite.to(torch.long))
        elif finite is None or bool(finite):
            self.updates += 1
        else:
            return

        if self.half_life_clips is None:
            cur_decay = min(self.decay, (1.0 + step) / (self.warmup_steps + step))
            contribution = 1.0 - cur_decay
        elif isinstance(self.pending_clips, torch.Tensor):
            exponent = -self.pending_clips.float() / self.half_life_clips
            cur_decay = 2.0 ** exponent
            # Preserve normal training trajectories. If decay rounds to one,
            # compute the small incoming weight without subtractive cancellation.
            contribution = torch.where(cur_decay == 1.0, -torch.expm1(exponent * math.log(2)), 1.0 - cur_decay)
            if finite is None:
                self.pending_clips.zero_()
            else:
                self.pending_clips.copy_(torch.where(finite, 0, self.pending_clips))
        else:
            exponent = -self.pending_clips / self.half_life_clips
            cur_decay = 2.0 ** exponent
            contribution = -math.expm1(exponent * math.log(2)) if cur_decay == 1.0 else 1.0 - cur_decay
            self.pending_clips = 0

        if rt.dist_strategy == "fsdp":
            from torch.distributed.fsdp import (
                FullStateDictConfig,
                StateDictType,
            )
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
            )
            policy = FullStateDictConfig(offload_to_cpu=rt.device_type != "cpu", rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, policy):
                full_sd = model.state_dict()
            if rt.is_main and self.ema_model is not None:
                for k, ema_v in self.ema_model.state_dict().items():
                    if k in full_sd and ema_v.dtype.is_floating_point:
                        ema_v.mul_(cur_decay).add_(full_sd[k], alpha=contribution)
        else:
            raw_model = model.module if hasattr(model, "module") else model
            ema_params = dict(self.ema_model.named_parameters())
            decay = torch.as_tensor(cur_decay, device=rt.device, dtype=torch.float32) if rt.device_type == "xla" else None
            if decay is not None and self.half_life_clips is None:
                contribution = torch.where(decay == 1.0, contribution, 1.0 - decay)
            for name, param in raw_model.named_parameters():
                if param.requires_grad and name in ema_params:
                    if decay is None:
                        ema_params[name].mul_(cur_decay).add_(param.data, alpha=contribution)
                    elif finite is None:
                        ema_params[name].mul_(decay).add_(param.data * contribution)
                    else:
                        target = ema_params[name]
                        updated = target * decay + param * contribution
                        target.copy_(torch.where(finite, updated, target))

    def state_dict(self) -> dict:
        if self.ema_model is None:
            return {}
        return {k: v.cpu() for k, v in self.ema_model.state_dict().items()}

    def load_state_dict(self, state_dict: dict) -> None:
        if self.ema_model is not None and state_dict:
            self.ema_model.load_state_dict(state_dict)

    def restore_history(self, checkpoint: dict) -> None:
        updates, self.initialization = ema_history(checkpoint)
        self.updates_at_load = updates
        if isinstance(self.updates, torch.Tensor):
            self.updates.fill_(updates)
        else:
            self.updates = updates

    def inherited_dropout(self) -> float | None:
        """An unchanged EMA retains the action branches of its original checkpoint."""
        if self.initial_dropout is not None and int(self.updates) == self.updates_at_load:
            return self.initial_dropout
        return None

    def schedule_state_dict(self) -> dict | None:
        """Serialize sample-based decay separately from the EMA weights."""
        if self.half_life_clips is None:
            return None
        return {
            "half_life_clips": self.half_life_clips,
            "update_every": self.update_every,
            "pending_clips": int(self.pending_clips),
        }

    def load_schedule_state_dict(self, state: dict | None) -> None:
        """Resume the decay clock, starting from zero for legacy checkpoints."""
        if state is None:
            pending = 0
        else:
            if not isinstance(state, dict):
                raise ValueError("Invalid sample-based EMA checkpoint state.")
            if state.get("half_life_clips") != self.half_life_clips or state.get("update_every") != self.update_every:
                raise ValueError("Resume sample-based EMA with the same ema_half_life_clips and ema_update_every.")
            pending = state.get("pending_clips")
            if type(pending) is not int or pending < 0:
                raise ValueError("Invalid pending sample count in the EMA checkpoint.")
        if isinstance(self.pending_clips, torch.Tensor):
            self.pending_clips.fill_(pending)
        else:
            self.pending_clips = pending
