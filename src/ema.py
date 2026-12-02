import copy
import torch
from src.runtime import RuntimeContext


class EMAModel:
    def __init__(
        self,
        unwrapped_model: torch.nn.Module,
        rt: RuntimeContext,
        decay: float = 0.9999,
        warmup_steps: int = 100,
        update_every: int = 1,
    ):
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.update_every = update_every
        self.enabled = (rt.dist_strategy != "fsdp") or rt.is_main
        self.ema_model = None

        if self.enabled:
            self.ema_model = copy.deepcopy(unwrapped_model).eval()
            target_device = torch.device("cpu") if rt.dist_strategy == "fsdp" else rt.device
            self.ema_model.to(target_device)
            for p in self.ema_model.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int, rt: RuntimeContext) -> None:
        if step % self.update_every != 0:
            return

        cur_decay = min(self.decay, (1.0 + step) / (self.warmup_steps + step))

        if rt.dist_strategy == "fsdp":
            from torch.distributed.fsdp import (
                FullStateDictConfig,
                FullyShardedDataParallel as FSDP,
                StateDictType,
            )
            policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, policy):
                full_sd = model.state_dict()
            if rt.is_main and self.ema_model is not None:
                for k, ema_v in self.ema_model.state_dict().items():
                    if k in full_sd and ema_v.dtype.is_floating_point:
                        ema_v.mul_(cur_decay).add_(full_sd[k], alpha=1.0 - cur_decay)
        else:
            raw_model = model.module if hasattr(model, "module") else model
            ema_params = dict(self.ema_model.named_parameters())
            decay = torch.tensor(cur_decay, device=rt.device, dtype=torch.float32) if rt.device_type == "xla" else None
            for name, param in raw_model.named_parameters():
                if param.requires_grad and name in ema_params:
                    if decay is None:
                        ema_params[name].mul_(cur_decay).add_(param.data, alpha=1.0 - cur_decay)
                    else:
                        ema_params[name].mul_(decay).add_(param.data * (1.0 - decay))

    def state_dict(self) -> dict:
        if self.ema_model is None:
            return {}
        return {k: v.cpu() for k, v in self.ema_model.state_dict().items()}

    def load_state_dict(self, state_dict: dict) -> None:
        if self.ema_model is not None and state_dict:
            self.ema_model.load_state_dict(state_dict)
