import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from src.ema import EMAModel
from src.runtime import RuntimeContext, sync_device


def _retire_benchmark_reports(path: Path) -> None:
    path.with_suffix(".benchmark.json").unlink(missing_ok=True)
    best_path = path.parent / "best_benchmark.json"
    try:
        best = json.loads(best_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return
    checkpoint = best.get("checkpoint") if isinstance(best, dict) else None
    if isinstance(checkpoint, str) and (path.parent / checkpoint).resolve() == path.resolve():
        best_path.unlink(missing_ok=True)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rt: RuntimeContext,
    step: int,
    cfg: dict,
    *,
    benchmark: dict | None = None,
    dmd: dict | None = None,
) -> None:
    xla = rt.device_type == "xla"
    if xla:
        # Finish replica graphs before the main process transfers checkpoint tensors.
        sync_device(rt)
        if not rt.is_main:
            return
    if rt.dist_strategy == "fsdp":
        from torch.distributed.fsdp import (
            FullStateDictConfig,
            FullyShardedDataParallel as FSDP,
            StateDictType,
        )
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            model_state = model.state_dict()
            optim_state = FSDP.optim_state_dict(model, optimizer)
    else:
        raw_model = model.module if hasattr(model, "module") else model
        model_state = raw_model.state_dict()
        if not xla:
            model_state = {k: v.cpu() for k, v in model_state.items()}
        optim_state = optimizer.state_dict()

    if rt.is_main:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "step": step,
            "model": model_state,
            "ema": ema.state_dict(),
            "optimizer": optim_state,
            "scheduler": scheduler.state_dict(),
            "scaler": rt.scaler.state_dict(),
            "config": cfg,
        }
        if (ema_schedule := ema.schedule_state_dict()) is not None:
            state["ema_schedule"] = ema_schedule
        if benchmark is not None:
            state["benchmark"] = benchmark
        if dmd is not None:
            state["dmd"] = dmd
        with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as staging:
            temporary = Path(staging) / path.name
            if xla:
                from torch_xla.core import xla_model as xm

                # This writer copies model and nested optimizer tensors to CPU.
                xm.save(state, str(temporary), master_only=False)
            else:
                torch.save(state, temporary)
            # Retire the previous report before publishing replacement weights.
            _retire_benchmark_reports(path)
            temporary.replace(path)


def read_checkpoint(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rt: RuntimeContext,
) -> int:
    return restore_checkpoint(read_checkpoint(path), model, ema, optimizer, scheduler, rt)


def restore_checkpoint(
    ckpt: dict,
    model: torch.nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rt: RuntimeContext,
) -> int:
    ema.load_schedule_state_dict(ckpt.get("ema_schedule"))
    if rt.dist_strategy == "fsdp":
        from torch.distributed.fsdp import (
            FullStateDictConfig,
            FullyShardedDataParallel as FSDP,
            StateDictType,
        )
        load_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, load_policy):
            model.load_state_dict(ckpt["model"])
            optim_state = FSDP.optim_state_dict_to_load(model, optimizer, ckpt["optimizer"])
            optimizer.load_state_dict(optim_state)
    else:
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(ckpt["model"])
        optimizer_state = ckpt["optimizer"]
        if rt.device_type == "xla" or ckpt.get("config", {}).get("train", {}).get("device") == "xla":
            # Step tensors must follow the destination optimizer's capturable policy.
            optimizer_state = {**optimizer_state, "param_groups": [
                {
                    **saved,
                    "capturable": current.get("capturable", False),
                    "foreach": current.get("foreach"),
                    "fused": current.get("fused"),
                }
                for saved, current in zip(optimizer_state["param_groups"], optimizer.param_groups, strict=True)
            ]}
        optimizer.load_state_dict(optimizer_state)

    if "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler_state = ckpt.get("scaler")
    if scaler_state:
        rt.scaler.load_state_dict(scaler_state)
    if rt.device_type == "xla":
        sync_device(rt)
    return int(ckpt["step"])
