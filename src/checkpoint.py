import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from src.ema import EMAModel
from src.runtime import RuntimeContext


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
) -> None:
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
        model_state = {k: v.cpu() for k, v in raw_model.state_dict().items()}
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
        if benchmark is not None:
            state["benchmark"] = benchmark
        with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as staging:
            temporary = Path(staging) / path.name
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
        optimizer.load_state_dict(ckpt["optimizer"])

    if "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler_state = ckpt.get("scaler")
    if scaler_state:
        rt.scaler.load_state_dict(scaler_state)
    return int(ckpt["step"])
