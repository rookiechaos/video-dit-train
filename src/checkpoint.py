import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from src.benchmark_results import write_json
from src.ema import EMAModel
from src.runtime import RuntimeContext, sync_device


_CHECKPOINT_ARTIFACT = re.compile(r"ckpt_(\d+)\.(pt|benchmark\.json)")


def validate_fresh_training_output(out_dir: Path) -> None:
    """Keep existing training artifacts out of a fresh run or a fork."""
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise ValueError(f"train.output_dir must be a directory: {out_dir}.")
    for path in out_dir.iterdir():
        if (
            path.name in {"metrics.jsonl", "best_benchmark.json", "archived_checkpoints"}
            or _CHECKPOINT_ARTIFACT.fullmatch(path.name)
        ):
            raise ValueError(
                f"Training artifact {path} already exists. Choose a fresh train.output_dir "
                "or resume a checkpoint in that directory."
            )


def archive_resume_tail(
    out_dir: Path,
    resume_path: str | Path | None,
    *,
    start_step: int,
    max_steps: int,
    best_benchmark: dict | None,
) -> tuple[Path | None, dict | None]:
    """Archive the abandoned tail of an in-place resume and restore its active best score."""
    if resume_path is None or max_steps <= start_step:
        return None, best_benchmark
    out_dir = out_dir.resolve()
    if Path(resume_path).resolve().parent != out_dir:
        return None, best_benchmark

    future = []
    for path in out_dir.iterdir():
        match = _CHECKPOINT_ARTIFACT.fullmatch(path.name)
        if match and int(match[1]) > start_step and path.is_file():
            future.append(path)
    if best_benchmark is not None:
        best_checkpoint = (out_dir / best_benchmark["checkpoint"]).resolve()
        best_match = _CHECKPOINT_ARTIFACT.fullmatch(best_checkpoint.name)
        if not best_checkpoint.is_file() or (
            best_checkpoint.parent == out_dir and best_match and int(best_match[1]) > start_step
        ):
            best_benchmark = None

    archive_root = out_dir / "archived_checkpoints"
    pending = archive_root / f".after_{start_step:06d}_pending"
    if any(path != pending for path in archive_root.glob(".after_*_pending")):
        raise RuntimeError("An interrupted rollback is pending. Resume from the checkpoint that started that rollback first.")
    best_path = out_dir / "best_benchmark.json"
    archive = None
    if future or pending.exists():
        # Retain this directory after a failed rename so a retry rejoins weights and sidecars.
        pending.mkdir(parents=True, exist_ok=True)
        files = sorted(future, key=lambda path: (path.suffix != ".pt", path.name))
        if best_path.is_file():
            files.insert(0, best_path)
        for path in files:
            destination = pending / path.name
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Rollback archive already contains {destination}.")
        for path in files:
            path.rename(pending / path.name)
        archive = archive_root / f"after_{start_step:06d}_{uuid4().hex}"
        pending.rename(archive)

    if best_benchmark is not None and (archive is not None or not best_path.exists()):
        write_json(best_path, best_benchmark)
    return archive, best_benchmark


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
    exact_training: dict | None = None,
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
        if exact_training is not None:
            state["exact_training"] = exact_training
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
