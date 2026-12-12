import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from src.benchmark_results import write_json
from src.ema import EMAModel
from src.pusht_provenance import checkpoint_run_dir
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
            path.name in {"metrics.jsonl", "best_benchmark.json", "archived_checkpoints", "inherited_best", "xla_profile.json"}
            or _CHECKPOINT_ARTIFACT.fullmatch(path.name)
        ):
            raise ValueError(
                f"Training artifact {path} already exists. Choose a fresh train.output_dir "
                "or resume a checkpoint in that directory."
            )


def preserve_best_checkpoint(out_dir: Path, best: dict) -> dict | None:
    """Keep a fork's best weights independent of subsequent rollbacks in the source run."""
    out_dir = out_dir.resolve()
    source = (out_dir / best["checkpoint"]).resolve()
    if source.parent == out_dir:
        return best

    snapshots = out_dir / "inherited_best"
    if source.is_relative_to(snapshots):
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != best.get("sha256"):
            raise ValueError(f"Inherited best checkpoint has changed: {source}.")
        return best

    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir, prefix=".inherit-") as work:
        stage = Path(work) / "snapshot"
        stage.mkdir()
        copy = stage / source.name
        shutil.copyfile(source, copy)
        with copy.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if best.get("sha256", digest) != digest:
            raise ValueError(f"Inherited best checkpoint has changed: {source}.")
        # Older forks used a mutable path. Do not attach their score to replacement weights.
        state = torch.load(copy, map_location="cpu", weights_only=True, mmap=True)
        recorded = (state.get("benchmark") or {}).get("best") or {}
        if (state.get("step") != best["step"]
                or any(recorded.get(key) != best[key] for key in ("step", "metric", "value", "split"))
                or recorded.get("weights", "model") != best.get("weights", "model")):
            return None
        report = source.with_suffix(".benchmark.json")
        if report.is_file():
            shutil.copyfile(report, copy.with_suffix(".benchmark.json"))
        manifest = checkpoint_run_dir(source) / "run_manifest.json"
        if manifest.is_file():
            shutil.copyfile(manifest, stage / manifest.name)
        snapshots.mkdir(exist_ok=True)
        destination = snapshots / digest
        if not destination.exists():
            stage.rename(destination)
        else:
            with (destination / copy.name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError(f"Conflicting inherited best checkpoint in {destination}.")
    return {**best, "checkpoint": str((destination / source.name).relative_to(out_dir)), "sha256": digest}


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
    profile = out_dir / "xla_profile.json"
    if profile.is_file():
        try:
            record = json.loads(profile.read_bytes())
            last = record.get("step_last") if isinstance(record, dict) else None
        except ValueError:
            last = None
        if type(last) is not int or not 1 <= last <= start_step:
            future.append(profile)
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
    # A change of policy can retire the previous best even when resuming the latest weights.
    stale_best = False
    if best_path.is_file() and not future:
        try:
            stale_best = json.loads(best_path.read_bytes()) != best_benchmark
        except ValueError:
            stale_best = True
    if future or pending.exists() or stale_best:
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


def _parameter_names(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> list[list[str]]:
    names = {parameter: name for name, parameter in model.named_parameters()}
    return [[names[parameter] for parameter in group["params"]] for group in optimizer.param_groups]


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
    cache_provenance: dict | None = None,
    effective_action_dropout: float | None = None,
) -> None:
    xla = rt.device_type == "xla"
    if xla:
        # Finish replica graphs before the main process transfers checkpoint tensors.
        sync_device(rt)
        if not rt.is_main:
            return
    if rt.dist_strategy == "fsdp":
        from torch.distributed.fsdp import (
            FullOptimStateDictConfig,
            FullStateDictConfig,
            FullyShardedDataParallel as FSDP,
            StateDictType,
        )
        save_policy = FullStateDictConfig(offload_to_cpu=rt.device_type != "cpu", rank0_only=True)
        optim_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy, optim_policy):
            model_state = model.state_dict()
            optim_state = FSDP.optim_state_dict(model, optimizer)
    else:
        raw_model = model.module if hasattr(model, "module") else model
        model_state = raw_model.state_dict()
        if not xla:
            model_state = {k: v.cpu() for k, v in model_state.items()}
        optim_state = optimizer.state_dict()
        # Record the ID-to-name association before another backend changes parameter order.
        for group, names in zip(optim_state["param_groups"], _parameter_names(raw_model, optimizer), strict=True):
            group["param_names"] = names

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
        if cache_provenance is not None:
            state["cache_provenance"] = cache_provenance
        if effective_action_dropout is not None:
            state["effective_action_dropout"] = effective_action_dropout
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


def _optimizer_state_to_load(
    ckpt: dict, raw_model: torch.nn.Module, optimizer: torch.optim.Optimizer, rt: RuntimeContext,
) -> dict:
    """Map full optimizer state by unwrapped parameter name before loading or sharding."""
    weights, saved = ckpt["model"], ckpt["optimizer"]
    sharded = rt.dist_strategy == "fsdp"
    destination = [] if sharded else _parameter_names(raw_model, optimizer)
    xla = rt.device_type == "xla" or ckpt.get("config", {}).get("train", {}).get("device") == "xla"
    groups = []
    key_to_name = {}
    name_to_key = {}
    for index, (group, current) in enumerate(zip(saved["param_groups"], optimizer.param_groups, strict=True)):
        group = group.copy()
        keys = group["params"]
        names = group.pop("param_names", None)
        if all(type(key) is str for key in keys):
            # Full FSDP state uses names, with the root module's parameters first.
            names = keys
        elif not all(type(key) is int for key in keys):
            raise ValueError("Optimizer parameter keys must be uniformly named or numbered.")
        elif names is None:
            # Older plain checkpoints used one model.parameters() group. DiT has no persistent buffers.
            if len(saved["param_groups"]) != 1 or keys != list(range(len(weights))):
                raise ValueError("Cannot infer optimizer parameter names from this legacy checkpoint.")
            names = list(weights)
        key_to_name.update(zip(keys, names, strict=True))
        if sharded:
            group["params"] = names
            name_to_key.update((name, name) for name in names)
        else:
            ordered = destination[index]
            if set(names) != set(ordered):
                raise ValueError("Optimizer parameter names differ from the destination model.")
            group["params"] = list(range(len(name_to_key), len(name_to_key) + len(ordered)))
            name_to_key.update(zip(ordered, group["params"], strict=True))
        if xla:
            # Step tensors must follow the destination optimizer's capturable policy.
            group.update(
                capturable=current.get("capturable", False), foreach=current.get("foreach"), fused=current.get("fused"),
            )
        groups.append(group)

    count = sum(len(group["params"]) for group in saved["param_groups"])
    if (len(key_to_name) != count or len(name_to_key) != count
            or saved["state"].keys() - key_to_name.keys()
            or name_to_key.keys() - weights.keys()
            or (sharded and name_to_key.keys() != weights.keys())):
        raise ValueError("Optimizer parameter keys are missing, duplicated, or unknown.")
    state = {}
    for key, values in saved["state"].items():
        name = key_to_name[key]
        for moment in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if moment in values and (not torch.is_tensor(values[moment]) or values[moment].shape != weights[name].shape):
                raise ValueError(f"Optimizer {moment} shape does not match parameter {name}.")
        # FSDP shares one step tensor across the parameters of a flat shard.
        # Replicated AdamW increments a separate counter per parameter.
        if not sharded and isinstance(key, str) and torch.is_tensor(values.get("step")):
            values = {**values, "step": values["step"].clone()}
        state[name_to_key[name]] = values
    return {"state": state, "param_groups": groups}


def restore_checkpoint(
    ckpt: dict,
    model: torch.nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rt: RuntimeContext,
) -> int:
    ema.load_schedule_state_dict(ckpt.get("ema_schedule"))
    raw_model = model.module if hasattr(model, "module") else model
    optim_state = _optimizer_state_to_load(ckpt, raw_model, optimizer, rt)
    if rt.dist_strategy == "fsdp":
        from torch.distributed.fsdp import (
            FullStateDictConfig,
            FullyShardedDataParallel as FSDP,
            StateDictType,
        )
        load_policy = FullStateDictConfig(offload_to_cpu=rt.device_type != "cpu", rank0_only=False)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, load_policy):
            model.load_state_dict(ckpt["model"])
            optim_state = FSDP.optim_state_dict_to_load(model, optimizer, optim_state)
    else:
        raw_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(optim_state)

    if "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler_state = ckpt.get("scaler")
    if scaler_state:
        rt.scaler.load_state_dict(scaler_state)
    if rt.device_type == "xla":
        sync_device(rt)
    return int(ckpt["step"])
