import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from src.benchmark_results import write_json
from src.distributed_inputs import rank_inputs
from src.distillation import validate_weight_tensors
from src.ema import EMAModel
from src.pusht_provenance import checkpoint_run_dir
from src.runtime import RuntimeContext, sync_device
from src.training_resume import optimization_state_sha256


_CHECKPOINT_ARTIFACT = re.compile(r"ckpt_(\d+)\.(pt|benchmark\.json|workbench\.json)")
_RUN_RECORD = "training_run.json"


def validate_fresh_training_output(out_dir: Path) -> None:
    """Keep existing training artifacts out of a fresh run or a fork."""
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise ValueError(f"train.output_dir must be a directory: {out_dir}.")
    for path in out_dir.iterdir():
        if (
            path.name in {_RUN_RECORD, "metrics.jsonl", "best_benchmark.json", "archived_checkpoints",
                          "inherited_best", "xla_profile.json", "workbench.html"}
            or _CHECKPOINT_ARTIFACT.fullmatch(path.name)
        ):
            raise ValueError(
                f"Training artifact {path} already exists. Choose a fresh train.output_dir "
                "or resume a checkpoint in that directory."
            )


def training_run_id(out_dir: Path, *, in_place: bool, source_id: str | None) -> str | None:
    """Reject a foreign checkpoint before an in-place rollback can move files or truncate logs."""
    record = out_dir / _RUN_RECORD
    if not in_place:
        return uuid4().hex
    if not record.exists() and source_id is None:
        # A legacy directory has no persistent identity. Fork it to start a tracked run.
        return None
    if record.is_file():
        saved = json.loads(record.read_bytes())
        if isinstance(saved, dict) and isinstance(source_id, str) and saved.get("run_id") == source_id:
            return source_id
    raise ValueError(
        f"The checkpoint does not match the training run in {out_dir}. "
        "Resume into a fresh train.output_dir or restore the original training_run.json."
    )


def record_training_run(out_dir: Path, run_id: str, rt: RuntimeContext) -> None:
    record = {
        "run_id": run_id, "device": rt.device_type, "dtype": str(rt.dtype),
        "torch_version": str(torch.__version__), "world_size": rt.world_size,
        "data_replicas": rt.data_world_size, "dist_strategy": rt.dist_strategy,
    }
    if rt.device_type == "cuda":
        record.update(device_name=torch.cuda.get_device_name(rt.device), cuda_version=torch.version.cuda)
    write_json(out_dir / _RUN_RECORD, record)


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
        if (state.get("step") != best["step"] or recorded.get("score_id") != best.get("score_id")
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
        dashboard = out_dir / "workbench.html"
        if future and dashboard.is_file():
            files.append(dashboard)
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
    if path.with_suffix(".workbench.json").exists():
        path.with_suffix(".workbench.json").unlink()
        (path.parent / "workbench.html").unlink(missing_ok=True)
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
    workbench_sha256: str | None = None,
    dmd: dict | None = None,
    exact_training: dict | None = None,
    cache_provenance: dict | None = None,
    effective_action_dropout: float | None = None,
    action_branch_counts: dict | None = None,
    distillation_identity: dict | None = None,
    sampler_evidence: dict | None = None,
    run_id: str | None = None,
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

    if rt.dist_strategy == "fsdp" and benchmark is not None:
        # Only rank zero has the full projection. Reject a bad candidate on every rank.
        with rank_inputs(rt, "FSDP benchmark weights"):
            if rt.is_main and (benchmark.get("best") or {}).get("step") == step:
                validate_weight_tensors(model_state, context="FSDP benchmark")
    if rt.is_main:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "step": step,
            "model": model_state,
            "ema": ema.state_dict(),
            "ema_update_every": ema.update_every,
            "ema_updates": int(ema.updates),
            "ema_initialization": ema.initialization,
            "optimizer": optim_state,
            "scheduler": scheduler.state_dict(),
            "scaler": rt.scaler.state_dict(),
            "config": cfg,
        }
        if (ema_schedule := ema.schedule_state_dict()) is not None:
            state["ema_schedule"] = ema_schedule
        if benchmark is not None:
            state["benchmark"] = benchmark
        if workbench_sha256 is not None:
            state["workbench_sha256"] = workbench_sha256
        if dmd is not None:
            state["dmd"] = dmd
        if exact_training is not None:
            state["exact_training"] = {**exact_training, "optimization_sha256": optimization_state_sha256(state)}
        if cache_provenance is not None:
            state["cache_provenance"] = cache_provenance
        if action_branch_counts is not None:
            state["action_branch_counts"] = action_branch_counts
        if effective_action_dropout is not None:
            state["effective_action_dropout"] = effective_action_dropout
            inherited_dropout = ema.inherited_dropout()
            if inherited_dropout is not None and inherited_dropout != effective_action_dropout:
                state["ema_effective_action_dropout"] = inherited_dropout
        if distillation_identity is not None:
            state["distillation_identity"] = distillation_identity
        if sampler_evidence is not None:
            state["sampler_evidence"] = sampler_evidence
        if run_id is not None:
            state["run_id"] = run_id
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
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid checkpoint at {path}.")
    if "step" in state and (type(state["step"]) is not int or state["step"] < 1):
        raise ValueError(f"Expected a positive integer training step in {path}.")
    return state


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rt: RuntimeContext,
    *,
    train_config: dict | None = None,
) -> int:
    return restore_checkpoint(read_checkpoint(path), model, ema, optimizer, scheduler, rt, train_config=train_config)


def _optimizer_state_to_load(
    ckpt: dict, raw_model: torch.nn.Module, optimizer: torch.optim.Optimizer, rt: RuntimeContext,
) -> dict:
    """Map full optimizer state by unwrapped parameter name before loading or sharding."""
    weights, saved = ckpt["model"], ckpt["optimizer"]
    sharded = rt.dist_strategy == "fsdp"
    destination = [] if sharded else _parameter_names(raw_model, optimizer)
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
        # Execution options and placement of step tensors belong to the destination backend.
        for option in ("capturable", "foreach", "fused"):
            if option in current:
                group[option] = current[option]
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


def _validate_optimizer_resume(
    ckpt: dict, optimizer: torch.optim.Optimizer, train_config: dict,
) -> None:
    """Check the trainer's single AdamW group before restoring any mutable state."""
    try:
        saved, = ckpt["optimizer"]["param_groups"]
        base_lr, = ckpt["scheduler"]["base_lrs"]
        next_lr, = ckpt["scheduler"]["_last_lr"]
        if not 0 <= next_lr <= base_lr or saved["lr"] != next_lr or saved["initial_lr"] != base_lr:
            raise ValueError("Inconsistent learning rates.")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Resume requires matching AdamW and scheduler learning rates.") from exc

    # The current rate may be anywhere on the warmup/cosine curve. Compare the
    # requested peak to the scheduler base, even for an older run with stale YAML.
    current, = optimizer.param_groups
    conflicts = []
    if base_lr != current["initial_lr"]:
        conflicts.append(f"train.lr={current['initial_lr']} (checkpoint {base_lr})")
    if saved.get("weight_decay") != current["weight_decay"]:
        conflicts.append(f"train.weight_decay={current['weight_decay']} (checkpoint {saved.get('weight_decay')})")
    for key in ("betas", "eps", "amsgrad", "maximize", "differentiable"):
        # Older AdamW versions omitted flags that default to False.
        if saved.get(key, False) != current[key]:
            conflicts.append(f"AdamW {key}")
    previous = ckpt["config"].get("train", {})
    if previous and int(previous.get("warmup_steps", 100)) != int(train_config.get("warmup_steps", 100)):
        conflicts.append("train.warmup_steps")
    if conflicts:
        if train_config.get("resume_mode") == "exact":
            raise ValueError("Exact resume needs the original training settings apart from output_dir and max_steps.")
        raise ValueError(
            "Resume requires matching optimizer settings. Conflicts with " + ", ".join(conflicts)
            + ". Restore the original settings or start a new optimizer with --init-from where supported."
        )


def restore_checkpoint(
    ckpt: dict,
    model: torch.nn.Module,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rt: RuntimeContext,
    *,
    inherit_ema_interval: bool = False,
    train_config: dict | None = None,
) -> int:
    if type(ckpt.get("step")) is not int or ckpt["step"] < 1:
        raise ValueError("Resume requires a checkpoint with a positive integer training step.")
    if not ckpt.get("ema"):
        raise ValueError(
            "Resume requires the saved EMA weights. To start a new run from model weights only, "
            "use --init-from where supported."
        )
    if train_config is not None:
        _validate_optimizer_resume(ckpt, optimizer, train_config)
    if inherit_ema_interval:
        # FSDP and replicated training have different default update intervals.
        saved_interval = ckpt.get("ema_update_every", (ckpt.get("ema_schedule") or {}).get("update_every"))
        if saved_interval is not None:
            if type(saved_interval) is not int or saved_interval < 1:
                raise ValueError("Invalid EMA update interval in checkpoint.")
            ema.update_every = saved_interval
    ema.load_schedule_state_dict(ckpt.get("ema_schedule"))
    raw_model = model.module if hasattr(model, "module") else model
    optim_state = _optimizer_state_to_load(ckpt, raw_model, optimizer, rt)
    scheduler_state = ckpt["scheduler"]
    if (train_config is not None and train_config.get("resume_mode") != "exact"
            and isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)):
        # The saved rate belongs to the old horizon. Apply the current curve at
        # the successful-update count, without advancing either scheduler clock.
        updates = scheduler_state.get("last_epoch")
        if type(updates) is not int or not 0 <= updates <= ckpt["step"]:
            raise ValueError("Resume requires a valid scheduler update count.")
        rate = scheduler_state["base_lrs"][0] * scheduler.lr_lambdas[0](updates)
        optim_state["param_groups"][0]["lr"] = rate
        scheduler_state = {**scheduler_state, "_last_lr": [rate]}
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

    ema.load_state_dict(ckpt["ema"])
    ema.restore_history(ckpt)
    scheduler.load_state_dict(scheduler_state)
    scaler_state = ckpt.get("scaler")
    if scaler_state:
        rt.scaler.load_state_dict(scaler_state)
    if rt.device_type == "xla":
        sync_device(rt)
    return int(ckpt["step"])
