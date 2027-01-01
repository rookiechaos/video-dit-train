import platform
import random
from collections.abc import Mapping

import numpy as np
import torch

from src.core.config import comparable_training_options
from src.core.hashing import json_sha256
from src.core.runtime import RuntimeContext
from src.data.identity import comparable_data_options, training_input_identity
from src.evaluation.validation import check_validation_protocol


_EXACT_VERSION = 3
_LEGACY_IDENTITY_KEYS = ("device", "dtype", "torch_version", "inputs_sha256")


def _numerical_runtime(rt: RuntimeContext) -> dict:
    """Record execution settings that can change results without changing the recipe."""
    settings = {
        "architecture": platform.machine(),
        "numpy_version": str(np.__version__),
        "default_dtype": str(torch.get_default_dtype()),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    if rt.device_type == "cuda":
        settings.update(
            accelerator=torch.cuda.get_device_name(rt.device),
            capability=torch.cuda.get_device_capability(rt.device),
            cuda_version=torch.version.cuda,
            cudnn_version=torch.backends.cudnn.version(),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
        )
    elif rt.device_type == "mps":
        settings["macos_version"] = platform.mac_ver()[0]
        if hasattr(torch.backends.mps, "get_name"):
            settings["accelerator"] = torch.backends.mps.get_name()
    return settings


def exact_training_identity(rt: RuntimeContext, datasets, teacher_sha256: str | None) -> dict:
    """Identify the runtime and file contents that an exact resume may reuse."""
    return {
        "device": rt.device_type, "dtype": str(rt.dtype), "torch_version": str(torch.__version__),
        "runtime": _numerical_runtime(rt), **training_input_identity(datasets, teacher_sha256),
    }


def _training_config(cfg: dict) -> dict:
    train = comparable_training_options(cfg["train"])
    data = comparable_data_options(cfg.get("data", {}))
    return {**cfg, "data": data, "train": {
        key: value for key, value in train.items() if key not in ("max_steps", "output_dir")
    }}


def same_training_recipe(saved: dict, current: dict) -> bool:
    """Compare settings independently of the destination and extended budget."""
    return _training_config(saved) == _training_config(current)


def check_exact_identity(state: dict, identity: dict) -> None:
    """Check every field recorded by v1, then save the full identity on the next step."""
    if state["version"] == 1:
        identity = {key: identity[key] for key in _LEGACY_IDENTITY_KEYS}
    if state["identity"] != identity:
        raise ValueError("Exact resume requires the same inputs, synthetic trajectories, and numerical runtime settings.")


def optimization_state_sha256(state: dict) -> str:
    """Bind initialized AdamW entries and scheduler state without copying the moments to CPU."""
    def describe_tensor(value: torch.Tensor) -> dict:
        if not isinstance(value, torch.Tensor):
            raise TypeError("Unexpected optimizer metadata.")
        # AdamW step counters are scalars. Moment values stay in the checkpoint tensors.
        layout = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if value.ndim == 0:
            layout["value"] = value.item()
        return layout

    metadata = {"optimizer": state["optimizer"], "scheduler": state["scheduler"]}
    if state.get("dmd") is not None:
        metadata["dmd_optimizer"] = state["dmd"]["optimizer"]
    return json_sha256(metadata, compact=False, default=describe_tensor)


def _validate_optimization_state(state: dict, exact: dict) -> None:
    try:
        if exact["version"] >= 3:
            # Parameters that have never produced a gradient legitimately have no state.
            if exact["optimization_sha256"] != optimization_state_sha256(state):
                raise ValueError("Optimization state changed.")
            return

        # Earlier exact runs used a single AdamW group and a fully connected gradient graph.
        scheduler = state["scheduler"]
        updates = scheduler["last_epoch"]
        if (type(updates) is not int or not 0 <= updates <= state["step"]
                or scheduler["_step_count"] != updates + 1
                or not {"base_lrs", "_last_lr", "lr_lambdas"} <= scheduler.keys()):
            raise ValueError("Incomplete legacy scheduler.")
        optimizers = [state["optimizer"]]
        if state.get("dmd") is not None:
            optimizers.append(state["dmd"]["optimizer"])
        for index, optimizer in enumerate(optimizers):
            group, = optimizer["param_groups"]
            entries = optimizer["state"]
            # Every update may have been skipped, independently for the fake score.
            if (entries or (index == 0 and updates)) and set(group["params"]) != entries.keys():
                raise ValueError("Incomplete legacy optimizer.")
            if any(not {"step", "exp_avg", "exp_avg_sq"} <= entry.keys() for entry in entries.values()):
                raise ValueError("Incomplete legacy AdamW moments.")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("Exact resume requires complete, matching optimizer and scheduler state.") from exc


def exact_schedule_steps(state: dict | None, configured_max: int) -> int:
    if state is None:
        return configured_max
    exact = state.get("exact_training")
    if (
        not isinstance(exact, dict) or type(exact.get("version")) is not int or not 1 <= exact["version"] <= _EXACT_VERSION
        or type(exact.get("schedule_steps")) is not int or exact["schedule_steps"] < 1
    ):
        raise ValueError("Exact resume requires a checkpoint created with train.resume_mode: exact.")
    # The regular resume path can initialize missing optional state. That changes an exact run.
    if not state.get("ema"):
        raise ValueError("Exact resume requires the saved EMA weights.")
    if exact["version"] >= 2:
        for field in ("action_branch_counts", "ema_updates", "ema_initialization"):
            if field not in state:
                raise ValueError(f"Exact resume requires the saved {field} to preserve teacher eligibility.")
    if exact["version"] >= 3 and "sampler_evidence" not in state:
        raise ValueError("Exact resume requires the saved sampler_evidence to preserve distillation eligibility.")
    if state["config"]["train"].get("ema_half_life_clips") is not None and not state.get("ema_schedule"):
        raise ValueError("Exact resume requires the saved sample-based EMA schedule.")
    identity = exact.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("Exact resume requires a saved training identity.")
    if identity.get("device") == "cuda" and identity.get("dtype") == "torch.float16":
        if not state.get("scaler") or (state.get("dmd") is not None and not state["dmd"].get("scaler")):
            raise ValueError("Exact resume requires the saved FP16 gradient scaler state.")
    _validate_optimization_state(state, exact)
    return exact["schedule_steps"]


def capture_exact_training(
    rt: RuntimeContext,
    generators: Mapping[str, torch.Generator],
    *,
    identity: dict,
    schedule_steps: int,
    consumed_batches: int,
) -> dict:
    algorithm, keys, position, has_gaussian, cached_gaussian = np.random.get_state()
    state = {
        "version": _EXACT_VERSION,
        "identity": identity,
        "schedule_steps": schedule_steps,
        "consumed_batches": consumed_batches,
        "python_rng": random.getstate(),
        "numpy_rng": (algorithm, torch.tensor(keys.astype(np.int64)), position, has_gaussian, cached_gaussian),
        "torch_rng": torch.get_rng_state(),
        "generators": {name: generator.get_state() for name, generator in generators.items()},
    }
    if rt.device_type == "cuda":
        state["accelerator_rng"] = torch.cuda.get_rng_state(rt.device)
    elif rt.device_type == "mps":
        state["accelerator_rng"] = torch.mps.get_rng_state()
    return state


def restore_exact_training(
    state: dict,
    saved_config: dict,
    current_config: dict,
    rt: RuntimeContext,
    generators: Mapping[str, torch.Generator],
    *,
    identity: dict,
    consumed_batches: int,
    saved_validation: dict | None = None,
    current_validation: dict | None = None,
) -> None:
    if not same_training_recipe(saved_config, current_config):
        raise ValueError("Exact resume needs the original training settings and input identities.")
    check_exact_identity(state, identity)
    if saved_validation is not None:
        if current_validation is None:
            raise ValueError("Missing current DiT validation protocol.")
        check_validation_protocol(saved_validation, current_validation)
    if state["consumed_batches"] != consumed_batches or state["generators"].keys() != generators.keys():
        raise ValueError("The exact training cursor or random streams do not match this checkpoint.")

    random.setstate(state["python_rng"])
    algorithm, keys, position, has_gaussian, cached_gaussian = state["numpy_rng"]
    np.random.set_state((algorithm, keys.numpy().astype(np.uint32), position, has_gaussian, cached_gaussian))
    torch.set_rng_state(state["torch_rng"])
    if rt.device_type == "cuda":
        torch.cuda.set_rng_state(state["accelerator_rng"], rt.device)
    elif rt.device_type == "mps":
        torch.mps.set_rng_state(state["accelerator_rng"])
    for name, generator in generators.items():
        generator.set_state(state["generators"][name])
