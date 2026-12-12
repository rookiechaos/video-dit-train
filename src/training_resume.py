import hashlib
import platform
import random
from collections.abc import Mapping

import numpy as np
import torch

from src.data import benchmark_data_identity
from src.runtime import RuntimeContext


_EXACT_VERSION = 2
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
    digest = hashlib.sha256()
    synthetic = {}
    for dataset in datasets:
        digest.update(f"{dataset.split}/{len(dataset)}\0".encode())
        if dataset.is_synthetic:
            # Probe both ends of the seed range without materializing the full training set.
            indices = [0, len(dataset) - 1] if len(dataset) > 1 else [0]
            synthetic[dataset.split] = benchmark_data_identity(dataset, indices, dataset.m_cfg.num_frames)
        for path in dataset.files:
            digest.update(path.name.encode())
            with path.open("rb") as handle:
                digest.update(hashlib.file_digest(handle, "sha256").digest())
    if teacher_sha256 is not None:
        # Match the legacy digest format without reopening the teacher path.
        digest.update(bytes.fromhex(teacher_sha256))
    return {
        "device": rt.device_type, "dtype": str(rt.dtype), "torch_version": str(torch.__version__),
        "inputs_sha256": digest.hexdigest(),
        "runtime": _numerical_runtime(rt), "synthetic": synthetic,
    }


def _training_config(cfg: dict) -> dict:
    train = {key: value for key, value in cfg["train"].items() if key not in ("max_steps", "output_dir")}
    return {**cfg, "train": train}


def exact_schedule_steps(state: dict | None, configured_max: int) -> int:
    if state is None:
        return configured_max
    exact = state.get("exact_training")
    if (
        not isinstance(exact, dict) or type(exact.get("version")) is not int or exact["version"] not in (1, _EXACT_VERSION)
        or type(exact.get("schedule_steps")) is not int or exact["schedule_steps"] < 1
    ):
        raise ValueError("Exact resume requires a checkpoint created with train.resume_mode: exact.")
    # The regular resume path can initialize missing optional state. That changes an exact run.
    if not state.get("ema"):
        raise ValueError("Exact resume requires the saved EMA weights.")
    if exact["version"] == _EXACT_VERSION:
        for field in ("action_branch_counts", "ema_updates", "ema_initialization"):
            if field not in state:
                raise ValueError(f"Exact resume requires the saved {field} to preserve teacher eligibility.")
    if state["config"]["train"].get("ema_half_life_clips") is not None and not state.get("ema_schedule"):
        raise ValueError("Exact resume requires the saved sample-based EMA schedule.")
    identity = exact.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("Exact resume requires a saved training identity.")
    if identity.get("device") == "cuda" and identity.get("dtype") == "torch.float16":
        if not state.get("scaler") or (state.get("dmd") is not None and not state["dmd"].get("scaler")):
            raise ValueError("Exact resume requires the saved FP16 gradient scaler state.")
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
) -> None:
    if _training_config(saved_config) != _training_config(current_config):
        raise ValueError("Exact resume needs the original training settings apart from output_dir and max_steps.")
    # Check every field recorded by v1, then save the full v2 identity on the next step.
    if state["version"] == 1:
        identity = {key: identity[key] for key in _LEGACY_IDENTITY_KEYS}
    if state["identity"] != identity:
        raise ValueError("Exact resume requires the same inputs, synthetic trajectories, and numerical runtime settings.")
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
