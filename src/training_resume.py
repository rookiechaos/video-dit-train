import hashlib
import random
from collections.abc import Mapping

import numpy as np
import torch

from src.runtime import RuntimeContext


def exact_training_identity(rt: RuntimeContext, datasets, teacher_sha256: str | None) -> dict:
    """Identify the runtime and file contents that an exact resume may reuse."""
    digest = hashlib.sha256()
    for dataset in datasets:
        digest.update(f"{dataset.split}/{len(dataset)}\0".encode())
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
    }


def _training_config(cfg: dict) -> dict:
    train = {key: value for key, value in cfg["train"].items() if key not in ("max_steps", "output_dir")}
    return {**cfg, "train": train}


def exact_schedule_steps(state: dict | None, configured_max: int) -> int:
    if state is None:
        return configured_max
    exact = state.get("exact_training")
    if (
        not isinstance(exact, dict) or exact.get("version") != 1
        or type(exact.get("schedule_steps")) is not int or exact["schedule_steps"] < 1
    ):
        raise ValueError("Exact resume requires a checkpoint created with train.resume_mode: exact.")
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
        "version": 1,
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
    if state["identity"] != identity:
        raise ValueError("Exact resume requires the same inputs, PyTorch version, accelerator type, and precision.")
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
