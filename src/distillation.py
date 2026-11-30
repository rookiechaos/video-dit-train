from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

import torch

from src.model import CausalVideoDiT, DiTConfig
from src.runtime import RuntimeContext


@dataclass(frozen=True)
class VelocityDistillation:
    teacher: CausalVideoDiT
    weight: float
    action_dropout: float
    checkpoint: Path
    weights_key: str


def load_velocity_distillation(
    config: dict | None,
    student_cfg: DiTConfig,
    rt: RuntimeContext,
) -> VelocityDistillation | None:
    """Load a frozen teacher from a full training checkpoint when enabled."""
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError("distillation must be a YAML mapping.")

    checkpoint_path = config.get("teacher_checkpoint")
    if checkpoint_path is None or checkpoint_path == "":
        return None

    weight = config.get("weight", 0.5)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
        raise ValueError("distillation.weight must be a number between 0 and 1.")
    if weight == 0:
        return None

    if not isinstance(checkpoint_path, (str, Path)):
        raise ValueError("distillation.teacher_checkpoint must be a file path.")
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    weights_key = config.get("teacher_weights", "ema")
    if weights_key not in ("ema", "model"):
        raise ValueError("distillation.teacher_weights must be 'ema' or 'model'.")

    # Checkpoints also hold optimizer state. Map their storage without eagerly reading it.
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except (RuntimeError, ValueError, EOFError, UnpicklingError) as exc:
        raise ValueError(f"Could not read teacher checkpoint {checkpoint}.") from exc

    saved_config = state.get("config") if isinstance(state, Mapping) else None
    model_config = saved_config.get("model") if isinstance(saved_config, Mapping) else None
    if not isinstance(model_config, Mapping):
        raise ValueError(f"Teacher checkpoint {checkpoint} must contain config.model from train.py.")

    teacher_weights = state.get(weights_key)
    if not isinstance(teacher_weights, Mapping) or not teacher_weights:
        raise ValueError(f"Teacher checkpoint {checkpoint} has no {weights_key!r} weights.")

    try:
        teacher_cfg = DiTConfig.from_mapping(model_config)
    except (AssertionError, TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError(f"Invalid model configuration in teacher checkpoint {checkpoint}.") from exc

    mismatches = []
    for key in ("in_channels", "spatial_size", "action_dim"):
        teacher_value = getattr(teacher_cfg, key)
        student_value = getattr(student_cfg, key)
        if teacher_value != student_value:
            mismatches.append(f"{key} (teacher {teacher_value}, student {student_value})")
    if teacher_cfg.num_frames < student_cfg.num_frames:
        mismatches.append(
            f"num_frames (teacher supports {teacher_cfg.num_frames}, student needs {student_cfg.num_frames})"
        )
    if mismatches:
        joined = ", ".join(mismatches)
        raise ValueError(f"Teacher checkpoint {checkpoint} has incompatible input settings for {joined}.")

    # Constructing a model initializes its parameters before loading the checkpoint.
    with torch.random.fork_rng(devices=[]):
        teacher = CausalVideoDiT(teacher_cfg)
    try:
        teacher.load_state_dict(teacher_weights)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Could not load {weights_key!r} weights from teacher checkpoint {checkpoint}.") from exc

    teacher.requires_grad_(False).eval().to(rt.device)
    return VelocityDistillation(teacher, float(weight), student_cfg.action_dropout, checkpoint, weights_key)
