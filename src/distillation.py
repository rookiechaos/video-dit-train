from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

import torch

from src.guidance import DEFAULT_CFG_GUIDANCE_SCALE, validate_guidance_scale
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import RuntimeContext


@dataclass(frozen=True)
class VelocityDistillation:
    teacher: CausalVideoDiT
    weight: float
    action_dropout: float
    checkpoint: Path
    weights_key: str
    mode: str = "velocity"
    guidance_scale: float = 1.0


def _distillation_weight(config: Mapping, mode: str) -> float:
    weight = config.get("weight", 1.0 if mode == "cfg" else 0.5)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
        raise ValueError("distillation.weight must be a number between 0 and 1.")
    return float(weight)


def _cfg_guidance_scale(config: Mapping) -> float:
    return validate_guidance_scale(config.get("guidance_scale", DEFAULT_CFG_GUIDANCE_SCALE), "distillation.guidance_scale")


def distilled_guidance_scale(full_cfg: Mapping) -> float | None:
    """Return the fixed guidance scale of an actively CFG-distilled checkpoint."""
    config = full_cfg.get("distillation")
    if not isinstance(config, Mapping) or config.get("mode") != "cfg":
        return None
    if config.get("teacher_checkpoint") in (None, "") or _distillation_weight(config, "cfg") == 0.0:
        return None
    return _cfg_guidance_scale(config)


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

    mode = config.get("mode", "velocity")
    weight = _distillation_weight(config, mode)
    if weight == 0:
        return None
    if mode not in ("velocity", "cfg"):
        raise ValueError("distillation.mode must be 'velocity' or 'cfg'.")
    guidance_scale = _cfg_guidance_scale(config) if mode == "cfg" else 1.0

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

    if mode == "cfg":
        if distilled_guidance_scale(saved_config) is not None:
            raise ValueError(f"CFG distillation requires a standard teacher. {checkpoint} already uses distilled guidance.")
        if not 0.0 < teacher_cfg.action_dropout < 1.0:
            raise ValueError(f"CFG teacher checkpoint {checkpoint} requires model.action_dropout strictly between 0 and 1.")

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
    return VelocityDistillation(
        teacher, weight, student_cfg.action_dropout, checkpoint, weights_key, mode, guidance_scale
    )
