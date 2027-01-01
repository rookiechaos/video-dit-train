"""Velocity, guidance and progressive Euler objectives with teacher provenance."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError

import torch

from src.core.hashing import file_sha256
from src.core.runtime import RuntimeContext
from src.inference.guidance import (
    DEFAULT_CFG_GUIDANCE_SCALE,
    validate_guidance_branches,
    validate_guidance_scale,
)
from src.models.dit import CausalVideoDiT, DiTConfig
from src.noise import euler_timesteps
from src.data.pusht_provenance import CheckpointSources, capture_checkpoint_sources
from src.teacher_evidence import require_observed_branches, validate_sampler_evidence
from src.training.ema import ema_history
from src.data.video_cache import require_matching_video_space

DEFAULT_TEACHER_SAMPLING_STEPS = 8


@dataclass(frozen=True)
class VelocityDistillation:
    teacher: CausalVideoDiT
    weight: float
    action_dropout: float
    checkpoint: Path
    weights_key: str
    mode: str = "velocity"
    guidance_scale: float | None = 1.0
    teacher_sampling_steps: int | None = None
    init_from_teacher: bool = False
    on_policy_euler_prob: float = 0.0
    teacher_sha256: str | None = None
    sources: CheckpointSources | None = None

    @property
    def identity(self) -> dict:
        """Bind the target to the teacher bytes and selected weights independently of its path."""
        return {
            "mode": self.mode,
            "teacher_sha256": self.teacher_sha256,
            "teacher_weights": self.weights_key,
            "guidance_scale": self.guidance_scale,
            "teacher_sampling_steps": self.teacher_sampling_steps,
        }

    @property
    def effective_action_dropout(self) -> float:
        return self.action_dropout if self.mode == "velocity" else 0.0

    @property
    def student_sampling_steps(self) -> int | None:
        if self.teacher_sampling_steps is None:
            return None
        return self.teacher_sampling_steps // 2


def validate_distillation_resume(checkpoint: Mapping, distillation: VelocityDistillation | None) -> None:
    """Protect a continuing distillation stage while allowing a new objective and legacy checkpoints."""
    cfg = checkpoint["config"]
    if "distillation_identity" in checkpoint:
        _validate_teacher_identity(checkpoint, distillation)
    elif "sampler_evidence" in checkpoint:
        recipe = cfg.get("distillation") or {}
        if not isinstance(recipe, Mapping):
            raise ValueError("Invalid checkpoint distillation configuration.")
        mode = recipe.get("mode", "velocity")
        if mode in ("velocity", "cfg", "euler") and recipe.get("teacher_checkpoint") and _distillation_weight(recipe, mode):
            raise ValueError("Missing distillation identity for a tracked teacher.")
    validate_sampler_evidence(checkpoint, distilled_sampling_steps(cfg), distilled_guidance_scale(cfg))


def _validate_teacher_identity(checkpoint: Mapping, distillation: VelocityDistillation | None) -> None:
    previous = checkpoint["distillation_identity"]
    recipe = checkpoint["config"].get("distillation")
    if not isinstance(previous, Mapping) or not isinstance(recipe, Mapping):
        raise ValueError("Invalid checkpoint distillation identity.")
    mode = recipe.get("mode", "velocity")
    scale = 1.0
    steps = None
    if mode == "cfg":
        scale = _cfg_guidance_scale(recipe)
    elif mode == "euler":
        scale = _euler_guidance_scale(recipe)
        steps = _teacher_sampling_steps(recipe)
    digest = previous.get("teacher_sha256")
    if (mode not in ("cfg", "euler", "velocity") or mode != previous.get("mode")
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or not recipe.get("teacher_checkpoint") or not _distillation_weight(recipe, mode)
            or recipe.get("teacher_weights", "ema") != previous.get("teacher_weights")
            or scale != previous.get("guidance_scale") or steps != previous.get("teacher_sampling_steps")):
        raise ValueError("The checkpoint's distillation identity disagrees with its training configuration.")
    if distillation is not None and mode == distillation.mode and previous != distillation.identity:
        raise ValueError("Distillation resume requires the same teacher checkpoint contents, weights and sampler settings.")


def _distillation_weight(config: Mapping, mode: str) -> float:
    weight = config.get("weight", 1.0 if mode in ("cfg", "euler") else 0.5)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
        raise ValueError("distillation.weight must be a number between 0 and 1.")
    return float(weight)


def _cfg_guidance_scale(config: Mapping) -> float:
    return validate_guidance_scale(config.get("guidance_scale", DEFAULT_CFG_GUIDANCE_SCALE), "distillation.guidance_scale")


def _checkpoint_distillation(full_cfg: Mapping, modes: tuple[str, ...]) -> Mapping | None:
    config = full_cfg.get("distillation")
    if not isinstance(config, Mapping) or config.get("mode") not in modes:
        return None
    if config.get("teacher_checkpoint") in (None, "") or _distillation_weight(config, config["mode"]) == 0.0:
        return None
    return config


def _teacher_sampling_steps(config: Mapping) -> int:
    steps = config.get("teacher_sampling_steps", DEFAULT_TEACHER_SAMPLING_STEPS)
    if type(steps) is not int or steps < 2 or steps % 2:
        raise ValueError("distillation.teacher_sampling_steps must be an even integer of at least 2.")
    return steps


def on_policy_euler_probability(config: Mapping | None) -> float:
    """Read the probability of using student-visited Euler states."""
    if config is None:
        return 0.0
    if not isinstance(config, Mapping):
        raise ValueError("distillation must be a YAML mapping.")
    field = "distillation.on_policy_euler_prob"
    probability = config.get("on_policy_euler_prob", 0.0)
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
        raise ValueError(f"{field} must be a number between 0 and 1.")
    if probability:
        if (config.get("mode") != "euler" or config.get("teacher_checkpoint") in (None, "")
                or not _distillation_weight(config, "euler")):
            raise ValueError(f"{field} requires active Euler distillation with a teacher checkpoint.")
        if _teacher_sampling_steps(config) < 4:
            raise ValueError(f"{field} requires at least two student Euler steps.")
    return float(probability)


def _euler_guidance_scale(config: Mapping) -> float | None:
    scale = config.get("guidance_scale")
    return None if scale is None else validate_guidance_scale(scale, "distillation.guidance_scale")


def distilled_guidance_scale(full_cfg: Mapping) -> float | None:
    """Return the fixed guidance learned by the checkpoint, if any."""
    config = _checkpoint_distillation(full_cfg, ("cfg", "euler"))
    if config is None:
        post_training = full_cfg.get("post_training") or {}
        scale = post_training.get("guidance_scale")
        return None if scale is None else validate_guidance_scale(scale, "post_training.guidance_scale")
    if config["mode"] == "cfg":
        return _cfg_guidance_scale(config)
    return _euler_guidance_scale(config)


def distilled_sampling_steps(full_cfg: Mapping) -> int | None:
    """Return the coarse Euler step count learned by the checkpoint, if any."""
    config = _checkpoint_distillation(full_cfg, ("cfg", "euler"))
    if config is not None:
        # Legacy recipes could carry stale post_training fields alongside the active objective.
        return _teacher_sampling_steps(config) // 2 if config["mode"] == "euler" else None
    steps = (full_cfg.get("post_training") or {}).get("sampling_steps")
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError("post_training.sampling_steps must be a positive integer.")
    return steps


def inherited_sampler(full_cfg: Mapping) -> dict | None:
    """Resolve sampler metadata identically for warm starts and training resumes."""
    if _checkpoint_distillation(full_cfg, ("cfg", "euler")) is None:
        # Preserve the original field set for exact resume of legacy post-training runs.
        return full_cfg.get("post_training")
    return {"sampling_steps": distilled_sampling_steps(full_cfg), "guidance_scale": distilled_guidance_scale(full_cfg)}


def post_training_sampler(checkpoint: Mapping) -> dict | None:
    """Ordinary fine-tuning and DMD must start from an already trained sampler."""
    sampler = inherited_sampler(checkpoint["config"])
    if sampler and (sampler.get("sampling_steps") is not None or sampler.get("guidance_scale") is not None):
        # Both --resume and --init-from use model weights for the student.
        require_observed_branches(checkpoint, "model", conditional=True, null=False)
        if "action_branch_counts" in checkpoint:
            validate_teacher_weights(checkpoint, "model", "Post-training sampler")
        else:
            _validate_legacy_sampler(checkpoint, "model")
    return sampler


def is_standard_teacher(checkpoint: Mapping) -> bool:
    """Exclude generators and models with baked sampling policies from ordinary score targets."""
    cfg = checkpoint["config"]
    if distilled_sampling_steps(cfg) is not None or distilled_guidance_scale(cfg) is not None:
        return False
    recipe = cfg.get("distillation")
    return checkpoint.get("dmd") is None and not (isinstance(recipe, Mapping) and recipe.get("mode") == "dmd")


def checkpoint_action_dropout(checkpoint: Mapping, weights_key: str, model_cfg: DiTConfig | None = None) -> float:
    """Resolve the selected weights' actual branch policy, including unchanged inherited EMA weights."""
    if weights_key == "ema" and "ema_effective_action_dropout" in checkpoint:
        return checkpoint["ema_effective_action_dropout"]
    if "effective_action_dropout" in checkpoint:
        return checkpoint["effective_action_dropout"]
    if not is_standard_teacher(checkpoint):
        return 0.0
    return (model_cfg or DiTConfig.from_mapping(checkpoint["config"]["model"])).action_dropout


def _validate_legacy_sampler(checkpoint: Mapping, weights_key: str) -> None:
    """Reject explicit evidence of an untrained sampler, including old teacher-initialized students."""
    cfg = checkpoint["config"]
    if "sampler_evidence" in checkpoint or _checkpoint_distillation(cfg, ("cfg", "euler")) is None:
        return  # Ordinary post-training can start from an already qualified student.
    schedule = checkpoint.get("scheduler") or {}
    if not isinstance(schedule, Mapping):
        raise ValueError("Invalid legacy sampler scheduler.")
    rates = schedule.get("base_lrs")
    if rates is not None and not isinstance(rates, (list, tuple)):
        raise ValueError("Invalid legacy sampler learning rates.")
    no_learning_rate = all(rate == 0 for rate in rates) if rates else (cfg.get("train") or {}).get("lr") == 0
    if schedule.get("last_epoch") == 0 or no_learning_rate:
        raise ValueError(f"The {weights_key} weights have no successful updates for the distilled sampler.")


def validate_weight_tensors(weights: Mapping, *, context: str, require_projection: bool = True) -> None:
    """Validate raw checkpoint tensors before load_state_dict can silently cast them to FP32."""
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f"Missing weights for {context}.")
    if any(not torch.is_tensor(tensor) or not tensor.is_floating_point() for tensor in weights.values()):
        raise ValueError(f"Expected floating-point weights for {context}.")
    # Aggregate on device before reading the result for live EMA and model checks.
    finite = torch.stack([torch.isfinite(tensor.float()).all() for tensor in weights.values()]).all()
    if require_projection and (head := weights.get("unpatch.weight")) is not None:
        is_finite, has_projection = torch.stack([finite, head.float().ne(0).any()]).tolist()
    else:
        is_finite, has_projection = bool(finite), not require_projection
    if not is_finite:
        raise ValueError(f"Nonfinite weights for {context}.")
    if not has_projection:
        raise ValueError(f"The {context} has a missing or zero output projection.")


def _teacher_weights(checkpoint: Mapping, weights_key: str, context: str) -> Mapping:
    # Exported weights may predate the step field. An explicit zero denotes an initializer.
    if "step" in checkpoint and (type(checkpoint["step"]) is not int or checkpoint["step"] < 1):
        raise ValueError(f"{context} must have a positive training step.")
    weights = checkpoint.get(weights_key)
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f"{context} has no {weights_key!r} weights.")
    if weights_key == "ema":
        updates, origin = ema_history(checkpoint)
        if updates == 0 and origin in ("random", "teacher"):
            raise ValueError(f"The EMA has never been updated for this sampler in {context}. Choose a later checkpoint.")
    _validate_legacy_sampler(checkpoint, weights_key)
    return weights


def validate_teacher_weights(checkpoint: Mapping, weights_key: str, context: str) -> None:
    """Check selected weights independently of the other weight set or requested guidance."""
    weights = _teacher_weights(checkpoint, weights_key, context)
    validate_weight_tensors(weights, context=f"{weights_key} weights in {context}")


def supports_cfg_teacher(checkpoint: Mapping, model_cfg: DiTConfig, weights_key: str = "ema") -> bool:
    """Apply the same eligibility checks to CFG experiments and frozen teachers."""
    try:
        validate_distillation_resume(checkpoint, None)
        validate_checkpoint_guidance(
            checkpoint, model_cfg, DEFAULT_CFG_GUIDANCE_SCALE, "CFG teacher", weights_key=weights_key, require_standard=True,
        )
        validate_teacher_weights(checkpoint, weights_key, "CFG teacher")
    except ValueError:
        return False
    return True


def validate_checkpoint_guidance(
    checkpoint: Mapping, model_cfg: DiTConfig, scale: float, context: str, *, weights_key: str, require_standard: bool = False,
) -> None:
    """Legacy single-pass students can have an obsolete dropout in their recipe."""
    standard = is_standard_teacher(checkpoint)
    if not standard and (require_standard or scale != 1.0):
        raise ValueError(f"{context} requires a standard teacher with action_dropout and no baked sampling policy.")
    dropout = checkpoint_action_dropout(checkpoint, weights_key, model_cfg)
    validate_guidance_branches(dropout, scale, context)
    _teacher_weights(checkpoint, weights_key, context)
    require_observed_branches(checkpoint, weights_key, conditional=scale != 0.0, null=scale != 1.0)


@torch.no_grad()
def on_policy_euler_inputs(
    model: torch.nn.Module,
    interpolated: torch.Tensor,
    initial_noise: torch.Tensor,
    timesteps: torch.Tensor,
    actions: torch.Tensor,
    frame_mask: torch.Tensor,
    *,
    probability: float,
    sampling_steps: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Roll selected forecasts from noise to their supervised timestep with the current student."""
    if probability == 0:
        return interpolated, frame_mask.new_zeros(frame_mask.shape[0])

    forecast_times = timesteps.masked_fill(~frame_mask, 0.0).amax(dim=1)
    target_step = ((1.0 - forecast_times) * sampling_steps).round().long().clamp(0, sampling_steps - 1)
    selected = (target_step > 0) & frame_mask.any(dim=1)
    if probability < 1:
        selected &= torch.rand(selected.shape, device=selected.device) < probability
    indices = selected.nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        return interpolated, selected

    selected_mask = frame_mask[indices]
    selected_times = timesteps[indices]
    selected_actions = actions[indices]
    target_step = target_step[indices]
    target_input = interpolated[indices]
    broadcast_mask = selected_mask[:, None, :, None, None]
    state = torch.where(broadcast_mask, initial_noise[indices].float(), target_input.float())
    keep_actions = selected_mask.new_zeros((indices.numel(), 1, 1))
    rollin_grid = euler_timesteps(sampling_steps)[:int(target_step.max())]

    was_training = model.training
    model.eval()
    try:
        with torch.amp.autocast(state.device.type, dtype=dtype, enabled=dtype != torch.float32, cache_enabled=False):
            for step, time in enumerate(rollin_grid):
                active = selected_mask & (target_step[:, None] > step)
                times = torch.where(active, time, selected_times)
                velocity = model(state, times, selected_actions, action_drop_mask=keep_actions).float()
                state.sub_(velocity.masked_fill(~active[:, None, :, None, None], 0.0), alpha=1.0 / sampling_steps)
    finally:
        model.train(was_training)

    result = interpolated.clone()
    result[indices] = torch.where(broadcast_mask, state.to(interpolated.dtype), target_input)
    return result, selected


def euler_distillation_target(
    teacher: torch.nn.Module,
    xt: torch.Tensor,
    timesteps: torch.Tensor,
    actions: torch.Tensor,
    action_drop_mask: torch.Tensor,
    frame_mask: torch.Tensor,
    teacher_sampling_steps: int,
) -> torch.Tensor:
    """Convert two fine Euler updates into one FP32 velocity on the forecast frames."""
    delta = 1.0 / teacher_sampling_steps
    coarse_steps = teacher_sampling_steps // 2
    # Look up the midpoint from the sampler's grid to preserve its rounding.
    midpoint_grid = timesteps.new_tensor(euler_timesteps(teacher_sampling_steps)[1::2])
    coarse_indices = ((1.0 - timesteps) * coarse_steps).round().long().clamp(0, coarse_steps - 1)
    midpoint_times = torch.where(frame_mask, midpoint_grid[coarse_indices], timesteps)
    excluded = ~frame_mask[:, None, :, None, None]

    start = xt.float()
    first_velocity = teacher(xt, timesteps, actions, action_drop_mask=action_drop_mask)
    midpoint = torch.sub(start, first_velocity.float().masked_fill(excluded, 0.0), alpha=delta)
    second_velocity = teacher(midpoint, midpoint_times, actions, action_drop_mask=action_drop_mask)
    endpoint = torch.sub(midpoint, second_velocity.float().masked_fill(excluded, 0.0), alpha=delta)
    return ((start - endpoint) / (2.0 * delta)).masked_fill(excluded, 0.0)


def load_frozen_teacher(
    checkpoint: Path, weights_key: str, student_cfg: DiTConfig, *,
    require_conditional: bool = True, require_null: bool = False,
    student_data: Mapping | None = None,
) -> tuple[CausalVideoDiT, Mapping, str]:
    """Load and fingerprint the same checkpoint for velocity, CFG, Euler and DMD supervision."""
    # Checkpoints also hold optimizer state. Map their storage without eagerly reading it.
    try:
        before = checkpoint.stat()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError) as exc:
        raise ValueError(f"Could not read teacher checkpoint {checkpoint}.") from exc

    saved_config = state.get("config") if isinstance(state, Mapping) else None
    model_config = saved_config.get("model") if isinstance(saved_config, Mapping) else None
    if not isinstance(model_config, Mapping):
        raise ValueError(f"Teacher checkpoint {checkpoint} must contain config.model from train.py.")
    require_matching_video_space(student_data, saved_config, source="Teacher checkpoint")
    validate_distillation_resume(state, None)

    teacher_weights = _teacher_weights(state, weights_key, f"Teacher checkpoint {checkpoint}")

    try:
        teacher_cfg = DiTConfig.from_mapping(model_config)
    except (AssertionError, TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError(f"Invalid model configuration in teacher checkpoint {checkpoint}.") from exc

    dropout = checkpoint_action_dropout(state, weights_key, teacher_cfg)
    if type(dropout) not in (int, float) or not 0.0 <= dropout <= 1.0:
        raise ValueError(f"Invalid effective action_dropout in teacher checkpoint {checkpoint}.")
    if require_conditional and dropout == 1.0:
        raise ValueError("The teacher dropped every action. Choose a teacher trained with action_dropout below 1.")
    if require_null and (not is_standard_teacher(state) or dropout == 0.0):
        raise ValueError(
            "Distillation needs a standard teacher trained on the null-action branch with action_dropout > 0. "
            "For conditional-only velocity distillation, set student model.action_dropout to 0."
        )
    require_observed_branches(state, weights_key, conditional=require_conditional, null=require_null)
    validate_weight_tensors(teacher_weights, context=f"{weights_key} teacher in {checkpoint}")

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

    digest = file_sha256(checkpoint)
    after = checkpoint.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
    ):
        raise ValueError(f"The teacher checkpoint changed while loading {checkpoint}.")
    return teacher.requires_grad_(False).eval(), state, digest


def load_velocity_distillation(
    config: dict | None,
    student_cfg: DiTConfig,
    rt: RuntimeContext,
    *, student_data: Mapping | None = None,
) -> VelocityDistillation | None:
    """Load a frozen teacher from a full training checkpoint when enabled."""
    if config is None:
        return None
    on_policy_probability = on_policy_euler_probability(config)

    checkpoint_path = config.get("teacher_checkpoint")
    if checkpoint_path is None or checkpoint_path == "":
        return None

    mode = config.get("mode", "velocity")
    weight = _distillation_weight(config, mode)
    if weight == 0:
        return None
    if mode not in ("velocity", "cfg", "euler"):
        raise ValueError("distillation.mode must be 'velocity', 'cfg', or 'euler'.")
    guidance_scale = _cfg_guidance_scale(config) if mode == "cfg" else 1.0
    teacher_sampling_steps = None
    init_from_teacher = False
    if mode == "euler":
        teacher_sampling_steps = _teacher_sampling_steps(config)
        init_from_teacher = config.get("init_from_teacher", True)
        if not isinstance(init_from_teacher, bool):
            raise ValueError("distillation.init_from_teacher must be a boolean.")

    if not isinstance(checkpoint_path, (str, Path)):
        raise ValueError("distillation.teacher_checkpoint must be a file path.")
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    weights_key = config.get("teacher_weights", "ema")
    if weights_key not in ("ema", "model"):
        raise ValueError("distillation.teacher_weights must be 'ema' or 'model'.")

    teacher, state, digest = load_frozen_teacher(
        checkpoint, weights_key, student_cfg, student_data=student_data,
        require_conditional=student_cfg.action_dropout < 1.0 if mode == "velocity" else guidance_scale != 0.0,
        require_null=student_cfg.action_dropout > 0.0 if mode == "velocity" else guidance_scale != 1.0,
    )
    saved_config = state["config"]
    if mode == "velocity" and not is_standard_teacher(state):
        raise ValueError("Velocity distillation requires a standard flow teacher without a baked sampling policy.")
    if mode == "cfg":
        validate_checkpoint_guidance(
            state, teacher.cfg, guidance_scale, "CFG distillation", weights_key=weights_key, require_standard=True,
        )
    elif mode == "euler":
        guidance_scale = distilled_guidance_scale(saved_config)
        if "guidance_scale" in config and _euler_guidance_scale(config) != guidance_scale:
            raise ValueError("Euler distillation inherits its teacher's guidance scale. Omit distillation.guidance_scale.")
        saved_steps = distilled_sampling_steps(saved_config)
        if saved_steps is not None and saved_steps != teacher_sampling_steps:
            raise ValueError(
                f"Teacher checkpoint {checkpoint} was distilled for {saved_steps} Euler steps. "
                f"Set distillation.teacher_sampling_steps to {saved_steps}."
            )

    return VelocityDistillation(
        teacher.to(rt.device), weight, student_cfg.action_dropout, checkpoint, weights_key, mode, guidance_scale,
        teacher_sampling_steps, init_from_teacher, on_policy_probability, teacher_sha256=digest,
        sources=capture_checkpoint_sources(checkpoint, state),
    )
