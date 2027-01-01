"""Compatibility imports for the original velocity and Euler training API."""

# Keep the historical module path used by callers instrumenting torch.load and torch.rand.
import torch as torch

from src.objectives.distillation import (
    DEFAULT_TEACHER_SAMPLING_STEPS,
    VelocityDistillation,
    checkpoint_action_dropout,
    distilled_guidance_scale,
    distilled_sampling_steps,
    euler_distillation_target,
    inherited_sampler,
    is_standard_teacher,
    load_frozen_teacher,
    load_velocity_distillation,
    on_policy_euler_inputs,
    on_policy_euler_probability,
    post_training_sampler,
    supports_cfg_teacher,
    validate_checkpoint_guidance,
    validate_distillation_resume,
    validate_teacher_weights,
    validate_weight_tensors,
)

__all__ = (
    "DEFAULT_TEACHER_SAMPLING_STEPS", "VelocityDistillation", "checkpoint_action_dropout",
    "distilled_guidance_scale", "distilled_sampling_steps", "euler_distillation_target",
    "inherited_sampler", "is_standard_teacher", "load_frozen_teacher", "load_velocity_distillation",
    "on_policy_euler_inputs", "on_policy_euler_probability", "post_training_sampler",
    "supports_cfg_teacher", "validate_checkpoint_guidance", "validate_distillation_resume",
    "validate_teacher_weights", "validate_weight_tensors",
)
