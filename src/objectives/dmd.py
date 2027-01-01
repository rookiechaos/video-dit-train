"""Distribution matching distillation with a trainable fake score model."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from src.core.runtime import RuntimeContext
from src.inference.guidance import cfg_velocity, validate_guidance_scale
from src.models.dit import CausalVideoDiT
from src.objectives.distillation import (
    is_standard_teacher,
    load_frozen_teacher,
    validate_checkpoint_guidance,
)
from src.data.pusht_provenance import CheckpointSources, capture_checkpoint_sources


@dataclass(frozen=True)
class DMD:
    real_model: torch.nn.Module
    fake_model: torch.nn.Module
    checkpoint: Path
    teacher_sha256: str
    teacher_weights: str
    guidance_scale: float
    weight: float
    fake_lr: float
    t_min: float
    t_max: float
    dtype: torch.dtype
    fake_updates_per_student_step: int = 1
    sources: CheckpointSources | None = None

    @property
    def identity(self) -> dict:
        """Record the immutable teacher and objective settings for resume."""
        identity = {
            "teacher_sha256": self.teacher_sha256,
            "teacher_weights": self.teacher_weights,
            "guidance_scale": self.guidance_scale,
            "weight": self.weight,
            "fake_score_lr": self.fake_lr,
            "t_min": self.t_min,
            "t_max": self.t_max,
        }
        if self.fake_updates_per_student_step != 1:
            identity["fake_updates_per_student_step"] = self.fake_updates_per_student_step
        return identity

    def _score_inputs(
        self,
        generated: torch.Tensor,
        observed: torch.Tensor,
        actions: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if (
            generated.ndim != 5 or observed.ndim != 5
            or generated.shape[:2] != observed.shape[:2] or generated.shape[3:] != observed.shape[3:]
            or generated.shape[2] < 1 or observed.shape[2] < 1
            or actions.ndim != 3
            or actions.shape[:2] != (generated.shape[0], observed.shape[2] + generated.shape[2])
        ):
            raise ValueError("DMD expects matching latent grids and actions covering the observed and generated frames.")

        clean = generated.detach().float()
        actions = actions.detach()
        rng_device = clean.device if generator is None else generator.device
        batch_size = clean.shape[0]
        prefix_frames = observed.shape[2]
        t = torch.rand((batch_size, 1), device=rng_device, dtype=torch.float32, generator=generator).to(clean.device)
        t = t * (self.t_max - self.t_min) + self.t_min
        noise = torch.randn(clean.shape, device=rng_device, dtype=torch.float32, generator=generator).to(clean.device)
        t_view = t.view(batch_size, 1, 1, 1, 1)
        noisy = (1.0 - t_view) * clean + t_view * noise
        latent = torch.cat((observed.detach().float(), noisy), dim=2)
        times = torch.cat((t.new_zeros((batch_size, prefix_frames)), t.expand(-1, clean.shape[2])), dim=1)
        keep_actions = torch.zeros((batch_size, 1, 1), device=actions.device, dtype=torch.bool)

        return clean, noise, noisy, t_view, latent, times, keep_actions

    def _fake_velocity(self, latent, times, actions, keep_actions, prefix_frames):
        with torch.amp.autocast(latent.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            velocity = self.fake_model(latent, times, actions.detach(), action_drop_mask=keep_actions)
        return velocity[:, :, prefix_frames:].float()

    def fake_loss(self, generated: torch.Tensor, observed: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Fit the fake score to frozen student samples with fresh noise."""
        clean, noise, _, _, latent, times, keep_actions = self._score_inputs(generated, observed, actions)
        fake_velocity = self._fake_velocity(latent, times, actions, keep_actions, observed.shape[2])
        return F.mse_loss(fake_velocity, noise - clean)

    def losses(
        self,
        generated: torch.Tensor,
        observed: torch.Tensor,
        actions: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score two generated blocks after a shared noise draw and a clean prefix."""
        clean, noise, noisy, t_view, latent, times, keep_actions = self._score_inputs(
            generated, observed, actions, generator=generator,
        )
        prefix_frames = observed.shape[2]
        fake_velocity = self._fake_velocity(latent, times, actions, keep_actions, prefix_frames)
        fake_loss = F.mse_loss(fake_velocity, noise - clean)

        with torch.no_grad():
            with torch.amp.autocast(clean.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
                real_velocity = cfg_velocity(self.real_model, latent, times, actions.detach(), self.guidance_scale)
            real_clean = noisy - t_view * real_velocity[:, :, prefix_frames:].float()
            fake_clean = noisy - t_view * fake_velocity.detach()
            scale = (clean - real_clean).abs().mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
            gradient = (fake_clean - real_clean) / scale
            target = clean - gradient

        generator_loss = 0.5 * F.mse_loss(generated.float(), target)
        return generator_loss, fake_loss


def build_dmd(
    config: Mapping | None,
    student: CausalVideoDiT,
    rt: RuntimeContext,
    *,
    guidance_scale: float | None,
    student_data: Mapping | None = None,
) -> DMD | None:
    """Load the frozen real score and initialize an independent fake score model."""
    if config is None:
        return None
    if not isinstance(config, Mapping) or config.get("mode") != "dmd":
        raise ValueError("DMD requires a distillation mapping with mode 'dmd'.")
    if rt.is_dist or rt.sequence_parallel_size != 1 or rt.device_type not in ("cpu", "cuda", "mps"):
        raise ValueError("DMD requires dense, single-device training on CPU, CUDA, or MPS.")

    checkpoint = config.get("teacher_checkpoint")
    if not isinstance(checkpoint, (str, Path)) or checkpoint == "":
        raise ValueError("DMD requires distillation.teacher_checkpoint.")
    checkpoint = Path(checkpoint).expanduser().resolve()
    weights_key = config.get("teacher_weights", "ema")
    if weights_key not in ("model", "ema"):
        raise ValueError("distillation.teacher_weights must be 'model' or 'ema'.")
    weight = validate_guidance_scale(config.get("weight", 1.0), "distillation.weight")
    fake_lr = validate_guidance_scale(config.get("fake_score_lr", 1e-4), "distillation.fake_score_lr")
    fake_updates = config.get("fake_updates_per_student_step", 1)
    if type(fake_updates) is not int or fake_updates < 1:
        raise ValueError("distillation.fake_updates_per_student_step must be a positive integer.")
    t_min = validate_guidance_scale(config.get("t_min", 0.02), "distillation.t_min")
    t_max = validate_guidance_scale(config.get("t_max", 0.98), "distillation.t_max")
    scale = 1.0 if guidance_scale is None else validate_guidance_scale(guidance_scale, "DMD guidance scale")
    if weight == 0 or fake_lr == 0:
        raise ValueError("distillation.weight and distillation.fake_score_lr must be positive for DMD.")
    if not t_min < t_max <= 1.0:
        raise ValueError("DMD requires 0 <= distillation.t_min < distillation.t_max <= 1.")

    real, state, digest = load_frozen_teacher(
        checkpoint, weights_key, student.cfg, student_data=student_data,
        require_conditional=scale != 0.0, require_null=scale != 1.0,
    )
    if not is_standard_teacher(state):
        raise ValueError("DMD requires a standard flow-matching teacher without baked guidance or Euler distillation.")
    validate_checkpoint_guidance(state, real.cfg, scale, "DMD teacher CFG", weights_key=weights_key)
    sources = capture_checkpoint_sources(checkpoint, state)
    del state

    fake = deepcopy(student).requires_grad_(True).train().to(rt.device)
    return DMD(real.to(rt.device), fake, checkpoint, digest, weights_key, scale, weight, fake_lr, t_min, t_max, rt.dtype,
               fake_updates_per_student_step=fake_updates, sources=sources)
