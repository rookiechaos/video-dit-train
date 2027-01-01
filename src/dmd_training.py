"""Manage the score optimizer separately from the student's gradient accumulation."""

import math

import torch

from src.dmd import DMD
from src.dmd_rollout import generate_dmd_rollout
from src.models.dit import CausalVideoDiT
from src.noise import SamplerAlignedNoise
from src.runtime import RuntimeContext


class DMDTraining:
    def __init__(
        self, objective: DMD, window: SamplerAlignedNoise, rt: RuntimeContext, *,
        weight_decay: float, grad_accum: int,
    ):
        self.objective = objective
        self.window = window
        self.grad_accum = grad_accum
        self.optimizer = torch.optim.AdamW(
            objective.fake_model.parameters(), lr=objective.fake_lr, betas=(0.9, 0.95), weight_decay=weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=rt.device_type == "cuda" and rt.dtype == torch.float16)
        self._batches = []
        self._logged_loss = 0.0

    def state_dict(self) -> dict:
        return {
            "identity": self.objective.identity,
            "fake_model": self.objective.fake_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }

    def load_state_dict(self, state: dict | None) -> None:
        if not isinstance(state, dict) or state.get("identity") != self.objective.identity:
            raise ValueError("DMD resume requires matching teacher and score settings. Use --init-from for a new run.")
        self.objective.fake_model.load_state_dict(state["fake_model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if scaler_state := state.get("scaler"):
            self.scaler.load_state_dict(scaler_state)

    def begin_step(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self._logged_loss = 0.0
        self._batches.clear()

    def _backward_score(self, loss: torch.Tensor, log: bool) -> None:
        self.scaler.scale(loss / self.grad_accum).backward()
        if log:
            self._logged_loss += float(loss.detach()) / self.grad_accum

    def student_loss(
        self, student: CausalVideoDiT, x0: torch.Tensor, actions: torch.Tensor, *, log: bool,
    ) -> torch.Tensor:
        """Use one rollout for the student target and the first fake score update."""
        observed = x0[:, :, :self.window.context_frames]
        noise = torch.randn_like(x0[:, :, self.window.context_frames:])
        steps = torch.randint(self.window.sampling_steps, (2,), device="cpu").tolist()
        generated = generate_dmd_rollout(
            student, observed, actions, noise, block_frames=self.window.prediction_frames,
            sampling_steps=self.window.sampling_steps, dtype=self.objective.dtype, gradient_steps=tuple(steps),
        )
        loss, fake_loss = self.objective.losses(generated, observed, actions)
        self._backward_score(fake_loss, log)
        if self.objective.fake_updates_per_student_step > 1:
            self._batches.append((generated.detach(), observed.detach(), actions.detach()))
        return loss * self.objective.weight

    def finish_step(self, *, log: bool) -> dict:
        """Take additional score updates on detached rollouts with fresh noise."""
        updates = 0
        for index in range(self.objective.fake_updates_per_student_step):
            if index:
                self.optimizer.zero_grad(set_to_none=True)
                for batch in self._batches:
                    self._backward_score(self.objective.fake_loss(*batch), log)
            self.scaler.unscale_(self.optimizer)
            norm = float(torch.nn.utils.clip_grad_norm_(self.objective.fake_model.parameters(), max_norm=1.0))
            scale_before = self.scaler.get_scale()
            if math.isfinite(norm):
                self.scaler.step(self.optimizer)
            self.scaler.update()
            if math.isfinite(norm) and self.scaler.get_scale() >= scale_before:
                updates += 1
        self._batches.clear()
        if not log:
            return {}
        return {
            "dmd_fake_score_loss": round(self._logged_loss / self.objective.fake_updates_per_student_step, 6),
            "dmd_fake_grad_norm": round(norm, 4) if math.isfinite(norm) else -1.0,
            "dmd_fake_score_updates": updates,
        }
