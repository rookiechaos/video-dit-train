"""Training progress and mutable model state. Checkpoints retain the existing dictionary format."""

from dataclasses import dataclass, field
from pathlib import Path

import torch

from src.compression_schedule import CompressionState
from src.models.dit import CausalVideoDiT
from src.teacher_evidence import ActionBranchCounts
from src.training.ema import EMAModel
from src.xla_optimizer import XlaLRSchedule


class TrainingOptionError(ValueError):
    """Invalid combination of launch options and a training recipe."""


@dataclass(frozen=True)
class TrainingOptions:
    resume: str | None = None
    init_from: str | None = None
    allow_unverified_splits: bool = False
    profile_warmup_steps: int | None = None
    profile_steps: int | None = None

    def __post_init__(self):
        if self.resume is not None and self.init_from is not None:
            raise TrainingOptionError("Choose either resume or init_from.")
        for name in ("resume", "init_from"):
            path = getattr(self, name)
            if path is not None:
                if not isinstance(path, (str, Path)) or not str(path).strip():
                    raise TrainingOptionError(f"{name} requires a checkpoint path.")
                object.__setattr__(self, name, str(Path(path).resolve()))
        if type(self.allow_unverified_splits) is not bool:
            raise TrainingOptionError("allow_unverified_splits must be a boolean.")
        if self.profile_steps is not None and (type(self.profile_steps) is not int or self.profile_steps < 1):
            raise TrainingOptionError("Profile steps must be a positive integer.")
        if self.profile_warmup_steps is not None and (
            self.profile_steps is None or type(self.profile_warmup_steps) is not int or self.profile_warmup_steps < 0
        ):
            raise TrainingOptionError("A profiling warmup needs a measurement interval and a nonnegative length.")

    @property
    def profile_warmup(self) -> int:
        return 10 if self.profile_warmup_steps is None else self.profile_warmup_steps


@dataclass
class TrainingState:
    """Live student and optimizer. The attempt cursor advances even when a gradient is skipped."""

    raw_model: CausalVideoDiT
    model: torch.nn.Module
    ema: EMAModel
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LambdaLR
    branches: ActionBranchCounts
    run_id: str | None
    step: int
    schedule_steps: int
    active_compression: CompressionState
    device_schedule: XlaLRSchedule | None = None
    history_verified: bool = False
    consumed_batches: int = 0
    exact_identity: dict | None = None
    exact_generators: dict[str, torch.Generator] = field(default_factory=dict)

    def advance(self, grad_accum: int) -> None:
        self.step += 1
        self.consumed_batches += grad_accum
