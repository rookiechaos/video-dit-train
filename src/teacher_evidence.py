"""Record which action branches contributed to successful training updates."""

from collections.abc import Mapping

import torch

from src.runtime import RuntimeContext, all_reduce_sum


def branch_counts(state: Mapping, weights: str) -> tuple[int, int] | None:
    """Read primary-objective clip counts. Legacy exports have no such evidence."""
    if "action_branch_counts" not in state:
        return None
    counts = state["action_branch_counts"]
    selected = counts.get(weights) if isinstance(counts, Mapping) else None
    if not isinstance(selected, Mapping) or any(
        type(selected.get(key)) is not int or selected[key] < 0 for key in ("conditional", "null")
    ):
        raise ValueError(f"Invalid action_branch_counts for {weights} weights.")
    return selected["conditional"], selected["null"]


def require_observed_branches(
    state: Mapping, weights: str, *, conditional: bool, null: bool,
) -> None:
    counts = branch_counts(state, weights)
    if counts is None:
        return
    if not any(counts):
        raise ValueError(f"The {weights} teacher has no successful updates for this sampling policy.")
    if conditional and not counts[0]:
        raise ValueError(f"The {weights} teacher has no conditional clips in successful updates.")
    if null and not counts[1]:
        raise ValueError(f"The {weights} teacher has no null-action clips in successful updates.")


class ActionBranchCounts:
    """Keep local counts on device and reduce them only when saving a checkpoint."""

    def __init__(self, rt: RuntimeContext, dropout: float):
        self.rt = rt
        self.dropout = dropout
        self.model = torch.zeros(2, device=rt.device, dtype=torch.long)
        self.ema = torch.zeros_like(self.model)
        self.dropped = torch.zeros((), device=rt.device, dtype=torch.long)

    def inherit(self, checkpoint: Mapping) -> None:
        # A restored count is already global. Include it once across all data replicas.
        for key, target in (("model", self.model), ("ema", self.ema)):
            source = "model" if key == "ema" and not checkpoint.get("ema") else key
            counts = branch_counts(checkpoint, source)
            if counts is not None and self.rt.is_main:
                target.copy_(torch.tensor(counts, device=target.device))

    def observe(self, mask: torch.Tensor) -> None:
        self.dropped.add_(mask.sum())

    def finish_step(self, clips: int, *, success: bool | torch.Tensor, ema_due: bool, positive_lr: bool) -> None:
        """A skipped step contributes to neither weight set, even at an EMA boundary."""
        batch = torch.stack((clips - self.dropped, self.dropped)) if positive_lr else torch.zeros_like(self.model)
        self.dropped.zero_()
        if isinstance(success, torch.Tensor):
            self.model.add_(batch * success)
            if ema_due:
                self.ema.copy_(torch.where(success, self.model, self.ema))
        elif success:
            self.model.add_(batch)
            if ema_due:
                self.ema.copy_(self.model)

    def state_dict(self) -> dict:
        totals = torch.stack((self.model, self.ema))
        # Sequence-parallel peers process the same clips.
        if self.rt.sequence_rank:
            totals.zero_()
        model, ema = all_reduce_sum(totals, self.rt).tolist()
        return {
            "model": {"conditional": model[0], "null": model[1]},
            "ema": {"conditional": ema[0], "null": ema[1]},
        }
