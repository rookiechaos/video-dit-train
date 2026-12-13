"""Track successful action and sampler updates for model and EMA weights."""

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
    evidence = state.get("sampler_evidence")
    if evidence is not None:
        distilled = evidence["sampling_steps"] is not None or evidence["guidance_scale"] is not None
        if distilled and not evidence[f"{weights}_updates"] and not evidence["legacy"]:
            raise ValueError(f"The {weights} weights have no successful updates for the distilled sampler.")
    counts = branch_counts(state, weights)
    if counts is None:
        return
    if not any(counts):
        raise ValueError(f"The {weights} teacher has no successful updates for this sampling policy.")
    if conditional and not counts[0]:
        raise ValueError(f"The {weights} teacher has no conditional clips in successful updates.")
    if null and not counts[1]:
        raise ValueError(f"The {weights} teacher has no null-action clips in successful updates.")


def validate_sampler_evidence(state: Mapping, sampling_steps: int | None, guidance_scale: float | None) -> None:
    """Bind each recorded update count to the sampler it actually trained."""
    if "action_branch_counts" in state:
        model = branch_counts(state, "model")
        ema = branch_counts(state, "ema")
        # Each EMA update snapshots the cumulative model counts on that step.
        if any(e > m for e, m in zip(ema, model, strict=True)):
            raise ValueError("Invalid action_branch_counts. EMA coverage exceeds model coverage.")
    if "sampler_evidence" not in state:
        return
    evidence = state["sampler_evidence"]
    if (not isinstance(evidence, Mapping) or type(evidence.get("legacy")) is not bool
            or "action_branch_counts" not in state or "sampling_steps" not in evidence or "guidance_scale" not in evidence
            or (sampling_steps is not None and type(evidence["sampling_steps"]) is not int)
            or (guidance_scale is not None and type(evidence["guidance_scale"]) not in (int, float))
            or any(type(evidence.get(key)) is not int or evidence[key] < 0 for key in ("model_updates", "ema_updates"))
            or evidence["ema_updates"] > evidence["model_updates"]
            or (sampling_steps is None and guidance_scale is None and (evidence["legacy"] or evidence["model_updates"]))):
        raise ValueError("Invalid sampler_evidence in checkpoint.")
    if (evidence["sampling_steps"], evidence["guidance_scale"]) != (sampling_steps, guidance_scale):
        raise ValueError("Checkpoint sampler_evidence disagrees with its sampling policy.")
    if evidence["model_updates"] > model[0] or evidence["ema_updates"] > ema[0]:
        raise ValueError("Invalid sampler_evidence. Distillation updates exceed conditional training clips.")


class ActionBranchCounts:
    """Keep local counts on device until checkpointing or first EMA roll-in."""

    def __init__(self, rt: RuntimeContext, dropout: float, *, distilling_sampler: bool = False):
        self.rt = rt
        self.dropout = dropout
        # Every data replica counts clips, but each optimizer step contributes only once.
        self.distilling = torch.tensor(int(rt.is_main and distilling_sampler), device=rt.device, dtype=torch.long)
        self.model = torch.zeros(3, device=rt.device, dtype=torch.long)
        self.ema = torch.zeros_like(self.model)
        self.dropped = torch.zeros((), device=rt.device, dtype=torch.long)
        self.legacy_sampler = False
        self.legacy_branches = False

    def inherit(self, checkpoint: Mapping, *, warm_start: bool = False) -> None:
        evidence = checkpoint.get("sampler_evidence", {})
        # Preserve old exports as legacy instead of inventing a distillation update.
        self.legacy_sampler = evidence.get("legacy", True)
        self.legacy_branches = "action_branch_counts" not in checkpoint
        # A restored count is already global. Include it once across all data replicas.
        for key, target in (("model", self.model), ("ema", self.ema)):
            source = key
            if key == "ema" and not checkpoint.get("ema"):
                if not warm_start:
                    continue  # Resume leaves a missing EMA at its random initialization.
                source = "model"
            counts = branch_counts(checkpoint, source)
            if counts is not None and self.rt.is_main:
                target.copy_(torch.tensor((*counts, evidence.get(f"{source}_updates", 0)), device=target.device))

    def observe(self, mask: torch.Tensor) -> None:
        self.dropped.add_(mask.sum())

    def finish_step(
        self, clips: int, *, success: bool | torch.Tensor, ema_due: bool, contributes: bool | torch.Tensor,
    ) -> None:
        """A skipped step contributes to neither weight set, even at an EMA boundary."""
        batch = torch.stack((clips - self.dropped, self.dropped, self.distilling))
        # Eligibility can be an XLA scalar. An EMA sync may still copy earlier updates.
        batch.mul_(contributes)
        self.dropped.zero_()
        if isinstance(success, torch.Tensor):
            self.model.add_(batch * success)
            if ema_due:
                self.ema.copy_(torch.where(success, self.model, self.ema))
        elif success:
            self.model.add_(batch)
            if ema_due:
                self.ema.copy_(self.model)

    def snapshot(self, sampling_steps: int | None, guidance_scale: float | None) -> dict:
        """EMA counts reflect the model's completed steps at the last successful EMA update."""
        totals = torch.stack((self.model, self.ema))
        # Sequence-parallel peers process the same clips.
        if self.rt.sequence_rank:
            totals.zero_()
        model, ema = all_reduce_sum(totals, self.rt).tolist()
        return {
            "action_branch_counts": {
                "model": {"conditional": model[0], "null": model[1]},
                "ema": {"conditional": ema[0], "null": ema[1]},
            },
            "sampler_evidence": {
                "sampling_steps": sampling_steps, "guidance_scale": guidance_scale,
                "model_updates": model[2], "ema_updates": ema[2],
                "legacy": self.legacy_sampler and (sampling_steps is not None or guidance_scale is not None),
            },
        }
