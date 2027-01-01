"""Deterministic validation panels shared by training and replay."""

from contextlib import contextmanager
from copy import copy

import torch
from torch.utils.data import Dataset

from src.core.config import FlowSettings
from src.core.hashing import json_sha256
from src.core.runtime import RuntimeContext, all_reduce_sum
from src.data import ValidationSampler
from src.data.identity import validation_data_identity


def data_replica_sum(totals: torch.Tensor, rt: RuntimeContext, *, reducer=all_reduce_sum) -> torch.Tensor:
    """Sum independent data replicas once, preserving the caller's local counters."""
    values = torch.zeros_like(totals) if rt.sequence_rank else totals.detach().clone()
    return reducer(values, rt)


def vae_validation_indices(val: Dataset, settings: dict) -> list[int]:
    """Preserve the VAE's left-edge spacing, including the previous full-split path."""
    limit = settings.get("val_batches")
    count = len(val) if limit is None else min(len(val), settings["batch_size"] * limit)
    return [i * len(val) // count for i in range(count)]


def vae_validation_protocol(val: Dataset, settings: dict, source_sha256: str) -> dict:
    """Bind ordered clip indices to the RGB manifest using the saved VAE format."""
    indices = vae_validation_indices(val, settings)
    return {
        "selection": "evenly-spaced-v1", "split_size": len(val), "count": len(indices),
        "cases_sha256": json_sha256([source_sha256, "val", indices]),
        "score": "posterior-mean-rgb-l1-plus-temporal-l1-v1", "temporal_weight": settings["temporal_weight"],
    }


@contextmanager
def validation_window(loader, max_batches: int | None):
    """Apply an optional tighter cap to the sampler and always restore its previous budget."""
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("train.val_batches must be a positive integer or null for the full split.")
    sampler = getattr(loader, "sampler", None)
    if isinstance(sampler, ValidationSampler) and max_batches is not None and max_batches < len(loader):
        previous_samples = len(sampler)
        try:
            sampler.set_samples(max_batches * loader.batch_size)
            yield sampler
        finally:
            sampler.set_samples(previous_samples)
    else:
        yield sampler


@contextmanager
def evaluation_mode(model: torch.nn.Module):
    """Restore the original mode even if a validation forward fails."""
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


def dit_validation_protocol(
    val_loader, *, ctx_aug_prob: float, max_ctx_noise: float, shared_clip_time: bool, unconditional: bool,
    cache_provenance: dict | None = None, max_batches: int | None = None,
) -> dict:
    """Identify the unpadded global panel without advancing the data loader or training RNG."""
    with validation_window(val_loader, max_batches) as sampler:
        if not isinstance(sampler, ValidationSampler) or sampler.dataset.split != "val" or sampler.count == 0:
            raise ValueError("Expected a nonempty validation split with a ValidationSampler.")
        # The global order uses the loader's own spacing and per-case seed algorithm.
        # Reconstruct one unsharded view without mutating the live sampler's rank.
        panel = copy(sampler)
        panel.num_replicas, panel.rank = 1, 0
        panel.set_samples(sampler.count)
        indices = list(panel)
        cases = [(panel.dataset.case_id(index), panel.noise_seed(i)) for i, index in enumerate(indices)]
        return {
            "selection": "evenly-spaced-midpoints-v1", "split_size": len(panel.dataset), "count": len(indices),
            "cases_sha256": json_sha256(cases),
            "data_identity": validation_data_identity(panel.dataset, indices, cache_provenance),
            "score": "per-clip-flow-mse-v1", "noise": "cpu-case-seed-2026-v1",
            "ctx_aug_prob": ctx_aug_prob, "max_ctx_noise": max_ctx_noise,
            "shared_clip_time": shared_clip_time, "unconditional": unconditional,
        }


def training_validation_protocol(
    val_loader, settings: dict, *, unconditional: bool, cache_provenance: dict | None = None,
) -> dict:
    """Resolve the validation settings consistently for training and standalone recovery."""
    options = FlowSettings.from_train(settings).validation_options(unconditional=unconditional)
    return dit_validation_protocol(val_loader, cache_provenance=cache_provenance, **options)


def check_validation_protocol(saved: dict, current: dict) -> None:
    """Reject changes to a previously recorded DiT validation protocol."""
    if saved != current:
        raise ValueError("Exact resume requires the same DiT validation protocol.")
