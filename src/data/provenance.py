"""Compute benchmark inputs independently of their filesystem paths."""

import hashlib
from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from src.data.datasets import CachedVideoActionDataset


def benchmark_data_identity(dataset: Dataset, indices: Sequence[int], frames: int) -> dict:
    """Fingerprint the ordered tensor prefixes consumed by the benchmark."""
    digest = hashlib.sha256()
    digest.update(f"{len(indices)}\0".encode("ascii"))
    for index in indices:
        case = dataset[index]
        latent, action = case["latent"], case["action"]
        if latent.shape[1] < frames or action.shape[0] < frames:
            raise ValueError(f"Benchmark case at index {index} needs at least {frames} frames.")
        for tensor in (latent[:, :frames], action[:frames]):
            array = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            digest.update(f"{array.shape}\0".encode("ascii"))
            digest.update(array.astype("<f4", copy=False))

    identity = {"sha256": digest.hexdigest()}
    if isinstance(dataset, CachedVideoActionDataset) and dataset.is_synthetic:
        model_cfg = dataset.m_cfg
        identity["synthetic"] = {
            "generator_version": 1,
            "num_frames": model_cfg.num_frames,
            "action_dim": model_cfg.action_dim,
            "in_channels": model_cfg.in_channels,
            "spatial_size": model_cfg.spatial_size,
        }
    return identity
