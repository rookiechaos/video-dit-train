"""Build training and validation loaders with independent random streams."""

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.data.cache import cache_file_version
from src.data.datasets import _SYNTHETIC_EVAL_SAMPLES, CachedVideoActionDataset
from src.data.samplers import (
    DATA_SAMPLERS,
    EpisodeBalancedSampler,
    ValidationSampler,
    _EpochPrefix,
)
from src.models.dit import DiTConfig
from src.runtime import RuntimeContext


def build_dataloader(
    cfg: dict, m_cfg: DiTConfig, rt: RuntimeContext, split: str = "train", *, exact_resume: bool = False,
) -> tuple[DataLoader, DistributedSampler | None]:
    is_train = (split == "train")
    data, train = cfg["data"], cfg["train"]
    sampler_mode = data.get("sampler", "uniform_clip")
    if sampler_mode not in DATA_SAMPLERS:
        raise ValueError("data.sampler must be 'uniform_clip' or 'episode_balanced'.")
    motion_sample_fraction = data.get("motion_sample_fraction", 0.0) if is_train else 0.0
    if (isinstance(motion_sample_fraction, bool) or not isinstance(motion_sample_fraction, (int, float))
            or not 0 <= motion_sample_fraction <= 1):
        raise ValueError("data.motion_sample_fraction must be a number between 0 and 1.")
    if motion_sample_fraction and sampler_mode != "episode_balanced":
        raise ValueError("data.motion_sample_fraction requires data.sampler: episode_balanced.")
    default_samples = data.get("synthetic_samples", 256) if is_train else _SYNTHETIC_EVAL_SAMPLES
    ds = CachedVideoActionDataset(
        data_dir=data.get("data_dir", ""),
        split=split,
        num_samples=default_samples,
        m_cfg=m_cfg,
    )
    ds.versions = tuple(cache_file_version(path.stat()) for path in ds.files)
    multiple = data.get("epoch_clip_multiple", 1) if is_train else 1
    if type(multiple) is not int or multiple < 1:
        raise ValueError("data.epoch_clip_multiple must be a positive integer.")
    if multiple > 1 and multiple % train["batch_size"]:
        raise ValueError("data.epoch_clip_multiple must be divisible by train.batch_size.")
    independent_loader = exact_resume or "loader_seed" in data or multiple > 1
    if "loader_seed" in data and type(data["loader_seed"]) is not int:
        raise ValueError("data.loader_seed must be an integer.")
    seed = int(data.get("loader_seed", train.get("seed", 42)))
    batch_size = train["batch_size"] if is_train else train.get("val_batch_size", train["batch_size"])
    sampler = None
    if is_train and sampler_mode == "episode_balanced":
        sampler = EpisodeBalancedSampler(
            ds, num_replicas=rt.data_world_size, rank=rt.data_rank, seed=seed,
            motion_sample_fraction=motion_sample_fraction,
        )
    elif split == "val":
        # Keep dataset indices and file hashes intact for the Workbench and exact resume.
        sampler = ValidationSampler(ds, rt, batch_size, train.get("val_batches", 8))
    elif rt.is_dist or (is_train and independent_loader):
        sampler = DistributedSampler(
            ds, num_replicas=rt.data_world_size, rank=rt.data_rank, shuffle=is_train,
            seed=seed % (1 << 64) if independent_loader else 0,
        )
    # Keep setting the epoch on the original sampler so each epoch gets a fresh permutation.
    if multiple > 1 and len(sampler) < multiple:
        raise ValueError(f"Training needs at least {multiple} clips per replica for data.epoch_clip_multiple.")
    loader_sampler = _EpochPrefix(sampler, multiple) if multiple > 1 else sampler
    samples_per_rank = len(loader_sampler) if loader_sampler is not None else len(ds)
    if is_train and samples_per_rank < batch_size:
        raise ValueError(
            f"Training split has {samples_per_rank} samples per data replica, fewer than batch_size={batch_size}. "
            "Reduce train.batch_size or add training samples."
        )
    loader_generator = None
    if independent_loader or not is_train:
        # Even with zero workers, starting a validation iterator draws a base seed.
        # Never let validation frequency change the training RNG stream.
        split_offset = {"train": 0, "val": 1, "test": 2}[split]
        loader_seed = (seed + 7_924 * split_offset + rt.data_rank) % (1 << 64)
        loader_generator = torch.Generator().manual_seed(loader_seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(is_train and sampler is None),
        sampler=loader_sampler,
        num_workers=data.get("num_workers", 0),
        pin_memory=(rt.device_type == "cuda"),
        drop_last=is_train,
        generator=loader_generator,
    )
    return loader, sampler if is_train or rt.is_dist else None
