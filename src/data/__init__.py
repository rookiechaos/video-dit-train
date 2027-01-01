"""Stable data imports shared by trainers, historical experiments and replay bundles."""

from src.data import cache, datasets, samplers
from src.data.cache import cache_file_version, uses_video_vae
from src.data.datasets import (
    CachedEpisodeDataset,
    CachedVideoActionDataset,
    build_benchmark_dataset,
    simulate_blob,
)
from src.data.loader import build_dataloader
from src.data.provenance import benchmark_data_identity
from src.data.samplers import DATA_SAMPLERS, EpisodeBalancedSampler, ValidationSampler

# Legacy replay code refers to these names through src.data.
_cached_tensors = cache._cached_tensors
_load_cached_prefix = cache._load_cached_prefix
_load_cached_tensors = cache._load_cached_tensors
_EpochPrefix = samplers._EpochPrefix
_synthetic_seed = datasets._synthetic_seed
_SYNTHETIC_EVAL_SAMPLES = datasets._SYNTHETIC_EVAL_SAMPLES
_SYNTHETIC_TRAIN_SAMPLES = datasets._SYNTHETIC_TRAIN_SAMPLES
_SYNTHETIC_TRAIN_SEED_START = datasets._SYNTHETIC_TRAIN_SEED_START
_SYNTHETIC_VAL_SEED_START = datasets._SYNTHETIC_VAL_SEED_START

__all__ = [
    "CachedEpisodeDataset",
    "CachedVideoActionDataset",
    "DATA_SAMPLERS",
    "EpisodeBalancedSampler",
    "ValidationSampler",
    "benchmark_data_identity",
    "build_benchmark_dataset",
    "build_dataloader",
    "cache_file_version",
    "simulate_blob",
    "uses_video_vae",
]
