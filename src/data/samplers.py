"""Episode sampling, update-aligned epoch lengths and deterministic validation panels."""

import hashlib
import math
from itertools import islice

import torch
from torch.utils.data import Sampler
from torch.utils.data.distributed import DistributedSampler

from src.data.cache import _cached_tensors
from src.data.datasets import CachedVideoActionDataset
from src.runtime import RuntimeContext

DATA_SAMPLERS = ("uniform_clip", "episode_balanced")


class EpisodeBalancedSampler(DistributedSampler):
    """Draw uniform episodes with replacement and optionally favor motion within each episode."""

    def __init__(
        self, dataset: CachedVideoActionDataset, *, num_replicas: int, rank: int, seed: int,
        motion_sample_fraction: float = 0.0,
    ):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, seed=seed)
        self.episode_sizes = self.episode_offsets = self.clip_indices = None
        self.motion_sizes = self.motion_offsets = self.motion_indices = None
        if (isinstance(motion_sample_fraction, bool) or not isinstance(motion_sample_fraction, (int, float))
                or not 0 <= motion_sample_fraction <= 1):
            raise ValueError("data.motion_sample_fraction must be a number between 0 and 1.")
        self.motion_sample_fraction = motion_sample_fraction
        if dataset.is_synthetic:
            # Each independently generated clip is an episode.
            if motion_sample_fraction:
                raise ValueError("data.motion_sample_fraction requires cached training clips.")
            return
        if motion_sample_fraction and dataset.m_cfg.num_frames < 2:
            raise ValueError("data.motion_sample_fraction requires at least two training frames.")

        clips_by_episode = {}
        motion_scores = []
        for index, path in enumerate(dataset.files):
            try:
                item = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            except RuntimeError as exc:
                if not str(exc).startswith("mmap can only be used with files saved with"):
                    raise
                item = torch.load(path, map_location="cpu", weights_only=True)
            episode = item.get("episode_index") if isinstance(item, dict) else None
            if type(episode) is not int or episode < 0:
                raise ValueError(
                    f"Cached clip {path} needs a nonnegative integer episode_index for data.sampler=episode_balanced. "
                    "Rebuild the cache with scripts/preprocess.py."
                )
            clips_by_episode.setdefault(episode, []).append(index)
            if motion_sample_fraction:
                latent, _ = _cached_tensors(item, path, dataset.m_cfg)
                frames = dataset.m_cfg.num_frames
                if latent.shape[1] < frames:
                    raise ValueError(f"Cached sample {path} needs at least {frames} frames for motion sampling.")
                motion = latent[:, :frames].float().diff(dim=1).abs().mean().item()
                if not math.isfinite(motion):
                    raise ValueError(f"Cached sample {path} has a nonfinite motion score.")
                motion_scores.append(motion)

        groups = tuple(clips_by_episode.values())
        self.episode_sizes = torch.tensor([len(indices) for indices in groups], dtype=torch.long)
        self.episode_offsets = self.episode_sizes.cumsum(0) - self.episode_sizes
        self.clip_indices = torch.tensor([index for group in groups for index in group], dtype=torch.long)
        if motion_sample_fraction:
            motion_groups = []
            for clips in groups:
                scores = sorted((motion_scores[index] for index in clips), reverse=True)
                # Retain ties at the upper-quartile threshold so static episodes stay uniform.
                threshold = scores[(len(scores) - 1) // 4]
                motion_groups.append([index for index in clips if motion_scores[index] >= threshold])
            self.motion_sizes = torch.tensor([len(indices) for indices in motion_groups], dtype=torch.long)
            self.motion_offsets = self.motion_sizes.cumsum(0) - self.motion_sizes
            self.motion_indices = torch.tensor([index for group in motion_groups for index in group], dtype=torch.long)

    def __iter__(self):
        if self.total_size == 0:
            return iter(())
        generator = torch.Generator(device="cpu").manual_seed((self.seed + self.epoch) % (1 << 64))
        draw_shape = (self.total_size,)
        if self.episode_sizes is None:
            draws = torch.randint(len(self.dataset), draw_shape, generator=generator)
        else:
            episodes = torch.randint(len(self.episode_sizes), draw_shape, generator=generator)
            fractions = torch.rand(draw_shape, dtype=torch.float64, generator=generator)
            offsets = (fractions * self.episode_sizes[episodes]).long()
            draws = self.clip_indices[self.episode_offsets[episodes] + offsets]
            if self.motion_sample_fraction:
                motion_offsets = (fractions * self.motion_sizes[episodes]).long()
                motion_draws = self.motion_indices[self.motion_offsets[episodes] + motion_offsets]
                use_motion = torch.rand(draw_shape, generator=generator) < self.motion_sample_fraction
                draws = torch.where(use_motion, motion_draws, draws)
        return iter(draws[self.rank:self.total_size:self.num_replicas].tolist())


class _EpochPrefix(Sampler[int]):
    """Keep a whole number of updates from the per-replica shuffled sample order."""

    def __init__(self, sampler: DistributedSampler, multiple: int):
        self.sampler = sampler
        self.length = len(sampler) // multiple * multiple

    def __iter__(self):
        return islice(self.sampler, self.length)

    def __len__(self):
        return self.length


class ValidationSampler(DistributedSampler):
    """Spread capped validation batches across the split before sharding by data replica."""

    def __init__(self, dataset: CachedVideoActionDataset, rt: RuntimeContext, batch_size: int, limit: int | None):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("train.val_batches must be a positive integer or null for the full split.")
        super().__init__(dataset, num_replicas=rt.data_world_size, rank=rt.data_rank, shuffle=False)
        if limit is not None:
            self.set_samples(min(self.num_samples, batch_size * limit))

    def set_samples(self, samples: int) -> None:
        self.num_samples = samples
        self.total_size = samples * self.num_replicas

    @property
    def count(self) -> int:
        return min(len(self.dataset), self.total_size)

    def _index(self, position: int) -> int:
        # Padded positions repeat the first cases, as in DistributedSampler.
        slot = (position * self.num_replicas + self.rank) % self.count
        return (2 * slot + 1) * len(self.dataset) // (2 * self.count)

    def __iter__(self):
        return (self._index(i) for i in range(self.num_samples))

    def noise_seed(self, position: int) -> int:
        case = self.dataset.case_id(self._index(position))
        return int.from_bytes(hashlib.sha256(f"validation/2026/{case}".encode()).digest()[:8], "little")
