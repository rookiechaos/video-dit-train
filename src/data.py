from collections.abc import Sequence
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from src.model import DiTConfig
from src.runtime import RuntimeContext


_SYNTHETIC_EVAL_SAMPLES = 32
_SYNTHETIC_TRAIN_SEED_START = 1000
_SYNTHETIC_VAL_SEED_START = 100000
_SYNTHETIC_TRAIN_SAMPLES = (1 << 32) - _SYNTHETIC_TRAIN_SEED_START - 2 * _SYNTHETIC_EVAL_SAMPLES
DATA_SAMPLERS = ("uniform_clip", "episode_balanced")


def _synthetic_seed(split: str, idx: int) -> int:
    if split == "test":
        return -idx - 1
    if split == "train":
        seed = idx + _SYNTHETIC_TRAIN_SEED_START
        # Preserve the original low-index prefix and skip the validation seeds.
        if seed >= _SYNTHETIC_VAL_SEED_START:
            seed += _SYNTHETIC_EVAL_SAMPLES
        return seed
    return idx + _SYNTHETIC_VAL_SEED_START


def simulate_blob(actions: torch.Tensor, spatial_size: int, channels: int) -> torch.Tensor:
    """Render each frame before applying its action, starting from the origin."""
    grid = torch.linspace(-1, 1, spatial_size)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    px, py = torch.zeros(1), torch.zeros(1)
    frames = []
    for action in actions:
        blob = torch.exp(-((xx - px) ** 2 + (yy - py) ** 2) / 0.08)
        frames.append(blob.unsqueeze(0).repeat(channels, 1, 1))
        px = (px + 0.12 * action[0]).clamp(-0.75, 0.75)
        if actions.shape[1] > 1:
            py = (py + 0.12 * action[1]).clamp(-0.75, 0.75)
    return torch.stack(frames, dim=1)


def cache_file_version(info: os.stat_result) -> tuple[int, ...]:
    """Detect replacement and in-place writes during one run without hashing every batch."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _load_cached_tensors(
    path: Path, model_cfg: DiTConfig, *, mmap: bool = False, version: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if version is None:
        item = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    else:
        # Inspect the open file that supplies the actual bytes, including in loader workers.
        with path.open("rb") as reader:
            if cache_file_version(os.fstat(reader.fileno())) != version:
                raise ValueError(f"Cached clip changed after loader creation: {path}.")
            item = torch.load(reader, map_location="cpu", weights_only=True)
            if cache_file_version(os.fstat(reader.fileno())) != version:
                raise ValueError(f"Cached clip changed during loading: {path}.")
    return _cached_tensors(item, path, model_cfg)


def _cached_tensors(item: object, path: Path, model_cfg: DiTConfig) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(item, dict):
        raise ValueError(f"Cached sample {path} must contain a dictionary of latent and action tensors.")
    latent, action = item.get("latent"), item.get("action")
    size = model_cfg.spatial_size
    if (
        not isinstance(latent, torch.Tensor)
        or latent.ndim != 4
        or latent.shape[0] != model_cfg.in_channels
        or latent.shape[2:] != (size, size)
    ):
        raise ValueError(
            f"Cached sample {path} has an incompatible latent shape. "
            f"Expected [{model_cfg.in_channels}, T, {size}, {size}]."
        )
    if not isinstance(action, torch.Tensor) or action.shape != (latent.shape[1], model_cfg.action_dim):
        raise ValueError(
            f"Cached sample {path} has an incompatible action shape. "
            f"Expected [{latent.shape[1]}, {model_cfg.action_dim}] to align with the latent frames."
        )
    return latent, action


def _load_cached_prefix(
    path: Path, model_cfg: DiTConfig, frames: int, *, mmap: bool = False, version: tuple[int, ...] | None = None,
) -> dict[str, torch.Tensor]:
    latent, action = _load_cached_tensors(path, model_cfg, mmap=mmap, version=version)
    if latent.shape[1] < frames:
        raise ValueError(f"Cached sample {path} has {latent.shape[1]} frames. At least {frames} frames are required.")
    latent = latent[:, :frames].float()
    action = action[:frames].float()
    if not torch.isfinite(latent).all() or not torch.isfinite(action).all():
        raise ValueError(f"Cached sample {path} has nonfinite latent or action values in its first {frames} frames.")
    return {"latent": latent, "action": action}


class CachedVideoActionDataset(Dataset):
    """Loads cached {'latent': (C,T,H,W), 'action': (T,A)} clips; falls back to synthetic physics when data_dir is empty."""
    def __init__(
        self, data_dir: str, split: str, num_samples: int, m_cfg: DiTConfig,
        *, synthetic_frames: int | None = None,
    ):
        self.split = split
        self.m_cfg = m_cfg
        self.synthetic_frames = synthetic_frames if synthetic_frames is not None else m_cfg.num_frames
        self.files = []
        self.versions = ()

        if data_dir:
            split_dir = Path(data_dir) / split
            self.files = sorted(path for path in split_dir.glob("clip_*.pt") if path.is_file())
            if not self.files:
                raise FileNotFoundError(
                    f"No clip_*.pt files found in {split_dir}. "
                    f"Populate the {split} split in the cache. "
                    'Run scripts/preprocess.py first or set data_dir: "" for synthetic smoke testing.'
                )

        # The CPU RNG uses only the low 32 seed bits. Keep training below the
        # range reached by the negative test seeds after conversion to 32 bits.
        if not self.files and split == "train" and num_samples > _SYNTHETIC_TRAIN_SAMPLES:
            raise ValueError(f"The synthetic training set supports up to {_SYNTHETIC_TRAIN_SAMPLES} samples.")

        self.num_samples = len(self.files) if self.files else num_samples

    def __len__(self) -> int:
        return self.num_samples

    @property
    def is_synthetic(self) -> bool:
        return not self.files

    def case_id(self, idx: int) -> str:
        if self.files:
            return f"{self.split}/{self.files[idx].name}"
        return f"synthetic/{self.split}/{idx}"

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        T = self.m_cfg.num_frames
        if self.files:
            version = self.versions[idx] if self.versions else None
            return _load_cached_prefix(self.files[idx], self.m_cfg, T, version=version)

        g = torch.Generator().manual_seed(_synthetic_seed(self.split, idx))
        # Fixed-size draws preserve the original clip prefix when a rollout extends it.
        action_shape = (T, self.m_cfg.action_dim)
        actions = torch.randn(action_shape, generator=g)
        if self.synthetic_frames > T:
            continuation = [torch.randn(action_shape, generator=g) for _ in range(T, self.synthetic_frames, T)]
            actions = torch.cat([actions, *continuation])
        actions = actions[:self.synthetic_frames].clamp_(-1.0, 1.0)
        return {"latent": simulate_blob(actions, self.m_cfg.spatial_size, self.m_cfg.in_channels), "action": actions}


class CachedEpisodeDataset(Dataset):
    """Loads equal-length prefixes of held-out episodes for rollout evaluation."""

    def __init__(self, data_dir: str, split: str, frames: int, model_cfg: DiTConfig):
        self.split = split
        self.frames = frames
        self.m_cfg = model_cfg
        episode_dir = Path(data_dir) / "episodes" / split
        paths = sorted(path for path in episode_dir.glob("episode_*.pt") if path.is_file())
        if not paths:
            raise FileNotFoundError(
                f"No cached {split} episodes in {episode_dir}. Re-run scripts/preprocess.py with --save_episodes."
            )

        self.files = []
        for path in paths:
            latent, _ = _load_cached_tensors(path, model_cfg, mmap=True)
            if latent.shape[1] >= frames:
                self.files.append(path)

        if not self.files:
            raise ValueError(f"No {split} episodes in {episode_dir} contain the {frames} required rollout frames.")

    def __len__(self) -> int:
        return len(self.files)

    def case_id(self, idx: int) -> str:
        return f"episodes/{self.split}/{self.files[idx].name}"

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return _load_cached_prefix(self.files[idx], self.m_cfg, self.frames, mmap=True)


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


def uses_video_vae(data: dict) -> bool:
    """Recognize full-clip video encodings in either the recipe or the selected cache."""
    if "video_vae" in data or "latent_sha256" in data:
        return True
    if not data.get("data_dir"):
        return False
    path = Path(data["data_dir"]) / "cache_manifest.json"
    if not path.is_file():
        return False
    manifest = json.loads(path.read_bytes())
    return isinstance(manifest, dict) and "video_vae" in manifest


def build_benchmark_dataset(
    cfg: dict, model_cfg: DiTConfig, split: str, rollout_horizon: int, context_frames: int,
) -> CachedVideoActionDataset | CachedEpisodeDataset:
    if split not in ("val", "test"):
        raise ValueError("Benchmark data must use the val or test split.")
    if type(rollout_horizon) is not int or rollout_horizon < 0:
        raise ValueError("benchmark.rollout_horizon must be a nonnegative integer.")
    if type(context_frames) is not int or context_frames < 1:
        raise ValueError("benchmark.context_frames must be a positive integer.")

    data_dir = cfg["data"].get("data_dir", "")
    if data_dir and uses_video_vae(cfg["data"]):
        raise ValueError(
            "Causal prediction cannot use full-clip Video VAE latents. Their history may contain future frames. "
            "Use paired denoising in the Workbench or encode the observed prefix separately."
        )
    frames = context_frames + rollout_horizon
    if data_dir and rollout_horizon:
        return CachedEpisodeDataset(data_dir, split, frames, model_cfg)
    return CachedVideoActionDataset(
        data_dir, split, _SYNTHETIC_EVAL_SAMPLES, model_cfg,
        synthetic_frames=frames if rollout_horizon else None,
    )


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
