"""Synthetic blob trajectories and clip or episode views over a latent cache."""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.cache import _load_cached_prefix, _load_cached_tensors, uses_video_vae
from src.models.dit import DiTConfig

_SYNTHETIC_EVAL_SAMPLES = 32
_SYNTHETIC_TRAIN_SEED_START = 1000
_SYNTHETIC_VAL_SEED_START = 100000
_SYNTHETIC_TRAIN_SAMPLES = (1 << 32) - _SYNTHETIC_TRAIN_SEED_START - 2 * _SYNTHETIC_EVAL_SAMPLES


def _synthetic_seed(split: str, idx: int) -> int:
    # Keep the seed offsets configurable through the original src.data namespace.
    from src.data import _SYNTHETIC_TRAIN_SEED_START, _SYNTHETIC_VAL_SEED_START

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


class CachedVideoActionDataset(Dataset):
    """Read aligned latent and action clips, or simulate blobs when data_dir is empty."""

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
