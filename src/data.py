from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from src.model import DiTConfig
from src.runtime import RuntimeContext


class CachedVideoActionDataset(Dataset):
    """Loads cached {'latent': (C,T,H,W), 'action': (T,A)} clips; falls back to synthetic physics when data_dir is empty."""
    def __init__(self, data_dir: str, split: str, num_samples: int, m_cfg: DiTConfig):
        self.split = split
        self.m_cfg = m_cfg
        self.files = []

        if data_dir:
            split_dir = Path(data_dir) / split
            self.files = sorted(path for path in split_dir.glob("clip_*.pt") if path.is_file())
            if not self.files:
                raise FileNotFoundError(
                    f"No clip_*.pt files found in {split_dir}. "
                    "Cached data requires separate nonempty train and val directories. "
                    'Run scripts/preprocess.py first or set data_dir: "" for synthetic smoke testing.'
                )

        self.num_samples = len(self.files) if self.files else num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        T = self.m_cfg.num_frames
        if self.files:
            item = torch.load(self.files[idx], map_location="cpu", weights_only=True)
            lat = item["latent"].float()
            act = item["action"].float()
            if lat.shape[1] < T or act.shape[0] < T:
                raise ValueError(
                    f"Cached clip {self.files[idx]} has {lat.shape[1]} frames (< num_frames={T}). "
                    f"Re-run preprocess.py with --window_len >= {T}."
                )
            return {"latent": lat[:, :T], "action": act[:T]}

        seed_offset = 1000 if self.split == "train" else 100000
        g = torch.Generator().manual_seed(idx + seed_offset)
        actions = torch.randn(T, self.m_cfg.action_dim, generator=g).clamp(-1.0, 1.0)
        H = W = self.m_cfg.spatial_size
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")

        px, py = torch.zeros(1), torch.zeros(1)
        frames = []
        for t in range(T):
            blob = torch.exp(-((xx - px) ** 2 + (yy - py) ** 2) / 0.08)
            frames.append(blob.unsqueeze(0).repeat(self.m_cfg.in_channels, 1, 1))
            px = (px + 0.12 * actions[t, 0]).clamp(-0.75, 0.75)
            if self.m_cfg.action_dim > 1:
                py = (py + 0.12 * actions[t, 1]).clamp(-0.75, 0.75)

        return {"latent": torch.stack(frames, dim=1), "action": actions}


def build_dataloader(
    cfg: dict, m_cfg: DiTConfig, rt: RuntimeContext, split: str = "train"
) -> tuple[DataLoader, DistributedSampler | None]:
    is_train = (split == "train")
    default_samples = cfg["data"].get("synthetic_samples", 256) if is_train else 32
    ds = CachedVideoActionDataset(
        data_dir=cfg["data"].get("data_dir", ""),
        split=split,
        num_samples=default_samples,
        m_cfg=m_cfg,
    )
    sampler = DistributedSampler(ds, shuffle=is_train) if rt.is_dist else None
    batch_size = cfg["train"]["batch_size"]
    samples_per_rank = len(sampler) if sampler is not None else len(ds)
    if is_train and samples_per_rank < batch_size:
        raise ValueError(
            f"Training split has {samples_per_rank} samples per rank, fewer than batch_size={batch_size}. "
            "Reduce train.batch_size or add training samples."
        )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(is_train and sampler is None),
        sampler=sampler,
        num_workers=cfg["data"].get("num_workers", 0),
        pin_memory=(rt.device_type == "cuda"),
        drop_last=is_train,
    )
    return loader, sampler
