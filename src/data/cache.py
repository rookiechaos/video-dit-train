"""Version checks, tensor validation and prefix reads for cached clips and episodes."""

import json
import os
from pathlib import Path

import torch

from src.models.dit import DiTConfig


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
