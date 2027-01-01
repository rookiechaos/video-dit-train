"""Source-disjoint RGB clips and train-normalized latents for unconditional video generation."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader, Dataset

from src.benchmark_results import weights_sha256, write_json
from src.local_video import build_manifest, iter_clips
from src.model import DiTConfig
from src.video_vae import VideoVAE


@dataclass(frozen=True)
class ClipSettings:
    size: int = 128
    frames: int = 16
    fps: int = 8
    max_clips: int = 4
    resize: str = "pad"
    seed: int = 42
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.size, self.frames, self.fps, self.max_clips)):
            raise ValueError("Video size, frames, fps and max_clips must be positive integers.")
        if self.frames < 4 or self.frames % 2 or self.size % 16:
            raise ValueError("Use at least four frames, an even frame count and a resolution divisible by 16.")
        if self.resize not in ("pad", "crop"):
            raise ValueError("Video resize must be pad or crop.")


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare_rgb(root: Path, directory: Path, settings: ClipSettings) -> None:
    """Publish a complete bounded cache. Keep each source in exactly one split."""
    if directory.exists():
        raise FileExistsError(f"RGB cache already exists at {directory}. Choose a new run or resume.")
    sources = build_manifest(root, seed=settings.seed, val_ratio=settings.val_ratio, test_ratio=settings.test_ratio)
    sources["settings"] = asdict(settings)
    duplicates = sum(len(entry["duplicates"]) for entries in sources["splits"].values() for entry in entries)
    print(f"[RGB] Skipping {duplicates} byte-identical copies before extracting clips.")
    directory.parent.mkdir(parents=True, exist_ok=True)
    seen = {}
    with TemporaryDirectory(dir=directory.parent, prefix=".rgb-") as temp:
        stage = Path(temp) / "rgb"
        for split, entries in sources["splits"].items():
            (stage / split).mkdir(parents=True)
            count = 0
            for entry in entries:
                path = root / entry["path"]
                entry["clips"] = []
                # A temporal convolution can assign different values to the same frame
                # at two window boundaries. Keep cached encoding windows disjoint.
                for start, clip in iter_clips(
                    path, size=settings.size, frames=settings.frames, fps=settings.fps,
                    stride=settings.frames, max_clips=settings.max_clips, resize=settings.resize,
                ):
                    digest = hashlib.sha256(clip.contiguous().numpy()).hexdigest()
                    if seen.setdefault(digest, split) != split:
                        raise ValueError(f"An identical RGB clip occurs in different splits at {path}.")
                    if start != len(entry["clips"]) * settings.frames:
                        raise ValueError(f"Nonconsecutive video windows in {path}.")
                    torch.save(clip, stage / split / f"clip_{count:06d}.pt")
                    entry["clips"].append(digest)
                    count += 1
                if not entry["clips"] or file_sha256(path) != entry["sha256"]:
                    raise ValueError(f"Empty or modified video during preparation at {path}.")
            print(f"[RGB] {split} | {len(entries)} videos | {count} clips")
        write_json(stage / "manifest.json", sources)
        stage.rename(directory)


class RGBClips(Dataset):
    """One uint8 clip per read. Verify its decoded content before using it."""

    def __init__(self, directory: Path, split: str, manifest: dict):
        self.directory = directory / split
        self.settings = ClipSettings(**manifest["settings"])
        self.entries = [
            (entry["episode_index"], i, digest)
            for entry in manifest["splits"][split] for i, digest in enumerate(entry["clips"])
        ]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> torch.Tensor:
        _, _, digest = self.entries[index]
        path = self.directory / f"clip_{index:06d}.pt"
        clip = torch.load(path, map_location="cpu", weights_only=True)
        size = self.settings.size
        if (not torch.is_tensor(clip) or clip.dtype != torch.uint8 or clip.shape != (3, self.settings.frames, size, size)
                or hashlib.sha256(clip.contiguous().numpy()).hexdigest() != digest):
            raise ValueError(f"Cached RGB data changed at {path}.")
        return clip


def _latent_digest(directory: Path, manifest: dict) -> str:
    # Pin the inverse transform and the split membership together with the clip bytes.
    metadata = {k: v for k, v in manifest.items() if k != "latent_sha256"}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
    for split in ("train", "val", "test"):
        for path in sorted((directory / split).glob("clip_*.pt")):
            digest.update(f"{split}/{path.name}\0".encode())
            digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def latent_frame_count(metadata: dict) -> int:
    """Older local caches and DiT checkpoints always encoded two RGB frames per latent."""
    factor = metadata.get("temporal_compression", 2)
    frames = metadata.get("frames")
    if type(factor) is not int or factor not in (1, 2):
        raise ValueError("VAE temporal_compression must be 1 or 2.")
    if type(frames) is not int or frames < 4 or frames % 2:
        raise ValueError("Expected an even RGB frame count of at least four.")
    return frames // factor


def read_latent_manifest(directory: Path) -> dict:
    manifest = json.loads((directory / "cache_manifest.json").read_bytes())
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("video_vae"), dict)
            or not isinstance(manifest.get("latent_sha256"), str)):
        raise ValueError(f"Missing Video VAE identity or latent digest at {directory}.")
    if manifest["latent_sha256"] != _latent_digest(directory, manifest):
        raise ValueError(f"Latent cache changed at {directory}. Rebuild in a new run.")
    steps = latent_frame_count(manifest["video_vae"])
    if any(manifest["preprocessing"].get(key) != steps for key in ("window_len", "stride")):
        raise ValueError("Cached window length or stride disagrees with the VAE temporal compression.")
    return manifest


def video_normalization(metadata: dict, model: DiTConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the same latent grid and inverse transform at training and decoding time."""
    compression = metadata.get("spatial_compression", 8)
    if (type(compression) is not int or compression not in (4, 8)
            or metadata.get("latent_channels") != model.in_channels
            or metadata.get("size") != model.spatial_size * compression
            or latent_frame_count(metadata) != model.num_frames):
        raise ValueError("The Video VAE dimensions disagree with the DiT configuration.")
    for key in ("mean", "std"):
        values = metadata.get(key)
        if (not isinstance(values, list) or len(values) != model.in_channels
                or any(type(v) not in (int, float) for v in values)):
            raise ValueError("Expected one numeric latent normalization value per channel.")
    mean, std = (torch.tensor(metadata[k], dtype=torch.float32) for k in ("mean", "std"))
    if not (torch.isfinite(mean) & torch.isfinite(std) & (std > 0)).all():
        raise ValueError("Invalid latent normalization in Video VAE metadata.")
    return mean, std


def _video_coordinates(data: Mapping | None) -> dict | None:
    """Identify the latent transform without requiring access to a parent's dataset."""
    if data is not None and not isinstance(data, Mapping):
        raise ValueError("Expected a mapping for the latent data configuration.")
    if data is None or ("video_vae" not in data and "latent_sha256" not in data):
        return None
    meta = data.get("video_vae")
    if not isinstance(meta, Mapping) or not isinstance(meta.get("vae_sha256"), str) or not re.fullmatch(
        r"[0-9a-f]{64}", meta["vae_sha256"]
    ):
        raise ValueError("Missing or invalid Video VAE weight identity (vae_sha256).")
    # Older caches omitted both compression factors. The dataset digest, paths
    # and split membership are checked separately from the coordinate system.
    return {
        "vae_sha256": meta["vae_sha256"],
        "spatial_compression": meta.get("spatial_compression", 8),
        "temporal_compression": meta.get("temporal_compression", 2),
        "latent_channels": meta.get("latent_channels"),
        "mean": meta.get("mean"),
        "std": meta.get("std"),
    }


def require_matching_video_space(data: Mapping | None, parent_config: Mapping, *, source: str) -> None:
    """Reject cross-encoder or differently normalized parent and teacher weights."""
    current = _video_coordinates(data)
    parent = _video_coordinates(parent_config.get("data"))
    if current is None and parent is None:
        return
    if current is None or parent is None:
        raise ValueError(f"{source} and training data must both identify the same Video VAE latent space.")
    # A teacher can have a longer time grid than the student. Check each
    # transform against its own grid and compare the ordered channel statistics.
    video_normalization(parent_config["data"]["video_vae"], DiTConfig.from_mapping(parent_config["model"]))
    changed = [field for field, value in current.items() if value != parent[field]]
    if changed:
        raise ValueError(f"{source} uses a different Video VAE latent space or normalization: {', '.join(changed)}.")


def validate_video_cache(data: dict, model: DiTConfig) -> dict:
    """Bind the actual normalized clip bytes and decoder metadata to the training recipe."""
    if (not data.get("data_dir") or not isinstance(data.get("video_vae"), dict)
            or not isinstance(data.get("latent_sha256"), str)):
        raise ValueError("A local video cache requires data_dir, video_vae and latent_sha256 in the recipe.")
    directory = Path(data["data_dir"])
    if not (directory / "cache_manifest.json").is_file():
        raise ValueError(f"Missing Video VAE cache_manifest.json at {directory}.")
    manifest = read_latent_manifest(directory)
    metadata = manifest["video_vae"]
    if (manifest["latent_sha256"] != data["latent_sha256"]
            or json.dumps(metadata, sort_keys=True) != json.dumps(data["video_vae"], sort_keys=True)):
        raise ValueError("Latent cache, VAE or normalization differs from the training recipe.")
    _video_coordinates(data)
    video_normalization(metadata, model)
    return manifest


@torch.inference_mode()
def encode_clips(
    rgb_dir: Path, directory: Path, vae: VideoVAE, *, vae_sha256: str, source_sha256: str,
    batch_size: int, device: torch.device, ema_decay: float | None = None,
    include_test: bool = True, expected_cache: dict | None = None,
) -> dict:
    """Encode with posterior means, then standardize each channel using training pixels only."""
    if directory.exists():
        raise FileExistsError(f"Latent cache already exists at {directory}. Choose a new run or resume.")
    if vae.training or any(p.requires_grad for p in vae.parameters()):
        raise ValueError("Freeze the VAE and switch it to evaluation mode before encoding.")
    actual_sha256 = weights_sha256({name: weight.detach().cpu() for name, weight in vae.state_dict().items()})
    if vae_sha256 != actual_sha256:
        raise ValueError("The supplied vae_sha256 does not match the frozen Video VAE weights.")
    if file_sha256(rgb_dir / "manifest.json") != source_sha256:
        raise ValueError("RGB manifest changed since VAE training.")
    raw = json.loads((rgb_dir / "manifest.json").read_bytes())
    settings = ClipSettings(**raw["settings"])
    steps = settings.frames // vae.temporal_compression
    manifest = {
        "schema_version": 1,
        "preprocessing": {"window_len": steps, "stride": steps},
        "splits": {},
    }
    metadata = {
        "vae_sha256": actual_sha256, "source_sha256": source_sha256, "fps": settings.fps,
        "size": settings.size, "frames": settings.frames, "latent_channels": vae.latent_channels,
        "spatial_compression": vae.spatial_compression, "temporal_compression": vae.temporal_compression,
    }
    if expected_cache is not None:
        # Legacy caches omitted the original compression factors. Preserve their
        # serialized layout so identical latents reproduce the original digest.
        for key, default in (("spatial_compression", 8), ("temporal_compression", 2)):
            if key not in expected_cache["video_vae"] and metadata[key] == default:
                del metadata[key]
    if ema_decay is not None:
        if type(ema_decay) is not float or not 0 < ema_decay < 1:
            raise ValueError("Expected a VAE EMA decay strictly between zero and one.")
        metadata["ema_decay"] = ema_decay
    total = torch.zeros(vae.latent_channels, dtype=torch.float64)
    squares = torch.zeros_like(total)
    elements = 0
    with TemporaryDirectory(dir=directory.parent, prefix=".latents-") as temp:
        stage = Path(temp) / "latents"
        splits = ("train", "val", "test") if include_test else ("train", "val")
        for split in splits:
            folder = stage / split
            folder.mkdir(parents=True)
            dataset = RGBClips(rgb_dir, split, raw)
            episodes = []
            for source in raw["splits"][split]:
                count = len(source["clips"])
                episodes.append({
                    "episode_index": source["episode_index"], "clip_count": count, "frames": count * steps,
                    "first_frame_index": 0, "last_frame_index": count * steps - 1,
                })
            manifest["splits"][split] = {
                "episode_count": len(episodes), "episodes": episodes, "clip_count": len(dataset),
            }
            offset = 0
            for batch in DataLoader(dataset, batch_size=batch_size):
                x = batch.to(device, dtype=torch.float32).div_(127.5).sub_(1)
                means = vae.encode(x)[0].cpu()
                if means.shape[2] != steps:
                    raise ValueError("Encoded frame count disagrees with the VAE temporal compression.")
                if not torch.isfinite(means).all():
                    raise ValueError(f"Nonfinite VAE posterior in {split}.")
                if split == "train":
                    values = means.double()
                    total += values.sum((0, 2, 3, 4))
                    squares += values.square().sum((0, 2, 3, 4))
                    elements += means.numel() // means.shape[1]
                for sample in means:
                    torch.save(sample.clone(), folder / f"clip_{offset:06d}.pt")
                    offset += 1
            if split == "train":
                mean = total / elements
                std = (squares / elements - mean.square()).clamp_min(0).sqrt()
                if not torch.isfinite(std).all() or (std < 1e-6).any():
                    raise ValueError("A training latent channel has collapsed. Check the VAE and input clips.")
                metadata.update(mean=mean.float().tolist(), std=std.float().tolist())
                mean, std = mean.float()[:, None, None, None], std.float()[:, None, None, None]

            for index, (episode, clip, _) in enumerate(dataset.entries):
                path = folder / f"clip_{index:06d}.pt"
                z = torch.load(path, weights_only=True, map_location="cpu")
                normalized = ((z - mean) / std).half()
                if not torch.isfinite(normalized).all():
                    raise ValueError("Latent normalization overflowed float16.")
                torch.save({
                    "latent": normalized, "episode_index": episode,
                    "frame_index": torch.arange(clip * steps, (clip + 1) * steps),
                    # The shared loader expects actions. This branch is always masked.
                    "action": torch.zeros(steps, 1),
                }, path)
            print(f"[Latents] {split} | {len(dataset)} clips")
        manifest["video_vae"] = metadata
        manifest["latent_sha256"] = _latent_digest(stage, manifest)
        if expected_cache is not None and (
            manifest["latent_sha256"] != expected_cache["latent_sha256"] or metadata != expected_cache["video_vae"]
        ):
            raise ValueError("Rebuilt latents differ from the DiT's original cache. Restore the original cache.")
        write_json(stage / "cache_manifest.json", manifest)
        stage.rename(directory)
    return manifest
