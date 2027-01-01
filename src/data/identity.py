"""Identify exact training inputs and the validation data seen by each recipe."""

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence

from src.core.hashing import file_sha256
from src.data.datasets import CachedVideoActionDataset
from src.data.provenance import benchmark_data_identity
from src.data.pusht_provenance import SplitContents, load_cache_item


def training_input_identity(
    datasets: Iterable[CachedVideoActionDataset], teacher_sha256: str | None = None,
) -> dict:
    """Preserve the exact-resume digest format across v1 through v3 checkpoints."""
    digest = hashlib.sha256()
    synthetic = {}
    for dataset in datasets:
        digest.update(f"{dataset.split}/{len(dataset)}\0".encode())
        if dataset.is_synthetic:
            # Probe both ends of the seed range without materializing the training set.
            indices = [0, len(dataset) - 1] if len(dataset) > 1 else [0]
            synthetic[dataset.split] = benchmark_data_identity(dataset, indices, dataset.m_cfg.num_frames)
        for path in dataset.files:
            digest.update(path.name.encode())
            digest.update(bytes.fromhex(file_sha256(path)))
    if teacher_sha256 is not None:
        digest.update(bytes.fromhex(teacher_sha256))
    return {"inputs_sha256": digest.hexdigest(), "synthetic": synthetic}


def comparable_data_options(data: Mapping) -> dict:
    """Allow relocated video caches only with both the latent and encoder identities."""
    options = dict(data)
    video = options.get("video_vae")
    if options.get("data_dir") and isinstance(video, Mapping):
        identities = options.get("latent_sha256"), video.get("vae_sha256")
        if all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in identities):
            # The launcher verifies the manifest and exact resume hashes both splits.
            del options["data_dir"]
    return options


def validation_data_identity(
    dataset: CachedVideoActionDataset, indices: Sequence[int], cache_provenance: Mapping | None,
) -> dict:
    """Identify selected synthetic cases or reuse the current validation split scan."""
    frames = dataset.m_cfg.num_frames
    if dataset.is_synthetic:
        return {"scope": "selected", "frames": frames, **benchmark_data_identity(dataset, indices, frames)}
    if cache_provenance is None:
        # Standalone checks on completed runs need the same identity without a training scan.
        contents = SplitContents()
        for path in dataset.files:
            contents.add("val", path, load_cache_item(path))
        fingerprints = contents.fingerprints()
    else:
        # Inherited fingerprints describe earlier runs. Only the current scan is relevant.
        fingerprints = cache_provenance.get("split_sha256s", {})
    digest = fingerprints.get("val/clips") if isinstance(fingerprints, Mapping) else None
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Missing validation clip fingerprint in the current cache scan.")
    return {"scope": "val/clips", "frames": frames, "sha256": digest}
