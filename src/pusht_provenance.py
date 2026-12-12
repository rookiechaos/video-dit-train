"""Track the training split independently of the paths used to stage PushT caches."""

from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import re

import torch

from src.data import CachedVideoActionDataset


def checkpoint_run_dir(checkpoint: Path) -> Path:
    """Find the original run for a checkpoint inside a completed rollback archive."""
    parent = checkpoint.parent
    archive_root = parent.parent
    if archive_root.name == "archived_checkpoints":
        archive = re.fullmatch(r"after_([0-9]{6,})_[0-9a-f]{32}", parent.name)
        step = re.fullmatch(r"ckpt_([0-9]+)\.pt", checkpoint.name)
        if archive and step and int(step[1]) > int(archive[1]):
            return archive_root.parent
    return parent


def load_cache_item(path: Path) -> dict:
    """Read episode metadata without materializing tensor storage for modern files."""
    try:
        item = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if not str(exc).startswith("mmap can only be used with files saved with"):
            raise
        item = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(item, dict):
        raise ValueError(f"Expected a dictionary in {path}.")
    return item


def _checkpoint_sources(path: Path, state: dict) -> tuple[list[str], list[int], bool]:
    """Use frozen checkpoint metadata or the original launcher record for legacy weights."""
    if "cache_provenance" in state:
        record = state["cache_provenance"]
        if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
            raise ValueError(f"Unsupported cache provenance in {path}.")
        digests = record.get("manifest_sha256s")
        episodes = record.get("train_episode_ids")
        verified = record.get("verified")
        if (not isinstance(episodes, list) or type(verified) is not bool or (verified and not episodes)
                or any(type(episode) is not int or episode < 0 for episode in episodes)):
            raise ValueError(f"Invalid training episode provenance in {path}.")
    else:
        # A relocated or replaced data_dir says nothing about what these weights saw.
        manifest = checkpoint_run_dir(path) / "run_manifest.json"
        if not manifest.is_file():
            return [], [], False
        run = json.loads(manifest.read_bytes())
        cache = run.get("cache") if isinstance(run, dict) else None
        if not isinstance(cache, dict) or "cache_manifest_sha256" not in cache:
            return [], [], False
        digests, episodes, verified = [cache["cache_manifest_sha256"]], [], True
    if (not isinstance(digests, list) or not digests
            or any(not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d) for d in digests)):
        raise ValueError(f"Invalid cache manifest digest in the training record for {path}.")
    return digests, episodes, verified


def _training_split(dataset: CachedVideoActionDataset) -> tuple[str, set[int]] | None:
    if not dataset.files:
        return None
    manifest_path = dataset.files[0].parent.parent / "cache_manifest.json"
    if not manifest_path.is_file():
        return None
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or "splits" not in manifest:
        return None

    declared = {row["episode_index"] for row in manifest["splits"]["train"]["episodes"]}
    episodes = set()
    for clip in dataset.files:
        episode = load_cache_item(clip).get("episode_index")
        if type(episode) is not int or episode < 0 or episode not in declared:
            raise ValueError(f"Cached training clip {clip} belongs to an episode outside its manifest split.")
        episodes.add(episode)

    return hashlib.sha256(raw).hexdigest(), episodes


def training_cache_provenance(
    dataset: CachedVideoActionDataset, *, parents: Iterable[str | Path | None] = (),
) -> dict | None:
    """Capture actual training episodes, including sources of resumed, initialized or teacher weights."""
    split = _training_split(dataset)
    digests, episodes = ({split[0]}, split[1]) if split else (set(), set())
    verified = split is not None
    # Even an intermediate run without a manifest must retain known conflicts from its parents.
    for parent in parents:
        if parent is not None:
            path = Path(parent).resolve()
            sources, ids, known = _checkpoint_sources(path, load_cache_item(path))
            digests.update(sources)
            episodes.update(ids)
            verified = verified and known
    if not digests:
        return None
    return {
        "version": 1,
        "manifest_sha256s": sorted(digests),
        "train_episode_ids": sorted(episodes),
        "verified": verified,
    }


def verify_training_split(
    checkpoint: Path, state: dict, manifest_sha256: str, held_out: set[int], *, allow_unverified: bool,
) -> bool:
    """Reject known conflicts even when legacy weights without evidence are allowed."""
    digests, episodes, verified = _checkpoint_sources(checkpoint, state)
    if overlap := held_out.intersection(episodes):
        raise ValueError(f"Checkpoint {checkpoint} trained on held-out episodes {sorted(overlap)}.")
    if any(digest != manifest_sha256 for digest in digests):
        raise ValueError(f"Checkpoint {checkpoint} was trained with a different PushT cache manifest.")
    if not verified and not allow_unverified:
        raise ValueError(
            f"Cannot verify the training split of {checkpoint}. Supply the original run_manifest.json "
            "for legacy baseline checkpoints or use --allow-unverified-splits to record an unverified evaluation."
        )
    return verified
