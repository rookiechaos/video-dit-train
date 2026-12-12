"""Track the training split independently of the paths used to stage PushT caches."""

from collections import Counter
from collections.abc import Callable, Iterable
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


def manifest_episodes(manifest: dict, *, require_test: bool = True) -> dict[str, dict[int, dict]]:
    """Validate disjoint episode membership before inspecting individual windows."""
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported cache manifest version.")
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("The cache manifest must record train, val, and test episode membership.")
    episodes = {}
    seen = set()
    required = ("train", "val", "test") if require_test or "test" in splits else ("train", "val")
    for split in required:
        record = splits.get(split)
        if not isinstance(record, dict):
            raise ValueError(f"The cache manifest must record the {split} split.")
        entries = record.get("episodes")
        count = record.get("episode_count")
        if not isinstance(entries, list) or not entries or type(count) is not int or count != len(entries):
            raise ValueError(f"Invalid episode membership count in the manifest's {split} split.")
        episodes[split] = {}
        for episode in entries:
            episode_id = episode.get("episode_index") if isinstance(episode, dict) else None
            if type(episode_id) is not int or episode_id < 0:
                raise ValueError(f"Invalid episode_index in the manifest's {split} split.")
            if episode_id in seen:
                raise ValueError(f"Episode {episode_id} appears more than once across the cache manifest splits.")
            seen.add(episode_id)
            episodes[split][episode_id] = episode
    return episodes


def validate_clip_windows(
    files: Iterable[Path], split: str, manifest: dict, episodes: dict[int, dict],
    *, read: Callable[[Path], dict] = load_cache_item,
) -> set[int]:
    """Check each declared sliding window once, using the original cache length before model cropping."""
    spec = manifest.get("preprocessing")
    if spec is not None:
        if not isinstance(spec, dict):
            raise ValueError("Invalid cache preprocessing settings.")
        window, stride = spec.get("window_len"), spec.get("stride")
        if any(type(n) is not int or n < 1 for n in (window, stride)):
            raise ValueError("Cache window_len and stride must be positive integers.")

    starts = {episode_id: Counter() for episode_id in episodes}
    observed = set()
    for path in files:
        item = read(path)
        episode = item.get("episode_index")
        if type(episode) is not int or episode not in episodes:
            raise ValueError(f"Cached {split} clip {path} belongs to an episode outside its manifest split.")
        observed.add(episode)
        if spec is None:
            continue  # Legacy manifests only describe split membership.
        indices, latent, action = item.get("frame_index"), item.get("latent"), item.get("action")
        if (not isinstance(indices, torch.Tensor) or indices.dtype != torch.long or indices.shape != (window,)
                or not torch.all(indices[1:] - indices[:-1] == 1)):
            raise ValueError(f"Invalid source frame indices in {path}.")
        if (not isinstance(latent, torch.Tensor) or latent.ndim != 4 or latent.shape[1] != window
                or not isinstance(action, torch.Tensor) or action.ndim != 2 or action.shape[0] != window):
            raise ValueError(f"Cached latent and action lengths must match window_len in {path}.")
        starts[episode][indices[0].item()] += 1

    if spec is not None:
        for episode_id, episode in episodes.items():
            first, frames, last = (episode.get(key) for key in ("first_frame_index", "frames", "last_frame_index"))
            if (any(type(n) is not int for n in (first, frames, last))
                    or frames < window or last != first + frames - 1):
                raise ValueError(f"Invalid frame range for {split} episode {episode_id}.")
            expected = range(first, first + frames - window + 1, stride)
            if episode.get("clip_count") != len(expected) or starts[episode_id] != Counter(expected):
                raise ValueError(f"Cached window starts differ from the expected stride for {split} episode {episode_id}.")
        if sum(counter.total() for counter in starts.values()) != manifest["splits"][split].get("clip_count"):
            raise ValueError(f"Cached clip counts differ from the manifest for {split}.")
    return observed


def validate_episode_files(
    cache: Path, split: str, episodes: dict[int, dict], *, read: Callable[[Path], dict] = load_cache_item,
) -> None:
    """Require a complete trajectory for each declared episode of a held-out split."""
    directory = cache / "episodes" / split
    names = {path.name for path in directory.glob("episode_*.pt") if path.is_file()}
    expected = {f"episode_{key:06d}.pt": episode for key, episode in episodes.items()}
    if names != expected.keys():
        raise ValueError(f"Held-out {split} episode files do not match the cache manifest.")
    for name, episode in sorted(expected.items()):
        path = directory / name
        frames, first, last = (episode.get(key) for key in ("frames", "first_frame_index", "last_frame_index"))
        if (any(type(value) is not int for value in (frames, first, last))
                or frames < 1 or last != first + frames - 1):
            raise ValueError(f"Invalid frame range for {split} episode {name} in the cache manifest.")
        item = read(path)
        episode_id = item.get("episode_index")
        if type(episode_id) is not int or episode_id != episode["episode_index"]:
            raise ValueError(f"Held-out episode {path} has an episode_index that differs from the manifest.")
        latent, actions, indices = item.get("latent"), item.get("action"), item.get("frame_index")
        if (
            not isinstance(latent, torch.Tensor) or latent.ndim != 4 or latent.shape[1] != frames
            or not isinstance(actions, torch.Tensor) or actions.ndim != 2 or actions.shape[0] != frames
            or not isinstance(indices, torch.Tensor) or indices.shape != (frames,) or indices.dtype != torch.long
            or indices[0].item() != first or indices[-1].item() != last
            or not torch.all(indices[1:] - indices[:-1] == 1)
        ):
            raise ValueError(f"Held-out episode {path} does not contain the complete frame range in the manifest.")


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

    membership = manifest_episodes(manifest, require_test=False)
    episodes = validate_clip_windows(dataset.files, "train", manifest, membership["train"])
    validation = sorted(p for p in (manifest_path.parent / "val").glob("clip_*.pt") if p.is_file())
    validate_clip_windows(validation, "val", manifest, membership["val"])
    if (manifest_path.parent / "episodes" / "val").is_dir():
        validate_episode_files(manifest_path.parent, "val", membership["val"])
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
