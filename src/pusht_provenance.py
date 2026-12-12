"""Track the training split independently of the paths used to stage PushT caches."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import torch

from src.data import CachedEpisodeDataset, CachedVideoActionDataset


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


def _check_normalization(manifest: dict) -> None:
    # Older caches may omit the normalization record entirely.
    if "action_normalization" in manifest:
        normalization = manifest["action_normalization"]
        if not isinstance(normalization, dict) or normalization.get("fit_split") != "train":
            raise ValueError("The cache must normalize actions using the training split (action_normalization.fit_split=train).")


def manifest_episodes(manifest: dict, *, require_test: bool = True) -> dict[str, dict[int, dict]]:
    """Validate disjoint episode membership before inspecting individual windows."""
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported cache manifest version.")
    _check_normalization(manifest)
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


@dataclass(frozen=True)
class CheckpointSources:
    """Keep the evidence associated with loaded weights after releasing their checkpoint."""

    path: Path
    manifest_sha256s: frozenset[str] = frozenset()
    train_episode_ids: frozenset[int] = frozenset()
    verified: bool = False

    def check(self, manifest_sha256: str | None, held_out: set[int]) -> None:
        if overlap := held_out.intersection(self.train_episode_ids):
            raise ValueError(f"Checkpoint {self.path} trained on held-out episodes {sorted(overlap)}.")
        if manifest_sha256 is not None and self.manifest_sha256s - {manifest_sha256}:
            raise ValueError(f"Checkpoint {self.path} was trained with a different PushT cache manifest.")


def capture_checkpoint_sources(path: str | Path, state: Mapping) -> CheckpointSources:
    """Use the state already loaded for training, or the launcher record for legacy weights."""
    path = Path(path).resolve()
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
        if "run_id" in state or not manifest.is_file():
            return CheckpointSources(path)
        run = json.loads(manifest.read_bytes())
        cache = run.get("cache") if isinstance(run, dict) else None
        if not isinstance(cache, dict) or "cache_manifest_sha256" not in cache:
            return CheckpointSources(path)
        digests, episodes, verified = [cache["cache_manifest_sha256"]], [], True
    # A custom cache can record observed training IDs without a manifest or verified split.
    if (not isinstance(digests, list) or (not digests and (verified or not episodes))
            or any(not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d) for d in digests)):
        raise ValueError(f"Invalid cache manifest digest in the training record for {path}.")
    return CheckpointSources(path, frozenset(digests), frozenset(episodes), verified)


def _held_out(membership: dict[str, dict[int, dict]]) -> set[int]:
    return set(membership["val"]).union(membership.get("test", {}))


def _split_manifest(cache: Path) -> tuple[dict, str] | None:
    manifest_path = cache / "cache_manifest.json"
    if not manifest_path.is_file():
        return None
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or "splits" not in manifest:
        if isinstance(manifest, dict):
            _check_normalization(manifest)
        return None  # An unrelated custom cache manifest cannot attest to PushT membership.
    return manifest, hashlib.sha256(raw).hexdigest()


def _observed_episodes(files: Iterable[Path]) -> set[int]:
    """A missing manifest cannot hide known episode IDs, even in an exploratory run."""
    observed = set()
    for path in files:
        episode = load_cache_item(path).get("episode_index")
        if episode is not None:
            if type(episode) is not int or episode < 0:
                raise ValueError(f"Invalid episode_index in {path}.")
            observed.add(episode)
    return observed


def _training_split(
    dataset: CachedVideoActionDataset, benchmark_enabled: bool,
) -> tuple[str | None, set[int], set[int]]:
    if not dataset.files:
        return None, set(), set()
    cache = dataset.files[0].parent.parent
    record = _split_manifest(cache)
    if record is None:
        episodes = _observed_episodes(dataset.files)
        held_out = set()
        if benchmark_enabled:
            for split in ("val", "test"):
                for directory, pattern in ((cache / split, "clip_*.pt"), (cache / "episodes" / split, "episode_*.pt")):
                    held_out.update(_observed_episodes(p for p in directory.glob(pattern) if p.is_file()))
            if overlap := episodes & held_out:
                raise ValueError(f"Training cache {cache} contains held-out episodes {sorted(overlap)}.")
        return None, episodes, held_out
    manifest, digest = record
    membership = manifest_episodes(manifest, require_test=False)
    episodes = validate_clip_windows(dataset.files, "train", manifest, membership["train"])
    validation = sorted(p for p in (cache / "val").glob("clip_*.pt") if p.is_file())
    validate_clip_windows(validation, "val", manifest, membership["val"])
    if (cache / "episodes" / "val").is_dir():
        validate_episode_files(cache, "val", membership["val"])
    return digest, episodes, _held_out(membership)


def training_cache_provenance(
    dataset: CachedVideoActionDataset, *, parents: Iterable[CheckpointSources | str | Path | None] = (),
    benchmark_enabled: bool = False,
) -> dict | None:
    """Capture actual training episodes, including sources of resumed, initialized or teacher weights."""
    # Standalone provenance checks can take paths. Training passes sources captured at weight load.
    sources = []
    for parent in parents:
        if isinstance(parent, (str, Path)):
            path = Path(parent).resolve()
            parent = capture_checkpoint_sources(path, load_cache_item(path))
        if parent is not None:
            sources.append(parent)
    current_digest, episodes, held_out = _training_split(dataset, benchmark_enabled)
    digests = {current_digest} if current_digest is not None else set()
    verified = current_digest is not None
    # Even an intermediate run without a manifest must retain known conflicts from its parents.
    for parent in sources:
        if benchmark_enabled:
            # Do not select a best checkpoint on trajectories already seen by a parent.
            parent.check(current_digest, held_out)
        digests.update(parent.manifest_sha256s)
        episodes.update(parent.train_episode_ids)
        verified = verified and parent.verified
    if not digests and not episodes:
        return None
    return {
        "version": 1,
        "current_manifest_sha256": current_digest,
        "manifest_sha256s": sorted(digests),
        "train_episode_ids": sorted(episodes),
        "verified": verified,
    }


def verify_training_split(
    checkpoint: Path, state: dict, manifest_sha256: str, held_out: set[int], *, allow_unverified: bool,
) -> bool:
    """Reject known conflicts even when legacy weights without evidence are allowed."""
    sources = capture_checkpoint_sources(checkpoint, state)
    sources.check(manifest_sha256, held_out)
    if not sources.verified and not allow_unverified:
        raise ValueError(
            f"Cannot verify the training split of {checkpoint}. Supply the original run_manifest.json "
            "for legacy baseline checkpoints or use --allow-unverified-splits to record an unverified evaluation."
        )
    return sources.verified


def benchmark_split_metadata(
    checkpoint: Path, state: dict, data_dir: str, dataset: CachedVideoActionDataset | CachedEpisodeDataset,
    *, allow_unverified: bool,
) -> dict:
    """Bind the evaluator's actual cache to the training record, independently of protocol pairing."""
    if not data_dir:
        return {}  # Synthetic splits are identified by the generator and protocol.
    cache = Path(data_dir)
    record = _split_manifest(cache)
    if record is None:
        sources = capture_checkpoint_sources(checkpoint, state)
        if sources.train_episode_ids:
            sources.check(None, _observed_episodes(dataset.files))
        if sources.manifest_sha256s and not allow_unverified:
            raise ValueError("A checkpoint with cache provenance requires the evaluation cache_manifest.json.")
        return {"training_split_verified": False}

    manifest, digest = record
    membership = manifest_episodes(manifest, require_test=dataset.split == "test")
    verified = verify_training_split(
        checkpoint, state, digest, _held_out(membership), allow_unverified=allow_unverified,
    )
    if isinstance(dataset, CachedEpisodeDataset):
        validate_episode_files(cache, dataset.split, membership[dataset.split])
    else:
        validate_clip_windows(dataset.files, dataset.split, manifest, membership[dataset.split])
    return {"cache_manifest_sha256": digest, "training_split_verified": verified}
