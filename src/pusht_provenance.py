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


_FRAME_BYTES = hashlib.sha256().digest_size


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


def _frame_hashes(item: dict, path: Path) -> bytes:
    """Canonical float32 latent/action pairs, independent of IDs, storage dtype and file names."""
    latent, action = item.get("latent"), item.get("action")
    if (not isinstance(latent, torch.Tensor) or latent.ndim != 4 or not isinstance(action, torch.Tensor)
            or action.ndim != 2 or action.shape[0] != latent.shape[1] or not action.shape[0]):
        raise ValueError(f"Invalid latent/action sequence in {path}.")
    frames = latent.movedim(1, 0)
    layout = (tuple(frames.shape[1:]), action.shape[1])
    prefix = hashlib.sha256(str(layout).encode("ascii"))
    rows = torch.cat((frames.flatten(1).float(), action.float()), dim=1).detach().numpy().astype("<f4", copy=False)
    hashes = bytearray()
    for row in rows:
        digest = prefix.copy()
        digest.update(row)
        hashes.extend(digest.digest())
    return bytes(hashes)


class SplitContents:
    """Index whole training windows and held-out trajectories during the existing cache scan."""

    def __init__(self, train_frames: int | None = None):
        self.train_frames = train_frames
        self.training: set[tuple[int, str]] = set()
        self._held_out: dict[str, set[bytes]] = {"val": set(), "test": set()}
        self._window_hashes: dict[int, set[str]] = {}
        self._files: dict[str, dict[str, bytes]] = {}
        self._fingerprints: dict[str, str] | None = None

    def add(self, split: str, path: Path, item: dict, *, full_episode: bool = False) -> None:
        sequence = _frame_hashes(item, path)
        kind = "episodes" if full_episode else "clips"
        # Split identity includes sampler metadata. Overlap detection below deliberately ignores it.
        digest = hashlib.sha256(f"{item.get('episode_index')}\0".encode("utf-8"))
        indices = item.get("frame_index")
        if isinstance(indices, torch.Tensor):
            digest.update(indices.to(torch.int64).contiguous().numpy().astype("<i8", copy=False))
        digest.update(sequence)
        self._files.setdefault(f"{split}/{kind}", {})[path.name] = digest.digest()
        self._fingerprints = None
        if split == "train":
            length = self.train_frames or len(sequence) // _FRAME_BYTES
            if len(sequence) < _FRAME_BYTES * length:
                raise ValueError(f"Cached training clip {path} is shorter than the model window.")
            self.training.add((length, hashlib.sha256(sequence[:_FRAME_BYTES * length]).hexdigest()))
        else:
            other = "test" if split == "val" else "val"
            if len(sequence) >= 2 * _FRAME_BYTES and sequence in self._held_out[other]:
                raise ValueError(f"Validation and test contain identical latent/action sequences at {path}.")
            self._held_out[split].add(sequence)
            self._window_hashes.clear()

    def fingerprints(self) -> dict[str, str]:
        """Bind each available representation separately so evaluation-only copies may omit clips."""
        if self._fingerprints is not None:
            return self._fingerprints.copy()
        result = {}
        for kind, files in self._files.items():
            digest = hashlib.sha256()
            for name, content in sorted(files.items()):
                digest.update(name.encode("utf-8") + b"\0" + content)
            result[kind] = digest.hexdigest()
        self._fingerprints = result.copy()
        return result

    def check(self, training: Iterable[tuple[int, str]] | None = None) -> None:
        # Never infer leakage from a shared frame. Match a complete training window at any offset.
        for length, digest in self.training if training is None else training:
            if length < 2:
                continue
            if length not in self._window_hashes:
                width = _FRAME_BYTES * length
                self._window_hashes[length] = {
                    hashlib.sha256(sequence[start:start + width]).hexdigest()
                    for sequences in self._held_out.values() for sequence in sequences
                    for start in range(0, len(sequence) - width + 1, _FRAME_BYTES)
                }
            if digest in self._window_hashes[length]:
                raise ValueError("A complete training window matches held-out latent/action content under another episode ID.")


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
    *, read: Callable[[Path], dict] = load_cache_item, contents: SplitContents | None = None,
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
        if contents is not None:
            contents.add(split, path, item)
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
    contents: SplitContents | None = None,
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
        if contents is not None:
            contents.add(split, path, item, full_episode=True)


@dataclass(frozen=True)
class CheckpointSources:
    """Keep the evidence associated with loaded weights after releasing their checkpoint."""

    path: Path
    manifest_sha256s: frozenset[str] = frozenset()
    train_episode_ids: frozenset[int] = frozenset()
    verified: bool = False
    training_windows: frozenset[tuple[int, str]] = frozenset()
    split_sha256s: tuple[tuple[str, str], ...] = ()

    def check(
        self, manifest_sha256: str | None, held_out: set[int], contents: SplitContents | None = None,
    ) -> None:
        if overlap := held_out.intersection(self.train_episode_ids):
            raise ValueError(f"Checkpoint {self.path} trained on held-out episodes {sorted(overlap)}.")
        if manifest_sha256 is not None and self.manifest_sha256s - {manifest_sha256}:
            raise ValueError(f"Checkpoint {self.path} was trained with a different PushT cache manifest.")
        if contents is not None:
            contents.check(self.training_windows)
            if manifest_sha256 is not None and self.split_sha256s:
                observed = contents.fingerprints()
                for split, digest in self.split_sha256s:
                    if split in observed and digest != observed[split]:
                        raise ValueError(f"Cached {split} content differs from checkpoint {self.path}.")


def capture_checkpoint_sources(path: str | Path, state: Mapping) -> CheckpointSources:
    """Use the state already loaded for training, or the launcher record for legacy weights."""
    path = Path(path).resolve()
    windows, fingerprints = [], {}
    if "cache_provenance" in state:
        record = state["cache_provenance"]
        if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] not in (1, 2):
            raise ValueError(f"Unsupported cache provenance in {path}.")
        digests = record.get("manifest_sha256s")
        episodes = record.get("train_episode_ids")
        verified = record.get("verified")
        legacy = record["version"] == 1
        windows = record.get("train_window_sha256s", [] if legacy else None)
        fingerprints = record.get("split_sha256s", {} if legacy else None)
        if (not isinstance(windows, list) or any(
                not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not int or pair[0] < 1
                or not isinstance(pair[1], str) or not re.fullmatch(r"[0-9a-f]{64}", pair[1]) for pair in windows)
                or not isinstance(fingerprints, dict) or any(
                    kind not in ("train/clips", "val/clips", "test/clips", "val/episodes", "test/episodes")
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                    for kind, digest in fingerprints.items())):
            raise ValueError(f"Invalid split content provenance in {path}.")
        if (not isinstance(episodes, list) or type(verified) is not bool or (verified and not episodes)
                or any(type(episode) is not int or episode < 0 for episode in episodes)):
            raise ValueError(f"Invalid training episode provenance in {path}.")
        current = record.get("current_manifest_sha256")
        if current is not None and (not isinstance(digests, list) or current not in digests):
            raise ValueError(f"Inconsistent current cache manifest digest in {path}.")
        if not legacy and ("current_manifest_sha256" not in record or (verified and not current)
                           or (current and (not windows or "train/clips" not in fingerprints))):
            raise ValueError(f"Incomplete split content provenance in {path}.")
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
    if (not isinstance(digests, list) or (not digests and (verified or not (episodes or windows)))
            or any(not isinstance(d, str) or not re.fullmatch(r"[0-9a-f]{64}", d) for d in digests)):
        raise ValueError(f"Invalid cache manifest digest in the training record for {path}.")
    return CheckpointSources(path, frozenset(digests), frozenset(episodes), verified,
                             frozenset(map(tuple, windows)), tuple(fingerprints.items()))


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
            if "schema_version" in manifest and any(k in manifest for k in ("preprocessing", "action_normalization", "vae")):
                raise ValueError("A PushT cache manifest must declare its splits.")
        return None  # An unrelated custom cache manifest cannot attest to PushT membership.
    return manifest, hashlib.sha256(raw).hexdigest()


def _observed_episodes(files: Iterable[Path], split: str, contents: SplitContents) -> set[int]:
    """A missing manifest cannot hide known episode IDs, even in an exploratory run."""
    observed = set()
    for path in files:
        item = load_cache_item(path)
        contents.add(split, path, item, full_episode=path.name.startswith("episode_"))
        episode = item.get("episode_index")
        if episode is not None:
            if type(episode) is not int or episode < 0:
                raise ValueError(f"Invalid episode_index in {path}.")
            observed.add(episode)
    return observed


def _training_split(
    dataset: CachedVideoActionDataset, contents: SplitContents,
) -> tuple[str | None, set[int], set[int]]:
    if not dataset.files:
        return None, set(), set()
    cache = dataset.files[0].parent.parent
    record = _split_manifest(cache)
    if record is None:
        episodes = _observed_episodes(dataset.files, "train", contents)
        held_out = set()
        # Validation loss still consumes held-out clips when periodic benchmarks are disabled.
        for split in ("val", "test"):
            observed = set()
            for directory, pattern in ((cache / split, "clip_*.pt"), (cache / "episodes" / split, "episode_*.pt")):
                observed.update(_observed_episodes((p for p in directory.glob(pattern) if p.is_file()), split, contents))
            if overlap := observed & held_out:
                raise ValueError(f"Validation and test share episode IDs {sorted(overlap)} in {cache}.")
            held_out.update(observed)
        if overlap := episodes & held_out:
            raise ValueError(f"Training cache {cache} contains held-out episodes {sorted(overlap)}.")
        return None, episodes, held_out
    manifest, digest = record
    membership = manifest_episodes(manifest, require_test=False)
    episodes = validate_clip_windows(dataset.files, "train", manifest, membership["train"], contents=contents)
    for split in ("val", "test"):
        clips = sorted(p for p in (cache / split).glob("clip_*.pt") if p.is_file())
        full = (cache / "episodes" / split).is_dir()
        if split not in membership:
            if clips or (full and any((cache / "episodes" / split).glob("episode_*.pt"))):
                raise ValueError(f"The cache contains {split} data outside the declared manifest splits.")
            continue
        if clips or split == "val":
            validate_clip_windows(clips, split, manifest, membership[split], contents=contents)
        if full:
            validate_episode_files(cache, split, membership[split], contents=contents)
    return digest, episodes, _held_out(membership)


def training_cache_provenance(
    dataset: CachedVideoActionDataset, *, parents: Iterable[CheckpointSources | str | Path | None] = (),
    benchmark_enabled: bool = False, allow_unverified: bool = False, training_frames: int | None = None,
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
    # Euler, DMD and self-rollout recipes can supervise a prefix shorter than the model capacity.
    contents = SplitContents(training_frames if training_frames is not None else dataset.m_cfg.num_frames)
    current_digest, episodes, held_out = _training_split(dataset, contents)
    contents.check()
    digests = {current_digest} if current_digest is not None else set()
    verified = current_digest is not None
    # Even an intermediate run without a manifest must retain known conflicts from its parents.
    for parent in sources:
        same_manifest = current_digest is not None and parent.manifest_sha256s == {current_digest}
        if benchmark_enabled or same_manifest:
            # Do not select a best checkpoint on trajectories already seen by a parent.
            parent.check(current_digest, held_out, contents)
        digests.update(parent.manifest_sha256s)
        episodes.update(parent.train_episode_ids)
        contents.training.update(parent.training_windows)
        verified = verified and parent.verified and same_manifest
    if benchmark_enabled and dataset.files and digests and not verified and not allow_unverified:
        raise ValueError("Cannot verify the training split of every source before benchmark selection. "
                         "Use --allow-unverified-splits for an exploratory run.")
    if not digests and not episodes and not contents.training:
        return None
    return {
        "version": 2,
        "current_manifest_sha256": current_digest,
        "manifest_sha256s": sorted(digests),
        "train_episode_ids": sorted(episodes),
        "train_window_sha256s": [list(pair) for pair in sorted(contents.training)],
        "split_sha256s": contents.fingerprints(),
        "verified": verified,
    }


def verify_training_split(
    checkpoint: Path, state: dict, manifest_sha256: str, held_out: set[int], *, allow_unverified: bool,
    contents: SplitContents | None = None,
) -> bool:
    """Reject known conflicts even when legacy weights without evidence are allowed."""
    sources = capture_checkpoint_sources(checkpoint, state)
    sources.check(manifest_sha256, held_out, contents)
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
    contents = SplitContents()
    if record is None:
        sources = capture_checkpoint_sources(checkpoint, state)
        if sources.train_episode_ids or sources.training_windows:
            observed = _observed_episodes(dataset.files, dataset.split, contents)
            sources.check(None, observed, contents)
        if sources.manifest_sha256s and not allow_unverified:
            raise ValueError("A checkpoint with cache provenance requires the evaluation cache_manifest.json.")
        return {"training_split_verified": False}

    manifest, digest = record
    membership = manifest_episodes(manifest, require_test=dataset.split == "test")
    if isinstance(dataset, CachedEpisodeDataset):
        validate_episode_files(cache, dataset.split, membership[dataset.split], contents=contents)
    else:
        validate_clip_windows(dataset.files, dataset.split, manifest, membership[dataset.split], contents=contents)
    verified = verify_training_split(
        checkpoint, state, digest, _held_out(membership), allow_unverified=allow_unverified, contents=contents,
    )
    return {"cache_manifest_sha256": digest, "training_split_verified": verified}
