"""Track the training split independently of the paths used to stage PushT caches."""

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from src.data.datasets import CachedEpisodeDataset, CachedVideoActionDataset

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


def _window_key(sequence: bytes) -> tuple[int, str]:
    return len(sequence) // _FRAME_BYTES, hashlib.sha256(sequence).hexdigest()


@dataclass(frozen=True)
class _ScoreWindows:
    context: int
    prediction: int
    horizon: int
    episodes: bool

    @property
    def shortest(self) -> int:
        return self.context + (self.horizon % self.prediction or self.prediction)

    def spans(self, frames: int) -> Iterable[tuple[int, int]]:
        """Include the last partial prediction only with its entire observed history."""
        if frames < self.context + self.horizon:
            return
        for start in range(0, self.horizon, self.prediction):
            yield start, self.context + min(self.prediction, self.horizon - start)


def score_windows(options: Mapping) -> _ScoreWindows:
    """Match the first forecast and each real-history call in rollout_latents."""
    context = options.get("context_frames", 4)
    prediction = options.get("prediction_frames", 8)
    horizon = options.get("rollout_horizon", 0)
    if (any(type(n) is not int or n < 1 for n in (context, prediction))
            or type(horizon) is not int or horizon < 0 or 0 < horizon < prediction):
        raise ValueError("Invalid benchmark history, prediction or rollout length.")
    # Growing-prefix blocks retain the complete first prediction window.
    episodes = bool(horizon or options.get("two_block_rollout") or options.get("three_block_rollout"))
    return _ScoreWindows(context, prediction, horizon or prediction, episodes)


ScoreFrames = int | _ScoreWindows | None


class SplitContents:
    """Index whole training windows and held-out trajectories during the existing cache scan."""

    def __init__(self, train_frames: int | None = None):
        self.train_frames = train_frames
        self.training: set[tuple[int, str]] = set()
        self.training_sequences: set[bytes] = set()
        self._raw_training: set[bytes] = set()
        self._held_out: dict[str, set[bytes]] = {"val": set(), "test": set()}
        self._episodes: dict[str, set[bytes]] = {"val": set(), "test": set()}
        self._indexed_frames: dict[tuple[str, int, int], bytes] = {}
        self._frame_conflict: str | None = None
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
            self._raw_training.add(sequence)
            window = sequence[:_FRAME_BYTES * length]
            self.training.add(_window_key(window))
            self.training_sequences.add(window)
        else:
            other = "test" if split == "val" else "val"
            if len(sequence) >= 2 * _FRAME_BYTES and sequence in self._held_out[other]:
                raise ValueError(f"Validation and test contain identical latent/action sequences at {path}.")
            self._held_out[split].add(sequence)
            if full_episode:
                self._episodes[split].add(sequence)
            # The preprocessor encodes each frame once. All overlapping clips and
            # the rollout episode must agree at the same source frame index.
            episode = item.get("episode_index")
            if (type(episode) is int and isinstance(indices, torch.Tensor) and indices.dtype == torch.long
                    and indices.shape == (len(sequence) // _FRAME_BYTES,) and self._frame_conflict is None):
                for i, frame in enumerate(indices.tolist()):
                    key = (split, episode, frame)
                    row = sequence[i * _FRAME_BYTES:(i + 1) * _FRAME_BYTES]
                    if self._indexed_frames.setdefault(key, row) != row:
                        self._frame_conflict = (
                            f"Cached {split}/{kind} content differs across copies of episode {episode}, "
                            f"frame {frame} at {path}."
                        )
                        break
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

    def recover_sequences(self, windows: frozenset[tuple[int, str]]) -> set[bytes]:
        """Recover ordered frame hashes for v2 checkpoints only from matching training prefixes."""
        recovered = set()
        for length in {length for length, _ in windows}:
            for sequence in self._raw_training:
                prefix = sequence[:_FRAME_BYTES * length]
                if _window_key(prefix) in windows:
                    recovered.add(prefix)
        return recovered

    def check(
        self, training: Iterable[tuple[int, str]] | None = None, *, score_frames: ScoreFrames = None,
        sequences: Iterable[bytes] | None = None,
    ) -> None:
        # Never infer leakage from a shared frame. Match a complete training window at any offset.
        for length, digest in self.training if training is None else training:
            if length < 2:
                continue
            if length not in self._window_hashes:
                width = _FRAME_BYTES * length
                self._window_hashes[length] = {
                    hashlib.sha256(sequence[start:start + width]).hexdigest()
                    for held_out_sequences in self._held_out.values() for sequence in held_out_sequences
                    for start in range(0, len(sequence) - width + 1, _FRAME_BYTES)
                }
            if digest in self._window_hashes[length]:
                raise ValueError("A complete training window matches held-out latent/action content under another episode ID.")
        if self._frame_conflict:
            raise ValueError(self._frame_conflict)
        if score_frames is None:
            return
        if not isinstance(score_frames, _ScoreWindows):
            if type(score_frames) is not int or score_frames < 2:
                raise ValueError("A benchmark needs at least one history and one forecast frame.")
            score_frames = _ScoreWindows(score_frames - 1, 1, 1, False)
        # Only examine complete scored windows. A repeated stationary tail beyond
        # the rollout horizon is not evidence of an identical forecast.
        windows: dict[str, set[bytes]] = {}
        for split, sequences_for_split in self._held_out.items():
            if score_frames.episodes and self._episodes[split]:
                sequences_for_split = self._episodes[split]
            windows[split] = {
                sequence[start * _FRAME_BYTES:(start + length) * _FRAME_BYTES]
                for sequence in sequences_for_split
                for start, length in score_frames.spans(len(sequence) // _FRAME_BYTES)
            }
        if windows["val"] & windows["test"]:
            raise ValueError("Validation and test contain identical scored latent/action windows.")
        held_out = windows["val"] | windows["test"]
        widths = {len(window) for window in held_out}
        for sequence in self.training_sequences if sequences is None else sequences:
            for width in widths:
                for start in range(0, len(sequence) - width + 1, _FRAME_BYTES):
                    if sequence[start:start + width] in held_out:
                        raise ValueError("A training window matches held-out scored latent/action content.")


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
class _FrameVAE:
    """Framewise PushT transform, independent of the episode split and cache path."""

    repo_id: str
    revision: str | None
    scaling_factor: float
    weights_sha256: str | None

    @classmethod
    def read(cls, record: Mapping) -> "_FrameVAE | None":
        if "vae" not in record:
            return None
        vae = record["vae"]
        if not isinstance(vae, Mapping):
            raise ValueError("Invalid framewise VAE record.")
        repo, revision = vae.get("repo_id"), vae.get("revision")
        scale, digest = vae.get("scaling_factor"), vae.get("weights_sha256")
        if (not isinstance(repo, str) or not repo or (revision is not None and not isinstance(revision, str))
                or type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
                or (digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)))):
            raise ValueError("Invalid framewise VAE identity or scaling factor.")
        return cls(repo, revision, scale, digest)

    def matches(self, other: "_FrameVAE") -> bool:
        if self.scaling_factor != other.scaling_factor:
            return False
        if self.weights_sha256 and other.weights_sha256:
            return self.weights_sha256 == other.weights_sha256
        # Caches made before tensor fingerprints were added identify the source by revision.
        return (self.repo_id, self.revision) == (other.repo_id, other.revision)


@dataclass(frozen=True)
class CheckpointSources:
    """Keep the evidence associated with loaded weights after releasing their checkpoint."""

    path: Path
    manifest_sha256s: frozenset[str] = frozenset()
    train_episode_ids: frozenset[int] = frozenset()
    verified: bool = False
    training_windows: frozenset[tuple[int, str]] = frozenset()
    split_sha256s: tuple[tuple[str, str], ...] = ()
    training_sequences: frozenset[bytes] = frozenset()
    frame_vae: _FrameVAE | None = None

    def sequences_for(self, contents: SplitContents) -> frozenset[bytes]:
        if len(self.training_sequences) == len(self.training_windows):
            return self.training_sequences
        return self.training_sequences | contents.recover_sequences(self.training_windows)

    def _check_bindings(self, observed: dict[str, str], score_frames: ScoreFrames) -> bool:
        """A newly staged representation needs an existing copy to establish identity."""
        bound = dict(self.split_sha256s)
        for key, digest in self.split_sha256s:
            if key in observed and observed[key] != digest:
                raise ValueError(f"Cached {key} content differs from checkpoint {self.path}.")
        for split in ("val", "test"):
            copies = {f"{split}/clips", f"{split}/episodes"}
            original, staged = copies & bound.keys(), copies & observed.keys()
            if original and staged and not original & staged:
                return False
        if any(key.startswith("test/") and key not in bound for key in observed):
            # An unbound test split must also be compared with the validation data
            # used for selection. A short clip cannot establish a full rollout.
            if isinstance(score_frames, _ScoreWindows) and score_frames.episodes:
                return "val/episodes" in observed
            return "val/clips" in observed or "val/episodes" in observed
        return True

    def check(
        self, manifest_sha256: str | None, held_out: set[int], contents: SplitContents | None = None,
        *, score_frames: ScoreFrames = None,
    ) -> bool:
        """Reject known conflicts and report whether enough evidence exists for shorter forecasts."""
        if overlap := held_out.intersection(self.train_episode_ids):
            raise ValueError(f"Checkpoint {self.path} trained on held-out episodes {sorted(overlap)}.")
        if manifest_sha256 is not None and self.manifest_sha256s - {manifest_sha256}:
            raise ValueError(f"Checkpoint {self.path} was trained with a different PushT cache manifest.")
        if contents is None:
            return True
        sequences = self.sequences_for(contents)
        contents.check(self.training_windows, score_frames=score_frames, sequences=sequences)
        if manifest_sha256 is not None and not self._check_bindings(contents.fingerprints(), score_frames):
            return False
        if score_frames is None or len(sequences) == len(self.training_windows):
            return True
        missing = self.training_windows.difference(map(_window_key, sequences))
        shortest = score_frames.shortest if isinstance(score_frames, _ScoreWindows) else score_frames
        return all(length <= shortest for length, _ in missing)


def capture_checkpoint_sources(path: str | Path, state: Mapping) -> CheckpointSources:
    """Use the state already loaded for training, or the launcher record for legacy weights."""
    path = Path(path).resolve()
    windows, fingerprints, sequences = [], {}, frozenset()
    frame_vae = None
    if "cache_provenance" in state:
        record = state["cache_provenance"]
        if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] not in (1, 2, 3):
            raise ValueError(f"Unsupported cache provenance in {path}.")
        frame_vae = _FrameVAE.read(record)
        digests = record.get("manifest_sha256s")
        episodes = record.get("train_episode_ids")
        verified = record.get("verified")
        legacy = record["version"] == 1
        windows = record.get("train_window_sha256s", [] if legacy else None)
        fingerprints = record.get("split_sha256s", {} if legacy else None)
        inherited = record.get("inherited_split_sha256s", {})
        if (not isinstance(fingerprints, dict) or not isinstance(inherited, dict)
                or "train/clips" in inherited or inherited.keys() & fingerprints.keys()):
            raise ValueError(f"Invalid split content provenance in {path}.")
        fingerprints = {**inherited, **fingerprints}
        if (not isinstance(windows, list) or any(
                not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not int or pair[0] < 1
                or not isinstance(pair[1], str) or not re.fullmatch(r"[0-9a-f]{64}", pair[1]) for pair in windows)
                or any(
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
        if record["version"] == 3:
            frames = record.get("train_window_frames")
            if not isinstance(frames, list) or any(
                not isinstance(item, str) or not re.fullmatch(r"(?:[0-9a-f]{64})+", item) for item in frames
            ):
                raise ValueError(f"Invalid ordered frame provenance in {path}.")
            sequences = frozenset(bytes.fromhex(item) for item in frames)
            keys = set(map(_window_key, sequences))
            targets = set(map(tuple, windows))
            if not keys <= targets or (verified and keys != targets):
                raise ValueError(f"Ordered frame provenance does not match training windows in {path}.")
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
                             frozenset(map(tuple, windows)), tuple(fingerprints.items()), sequences, frame_vae)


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


def _observed_held_out(cache: Path, contents: SplitContents) -> set[int]:
    held_out = set()
    for split in ("val", "test"):
        observed = set()
        for directory, pattern in ((cache / split, "clip_*.pt"), (cache / "episodes" / split, "episode_*.pt")):
            observed.update(_observed_episodes((p for p in directory.glob(pattern) if p.is_file()), split, contents))
        if overlap := observed & held_out:
            raise ValueError(f"Validation and test share episode IDs {sorted(overlap)} in {cache}.")
        held_out.update(observed)
    return held_out


def validate_held_out(
    cache: Path, manifest: dict, membership: dict[str, dict[int, dict]], contents: SplitContents,
    *, require_clips: tuple[str, ...] = (), require_episodes: tuple[str, ...] = (),
) -> None:
    """Scan both staged splits, including a test split that was absent at training time."""
    for split in ("val", "test"):
        clips = sorted(p for p in (cache / split).glob("clip_*.pt") if p.is_file())
        full = (cache / "episodes" / split).is_dir()
        if split not in membership:
            if clips or (full and any((cache / "episodes" / split).glob("episode_*.pt"))):
                raise ValueError(f"The cache contains {split} data outside the declared manifest splits.")
            continue
        if clips or split in require_clips:
            validate_clip_windows(clips, split, manifest, membership[split], contents=contents)
        if full or split in require_episodes:
            validate_episode_files(cache, split, membership[split], contents=contents)


def _training_split(
    dataset: CachedVideoActionDataset, contents: SplitContents,
) -> tuple[str | None, set[int], set[int], _FrameVAE | None]:
    if not dataset.files:
        return None, set(), set(), None
    cache = dataset.files[0].parent.parent
    record = _split_manifest(cache)
    if record is None:
        episodes = _observed_episodes(dataset.files, "train", contents)
        held_out = _observed_held_out(cache, contents)
        if overlap := episodes & held_out:
            raise ValueError(f"Training cache {cache} contains held-out episodes {sorted(overlap)}.")
        return None, episodes, held_out, None
    manifest, digest = record
    membership = manifest_episodes(manifest, require_test=False)
    episodes = validate_clip_windows(dataset.files, "train", manifest, membership["train"], contents=contents)
    validate_held_out(cache, manifest, membership, contents, require_clips=("val",))
    return digest, episodes, _held_out(membership), _FrameVAE.read(manifest)


def training_cache_provenance(
    dataset: CachedVideoActionDataset, *, parents: Iterable[CheckpointSources | str | Path | None] = (),
    benchmark_enabled: bool = False, allow_unverified: bool = False, training_frames: int | None = None,
    score_frames: ScoreFrames = None,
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
    current_digest, episodes, held_out, frame_vae = _training_split(dataset, contents)
    contents.check(score_frames=score_frames)
    digests = {current_digest} if current_digest is not None else set()
    verified = current_digest is not None
    observed, inherited = contents.fingerprints(), {}
    # Even an intermediate run without a manifest must retain known conflicts from its parents.
    current_vae = frame_vae
    for parent in sources:
        if (current_vae is not None and parent.frame_vae is None and parent.manifest_sha256s
                and current_digest not in parent.manifest_sha256s):
            raise ValueError(
                f"Cannot verify the framewise VAE of {parent.path} across different cache manifests. "
                "Use the original cache for this legacy checkpoint."
            )
        if parent.frame_vae is not None:
            if frame_vae is not None and not frame_vae.matches(parent.frame_vae):
                raise ValueError(f"Checkpoint {parent.path} uses different framewise VAE weights or scaling.")
            if frame_vae is None or frame_vae.weights_sha256 is None:
                frame_vae = parent.frame_vae
        same_manifest = current_digest is not None and parent.manifest_sha256s == {current_digest}
        if benchmark_enabled or same_manifest:
            # Do not select a best checkpoint on trajectories already seen by a parent.
            complete = parent.check(current_digest, held_out, contents, score_frames=score_frames)
            verified = verified and complete
        if same_manifest:
            # A temporarily unmounted held-out collection is still pinned by the parent.
            # Keep it separate from the current cache fingerprints used for timing.
            for key, digest in parent.split_sha256s:
                if key not in observed and inherited.setdefault(key, digest) != digest:
                    raise ValueError(f"Parent checkpoints disagree on cached {key} content.")
        digests.update(parent.manifest_sha256s)
        episodes.update(parent.train_episode_ids)
        contents.training.update(parent.training_windows)
        contents.training_sequences.update(parent.sequences_for(contents))
        verified = verified and parent.verified and same_manifest
    verified = verified and len(contents.training_sequences) == len(contents.training)
    if benchmark_enabled and dataset.files and digests and not verified and not allow_unverified:
        raise ValueError("Cannot verify the training split of every source before benchmark selection. "
                         "Use --allow-unverified-splits for an exploratory run.")
    if not digests and not episodes and not contents.training:
        return None
    return {
        "version": 3,
        "current_manifest_sha256": current_digest,
        **({"vae": asdict(frame_vae)} if frame_vae is not None else {}),
        "manifest_sha256s": sorted(digests),
        "train_episode_ids": sorted(episodes),
        "train_window_sha256s": [list(pair) for pair in sorted(contents.training)],
        "train_window_frames": [sequence.hex() for sequence in sorted(contents.training_sequences)],
        "split_sha256s": observed,
        **({"inherited_split_sha256s": inherited} if inherited else {}),
        "verified": verified,
    }


def verify_training_split(
    checkpoint: Path, state: dict, manifest_sha256: str, held_out: set[int], *, allow_unverified: bool,
    contents: SplitContents | None = None, score_frames: ScoreFrames = None,
) -> bool:
    """Reject known conflicts even when legacy weights without evidence are allowed."""
    sources = capture_checkpoint_sources(checkpoint, state)
    complete = sources.check(manifest_sha256, held_out, contents, score_frames=score_frames)
    verified = sources.verified and complete
    if not verified and not allow_unverified:
        raise ValueError(
            f"Cannot verify the training split of {checkpoint}. Stage the original validation data and any "
            "legacy training clips or run_manifest.json, or use --allow-unverified-splits for exploratory evaluation."
        )
    return verified


def benchmark_split_metadata(
    checkpoint: Path, state: dict, data_dir: str, dataset: CachedVideoActionDataset | CachedEpisodeDataset,
    *, allow_unverified: bool, score_frames: ScoreFrames = None,
) -> dict:
    """Bind the evaluator's actual cache to the training record, independently of protocol pairing."""
    if not data_dir:
        return {}  # Synthetic splits are identified by the generator and protocol.
    cache = Path(data_dir)
    record = _split_manifest(cache)
    contents = SplitContents()
    if score_frames is None:
        score_frames = dataset.frames if isinstance(dataset, CachedEpisodeDataset) else dataset.m_cfg.num_frames
    if record is None:
        sources = capture_checkpoint_sources(checkpoint, state)
        observed = _observed_held_out(cache, contents)
        sources.check(None, observed, contents, score_frames=score_frames)
        if sources.manifest_sha256s and not allow_unverified:
            raise ValueError("A checkpoint with cache provenance requires the evaluation cache_manifest.json.")
        return {"training_split_verified": False}

    manifest, digest = record
    membership = manifest_episodes(manifest, require_test=dataset.split == "test")
    from_episodes = isinstance(dataset, CachedEpisodeDataset)
    validate_held_out(
        cache, manifest, membership, contents,
        require_episodes=(dataset.split,) if from_episodes else (),
        require_clips=() if from_episodes else (dataset.split,),
    )
    # Older v2 records contain only whole-window digests. Reconstruct shorter spans
    # when matching training clips are still available, including after relocation.
    provenance = state.get("cache_provenance")
    if isinstance(provenance, dict) and provenance.get("version") == 2:
        clips = sorted(p for p in (cache / "train").glob("clip_*.pt") if p.is_file())
        if clips:
            validate_clip_windows(clips, "train", manifest, membership["train"], contents=contents)
    verified = verify_training_split(
        checkpoint, state, digest, _held_out(membership), allow_unverified=allow_unverified, contents=contents,
        score_frames=score_frames,
    )
    return {"cache_manifest_sha256": digest, "training_split_verified": verified}
