"""Pin an evaluation input for multiple subprocesses that reopen the same path."""

import hashlib
import os
from pathlib import Path
import shutil

from src.pusht_provenance import checkpoint_run_dir


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def snapshot_checkpoint(
    source: Path, directory: Path, *, expected: os.stat_result | None = None,
) -> tuple[Path, str]:
    """Stream one private copy into an empty staging directory and hash the copied bytes."""
    before = _identity(expected if expected is not None else source.stat())
    digest = hashlib.sha256()
    target = directory / source.name
    # A hard link would still expose the reader to in-place writes on the source.
    with source.open("rb") as reader, target.open("xb") as writer:
        if _identity(os.fstat(reader.fileno())) != before:
            raise ValueError(f"Checkpoint changed after preflight: {source}.")
        while chunk := reader.read(4 * 1024 * 1024):
            writer.write(chunk)
            digest.update(chunk)
        if _identity(os.fstat(reader.fileno())) != before:
            raise ValueError(f"Checkpoint changed during snapshot: {source}.")

    # Legacy checkpoints, including archived runs, rely on an adjacent launcher manifest.
    manifest = checkpoint_run_dir(source) / "run_manifest.json"
    if manifest.is_file():
        shutil.copyfile(manifest, directory / manifest.name)
    if _identity(source.stat()) != before:
        raise ValueError(f"Checkpoint changed during snapshot: {source}.")
    return target, digest.hexdigest()
