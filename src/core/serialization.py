"""Deterministic metadata encoding and atomic publication of training artifacts."""

import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def json_bytes(value, *, compact: bool = True, default=None) -> bytes:
    """Encode finite metadata. Older optimizer and latent digests include spaces."""
    separators = (",", ":") if compact else None
    return json.dumps(value, sort_keys=True, separators=separators, allow_nan=False, default=default).encode("utf-8")


@contextmanager
def _atomic_text_stream(path: Path):
    """Publish UTF-8 text in one rename on the target filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as staging:
        temporary = Path(staging) / path.name
        with temporary.open("w", encoding="utf-8") as stream:
            yield stream
        temporary.replace(path)


def write_text_atomic(path: Path, text: str) -> None:
    with _atomic_text_stream(path) as stream:
        stream.write(text)


def _report_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _report_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_report_value(item) for item in value]
    return value


def write_json(path: Path, data) -> None:
    """Preserve the report format, including null for unavailable metrics."""
    with _atomic_text_stream(path) as stream:
        json.dump(_report_value(data), stream, indent=2, allow_nan=False)
        stream.write("\n")
