#!/usr/bin/env bash
set -euo pipefail

cat > benchmark_results.py <<'PY'
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def _json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def write_json(path: Path, data) -> None:
    """Publish a complete checkpoint benchmark report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as staging:
        temporary = Path(staging) / path.name
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(_json_value(data), handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
PY
