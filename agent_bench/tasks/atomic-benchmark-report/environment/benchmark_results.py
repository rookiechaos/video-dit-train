import json
from pathlib import Path


def write_json(path: Path, data) -> None:
    """Write a checkpoint's benchmark report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
