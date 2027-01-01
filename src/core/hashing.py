"""Content identities shared by training, caches and experiment launchers."""

import hashlib
from collections.abc import Mapping
from pathlib import Path

import torch

from src.core.serialization import json_bytes


def file_sha256(path: Path) -> str:
    """Hash the file bytes independently of the containing directory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_sha256(value, *, compact: bool = True, default=None) -> str:
    """Use canonical keys and the spacing specified by the artifact's protocol."""
    return hashlib.sha256(json_bytes(value, compact=compact, default=default)).hexdigest()


def weights_sha256(weights: Mapping[str, torch.Tensor]) -> str:
    """Match the frozen benchmark wire format for CPU state dictionaries."""
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError(f"Expected a checkpoint tensor on CPU for {name!r}.")
        header = json_bytes([name, str(tensor.dtype), list(tensor.shape)])
        digest.update(header + b"\0")
        # Byte views cover bfloat16 and avoid copying contiguous mapped weights.
        digest.update(tensor.detach().contiguous().view(-1).view(torch.uint8).numpy())
    return digest.hexdigest()
