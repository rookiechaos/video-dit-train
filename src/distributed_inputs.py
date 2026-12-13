"""Check rank-local inputs before entering the next distributed training phase."""

from contextlib import contextmanager
import hashlib
import json
import os

import torch

from src.runtime import RuntimeContext, all_reduce_sum


def torchrun_workers() -> bool:
    """A multi-rank launch must rendezvous before opening rank-local files."""
    return "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1


@contextmanager
def rank_inputs(rt: RuntimeContext | None, stage: str):
    """Agree on a digest or propagate a local validation failure to every worker.

    Only wrap local work here. No worker can enter another collective until all
    peers have finished checking their local inputs, including a failing peer.
    """
    evidence = {}
    if rt is None or rt.world_size == 1:
        yield evidence
        return

    error = None
    try:
        yield evidence
        # Cache evidence can be much larger than the model recipe. Avoid a second
        # full copy of the ordered frame hashes on each node.
        fingerprint = hashlib.sha256()
        encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
        for chunk in encoder.iterencode(evidence):
            fingerprint.update(chunk.encode())
        digest = fingerprint.digest()
    except (Exception, SystemExit) as exc:
        error = exc
        digest = bytes(32)
    # One row per rank. Reuse the same SUM collective on Gloo, NCCL and XLA.
    rows = torch.zeros(rt.world_size, 33, dtype=torch.int32)
    rows[rt.rank] = torch.tensor([int(error is not None), *digest])
    reports = all_reduce_sum(rows.to(rt.device), rt).tolist()
    if failed := [rank for rank, row in enumerate(reports) if row[0]]:
        detail = f". Rank {rt.rank} reported {error}" if error is not None else ""
        raise ValueError(f"Distributed {stage} validation failed on ranks {failed}{detail}.") from error
    if different := [rank for rank, row in enumerate(reports) if row != reports[0]]:
        raise ValueError(f"Distributed {stage} mismatch between rank 0 and ranks {different}.")
