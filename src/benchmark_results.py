from collections.abc import Mapping
import hashlib
import json
import math
import tempfile
from pathlib import Path

import torch

from src.benchmark import BenchmarkResult, QualityBenchmark
from src.runtime import RuntimeContext


def _json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def weights_sha256(weights: Mapping[str, torch.Tensor]) -> str:
    """Hash the selected CPU tensors independently of paths, run IDs and serialization order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError(f"Expected a checkpoint tensor on CPU for {name!r}.")
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
        digest.update(header.encode("utf-8") + b"\0")
        # Byte views also support bfloat16. Contiguous mapped weights need no copy.
        digest.update(tensor.detach().contiguous().view(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def result_sha256(metrics: dict, cases: list) -> str:
    """Bind a training sidecar to its checkpoint before applying numerical replay tolerances."""
    data = _json_value({"metrics": metrics, "cases": cases})
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_result_binding(saved: dict, checkpoint: dict, weight_digest: str) -> None:
    """Legacy checkpoints may predate the result and weight fingerprints."""
    benchmark = checkpoint["benchmark"]
    if "result_sha256" in benchmark:
        if benchmark["result_sha256"] is None:
            raise ValueError("This checkpoint did not run a training benchmark at the saved step.")
        if benchmark["result_sha256"] != result_sha256(saved["metrics"], saved["cases"]):
            raise ValueError("The saved benchmark metrics or cases differ from the checkpoint's original results.")
        if "synthetic" not in benchmark["protocol"].get("data_identity", {}):
            source = checkpoint.get("cache_provenance") or {}
            if (saved.get("training_split_verified") is not source.get("verified", False)
                    or saved.get("cache_manifest_sha256") != source.get("current_manifest_sha256")):
                raise ValueError("The saved benchmark split evidence disagrees with the checkpoint.")
    if "result_sha256" in benchmark or "weights_sha256" in saved:
        if saved.get("weights_sha256") != weight_digest:
            raise ValueError("The saved benchmark weights_sha256 does not match the selected checkpoint weights.")


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as staging:
        temporary = Path(staging) / path.name
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(_json_value(data), handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)


def benchmark_runtime(rt: RuntimeContext) -> dict:
    """Describe the numerical execution path shared by reports and checkpoint selection."""
    return {
        "device_type": rt.device_type,
        "dtype": str(rt.dtype),
        "world_size": rt.world_size,
        "sequence_parallel": rt.sequence_parallel,
        "sequence_parallel_size": rt.sequence_parallel_size,
        **({"ulysses_qkv_pack": rt.ulysses_qkv_pack} if rt.sequence_parallel == "ulysses" else {}),
    }


def benchmark_record(
    checkpoint_path: Path,
    step: int,
    benchmark: QualityBenchmark,
    result: BenchmarkResult,
    rt: RuntimeContext,
    *,
    weight_digest: str,
    weights: str = "model",
    split: str = "val",
    quantization: str = "none",
    selection: dict[str, str] | None = None,
) -> dict:
    """Record fake quantization in runtime metadata, with absence meaning none."""
    return _json_value({
        "schema_version": 1,
        "step": step,
        "checkpoint": checkpoint_path.name,
        "weights": weights,
        "weights_sha256": weight_digest,
        "split": split,
        **({"selection": selection} if selection is not None else {}),
        "protocol": benchmark.protocol,
        "runtime": {
            **benchmark_runtime(rt),
            **({"quantization": quantization} if quantization != "none" else {}),
        },
        "metrics": result.metrics,
        "cases": result.cases,
    })
