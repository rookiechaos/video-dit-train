from collections.abc import Mapping
import hashlib
import json
import math
import tempfile
from pathlib import Path

import torch

from src.benchmark import BENCHMARK_WEIGHTS, BenchmarkResult, QualityBenchmark, resolve_benchmark_selection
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


def check_replay(expected, actual, *, rtol: float, atol: float, field: str) -> None:
    if expected is None or actual is None:
        raise ValueError(f"Replay comparison requires a finite result at {field}.")
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key, value in expected.items():
            check_replay(value, actual[key], rtol=rtol, atol=atol, field=f"{field}.{key}")
        return
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (value, replayed) in enumerate(zip(expected, actual)):
            check_replay(value, replayed, rtol=rtol, atol=atol, field=f"{field}[{index}]")
        return
    if type(expected) is float and type(actual) is float:
        if math.isfinite(expected) and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol):
            return
    elif type(expected) is type(actual) and expected == actual:
        return
    raise ValueError(f"Replay mismatch at {field}. Saved={expected!r}, replayed={actual!r}.")


def _replay_weight_source(report: dict, benchmark_state: dict, protocol: dict) -> tuple[str, dict | None]:
    weights = report["weights"]
    if weights not in BENCHMARK_WEIGHTS:
        raise ValueError("The saved benchmark report has an invalid weight source.")
    selection = benchmark_state.get("selection")
    if selection != report.get("selection"):
        raise ValueError("The saved benchmark report and checkpoint disagree on selection settings.")
    if selection is None and weights != "model":
        raise ValueError("The default training benchmark uses model weights.")
    if selection is not None:
        if not isinstance(selection, dict):
            raise ValueError("The checkpoint has invalid benchmark selection settings.")
        resolved = resolve_benchmark_selection({
            "selection_weights": selection.get("weights"),
            "selection_metric": selection.get("metric"),
        }, protocol)
        if selection != resolved or weights != resolved["weights"]:
            raise ValueError("The saved benchmark report has inconsistent selection settings and weights.")
    return weights, selection


def verify_training_report(saved: dict, state: dict) -> tuple[str, dict | None, str]:
    """Verify saved inputs exactly while still allowing cross-backend numerical replay."""
    if not isinstance(saved, dict) or not isinstance(saved.get("runtime", {}), dict):
        raise ValueError("Expected a saved training benchmark report.")
    benchmark = state["benchmark"]
    weights, selection = _replay_weight_source(saved, benchmark, benchmark["protocol"])
    if saved.get("diagnostic_reason") != benchmark.get("diagnostic_reason"):
        raise ValueError("The benchmark report disagrees with the checkpoint's selection eligibility.")
    tensors = state.get(weights)
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError(f"Checkpoint has no {weights!r} weights.")
    check_replay(
        saved.get("runtime", {}).get("quantization", "none"), state["config"]["model"].get("quantization", "none"),
        rtol=0, atol=0, field="runtime.quantization",
    )
    for field, value in (
        ("schema_version", 1), ("step", state["step"]), ("split", "val"), ("protocol", benchmark["protocol"]),
    ):
        check_replay(saved[field], value, rtol=0, atol=0, field=field)
    if "runtime" in benchmark:
        # Compare the training metadata to the checkpoint, not the replay machine.
        check_replay(
            saved["runtime"].get("ulysses_qkv_pack", "torch"), benchmark["runtime"].get("ulysses_qkv_pack", "torch"),
            rtol=0, atol=0, field="runtime.ulysses_qkv_pack",
        )
        for field, value in benchmark["runtime"].items():
            if field != "dist_strategy":
                check_replay(saved["runtime"][field], value, rtol=0, atol=0, field=f"runtime.{field}")
    weight_digest = weights_sha256(tensors)
    verify_result_binding(saved, state, weight_digest)
    return weights, selection, weight_digest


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
