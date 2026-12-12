import json
import math
import tempfile
from pathlib import Path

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
