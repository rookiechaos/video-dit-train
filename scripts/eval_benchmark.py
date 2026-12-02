import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.benchmark import build_quality_benchmark
from src.benchmark_results import benchmark_record, write_json
from src.data import build_benchmark_dataset
from src.model import CausalVideoDiT, CausalVideoDiTBlock, DiTConfig
from src.runtime import cleanup_runtime, setup_runtime, wrap_model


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
    if isinstance(expected, float) and type(actual) in (int, float):
        if math.isfinite(expected) and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol):
            return
    elif type(expected) is type(actual) and expected == actual:
        return
    raise ValueError(f"Replay mismatch at {field}. Saved={expected!r}, replayed={actual!r}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Video DiT checkpoint on a fixed benchmark split")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--weights", choices=("model", "ema"), default="model")
    parser.add_argument("--data-dir", help="Location of the latent cache if it moved since training")
    parser.add_argument("--output", type=Path, help="Path for the replay report. Defaults to JSON on stdout.")
    parser.add_argument("--check", action="store_true", help="Verify against the saved training benchmark report")
    parser.add_argument("--rtol", type=float, default=1e-4, help="Relative replay tolerance")
    parser.add_argument("--atol", type=float, default=1e-6, help="Absolute replay tolerance")
    args = parser.parse_args()

    if args.check and (args.split != "val" or args.weights != "model"):
        parser.error("--check requires --split val and --weights model.")
    if any(not math.isfinite(value) or value < 0 for value in (args.rtol, args.atol)):
        parser.error("Replay tolerances must be finite and nonnegative.")

    checkpoint_path = args.checkpoint.resolve()
    report_path = checkpoint_path.with_suffix(".benchmark.json")
    protected = (checkpoint_path, report_path, checkpoint_path.parent / "best_benchmark.json")
    if args.output is not None and args.output.resolve() in {path.resolve() for path in protected}:
        parser.error("--output must differ from the checkpoint and its training reports.")
    if args.check and not report_path.is_file():
        parser.error(f"No training benchmark report found at {report_path}.")

    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        cfg = dict(state["config"])
        weights = state.get(args.weights)
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"Checkpoint {checkpoint_path} has no {args.weights!r} weights.")
        if args.data_dir is not None:
            cfg["data"] = {**cfg["data"], "data_dir": args.data_dir}

        model_cfg = DiTConfig.from_mapping(cfg["model"])
        benchmark_cfg = {**(cfg.get("benchmark") or {}), "enabled": True}
        saved_protocol = (state.get("benchmark") or {}).get("protocol")
        if args.check and saved_protocol is None:
            raise ValueError(f"Checkpoint {checkpoint_path} does not contain a replay protocol.")
        if saved_protocol is not None:
            fields = ("context_frames", "prediction_frames", "sampling_steps", "rollout_horizon", "batch_size", "seed")
            benchmark_cfg.update({field: saved_protocol[field] for field in fields if field in saved_protocol})
            if args.split == "test":
                benchmark_cfg["num_samples"] = len(saved_protocol["case_ids"])
        protocol = saved_protocol if args.split == "val" else None
        options = protocol if protocol is not None else benchmark_cfg

        dataset = build_benchmark_dataset(
            cfg, model_cfg, args.split, options.get("rollout_horizon", 0), options.get("context_frames", 4)
        )
        benchmark = build_quality_benchmark(
            benchmark_cfg, dataset, model_cfg, cfg["train"]["batch_size"], protocol=protocol
        )
        assert benchmark is not None

        rt = setup_runtime(
            prefer_fp16=bool(cfg["train"].get("prefer_fp16", False)),
            dist_strategy=cfg["train"].get("dist_strategy", "ddp"),
        )
        try:
            raw_model = CausalVideoDiT(model_cfg)
            raw_model.load_state_dict(weights)
            model = wrap_model(raw_model, rt, block_cls=CausalVideoDiTBlock)
            result = benchmark.evaluate_cases(model, rt)
        finally:
            cleanup_runtime(rt)

        if not rt.is_main:
            return
        report = benchmark_record(
            checkpoint_path, state["step"], benchmark, result, rt, weights=args.weights, split=args.split
        )
        if args.check:
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            for field in ("schema_version", "step", "weights", "split", "protocol", "metrics", "cases"):
                check_replay(saved[field], report[field], rtol=args.rtol, atol=args.atol, field=field)
            print(f"Replay verified against {report_path}.", file=sys.stderr)

        if args.output is None:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            write_json(args.output, report)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
