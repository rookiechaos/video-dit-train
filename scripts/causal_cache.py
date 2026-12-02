import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.research.causal_cache import calibrate_motion, forecast_stream
from src.research.common import load_model, load_tensors, save_tensors


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _experiment(args, model, inputs, data, source):
    calibration = load_tensors(args.calibration)
    if calibration.get("source") != source:
        raise ValueError("The calibration must use the same checkpoint and weight family.")
    if args.repeats < 1:
        raise ValueError("Repeats must be positive.")
    context, _, noise = inputs
    total_frames = context.shape[2] + noise.shape[2]
    variants = [("full", "recent", total_frames), ("recent", "recent", args.budget), ("causal", "causal", args.budget)]
    if args.anchor_fraction != 1 or args.appearance_refresh != 1:
        variants.append(("causal_sparse", "causal", args.budget))
    target = data.get("target")
    if target is not None:
        if not isinstance(target, torch.Tensor) or target.shape != noise.shape or not torch.isfinite(target).all():
            raise ValueError("Optional targets must be finite tensors matching the future noise shape.")
        target = target.float()
    predictions = {}
    reports = {}
    for name, policy, budget in variants:
        def sample():
            sparse = name == "causal_sparse"
            return forecast_stream(
                model, *inputs, calibration, policy=policy, budget=budget, block_size=args.block_size,
                steps=args.steps, guidance_scale=args.guidance_scale,
                anchor_fraction=args.anchor_fraction if sparse else 1,
                appearance_refresh=args.appearance_refresh if sparse else 1,
            )

        sample()
        timings = []
        for _ in range(args.repeats):
            _sync(context.device)
            started = perf_counter()
            prediction, report = sample()
            _sync(context.device)
            timings.append(perf_counter() - started)
        predictions[name] = prediction.cpu()
        report["median_seconds"] = median(timings)
        report["mse_vs_full"] = (predictions[name] - predictions["full"]).square().mean().item()
        if target is not None:
            report["target_mse"] = (prediction - target).square().mean().item()
        reports[name] = report
    save_tensors(args.output, {"predictions": predictions, "reports": reports, "source": source},
                 inputs=(args.checkpoint, args.input, args.calibration))
    print(json.dumps(reports, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description="Calibrate and test causal temporal K/V eviction in dense Video DiT")
    parser.add_argument("stage", choices=("calibrate", "forecast"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Tensor dictionary with context, actions, and noise")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", choices=("model", "ema"), default="ema")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--probes", type=int, default=4)
    parser.add_argument("--validation-samples", type=int, default=0, help="Reserve the final N input cases for rank checks")
    parser.add_argument("--motion-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration", type=Path, help="Result of the calibration stage")
    parser.add_argument("--budget", type=int, default=4, help="Maximum number of persistent history frames")
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    parser.add_argument("--anchor-fraction", type=float, default=1.0, help="Fraction of future frame blocks recomputed by motion heads")
    parser.add_argument("--appearance-refresh", type=int, default=1, help="Euler steps between appearance head refreshes")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "forecast" and args.calibration is None:
        parser.error("forecast requires --calibration.")
    try:
        with args.checkpoint.open("rb") as handle:
            source = {"checkpoint_sha256": hashlib.file_digest(handle, "sha256").hexdigest(), "weights": args.weights}
        model = load_model(args.checkpoint, args.weights, args.device, require_cfg=True)
        data = load_tensors(args.input, args.device)
        inputs = tuple(data[key].float() for key in ("context", "actions", "noise"))
        if args.stage == "calibrate":
            calibration = calibrate_motion(
                model, *inputs, probes=args.probes, validation_samples=args.validation_samples,
                motion_fraction=args.motion_fraction, seed=args.seed,
            )
            calibration["source"] = source
            save_tensors(args.output, calibration, inputs=(args.checkpoint, args.input))
            summary = {key: value.tolist() if isinstance(value, torch.Tensor) else value
                       for key, value in calibration.items() if key not in ("projector", "future_projector")}
            print(json.dumps(summary, indent=2, allow_nan=False))
        else:
            _experiment(args, model, inputs, data, source)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
