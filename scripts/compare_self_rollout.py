"""Compare clean, EMA-generated, and student-generated training histories."""

import argparse
import json
from pathlib import Path
from pickle import UnpicklingError
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.benchmark import benchmark_required_horizon
from src.benchmark_results import weights_sha256, write_json
from src.checkpoint_snapshot import snapshot_checkpoint
from src.data import build_benchmark_dataset
from src.distillation import (
    distilled_guidance_scale, distilled_sampling_steps, validate_checkpoint_guidance, validate_distillation_resume,
    validate_weight_tensors,
)
from src.model import DiTConfig
from src.pusht_provenance import benchmark_split_metadata, score_windows


BLOCK_FRAMES = 4
SAMPLING_STEPS = 4
HORIZONS = (16, 32, 64)
ARMS = ("flow_matching", "ema_history", "self_rollout")


def _build_config(source_config: dict, args: argparse.Namespace, *, source: tuple[Path, dict] | None = None) -> dict:
    template = source_config if args.config is None else yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(template, dict) or any(
        not isinstance(template.get(key), dict) for key in ("model", "train", "data")
    ):
        raise ValueError("The configuration must have model, train, and data mappings.")
    model_cfg = DiTConfig.from_mapping(template["model"])
    source_model_cfg = DiTConfig.from_mapping(source_config["model"])
    if model_cfg != source_model_cfg:
        raise ValueError("The template model configuration must match the source checkpoint.")
    if model_cfg.num_frames < 3 * BLOCK_FRAMES:
        raise ValueError(f"The source checkpoint must support at least {3 * BLOCK_FRAMES} frames.")

    train_config = template["train"]
    if (
        train_config.get("device", "auto") != "auto"
        or train_config.get("dist_strategy") == "xla"
        or train_config.get("sequence_parallel", "none") != "none"
        or train_config.get("sequence_parallel_size", 1) != 1
    ):
        raise ValueError("Choose a single-device, dense training template for this comparison.")

    benchmark_config = template.get("benchmark")
    if benchmark_config is None:
        benchmark_config = {}
    if not isinstance(benchmark_config, dict):
        raise ValueError("benchmark must be a YAML mapping.")
    num_samples = args.num_samples if args.num_samples is not None else benchmark_config.get("num_samples", 16)
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("At least two benchmark samples are required.")
    rollout_options = {
        "context_frames": BLOCK_FRAMES,
        "prediction_frames": BLOCK_FRAMES,
        "rollout_horizon": args.rollout_horizon,
        "two_block_rollout": True,
        "three_block_rollout": False,
    }
    required_horizon = benchmark_required_horizon(rollout_options)
    available = []
    for split in ("val", "test"):
        dataset = build_benchmark_dataset(template, model_cfg, split, required_horizon, BLOCK_FRAMES)
        if source is not None:
            # Avoid training three arms before discovering an unusable held-out split.
            benchmark_split_metadata(
                *source, template["data"].get("data_dir", ""), dataset,
                allow_unverified=args.allow_unverified_splits, score_frames=score_windows(rollout_options),
            )
        available.append(len(dataset))
    num_samples = min(num_samples, *available)
    if num_samples < 2:
        raise ValueError("Both evaluation splits must contain at least two complete rollouts.")

    config = dict(template)
    config.pop("distillation", None)
    config.pop("post_training", None)
    config["data"] = dict(template["data"])
    config["data"].setdefault("loader_seed", int(train_config.get("seed", 42)))
    config["model"] = {**template["model"], "action_dropout": 0.0}
    config["train"] = {
        **train_config,
        "seed": int(train_config.get("seed", 42)),
        "max_steps": args.steps,
        "warmup_steps": min(int(train_config.get("warmup_steps", 100)), args.steps - 1),
        "val_every": args.steps,
        "save_every": args.steps,
        "log_every": 1,
        "df_sampler_match_prob": 1.0,
        "rollout_context_frames": 2 * BLOCK_FRAMES,
        "generated_history_prob": 0.0,
        "self_rollout_prob": 0.0,
    }
    for key in ("generated_history_prob_schedule", "generated_history_frames", "self_rollout_frames", "self_rollout_blocks"):
        config["train"].pop(key, None)
    guidance_scale = distilled_guidance_scale(source_config)
    config["benchmark"] = {
        **benchmark_config,
        "enabled": True,
        "every": args.steps,
        "num_samples": num_samples,
        **rollout_options,
        # All arms compare the final student on the new two-block protocol.
        "selection_weights": "model",
        "selection_metric": "auto",
        "sampling_steps": SAMPLING_STEPS,
        "guidance_mode": "conditional" if guidance_scale is None else "distilled",
        "guidance_scale": 1.0 if guidance_scale is None else guidance_scale,
        "counterfactual": not template["data"].get("data_dir") and model_cfg.spatial_size >= 2,
    }
    return config


def _run(script: Path, *arguments: str) -> float:
    start = perf_counter()
    subprocess.run([sys.executable, str(script), *arguments], check=True)
    return perf_counter() - start


def _scores(row: dict, horizons: tuple[int, ...], *, per_case: bool) -> dict:
    prefix = "" if per_case else "benchmark_"
    scores = {key: row[prefix + key] for key in ("latent_mse", "mismatched_action_mse", "action_gap")}
    for history in ("generated", "real"):
        for policy, endpoints in (("rollout", horizons), ("two_block", (2 * BLOCK_FRAMES,))):
            name = f"{policy}_{history}_mse"
            scores[name] = row[prefix + name]
            for h in endpoints:
                key = f"{name}_h{h}"
                scores[key] = row[f"{name}_by_frame"][h - 1] if per_case else row[prefix + key]
    scores.update({key[len(prefix):]: value for key, value in row.items() if key.startswith(prefix + "counterfactual_")})
    return scores


def _deltas(scores: dict, baseline: dict) -> dict:
    return {
        key: scores[key] - value if scores[key] is not None and value is not None else None
        for key, value in baseline.items()
    }


def _compare(args: argparse.Namespace) -> Path:
    source = args.checkpoint.resolve()
    output = args.output_dir.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".comparison-", dir=output.parent) as work:
        snapshot, digest = snapshot_checkpoint(source, Path(work))
        return _compare_snapshot(args, source, snapshot, digest, output)


def _compare_snapshot(args: argparse.Namespace, source: Path, snapshot: Path, digest: str, output: Path) -> Path:
    state = torch.load(snapshot, map_location="cpu", weights_only=True, mmap=True)
    config = state["config"]
    step = state["step"]
    if type(step) is not int or step < 1:
        raise ValueError("The source must be a trained checkpoint with a positive step.")
    if distilled_sampling_steps(config) != SAMPLING_STEPS:
        raise ValueError("The source checkpoint must have metadata for four-step Euler distillation.")
    if any(not isinstance(state.get(key), dict) or not state[key] for key in ("model", "ema")):
        raise ValueError("The source checkpoint must contain both model and EMA weights.")
    validate_distillation_resume(state, None)
    model_cfg = DiTConfig.from_mapping(config["model"])
    for weights in ("model", "ema"):
        validate_checkpoint_guidance(state, model_cfg, 1.0, "History comparison", weights_key=weights)
    # Check both policies before the more expensive scan of the full weight sets.
    for weights in ("model", "ema"):
        validate_weight_tensors(
            state[weights], context=f"History comparison {weights}", require_projection="action_branch_counts" in state,
        )
    base = _build_config(config, args, source=(snapshot, state))
    del state
    output.mkdir(parents=True, exist_ok=False)
    horizons = tuple(h for h in HORIZONS if h <= args.rollout_horizon)
    suite = {
        "schema_version": 1,
        "source_checkpoint": str(source),
        "source_step": step,
        "source_sha256": digest,
        "training_steps": args.steps,
        "training_seed": base["train"]["seed"],
        "loader_seed": base["data"]["loader_seed"],
        "reported_horizons": horizons,
        "results": {},
    }
    reference = None
    reference_path = output / ARMS[0] / "test.benchmark.json"
    for arm in ARMS:
        run_dir = output / arm
        run_dir.mkdir()
        train_config = {**base["train"], "output_dir": str(run_dir)}
        if arm == "ema_history":
            train_config.update(generated_history_prob=1.0, generated_history_frames=BLOCK_FRAMES)
        elif arm == "self_rollout":
            train_config.update(self_rollout_prob=1.0, self_rollout_frames=BLOCK_FRAMES)
        config_path = run_dir / "config.yaml"
        config_path.write_text(yaml.safe_dump({**base, "train": train_config}, sort_keys=False), encoding="utf-8")

        print(f"[Comparison] Training {arm}", flush=True)
        split_options = ("--allow-unverified-splits",) if args.allow_unverified_splits else ()
        training_seconds = _run(
            ROOT / "train.py", "--config", str(config_path), "--init-from", str(snapshot), *split_options,
        )
        checkpoint = run_dir / f"ckpt_{args.steps:06d}.pt"
        trained = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if trained["step"] != args.steps or trained["scheduler"]["last_epoch"] != args.steps:
            raise ValueError(f"The {arm} comparison did not complete every requested optimizer update.")
        if base["data"].get("data_dir"):
            fingerprint = trained["cache_provenance"]["split_sha256s"]["train/clips"]
            if suite.setdefault("training_clips_sha256", fingerprint) != fingerprint:
                raise ValueError(f"The training clips changed between {ARMS[0]} and {arm}.")
        trained_digest = weights_sha256(trained["model"])
        del trained
        report_path = run_dir / "test.benchmark.json"
        if reference is None:
            evaluation_options = ("--rollout-horizon", str(args.rollout_horizon))
        else:
            evaluation_options = ("--protocol-from", str(reference_path))
        evaluation_seconds = _run(
            ROOT / "scripts" / "eval_benchmark.py", "--checkpoint", str(checkpoint), "--split", "test", "--weights", "model",
            "--sampling-steps", str(SAMPLING_STEPS), "--output", str(report_path), *evaluation_options, *split_options,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["weights"] != "model" or report["weights_sha256"] != trained_digest:
            raise ValueError(f"The held-out report for {arm} did not score the trained model weights.")
        if reference is not None and report["runtime"] != reference["runtime"]:
            raise ValueError(f"The held-out runtime for {arm} differs from {ARMS[0]}.")
        metrics_path = run_dir / "metrics.jsonl"
        records = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
        step_times = [row["step_time_ms"] for row in records if row.get("step_time_ms") is not None]
        if len(step_times) != args.steps:
            raise ValueError(f"The training log for {arm} does not contain timings for all {args.steps} steps.")
        scores = _scores(report["metrics"], horizons, per_case=False)
        result = {
            "checkpoint": str(checkpoint.relative_to(output)),
            "weights_sha256": trained_digest,
            "config": str(config_path.relative_to(output)),
            "test_report": str(report_path.relative_to(output)),
            "training_metrics": str(metrics_path.relative_to(output)),
            "training_wall_seconds": training_seconds,
            "evaluation_wall_seconds": evaluation_seconds,
            "mean_training_step_ms": fmean(step_times),
            "metrics": scores,
        }
        if "training_split_verified" in report:
            result["training_split_verified"] = report["training_split_verified"]
        for key in ("sampler_aligned_clip_fraction", "generated_history_clip_fraction", "self_rollout_clip_fraction"):
            fractions = [row[key] for row in records if key in row]
            if fractions:
                result[f"mean_{key}"] = fmean(fractions)
        if reference is None:
            reference = report
            suite["test_protocol"] = report["protocol"]
        else:
            if report["protocol"] != reference["protocol"]:
                raise ValueError(f"The held-out protocol for {arm} differs from {ARMS[0]}.")
            baseline_scores = suite["results"][ARMS[0]]["metrics"]
            result["delta_vs_flow_matching"] = _deltas(scores, baseline_scores)
            paired_cases = []
            for trial, control in zip(report["cases"], reference["cases"], strict=True):
                pair = {key: trial[key] for key in ("case_id", "control_case_id", "noise_seed")}
                if any(control[key] != value for key, value in pair.items()):
                    raise ValueError(f"The held-out report for {arm} contains mismatched cases.")
                pair["delta_vs_flow_matching"] = _deltas(
                    _scores(trial, horizons, per_case=True), _scores(control, horizons, per_case=True),
                )
                paired_cases.append(pair)
            result["paired_cases"] = paired_cases
        suite["results"][arm] = result
    if "training_split_verified" in reference:
        suite["all_training_splits_verified"] = all(arm["training_split_verified"] for arm in suite["results"].values())
    summary_path = output / "summary.json"
    write_json(summary_path, suite)
    return summary_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Four-step Euler source checkpoint")
    parser.add_argument("--config", type=Path, help="Use this training template instead of the checkpoint configuration")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the three arms and summary")
    parser.add_argument("--steps", type=int, required=True, help="Training optimizer steps per arm")
    parser.add_argument("--num-samples", type=int, help="Maximum number of cases per evaluation split")
    parser.add_argument("--allow-unverified-splits", action="store_true",
                        help="Allow missing PushT training evidence and mark the comparison unverified")
    parser.add_argument("--rollout-horizon", type=int, default=64, help="Benchmark rollout length (default 64)")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.rollout_horizon < BLOCK_FRAMES:
        parser.error(f"Training steps must be positive and the rollout horizon must be at least {BLOCK_FRAMES}.")
    try:
        summary = _compare(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, UnpicklingError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f"Comparison saved to {summary}")


if __name__ == "__main__":
    main()
