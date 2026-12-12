import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmark_results import write_json
from src.research.paired_physics import SUITES, baseline_predictions, generate_manifest, score_cf_world, score_chronos


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and score paired physical and hidden-state trajectories")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="Generate deterministic analytic ground-truth trajectories")
    generate.add_argument("--suite", choices=SUITES, required=True)
    generate.add_argument("--cases-per-scenario", type=int, default=2)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--frames", type=int, default=24, help="Frame count for CF-WorldBench tracks")
    generate.add_argument("--lags", type=float, nargs="+", default=(4.0, 8.0, 16.0), help="Chronos occlusion durations in seconds")
    generate.add_argument("--output", type=Path, required=True)

    baseline = commands.add_parser("baseline", help="Write oracle or static predictions in the tracker format")
    baseline.add_argument("--manifest", type=Path, required=True)
    baseline.add_argument("--method", choices=("oracle", "static"), required=True)
    baseline.add_argument("--output", type=Path, required=True)

    score = commands.add_parser("score", help="Score predictions from baselines or an external trajectory tracker")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--alpha", type=float, default=1.0, help="CF-WorldBench effect magnitude penalty")
    score.add_argument("--beta", type=float, default=1.0, help="CF-WorldBench nuisance trajectory penalty")
    score.add_argument("--epsilon", type=float, help="Minimum meaningful effect or change in state units")
    score.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    try:
        if args.command == "generate":
            result = generate_manifest(
                args.suite, cases_per_scenario=args.cases_per_scenario, seed=args.seed, frames=args.frames, lags=args.lags,
            )
        else:
            inputs = {args.manifest.resolve()}
            if args.command == "score":
                inputs.add(args.predictions.resolve())
            if args.output.resolve() in inputs:
                raise ValueError("Choose an output path distinct from the input files.")
            manifest_bytes = args.manifest.read_bytes()
            manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
            manifest = json.loads(manifest_bytes)
            if args.command == "baseline":
                result = baseline_predictions(manifest, args.method)
            else:
                predictions_bytes = args.predictions.read_bytes()
                predictions = json.loads(predictions_bytes)
                if isinstance(predictions, dict) and predictions.get("manifest_sha256", manifest_digest) != manifest_digest:
                    raise ValueError("Prediction manifest_sha256 differs from the supplied manifest.")
                epsilon = {"epsilon": args.epsilon} if args.epsilon is not None else {}
                if isinstance(manifest, dict) and manifest.get("suite") == "cf-world":
                    result = score_cf_world(manifest, predictions, alpha=args.alpha, beta=args.beta, **epsilon)
                else:
                    result = score_chronos(manifest, predictions, **epsilon)
                result["predictions_sha256"] = hashlib.sha256(predictions_bytes).hexdigest()
            result["manifest_sha256"] = manifest_digest
        write_json(args.output, result)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    if "metrics" in result:
        print(json.dumps(result["metrics"], indent=2, allow_nan=False))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
