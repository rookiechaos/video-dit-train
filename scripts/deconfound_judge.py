import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmark_results import write_json
from src.research.deconfound_judge import calibrate_leaderboard, style_stress_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-fit a video judge leaderboard from scored JSONL rows")
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip", type=float, default=0.025)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--human-scores", type=Path, help="Optional JSON object mapping model names to human scores")
    parser.add_argument("--style-baseline", help="Baseline variant name for paired style stress testing")
    args = parser.parse_args()
    try:
        sources = (args.scores, args.human_scores)
        if any(source is not None and args.output.resolve() == source.resolve() for source in sources):
            raise ValueError("Choose an output different from the score files.")
        rows = [json.loads(line) for line in args.scores.read_text(encoding="utf-8").splitlines() if line.strip()]
        human = json.loads(args.human_scores.read_text(encoding="utf-8")) if args.human_scores else None
        settings = dict(folds=args.folds, seed=args.seed, clip=args.clip, ridge=args.ridge, human_scores=human)
        result = (style_stress_test(rows, args.style_baseline, **settings) if args.style_baseline
                  else calibrate_leaderboard(rows, **settings))
        write_json(args.output, result)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
