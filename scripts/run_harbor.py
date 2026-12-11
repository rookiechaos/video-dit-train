"""Run an opt-in agent benchmark in Harbor's Docker environment."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASKS = ROOT / "agent_bench" / "tasks"
DEFAULT_JOBS = ROOT / "runs" / "harbor"
MODEL_AGENTS = ("codex", "claude-code")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate coding agents with Harbor and Docker.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--path", type=Path, help="Local task or dataset directory (default is agent_bench/tasks)")
    source.add_argument("--dataset", help="Harbor registry dataset, specified as name@version")
    parser.add_argument("--agent", choices=("oracle", "nop", *MODEL_AGENTS), default="oracle")
    parser.add_argument("--model", help="Model identifier for codex or claude-code")
    parser.add_argument("--n-concurrent", type=int, default=1, help="Maximum concurrent trials (default is 1)")
    parser.add_argument("--jobs-dir", type=Path, default=DEFAULT_JOBS, help="Results directory (default is runs/harbor)")
    parser.add_argument("--job-name", help="Name for the job's results directory")
    parser.add_argument("--dry-run", action="store_true", help="Ask Harbor to validate the job without running trials")
    parser.add_argument("--harbor", default="harbor", help="Path to the Harbor executable (default is harbor on PATH)")
    args = parser.parse_args(argv)

    if args.n_concurrent < 1:
        parser.error("--n-concurrent must be positive.")
    if args.agent in MODEL_AGENTS and not args.model:
        parser.error(f"--model is required with --agent {args.agent}.")
    if args.agent not in MODEL_AGENTS and args.model is not None:
        parser.error("--model requires --agent codex or --agent claude-code.")

    command = [os.path.expanduser(args.harbor), "run", "--env", "docker"]
    if args.dataset is not None:
        command.extend(["--dataset", args.dataset])
    else:
        task_path = (args.path or DEFAULT_TASKS).expanduser().resolve()
        if not task_path.is_dir():
            parser.error(f"Task directory does not exist at {task_path}.")
        command.extend(["--path", str(task_path)])
    command.extend([
        "--agent", args.agent, "--n-concurrent", str(args.n_concurrent),
        "--jobs-dir", str(args.jobs_dir.expanduser().resolve()),
    ])
    if args.model is not None:
        command.extend(["--model", args.model])
    if args.job_name is not None:
        command.extend(["--job-name", args.job_name])
    if args.dry_run:
        command.append("--dry-run")

    try:
        status = subprocess.run(command).returncode
    except FileNotFoundError:
        print("Harbor was not found. Install harbor==0.28.0 or specify its executable with --harbor.", file=sys.stderr)
        return 127
    except OSError as exc:
        print(f"Could not start Harbor ({exc}).", file=sys.stderr)
        return 126
    except KeyboardInterrupt:
        return 130
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    raise SystemExit(main())
