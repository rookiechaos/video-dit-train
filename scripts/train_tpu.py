import argparse
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.config import load_recipe_yaml, validate_training_recipe
from src.core.runtime import launch_tpu


def _train_worker(_index: int, train_args: tuple[str, ...]) -> None:
    from train import main as train_main

    train_main(train_args, tpu_worker=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Video DiT on a Cloud TPU VM with PyTorch/XLA")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--allow-unverified-splits", action="store_true",
                        help="Permit missing parent split evidence for exploratory training")
    parser.add_argument(
        "--output-dir", type=Path, help="Write checkpoints and reports to this run directory",
    )
    parser.add_argument(
        "--processes", choices=("1", "all"), default="1",
        help="Use one device for a smoke run or all devices visible to the TPU VM",
    )
    parser.add_argument(
        "--microbatch", choices=("4x2", "8x1"),
        help="Override the per-device batch size and gradient accumulation steps",
    )
    parser.add_argument(
        "--gradient-check", choices=("host", "device"),
        help="Choose where to check whether gradients are finite",
    )
    parser.add_argument(
        "--profile-warmup-steps", type=int, metavar="N",
        help="Skip N optimizer steps before profiling (default: 10 when profiling is enabled)",
    )
    parser.add_argument(
        "--profile-steps", type=int, metavar="N",
        help="Measure training performance for N optimizer steps",
    )
    args = parser.parse_args(argv)
    if args.profile_warmup_steps is not None and args.profile_steps is None:
        parser.error("--profile-warmup-steps requires --profile-steps.")
    if args.profile_warmup_steps is not None and args.profile_warmup_steps < 0:
        parser.error("--profile-warmup-steps must be non-negative.")
    if args.profile_steps is not None and args.profile_steps < 1:
        parser.error("--profile-steps must be positive.")

    config_path = args.config.resolve()
    try:
        config = load_recipe_yaml(config_path.read_bytes())
        if args.resume is not None:
            config.pop("post_training", None)
        validate_training_recipe(config, output_override=args.output_dir is not None)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    train_config = config.get("train") if isinstance(config, dict) else None
    if not isinstance(train_config, dict) or train_config.get("device") != "xla":
        parser.error("The config must set train.device: xla.")

    train_args = ["--config", str(config_path)]
    if args.allow_unverified_splits:
        train_args.append("--allow-unverified-splits")
    if args.resume is not None:
        resume = args.resume.resolve()
        if not resume.is_file():
            parser.error(f"Checkpoint does not exist: {resume}")
        train_args.extend(["--resume", str(resume)])
    for flag, value in (
        ("--output-dir", args.output_dir.resolve() if args.output_dir is not None else None),
        ("--microbatch", args.microbatch),
        ("--gradient-check", args.gradient_check),
        ("--profile-warmup-steps", args.profile_warmup_steps),
        ("--profile-steps", args.profile_steps),
    ):
        if value is not None:
            train_args.extend([flag, str(value)])

    try:
        launch_tpu(_train_worker, (tuple(train_args),), args.processes)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
