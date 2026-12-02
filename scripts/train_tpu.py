import argparse
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runtime import launch_tpu


def _train_worker(_index: int, train_args: tuple[str, ...]) -> None:
    from train import main as train_main

    train_main(train_args, tpu_worker=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Video DiT on a Cloud TPU VM with PyTorch/XLA")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--processes", choices=("1", "all"), default="1",
        help="Use one device for a smoke run or all devices visible to the TPU VM",
    )
    args = parser.parse_args(argv)

    config_path = args.config.resolve()
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    train_config = config.get("train") if isinstance(config, dict) else None
    if not isinstance(train_config, dict) or train_config.get("device") != "xla":
        parser.error("The config must set train.device: xla.")

    train_args = ["--config", str(config_path)]
    if args.resume is not None:
        resume = args.resume.resolve()
        if not resume.is_file():
            parser.error(f"Checkpoint does not exist: {resume}")
        train_args.extend(["--resume", str(resume)])

    try:
        launch_tpu(_train_worker, (tuple(train_args),), args.processes)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
