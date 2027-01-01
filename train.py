"""Command-line entry point for single-device, distributed and XLA training."""

import argparse
import contextlib
from pathlib import Path

from src.core.runtime import cleanup_runtime, setup_runtime
from src.distributed_inputs import rank_inputs, torchrun_workers
from src.objectives.flow_matching import compute_loss
from src.training.batch import infinite_batches
from src.training.launch import load_recipe as _load_recipe
from src.training.scheduler import build_warmup_cosine_scheduler
from src.training.state import TrainingOptionError, TrainingOptions
from src.training.trainer import Trainer

# Keep the helpers historically imported by scripts and notebooks.
__all__ = ["main", "build_warmup_cosine_scheduler", "compute_loss", "infinite_batches"]


def main(argv=None, *, tpu_worker: bool = False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    checkpoint_input = parser.add_mutually_exclusive_group()
    checkpoint_input.add_argument("--resume", type=str, help="Restore a training run including optimizer state")
    checkpoint_input.add_argument("--init-from", type=str, help="Warm-start model and EMA weights with a new optimizer")
    parser.add_argument("--microbatch", choices=("4x2", "8x1"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allow-unverified-splits", action="store_true",
                        help="Permit missing parent split evidence for exploratory training")
    parser.add_argument("--gradient-check", choices=("host", "device"))
    parser.add_argument("--profile-warmup-steps", type=int)
    parser.add_argument("--profile-steps", type=int)
    args = parser.parse_args(argv)
    with contextlib.ExitStack() as resources:
        workers = setup_runtime() if torchrun_workers() else None
        if workers is not None:
            resources.callback(cleanup_runtime, workers)
        with rank_inputs(workers, "training recipe") as inputs:
            cfg = _load_recipe(args, parser, tpu_worker=tpu_worker)
            t_cfg = cfg["train"]
            # Worker-local paths can differ. Compare the actual files during the following checks.
            inputs["recipe"] = {
                "model": cfg["model"], "cached": bool(cfg["data"].get("data_dir")), "benchmark": cfg.get("benchmark"),
                "data": {k: v for k, v in cfg["data"].items() if k != "data_dir"},
                "train": {k: v for k, v in t_cfg.items() if k != "output_dir"},
                "distillation": {k: v for k, v in (cfg.get("distillation") or {}).items() if k != "teacher_checkpoint"},
                "resume": bool(args.resume), "init_from": bool(args.init_from),
                "allow_unverified_splits": args.allow_unverified_splits,
            }
        rt = setup_runtime(
            prefer_fp16=t_cfg.get("prefer_fp16", False),
            dist_strategy=t_cfg.get("dist_strategy", "ddp"),
            seed=t_cfg.get("seed", 42),
            sequence_parallel=t_cfg.get("sequence_parallel", "none"),
            sequence_parallel_size=t_cfg.get("sequence_parallel_size", 1),
            ulysses_qkv_pack=t_cfg.get("ulysses_qkv_pack", "torch"),
            accelerator="tpu" if t_cfg.get("device") == "xla" else "auto",
            workers=workers,
        )
        if workers is None:
            resources.callback(cleanup_runtime, rt)
        _train(cfg, args, parser, rt)


def _train(cfg, args, parser, rt):
    try:
        options = TrainingOptions(
            resume=args.resume, init_from=args.init_from, allow_unverified_splits=args.allow_unverified_splits,
            profile_warmup_steps=args.profile_warmup_steps, profile_steps=args.profile_steps,
        )
        Trainer(cfg, rt, options=options).fit()
    except TrainingOptionError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
