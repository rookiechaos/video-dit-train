"""Resolve CLI-only overrides before any model or data is constructed."""

import argparse
from pathlib import Path

from src.core.config import load_recipe_yaml, validate_training_recipe
from src.history_training import generated_history_enabled


def load_recipe(args: argparse.Namespace, parser: argparse.ArgumentParser, *, tpu_worker: bool) -> dict:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = load_recipe_yaml(f)

    if "post_training" in cfg and not (args.init_from or args.resume):
        parser.error("post_training is checkpoint metadata. Remove it or load weights with --init-from or --resume.")
    # A recipe copied from another run cannot establish the loaded weights' sampler.
    cfg.pop("post_training", None)
    validate_training_recipe(cfg, output_override=args.output_dir is not None)
    t_cfg = cfg["train"]
    seed = t_cfg.get("seed", 42)
    device = t_cfg.get("device", "auto")
    gradient_check = args.gradient_check or t_cfg.get("xla_gradient_check", "host")
    if device != "xla" and (any(value is not None for value in (
        args.microbatch, args.gradient_check, args.profile_warmup_steps, args.profile_steps,
    )) or gradient_check == "device"):
        parser.error("Microbatch presets, gradient-check options, and XLA profiling require a TPU config.")
    if args.profile_warmup_steps is not None and (args.profile_steps is None or args.profile_warmup_steps < 0):
        parser.error("--profile-warmup-steps must be non-negative and requires --profile-steps.")
    if args.profile_steps is not None and args.profile_steps < 1:
        parser.error("--profile-steps must be positive.")
    if device == "xla":
        if not tpu_worker:
            parser.error("Start TPU training with scripts/train_tpu.py.")
        if generated_history_enabled(t_cfg):
            parser.error("TPU training does not support EMA generated history.")
        t_cfg["xla_gradient_check"] = gradient_check
    if args.microbatch is not None:
        t_cfg.setdefault("val_batch_size", t_cfg["batch_size"])
        t_cfg["batch_size"], t_cfg["grad_accum"] = map(int, args.microbatch.split("x"))
        # Use the same per-update clip stream as the TPU timing matrix.
        cfg["data"].setdefault("loader_seed", seed)
        cfg["data"]["epoch_clip_multiple"] = t_cfg["batch_size"] * t_cfg["grad_accum"]
        if args.output_dir is None:
            output_dir = Path(t_cfg["output_dir"])
            t_cfg["output_dir"] = str(output_dir.with_name(f"{output_dir.name}_{args.microbatch}"))
    if args.output_dir is not None:
        t_cfg["output_dir"] = str(args.output_dir)
    return cfg
