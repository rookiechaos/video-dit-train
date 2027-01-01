"""Measure synchronized flow-matching updates with the regular training entry points."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import load_recipe_yaml, validate_training_recipe, validate_training_template
from src.core.serialization import write_json
from src.models.dit import DiTConfig


def build_plan(source, output, warmup, steps, processes="1", flex=False):
    if warmup < 1 or steps < 1:
        raise ValueError("Warmup and measured steps must both be positive.")
    # Do not mutate the caller's options when normalizing a legacy learning rate.
    source = deepcopy(source)
    validate_training_template(source)
    train = source["train"]
    if train.get("device", "auto") not in ("auto", "xla"):
        raise ValueError("Use train.device auto or xla.")
    xla = train.get("device") == "xla"
    if (xla and flex) or (not xla and processes != "1"):
        raise ValueError("Use --processes all/both only on XLA and --flex only on CUDA.")
    if (source.get("distillation") or {}).get("teacher_checkpoint"):
        raise ValueError("Supply a flow-matching config without an active teacher.")
    total = warmup + steps
    # Keep the objective and timing boundaries fixed across all variants.
    shared = {key: train[key] for key in (
        "lr", "weight_decay", "seed", "prefer_fp16", "df_ctx_aug_prob", "df_max_ctx_noise",
    ) if key in train}
    shared.update(device="xla" if xla else "auto", dist_strategy="xla" if xla else "none",
                  log_every=1, val_every=total, val_batches=1, save_every=total,
                  max_steps=total, warmup_steps=warmup, ema_update_every=1)
    # Different model constructors consume different amounts of randomness.
    data = dict(source["data"])
    data.setdefault("loader_seed", int(train.get("seed", 42)))
    base = dict(source["model"], spatial_attention="dense", quantization="none", vsa_backend="gather")
    plan = {}

    def add(name, model, batch, accumulation, workers="1"):
        settings = dict(shared, batch_size=batch, grad_accum=accumulation, output_dir=str(output / name))
        recipe = {"model": model, "train": settings, "data": data}
        validate_training_recipe(recipe)
        plan[name] = {"processes": workers, "config": recipe}

    if xla:
        # Both microbatch layouts must start the next epoch at the same update.
        data["epoch_clip_multiple"] = 8
        for workers in (("1", "all") if processes == "both" else (processes,)):
            for batch in (4, 8):
                add(f"xla_{workers}_{batch}x{8 // batch}", base, batch, 8 // batch, workers)
    else:
        batch, accumulation = train["batch_size"], train.get("grad_accum", 1)
        for mode in ("none", "w8a8", "w4a16"):
            add(f"dense_{mode}", dict(base, quantization=mode), batch, accumulation)
        sparse = dict(base, spatial_attention="vsa")
        if sparse.get("vsa_top_k") is None:
            sparse["vsa_top_k"] = 2
        cfg = DiTConfig.from_mapping(sparse)
        tile = cfg.vsa_tile_size
        if cfg.vsa_top_k >= (cfg.spatial_size // cfg.patch_size // tile) ** 2:
            raise ValueError("Sparse timings require vsa_top_k below the number of tiles.")
        if flex and (tile < 8 or tile & (tile - 1) or not 16 <= cfg.hidden_dim // cfg.num_heads <= 256):
            raise ValueError("Flex requires a power-of-two tile side >= 8 and a head dimension in [16, 256].")
        for backend in (("gather", "flex") if flex else ("gather",)):
            for mode in ("none", "w8a8"):
                add(f"{backend}_{mode}", dict(sparse, vsa_backend=backend, quantization=mode), batch, accumulation)
    return plan


def measure(job, run, records, checkpoint):
    config = job["config"]
    train = config["train"]
    total = train["max_steps"]
    replicas = run["data_replicas"]
    if (replicas != run["world_size"] or replicas < 1 or (job["processes"] == "1" and replicas != 1)
            or (train["device"] == "xla") != (run["device"] == "xla")
            or (config["model"]["vsa_backend"] == "flex" and run["device"] != "cuda")):
        raise ValueError("Unexpected training device or replica count.")
    if (checkpoint["run_id"] != run["run_id"] or checkpoint["step"] != total
            or checkpoint["scheduler"]["last_epoch"] != total):
        raise ValueError("Wrong checkpoint or skipped optimizer update.")
    cache = checkpoint.get("cache_provenance")
    identity = {}
    if config["data"].get("data_dir"):
        splits = cache.get("split_sha256s") if isinstance(cache, dict) else None
        if (not isinstance(splits, dict) or not {"train/clips", "val/clips"} <= splits.keys()
                or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in splits.values())):
            raise ValueError("Missing or invalid cache fingerprints for the timing run.")
        identity = {"cache_manifest_sha256": cache.get("current_manifest_sha256"), "split_sha256s": splits}
    elif cache is not None:
        raise ValueError("The synthetic timing run unexpectedly used cached data.")
    model = DiTConfig.from_mapping(config["model"])
    batch = train["batch_size"] * train["grad_accum"] * replicas
    tokens = batch * model.num_frames * (model.spatial_size // model.patch_size) ** 2
    if [row["step"] for row in records] != list(range(1, total + 1)):
        raise ValueError("Incomplete or out-of-order step log.")
    for row in records:
        if (row["data_tokens"] != tokens
                or any(row.get(key) is None or not math.isfinite(row[key])
                       for key in ("step_time_ms", "train_loss", "grad_norm"))
                or row["grad_norm"] < 0 or row["step_time_ms"] <= 0):
            raise ValueError(f"Invalid training measurement at step {row['step']}.")
    # The last training loss was computed before the final optimizer update.
    for key in ("val_loss", "val_ema_loss"):
        value = records[-1].get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Missing or nonfinite final {key}.")
    for key in ("model", "ema"):
        state = checkpoint.get(key)
        if not isinstance(state, dict) or not state or any(
            not torch.is_tensor(tensor) or not torch.isfinite(tensor).all() for tensor in state.values()
        ):
            raise ValueError(f"Missing or nonfinite final {key} weights.")
    times = [row["step_time_ms"] for row in records[train["warmup_steps"]:]]
    rate = 1000 / statistics.mean(times)
    return {
        **identity,
        "runtime": run, "global_batch": batch, "median_step_ms": statistics.median(times),
        "p95_step_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "data_tokens_per_sec": rate * tokens, "clips_per_sec": rate * batch,
        **({"peak_mem_mb": records[-1]["peak_mem_mb"]} if "peak_mem_mb" in records[-1] else {}),
    }


def compare(results):
    """Use a separate microbatch baseline for each TPU replica count."""
    # A scaling comparison also spans the single-device and multi-device baselines.
    baseline = next(iter(results.values()))
    for name, result in results.items():
        if any(result.get(key) != baseline.get(key) for key in ("cache_manifest_sha256", "split_sha256s")):
            raise ValueError(f"Cache fingerprints differ between timing variants at {name}.")
    for name, result in results.items():
        workers = name.split("_")[1] if name.startswith("xla_") else None
        reference = results[f"xla_{workers}_4x2" if workers else "dense_none"]
        if (result["global_batch"] != reference["global_batch"]
                or any(result["runtime"][key] != reference["runtime"][key] for key in ("device", "dtype", "data_replicas"))):
            raise ValueError("Inconsistent hardware or precision between variants.")
        result["throughput_ratio"] = result["data_tokens_per_sec"] / reference["data_tokens_per_sec"]
        replicas = result["runtime"]["data_replicas"]
        if workers == "all" and replicas > 1 and (single := results.get(name.replace("_all_", "_1_"))):
            if (result["runtime"]["dtype"] != single["runtime"]["dtype"]
                    or result["global_batch"] != replicas * single["global_batch"]):
                raise ValueError("Inconsistent per-device work or precision for scaling comparison.")
            result["scaling_efficiency"] = result["data_tokens_per_sec"] / (replicas * single["data_tokens_per_sec"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--processes", choices=["1", "all", "both"], default="1")
    parser.add_argument("--flex", action="store_true", help="Also measure NVIDIA CUDA FlexAttention.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    try:
        plan = build_plan(load_recipe_yaml(args.config.read_bytes()), output, args.warmup_steps,
                          args.steps, args.processes, args.flex)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        if args.flex and (torch.version.hip or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0)):
            parser.error("--flex requires NVIDIA CUDA sm_80 or newer.")
        output.mkdir(parents=True, exist_ok=False)
        results = {}
        for name, job in plan.items():
            config = job["config"]
            config_path = output / f"{name}.yaml"
            config_path.write_text(yaml.safe_dump(config))
            cmd = [sys.executable, str(ROOT / "train.py")]
            if config["train"]["device"] == "xla":
                cmd = [sys.executable, str(ROOT / "scripts/train_tpu.py"), "--processes", job["processes"]]
            print(f"Running {name}", flush=True)
            subprocess.run([*cmd, "--config", str(config_path)], check=True)
            folder = output / name
            run = json.loads((folder / "training_run.json").read_text())
            rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
            checkpoint = folder / f"ckpt_{args.warmup_steps + args.steps:06d}.pt"
            results[name] = measure(job, run, rows, torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True))
        compare(results)
        summary = {"warmup_steps": args.warmup_steps, "measured_steps": args.steps, "results": results}
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2))
    except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
