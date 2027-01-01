"""Train a Video VAE and an unconditional latent DiT from local clips."""

import argparse
from dataclasses import asdict
from importlib import import_module
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import yaml

from src.checkpoint import training_run_id
from src.core.config import load_recipe_yaml, validate_training_options
from src.core.hashing import file_sha256, weights_sha256
from src.core.runtime import RuntimeContext, cleanup_runtime, setup_runtime
from src.core.serialization import write_text_atomic
from src.data import CachedVideoActionDataset, build_dataloader
from src.evaluation.validation import check_validation_protocol, training_validation_protocol
from src.data.local_video import build_manifest, write_video
from src.models.dit import DiTConfig
from src.training_probes import training_probes
from src.training_resume import check_exact_identity, exact_schedule_steps, exact_training_identity, same_training_recipe
from src.vae_training import best_vae_path, fit_vae, load_vae, validate_vae_settings
from src.data.video_cache import (
    ClipSettings, RGBClips, encode_clips, latent_frame_count, prepare_rgb, read_latent_manifest,
)
from train import main as train_dit


_LOCAL_TRAINING = {
    "dist_strategy": "none", "resume_mode": "exact", "df_ctx_aug_prob": 0.0,
    "df_sampler_match_prob": 0.0, "shared_clip_time": True,
}


def _recipe(path: Path) -> tuple[dict, ClipSettings, DiTConfig]:
    cfg = load_recipe_yaml(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg) != {"video", "vae", "dit", "train"}:
        raise ValueError("Expected video, vae, dit and train sections.")
    video = ClipSettings(**cfg["video"])
    if (type(video.seed) is not int or any(type(r) not in (int, float) or not 0 < r < 1
            for r in (video.val_ratio, video.test_ratio)) or video.val_ratio + video.test_ratio >= 1):
        raise ValueError("Use an integer video seed and positive split ratios totaling less than one.")
    vae = validate_vae_settings(cfg["vae"])
    options = cfg["dit"]
    dimensions = {"hidden_dim", "depth", "num_heads", "patch_size"}
    if not isinstance(options, dict) or set(options) - {"output_spatial_conv"} != dimensions | {"mlp_ratio"}:
        raise ValueError("Expected hidden_dim, depth, num_heads, patch_size and mlp_ratio in dit. "
                         "The optional output_spatial_conv flag enables spatial refinement.")
    if any(type(options[key]) is not int or options[key] < 1 for key in dimensions):
        raise ValueError("DiT dimensions must be positive integers.")
    if (type(options["mlp_ratio"]) not in (int, float)
            or not math.isfinite(options["mlp_ratio"]) or options["mlp_ratio"] <= 0):
        raise ValueError("dit.mlp_ratio must be positive and finite.")
    latent_size = video.size // vae["spatial_compression"]
    if options["hidden_dim"] % options["num_heads"] or latent_size % options["patch_size"]:
        raise ValueError("DiT width must be divisible by num_heads and latent size by patch_size.")
    model = DiTConfig(
        **options, in_channels=vae["latent_channels"], spatial_size=latent_size,
        num_frames=video.frames // vae["temporal_compression"], action_dim=1, action_dropout=1.0,
    )
    train = cfg["train"]
    validate_training_options(train)
    if "output_dir" in train or any(train.get(k, v) != v for k, v in _LOCAL_TRAINING.items()):
        raise ValueError("Local video training fixes the output via --run-dir and requires single-device exact full clips.")
    for key in ("batch_size", "max_steps", "grad_accum", "log_every", "save_every", "val_every"):
        if type(train[key]) is not int or train[key] < 1:
            raise ValueError(f"train.{key} must be a positive integer.")
    limit = train.setdefault("val_batches", None)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("train.val_batches must be a positive integer or null for the full split.")
    if not math.isfinite(train["lr"]) or train["lr"] <= 0:
        raise ValueError("train.lr must be positive and finite.")
    return cfg, video, model


def _latest(directory: Path) -> Path | None:
    paths = [p for p in directory.glob("ckpt_*.pt") if p.stem[5:].isdigit()]
    return max(paths, key=lambda p: int(p.stem[5:]), default=None)


def _bound_cache(run: Path) -> dict | None:
    """A DiT checkpoint or pre-checkpoint recipe still binds the VAE after cache eviction."""
    parent = _latest(run / "dit")
    recipe = run / "dit.yaml"
    if parent is not None:
        data = torch.load(parent, map_location="cpu", weights_only=True, mmap=True)["config"]["data"]
    elif recipe.exists():
        data = load_recipe_yaml(recipe.read_bytes())["data"]
    else:
        return None
    if not isinstance(data, dict) or not data.get("latent_sha256") or not isinstance(data.get("video_vae"), dict):
        raise ValueError("Cannot verify the original DiT latent cache. Restore the matching run or use a new one.")
    return data


def _verify_vae_export(
    directory: Path, state: dict, expected: dict, source_sha: str, decay: float | None,
) -> str:
    """Bind a raw or EMA best export to the authoritative final training checkpoint."""
    if validate_vae_settings(state["settings"]) != expected:
        raise ValueError("VAE settings changed. Use the matching recipe or prepare a new run.")
    latest = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True, mmap=True)
    # Legacy runs omitted the protocol everywhere. A partial migration or a stale
    # export must fail even if the winner and its numerical score did not change.
    records = [state, latest, latest["best"]]
    averages = latest.get("ema", {})
    if not isinstance(averages, dict):
        raise ValueError("Invalid VAE EMA checkpoint history.")
    for pair in averages.values():
        records.extend((pair["latest"], pair["best"]))
    if any("validation" in record for record in records):
        protocol = latest.get("validation")
        if (not isinstance(protocol, dict) or not protocol
                or any(record.get("validation") != protocol for record in records)):
            raise ValueError("Inconsistent VAE validation protocol. Restore the matching checkpoint and export.")
    if decay is None:
        best = latest["best"]
    else:
        key = f"ema_{decay}"
        if key not in latest.get("ema", {}):
            raise ValueError("The latest VAE checkpoint is missing the selected EMA.")
        track = latest["ema"][key]
        best = track["best"]
        current = track["latest"]
        start = current["ema_start_step"]
        if (current["step"] != latest["step"] or current["ema_decay"] != decay
                or current["source_sha256"] != source_sha or validate_vae_settings(current["settings"]) != expected
                or best["score"] > current["score"]
                or type(start) is not int or not 0 <= start < state["step"]
                or state.get("ema_start_step") != start or best.get("ema_start_step") != start):
            raise ValueError("Inconsistent VAE EMA history. Restore the matching export with vae --resume.")
    digest = weights_sha256(state["model"])
    if (latest["step"] != expected["max_steps"] or latest["source_sha256"] != source_sha
            or latest["best"]["step"] > latest["step"] or latest["best"]["score"] > latest["score"]
            or validate_vae_settings(latest["settings"]) != expected
            or validate_vae_settings(best["settings"]) != expected
            or state.get("ema_decay") != decay or best.get("ema_decay") != decay
            or best["source_sha256"] != source_sha or best["score"] != state["score"]
            or best["step"] != state["step"] or weights_sha256(best["model"]) != digest):
        raise ValueError("Finish VAE training and restore its matching best checkpoint with vae --resume.")
    return digest


def _fit_dit(run: Path, model: DiTConfig, settings: dict, manifest: dict, resume: bool, rt: RuntimeContext) -> Path:
    output = run / "dit"
    model_settings = asdict(model)
    if not model.output_spatial_conv:
        # Exact resumes compare the serialized recipe, including runs predating this flag.
        model_settings.pop("output_spatial_conv")
    recipe = {
        "model": model_settings,
        "data": {
            "data_dir": str(run / "latents"), "num_workers": 0, "sampler": "episode_balanced",
            "video_vae": manifest["video_vae"], "latent_sha256": manifest["latent_sha256"],
        },
        "train": {**settings, "output_dir": str(output), **_LOCAL_TRAINING},
        "benchmark": {"enabled": False},
    }
    path = run / "dit.yaml"
    args = ["--config", str(path)]
    parent = _latest(output)
    if parent is not None:
        if not resume:
            raise ValueError("The DiT already has checkpoints. Use --resume or a new run directory.")
        state = torch.load(parent, map_location="cpu", weights_only=True, mmap=True)
        old = state["config"]
        if not same_training_recipe(old, recipe) or state["step"] > settings["max_steps"]:
            raise ValueError("DiT resume requires the original VAE, latents and recipe.")
        finished = state["step"] == settings["max_steps"]
        training_run_id(output, in_place=True, source_id=state.get("run_id"))
        probes = training_probes(settings, required=bool(state.get("workbench_sha256")))
        if finished or probes is not None:
            # These paths can return or repair an artifact before train.py checks the identity.
            exact_schedule_steps(state, settings["max_steps"])
            train_data = CachedVideoActionDataset(recipe["data"]["data_dir"], "train", 0, model)
            val_loader, _ = build_dataloader(recipe, model, rt, split="val", exact_resume=True)
            datasets = (train_data, val_loader.dataset)
            check_exact_identity(state["exact_training"], exact_training_identity(rt, datasets, None))
            if "validation" in state:
                protocol = training_validation_protocol(val_loader, recipe["train"], unconditional=True)
                check_validation_protocol(state["validation"], protocol)
        if probes is not None:
            probes.resume_report(parent, state, run / "latents", finished=finished)
        if finished:
            return parent
        args.extend(("--resume", str(parent)))
        del state
    elif resume and output.is_dir() and any(output.iterdir()):
        # A pre-checkpoint interruption leaves only logs. Keep them and restart the DiT.
        if (output.is_symlink() or not path.is_file() or not same_training_recipe(load_recipe_yaml(path.read_text()), recipe)
                or any(not p.is_file() or p.name not in {"metrics.jsonl", "training_run.json"} for p in output.iterdir())):
            raise ValueError("Cannot resume an unrecognized DiT directory without a checkpoint.")
        archive = run / f"interrupted_dit_{uuid4().hex}"
        output.rename(archive)
        print(f"[Resume] Preserved pre-checkpoint logs at {archive}. Restarting DiT training.")
    write_text_atomic(path, yaml.safe_dump(recipe, sort_keys=False))
    train_dit(args)
    return output / f"ckpt_{settings['max_steps']:06d}.pt"


def _train(args, run: Path, rt: RuntimeContext, recipe: tuple[dict, ClipSettings, DiTConfig]) -> Path | None:
    cfg, video, model = recipe
    device = rt.device
    if args.stage in ("all", "dit"):
        training_probes(cfg["train"])
    if args.vae_ema is not None and args.vae_ema not in cfg["vae"].get("ema_decays", ()):
        raise ValueError("Choose a --vae-ema decay listed in vae.ema_decays.")
    rgb, vae_dir, latents = run / "rgb", run / "vae", run / "latents"
    if args.stage in ("prepare", "all"):
        if not (args.resume and rgb.exists()):
            if args.videos is None:
                raise ValueError("Specify --videos with the directory of MP4 or MOV source videos.")
            if run.exists() and any(run.iterdir()):
                raise ValueError("Choose a new or empty run directory.")
            prepare_rgb(args.videos, rgb, video)
        if args.stage == "prepare":
            return None

    source = rgb / "manifest.json"
    raw = json.loads(source.read_bytes())
    if raw["settings"] != asdict(video):
        raise ValueError("Video settings changed. Prepare a new run.")
    if args.resume and args.videos is not None:
        files = build_manifest(args.videos, seed=video.seed, val_ratio=video.val_ratio, test_ratio=video.test_ratio)
        for split, entries in files["splits"].items():
            expected = [{k: v for k, v in record.items() if k != "clips"} for record in raw["splits"][split]]
            if entries != expected:
                raise ValueError("The input video collection changed. Prepare a new run.")
    source_sha = file_sha256(source)
    vae_path = best_vae_path(run, args.vae_ema)
    has_latents = latents.exists()
    bound = None if has_latents else _bound_cache(run)
    if args.stage in ("all", "vae"):
        if has_latents or bound is not None:
            if args.stage == "vae" or not args.resume:
                raise ValueError("The latent cache or DiT already fixes the VAE. Choose a new run to retrain it.")
        else:
            if args.stage == "all" and len(RGBClips(rgb, "train", raw)) < cfg["train"]["batch_size"]:
                raise ValueError("Too few training clips. Reduce train.batch_size.")
            fit_vae(
                RGBClips(rgb, "train", raw), RGBClips(rgb, "val", raw), settings=cfg["vae"],
                directory=vae_dir, source_sha256=source_sha, device=device,
                resume=args.resume and (vae_dir / "latest.pt").exists(),
            )
    vae, state = load_vae(vae_path, device=device, source_sha256=source_sha)
    expected = validate_vae_settings(cfg["vae"])
    vae_sha = _verify_vae_export(vae_dir, state, expected, source_sha, args.vae_ema)
    if bound is not None:
        metadata = bound["video_vae"]
        if (metadata["vae_sha256"] != vae_sha or metadata["source_sha256"] != source_sha
                or metadata.get("ema_decay") != args.vae_ema):
            raise ValueError("Rebuilding the latent cache requires the DiT's original VAE, EMA and RGB source.")
    if args.stage in ("all", "vae"):
        preview = vae_path.parent / f"reconstruction_{state['step']:06d}.mp4"
        if not preview.exists():
            with torch.inference_mode():
                x = RGBClips(rgb, "val", raw)[0].float().div(127.5).sub(1)
                decoded = vae(x[None].to(device), sample=False)[0][0].cpu()
                write_video(preview, torch.cat((x, decoded), dim=-1), fps=video.fps)
            print(f"[VAE] Validation original and reconstruction -> {preview}")
        if args.stage == "vae":
            return None
    if args.stage in ("all", "encode") and not (args.resume and has_latents):
        manifest = encode_clips(
            rgb, latents, vae, vae_sha256=vae_sha, source_sha256=source_sha,
            batch_size=cfg["vae"]["batch_size"], device=device, ema_decay=args.vae_ema,
            expected_cache=bound,
        )
    else:
        manifest = read_latent_manifest(latents)
    metadata = manifest["video_vae"]
    if (metadata["vae_sha256"] != vae_sha or metadata["source_sha256"] != source_sha
            or metadata.get("ema_decay") != args.vae_ema
            or metadata.get("spatial_compression", 8) != vae.spatial_compression
            or latent_frame_count(metadata) != model.num_frames
            or metadata["fps"] != video.fps or metadata["frames"] != video.frames or metadata["size"] != video.size
            or metadata["latent_channels"] != model.in_channels):
        raise ValueError("Latents belong to a different VAE or source dataset.")
    if args.stage == "encode":
        return None
    del vae, state
    return _fit_dit(run, model, cfg["train"], manifest, args.resume, rt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ["all", "prepare", "vae", "encode", "dit"]
    # The standalone trainer does not depend on any post-training exporters.
    exporter = None
    if find_spec("src.inference.video_generation"):
        exporter = import_module("src.inference.video_generation")
        exporter.add_arguments(parser)
        stages.append("sample")
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--videos", type=Path, help="Local directory of MP4 and MOV files for preparation")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/local_video"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local_video.yaml")
    parser.add_argument("--resume", action="store_true", help="Continue from the latest completed stage or checkpoint")
    parser.add_argument("--vae-ema", type=float, metavar="DECAY",
                        help="Use the best VAE from this EMA track for preview, encoding and DiT training")
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This launcher uses one local device. Run it directly with Python.")
    if exporter is not None:
        exporter.validate_arguments(parser, args)
    if args.videos is not None:
        if args.stage not in ("prepare", "all"):
            parser.error("--videos is only used by prepare and all.")
        if run.is_relative_to(args.videos.resolve()):
            parser.error("Place --run-dir outside the source videos directory.")
    if args.vae_ema is not None and (args.stage == "prepare" or not 0 < args.vae_ema < 1):
        parser.error("Use --vae-ema with a decay strictly between 0 and 1 after preparation or with all.")
    if args.resume and args.stage in ("prepare", "sample"):
        parser.error("Resume all, vae, encode or dit.")
    rt = None
    try:
        recipe = _recipe(args.config) if args.stage != "sample" else None
        rt = setup_runtime(dist_strategy="none", prefer_fp16=recipe[0]["train"].get("prefer_fp16", False) if recipe else False)
        checkpoint = None
        if args.stage != "sample":
            checkpoint = _train(args, run, rt, recipe)
        if exporter is not None and args.stage in ("all", "sample"):
            exporter.export_sample(args, run, rt, checkpoint or _latest(run / "dit"), write_video)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, EOFError, UnpicklingError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    finally:
        if rt is not None:
            cleanup_runtime(rt)


if __name__ == "__main__":
    main()
