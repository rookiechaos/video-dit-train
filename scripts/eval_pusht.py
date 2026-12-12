import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.benchmark import (
    BENCHMARK_WEIGHTS,
    QualityBenchmark,
    _case_noise,
    _frame_mse,
    benchmark_primary_metric,
    benchmark_required_horizon,
    benchmark_selection_weights,
    build_quality_benchmark,
    resolve_benchmark_selection,
)
from src.benchmark_results import write_json
from src.data import CachedEpisodeDataset
from src.model import CausalVideoDiT, DiTConfig
from src.pusht_provenance import load_cache_item, verify_training_split
from src.runtime import cleanup_runtime, setup_runtime
from src.sampling import forecast_latents, rollout_latents


VIDEO_PANELS = ("reference", "forecast", "last_frame")


def _validate_complete_episode(path: Path, episode: dict) -> None:
    item = load_cache_item(path)
    episode_id = item.get("episode_index")
    if type(episode_id) is not int or episode_id != episode["episode_index"]:
        raise ValueError(f"Held-out episode {path} has an episode_index that differs from the manifest.")
    latent, actions, indices = item.get("latent"), item.get("action"), item.get("frame_index")
    frames = episode["frames"]
    first = episode["first_frame_index"]
    last = episode["last_frame_index"]
    if (
        not isinstance(latent, torch.Tensor) or latent.ndim != 4 or latent.shape[1] != frames
        or not isinstance(actions, torch.Tensor) or actions.ndim != 2 or actions.shape[0] != frames
        or not isinstance(indices, torch.Tensor) or indices.shape != (frames,) or indices.dtype != torch.long
        or indices[0].item() != first or indices[-1].item() != last
        or not torch.all(indices[1:] - indices[:-1] == 1)
    ):
        raise ValueError(f"Held-out episode {path} does not contain the complete frame range in the manifest.")


def _validate_cache_splits(data_dir: Path, manifest: dict) -> set[int]:
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported cache manifest version.")
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("The cache manifest must record train, val, and test episode membership.")
    episodes = {}
    seen = set()
    for split in ("train", "val", "test"):
        record = splits.get(split)
        if not isinstance(record, dict):
            raise ValueError(f"The cache manifest must record the {split} split.")
        entries = record.get("episodes")
        count = record.get("episode_count")
        if not isinstance(entries, list) or not entries or type(count) is not int or count != len(entries):
            raise ValueError(f"Invalid episode membership count in the manifest's {split} split.")
        episodes[split] = {}
        for episode in entries:
            episode_id = episode.get("episode_index") if isinstance(episode, dict) else None
            if type(episode_id) is not int or episode_id < 0:
                raise ValueError(f"Invalid episode_index in the manifest's {split} split.")
            if episode_id in seen:
                raise ValueError(f"Episode {episode_id} appears more than once across the cache manifest splits.")
            seen.add(episode_id)
            episodes[split][episode_id] = episode

    for split in ("val", "test"):
        directory = data_dir / "episodes" / split
        names = {path.name for path in directory.glob("episode_*.pt") if path.is_file()}
        expected = {f"episode_{episode_id:06d}.pt": episode for episode_id, episode in episodes[split].items()}
        if names != expected.keys():
            raise ValueError(f"Held-out {split} episode files do not match the cache manifest.")
        for name, episode in sorted(expected.items()):
            frames, first, last = (episode.get(key) for key in ("frames", "first_frame_index", "last_frame_index"))
            if (any(type(value) is not int for value in (frames, first, last))
                    or frames < 1 or last != first + frames - 1):
                raise ValueError(f"Invalid frame range for {split} episode {name} in the cache manifest.")
            _validate_complete_episode(directory / name, episode)

    # An evaluation-only cache may omit sliding clips. Check their provenance when present.
    for split in episodes:
        for path in sorted((data_dir / split).glob("clip_*.pt")):
            if not path.is_file():
                continue
            episode_id = load_cache_item(path).get("episode_index")
            if type(episode_id) is not int or episode_id not in episodes[split]:
                raise ValueError(f"Cached {split} clip {path} belongs to an episode outside its manifest split.")
    return set(episodes["val"]) | set(episodes["test"])


def _run_benchmark(
    checkpoint: Path,
    data_dir: Path,
    output: Path,
    *,
    split: str,
    weights: str,
    protocol_from: Path | None = None,
    test_settings_from: Path | None = None,
    rollout_horizon: int | None = None,
) -> dict:
    command = [
        sys.executable, str(Path(__file__).with_name("eval_benchmark.py")),
        "--checkpoint", str(checkpoint), "--data-dir", str(data_dir), "--split", split,
        "--weights", weights, "--sequence-parallel", "none", "--output", str(output),
    ]
    if protocol_from is not None:
        command.extend(("--protocol-from", str(protocol_from)))
    if test_settings_from is not None:
        command.extend(("--test-settings-from", str(test_settings_from)))
    if rollout_horizon is not None:
        command.extend(("--rollout-horizon", str(rollout_horizon)))
    subprocess.run(command, check=True)
    return json.loads(output.read_text(encoding="utf-8"))


def _score(report: dict, metric: str) -> float:
    score = report["metrics"].get(metric)
    if score is None or not math.isfinite(score):
        raise ValueError(f"{report['checkpoint']} needs a finite {metric} on {report['split']}.")
    return score


def _add_persistence_metrics(report: dict, benchmark: QualityBenchmark) -> None:
    frame_errors = []
    context_frames = benchmark.context_frames
    for case, index in zip(report["cases"], benchmark.clip_indices, strict=True):
        if case["case_id"] != benchmark.dataset.case_id(index):
            raise ValueError("Test report and cache cases are out of order.")
        latent = benchmark.dataset[index]["latent"].unsqueeze(0)
        target = latent[:, :, context_frames:context_frames + benchmark.rollout_horizon]
        error = _frame_mse(latent[:, :, context_frames - 1:context_frames], target).squeeze(0)
        if not torch.isfinite(error).all():
            raise ValueError(f"Nonfinite last-frame baseline for {case['case_id']}.")
        frame_errors.append(error)
        case["rollout_persistence_mse"] = error.mean().item()
        case["rollout_persistence_mse_by_frame"] = error.tolist()

    per_frame = torch.stack(frame_errors).mean(dim=0)
    report["metrics"]["benchmark_rollout_persistence_mse"] = per_frame.mean().item()
    report["metrics"].update({
        f"benchmark_rollout_persistence_mse_h{frame}": error
        for frame, error in enumerate(per_frame.tolist(), start=1)
    })


def _write_video(vae, panels: tuple[torch.Tensor, ...], path: Path, *, scale: float, fps: float, batch_size: int) -> None:
    import imageio.v2 as imageio

    # Each panel is [channels, frames, height, width]. Decode frame batches in lockstep.
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1) as writer:
        for start in range(0, panels[0].shape[1], batch_size):
            clips = [panel[:, start:start + batch_size].transpose(0, 1) for panel in panels]
            latents = torch.cat(clips).contiguous() / scale
            rgb = vae.decode(latents).sample
            rgb = ((rgb * 0.5 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1)
            frames = torch.cat(rgb.chunk(len(VIDEO_PANELS)), dim=2).cpu().numpy()
            for frame in frames:
                writer.append_data(frame)


@torch.inference_mode()
def _export_videos(
    state: dict,
    benchmark: QualityBenchmark,
    manifest: dict,
    output_dir: Path,
    *,
    weights: str,
    num_videos: int,
    decode_batch_size: int,
) -> list[dict]:
    from diffusers import AutoencoderKL

    vae_cfg = manifest["vae"]
    fps = manifest["dataset"].get("fps")
    fps = 10.0 if fps is None else float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("The cache manifest must record a positive FPS.")

    rt = setup_runtime(prefer_fp16=bool(state["config"]["train"].get("prefer_fp16", False)))
    try:
        model = CausalVideoDiT(DiTConfig.from_mapping(state["config"]["model"]))
        model.load_state_dict(state[weights])
        model = model.eval().to(rt.device)
        vae = AutoencoderKL.from_pretrained(
            vae_cfg["repo_id"], revision=vae_cfg["revision"], use_safetensors=True,
        ).eval().to(rt.device)
        output_dir.mkdir()
        context_frames = benchmark.context_frames
        prediction_frames = benchmark.prediction_frames
        input_frames = context_frames + prediction_frames
        clip_end = context_frames + benchmark.rollout_horizon
        forecast = partial(
            forecast_latents, model, sampling_steps=benchmark.sampling_steps, dtype=rt.dtype,
            guidance_scale=benchmark.guidance_scale if benchmark.guidance_mode == "cfg" else None,
        )
        videos = []
        for start in range(0, min(num_videos, len(benchmark.case_ids)), benchmark.batch_size):
            stop = min(start + benchmark.batch_size, len(benchmark.case_ids))
            cases = [benchmark.dataset[index] for index in benchmark.clip_indices[start:stop]]
            latent = torch.stack([case["latent"][:, :clip_end] for case in cases]).to(rt.device)
            actions = torch.stack([case["action"][:clip_end] for case in cases]).to(rt.device)
            context = latent[:, :, :context_frames]
            noise = torch.stack([
                _case_noise(seed, latent[:, :, context_frames:].shape[1:], prediction_frames)
                for seed in benchmark.noise_seeds[start:stop]
            ]).to(rt.device)
            first = forecast(context, actions[:, :input_frames], noise[:, :, :prediction_frames])
            generated = rollout_latents(forecast, latent, actions, noise, first, context_frames, generated=True)
            forecast_video = torch.cat((context, generated), dim=2)
            persistence = torch.cat((context, context[:, :, -1:].expand_as(generated)), dim=2)
            for index in range(start, min(stop, num_videos)):
                case_id = benchmark.case_ids[index]
                filename = f"{index:03d}_{Path(case_id).stem}.mp4"
                member = index - start
                _write_video(
                    vae, (latent[member], forecast_video[member], persistence[member]), output_dir / filename,
                    scale=vae_cfg["scaling_factor"], fps=fps, batch_size=decode_batch_size,
                )
                videos.append({"case_id": case_id, "file": f"videos/{filename}", "panels": VIDEO_PANELS, "fps": fps})
        return videos
    finally:
        cleanup_runtime(rt)


def _run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("Use a new or empty output directory for evaluation.")
    data_dir = args.data_dir.resolve()
    manifest_bytes = (data_dir / "cache_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    held_out = _validate_cache_splits(data_dir, manifest)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    vae_cfg = manifest.get("vae")
    if not isinstance(vae_cfg, dict):
        raise ValueError("The cache manifest must record its VAE.")
    revision = vae_cfg.get("revision")
    scale = vae_cfg.get("scaling_factor")
    if not vae_cfg.get("repo_id") or not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The cache manifest must pin the VAE to a full commit SHA.")
    if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("The cache manifest must record a positive finite VAE scaling factor.")
    checkpoints = sorted({path.resolve() for path in args.checkpoint})
    if any(not path.is_file() for path in checkpoints):
        raise ValueError("Each checkpoint must be an existing file.")

    # Check every source before pairing any candidate with the reference protocol.
    verified, policies = {}, {}
    for checkpoint in checkpoints:
        state = load_cache_item(checkpoint)
        verified[checkpoint] = verify_training_split(
            checkpoint, state, manifest_sha256, held_out, allow_unverified=args.allow_unverified_splits,
        )
        policies[checkpoint] = (
            dict(state["config"].get("benchmark") or {}), (state.get("benchmark") or {}).get("selection"),
        )
        del state
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as work:
        stage = Path(work) / "reports"
        validation = stage / "validation"
        validation.mkdir(parents=True)
        candidates = []
        reference, val_protocol, val_selection = None, None, None
        for index, checkpoint in enumerate(checkpoints):
            output = validation / f"{index:03d}_{checkpoint.stem}.json"
            settings, saved_selection = policies[checkpoint]
            default_weights = saved_selection["weights"] if saved_selection is not None else (
                "model" if "selection_metric" in settings else "ema"
            )
            if args.weights is not None:
                settings["selection_weights"] = args.weights
            if args.selection_metric is not None:
                settings["selection_metric"] = args.selection_metric
            weights = benchmark_selection_weights(settings, default_weights=default_weights)
            if val_selection is not None and weights != val_selection["weights"]:
                raise ValueError("All validation candidates must use the same selection weights. Set --weights to override.")
            val = _run_benchmark(checkpoint, data_dir, output, split="val", weights=weights, protocol_from=reference)
            selection = resolve_benchmark_selection(settings, val["protocol"], default_weights=weights)
            if reference is None:
                reference, val_protocol, val_selection = output, val["protocol"], selection
            elif val["protocol"] != val_protocol:
                raise ValueError("All validation candidates must use the same generation and data protocol.")
            elif selection != val_selection:
                raise ValueError("All validation candidates must use the same selection metric. Set --selection-metric to override.")
            val["training_split_verified"] = verified[checkpoint]
            write_json(output, val)
            candidates.append({
                "checkpoint": str(checkpoint), "step": val["step"],
                "training_split_verified": verified[checkpoint],
                "value": _score(val, selection["metric"]), "report": str(output.relative_to(stage)),
            })

        selected = min(candidates, key=lambda item: (item["value"], item["step"], item["checkpoint"]))
        checkpoint = Path(selected["checkpoint"])
        test_path = stage / "test.json"
        weights = val_selection["weights"]
        test = _run_benchmark(
            checkpoint, data_dir, test_path, split="test", weights=weights,
            test_settings_from=reference, rollout_horizon=args.rollout_horizon,
        )
        protocol = test["protocol"]
        _score(test, benchmark_primary_metric(protocol))
        if not protocol["rollout_horizon"]:
            raise ValueError("PushT persistence and video reports require a positive test --rollout-horizon.")
        state = load_cache_item(checkpoint)
        model_cfg = DiTConfig.from_mapping(state["config"]["model"])
        frames = protocol["context_frames"] + benchmark_required_horizon(protocol)
        dataset = CachedEpisodeDataset(str(data_dir), "test", frames, model_cfg)
        benchmark = build_quality_benchmark({"enabled": True}, dataset, model_cfg, protocol["batch_size"], protocol=protocol)
        assert benchmark is not None
        _add_persistence_metrics(test, benchmark)
        videos = _export_videos(
            state, benchmark, manifest, stage / "videos", weights=weights,
            num_videos=args.num_videos, decode_batch_size=args.decode_batch_size,
        ) if args.num_videos else []
        test["training_split_verified"] = verified[checkpoint]
        write_json(test_path, test)
        write_json(stage / "selection.json", {
            "schema_version": 1,
            "weights": weights,
            "validation_metric": val_selection["metric"],
            "selected": selected,
            "candidates": candidates,
            "test_report": "test.json",
            "cache_manifest_sha256": manifest_sha256,
            "all_training_splits_verified": all(verified.values()),
            "videos": videos,
        })
        stage.replace(output_dir)
    print(f"Selected {checkpoint} at step {selected['step']}. Reports are in {output_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a PushT checkpoint on validation and report held-out rollout quality")
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True, help="Candidate training checkpoints")
    parser.add_argument("--data-dir", type=Path, required=True, help="Pinned PushT latent cache with complete held-out episodes")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty report directory")
    parser.add_argument("--weights", choices=BENCHMARK_WEIGHTS,
                        help="Override checkpoint selection weights for all candidates (default: EMA for legacy checkpoints)")
    parser.add_argument("--selection-metric", help="Override the benchmark MSE used to rank every validation candidate")
    parser.add_argument("--rollout-horizon", type=int, help="Override the test rollout length in frames")
    parser.add_argument("--allow-unverified-splits", action="store_true",
                        help="Allow missing training split evidence and flag the reports as unverified")
    parser.add_argument("--num-videos", type=int, default=3, help="Decode this many test cases. Use 0 to skip video export.")
    parser.add_argument("--decode-batch-size", type=int, default=8, help="Number of frames per panel in each VAE decode batch")
    args = parser.parse_args()
    if args.num_videos < 0 or args.decode_batch_size < 1 or (args.rollout_horizon is not None and args.rollout_horizon < 1):
        parser.error("Video count must be nonnegative, and decode batch size and test rollout horizon must be positive.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("PushT baseline evaluation requires one process.")
    try:
        _run(args)
    except (OSError, KeyError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
