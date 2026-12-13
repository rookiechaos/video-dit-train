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
from src.checkpoint_snapshot import snapshot_checkpoint
from src.data import CachedEpisodeDataset
from src.model import CausalVideoDiT, DiTConfig
from src.pusht_provenance import (
    SplitContents, load_cache_item, manifest_episodes, validate_clip_windows, validate_held_out, verify_training_split,
)
from src.runtime import cleanup_runtime, setup_runtime
from src.sampling import forecast_latents, rollout_latents


VIDEO_PANELS = ("reference", "forecast", "last_frame")


def _validate_cache_splits(data_dir: Path, manifest: dict, contents: SplitContents | None = None) -> set[int]:
    episodes = manifest_episodes(manifest)
    if contents is None:
        contents = SplitContents()
    validate_held_out(data_dir, manifest, episodes, contents, require_episodes=("val", "test"))

    # An evaluation-only cache may omit sliding clips. Check their provenance when present.
    clips = sorted(path for path in (data_dir / "train").glob("clip_*.pt") if path.is_file())
    if clips:
        validate_clip_windows(clips, "train", manifest, episodes["train"], contents=contents)
    contents.check()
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
    allow_unverified_splits: bool = False,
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
    if allow_unverified_splits:
        command.append("--allow-unverified-splits")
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
    contents = SplitContents()
    held_out = _validate_cache_splits(data_dir, manifest, contents)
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
    verified, policies, identities = {}, {}, {}
    score_frames = None
    for checkpoint in checkpoints:
        identities[checkpoint] = checkpoint.stat()
        state = load_cache_item(checkpoint)
        if score_frames is None:
            reference = (state.get("benchmark") or {}).get("protocol") or state["config"].get("benchmark") or {}
            score_frames = reference.get("context_frames", 4) + reference.get("prediction_frames", 8)
        verified[checkpoint] = verify_training_split(
            checkpoint, state, manifest_sha256, held_out, allow_unverified=args.allow_unverified_splits, contents=contents,
            score_frames=score_frames,
        )
        settings = dict(state["config"].get("benchmark") or {})
        record = state.get("benchmark") or {}
        if (selection := record.get("selection")) is not None:
            settings.update(selection_weights=selection["weights"], selection_metric=selection["metric"])
        elif "result_sha256" in record or "selection_metric" in settings:
            # These checkpoints predate persisted defaults but already used model weights in training.
            settings.setdefault("selection_weights", "model")
        policies[checkpoint] = settings
        del state
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}.", dir=output_dir.parent) as work:
        stage = Path(work) / "reports"
        validation = stage / "validation"
        validation.mkdir(parents=True)
        candidates = []
        reference, val_protocol, val_selection = None, None, None
        selected, selected_snapshot, best_key = None, None, None
        for index, checkpoint in enumerate(checkpoints):
            output = validation / f"{index:03d}_{checkpoint.stem}.json"
            settings = policies[checkpoint]
            if args.weights is not None:
                settings["selection_weights"] = args.weights
            if args.selection_metric is not None:
                settings["selection_metric"] = args.selection_metric
            weights = benchmark_selection_weights(settings, default_weights="ema")
            if val_selection is not None and weights != val_selection["weights"]:
                raise ValueError("All validation candidates must use the same selection weights. Set --weights to override.")
            directory = Path(work) / f"candidate_{index}"
            directory.mkdir()
            snapshot, digest = snapshot_checkpoint(checkpoint, directory, expected=identities[checkpoint])
            val = _run_benchmark(
                snapshot, data_dir, output, split="val", weights=weights, protocol_from=reference,
                allow_unverified_splits=args.allow_unverified_splits,
            )
            if val.get("cache_manifest_sha256") != manifest_sha256 or val.get("training_split_verified") is not verified[checkpoint]:
                raise ValueError("The training or evaluation split changed after validation preflight.")
            selection = resolve_benchmark_selection(settings, val["protocol"], default_weights=weights)
            if reference is None:
                reference, val_protocol, val_selection = output, val["protocol"], selection
            elif val["protocol"] != val_protocol:
                raise ValueError("All validation candidates must use the same generation and data protocol.")
            elif selection != val_selection:
                raise ValueError("All validation candidates must use the same selection metric. Set --selection-metric to override.")
            val["checkpoint_sha256"] = digest
            write_json(output, val)
            candidate = {
                "checkpoint": str(checkpoint), "checkpoint_sha256": digest, "step": val["step"],
                "training_split_verified": verified[checkpoint],
                "value": _score(val, selection["metric"]), "report": str(output.relative_to(stage)),
            }
            candidates.append(candidate)
            # Retain at most the current winner and one challenger on disk.
            key = candidate["value"], candidate["step"], candidate["checkpoint"]
            if best_key is None or key < best_key:
                if selected_snapshot is not None:
                    selected_snapshot.unlink()
                selected, selected_snapshot, best_key = candidate, snapshot, key
            else:
                snapshot.unlink()

        if selected is None:
            raise ValueError("Supply at least one checkpoint to evaluate.")
        checkpoint = Path(selected["checkpoint"])
        test_path = stage / "test.json"
        weights = val_selection["weights"]
        test = _run_benchmark(
            selected_snapshot, data_dir, test_path, split="test", weights=weights,
            test_settings_from=reference, rollout_horizon=args.rollout_horizon,
            allow_unverified_splits=args.allow_unverified_splits,
        )
        if test.get("cache_manifest_sha256") != manifest_sha256 or test.get("training_split_verified") is not verified[checkpoint]:
            raise ValueError("The training or evaluation split changed after validation selection.")
        test["checkpoint_sha256"] = selected["checkpoint_sha256"]
        protocol = test["protocol"]
        _score(test, benchmark_primary_metric(protocol))
        if not protocol["rollout_horizon"]:
            raise ValueError("PushT persistence and video reports require a positive test --rollout-horizon.")
        state = load_cache_item(selected_snapshot)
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
