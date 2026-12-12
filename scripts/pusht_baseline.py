import argparse
from collections import Counter
import hashlib
from importlib.metadata import distributions
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import yaml

from src.benchmark import benchmark_required_horizon
from src.benchmark_results import write_json
from src.model import DiTConfig
from src.pusht_provenance import checkpoint_run_dir
from src.runtime import sdpa_attention_context


def _cache_options(cfg: dict) -> dict:
    spec = cfg["pusht"]
    return {
        "image_size": spec["image_size"], "window_len": cfg["model"]["num_frames"],
        "stride": spec["stride"], "max_episodes": spec["max_episodes"],
        "val_ratio": spec["val_ratio"], "test_ratio": spec["test_ratio"],
        "batch_size": spec["encode_batch_size"],
    }


def _prepare(cfg: dict, cache: Path) -> None:
    spec = cfg["pusht"]
    command = [
        sys.executable, "scripts/preprocess.py", "--output_dir", str(cache),
        "--repo_id", spec["repo_id"], "--dataset_revision", spec["dataset_revision"],
        "--vae_id", spec["vae_id"], "--vae_revision", spec["vae_revision"],
        "--save_episodes", "--vae_safetensors",
    ]
    for name, value in _cache_options(cfg).items():
        command.extend((f"--{name}", str(value)))
    subprocess.run(command, cwd=ROOT, check=True)


def _read_cache_file(path: Path, cache: Path, digest):
    content = path.read_bytes()
    digest.update(f"{path.relative_to(cache).as_posix()}\0{len(content)}\0".encode())
    digest.update(content)
    return torch.load(io.BytesIO(content), weights_only=True, map_location="cpu")


def _check_clip(item: dict, path: Path, model: DiTConfig, frames: int, episode: dict) -> None:
    latent, action, indices = item["latent"], item["action"], item["frame_index"]
    size = model.spatial_size
    if latent.shape != (model.in_channels, frames, size, size) or action.shape != (frames, model.action_dim):
        raise ValueError(f"Unexpected latent or action shape in {path}.")
    if latent.dtype != torch.float16 or action.dtype != torch.float32:
        raise ValueError(f"Unexpected latent or action dtype in {path}.")
    if not torch.isfinite(latent).all() or not torch.isfinite(action).all():
        raise ValueError(f"Nonfinite latent or action values in {path}.")
    if (indices.shape != (frames,) or indices.dtype != torch.long or
            not torch.all(indices[1:] - indices[:-1] == 1) or
            indices[0] < episode["first_frame_index"] or indices[-1] > episode["last_frame_index"]):
        raise ValueError(f"Invalid source frame indices in {path}.")


def check_cache(cfg: dict, cache: Path) -> dict:
    manifest_bytes = (cache / "cache_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported cache manifest version.")
    spec, benchmark = cfg["pusht"], cfg["benchmark"]
    model = DiTConfig.from_mapping(cfg["model"])
    if type(spec["stride"]) is not int or spec["stride"] < 1:
        raise ValueError("PushT stride must be a positive integer.")
    for section, source, revision in (
        ("dataset", spec["repo_id"], spec["dataset_revision"]),
        ("vae", spec["vae_id"], spec["vae_revision"]),
    ):
        entry = manifest[section]
        if entry["repo_id"] != source or entry["revision"] != revision:
            raise ValueError(f"Cache {section} revision differs from the baseline configuration.")
    preprocessing = manifest["preprocessing"]
    for name, expected in {**_cache_options(cfg), "save_episodes": True}.items():
        if preprocessing[name] != expected:
            raise ValueError(f"Cache preprocessing setting {name!r} differs from the configuration.")
    normalization = manifest["action_normalization"]
    if normalization["fit_split"] != "train":
        raise ValueError("The cache must normalize actions using the training split.")
    if not benchmark["enabled"] or benchmark["rollout_horizon"] < benchmark["prediction_frames"]:
        raise ValueError("The baseline requires a rollout benchmark with a horizon at least one forecast block long.")
    if benchmark["context_frames"] + benchmark["prediction_frames"] > model.num_frames:
        raise ValueError("The benchmark history and forecast must fit in the model window.")
    for blocks, flag in ((2, "two_block_rollout"), (3, "three_block_rollout")):
        if benchmark.get(flag) and benchmark["context_frames"] + blocks * benchmark["prediction_frames"] > model.num_frames:
            raise ValueError(f"The benchmark history and {blocks} forecast blocks must fit in the model window.")

    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    digest = hashlib.sha256(manifest_bytes)
    stats = _read_cache_file(cache / "action_stats.pt", cache, digest)
    for name in ("min", "max", "scale"):
        values = stats[name]
        if values.shape != (model.action_dim,) or not torch.isfinite(values).all() or values.tolist() != normalization[name]:
            raise ValueError(f"Action statistics {name!r} differ from the cache manifest.")
    if not torch.all(stats["scale"] > 0):
        raise ValueError("Action normalization scales must be positive.")
    seen_episodes = set()
    summaries = {}
    for split in ("train", "val", "test"):
        record = manifest["splits"][split]
        episodes = {row["episode_index"]: row for row in record["episodes"]}
        if (not episodes or len(episodes) != len(record["episodes"]) or len(episodes) != record["episode_count"]
                or any(type(key) is not int or key < 0 for key in episodes) or seen_episodes.intersection(episodes)):
            raise ValueError(f"Invalid or overlapping episode membership for {split}.")
        seen_episodes.update(episodes)
        starts = {episode_id: Counter() for episode_id in episodes}
        for path in sorted((cache / split).glob("clip_*.pt")):
            item = _read_cache_file(path, cache, digest)
            episode_id = item["episode_index"]
            if type(episode_id) is not int or episode_id not in episodes:
                raise ValueError(f"Unexpected episode {episode_id} in {path}.")
            _check_clip(item, path, model, model.num_frames, episodes[episode_id])
            starts[episode_id][item["frame_index"][0].item()] += 1
        for episode_id, episode in episodes.items():
            first = episode["first_frame_index"]
            frames = episode["frames"]
            if frames < model.num_frames or episode["last_frame_index"] != first + frames - 1:
                raise ValueError(f"Invalid frame range for {split} episode {episode_id}.")
            expected = range(first, first + frames - model.num_frames + 1, spec["stride"])
            if episode["clip_count"] != len(expected) or starts[episode_id] != Counter(expected):
                raise ValueError(f"Cached window starts differ from the expected stride for {split} episode {episode_id}.")
        clip_count = sum(counter.total() for counter in starts.values())
        if clip_count != record["clip_count"]:
            raise ValueError(f"Cached clip counts differ from the manifest for {split}.")
        summaries[split] = {"episodes": len(episodes), "clips": clip_count}
        if split == "train":
            if clip_count < cfg["train"]["batch_size"]:
                raise ValueError("The cache must contain at least one full training microbatch.")
            continue

        episode_files = set()
        required = benchmark["context_frames"] + benchmark_required_horizon(benchmark)
        eligible = 0
        for path in sorted((cache / "episodes" / split).glob("episode_*.pt")):
            item = _read_cache_file(path, cache, digest)
            episode_id = item["episode_index"]
            if (type(episode_id) is not int or episode_id not in episodes or episode_id in episode_files
                    or path.name != f"episode_{episode_id:06d}.pt"):
                raise ValueError(f"Invalid or duplicate held-out episode file {path}.")
            episode = episodes[episode_id]
            _check_clip(item, path, model, episode["frames"], episode)
            if item["frame_index"][0] != episode["first_frame_index"] or item["frame_index"][-1] != episode["last_frame_index"]:
                raise ValueError(f"Held-out episode length or frame range differs from the manifest for {path}.")
            episode_files.add(episode_id)
            eligible += episode["frames"] >= required
        if episode_files != set(episodes) or eligible < 2:
            raise ValueError(f"{split} needs complete held-out episodes and at least two with {required} frames.")
        summaries[split]["eligible_rollout_episodes"] = eligible
    return {"cache_manifest_sha256": manifest_sha, "cache_sha256": digest.hexdigest(), "splits": summaries}


def _probe_cuda(cfg: dict) -> dict:
    train = cfg["train"]
    if (os.environ.get("WORLD_SIZE", "1") != "1" or train.get("dist_strategy") != "none" or
            train.get("sequence_parallel", "none") != "none" or train.get("sequence_parallel_size", 1) != 1):
        raise ValueError("Launch the single-GPU baseline with plain Python and dense attention.")
    if not torch.cuda.is_available():
        raise ValueError("The baseline requires a CUDA GPU visible to PyTorch.")
    capability = torch.cuda.get_device_capability(0)
    arch_list = torch.cuda.get_arch_list()
    if capability == (7, 0) and ("sm_70" not in arch_list or not train["prefer_fp16"]):
        raise ValueError("V100 requires a PyTorch build with sm_70 support and train.prefer_fp16: true.")
    dtype = torch.float16 if train["prefer_fp16"] else torch.bfloat16
    model = DiTConfig.from_mapping(cfg["model"])
    shape = (1, model.num_heads, model.num_frames, model.hidden_dim // model.num_heads)
    query = torch.ones(shape, device="cuda", dtype=dtype, requires_grad=True)
    with sdpa_attention_context("cuda"):
        F.scaled_dot_product_attention(query, query, query, is_causal=True).float().square().mean().backward()
    if not torch.isfinite(query.grad).all():
        raise ValueError("The CUDA attention and gradient probe returned nonfinite values.")
    return {"device": torch.cuda.get_device_name(0), "capability": list(capability),
            "torch_cuda": torch.version.cuda, "compiled_arches": arch_list, "dtype": str(dtype)}


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _train(cfg: dict, config_path: Path, cache_info: dict, resume: Path | None) -> None:
    output = (ROOT / cfg["train"]["output_dir"]).resolve()
    same_run = False
    if resume is not None:
        resume = (ROOT / resume).resolve(strict=True)
        source_run = checkpoint_run_dir(resume)
        previous = json.loads((source_run / "run_manifest.json").read_text(encoding="utf-8"))
        if previous["cache"]["cache_sha256"] != cache_info["cache_sha256"]:
            raise ValueError("The resume checkpoint belongs to a different PushT cache.")
        same_run = output == source_run == resume.parent
    if not same_run and output.exists():
        if not output.is_dir() or any(path.name != "run_manifest.json" for path in output.iterdir()):
            raise ValueError("Choose a fresh train.output_dir for a new baseline run.")
    cuda = _probe_cuda(cfg)
    if not same_run:
        write_json(output / "run_manifest.json", {
            "schema_version": 1,
            "config": cfg,
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "cache": cache_info,
            "git_commit": _git("rev-parse", "HEAD"),
            "git_status": _git("status", "--porcelain"),
            "python": platform.python_version(),
            "packages": {dist.metadata["Name"]: dist.version for dist in distributions() if dist.metadata["Name"]},
            "cuda": cuda,
            "resume_checkpoint": str(resume) if resume is not None else None,
        })
    command = [sys.executable, "train.py", "--config", str(config_path)]
    if resume is not None:
        command.extend(("--resume", str(resume)))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare, check, and train the pinned single-GPU PushT baseline")
    parser.add_argument("stage", choices=("prepare", "check", "train"))
    parser.add_argument("--config", type=Path, default=Path("configs/pusht_cuda.yaml"))
    parser.add_argument("--resume", type=Path, help="Resume a checkpoint created by this launcher")
    args = parser.parse_args()
    if args.resume is not None and args.stage != "train":
        parser.error("--resume is only available for the train stage.")
    try:
        config_path = (ROOT / args.config).resolve()
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        for key in ("dataset_revision", "vae_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", cfg["pusht"][key]):
                raise ValueError(f"pusht.{key} must be a full commit SHA.")
        cache = (ROOT / cfg["data"]["data_dir"]).resolve()
        if args.stage == "prepare":
            _prepare(cfg, cache)
        else:
            cache_info = check_cache(cfg, cache)
            print(json.dumps(cache_info, indent=2), flush=True)
            if args.stage == "train":
                _train(cfg, config_path, cache_info, args.resume)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
