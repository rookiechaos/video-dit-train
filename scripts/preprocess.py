import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from datasets import load_dataset
from diffusers import AutoencoderKL
from src.core.hashing import weights_sha256
from src.core.runtime import setup_runtime


def to_rgb_pil(img_obj) -> Image.Image:
    if isinstance(img_obj, Image.Image):
        return img_obj.convert("RGB")
    if isinstance(img_obj, torch.Tensor):
        arr = img_obj.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
    else:
        arr = np.asarray(img_obj)

    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def infer_fps(episodes: list[list[dict]]) -> float | None:
    """Return the source frame rate when episode timestamps identify a common interval."""
    intervals = []
    for rows in episodes:
        try:
            timestamps = np.asarray([row.get("timestamp") for row in rows], dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if timestamps.size != len(rows) or not np.isfinite(timestamps).all():
            return None
        intervals.extend(np.diff(timestamps.reshape(-1)))
    if not intervals or not np.isfinite(intervals).all():
        return None
    interval = float(np.median(intervals))
    if interval <= 0 or not np.allclose(intervals, interval, rtol=1e-2, atol=1e-6):
        return None
    return round(1 / interval, 3)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Encode a LeRobot dataset with independent episode-level splits")
    parser.add_argument("--repo_id", type=str, default="lerobot/pusht_image")
    parser.add_argument("--dataset_revision", help="Dataset commit hash for reproducible preprocessing.")
    parser.add_argument("--vae_id", default="stabilityai/sd-vae-ft-mse", help="Diffusers AutoencoderKL repository or path.")
    parser.add_argument("--vae_revision", help="VAE commit hash for reproducible preprocessing.")
    parser.add_argument("--vae_safetensors", action="store_true", help="Require a VAE safetensors checkpoint.")
    parser.add_argument("--output_dir", type=str, default="./data/pusht_latents")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--window_len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max_episodes", type=int, default=200)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0, help="Reserve an independent test split when positive.")
    parser.add_argument("--save_episodes", action="store_true", help="Save complete validation and test episodes.")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    if not 0 < args.val_ratio < 1:
        parser.error("--val_ratio must be strictly between 0 and 1.")
    if not 0 <= args.test_ratio < 1 - args.val_ratio:
        parser.error("--test_ratio must be nonnegative, and val and test ratios must sum to less than 1.")
    for name in ("image_size", "window_len", "stride", "max_episodes", "batch_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive.")

    out_dir = Path(args.output_dir).resolve()
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        parser.error(f"Output directory {out_dir} must be new or empty.")

    rt = setup_runtime(prefer_fp16=False)

    print(f"[1/4] Loading {args.repo_id} (revision {args.dataset_revision or 'default'})...")
    ds = load_dataset(args.repo_id, split="train", revision=args.dataset_revision)

    episodes = defaultdict(list)
    for row in ds:
        ep_idx = int(row["episode_index"])
        if ep_idx < args.max_episodes:
            episodes[ep_idx].append(row)

    ep_ids = sorted(ep_idx for ep_idx, rows in episodes.items() if len(rows) >= args.window_len)
    num_splits = 3 if args.test_ratio > 0 else 2
    if len(ep_ids) < num_splits:
        raise ValueError(
            f"Need at least {num_splits} episodes with {args.window_len} frames for independent splits. "
            f"Found {len(ep_ids)} in {args.repo_id}."
        )

    num_val = max(1, int(len(ep_ids) * args.val_ratio))
    num_test = max(1, int(len(ep_ids) * args.test_ratio)) if args.test_ratio > 0 else 0
    val_end = len(ep_ids) - num_test
    train_end = val_end - num_val
    if train_end < 1:
        raise ValueError("The requested validation and test splits leave no training episodes.")
    splits = {"train": ep_ids[:train_end], "val": ep_ids[train_end:val_end]}
    if num_test:
        splits["test"] = ep_ids[val_end:]

    print("[2/4] Episode split: " + " | ".join(f"{len(ids)} {name} episodes" for name, ids in splits.items()))
    frame_indices = {}
    for ep_idx in ep_ids:
        rows = episodes[ep_idx]
        rows.sort(key=lambda row: int(row["frame_index"]))
        indices = [int(row["frame_index"]) for row in rows]
        if indices != list(range(indices[0], indices[0] + len(rows))):
            raise ValueError(f"Episode {ep_idx} has missing or duplicate frames.")
        frame_indices[ep_idx] = torch.tensor(indices, dtype=torch.long)

    train_actions = torch.tensor(
        [row["action"] for ep in splits["train"] for row in episodes[ep]], dtype=torch.float32
    )
    if train_actions.ndim != 2 or train_actions.shape[1] < 1 or not torch.isfinite(train_actions).all():
        raise ValueError("Training actions must be finite vectors with a common positive dimension.")
    act_min = train_actions.min(dim=0).values
    act_max = train_actions.max(dim=0).values
    act_scale = (act_max - act_min).clamp(min=1e-6)

    print(f"[3/4] Loading frozen VAE {args.vae_id} (revision {args.vae_revision or 'default'})...")
    vae = AutoencoderKL.from_pretrained(
        args.vae_id, revision=args.vae_revision, use_safetensors=True if args.vae_safetensors else None,
    ).eval()
    vae_digest = weights_sha256(vae.state_dict())
    vae.to(rt.device)
    scaling = float(getattr(vae.config, "scaling_factor", 0.18215))
    if not np.isfinite(scaling) or scaling <= 0:
        raise ValueError("The VAE scaling factor must be finite and positive.")

    img_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    sample_row = episodes[ep_ids[0]][0]
    img_keys = [k for k in sample_row.keys() if "image" in k]
    if not img_keys:
        raise KeyError(f"No image column found in dataset. Available keys: {list(sample_row.keys())}")
    img_key = img_keys[0]

    latent_clip_shape = None

    def encode_split(split_dir: Path, target_eps: list[int], episode_dir: Path | None = None) -> dict:
        nonlocal latent_clip_shape
        split_dir.mkdir()
        if episode_dir is not None:
            episode_dir.mkdir(parents=True)
        clip_idx = 0
        episode_records = []
        for ep_idx in target_eps:
            rows = episodes[ep_idx]
            indices = frame_indices[ep_idx]
            ep_actions = torch.tensor([r["action"] for r in rows], dtype=torch.float32)
            if ep_actions.shape != (len(rows), act_min.numel()) or not torch.isfinite(ep_actions).all():
                raise ValueError(f"Episode {ep_idx} actions must be finite and match the training action dimension.")
            ep_actions = 2.0 * (ep_actions - act_min) / act_scale - 1.0
            if not torch.isfinite(ep_actions).all():
                raise ValueError(f"Episode {ep_idx} has non-finite normalized actions.")

            ep_latents = []
            for i in range(0, len(rows), args.batch_size):
                imgs = torch.stack([img_tf(to_rgb_pil(r[img_key])) for r in rows[i : i + args.batch_size]])
                lat = vae.encode(imgs.to(rt.device)).latent_dist.mean * scaling
                ep_latents.append(lat.cpu().to(torch.float16))
            ep_latents = torch.cat(ep_latents, dim=0)
            frames, channels, height, width = ep_latents.shape
            if frames != len(rows) or not torch.isfinite(ep_latents).all():
                raise ValueError(f"Episode {ep_idx} produced invalid or misaligned latents.")
            shape = [channels, args.window_len, height, width]
            if latent_clip_shape is not None and shape != latent_clip_shape:
                raise ValueError(f"Episode {ep_idx} latent shape differs from previous episodes.")
            latent_clip_shape = shape

            if episode_dir is not None:
                torch.save(
                    {
                        "latent": ep_latents.permute(1, 0, 2, 3).contiguous(),
                        "action": ep_actions.contiguous(),
                        "episode_index": ep_idx,
                        "frame_index": indices,
                    },
                    episode_dir / f"episode_{ep_idx:06d}.pt",
                )

            first_clip = clip_idx
            for s in range(0, len(rows) - args.window_len + 1, args.stride):
                e = s + args.window_len
                torch.save(
                    {
                        "latent": ep_latents[s:e].permute(1, 0, 2, 3).contiguous(),
                        "action": ep_actions[s:e].contiguous(),
                        "episode_index": ep_idx,
                        "frame_index": indices[s:e].clone(),
                    },
                    split_dir / f"clip_{clip_idx:06d}.pt",
                )
                clip_idx += 1
            episode_records.append({
                "episode_index": ep_idx,
                "frames": frames,
                "clip_count": clip_idx - first_clip,
                "first_frame_index": int(indices[0]),
                "last_frame_index": int(indices[-1]),
            })
        return {
            "clip_count": clip_idx,
            "episode_count": len(target_eps),
            "episodes": episode_records,
            "full_episodes": episode_dir is not None,
        }

    print("[4/4] Encoding and slicing episodes...")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish all splits together so interrupted runs leave no partial output cache.
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as staging:
        cache_dir = Path(staging) / "cache"
        cache_dir.mkdir()
        torch.save({"min": act_min, "max": act_max, "scale": act_scale}, cache_dir / "action_stats.pt")
        split_records = {}
        for name, ids in splits.items():
            episode_dir = cache_dir / "episodes" / name if args.save_episodes and name != "train" else None
            split_records[name] = encode_split(cache_dir / name, ids, episode_dir)
        manifest = {
            "schema_version": 1,
            "dataset": {
                "repo_id": args.repo_id,
                "revision": args.dataset_revision,
                "split": "train",
                "fingerprint": getattr(ds, "_fingerprint", None),
                "image_column": img_key,
                "action_column": "action",
                "frame_index_column": "frame_index",
                "fps": infer_fps([episodes[ep_idx] for ep_idx in ep_ids]),
            },
            "vae": {
                "repo_id": args.vae_id,
                "revision": args.vae_revision,
                "weights_sha256": vae_digest,
                "scaling_factor": scaling,
                "use_safetensors": args.vae_safetensors,
            },
            "preprocessing": {
                "image_size": args.image_size,
                "window_len": args.window_len,
                "stride": args.stride,
                "max_episodes": args.max_episodes,
                "val_ratio": args.val_ratio,
                "test_ratio": args.test_ratio,
                "save_episodes": args.save_episodes,
                "batch_size": args.batch_size,
                "frame_action_alignment": "same_source_row_sorted_by_frame_index",
                "latent_clip_shape": latent_clip_shape,
                "latent_dtype": "float16",
                "action_dim": act_min.numel(),
                "action_dtype": "float32",
                "device": rt.device.type,
                "torch_version": str(torch.__version__),
            },
            "action_normalization": {
                "fit_split": "train",
                "method": "2 * (action - min) / scale - 1",
                "min": act_min.tolist(),
                "max": act_max.tolist(),
                "scale": act_scale.tolist(),
                "clipped": False,
            },
            "splits": split_records,
        }
        (cache_dir / "cache_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
        )
        cache_dir.rename(out_dir)
    counts = " | ".join(f"{record['clip_count']} {name} clips" for name, record in split_records.items())
    print(f"[Done] Saved {counts} to {out_dir}")


if __name__ == "__main__":
    main()
