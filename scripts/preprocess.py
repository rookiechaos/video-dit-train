import argparse
from collections import defaultdict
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
from src.runtime import setup_runtime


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


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Encode a LeRobot dataset with independent episode-level splits")
    parser.add_argument("--repo_id", type=str, default="lerobot/pusht_image")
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

    print(f"[1/4] Loading {args.repo_id}...")
    ds = load_dataset(args.repo_id, split="train")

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

    train_actions = torch.tensor(
        [row["action"] for ep in splits["train"] for row in episodes[ep]], dtype=torch.float32
    )
    act_min = train_actions.min(dim=0).values
    act_max = train_actions.max(dim=0).values
    act_scale = (act_max - act_min).clamp(min=1e-6)

    print("[3/4] Loading frozen 2D VAE (stabilityai/sd-vae-ft-mse)...")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(rt.device).eval()
    scaling = getattr(vae.config, "scaling_factor", 0.18215)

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

    def encode_split(split_dir: Path, target_eps: list[int], episode_dir: Path | None = None) -> int:
        split_dir.mkdir()
        if episode_dir is not None:
            episode_dir.mkdir(parents=True)
        clip_idx = 0
        for ep_idx in target_eps:
            rows = sorted(episodes[ep_idx], key=lambda r: int(r["frame_index"]))
            if episode_dir is not None:
                frame_indices = [int(row["frame_index"]) for row in rows]
                if frame_indices != list(range(frame_indices[0], frame_indices[0] + len(rows))):
                    raise ValueError(f"Episode {ep_idx} has missing or duplicate frames and cannot be used for rollout.")

            ep_actions = torch.tensor([r["action"] for r in rows], dtype=torch.float32)
            ep_actions = 2.0 * (ep_actions - act_min) / act_scale - 1.0

            ep_latents = []
            for i in range(0, len(rows), args.batch_size):
                imgs = torch.stack([img_tf(to_rgb_pil(r[img_key])) for r in rows[i : i + args.batch_size]])
                lat = vae.encode(imgs.to(rt.device)).latent_dist.mean * scaling
                ep_latents.append(lat.cpu().to(torch.float16))
            ep_latents = torch.cat(ep_latents, dim=0)

            if episode_dir is not None:
                torch.save(
                    {
                        "latent": ep_latents.permute(1, 0, 2, 3).contiguous(),
                        "action": ep_actions.contiguous(),
                        "episode_index": ep_idx,
                        "frame_index": torch.tensor(frame_indices, dtype=torch.long),
                    },
                    episode_dir / f"episode_{ep_idx:06d}.pt",
                )

            for s in range(0, len(rows) - args.window_len + 1, args.stride):
                e = s + args.window_len
                torch.save(
                    {
                        "latent": ep_latents[s:e].permute(1, 0, 2, 3).contiguous(),
                        "action": ep_actions[s:e].contiguous(),
                        "episode_index": ep_idx,
                    },
                    split_dir / f"clip_{clip_idx:06d}.pt",
                )
                clip_idx += 1
        return clip_idx

    print("[4/4] Encoding and slicing episodes...")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish all splits together so interrupted runs leave no partial output cache.
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as staging:
        cache_dir = Path(staging) / "cache"
        cache_dir.mkdir()
        torch.save({"min": act_min, "max": act_max, "scale": act_scale}, cache_dir / "action_stats.pt")
        clip_counts = {}
        for name, ids in splits.items():
            episode_dir = cache_dir / "episodes" / name if args.save_episodes and name != "train" else None
            clip_counts[name] = encode_split(cache_dir / name, ids, episode_dir)
        cache_dir.rename(out_dir)
    counts = " | ".join(f"{count} {name} clips" for name, count in clip_counts.items())
    print(f"[Done] Saved {counts} to {out_dir}")


if __name__ == "__main__":
    main()
