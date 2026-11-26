import argparse
from collections import defaultdict
from pathlib import Path
import sys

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
    parser = argparse.ArgumentParser(description="Encode LeRobot dataset with strict episode-level train/val split")
    parser.add_argument("--repo_id", type=str, default="lerobot/pusht_image")
    parser.add_argument("--output_dir", type=str, default="./data/pusht_latents")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--window_len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max_episodes", type=int, default=200)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    rt = setup_runtime(prefer_fp16=False)
    out_dir = Path(args.output_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading {args.repo_id}...")
    ds = load_dataset(args.repo_id, split="train")

    episodes = defaultdict(list)
    for row in ds:
        ep_idx = int(row["episode_index"])
        if ep_idx < args.max_episodes:
            episodes[ep_idx].append(row)

    ep_ids = sorted(episodes.keys())
    if not ep_ids:
        raise RuntimeError(f"No valid episodes found in {args.repo_id}.")

    if len(ep_ids) < 2:
        train_ep_ids = ep_ids
        val_ep_ids = ep_ids
    else:
        num_val = max(1, int(len(ep_ids) * args.val_ratio))
        train_ep_ids = ep_ids[:-num_val]
        val_ep_ids = ep_ids[-num_val:]

    print(f"[2/4] Episode split: {len(train_ep_ids)} train episodes | {len(val_ep_ids)} val episodes")

    train_actions = torch.tensor(
        [row["action"] for ep in train_ep_ids for row in episodes[ep]], dtype=torch.float32
    )
    act_min = train_actions.min(dim=0).values
    act_max = train_actions.max(dim=0).values
    act_scale = (act_max - act_min).clamp(min=1e-6)
    torch.save({"min": act_min, "max": act_max, "scale": act_scale}, out_dir / "action_stats.pt")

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

    def encode_split(split_name: str, target_eps: list[int]) -> int:
        clip_idx = 0
        split_dir = out_dir / split_name
        for ep_idx in target_eps:
            rows = sorted(episodes[ep_idx], key=lambda r: int(r["frame_index"]))
            if len(rows) < args.window_len:
                continue

            ep_actions = torch.tensor([r["action"] for r in rows], dtype=torch.float32)
            ep_actions = 2.0 * (ep_actions - act_min) / act_scale - 1.0

            ep_latents = []
            for i in range(0, len(rows), args.batch_size):
                imgs = torch.stack([img_tf(to_rgb_pil(r[img_key])) for r in rows[i : i + args.batch_size]])
                lat = vae.encode(imgs.to(rt.device)).latent_dist.mean * scaling
                ep_latents.append(lat.cpu().to(torch.float16))
            ep_latents = torch.cat(ep_latents, dim=0)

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

    print("[4/4] Encoding and slicing train/val splits...")
    n_train_clips = encode_split("train", train_ep_ids)
    n_val_clips = encode_split("val", val_ep_ids)
    if n_train_clips == 0:
        raise RuntimeError(
            f"Zero training clips generated (all episodes shorter than window_len={args.window_len})."
        )
    print(f"[Done] Saved {n_train_clips} train clips and {n_val_clips} val clips to {out_dir}")


if __name__ == "__main__":
    main()
