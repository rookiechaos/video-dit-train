import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.data import simulate_blob
from src.model import CausalVideoDiT, DiTConfig
from src.research.common import save_tensors


def _inference_fixtures(output: Path, seed: int) -> None:
    cfg = DiTConfig(in_channels=2, num_frames=8, spatial_size=8, hidden_dim=32, depth=2, num_heads=4, action_dim=2)
    torch.manual_seed(seed)
    model = CausalVideoDiT(cfg)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "adaLN.1" in name or name.startswith("unpatch."):
                parameter.normal_(0, 0.1)
    weights = model.state_dict()
    save_tensors(output / "checkpoint.pt", {
        "model": weights, "ema": weights, "config": {"model": asdict(cfg)}, "step": 0,
        "research_fixture": "causal-v1",
    })

    generator = torch.Generator().manual_seed(seed + 1)
    batch, context_frames = 6, 4
    actions = torch.randn((batch, cfg.num_frames, cfg.action_dim), generator=generator).clamp(-1, 1)
    latent = torch.stack([simulate_blob(action, cfg.spatial_size, cfg.in_channels) for action in actions])
    context = latent[:, :, :context_frames].contiguous()
    noise = torch.randn(latent[:, :, context_frames:].shape, generator=generator)
    confounders = torch.zeros((2, *actions.shape))
    confounders[0, :, context_frames:, 0] = 0.5
    confounders[1, :, context_frames:, 1] = -0.5
    save_tensors(output / "forecast.pt", {
        "context": context, "actions": actions, "noise": noise, "confounder_actions": confounders,
        "joint_actions": (actions + confounders).clamp(-1, 1), "prior_weights": torch.tensor([0.6, 0.4]),
    })

    edited_actions = actions.clone()
    edited_actions[:, context_frames:, 0] = 0.75
    target = torch.zeros((cfg.num_frames, cfg.spatial_size, cfg.spatial_size), dtype=torch.bool)
    target[context_frames, 2:6, 2:6] = True
    save_tensors(output / "edit.pt", {
        "latent": latent, "factual_actions": actions, "counterfactual_actions": edited_actions, "target_mask": target,
    })


def _judge_fixtures(output: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    quality = {"model_a": 0.8, "model_b": 0.6, "model_c": 0.4}
    (output / "human_scores.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    with (output / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(120):
            for model, (name, value) in enumerate(quality.items()):
                warmth = float(rng.normal(model * 0.4, 0.6))
                motion = float(rng.normal(0, 0.5))
                noise = float(rng.normal(0, 0.015))
                for variant, shift in (("original", 0.0), ("style_shift", 0.4 - model * 0.4)):
                    grade = warmth + shift
                    row = {"model": name, "group_id": f"prompt_{index:03d}", "variant": variant,
                           "features": {"warmth": grade, "motion": motion},
                           "score": value + 1.2 * grade + 0.2 * motion + noise}
                    handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write tiny deterministic causal research fixtures")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("Choose a new or empty fixture directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _inference_fixtures(args.output_dir, args.seed)
    _judge_fixtures(args.output_dir, args.seed)


if __name__ == "__main__":
    main()
