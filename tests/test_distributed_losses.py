"""Check the logged optimizer objective against independent CPU rank measurements."""
from contextlib import redirect_stdout
from datetime import timedelta
from functools import partial
from io import StringIO
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

from src.noise import SamplerAlignedNoise
from src.training_loss import compute_loss
from src.training_objectives import counterfactual_pair_loss
from train import main


def _run(rank: int, root: Path) -> None:
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    for mode in ("none", "ring"):
        observations = []

        def primary(*args, **kwargs):
            # A rank-specific constant exposes double counting even when the
            # sequence ranks see identical data. It has no gradient.
            value = compute_loss(*args, **kwargs) + rank
            observations.append([value.detach().item()])
            return value

        def paired(*args, **kwargs):
            value = counterfactual_pair_loss(*args, **kwargs)
            observations[-1].extend((value.flow.detach().item(), value.effect.detach().item()))
            return value

        apply_noise = SamplerAlignedNoise.apply

        def select_by_replica(sampler, times, **kwargs):
            # Rank 0 sees only plain clips. The other data replica aligns every clip.
            # Both ranks of the ring see the same plain clips.
            use_grid = mode == "none" and rank == 1
            flags = torch.full((len(times),), use_grid, dtype=torch.bool, device=times.device)
            return apply_noise(sampler, times, selected=flags, **kwargs)

        initialize = partial(
            dist.init_process_group, init_method=(root / f"store-{mode}").as_uri(),
            rank=rank, world_size=2, timeout=timedelta(seconds=45),
        )
        with (
            patch.object(dist, "init_process_group", initialize), redirect_stdout(StringIO()),
            patch.object(SamplerAlignedNoise, "apply", select_by_replica),
            patch("src.training.batch.compute_loss", primary), patch("src.training.batch.counterfactual_pair_loss", paired),
        ):
            main(["--config", str(root / f"{mode}.yaml")])
        (root / f"{mode}-{rank}.json").write_text(json.dumps(observations))


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is required.")
class DistributedLossTest(unittest.TestCase):
    def test_average_data_replicas_once_on_logging_steps(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                probe.listen()
        except PermissionError:
            self.skipTest("Distributed training requires permission to listen on loopback.")
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for mode, size in (("none", 1), ("ring", 2)):
            cfg = {
                "model": {"in_channels": 1, "action_dim": 2, "spatial_size": 4, "num_frames": 4,
                          "hidden_dim": 16, "depth": 1, "num_heads": 2},
                "data": {"synthetic_samples": 8},
                "train": {"output_dir": str(root / mode), "batch_size": 1, "max_steps": 3, "grad_accum": 2,
                          "log_every": 3, "lr": 0.001, "warmup_steps": 0, "val_batches": 1,
                          "df_sampler_match_prob": 0.5, "counterfactual_pair_prob": 1.0, "counterfactual_weight": 0.25,
                          "sequence_parallel": mode, "sequence_parallel_size": size},
                "benchmark": {"enabled": False, "context_frames": 2, "prediction_frames": 2, "sampling_steps": 1},
            }
            (root / f"{mode}.yaml").write_text(yaml.safe_dump(cfg))
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            mp.spawn(_run, args=(root,), nprocs=2)
        for mode, replicas in (("none", 2), ("ring", 1)):
            ranks = [json.loads((root / f"{mode}-{r}.json").read_text()) for r in range(replicas)]
            records = [json.loads(line) for line in (root / mode / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in records if "train_loss" in row], [1, 3])
            for record in records:
                self.assertEqual(record["sampler_aligned_clip_fraction"], 0.5 if mode == "none" else 0.0)
                start = (record["step"] - 1) * 2
                micros = [micro for rank in ranks for micro in rank[start:start + 2]]
                loss, flow, effect = (sum(col) / len(micros) for col in zip(*micros, strict=True))
                self.assertAlmostEqual(record["train_loss"], loss + flow + 0.25 * effect, places=5)
                self.assertAlmostEqual(record["counterfactual_flow_loss"], flow, places=5)
                self.assertAlmostEqual(record["counterfactual_effect_loss"], effect, places=5)
