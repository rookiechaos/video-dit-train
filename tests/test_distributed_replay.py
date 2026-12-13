from contextlib import redirect_stderr, redirect_stdout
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

from scripts.eval_benchmark import main as evaluate
from src.runtime import NoOpScaler, RuntimeContext
from train import main as train


REPLAYS = (("none", "none"), ("none", "ring"), ("none", "ulysses"), ("fsdp", "ring"))


def _replay(rank: int, root: Path) -> None:
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    run = root / "none"
    for scenario in ("missing_checkpoint", "missing_cache", "different_backend"):
        initialize = partial(
            dist.init_process_group, init_method=(run / f"store-{scenario}").as_uri(),
            rank=rank, world_size=2, timeout=timedelta(seconds=30),
        )
        path = run / "ckpt_000003.pt"
        options = []
        if rank == 1:
            if scenario == "missing_checkpoint":
                path = run / "missing.pt"
            elif scenario == "missing_cache":
                options = ["--data-dir", str(run / "unavailable")]
            else:
                options = ["--sequence-parallel", "ulysses", "--sequence-parallel-size", "2"]
        errors = StringIO()
        with patch.object(dist, "init_process_group", initialize), redirect_stderr(errors):
            try:
                evaluate(["--checkpoint", str(path), "--output", str(run / "unexpected.json"), *options])
            except SystemExit as exc:
                reason = "mismatch" if scenario == "different_backend" else "validation failed on ranks [1]"
                if exc.code != 2 or f"Distributed evaluation inputs {reason}" not in errors.getvalue():
                    raise AssertionError(errors.getvalue()) from exc
            else:
                raise AssertionError(f"Rank {rank} accepted {scenario}")
    for strategy, backend in REPLAYS:
        run = root / strategy
        # Use a separate file rendezvous per CLI invocation to avoid racing for free TCP ports.
        initialize = partial(
            dist.init_process_group, init_method=(run / f"store-{backend}").as_uri(),
            rank=rank, world_size=2, timeout=timedelta(seconds=30),
        )
        with patch.object(dist, "init_process_group", initialize):
            evaluate([
                "--checkpoint", str(run / "ckpt_000003.pt"), "--check",
                "--sequence-parallel", backend, "--sequence-parallel-size", "1" if backend == "none" else "2",
                "--output", str(run / f"{backend}.json"),
            ])


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is required.")
class DistributedReplayTest(unittest.TestCase):
    def test_single_device_report_replays_on_two_rank_dense_ring_and_ulysses(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                probe.listen()
        except PermissionError:
            self.skipTest("Distributed replay requires permission to listen on loopback.")
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            root = Path(directory).resolve()
            # Three cases exercise DDP padding. Odd-length windows exercise sequence padding.
            config = {
                "model": {"in_channels": 1, "action_dim": 2, "spatial_size": 4, "patch_size": 2,
                          "num_frames": 7, "hidden_dim": 16, "depth": 1, "num_heads": 2},
                "data": {"synthetic_samples": 4},
                "train": {"batch_size": 2, "max_steps": 3, "warmup_steps": 0, "val_batches": 1, "lr": 0.01},
                "benchmark": {"enabled": True, "num_samples": 3, "context_frames": 3, "prediction_frames": 2,
                              "sampling_steps": 2, "rollout_horizon": 3, "two_block_rollout": True},
            }
            recipe = root / "train.yaml"
            cpu = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
            # A single-device launch can also retain an FSDP training recipe in its full checkpoint.
            for strategy in ("none", "fsdp"):
                config["train"].update(dist_strategy=strategy, output_dir=str(root / strategy))
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                torch.manual_seed(17)
                with patch("train.setup_runtime", return_value=cpu), redirect_stdout(StringIO()):
                    train(["--config", str(recipe)])
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                mp.spawn(_replay, args=(root,), nprocs=2)
            self.assertFalse((root / "none" / "unexpected.json").exists())
            for strategy, backend in REPLAYS:
                report = json.loads((root / strategy / f"{backend}.json").read_text(encoding="utf-8"))
                self.assertEqual(report["runtime"]["world_size"], 2)
                self.assertEqual(report["runtime"]["device_type"], "cpu")
                self.assertEqual(report["runtime"]["sequence_parallel"], backend)
                self.assertEqual(len(report["cases"]), 3)
                self.assertIn("benchmark_two_block_generated_mse", report["metrics"])
