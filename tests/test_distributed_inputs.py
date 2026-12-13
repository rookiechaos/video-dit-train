from contextlib import redirect_stdout
from datetime import timedelta
from functools import partial
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

from src.model import CausalVideoDiT, DiTConfig
from train import main as train


def _train_rank(rank: int, root: Path) -> None:
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    os.chdir(root / str(rank))
    for scenario, expected in (
        ("missing_recipe", "training recipe validation failed on ranks [1]"),
        ("different_topology", "training recipe mismatch"),
        ("different_teacher", "teacher mismatch"),
        ("missing_teacher", "teacher validation failed on ranks [1]"),
        ("different_parent", "initial weights and data loaders mismatch"),
        ("different_resume", "resume checkpoint mismatch"),
        ("different_cache", "training cache mismatch"),
        ("leaked_cache", "training cache validation failed on ranks [1]"),
        ("matching", None),
    ):
        initialize = partial(
            dist.init_process_group, init_method=(root / f"store-{scenario}").as_uri(),
            rank=rank, world_size=2, timeout=timedelta(seconds=30),
        )
        args = ["--config", str(root / f"{scenario}.yaml")]
        if scenario in ("missing_recipe", "different_topology"):
            args[1] = f"{scenario}.yaml"
        if scenario == "different_parent":
            args.extend(["--init-from", "teacher.pt"])
        if scenario == "different_resume":
            args.extend(["--resume", "teacher.pt"])
        with patch.object(dist, "init_process_group", initialize), redirect_stdout(StringIO()):
            try:
                train(args)
            except ValueError as exc:
                if not expected or expected not in str(exc):
                    raise
            else:
                if expected:
                    raise AssertionError(f"Rank {rank} accepted {scenario}")


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is required.")
class DistributedInputTest(unittest.TestCase):
    def test_every_rank_checks_local_teachers_parents_and_cache_before_training(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                probe.listen()
        except PermissionError:
            self.skipTest("Distributed training requires permission to listen on loopback.")
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            root = Path(directory).resolve()
            model = {"in_channels": 1, "action_dim": 2, "action_dropout": 0.0, "spatial_size": 4,
                     "num_frames": 4, "hidden_dim": 16, "depth": 1, "num_heads": 2}
            for rank in range(2):
                local = root / str(rank)
                local.mkdir()
                weights = CausalVideoDiT(DiTConfig.from_mapping(model)).state_dict()
                weights["unpatch.weight"].fill_(rank + 1)
                torch.save({"step": 1, "model": weights, "config": {"model": model}}, local / "teacher.pt")
                recipe = {
                    "model": model, "data": {"data_dir": "matching"},
                    "train": {"batch_size": 1, "max_steps": 1, "lr": 0.001,
                              "output_dir": str(root / "runs" / "config")},
                }
                if rank == 0:
                    (local / "missing_recipe.yaml").write_text(yaml.safe_dump(recipe))
                else:
                    recipe["train"].update(sequence_parallel="ring", sequence_parallel_size=2)
                (local / "different_topology.yaml").write_text(yaml.safe_dump(recipe))
                for scenario in ("matching", "different_cache", "leaked_cache"):
                    cache = local / scenario
                    splits = {}
                    for split, start in (("train", 0), ("val", 2)):
                        (cache / split).mkdir(parents=True)
                        entries = [{"episode_index": start + i} for i in range(2)]
                        splits[split] = {"episodes": entries, "episode_count": len(entries)}
                        for i, entry in enumerate(entries):
                            value = start + i
                            if rank and split == "train":
                                value += {"matching": 0, "different_cache": 10, "leaked_cache": 2}[scenario]
                            torch.save({**entry, "latent": torch.full((1, 4, 4, 4), float(value)),
                                        "action": torch.zeros(4, 2)}, cache / split / f"clip_{i}.pt")
                    (cache / "cache_manifest.json").write_text(json.dumps({"schema_version": 1, "splits": splits}))
            shutil.copyfile(root / "0/teacher.pt", root / "0/only-here.pt")
            for scenario in ("matching", "different_cache", "leaked_cache", "different_teacher",
                             "missing_teacher", "different_parent", "different_resume"):
                config = {
                    "model": model, "data": {"data_dir": scenario if (root / "0" / scenario).exists() else "matching"},
                    "train": {"batch_size": 1, "max_steps": 1, "val_batches": 1, "lr": 0.001,
                              "output_dir": str(root / "runs" / scenario)},
                }
                if scenario.endswith("teacher"):
                    config["distillation"] = {
                        "teacher_checkpoint": "teacher.pt" if scenario == "different_teacher" else "only-here.pt",
                        "teacher_weights": "model",
                    }
                (root / f"{scenario}.yaml").write_text(yaml.safe_dump(config))
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                mp.spawn(_train_rank, args=(root,), nprocs=2)
            self.assertEqual(list((root / "runs").iterdir()), [root / "runs/matching"])
            state = torch.load(root / "runs/matching/ckpt_000001.pt", weights_only=True)
            self.assertTrue(state["cache_provenance"]["verified"])
