from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from src.runtime import NoOpScaler, RuntimeContext
from train import main


class ResumeOptimizerSettingsTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.enterContext(patch("train.setup_runtime", return_value=rt))
        self.enterContext(redirect_stdout(StringIO()))
        self.settings = {
            "batch_size": 2, "max_steps": 3, "lr": 0.001, "weight_decay": 0.1,
            "warmup_steps": 1, "val_batches": 1, "save_every": 1,
        }
        self.train("source")
        self.source = self.root / "source" / "ckpt_000003.pt"

    def train(self, output, *args, **settings):
        cfg = {
            "model": {"num_frames": 4, "in_channels": 1, "spatial_size": 4, "action_dim": 2,
                      "depth": 1, "hidden_dim": 16, "num_heads": 2},
            "data": {"synthetic_samples": 4},
            "train": {**self.settings, **settings, "output_dir": str(self.root / output)},
            "benchmark": {"enabled": False},
        }
        path = self.root / "train.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        main(["--config", str(path), *args])

    def test_restart_stream_refuses_conflicts_before_rollback(self):
        source = self.root / "source"
        original = {item.name: item.read_bytes() for item in source.iterdir()}
        for option in ("lr", "weight_decay", "warmup_steps"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, f"train.{option}"):
                self.train("source", "--resume", str(source / "ckpt_000001.pt"), max_steps=5, **{option: 0})
            self.assertEqual({item.name: item.read_bytes() for item in source.iterdir()}, original)

    def test_restart_stream_checks_optimizer_and_scheduler_for_conflicts(self):
        for field, value in (("lr", 0.0), ("initial_lr", 0.0), ("weight_decay", 0.0), ("betas", (0.9, 0.999))):
            state = torch.load(self.source, weights_only=True)
            state["optimizer"]["param_groups"][0][field] = value
            path = self.root / "conflict.pt"
            torch.save(state, path)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "AdamW|weight_decay"):
                self.train("fork", "--resume", str(path), max_steps=5)
            self.assertFalse((self.root / "fork").exists())

    def test_old_run_with_stale_yaml_requires_actual_optimizer_settings(self):
        state = torch.load(self.source, weights_only=True)
        state["config"]["train"].update(lr=0, weight_decay=0)
        path = self.root / "stale.pt"
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "train.lr.*train.weight_decay"):
            self.train("fork", "--resume", str(path), max_steps=5, lr=0, weight_decay=0)
        self.train("fork", "--resume", str(path), max_steps=5)
        saved = torch.load(self.root / "fork" / "ckpt_000005.pt", weights_only=True)
        self.assertEqual(saved["config"]["train"]["lr"], self.settings["lr"])
        self.assertEqual(saved["config"]["train"]["weight_decay"], self.settings["weight_decay"])

    def test_restart_stream_accepts_decayed_rate_and_warm_start_can_change_settings(self):
        state = torch.load(self.source, weights_only=True)
        self.assertLess(state["optimizer"]["param_groups"][0]["lr"], self.settings["lr"])
        self.train("resume", "--resume", str(self.source), max_steps=5)
        self.train("fresh", "--init-from", str(self.source), lr=0.0, weight_decay=0.0, max_steps=1)
        for run, step, lr, decay in (("resume", 5, 0.001, 0.1), ("fresh", 1, 0.0, 0.0)):
            state = torch.load(self.root / run / f"ckpt_{step:06d}.pt", weights_only=True)
            self.assertEqual(state["scheduler"]["base_lrs"], [lr])
            self.assertEqual(state["optimizer"]["param_groups"][0]["weight_decay"], decay)
            self.assertEqual(state["config"]["train"]["lr"], lr)
            self.assertEqual(state["config"]["train"]["weight_decay"], decay)
