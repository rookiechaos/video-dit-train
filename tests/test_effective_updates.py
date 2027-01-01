from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from src.runtime import NoOpScaler, RuntimeContext
from src.training_loss import compute_loss
from src.xla_optimizer import XlaLRSchedule
from train import main


class EffectiveUpdatesTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(42)
        rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.enterContext(patch("train.setup_runtime", return_value=rt))
        self.enterContext(redirect_stdout(StringIO()))
        self.cfg = {
            "model": {"num_frames": 6, "in_channels": 1, "spatial_size": 4, "action_dim": 2,
                      "depth": 1, "hidden_dim": 16, "num_heads": 2, "action_dropout": 0.25},
            "data": {"synthetic_samples": 4},
            "train": {"batch_size": 2, "lr": 0.001, "weight_decay": 0.0, "warmup_steps": 0, "val_batches": 1},
            "benchmark": {"enabled": True, "num_samples": 2, "context_frames": 2, "prediction_frames": 2,
                          "sampling_steps": 1},
        }
        mask = torch.tensor([True, False]).view(2, 1, 1)
        with patch("src.objectives.flow_matching.sample_action_drop_mask", return_value=mask):
            self.teacher = self.train("teacher", 3)

    def train(self, name, steps):
        recipe = self.root / "config.yaml"
        self.cfg["train"].update(max_steps=steps, output_dir=str(self.root / name))
        recipe.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
        main(["--config", str(recipe)], tpu_worker=True)
        return self.root / name / f"ckpt_{steps:06d}.pt"

    def test_zero_gradient_or_underflow_cannot_qualify_a_student(self):
        teacher = torch.load(self.teacher, weights_only=True)["ema"]
        for mode in ("cfg", "euler"):
            self.cfg["distillation"] = {"mode": mode, "teacher_checkpoint": str(self.teacher)}
            for case in ("zero_gradient", "underflow"):
                self.cfg["train"]["lr"] = 1e-50 if case == "underflow" else 0.001
                with self.subTest(mode=mode, case=case):
                    def loss(*args, **kwargs):
                        objective = compute_loss(*args, **kwargs)
                        return objective * 0 if case == "zero_gradient" else objective

                    with patch("src.training.batch.compute_loss", side_effect=loss):
                        state = torch.load(self.train(f"{mode}_{case}", 1), weights_only=True)
                    self.assertIsNone(state["benchmark"]["best"])
                    self.assertEqual(state["scheduler"]["last_epoch"], 1)
                    self.assertEqual(state["ema_updates"], 1)
                    for key in ("model", "ema"):
                        self.assertEqual(state["action_branch_counts"][key], {"conditional": 0, "null": 0})
                        self.assertEqual(state["sampler_evidence"][f"{key}_updates"], 0)
                    if mode == "euler":
                        torch.testing.assert_close(state["model"], teacher, rtol=0, atol=0)

    def test_device_schedule_uses_current_rate_and_syncs_earlier_coverage_to_ema(self):
        # Exercise the XLA optimizer and schedule on CPU. Only the second device rate is zero.
        self.cfg["train"].update(device="xla", xla_gradient_check="device", ema_update_every=2)
        self.cfg["distillation"] = {"mode": "euler", "teacher_checkpoint": str(self.teacher)}

        def schedule(*args):
            rates = XlaLRSchedule(*args)
            rates.device_rates[1] = 0
            return rates

        with patch("src.training.setup.XlaLRSchedule", side_effect=schedule):
            state = torch.load(self.train("device", 2), weights_only=True)
        self.assertEqual(state["scheduler"]["last_epoch"], 2)
        self.assertEqual(state["ema_updates"], 1)
        for key in ("model", "ema"):
            self.assertEqual(state["action_branch_counts"][key], {"conditional": 2, "null": 0})
            self.assertEqual(state["sampler_evidence"][f"{key}_updates"], 1)
