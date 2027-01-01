"""Regression coverage for active temporal lags and paired action evidence."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from src.distillation import load_velocity_distillation
from src.model import DiTConfig
from src.noise import SamplerAlignedNoise
from src.runtime import NoOpScaler, RuntimeContext
from src.training_objectives import temporal_delta_loss
from train import main


class SupervisedObjectivesTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.enterContext(patch("train.setup_runtime", return_value=self.rt))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(42)
        self.cfg = {
            "model": {"num_frames": 4, "in_channels": 1, "spatial_size": 4, "action_dim": 2,
                      "depth": 1, "hidden_dim": 16, "num_heads": 2, "action_dropout": 0.0},
            "data": {"synthetic_samples": 4},
            "train": {"batch_size": 2, "grad_accum": 2, "seed": 42, "lr": 0.001,
                      "warmup_steps": 0, "val_batches": 1, "log_every": 1},
            "benchmark": {"enabled": False, "num_samples": 2, "context_frames": 2, "prediction_frames": 2,
                          "sampling_steps": 1},
        }

    def train(self, name, steps=1):
        recipe = self.root / "train.yaml"
        self.cfg["train"].update(max_steps=steps, output_dir=str(self.root / name))
        recipe.write_text(yaml.safe_dump(self.cfg))
        main(["--config", str(recipe)])
        return self.root / name / f"ckpt_{steps:06d}.pt"

    def test_rejects_lags_without_pairs_before_creating_run(self):
        self.cfg["train"].update(df_sampler_match_prob=1.0, temporal_delta_weight=1000.0)
        for prediction, lags in ((2, [2, 3]), (2, [1, 2]), (1, [1])):
            self.cfg["benchmark"]["prediction_frames"] = prediction
            self.cfg["train"]["temporal_delta_lags"] = lags
            with self.subTest(lags=lags), self.assertRaisesRegex(ValueError, "temporal_delta_lags.*supervised window"):
                self.train("invalid")
            self.assertFalse((self.root / "invalid").exists())
        self.cfg["train"]["temporal_delta_weight"] = 0.0
        self.assertTrue(self.train("disabled").is_file())

    def test_mixed_windows_log_actual_pair_counts_and_unweighted_loss(self):
        self.cfg["train"].update(df_sampler_match_prob=0.5, temporal_delta_weight=0.25, temporal_delta_lags=[2, 1])
        apply_noise = SamplerAlignedNoise.apply
        losses = []

        def mixed(sampler, t):
            return apply_noise(sampler, t, selected=torch.tensor([True, False]))

        def record(*args, **kwargs):
            loss = temporal_delta_loss(*args, **kwargs)
            losses.append(loss.detach())
            return loss

        with (
            patch.object(SamplerAlignedNoise, "apply", mixed),
            patch("src.objectives.flow_matching.temporal_delta_loss", side_effect=record),
        ):
            path = self.train("mixed")
        metrics = json.loads((path.parent / "metrics.jsonl").read_text())
        # For each microbatch the full clip has two lag-2 and three lag-1 pairs.
        # The aligned clip adds only a lag-1 pair.
        self.assertEqual(metrics["temporal_delta_pair_counts"], [4, 8])
        self.assertEqual(len(losses), 2)
        self.assertGreater(metrics["temporal_delta_loss"], 0)
        self.assertAlmostEqual(metrics["temporal_delta_loss"], torch.stack(losses).mean().item(), places=5)

    def test_paired_flow_qualifies_both_branches_for_benchmark_and_teacher(self):
        self.cfg["train"].update(counterfactual_pair_prob=1.0, counterfactual_weight=0.0, ema_update_every=2)
        self.cfg["model"]["action_dropout"] = 0.999
        self.cfg["benchmark"]["enabled"] = True
        dropped = torch.ones((2, 1, 1), dtype=torch.bool)
        with patch("src.objectives.flow_matching.sample_action_drop_mask", return_value=dropped):
            path = self.train("pairs", 3)
        state = torch.load(path, weights_only=True)
        self.assertEqual(state["action_branch_counts"], {
            "model": {"conditional": 24, "null": 12},
            "ema": {"conditional": 16, "null": 8},
        })
        self.assertIsNotNone(state["benchmark"]["best"])
        for key in ("model", "ema"):
            teacher = load_velocity_distillation(
                {"mode": "cfg", "teacher_checkpoint": str(path), "teacher_weights": key},
                DiTConfig.from_mapping(self.cfg["model"]), self.rt,
            )
            self.assertIsNotNone(teacher)

    def test_only_selected_microbatches_in_successful_updates_count(self):
        self.cfg["train"]["counterfactual_pair_prob"] = 0.5
        with patch("torch.nn.utils.clip_grad_norm_", side_effect=[float("nan"), 1.0]):
            path = self.train("skip", 2)
        records = [json.loads(s) for s in (path.parent / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([r["counterfactual_pair_fraction"] for r in records], [0.5, 0.5])
        # Only the second step counts, with four primary clips and one pair of batches.
        counts = torch.load(path, weights_only=True)["action_branch_counts"]
        for key in ("model", "ema"):
            self.assertEqual(counts[key], {"conditional": 8, "null": 0})
        self.cfg["train"]["lr"] = 0.0
        frozen = torch.load(self.train("zero_lr"), weights_only=True)
        for key in ("model", "ema"):
            self.assertEqual(frozen["action_branch_counts"][key], {"conditional": 0, "null": 0})

    def test_null_only_training_cannot_enable_paired_actions(self):
        self.cfg["train"]["counterfactual_pair_prob"] = 1.0
        self.cfg["model"]["action_dropout"] = 1.0
        with self.assertRaisesRegex(ValueError, "counterfactual_pair_prob.*action_dropout"):
            self.train("invalid")
        self.assertFalse((self.root / "invalid").exists())
