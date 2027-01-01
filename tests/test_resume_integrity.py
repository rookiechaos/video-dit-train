"""Exercise resume behavior on CPU, including the XLA rate table used on TPUs."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from src.checkpoint import load_checkpoint, read_checkpoint, restore_checkpoint
from src.ema import EMAModel
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext, optimizer_step
from src.training_setup import build_warmup_cosine_scheduler
from src.xla_optimizer import XlaAdamW, XlaLRSchedule
from train import main


class ResumeIntegrityTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.enterContext(patch("train.setup_runtime", return_value=self.rt))
        self.enterContext(redirect_stdout(StringIO()))

    def train(self, name, steps, *args, **settings):
        output = self.root / name
        recipe = self.root / "recipe.yaml"
        recipe.write_text(yaml.safe_dump({
            "model": {"in_channels": 1, "spatial_size": 4, "num_frames": 4, "action_dim": 2,
                      "hidden_dim": 16, "depth": 1, "num_heads": 2},
            "data": {"synthetic_samples": 4},
            "train": {"output_dir": str(output), "lr": 0.001, "warmup_steps": 0, "batch_size": 2,
                      "max_steps": steps, "val_batches": 1, "log_every": 1, "save_every": 1, **settings},
            "benchmark": {"enabled": False},
        }))
        torch.manual_seed(42)
        main(["--config", str(recipe), *args])
        return output / f"ckpt_{steps:06d}.pt"

    def test_missing_ema_rejects_resume_but_allows_an_explicit_model_warm_start(self):
        latest = self.train("source", 2)
        first = latest.with_name("ckpt_000001.pt")
        state = read_checkpoint(first)
        del state["ema"]
        for replacement in ({}, {"ema": {}}, {"ema": None}):
            torch.save({**state, **replacement}, first)
            before = {p.name: p.read_bytes() for p in first.parent.iterdir()}
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, "EMA weights"):
                self.train("source", 3, "--resume", str(first))
            self.assertEqual(before, {p.name: p.read_bytes() for p in first.parent.iterdir()})

        warm = read_checkpoint(self.train("warm", 1, "--init-from", str(first), ema_update_every=2))
        self.assertEqual(warm["ema_initialization"], "model")
        self.assertEqual(warm["ema_updates"], 0)
        torch.testing.assert_close(warm["ema"], state["model"], rtol=0, atol=0)

    def test_extended_schedule_applies_to_first_optimizer_attempt(self):
        parent = self.train("short", 4)
        original = read_checkpoint(parent)
        self.assertAlmostEqual(original["scheduler"]["_last_lr"][0], 0.0001)
        applied = []

        def observe(optimizer, runtime):
            applied.append(optimizer.param_groups[0]["lr"])
            optimizer_step(optimizer, runtime)

        with patch("src.training.optimizer.optimizer_step", side_effect=observe):
            resumed = self.train("resume", 8, "--resume", str(parent))
        full = self.train("full", 8)

        def rates(path):
            return [json.loads(line)["lr"] for line in (path.parent / "metrics.jsonl").read_text().splitlines()]

        self.assertAlmostEqual(applied[0], 0.00055)
        self.assertEqual(applied, rates(full)[4:])
        self.assertEqual(applied, rates(resumed))
        self.assertEqual(read_checkpoint(resumed)["scheduler"], read_checkpoint(full)["scheduler"])

    def test_skipped_attempts_do_not_shift_rebased_xla_rate_table(self):
        with patch("torch.nn.utils.clip_grad_norm_", side_effect=[torch.tensor(1.), torch.tensor(float("inf"))]):
            parent = read_checkpoint(self.train("skip", 2))
        self.assertEqual(parent["scheduler"]["last_epoch"], 1)
        model = CausalVideoDiT(DiTConfig.from_mapping(parent["config"]["model"]))
        ema = EMAModel(model, self.rt)
        optimizer = XlaAdamW(model.parameters(), lr=0.001, betas=(0.9, 0.95))
        scheduler = build_warmup_cosine_scheduler(optimizer, warmup_steps=0, max_steps=8)
        before = parent["scheduler"]["_last_lr"][0]
        config = {**parent["config"]["train"], "max_steps": 8}
        restore_checkpoint(parent, model, ema, optimizer, scheduler, self.rt, train_config=config)
        schedule = XlaLRSchedule(scheduler, 6, self.rt.device)
        expected = 0.001 * scheduler.lr_lambdas[0](1)
        self.assertNotEqual(expected, before)
        self.assertEqual(parent["optimizer"]["param_groups"][0]["lr"], before)
        self.assertEqual(parent["scheduler"]["_last_lr"], [before])
        self.assertEqual(optimizer.param_groups[0]["lr"], expected)
        self.assertEqual(scheduler.get_last_lr(), [expected])
        self.assertEqual(schedule.rates[0], expected)
        schedule.advance(torch.tensor(False))
        self.assertEqual(schedule.sync_host(), 0)
        self.assertAlmostEqual(schedule.rate().item(), expected, places=10)
        schedule.advance(torch.tensor(True))
        schedule.sync_host()
        self.assertEqual(scheduler.last_epoch, 2)
        self.assertEqual(scheduler.get_last_lr(), [0.001 * scheduler.lr_lambdas[0](2)])

    def test_low_level_load_preserves_saved_rate_without_a_training_recipe(self):
        path = self.train("short", 2)
        state = read_checkpoint(path)
        model = CausalVideoDiT(DiTConfig.from_mapping(state["config"]["model"]))
        ema = EMAModel(model, self.rt)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.95))
        scheduler = build_warmup_cosine_scheduler(optimizer, warmup_steps=0, max_steps=4)
        for recipe, expected in (
            (None, state["scheduler"]["_last_lr"][0]),
            ({**state["config"]["train"], "max_steps": 4}, 0.00055),
        ):
            load_checkpoint(str(path), model, ema, optimizer, scheduler, self.rt, train_config=recipe)
            self.assertEqual(scheduler.get_last_lr(), [expected])
            self.assertEqual(optimizer.param_groups[0]["lr"], expected)
