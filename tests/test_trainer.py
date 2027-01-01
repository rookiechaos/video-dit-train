"""Exercise the programmatic trainer and legacy resume boundary without the CLI."""

import random
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from src.core.runtime import NoOpScaler, RuntimeContext
from src.training.state import TrainingOptions, TrainingState
from src.training.trainer import Trainer


class TrainerTest(TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        torch.manual_seed(111)
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.out = self.root / "fit"
        self.cfg = {
            "model": {"in_channels": 1, "action_dim": 2, "spatial_size": 4, "num_frames": 4,
                      "hidden_dim": 16, "depth": 1, "num_heads": 2, "action_dropout": 0.1},
            "data": {"synthetic_samples": 10},
            "train": {"output_dir": str(self.out), "max_steps": 3, "lr": 0.001, "warmup_steps": 1, "seed": 111,
                      "batch_size": 2, "grad_accum": 2, "val_batches": 1, "log_every": 2, "save_every": 1,
                      "ema_update_every": 1, "resume_mode": "exact"},
        }

    def test_live_state_matches_checkpoint_after_skipped_attempt(self):
        original = deepcopy(self.cfg)
        trainer = Trainer(self.cfg, self.rt)
        self.assertIsNone(trainer.state)
        with patch("torch.nn.utils.clip_grad_norm_", side_effect=[1.0, float("nan"), 1.0]):
            state = trainer.fit()
        self.assertIsInstance(state, TrainingState)
        self.assertIs(trainer.state, state)
        self.assertEqual(self.cfg, original)
        self.assertTrue(state.model.training)
        self.assertEqual((state.step, state.consumed_batches, state.scheduler.last_epoch, state.ema.updates), (3, 6, 2, 2))
        saved = torch.load(self.out / "ckpt_000003.pt", weights_only=True)
        self.assertEqual(saved["step"], state.step)
        self.assertEqual(saved["run_id"], state.run_id)
        self.assertEqual(saved["exact_training"]["consumed_batches"], state.consumed_batches)
        self.assertEqual(saved["validation"]["count"], 2)
        torch.testing.assert_close(state.model.state_dict(), saved["model"], rtol=0, atol=0)
        torch.testing.assert_close(state.ema.ema_model.state_dict(), saved["ema"], rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, "once"):
            trainer.fit()

    def test_legacy_checkpoint_can_continue_and_rebind_validation(self):
        expected = Trainer(self.cfg, self.rt).fit()
        path = self.out / "ckpt_000001.pt"
        saved = torch.load(path, weights_only=True)
        protocol = saved.pop("validation")
        torch.save(saved, path)
        fork = self.root / "fork"
        self.cfg["train"]["output_dir"] = str(fork)
        actual = Trainer(self.cfg, self.rt, options=TrainingOptions(resume=str(path))).fit()
        torch.testing.assert_close(actual.model.state_dict(), expected.model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(actual.ema.ema_model.state_dict(), expected.ema.ema_model.state_dict(), rtol=0, atol=0)
        self.assertEqual(torch.load(fork / "ckpt_000003.pt", weights_only=True)["validation"], protocol)

    def test_changed_validation_fails_before_archiving_or_replacing_output(self):
        Trainer(self.cfg, self.rt).fit()
        path = self.out / "ckpt_000001.pt"
        saved = torch.load(path, weights_only=True)
        tail = self.out / "ckpt_000003.pt"
        contents = tail.read_bytes()
        log = self.out / "metrics.jsonl"
        history = log.read_bytes()
        for changed in ({**saved["validation"], "cases_sha256": "0" * 64}, None):
            with self.subTest(protocol=changed):
                torch.save({**saved, "validation": changed}, path)
                trainer = Trainer(self.cfg, self.rt, options=TrainingOptions(resume=str(path)))
                with self.assertRaisesRegex(ValueError, "validation protocol"):
                    trainer.fit()
                self.assertEqual(tail.read_bytes(), contents)
                self.assertEqual(log.read_bytes(), history)

    def test_programmatic_launch_uses_recipe_and_option_checks(self):
        with self.assertRaisesRegex(ValueError, "resume or init_from"):
            TrainingOptions(resume="old.pt", init_from="new.pt")
        with self.assertRaisesRegex(ValueError, "boolean"):
            TrainingOptions(allow_unverified_splits="false")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            TrainingOptions(profile_steps=True)
        self.cfg["train"]["batch_size"] = False
        with self.assertRaisesRegex(ValueError, "train.batch_size"):
            Trainer(self.cfg, self.rt)
        self.assertFalse(self.out.exists())
