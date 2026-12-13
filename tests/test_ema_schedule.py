import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.checkpoint import read_checkpoint, restore_checkpoint, save_checkpoint
from src.ema import EMAModel
from src.runtime import NoOpScaler, RuntimeContext
from src.training_loss import evaluate_val_loss


class EMAScheduleTest(unittest.TestCase):
    def setUp(self):
        self.cpu = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.zero_()

    def test_invalid_decay_cannot_create_a_frozen_or_corrupt_ema(self):
        for decay in (1.0, -1.0, float("nan"), float("inf")):
            with self.subTest(decay=decay), self.assertRaisesRegex(ValueError, "ema_decay"):
                EMAModel(self.model, self.cpu, decay=decay, warmup_steps=0)

    def test_long_half_life_keeps_nonzero_updates_when_decay_rounds_to_one(self):
        xla = RuntimeContext(torch.device("cpu"), "xla", torch.float32, NoOpScaler(), False, "xla", 0, 0, 1)
        for rt in (self.cpu, xla):
            with self.subTest(runtime=rt.device_type), torch.no_grad():
                self.model.weight.zero_()
                ema = EMAModel(self.model, rt, half_life_clips=1e20)
                self.model.weight.fill_(1)
                finite = torch.tensor(True) if rt is xla else None
                ema.update(self.model, 1, rt, finite=finite, global_batch_clips=2)
                actual = ema.ema_model.weight.item()
                self.assertTrue(math.isclose(actual, -math.expm1(-math.log(2) * 2e-20), rel_tol=1e-6))
                self.assertEqual(int(ema.updates), 1)
                with self.assertRaisesRegex(ValueError, "too small for FP32"):
                    EMAModel(self.model, rt, half_life_clips=1e100)

    def test_validation_uses_the_unchanged_ema_branch_until_it_updates(self):
        class BranchProbe(torch.nn.Module):
            def forward(self, latent, timesteps, actions, action_drop_mask=None):
                self.null_only = action_drop_mask is not None and bool(action_drop_mask.all())
                return torch.zeros_like(latent)

        batch = {"latent": torch.zeros(2, 1, 4, 2, 2), "action": torch.ones(2, 4, 2)}
        for null_only in (True, False):
            model = BranchProbe()
            ema = EMAModel(model, self.cpu, update_every=2)
            ema.initial_dropout = float(null_only)
            for step in (1, 2):
                ema.update(model, step, self.cpu)
                evaluate_val_loss(model, ema, [batch], self.cpu, 0.0, 0.0, unconditional=not null_only)
                self.assertEqual(model.null_only, not null_only)
                self.assertEqual(ema.ema_model.null_only, null_only if step == 1 else not null_only)

    def test_device_finite_gate_matches_host_clock_across_skips(self):
        xla = RuntimeContext(torch.device("cpu"), "xla", torch.float32, NoOpScaler(), False, "xla", 0, 0, 1)
        host_ema = EMAModel(self.model, self.cpu, update_every=3, half_life_clips=10)
        device_ema = EMAModel(self.model, xla, update_every=3, half_life_clips=10)
        with torch.no_grad():
            self.model.weight.fill_(10)
        attempts = ((4, True), (10, False), (6, True), (4, True), (6, True), (10, False), (3, True), (10, False), (7, True))
        for step, (clips, finite) in enumerate(attempts, 1):
            if finite:
                host_ema.update(self.model, step, self.cpu, global_batch_clips=clips)
            device_ema.update(self.model, step, xla, finite=torch.tensor(finite), global_batch_clips=clips)
            self.assertEqual(host_ema.schedule_state_dict(), device_ema.schedule_state_dict())
            self.assertEqual(host_ema.updates, int(device_ema.updates))
            torch.testing.assert_close(host_ema.state_dict(), device_ema.state_dict())
            if step in (3, 6):
                self.assertAlmostEqual(host_ema.ema_model.weight.item(), 5.0)
        self.assertAlmostEqual(host_ema.ema_model.weight.item(), 8.75)
        self.assertEqual(host_ema.updates, 2)

    def test_checkpoint_resume_preserves_samples_pending_until_cadence(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        ema = EMAModel(self.model, self.cpu, update_every=3, half_life_clips=8)
        ema.update(self.model, 1, self.cpu, global_batch_clips=3)
        ema.update(self.model, 2, self.cpu, global_batch_clips=2)
        with TemporaryDirectory(prefix="ema-clock-checkpoint-") as staging:
            path = Path(staging) / "checkpoint.pt"
            save_checkpoint(path, self.model, ema, optimizer, scheduler, self.cpu, 2, {})
            saved = read_checkpoint(path)
            self.assertEqual(saved["ema_schedule"]["pending_clips"], 5)
            self.assertEqual(set(saved["ema"]), {"weight"})
            resumed = EMAModel(self.model, self.cpu, update_every=3, half_life_clips=8)
            self.assertEqual(restore_checkpoint(saved, self.model, resumed, optimizer, scheduler, self.cpu), 2)
            mismatched = EMAModel(self.model, self.cpu, update_every=3, half_life_clips=9)
            with self.assertRaisesRegex(ValueError, "same ema_half_life_clips"):
                restore_checkpoint(saved, self.model, mismatched, optimizer, scheduler, self.cpu)

        with torch.no_grad():
            self.model.weight.fill_(10)
        resumed.update(self.model, 3, self.cpu, global_batch_clips=3)
        self.assertAlmostEqual(resumed.ema_model.weight.item(), 5.0)
        self.assertEqual(resumed.schedule_state_dict()["pending_clips"], 0)

    def test_legacy_checkpoint_has_no_sample_decay_clock(self):
        ordinary = EMAModel(self.model, self.cpu)
        self.assertIsNone(ordinary.schedule_state_dict())
        sampled = EMAModel(self.model, self.cpu, update_every=3, half_life_clips=8)
        sampled.update(self.model, 1, self.cpu, global_batch_clips=3)
        sampled.load_schedule_state_dict(None)
        self.assertEqual(sampled.schedule_state_dict()["pending_clips"], 0)


if __name__ == "__main__":
    unittest.main()
