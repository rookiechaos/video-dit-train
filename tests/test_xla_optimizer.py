import copy
import unittest
from unittest.mock import Mock, patch

import torch

from src.ema import EMAModel
from src.runtime import NoOpScaler, RuntimeContext
from src.xla_optimizer import XlaAdamW, XlaLRSchedule
from src.xla_profile import XLAProfile
from train import build_warmup_cosine_scheduler


class DeviceGradientCheckTest(unittest.TestCase):
    def test_profile_counts_only_successful_measured_updates_and_reads_at_boundaries(self):
        rt = RuntimeContext(torch.device("cpu"), "xla", torch.float32, NoOpScaler(), False, "xla", 0, 0, 1)
        counters = {"CompileTime": None, "TransferFromDeviceTime": None}
        for device_guard in (False, True):
            for flags in ((False, False), (True, False), (True, True)):
                with (
                    self.subTest(device_guard=device_guard, flags=flags),
                    patch("src.xla_profile._metric_totals", return_value=counters),
                    patch("src.xla_profile.sync_device"),
                ):
                    param = torch.nn.Parameter(torch.ones(1))
                    optimizer = torch.optim.AdamW([param], lr=0.001)
                    scheduler = build_warmup_cosine_scheduler(optimizer, warmup_steps=1, max_steps=8)
                    schedule = XlaLRSchedule(scheduler, 3, rt.device) if device_guard else None
                    count = Mock(side_effect=lambda: int(schedule.updates.item()) if schedule else scheduler.last_epoch)
                    profile = XLAProfile(1, 2, rt, count)
                    for finite in (True, *flags):
                        profile.begin_step()
                        if schedule is not None:
                            schedule.advance(torch.tensor(finite))
                        elif finite:
                            param.grad = torch.ones_like(param)
                            optimizer.step()
                            scheduler.step()
                        profile.end_step()
                    report = profile.report(tokens_per_update=512)
                    self.assertEqual(count.call_count, 2)
                    self.assertEqual(report["measured_steps"], 2)
                    self.assertEqual(report["successful_updates"], sum(flags))
                    self.assertEqual(report["skipped_updates"], 2 - sum(flags))
                    self.assertEqual(report["valid_for_comparison"], all(flags))
                    rate = report["effective_tokens_per_sec"]
                    self.assertAlmostEqual(rate * report["training_wall_ms"] / 1000, 512 * sum(flags))
                    self.assertEqual(report["training_tokens_per_sec"], rate if all(flags) else None)

    def test_finite_steps_match_host_and_invalid_steps_preserve_state(self):
        torch.manual_seed(17)
        host_model = torch.nn.Linear(3, 2)
        device_model = copy.deepcopy(host_model)
        host = torch.optim.AdamW(host_model.parameters(), lr=3e-4, betas=(0.9, 0.95), foreach=False)
        device = XlaAdamW(device_model.parameters(), lr=3e-4, betas=(0.9, 0.95), foreach=False)
        host_lr = build_warmup_cosine_scheduler(host, warmup_steps=3, max_steps=8)
        device_lr = build_warmup_cosine_scheduler(device, warmup_steps=3, max_steps=8)
        schedule = XlaLRSchedule(device_lr, 8, torch.device("cpu"))
        rt = RuntimeContext(torch.device("cpu"), "xla", torch.float32, NoOpScaler(), False, "xla", 0, 0, 1)
        host_ema = EMAModel(host_model, rt, warmup_steps=3, update_every=2)
        device_ema = EMAModel(device_model, rt, warmup_steps=3, update_every=2)

        for step in range(1, 9):
            invalid = step in (1, 4, 8)
            applied_lr = host.param_groups[0]["lr"]
            for p, q in zip(host_model.parameters(), device_model.parameters(), strict=True):
                gradient = torch.full_like(p, float("nan") if step == 1 else float("inf")) if invalid else torch.randn_like(p)
                p.grad = gradient.clone()
                q.grad = gradient.clone()

            # The training loop decides after clipping. An invalid norm can leave NaNs in the gradients.
            norm = torch.nn.utils.clip_grad_norm_(device_model.parameters(), 1.0)
            finite = torch.isfinite(norm)
            device.step_if_finite(finite, schedule.rate())
            schedule.advance(finite)
            device_ema.update(device_model, step, rt, finite=finite)

            if not invalid:
                torch.nn.utils.clip_grad_norm_(host_model.parameters(), 1.0)
                host.step()
                host_lr.step()
                host_ema.update(host_model, step, rt)
            updates = schedule.sync_host()
            self.assertEqual(schedule.rates[updates - int(not invalid)], applied_lr)

            self.assertEqual(device_lr.state_dict(), host_lr.state_dict())
            self.assertEqual(device.param_groups[0]["lr"], host.param_groups[0]["lr"])
            torch.testing.assert_close(device_model.state_dict(), host_model.state_dict(), rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(device_ema.state_dict(), host_ema.state_dict(), rtol=1e-6, atol=1e-7)
            for p, q in zip(host_model.parameters(), device_model.parameters(), strict=True):
                expected_state = host.state[p] or {
                    "step": torch.zeros(()), "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p),
                }
                torch.testing.assert_close(device.state[q], expected_state, rtol=1e-6, atol=1e-7)

    def test_device_table_uses_the_prepared_optimizer_rate_without_an_extra_step(self):
        parameter = torch.nn.Parameter(torch.ones(2))
        host = torch.optim.AdamW([parameter], lr=3e-4, foreach=False)
        scheduler = build_warmup_cosine_scheduler(host, warmup_steps=1, max_steps=6)
        for _ in range(3):
            parameter.grad = torch.ones_like(parameter)
            host.step()
            scheduler.step()

        resumed_parameter = torch.nn.Parameter(parameter.detach().clone())
        device = XlaAdamW([resumed_parameter], lr=3e-4, foreach=False)
        resumed = build_warmup_cosine_scheduler(device, warmup_steps=1, max_steps=10)
        device.load_state_dict(copy.deepcopy(host.state_dict()))
        resumed.load_state_dict(scheduler.state_dict())
        schedule = XlaLRSchedule(resumed, 4, torch.device("cpu"))
        self.assertAlmostEqual(schedule.rate().item(), host.param_groups[0]["lr"], places=10)

        for finite in (False, True):
            resumed_parameter.grad = torch.ones_like(resumed_parameter)
            flag = torch.tensor(finite)
            device.step_if_finite(flag, schedule.rate())
            schedule.advance(flag)

        schedule.sync_host()
        self.assertEqual(resumed.last_epoch, scheduler.last_epoch + 1)
        self.assertEqual(resumed.get_last_lr(), [resumed.base_lrs[0] * resumed.lr_lambdas[0](4)])
        self.assertEqual(device.state[resumed_parameter]["step"].item(), 4)


if __name__ == "__main__":
    unittest.main()
