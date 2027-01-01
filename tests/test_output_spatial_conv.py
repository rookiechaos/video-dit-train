from dataclasses import asdict, replace
import unittest

import torch

from src.model import CausalVideoDiT, DiTConfig
from src.scaling import count_model_parameters


class OutputSpatialConvTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.cfg = DiTConfig(
            in_channels=2, spatial_size=4, patch_size=2, num_frames=4,
            hidden_dim=16, depth=1, num_heads=2, action_dim=2,
        )
        torch.manual_seed(31)
        self.base = CausalVideoDiT(self.cfg).eval()
        torch.manual_seed(31)
        self.model = CausalVideoDiT(replace(self.cfg, output_spatial_conv=True)).eval()
        self.x = torch.randn(2, 2, 4, 4, 4)
        self.actions = torch.randn(2, 4, 2)
        self.times = torch.tensor([[0., 0., .4, .8], [0., 0., .9, .3]])

    def test_legacy_checkpoint_and_strict_opt_in(self):
        legacy = asdict(self.cfg)
        del legacy["output_spatial_conv"]
        restored = CausalVideoDiT(DiTConfig.from_mapping(legacy))
        self.assertIsNone(restored.output_spatial_conv)
        self.assertNotIn("output_spatial_conv.weight", self.base.state_dict())
        restored.load_state_dict(self.base.state_dict(), strict=True)
        for value in ("false", "true", 1, 0, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "output_spatial_conv"):
                DiTConfig.from_mapping({**legacy, "output_spatial_conv": value})
        enabled = DiTConfig.from_mapping({**legacy, "output_spatial_conv": True})
        self.assertEqual(count_model_parameters(enabled), count_model_parameters(self.cfg) + 9 * self.cfg.in_channels**2)
        CausalVideoDiT(enabled).load_state_dict(self.model.state_dict(), strict=True)
        with self.assertRaisesRegex(RuntimeError, "output_spatial_conv.weight"):
            self.model.load_state_dict(self.base.state_dict(), strict=True)
        with self.assertRaisesRegex(RuntimeError, "output_spatial_conv.weight"):
            restored.load_state_dict(self.model.state_dict(), strict=True)

    def test_zero_residual_preserves_predictions_and_backpropagates(self):
        for name, param in self.base.named_parameters():
            torch.testing.assert_close(param, self.model.get_parameter(name), rtol=0, atol=0)
        # A nonzero projection makes both the output and the new gradients observable.
        with torch.no_grad():
            self.base.unpatch.weight.normal_(std=.1)
            self.model.unpatch.weight.copy_(self.base.unpatch.weight)
        baseline = self.base(self.x, self.times, self.actions)
        actual = self.model(self.x, self.times, self.actions)
        self.assertGreater(baseline.abs().max().item(), 0)
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        baseline.square().mean().backward()
        actual.square().mean().backward()
        torch.testing.assert_close(self.model.unpatch.weight.grad, self.base.unpatch.weight.grad)
        grad = self.model.output_spatial_conv.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_residual_crosses_patch_edges_within_each_frame(self):
        self.model.unpatch.weight.normal_(std=.1)
        self.base.unpatch.weight.copy_(self.model.unpatch.weight)
        # Shift channel zero one pixel right, including across the seam at column two.
        self.model.output_spatial_conv.weight[1, 0, 1, 0] = 1
        expected = self.base(self.x, self.times, self.actions)
        self.assertGreater(expected[:, 0, :, :, 1].abs().max().item(), 0)
        expected[:, 1, :, :, 1:] += expected[:, 0, :, :, :-1]
        actual = self.model(self.x, self.times, self.actions)
        torch.testing.assert_close(actual, expected)

    @torch.no_grad()
    def test_active_conv_preserves_causality_and_cached_predictions(self):
        self.model.blocks[0].adaLN[-1].weight.normal_(std=.1)
        self.model.unpatch.weight.normal_(std=.1)
        self.model.output_spatial_conv.weight.normal_(std=.1)
        expected = self.model(self.x, self.times, self.actions)
        altered = self.x.clone()
        altered[:, :, -1] += 5
        actual = self.model(altered, self.times, self.actions)
        torch.testing.assert_close(actual[:, :, :-1], expected[:, :, :-1])
        self.assertGreater((actual[:, :, -1] - expected[:, :, -1]).abs().max().item(), 1e-3)
        cache = self.model.prefill_history(self.x[:, :, :2], self.actions[:, :2])
        cached = self.model.forward_with_history_cache(self.x[:, :, 2:], self.times[:, 2:], self.actions[:, 2:], cache)
        torch.testing.assert_close(cached, expected[:, :, 2:], rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
