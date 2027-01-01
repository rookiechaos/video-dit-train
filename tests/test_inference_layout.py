"""Regression tests for the inference API and its history-cache branches."""

from unittest import TestCase
from unittest.mock import patch

import torch

from src import guidance as legacy_guidance
from src import sampling as legacy_sampling
from src.inference import guidance, sampling
from src.inference.kv_cache import TemporalKVCache
from src.models.dit import CausalVideoDiT, DiTConfig


class InferenceLayoutTest(TestCase):
    def test_old_and_new_entry_points_share_one_implementation(self):
        for name in legacy_guidance.__all__:
            self.assertIs(getattr(legacy_guidance, name), getattr(guidance, name))
        for name in legacy_sampling.__all__:
            if name == "_cached_velocity":
                self.assertIs(legacy_sampling._cached_velocity, guidance.cached_velocity)
            else:
                self.assertIs(getattr(legacy_sampling, name), getattr(sampling, name))

    @torch.no_grad()
    def test_guidance_prefills_once_per_required_branch(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(33)
        model = CausalVideoDiT(DiTConfig(
            spatial_size=4, in_channels=1, num_frames=5, hidden_dim=16, depth=1, num_heads=2, action_dim=2,
        )).eval()
        model.unpatch.weight.normal_(std=0.1)
        context = torch.randn(2, 1, 2, 4, 4)
        actions = torch.randn(2, 5, 2)
        noise = torch.randn(2, 1, 3, 4, 4)
        initial = noise.clone()
        for scale, required in ((None, [None]), (0.0, [True]), (1.0, [False]), (2.5, [True, False])):
            with self.subTest(scale=scale):
                expected = sampling.forecast_latents(
                    model, context, actions, noise, 4, torch.float32, guidance_scale=scale,
                )
                with patch.object(model, "prefill_history", wraps=model.prefill_history) as prefill:
                    actual = legacy_sampling.forecast_latents(
                        model, context, actions, noise, 4, torch.float32, guidance_scale=scale, kv_cache=True,
                    )
                branches = [call.kwargs["action_drop_mask"] for call in prefill.call_args_list]
                self.assertEqual([None if m is None else bool(m.all()) for m in branches], required)
                torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-6)
                self.assertTrue(torch.equal(noise, initial))
        prefix = model.prefill_history(context, actions[:, :2])
        self.assertIsInstance(prefix, TemporalKVCache)
        self.assertEqual(prefix.frames, 2)
