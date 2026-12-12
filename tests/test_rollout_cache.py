from functools import partial
import unittest

import torch

from src.history_training import StudentRollout
from src.model import CausalVideoDiT, DiTConfig
from src.noise import SamplerAlignedNoise
from src.sampling import forecast_latents, rollout_cached_blocks


class RolloutCacheTest(unittest.TestCase):
    def setUp(self):
        cfg = DiTConfig(
            in_channels=2, spatial_size=4, patch_size=2, num_frames=8,
            hidden_dim=32, depth=2, num_heads=4, action_dim=2,
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(17)
            self.model = CausalVideoDiT(cfg).eval()
            # Exercise attention and conditioning through the zero-initialized layers.
            for block in self.model.blocks:
                torch.nn.init.normal_(block.adaLN[-1].weight, std=0.1)
                torch.nn.init.normal_(block.adaLN[-1].bias, std=0.1)
            torch.nn.init.normal_(self.model.final_adaLN[-1].weight, std=0.1)
            torch.nn.init.normal_(self.model.unpatch.weight, std=0.1)
            self.model.pos_temporal.mul_(5.0)
            self.model.a_embedder.null_action.fill_(0.3)
            self.latents = torch.randn(2, 2, 8, 4, 4)
            self.actions = torch.randn(2, 8, 2)
            self.future_times = torch.tensor([[0.8, 0.3], [0.4, 0.9]])
            self.drop_mask = torch.tensor([False, True]).view(2, 1, 1)

    @torch.no_grad()
    def test_append_matches_full_prefill_and_causal_forward(self):
        cache = self.model.prefill_history(
            self.latents[:, :, :2], self.actions[:, :2], action_drop_mask=self.drop_mask,
        )
        initial = cache
        for start, end in ((2, 5), (5, 6)):
            cache = self.model.append_history(self.latents[:, :, start:end], self.actions[:, start:end], cache)
            full = self.model.prefill_history(
                self.latents[:, :, :end], self.actions[:, :end], action_drop_mask=self.drop_mask,
            )
            self.assertEqual(cache.frames, end)
            self.assertEqual(full.frames, cache.frames)
            for cached_layer, full_layer in zip(cache.layers, full.layers, strict=True):
                for cached_tensor, full_tensor in zip(cached_layer, full_layer, strict=True):
                    torch.testing.assert_close(cached_tensor, full_tensor, rtol=1e-5, atol=1e-6)

        self.assertEqual(initial.frames, 2)
        for cached_layer, initial_layer in zip(cache.layers, initial.layers, strict=True):
            for cached_tensor, initial_tensor in zip(cached_layer, initial_layer, strict=True):
                torch.testing.assert_close(cached_tensor[..., :2, :], initial_tensor, rtol=0, atol=0)

        expected = self.model(
            self.latents, torch.cat((torch.zeros(2, 6), self.future_times), dim=1), self.actions,
            action_drop_mask=self.drop_mask,
        )[:, :, 6:]
        actual = self.model.forward_with_history_cache(
            self.latents[:, :, 6:], self.future_times, self.actions[:, 6:], cache,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    @torch.no_grad()
    def test_future_latents_actions_and_timesteps_cannot_affect_earlier_queries(self):
        cache = self.model.prefill_history(self.latents[:, :, :2], self.actions[:, :2])
        cache = self.model.append_history(self.latents[:, :, 2:4], self.actions[:, 2:4], cache)
        baseline = self.model(self.latents[:, :, 4:6], self.future_times, self.actions[:, 4:6], history_cache=cache)
        altered_latents = self.latents[:, :, 4:6].clone()
        altered_latents[:, :, 1] += 5
        altered_actions = self.actions[:, 4:6].clone()
        altered_actions[:, 1] -= 9
        altered_times = self.future_times.clone()
        altered_times[:, 1] = 0.1
        altered = self.model(altered_latents, altered_times, altered_actions, history_cache=cache)
        torch.testing.assert_close(altered[:, :, 0], baseline[:, :, 0], rtol=1e-6, atol=1e-7)
        self.assertGreater((altered[:, :, 1] - baseline[:, :, 1]).abs().max().item(), 1e-4)

    @torch.no_grad()
    def test_cached_euler_rollout_matches_recomputed_prefixes(self):
        context = self.latents[:, :, :3]
        noise = self.latents[:, :, 3:]
        history = context
        blocks = []
        for start in range(3, 8, 2):
            end = min(start + 2, 8)
            block = forecast_latents(self.model, history, self.actions[:, :end], self.latents[:, :, start:end],
                                     4, torch.float32)
            history = torch.cat((history, block), dim=2)
            blocks.append(block)
        actual = rollout_cached_blocks(self.model, context, self.actions, noise, 4, torch.float32, block_frames=2)
        torch.testing.assert_close(actual, torch.cat(blocks, dim=2), rtol=1e-5, atol=1e-6)

    def test_second_block_backward_keeps_history_detached(self):
        self.model.train()
        for grad_checkpoint in (False, True):
            with self.subTest(grad_checkpoint=grad_checkpoint):
                self.model.cfg.grad_checkpoint = grad_checkpoint
                self.model.zero_grad(set_to_none=True)
                clean = self.latents[:, :, :2].clone().requires_grad_()
                first_input = self.latents[:, :, 2:4].clone().requires_grad_()
                second_input = self.latents[:, :, 4:6].clone().requires_grad_()
                prefix = self.model.prefill_history(clean, self.actions[:, :2], action_drop_mask=self.drop_mask)
                first = self.model(first_input, self.future_times, self.actions[:, 2:4], history_cache=prefix)
                history = self.model.append_history(first, self.actions[:, 2:4], prefix)
                second = self.model(second_input, self.future_times, self.actions[:, 4:6], history_cache=history)

                second.square().mean().backward()
                self.assertIsNone(clean.grad)
                self.assertIsNone(first_input.grad)
                self.assertGreater(second_input.grad.abs().sum().item(), 0)
                for layer in history.layers:
                    for tensor in layer:
                        self.assertFalse(tensor.requires_grad)
                        self.assertIsNone(tensor.grad_fn)
                temporal_grad = self.model.blocks[0].attn_t.qkv.weight.grad
                self.assertTrue(torch.isfinite(temporal_grad).all())
                self.assertGreater(temporal_grad.abs().sum().item(), 0)

    def test_three_block_student_rolls_in_two_detached_blocks(self):
        self.model.train()
        generator = torch.Generator(device="cpu").manual_seed(40)
        reference_rng = torch.Generator(device="cpu")
        reference_rng.set_state(generator.get_state())
        sampler = SamplerAlignedNoise(1.0, context_frames=6, prediction_frames=2, sampling_steps=4)
        rollout = StudentRollout(sampler, generator, torch.float32, blocks=3)
        latents = self.latents.clone().requires_grad_()
        cache = rollout.history_cache(self.model, latents, self.actions)
        self.assertEqual(cache.frames, 6)
        self.assertTrue(self.model.training)

        torch.rand(latents.shape[0], generator=reference_rng, device="cpu")
        self.model.eval()
        predict = partial(self.model, action_drop_mask=cache.action_drop_mask)
        with torch.no_grad():
            history = latents[:, :, :2]
            for start in (2, 4):
                end = start + 2
                noise = torch.randn(latents[:, :, start:end].shape, generator=reference_rng)
                block = forecast_latents(predict, history, self.actions[:, :end], noise, 4, torch.float32)
                history = torch.cat((history, block), dim=2)
            reference = self.model.prefill_history(history, self.actions[:, :6], action_drop_mask=cache.action_drop_mask)
        for actual_layer, expected_layer in zip(cache.layers, reference.layers, strict=True):
            for actual, expected in zip(actual_layer, expected_layer, strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                self.assertFalse(actual.requires_grad)

        self.model.train()
        self.model(latents[:, :, 6:], self.future_times, self.actions[:, 6:], history_cache=cache).square().mean().backward()
        self.assertEqual(latents.grad[:, :, :6].abs().sum().item(), 0)
        self.assertGreater(latents.grad[:, :, 6:].abs().sum().item(), 0)

    def test_cache_enforces_capacity_and_conditioning(self):
        cache = self.model.prefill_history(
            self.latents[:, :, :2], self.actions[:, :2], action_drop_mask=self.drop_mask,
        )
        with self.assertRaisesRegex(ValueError, "aligned actions"):
            self.model.append_history(self.latents[:, :, 2:4], self.actions[:, 2:3], cache)
        with self.assertRaisesRegex(ValueError, "action drop mask"):
            self.model(
                self.latents[:, :, 2:4], self.future_times, self.actions[:, 2:4],
                history_cache=cache, action_drop_mask=~self.drop_mask,
            )
        filled = self.model.append_history(self.latents[:, :, 2:], self.actions[:, 2:], cache)
        self.assertEqual(filled.frames, self.model.cfg.num_frames)
        with self.assertRaisesRegex(ValueError, "frame capacity"):
            self.model.append_history(self.latents[:, :, :1], self.actions[:, :1], filled)
        with self.assertRaisesRegex(ValueError, "frame capacity"):
            self.model.forward_with_history_cache(
                self.latents[:, :, 2:4], self.future_times, self.actions[:, 2:4], filled,
            )
        self.model.train()
        with self.assertRaisesRegex(ValueError, "explicit action drop mask"):
            self.model.prefill_history(self.latents[:, :, :2], self.actions[:, :2])


if __name__ == "__main__":
    unittest.main()
