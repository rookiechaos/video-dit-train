import unittest

import torch

from src.dmd_rollout import generate_dmd_rollout
from src.model import CausalVideoDiT, DiTConfig
from src.sampling import rollout_cached_blocks


class DMDRolloutTest(unittest.TestCase):
    def setUp(self):
        cfg = DiTConfig(
            in_channels=2, spatial_size=4, patch_size=2, num_frames=6,
            hidden_dim=32, depth=2, num_heads=4, action_dim=2, action_dropout=1.0,
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(71)
            self.model = CausalVideoDiT(cfg)
            for block in self.model.blocks:
                block.adaLN[-1].weight.normal_(std=0.1)
                block.adaLN[-1].bias.normal_(std=0.1)
            self.model.final_adaLN[-1].weight.normal_(std=0.1)
            self.model.unpatch.weight.normal_(std=0.1)
            self.context = torch.randn(2, 2, 2, 4, 4)
            self.actions = torch.randn(2, 6, 2)
            self.noise = torch.randn(2, 2, 4, 4, 4)

    def generate(self, gradient_steps=(0, 1)):
        return generate_dmd_rollout(
            self.model, self.context, self.actions, self.noise, block_frames=2,
            sampling_steps=3, dtype=torch.float32, gradient_steps=gradient_steps,
        )

    def watch_velocities(self):
        velocities = []

        def retain_gradient(_module, _args, output):
            if output.requires_grad:
                output.retain_grad()
            velocities.append(output)

        hook = self.model.register_forward_hook(retain_gradient)
        self.addCleanup(hook.remove)
        return velocities

    def test_matches_conditional_append_only_inference(self):
        self.model.eval()
        reference = rollout_cached_blocks(
            self.model, self.context, self.actions, self.noise, 3, torch.float32,
            block_frames=2, action_drop_mask=torch.zeros((2, 1, 1), dtype=torch.bool),
        )
        self.model.train()
        for gradient_steps in ((0, 2), (2, 0)):
            with self.subTest(gradient_steps=gradient_steps):
                actual = self.generate(gradient_steps)
                torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
        self.assertTrue(self.model.training)

    def test_only_selected_velocities_receive_gradient_through_later_steps(self):
        velocities = self.watch_velocities()
        forecast = self.generate()
        forecast.square().mean().backward()

        self.assertEqual(
            [velocity.requires_grad for velocity in velocities], [True, False, False, False, True, False],
        )
        expected_gradient = -2 * forecast.detach() / (3 * forecast.numel())
        torch.testing.assert_close(velocities[0].grad, expected_gradient[:, :, :2])
        torch.testing.assert_close(velocities[4].grad, expected_gradient[:, :, 2:])
        parameter_gradient = self.model.blocks[0].attn_t.qkv.weight.grad
        self.assertTrue(torch.isfinite(parameter_gradient).all())
        self.assertGreater(parameter_gradient.abs().sum().item(), 0)

    def test_second_block_loss_cannot_backpropagate_into_first_block_or_context(self):
        self.context.requires_grad_()
        self.noise.requires_grad_()
        velocities = self.watch_velocities()
        forecast = self.generate((1, 2))
        forecast[:, :, 2:].square().mean().backward()

        self.assertIsNone(self.context.grad)
        self.assertIsNone(self.noise.grad)
        self.assertEqual(velocities[1].grad.count_nonzero().item(), 0)
        self.assertGreater(velocities[5].grad.abs().sum().item(), 0)

    def test_rejects_invalid_forecast_lengths_and_gradient_indices(self):
        with self.assertRaisesRegex(ValueError, "gradient step"):
            self.generate((0, 3))
        with self.assertRaisesRegex(ValueError, "exactly two"):
            generate_dmd_rollout(
                self.model, self.context, self.actions, self.noise[:, :, :3], block_frames=2,
                sampling_steps=3, dtype=torch.float32, gradient_steps=(0, 1),
            )


if __name__ == "__main__":
    unittest.main()
