import unittest

import torch
import torch.nn.functional as F

from src.data import simulate_blob
from src.training_objectives import counterfactual_pair_loss, parse_temporal_delta_lags, temporal_delta_loss


class TemporalDeltaLossTest(unittest.TestCase):
    def test_uses_clean_estimates_and_only_adjacent_supervised_frames(self):
        xt = torch.tensor([[0.0, 1.0, 2.0, 4.0], [0.0, 2.0, 1.0, 4.0]], dtype=torch.bfloat16).reshape(2, 1, 4, 1, 1)
        x0 = torch.tensor([[0.0, 0.5, 2.0, 3.0], [0.0, 1.0, 1.5, 3.0]], dtype=torch.bfloat16).reshape_as(xt)
        t = torch.tensor([[0.0, 0.5, 1.0, 0.5], [0.0, 1.0, 0.5, 0.5]])
        velocity = torch.ones_like(xt, requires_grad=True)
        frame_mask = torch.tensor([[False, True, True, False], [True, True, True, False]])

        actual = temporal_delta_loss(xt, t, velocity, x0, frame_mask)
        clean = xt.float().reshape(2, 4) - t * velocity.detach().float().reshape(2, 4)
        clean_diff, target_diff = clean.diff(dim=1), x0.float().reshape(2, 4).diff(dim=1)
        valid = frame_mask[:, :-1] & frame_mask[:, 1:]
        losses = F.smooth_l1_loss(clean_diff, target_diff, reduction="none")
        expected = (losses.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1)).mean()
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.dtype, torch.float32)

        actual.backward()
        self.assertGreater(velocity.grad.abs().sum().item(), 0.0)
        self.assertEqual(velocity.grad[:, :, -1].count_nonzero().item(), 0)

    def test_loss_and_gradient_stay_equal_when_clips_move_between_microbatches(self):
        clean = torch.zeros(3, 1, 4, 1, 1)
        noisy = clean.clone()
        noisy[1, :, -1] = 2.0
        velocity = torch.zeros_like(clean, requires_grad=True)
        times = torch.ones(3, 4)
        mask = torch.tensor([
            [True, True, True, True],
            [False, False, True, True],
            [False, False, False, False],
        ])
        joint = temporal_delta_loss(noisy, times, velocity, clean, mask)
        examples = zip(noisy.split(1), times.split(1), velocity.split(1), clean.split(1), mask.split(1), strict=True)
        split = torch.stack([temporal_delta_loss(*example) for example in examples]).mean()

        torch.testing.assert_close(joint, torch.tensor(0.5))
        torch.testing.assert_close(split, joint)
        joint_gradient, = torch.autograd.grad(joint, velocity)
        split_gradient, = torch.autograd.grad(split, velocity)
        torch.testing.assert_close(split_gradient, joint_gradient)
        self.assertNotEqual(joint_gradient[1, :, -1].item(), 0.0)

    def test_each_clip_averages_only_lags_with_supervised_pairs(self):
        noisy = torch.tensor([[0, 1, 3, 7], [2, 10, 3, 7], [0, 0, 2, 0]]).float().reshape(3, 1, 4, 1, 1)
        times = torch.ones(3, 4)
        clean = torch.zeros_like(noisy)
        velocity = torch.zeros_like(noisy, requires_grad=True)
        mask = torch.tensor([[True, True, True, True], [False, False, True, True], [True, False, True, False]])
        lags = (1, 2)

        joint = temporal_delta_loss(noisy, times, velocity, clean, mask, lags=lags)
        examples = zip(noisy.split(1), times.split(1), velocity.split(1), clean.split(1), mask.split(1), strict=True)
        split = torch.stack([temporal_delta_loss(*example, lags=lags) for example in examples]).mean()

        # The first clip has both lags, the second has lag 1, and the third has lag 2.
        expected = ((5.5 / 3 + 4.0) / 2 + 3.5 + 1.5) / 3
        torch.testing.assert_close(joint, torch.tensor(expected))
        torch.testing.assert_close(split, joint)
        joint_gradient, = torch.autograd.grad(joint, velocity)
        split_gradient, = torch.autograd.grad(split, velocity)
        torch.testing.assert_close(split_gradient, joint_gradient)
        self.assertEqual(joint_gradient.masked_select(~mask[:, None, :, None, None]).count_nonzero().item(), 0)

    def test_lag_config_requires_distinct_supported_frame_offsets(self):
        self.assertEqual(parse_temporal_delta_lags([1, 3], 4), (1, 3))
        self.assertEqual(parse_temporal_delta_lags([1], 1), (1,))
        for invalid in ([], [True], [0], [2, 2], [4], [1.0], None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "train.temporal_delta_lags"):
                parse_temporal_delta_lags(invalid, 4)

    def test_no_supervised_pair_returns_differentiable_zero(self):
        latents = torch.zeros(1, 1, 3, 1, 1)
        velocity = torch.ones_like(latents, requires_grad=True)
        mask = torch.tensor([[True, False, True]])
        actual = temporal_delta_loss(latents, torch.ones(1, 3), velocity, latents, mask)
        self.assertEqual(actual.item(), 0.0)
        actual.backward()
        self.assertEqual(velocity.grad.count_nonzero().item(), 0)

        one_frame = temporal_delta_loss(
            latents[:, :, :1], torch.ones(1, 1), velocity[:, :, :1], latents[:, :, :1], lags=(1, 2),
        )
        self.assertEqual(one_frame.item(), 0.0)
        one_frame.backward()
        self.assertEqual(velocity.grad.count_nonzero().item(), 0)


class _BlobVelocity(torch.nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(gain))
        self.calls = []

    def forward(self, latents, times, actions, *, action_drop_mask):
        self.calls.append((latents.detach(), times.detach(), actions.detach(), action_drop_mask.detach()))
        clean = torch.stack([simulate_blob(plan, latents.shape[-1], latents.shape[1]) for plan in actions])
        return self.gain * (latents - clean)


class CounterfactualPairLossTest(unittest.TestCase):
    def setUp(self):
        self.history = torch.tensor([[[0.5, 0.0], [0.0, -0.1]], [[-0.2, 0.7], [0.1, 0.0]]])
        self.context = torch.stack([simulate_blob(plan, 4, 2) for plan in self.history])
        self.noise = torch.randn((2, 2, 3, 4, 4), generator=torch.Generator().manual_seed(91))

    def loss(self, model):
        return counterfactual_pair_loss(
            model, self.context, self.history, self.noise,
            dtype=torch.float32, generator=torch.Generator().manual_seed(27),
        )

    def test_exact_flow_targets_and_effect_match_same_state_branches(self):
        model = _BlobVelocity(1.0)
        loss = self.loss(model)
        self.assertEqual(loss.flow.item(), 0.0)
        self.assertLess(loss.effect.item(), 1e-12)
        self.assertEqual(len(model.calls), 1)
        inputs, times, actions, drop = model.calls[0]
        positive, negative = actions.chunk(2)
        torch.testing.assert_close(positive[:, :2], self.history, rtol=0, atol=0)
        torch.testing.assert_close(negative[:, :2], self.history, rtol=0, atol=0)
        torch.testing.assert_close(positive[:, 2:], -negative[:, 2:], rtol=0, atol=0)
        self.assertEqual(drop.count_nonzero().item(), 0)
        torch.testing.assert_close(inputs[:2, :, :2], self.context, rtol=0, atol=0)
        torch.testing.assert_close(inputs[2:, :, :2], self.context, rtol=0, atol=0)
        torch.testing.assert_close(inputs[:2, :, 2:], self.noise, rtol=0, atol=0)
        torch.testing.assert_close(inputs[2:, :, 2:], self.noise, rtol=0, atol=0)
        torch.testing.assert_close(times, torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0]]).expand(4, -1))
        true_first, true_second = (
            torch.stack([simulate_blob(plan, 4, 2)[:, 2:] for plan in branch]) for branch in (positive, negative)
        )
        torch.testing.assert_close(true_first[:, :, 0], true_second[:, :, 0], rtol=0, atol=0)
        self.assertGreater((true_first[:, :, 1:] - true_second[:, :, 1:]).abs().sum().item(), 0)

    def test_pair_gradient_and_seeded_plan_are_independent_of_default_rng(self):
        model = _BlobVelocity(0.0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            first = self.loss(model)
            torch.manual_seed(7)
            second = self.loss(model)
        self.assertGreater(first.effect.item(), 0.0)
        torch.testing.assert_close(first.effect, second.effect, rtol=0, atol=0)
        torch.testing.assert_close(model.calls[0][2], model.calls[1][2], rtol=0, atol=0)
        first.effect.backward()
        self.assertLess(model.gain.grad.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
