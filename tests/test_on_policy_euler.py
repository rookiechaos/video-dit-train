import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.distillation import VelocityDistillation, on_policy_euler_inputs, on_policy_euler_probability
from src.sampling import forecast_latents
from train import compute_loss


class RecordingVelocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, latents, times, actions, *, action_drop_mask=None):
        self.calls.append((latents.clone(), times.clone(), action_drop_mask, self.training, torch.is_grad_enabled()))
        return 0.5 * latents + times[:, None, :, None, None] + actions[:, None, :, :1, None]


class ConstantVelocity(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.velocity = torch.nn.Parameter(torch.tensor(value))
        self.inputs = []

    def forward(self, latents, times, actions, *, action_drop_mask):
        self.inputs.append(latents.detach().clone())
        return self.velocity.expand_as(latents)


class OnPolicyEulerTest(unittest.TestCase):
    def setUp(self):
        self.inputs = torch.arange(9, dtype=torch.float32).reshape(3, 1, 3, 1, 1)
        self.noise = self.inputs.flip(0)
        self.actions = torch.linspace(0, 1, 9).reshape(3, 3, 1)
        self.mask = torch.tensor([[False, True, True]]).expand(3, -1)
        self.times = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.75, 0.75], [0.0, 0.25, 0.25]])

    def rollin(self, model, probability):
        return on_policy_euler_inputs(
            model, self.inputs, self.noise, self.times, self.actions, self.mask,
            probability=probability, sampling_steps=4, dtype=torch.float32,
        )

    def test_student_visits_the_same_states_as_euler_sampling(self):
        student = RecordingVelocity()
        modified, selected = self.rollin(student, 1.0)
        self.assertEqual(selected.tolist(), [False, True, True])
        self.assertEqual(len(student.calls), 3)
        self.assertTrue(student.training)
        self.assertTrue(all(not training and not grad for _, _, _, training, grad in student.calls))
        self.assertTrue(all(not drop.any() for _, _, drop, _, _ in student.calls))
        self.assertFalse(modified.requires_grad)
        torch.testing.assert_close(modified[0], self.inputs[0], rtol=0, atol=0)
        torch.testing.assert_close(modified[:, :, :1], self.inputs[:, :, :1], rtol=0, atol=0)

        reference = RecordingVelocity().eval()
        with torch.no_grad():
            forecast_latents(reference, self.inputs[:, :, :1], self.actions, self.noise[:, :, 1:], 4, torch.float32)
        for row, step in ((1, 1), (2, 3)):
            torch.testing.assert_close(modified[row], reference.calls[step][0][row], rtol=0, atol=0)

    def test_uses_interpolation_for_every_unselected_row(self):
        student = RecordingVelocity()
        with patch("src.distillation.torch.rand", return_value=torch.tensor([0.0, 0.8, 0.2])):
            modified, selected = self.rollin(student, 0.5)
        self.assertEqual(selected.tolist(), [False, False, True])
        torch.testing.assert_close(modified[:2], self.inputs[:2], rtol=0, atol=0)
        self.assertTrue(all(latents.shape[0] == 1 for latents, *_ in student.calls))

        student.calls.clear()
        unchanged, selected = self.rollin(student, 0.0)
        self.assertIs(unchanged, self.inputs)
        self.assertFalse(selected.any())
        self.assertFalse(student.calls)

    def test_selected_states_use_teacher_targets_in_a_mixed_objective(self):
        teacher, student = ConstantVelocity(0.0), ConstantVelocity(1.0)
        distillation = VelocityDistillation(
            teacher, 0.25, 0.0, Path("teacher.pt"), "ema", mode="euler",
            teacher_sampling_steps=8, on_policy_euler_prob=1.0,
        )
        clean = torch.zeros_like(self.inputs[:2])
        with patch("train.torch.randn_like", return_value=torch.full_like(clean, 3.0)):
            loss = compute_loss(
                student, clean, self.actions[:2], torch.float32, 0.0, 0.0,
                distillation=distillation, prepared_noise=(self.times[:2], self.mask[:2]),
            )
        # The first clip is still on the straight interpolation and retains its flow term.
        torch.testing.assert_close(loss, torch.tensor((0.75 * 4 + 0.25 * 1 + 1) / 2))
        torch.testing.assert_close(student.inputs[-1], teacher.inputs[0], rtol=0, atol=0)
        torch.testing.assert_close(teacher.inputs[0][:, 0, 1:, 0, 0], torch.tensor([[3.0, 3.0], [2.75, 2.75]]))
        loss.backward()
        torch.testing.assert_close(student.velocity.grad, torch.tensor(-0.25))
        self.assertIsNone(teacher.velocity.grad)

    def test_probability_requires_active_multistep_euler_distillation(self):
        self.assertEqual(on_policy_euler_probability(None), 0.0)
        self.assertEqual(on_policy_euler_probability({"on_policy_euler_prob": 0.0}), 0.0)
        valid = {"mode": "euler", "teacher_checkpoint": "teacher.pt", "on_policy_euler_prob": 0.25}
        self.assertEqual(on_policy_euler_probability(valid), 0.25)
        for override in (
            {"mode": "cfg"}, {"mode": "dmd"}, {"teacher_checkpoint": ""},
            {"teacher_sampling_steps": 2}, {"weight": 0.0}, {"on_policy_euler_prob": True},
            {"on_policy_euler_prob": 1.5}, {"on_policy_euler_prob": float("nan")},
        ):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "distillation.on_policy_euler_prob"):
                on_policy_euler_probability({**valid, **override})
