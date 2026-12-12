import unittest
from unittest.mock import patch

import torch

from src.history_training import build_generated_history, build_student_rollout, generated_history_enabled
from src.model import DiTConfig
from src.noise import SamplerAlignedNoise
from src.runtime import NoOpScaler, RuntimeContext


class GeneratedHistoryScheduleTest(unittest.TestCase):
    def setUp(self):
        self.runtime = RuntimeContext(
            device=torch.device("cpu"), device_type="cpu", dtype=torch.float32, scaler=NoOpScaler(),
            is_dist=False, dist_strategy="none", rank=0, local_rank=0, world_size=1,
        )
        self.sampler = SamplerAlignedNoise(probability=0.5, context_frames=2, prediction_frames=2, sampling_steps=4)

    def build_history(self, config):
        return build_generated_history(config, self.sampler, None, torch.nn.Identity(), self.runtime, 42, single_pass=True)

    def test_cfg_history_requires_both_branches_even_with_benchmark_disabled(self):
        ema = torch.nn.Identity()
        options = {"enabled": False, "guidance_mode": "cfg", "guidance_scale": 2.0}
        for dropout in (0.0, 1.0):
            ema.cfg = DiTConfig(action_dropout=dropout)
            with self.assertRaisesRegex(ValueError, "action_dropout"):
                build_generated_history(
                    {"generated_history_prob": 0.2}, self.sampler, options, ema, self.runtime, 42, single_pass=False,
                )
        ema.cfg = DiTConfig(action_dropout=1.0)
        history = build_generated_history(
            {"generated_history_prob": 0.2}, self.sampler, {**options, "guidance_scale": 0.0}, ema,
            self.runtime, 42, single_pass=False,
        )
        self.assertEqual(history.guidance_scale, 0.0)
        with self.assertRaisesRegex(ValueError, "conditional branch"):
            build_generated_history(
                {"generated_history_prob": 0.2}, self.sampler, None, ema, self.runtime, 42, single_pass=False,
            )

    def test_interpolates_between_schedule_knots_and_holds_final_value(self):
        history = self.build_history({"generated_history_prob_schedule": [
            {"step": 1, "probability": 0.0}, {"step": 3, "probability": 0.5}, {"step": 7, "probability": 0.25},
        ]})
        self.assertEqual(history.probability, 0.0)
        self.assertEqual([history.probability_at(step) for step in (1, 2, 3, 5, 7, 50)], [0.0, 0.25, 0.5, 0.375, 0.25, 0.25])
        legacy = self.build_history({"generated_history_prob": 0.2})
        self.assertEqual(legacy.probability_at(100), 0.2)

    def test_skips_zero_probability_and_forecasts_only_aligned_examples(self):
        history = self.build_history({"generated_history_prob_schedule": [
            {"step": 1, "probability": 0.0}, {"step": 2, "probability": 0.5},
        ]})
        x0 = torch.zeros(2, 1, 4, 2, 2, requires_grad=True)
        actions = torch.zeros(2, 4, 2)
        mask = torch.tensor([[True, True, True, True], [False, False, True, True]])
        state = history.generator.get_state()

        def forecast(_model, _context, _actions, noise, _steps, _dtype, **_options):
            self.assertFalse(torch.is_grad_enabled())
            return torch.ones_like(noise)

        with patch("src.history_training.forecast_latents", side_effect=forecast) as rollin:
            self.assertIsNone(history.generate(x0, actions, mask, step=1))
            torch.testing.assert_close(history.generator.get_state(), state)
            rollin.assert_not_called()
            generated = history.generate(x0, actions, mask, step=2)
            rollin.assert_called_once()
        self.assertEqual(generated.indices.tolist(), [1])
        self.assertEqual(generated.start_frame, 1)
        self.assertFalse(generated.latents.requires_grad)

    def test_validates_schedule_and_incompatible_paths(self):
        disabled = {"generated_history_prob_schedule": [{"step": 1, "probability": 0.0}]}
        self.assertFalse(generated_history_enabled(disabled))
        self.assertIsNone(build_generated_history(disabled, None, None, None, self.runtime, 42, single_pass=True))

        for invalid in (
            [], None, [{"step": 2, "probability": 0.0}], [{"step": True, "probability": 0.1}],
            [{"step": 1, "probability": 0.0}, {"step": 1, "probability": 0.5}],
            [{"step": 1, "probability": float("nan")}], [{"step": 1, "probability": True}],
            [{"step": 1, "ratio": 0.1}],
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "train.generated_history_prob_schedule"):
                self.build_history({"generated_history_prob_schedule": invalid})

        with self.assertRaisesRegex(ValueError, "omitted or zero"):
            self.build_history({**disabled, "generated_history_prob": 0.1})
        with self.assertRaisesRegex(ValueError, "sampler-aligned clip probability"):
            self.build_history({"generated_history_prob_schedule": [{"step": 1, "probability": 0.75}]})
        with self.assertRaisesRegex(ValueError, "either student self-rollout or EMA-generated history"):
            build_student_rollout({
                "self_rollout_prob": 1.0,
                "generated_history_prob_schedule": [{"step": 1, "probability": 0.0}, {"step": 2, "probability": 0.25}],
            }, self.sampler, self.runtime, 42)
