from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from scripts.causal_fixtures import _inference_fixtures
from src.research.common import load_model, load_tensors
from src.research.do_flow import forecast_do_flow
from src.research.twinflow import twinflow_edit
from src.sampling import forecast_latents


class _ActionVelocity(torch.nn.Module):
    """Expose action coordinates directly as the two velocity channels."""

    def forward(self, latent, times, actions, action_drop_mask):
        return actions.masked_fill(action_drop_mask, 0).transpose(1, 2)[..., None, None]


class ResearchInferenceTest(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        with torch.random.fork_rng(devices=[]):
            _inference_fixtures(self.root, seed=42)
            self.model = load_model(self.root / "checkpoint.pt")

    def test_research_inference_checks_real_weights_and_exempts_only_marked_demos(self):
        fixture = self.root / "checkpoint.pt"
        load_model(fixture, require_cfg=True)
        state = torch.load(fixture, weights_only=True)
        del state["research_fixture"]
        path = self.root / "candidate.pt"
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "positive training step"):
            load_model(path)
        state.update(step=1, ema_initialization="random", ema_updates=0)
        torch.save(state, path)
        for require_cfg in (False, True):
            with self.subTest(require_cfg=require_cfg):
                with self.assertRaisesRegex(ValueError, "never been updated"):
                    load_model(path, require_cfg=require_cfg)
                load_model(path, weights="model", require_cfg=require_cfg)

    def test_zero_budget_do_flow_matches_cfg_at_all_branch_counts(self):
        inputs = load_tensors(self.root / "forecast.pt")
        for scale, branches in ((0.0, 1), (1.0, 1), (3.0, 2)):
            with self.subTest(scale=scale), torch.inference_mode():
                expected = forecast_latents(
                    self.model, inputs["context"], inputs["actions"], inputs["noise"], 4, torch.float32,
                    guidance_scale=scale,
                )
                output, report = forecast_do_flow(
                    self.model, **inputs, guidance_scale=scale, sampling_steps=4, max_extra_eval_fraction=0,
                )
                torch.testing.assert_close(output, expected)
                self.assertEqual(report["interventions"], [])
                self.assertEqual(report["branch_equivalent_evaluations"], 4 * branches)

    def test_do_flow_projects_per_example_and_spends_only_one_intervention(self):
        actions = torch.zeros(2, 2, 2)
        confounders = torch.zeros(2, *actions.shape)
        # The two nuisance directions are collinear within each example but differ across examples.
        confounders[0, :, 1] = torch.eye(2)
        confounders[1] = 2 * confounders[0]
        joint = confounders.clone()
        joint[:, 0, 1, 1] = joint[:, 1, 1, 0] = torch.tensor([2.0, 6.0])
        likelihood = torch.ones(4, 2, 2)
        likelihood[0, 0, 0] = 3
        zeros = torch.zeros(2, 2, 1, 1, 1)
        output, report = forecast_do_flow(
            _ActionVelocity().eval(), zeros, actions, zeros, confounders, joint, torch.tensor([1.0, 3.0]),
            log_likelihoods=likelihood.log(), sampling_steps=4, guidance_scale=2, max_extra_eval_fraction=3 / 8,
        )
        # Mixture means of 4 and 5 survive projection. Euler integrates one step of size -1/4 at scale 2.
        torch.testing.assert_close(output.flatten(1), torch.tensor([[0., -2.], [-2.5, 0.]]))
        intervention, = report["interventions"]
        self.assertEqual(intervention["step"], 0)
        self.assertEqual(intervention["subspace_rank"], [1, 1])
        self.assertEqual(report["branch_equivalent_evaluations"], 11)
        self.assertEqual(report["model_calls"], 4)

    def test_twinflow_expands_target_and_edits_only_strictly_later_descendants(self):
        inputs = load_tensors(self.root / "edit.pt")
        inputs["target_mask"].zero_()
        inputs["target_mask"][4, 2, 2] = True
        settings = dict(context_frames=4, inversion_steps=1, denoise_steps=1, probe_states=1, response_threshold=0)
        result = twinflow_edit(self.model, **inputs, **settings)
        expected = torch.zeros_like(result.target_mask)
        expected[:, 4, 2:4, 2:4] = True
        self.assertTrue(torch.equal(result.target_mask, expected))
        self.assertFalse(result.descendant_mask[:, :5].any())
        self.assertTrue(result.descendant_mask[:, 5:].any())
        self.assertTrue(torch.equal(result.counterfactual_latent[:, :, :4], inputs["latent"][:, :, :4]))
        self.assertEqual(result.report["non_descendant_twin_mse"], 0.0)
        self.assertGreater(result.report["target_edit_mse"], 0.0)
        self.assertEqual(result.report["model_evaluations"]["total"], 8)

        # K/V injection affects only the edited twin, and the next run sees no stale projection hooks.
        alternate = twinflow_edit(self.model, **inputs, **settings, kv_injection=False)
        torch.testing.assert_close(alternate.factual_latent, result.factual_latent, rtol=0, atol=0)
        self.assertFalse(torch.equal(alternate.counterfactual_latent, result.counterfactual_latent))
