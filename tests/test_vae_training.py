from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from src.vae_training import _initial_model, fit_vae, load_vae, vae_learning_rate, validate_vae_settings


class VAETrainingTest(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.options = {"device": torch.device("cpu"), "source_sha256": "a" * 64}
        self.settings = {
            "channels": 8, "latent_channels": 2, "batch_size": 2, "max_steps": 2,
            "lr": 0.001, "kl_weight": 0.001, "temporal_weight": 0.1,
            "val_every": 1, "val_batches": 2, "seed": 17,
        }
        rng = torch.Generator().manual_seed(123)
        self.train = torch.randint(256, (5, 3, 4, 16, 16), dtype=torch.uint8, generator=rng)
        self.val = torch.randint(256, (3, 3, 4, 16, 16), dtype=torch.uint8, generator=rng)

    def fit(self, name="vae", *, resume=False, **settings):
        return fit_vae(
            self.train, self.val, directory=self.root / name, settings={**self.settings, **settings},
            resume=resume, **self.options,
        )

    def test_best_is_frozen_and_scored_on_mean_reconstructions(self):
        best = self.fit()
        model, state = load_vae(best, **self.options)
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        x = self.val.float() / 127.5 - 1
        y, mu, _ = model(x, sample=False)
        torch.testing.assert_close(y, model.decode(mu))
        score = (x - y).abs().mean() + 0.1 * (x.diff(dim=2) - y.diff(dim=2)).abs().mean()
        self.assertAlmostEqual(state["score"], score.item(), places=5)
        self.assertNotIn("optimizer", state)

    def test_width_ablation_pairs_initialization_and_cpu_batch_draws(self):
        torch.manual_seed(42)
        small = _initial_model(self.settings)
        draws = torch.randint(720, (100, 2))
        torch.manual_seed(42)
        wide = _initial_model({**self.settings, "latent_channels": 4, "init_reference_latent_channels": 2})
        self.assertTrue(torch.equal(torch.randint(720, (100, 2)), draws))
        for key, p in wide.state_dict().items():
            reference = small.state_dict()[key]
            if p.shape == reference.shape:
                torch.testing.assert_close(p, reference, atol=0, rtol=0)
        self.assertEqual(wide.latent_channels, 4)
        for invalid in (True, 0, -2, 4.0):
            with self.assertRaisesRegex(ValueError, "init_reference_latent_channels"):
                self.fit("bad", init_reference_latent_channels=invalid)
        best = self.fit(init_reference_latent_channels=1)
        self.assertEqual(load_vae(best, **self.options)[0].latent_channels, 2)
        with self.assertRaisesRegex(ValueError, "max_steps"):
            self.fit(resume=True)

    def test_resume_restores_sampling_optimizer_and_earlier_best(self):
        # A worse last score must not overwrite the first-step reconstruction weights.
        with patch("src.vae_training._validate", side_effect=[(0.2, 0.1), (0.4, 0.1)] * 2):
            self.fit("continuous")
            best = self.fit(max_steps=1)
            first = torch.load(best, weights_only=True)
            self.fit(resume=True)
        expected = torch.load(self.root / "continuous/latest.pt", weights_only=True)
        actual = torch.load(self.root / "vae/latest.pt", weights_only=True)
        for key in ("model", "optimizer", "cpu_rng"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        current = torch.load(best, weights_only=True)
        self.assertEqual(current["step"], 1)
        self.assertEqual(current["settings"], self.settings)
        torch.testing.assert_close(current["model"], first["model"], atol=0, rtol=0)

    def test_temporal_stride_defaults_to_two_and_is_fixed_on_resume(self):
        self.fit(max_steps=1)
        with self.assertRaisesRegex(ValueError, "resume"):
            self.fit(resume=True, temporal_compression=1)
        old = self.fit(resume=True, temporal_compression=2)
        self.assertEqual(load_vae(old, **self.options)[0].temporal_compression, 2)
        dense = self.fit("dense", temporal_compression=1)
        model, _ = load_vae(dense, **self.options)
        self.assertEqual(model.encode(self.val.float())[0].shape[2], self.val.shape[2])
        with self.assertRaisesRegex(ValueError, "resume"):
            self.fit("dense", resume=True, max_steps=3)
        for factor in (False, 1.0, 0, 3):
            with self.subTest(factor=factor), self.assertRaisesRegex(ValueError, "temporal_compression"):
                validate_vae_settings({**self.settings, "temporal_compression": factor})

    def test_cosine_uses_absolute_steps_and_an_explicit_floor(self):
        schedule = dict(type="cosine", start_step=2, end_step=6, min_lr=0.0001)
        settings = validate_vae_settings({**self.settings, "lr_schedule": schedule})
        self.assertEqual(vae_learning_rate(self.settings, 999), self.settings["lr"])
        for step in (1, 2):
            self.assertEqual(vae_learning_rate(settings, step), self.settings["lr"])
        self.assertAlmostEqual(vae_learning_rate(settings, 4), 0.00055)
        for step in (6, 7, 123):
            self.assertEqual(vae_learning_rate(settings, step), schedule["min_lr"])
        for invalid in (None, "cosine", {}, *({**schedule, **delta} for delta in (
                {"start_step": -1}, {"end_step": 2}, {"end_step": 6.0}, {"start_step": True},
                {"min_lr": 0.001}, {"min_lr": -0.001}, {"min_lr": float("nan")}, {"min_lr": False},
                {"type": "linear"}, {"epochs": 4}))):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "lr_schedule"):
                validate_vae_settings({**self.settings, "lr_schedule": invalid})

    def test_cosine_fork_and_mid_decay_resume_reproduce_uninterrupted_fit(self):
        schedule = dict(type="cosine", start_step=2, end_step=6, min_lr=0.0001)
        # Preserve a winner from the constant prefix through both restarts.
        with patch("src.vae_training._validate", side_effect=[(i, 0.1) for i in range(7)] * 2):
            self.fit("continuous", max_steps=7, lr_schedule=schedule)
            self.fit(max_steps=2)
            self.fit(resume=True, max_steps=4, lr_schedule=schedule)
            mid = torch.load(self.root / "vae/latest.pt", weights_only=True)
            self.assertAlmostEqual(mid["optimizer"]["param_groups"][0]["lr"], 0.00055)
            best = self.fit(resume=True, max_steps=7, lr_schedule=schedule)
        actual = torch.load(self.root / "vae/latest.pt", weights_only=True)
        expected = torch.load(self.root / "continuous/latest.pt", weights_only=True)
        for key in ("model", "optimizer", "cpu_rng"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        retained = torch.load(best, weights_only=True)
        self.assertEqual(retained["step"], 1)
        self.assertEqual(retained["settings"], actual["settings"])
        self.assertEqual(retained["settings"]["lr_schedule"], schedule)
        self.assertEqual(actual["optimizer"]["param_groups"][0]["lr"], 0.0001)

    def test_resume_rejects_retroactive_or_modified_schedule(self):
        schedule = dict(type="cosine", start_step=2, end_step=6, min_lr=0.0001)
        self.fit(max_steps=2)
        with self.assertRaisesRegex(ValueError, "completed steps"):
            self.fit(resume=True, max_steps=4, lr_schedule={**schedule, "start_step": 1})
        self.fit(resume=True, max_steps=4, lr_schedule=schedule)
        with self.assertRaisesRegex(ValueError, "max_steps"):
            self.fit(resume=True, max_steps=8, lr_schedule={**schedule, "end_step": 8})
        with self.assertRaisesRegex(ValueError, "max_steps"):
            self.fit(resume=True, max_steps=8)
        latest = self.root / "vae/latest.pt"
        state = torch.load(latest, weights_only=True)
        state["optimizer"]["param_groups"][0]["lr"] = self.settings["lr"]
        torch.save(state, latest)
        with self.assertRaisesRegex(ValueError, "optimizer rate"):
            self.fit(resume=True, max_steps=8, lr_schedule=schedule)

    def test_resume_checks_spatial_stride_even_with_identical_weight_shapes(self):
        self.fit(max_steps=1)
        with self.assertRaisesRegex(ValueError, "max_steps"):
            self.fit(resume=True, spatial_compression=4)
        best = self.fit(resume=True, spatial_compression=8)
        self.assertEqual(load_vae(best, **self.options)[0].spatial_compression, 8)
        fine = self.fit("fine", spatial_compression=4)
        model, _ = load_vae(fine, **self.options)
        self.assertEqual(model.encode(self.val.float())[0].shape[-2:], (4, 4))
        with self.assertRaisesRegex(ValueError, "max_steps"):
            self.fit("fine", resume=True)
        with self.assertRaisesRegex(ValueError, "spatial_compression"):
            self.fit("invalid", spatial_compression=4.0)

    def test_spatial_gradient_is_logged_and_only_part_of_training(self):
        with redirect_stdout(StringIO()) as log:
            best = self.fit(gradient_weight=0.2)
        self.assertIn(" gradient=", log.getvalue())
        model, state = load_vae(best, **self.options)
        self.assertEqual(state["settings"]["gradient_weight"], 0.2)
        x = self.val.float() / 127.5 - 1
        y = model(x, sample=False)[0]
        score = (x - y).abs().mean() + 0.1 * (x.diff(dim=2) - y.diff(dim=2)).abs().mean()
        self.assertAlmostEqual(state["score"], score.item(), places=5)
        with self.assertRaisesRegex(ValueError, "max_steps"):
            self.fit(resume=True)

    def test_legacy_gradient_weight_matches_explicit_zero_on_resume(self):
        with redirect_stdout(StringIO()) as log:
            self.fit("continuous")
            self.fit(max_steps=1)
            self.fit(resume=True, gradient_weight=0.0)
        self.assertNotIn(" gradient=", log.getvalue())
        expected = torch.load(self.root / "continuous/latest.pt", weights_only=True)
        resumed = torch.load(self.root / "vae/latest.pt", weights_only=True)
        torch.testing.assert_close(resumed["model"], expected["model"], atol=0, rtol=0)
        for weight in (-1, False, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "gradient_weight"):
                self.fit("invalid", gradient_weight=weight)

    def test_resume_recovers_interrupted_best_publication(self):
        replace = Path.replace

        def interrupt(src, dst):
            if dst.name == "best.pt":
                raise OSError("Interrupted")
            return replace(src, dst)

        with patch.object(Path, "replace", interrupt), self.assertRaisesRegex(OSError, "Interrupted"):
            self.fit(max_steps=1)
        self.assertFalse((self.root / "vae/best.pt").exists())
        best = self.fit(max_steps=1, resume=True)
        self.assertEqual(load_vae(best, **self.options)[1]["step"], 1)

    def test_validates_source_settings_and_weights_before_reuse(self):
        best = self.fit()
        original = best.read_bytes()
        with self.assertRaisesRegex(ValueError, "empty VAE"):
            self.fit()
        with self.assertRaisesRegex(ValueError, "max_steps"):
            self.fit(resume=True, temporal_weight=0.2)
        self.options["source_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "different source"):
            self.fit(resume=True)
        with self.assertRaisesRegex(ValueError, "different source"):
            load_vae(best, **self.options)
        self.assertEqual(best.read_bytes(), original)
        state = torch.load(best, weights_only=True)
        next(iter(state["model"].values())).fill_(float("nan"))
        broken = self.root / "broken.pt"
        torch.save(state, broken)
        with self.assertRaisesRegex(ValueError, "finite FP32"):
            load_vae(broken, device=self.options["device"])

    def test_nonfinite_gradient_does_not_publish_checkpoint(self):
        with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("inf"))):
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                self.fit()
        self.assertFalse(list((self.root / "vae").iterdir()))
