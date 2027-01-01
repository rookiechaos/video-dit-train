from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from src.vae_perceptual import _LPIPSAlex, PerceptualLoss, _normalize_features
from src.vae_training import _check_resume, fit_vae, load_vae, validate_vae_settings
from src.video_vae import vae_loss


def _tiny_features(alex, path):
    """Exercise the LPIPS residual and sampling code offline without a pretrained model."""
    alex.net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.ReLU(inplace=True))
    alex.scale = torch.nn.Identity()
    alex.factors = [torch.ones(1, 4, 1, 1)]
    alex.digest = "c" * 64


class VAERegularizationTest(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(12)
        self.settings = {
            "channels": 8, "latent_channels": 2, "batch_size": 2, "max_steps": 1,
            "lr": 0.0004, "kl_weight": 0.001, "temporal_weight": 0.1,
            "val_every": 1, "val_batches": 1, "seed": 17,
        }
        self.x = torch.zeros(2, 3, 2, 2, 2)

    def test_free_allowance_per_channel_preserves_raw_kl(self):
        mu = torch.tensor([[0.0, 0.5], [1.5, 2.5]]).reshape(2, 2, 1, 1, 1).requires_grad_()
        loss, metrics = vae_loss(
            self.x, self.x, mu, torch.zeros_like(mu), kl_weight=1.0, temporal_weight=0, free_bits=1.0,
        )
        self.assertEqual(metrics["free_fraction"].item(), 0.5)
        self.assertEqual(metrics["kl"].item(), 1.09375)
        self.assertEqual(metrics["kl_penalty"].item(), 1.3125)
        self.assertEqual(loss.item(), 1.3125)
        loss.backward()
        torch.testing.assert_close(mu.grad[:, 0], torch.zeros_like(mu[:, 0]))
        torch.testing.assert_close(mu.grad[:, 1], mu.detach()[:, 1] / 4)

    def test_decorrelation_uses_full_grid_and_is_finite_for_constant_channels(self):
        for constant in (False, True):
            mu = torch.randn(2, 3, 2, 3, 4)
            if constant:
                mu[:, 2] = 1.0
            corr = torch.corrcoef(mu.transpose(0, 1).reshape(3, -1)).nan_to_num()
            expected = corr[~torch.eye(3, dtype=torch.bool)].square().mean()
            mu.requires_grad_()
            loss, metrics = vae_loss(
                self.x, self.x, mu, torch.zeros_like(mu), kl_weight=0, temporal_weight=0,
                decorrelation_weight=0.001,
            )
            torch.testing.assert_close(metrics["decorrelation"], expected)
            torch.testing.assert_close(loss, expected * 0.001)
            loss.backward()
            self.assertTrue(torch.isfinite(mu.grad).all())

    def test_legacy_defaults_and_resume_restrictions(self):
        baseline = validate_vae_settings(self.settings)
        self.assertEqual(baseline.keys() - self.settings.keys(), {
            "spatial_compression", "temporal_compression", "gradient_weight",
        })
        for options in ({"free_bits": -1}, {"decorrelation_weight": float("nan")},
                        {"decorrelation_weight": 0.1, "latent_channels": 1}, {"perceptual_frames": 0},
                        {"perceptual_weight": 0.05}, {"alexnet_weights": ""}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_vae_settings({**self.settings, **options})
        for options in ({"free_bits": 1}, {"decorrelation_weight": 0.001},
                        {"perceptual_weight": 0.05, "alexnet_weights": "local.pth"}):
            updated = validate_vae_settings({**self.settings, **options})
            with self.subTest(options=options), self.assertRaises(ValueError):
                _check_resume(baseline, updated, 1)

    @patch.object(_LPIPSAlex, "__init__", _tiny_features)
    def test_perceptual_pairing_freezing_and_deterministic_sampling(self):
        x = torch.randn(2, 3, 8, 32, 32)
        y = torch.randn_like(x, requires_grad=True)
        state = torch.get_rng_state()
        perceptual = PerceptualLoss("local.pth", torch.device("cpu"), seed=11)
        self.assertEqual(perceptual(x, x, 2).item(), 0)
        loss = perceptual(x, y, 2)
        torch.testing.assert_close(loss, perceptual(x, y, 2))
        self.assertFalse(torch.equal(loss, perceptual(x, y, 3)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        loss.backward()
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in perceptual.alex.net.parameters()))
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertEqual(y.grad.abs().sum((1, 3, 4)).count_nonzero(dim=1).tolist(), [4, 4])
        zero = torch.zeros(2, 3, 1, 1, requires_grad=True)
        _normalize_features(zero).sum().backward()
        self.assertTrue(torch.isfinite(zero.grad).all())

    @patch.object(_LPIPSAlex, "__init__", _tiny_features)
    def test_perceptual_training_resume_and_common_validation_score(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        data = torch.randint(256, (4, 3, 6, 32, 32), dtype=torch.uint8)
        options = {"device": torch.device("cpu"), "source_sha256": "a" * 64}
        settings = {**self.settings, "perceptual_weight": 0.05, "alexnet_weights": "local.pth"}
        extended = {**settings, "max_steps": 2}
        fit_vae(data[:2], data[2:], directory=root / "full", settings=extended, **options)
        fit_vae(data[:2], data[2:], directory=root / "branch", settings=settings, **options)
        fit_vae(data[:2], data[2:], directory=root / "branch", settings=extended, resume=True, **options)
        model, record = load_vae(root / "full/latest.pt", **options)
        path = root / "branch/latest.pt"
        resumed = torch.load(path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(record["model"], resumed["model"], rtol=0, atol=0)
        x = data[2:].float() / 127.5 - 1
        y = model(x, sample=False)[0]
        score = (x - y).abs().mean() + 0.1 * (x.diff(dim=2) - y.diff(dim=2)).abs().mean()
        self.assertAlmostEqual(record["score"], score.item(), places=5)
        self.assertEqual(resumed["perceptual_sha256"], "c" * 64)
        torch.save({**resumed, "perceptual_sha256": "d" * 64}, path)
        with self.assertRaisesRegex(ValueError, "perceptual weights changed"):
            fit_vae(data[:2], data[2:], directory=root / "branch", settings=extended, resume=True, **options)
