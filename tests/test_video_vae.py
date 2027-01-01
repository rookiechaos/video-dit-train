import unittest

import torch

from src.video_vae import VideoVAE, vae_loss


class VideoVAETest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(21)
        self.vae = VideoVAE(channels=4, latent_channels=2)

    def test_shapes_and_deterministic_posterior_mean(self):
        for size in ((2, 3, 6, 16, 24), (1, 3, 2, 8, 8)):
            with self.subTest(size=size), torch.no_grad():
                x = torch.rand(size) * 2 - 1
                rng = torch.get_rng_state()
                reconstruction, mean, logvar = self.vae(x, sample=False)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(mean.shape, (size[0], 2, size[2] // 2, size[3] // 8, size[4] // 8))
                self.assertEqual(logvar.shape, mean.shape)
                self.assertEqual(reconstruction.shape, x.shape)
                self.assertLessEqual(reconstruction.abs().max().item(), 1.0)
                torch.testing.assert_close(reconstruction, self.vae.decode(mean))
                sampled, _, _ = self.vae(x, sample=True)
                self.assertFalse(torch.equal(reconstruction, sampled))

    def test_spatial_ablation_preserves_initialization_and_temporal_stride(self):
        state = torch.get_rng_state()
        torch.manual_seed(21)
        fine = VideoVAE(channels=4, latent_channels=2, spatial_compression=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(fine.state_dict(), self.vae.state_dict(), rtol=0, atol=0)
        x = torch.randn(2, 3, 6, 12, 20)
        reconstruction, mu, logvar = fine(x, sample=False)
        self.assertEqual(mu.shape, (2, 2, 3, 3, 5))
        self.assertEqual(logvar.shape, mu.shape)
        self.assertEqual(reconstruction.shape, x.shape)
        with self.assertRaisesRegex(ValueError, "divisible by 4"):
            fine.encode(x[..., :-1])
        for factor in (True, 4.0, 2, 16):
            with self.subTest(factor=factor), self.assertRaisesRegex(ValueError, "spatial_compression"):
                VideoVAE(spatial_compression=factor)

    def test_temporal_stride_one_preserves_initialization_and_even_windows(self):
        state = torch.get_rng_state()
        torch.manual_seed(21)
        dense = VideoVAE(channels=4, latent_channels=2, temporal_compression=1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(dense.state_dict(), self.vae.state_dict(), rtol=0, atol=0)
        x = torch.randn(2, 3, 6, 16, 24)
        for full, paired in zip(dense.encode(x), self.vae.encode(x)):
            self.assertEqual(full.shape, (2, 2, 6, 2, 3))
            torch.testing.assert_close(full[:, :, ::2], paired)
        for factor in (True, 1.0, 0, 3):
            with self.subTest(factor=factor), self.assertRaisesRegex(ValueError, "temporal_compression"):
                VideoVAE(temporal_compression=factor)

    def test_temporal_stride_one_averages_overlaps_before_spatial_decoding(self):
        model = VideoVAE(channels=4, latent_channels=2, temporal_compression=1)
        x = torch.randn(2, 3, 5, 16, 24)
        y, mu, logvar = model(x, sample=False)
        self.assertEqual(y.shape, x.shape)
        with torch.no_grad():
            start, end = model.temporal_decoder(mu.flatten(3)).chunk(2, dim=1)
            frames = []
            for t in range(x.shape[2]):
                features = start[:, :, t] if not t else (start[:, :, t] + end[:, :, t - 1]) / 2
                frames.append(model.spatial_decoder(features.unflatten(-1, (2, 3))))
            torch.testing.assert_close(y, torch.stack(frames, dim=2))
        loss, _ = vae_loss(x, y, mu, logvar, kl_weight=0.001, temporal_weight=0.2)
        loss.backward()
        for name, p in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)

    def test_encoder_and_decoder_learn_motion_without_mixing_examples(self):
        x = torch.rand(2, 3, 6, 16, 16, requires_grad=True)
        mean, _ = self.vae.encode(x)
        grad = torch.autograd.grad(mean[0, :, 1].sum(), x)[0]
        touched = grad.abs().sum(dim=(1, 3, 4)).ne(0)
        self.assertEqual(touched[0].tolist(), [False, True, True, True, True, False])
        self.assertFalse(touched[1].any())

        latent = mean.detach().requires_grad_()
        output = self.vae.decode(latent)
        grad = torch.autograd.grad(output[0, :, 2].sum(), latent)[0]
        touched = grad.abs().sum(dim=(1, 3, 4)).ne(0)
        self.assertTrue(touched[0].all())
        self.assertFalse(touched[1].any())

    def test_sampled_loss_reaches_mean_variance_and_decoder(self):
        x = torch.rand(2, 3, 4, 16, 16) * 2 - 1
        reconstruction, mu, logvar = self.vae(x)
        mu.retain_grad()
        logvar.retain_grad()
        # Disable KL to isolate the gradient through the stochastic sample.
        loss, metrics = vae_loss(x, reconstruction, mu, logvar, kl_weight=0, temporal_weight=0.2)
        self.assertEqual(set(metrics), {"reconstruction", "temporal", "kl"})
        self.assertTrue(all(not v.requires_grad and v.ndim == 0 for v in metrics.values()))
        loss.backward()
        self.assertGreater(mu.grad.abs().sum().item(), 0)
        self.assertGreater(logvar.grad.abs().sum().item(), 0)
        for name, param in self.vae.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_loss_terms_use_frame_axis_and_per_element_means(self):
        x = torch.zeros(1, 3, 2, 8, 8)
        reconstruction = x.clone()
        reconstruction[:, :, 1] = 1
        mu = torch.ones(1, 2, 1, 1, 1)
        loss, metrics = vae_loss(x, reconstruction, mu, torch.zeros_like(mu), kl_weight=0.5, temporal_weight=2)
        self.assertEqual(metrics["reconstruction"].item(), 0.5)
        self.assertEqual(metrics["temporal"].item(), 1)
        self.assertEqual(metrics["kl"].item(), 0.5)
        self.assertEqual(loss.item(), 2.75)

    def test_spatial_gradient_matches_signed_differences_with_equal_axis_weights(self):
        x = torch.zeros(1, 3, 2, 2, 3)
        x[..., 1:] = 0.5
        x[..., 1, :] += 0.125
        y = -x
        y[:, :, 1] += 1  # A temporal offset leaves the spatial differences unchanged.
        y.requires_grad_()
        mu = torch.zeros(1, 2, 1, 1, 1)
        base, _ = vae_loss(x, y, mu, mu, kl_weight=0, temporal_weight=0.25)
        loss, metrics = vae_loss(x, y, mu, mu, kl_weight=0, temporal_weight=0.25, gradient_weight=0.5)
        self.assertFalse(metrics["gradient"].requires_grad)
        self.assertAlmostEqual(metrics["gradient"].item(), (0.5 + 0.25) / 2)
        torch.testing.assert_close(loss, base + 0.1875)
        (loss - base).backward()
        self.assertGreater(y.grad.abs().sum().item(), 0)

    def test_invalid_inputs_fail_before_convolution_or_broadcast(self):
        for channels in (False, 0, 2.5):
            with self.assertRaises(ValueError):
                VideoVAE(channels=channels)
            with self.assertRaises(ValueError):
                VideoVAE(latent_channels=channels)
        for shape in ((1, 3, 3, 8, 8), (1, 3, 4, 8, 10), (1, 1, 4, 8, 8), (1, 3, 0, 8, 8), (1, 3, 8, 8)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.vae.encode(torch.rand(shape))
        with self.assertRaises(ValueError):
            self.vae.decode(torch.rand(1, 3, 2, 4, 4))
        x = torch.rand(1, 3, 4, 8, 8)
        mu = torch.zeros(1, 2, 2, 1, 1)
        for kl, temporal in ((-1, 0), (0, float("nan")), (float("inf"), 0)):
            with self.assertRaises(ValueError):
                vae_loss(x, x, mu, mu, kl_weight=kl, temporal_weight=temporal)
        for weight in (-0.1, True, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "gradient_weight"):
                vae_loss(x, x, mu, mu, kl_weight=0, temporal_weight=0, gradient_weight=weight)
        with self.assertRaisesRegex(ValueError, "two rows and columns"):
            vae_loss(x[..., :1], x[..., :1], mu, mu, kl_weight=0, temporal_weight=0, gradient_weight=1)
        with self.assertRaises(ValueError):
            vae_loss(x, x[:, :1], mu, mu, kl_weight=1, temporal_weight=0)
        with self.assertRaises(ValueError):
            vae_loss(x, x, mu, mu[:, :1], kl_weight=1, temporal_weight=0)
