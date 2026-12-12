from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.dmd import DMD, build_dmd
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext


class ConstantScore(torch.nn.Module):
    def __init__(self, velocity: float):
        super().__init__()
        self.velocity = torch.nn.Parameter(torch.tensor(velocity))
        self.inputs = None

    def forward(self, latent, times, actions, *, action_drop_mask):
        self.inputs = (latent, times, actions, action_drop_mask)
        return self.velocity.expand_as(latent)


def _score_pair() -> DMD:
    return DMD(
        ConstantScore(-0.75).requires_grad_(False), ConstantScore(0.5),
        Path("unused.pt"), "unused", "ema", 1.0, 1.0, 1e-4, 0.02, 0.98, torch.float32,
    )


class DMDLossTest(unittest.TestCase):
    def test_shared_noise_and_detached_losses_match_reference_formula(self):
        dmd = _score_pair()
        generated = torch.arange(1, 9, dtype=torch.float32).reshape(2, 1, 4, 1, 1).requires_grad_()
        observed = torch.randn(2, 1, 3, 1, 1).requires_grad_()
        actions = torch.randn(2, 7, 2).requires_grad_()
        rng = torch.Generator().manual_seed(17)
        t = torch.rand(2, 1, generator=rng) * (dmd.t_max - dmd.t_min) + dmd.t_min
        noise = torch.randn(generated.shape, generator=rng)
        t_view = t.view(2, 1, 1, 1, 1)
        noisy = (1.0 - t_view) * generated.detach() + t_view * noise
        real_clean = noisy + 0.75 * t_view
        fake_clean = noisy - 0.5 * t_view
        norm = (generated.detach() - real_clean).abs().mean(dim=(1, 2, 3, 4), keepdim=True)
        gradient = (fake_clean - real_clean) / norm

        generator_loss, fake_loss = dmd.losses(
            generated, observed, actions, generator=torch.Generator().manual_seed(17),
        )
        expected_times = torch.cat((torch.zeros(2, 3), t.expand(2, 4)), dim=1)
        expected_input = torch.cat((observed.detach(), noisy), dim=2)
        for score in (dmd.real_model, dmd.fake_model):
            latent, times, conditioning, drop_mask = score.inputs
            torch.testing.assert_close(latent, expected_input)
            torch.testing.assert_close(times, expected_times)
            torch.testing.assert_close(conditioning, actions)
            self.assertFalse(drop_mask.any())
            self.assertFalse(latent.requires_grad)
            self.assertFalse(conditioning.requires_grad)

        torch.testing.assert_close(generator_loss, 0.5 * gradient.square().mean())
        torch.testing.assert_close(fake_loss, (0.5 - noise + generated.detach()).square().mean())
        generator_loss.backward()
        torch.testing.assert_close(generated.grad, gradient / generated.numel())
        self.assertIsNone(dmd.fake_model.velocity.grad)
        self.assertIsNone(dmd.real_model.velocity.grad)

        generated.grad = None
        fake_loss.backward()
        torch.testing.assert_close(dmd.fake_model.velocity.grad, 2 * (0.5 - noise + generated.detach()).mean())
        self.assertIsNone(generated.grad)
        self.assertIsNone(observed.grad)
        self.assertIsNone(actions.grad)

    def test_normalizer_clamps_when_real_score_recovers_generated_sample(self):
        dmd = replace(_score_pair(), real_model=ConstantScore(1.0).requires_grad_(False))
        rng = torch.Generator().manual_seed(11)
        shape = (1, 1, 2, 1, 1)
        t = torch.rand(1, 1, generator=rng) * (dmd.t_max - dmd.t_min) + dmd.t_min
        generated = (torch.randn(shape, generator=rng) - 1.0).requires_grad_()
        loss, _ = dmd.losses(
            generated, torch.zeros(1, 1, 1, 1, 1), torch.zeros(1, 3, 2),
            generator=torch.Generator().manual_seed(11),
        )
        loss.backward()
        expected_grad = (0.5 * t.item()) / (1e-6 * generated.numel())
        torch.testing.assert_close(generated.grad, torch.full_like(generated, expected_grad), rtol=1e-5, atol=1e-4)


class DMDConfigTest(unittest.TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.path = Path(storage.name) / "teacher.pt"
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        cfg = DiTConfig(
            num_frames=12, spatial_size=2, patch_size=1, in_channels=1,
            hidden_dim=8, depth=1, num_heads=2, action_dim=2, action_dropout=0.2,
        )
        self.teacher = CausalVideoDiT(cfg)
        torch.nn.init.normal_(self.teacher.unpatch.weight, std=0.01)
        self.student = CausalVideoDiT(replace(cfg, hidden_dim=16, action_dropout=0.0))
        self.config = {"mode": "dmd", "teacher_checkpoint": str(self.path)}

    def _save(self, **metadata):
        torch.save({
            "config": {"model": asdict(self.teacher.cfg), **metadata},
            "model": self.teacher.state_dict(), "ema": self.teacher.state_dict(),
        }, self.path)

    def test_build_freezes_real_and_clones_student_architecture_for_fake(self):
        self._save()
        dmd = build_dmd(self.config, self.student, self.rt, guidance_scale=2.0)
        self.assertFalse(dmd.real_model.training)
        self.assertTrue(all(not p.requires_grad for p in dmd.real_model.parameters()))
        self.assertTrue(dmd.fake_model.training)
        self.assertTrue(all(p.requires_grad for p in dmd.fake_model.parameters()))
        torch.testing.assert_close(dmd.fake_model.state_dict(), self.student.state_dict())
        self.assertIsNot(dmd.fake_model.cfg, self.student.cfg)
        for fake, student in zip(dmd.fake_model.parameters(), self.student.parameters(), strict=True):
            self.assertNotEqual(fake.data_ptr(), student.data_ptr())

        moved = self.path.with_name("moved.pt")
        self.path.rename(moved)
        resumed = build_dmd({**self.config, "teacher_checkpoint": moved}, self.student, self.rt, guidance_scale=2.0)
        self.assertEqual(resumed.identity, dmd.identity)
        self.assertEqual(resumed.checkpoint, moved.resolve())

    def test_rejects_distilled_real_score_or_untrained_guidance_branch(self):
        for metadata in (
            {"distillation": {"mode": "euler", "teacher_checkpoint": "earlier.pt"}},
            {"distillation": {"mode": "cfg", "teacher_checkpoint": "earlier.pt"}},
            {"post_training": {"sampling_steps": 4}},
        ):
            with self.subTest(metadata=metadata):
                self._save(**metadata)
                with self.assertRaisesRegex(ValueError, "standard flow-matching teacher"):
                    build_dmd(self.config, self.student, self.rt, guidance_scale=None)

        self.teacher.cfg.action_dropout = 0.0
        self._save()
        with self.assertRaisesRegex(ValueError, "action_dropout"):
            build_dmd(self.config, self.student, self.rt, guidance_scale=2.0)


if __name__ == "__main__":
    unittest.main()
