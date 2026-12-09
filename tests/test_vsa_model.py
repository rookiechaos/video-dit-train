from dataclasses import replace
import unittest

import torch

from src.model import CausalVideoDiT, DiTConfig
from src.scaling import count_model_parameters


class VSAModelTest(unittest.TestCase):
    def setUp(self):
        self.cfg = DiTConfig(
            in_channels=2, spatial_size=8, patch_size=2, num_frames=6,
            hidden_dim=32, depth=2, num_heads=4, action_dim=2,
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(31)
            self.reference = CausalVideoDiT(self.cfg).eval()
            # Activate the residual branches and output so the attention comparisons are observable.
            for block in self.reference.blocks:
                block.adaLN[-1].weight.normal_(std=0.1)
                block.adaLN[-1].bias.normal_(std=0.1)
            self.reference.unpatch.weight.normal_(std=0.1)
            self.latents = torch.randn(2, 2, 6, 8, 8)
            self.actions = torch.randn(2, 6, 2)
            self.times = torch.rand(2, 6)

    def build_vsa(self, top_k):
        cfg = replace(self.cfg, spatial_attention="vsa", vsa_tile_size=2, vsa_top_k=top_k)
        model = CausalVideoDiT(cfg).eval()
        model.load_warm_start(self.reference.state_dict(), from_dense=True)
        return model

    def test_full_selection_preserves_dense_weights_output_and_gradients(self):
        model = self.build_vsa(None)
        dense = self.reference(self.latents, self.times, self.actions)
        vsa = model(self.latents, self.times, self.actions)
        torch.testing.assert_close(vsa, dense, atol=0, rtol=0)
        self.assertEqual(count_model_parameters(model.cfg), sum(p.numel() for p in model.parameters()))
        dense.square().mean().backward()
        vsa.square().mean().backward()
        for name, param in self.reference.named_parameters():
            expected = param.grad
            actual = model.get_parameter(name).grad
            if expected is None:
                self.assertIsNone(actual)
            else:
                torch.testing.assert_close(actual, expected)
        for block in model.blocks:
            self.assertGreater(block.attn_s.vsa.gate.weight.grad.abs().sum().item(), 0.0)

    @torch.no_grad()
    def test_sparse_spatial_attention_preserves_causality_and_cached_rollout(self):
        model = self.build_vsa(2)
        for block in model.blocks:
            block.attn_s.vsa.gate.weight.fill_(0.1)
        self.times[:, :4] = 0
        prediction = model(self.latents, self.times, self.actions)
        latents, actions = self.latents.clone(), self.actions.clone()
        latents[:, :, 4:] += 9.0
        actions[:, 4:] -= 7.0
        altered = model(latents, self.times, actions)
        torch.testing.assert_close(altered[:, :, :4], prediction[:, :, :4])
        self.assertGreater((altered[:, :, 4:] - prediction[:, :, 4:]).abs().max().item(), 1e-3)

        cache = model.prefill_history(self.latents[:, :, :2], self.actions[:, :2])
        cache = model.append_history(self.latents[:, :, 2:4], self.actions[:, 2:4], cache)
        cached = model.forward_with_history_cache(self.latents[:, :, 4:], self.times[:, 4:], self.actions[:, 4:], cache)
        torch.testing.assert_close(cached, prediction[:, :, 4:], rtol=1e-5, atol=1e-6)

    def test_other_missing_weights_still_fail_warm_start(self):
        model = self.build_vsa(2)
        broken = self.reference.state_dict()
        del broken["unpatch.weight"]
        with self.assertRaisesRegex(RuntimeError, "unpatch.weight"):
            model.load_warm_start(broken, from_dense=True)


if __name__ == "__main__":
    unittest.main()
