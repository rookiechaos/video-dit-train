from dataclasses import replace
from unittest import TestCase

import torch

from src.model import CausalVideoDiT, DiTConfig
from src.quantization import QuantizedLinear
from src.scaling import count_model_parameters


class ModelQuantizationTest(TestCase):
    def setUp(self):
        self.config = DiTConfig(
            in_channels=2, spatial_size=4, patch_size=2, num_frames=4,
            hidden_dim=16, num_heads=2, depth=1, action_dim=2, action_dropout=0.0,
        )
        self.random = torch.Generator().manual_seed(47)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.random.get_state())
            self.source = CausalVideoDiT(self.config)
        with torch.no_grad():
            self.source.unpatch.weight.normal_(std=0.2, generator=self.random)
            for block in self.source.blocks:
                block.adaLN[-1].weight.normal_(std=0.2, generator=self.random)
        self.latents = torch.randn(2, 2, 4, 4, 4, generator=self.random)
        self.actions = torch.randn(2, 4, 2, generator=self.random)
        self.times = torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.75, 0.75]])

    def _quantized_model(self, mode):
        model = CausalVideoDiT(replace(self.config, quantization=mode))
        model.load_state_dict(self.source.state_dict())
        return model

    def test_targets_block_linears_and_preserves_master_weight_layout(self):
        for mode in ("w8a8", "w4a16"):
            with self.subTest(mode=mode):
                model = self._quantized_model(mode)
                quantized = [name for name, layer in model.named_modules() if isinstance(layer, QuantizedLinear)]
                self.assertEqual(quantized, [
                    "blocks.0.attn_s.qkv", "blocks.0.attn_s.proj",
                    "blocks.0.attn_t.qkv", "blocks.0.attn_t.proj", "blocks.0.mlp.0", "blocks.0.mlp.2",
                ])
                self.assertEqual(count_model_parameters(model.cfg), count_model_parameters(self.config))
                self.source.load_state_dict(model.state_dict())
                model(self.latents, self.times, self.actions).square().mean().backward()
                gradient = model.blocks[0].attn_t.qkv.weight.grad
                self.assertTrue(gradient.isfinite().all())
                self.assertGreater(gradient.abs().sum().item(), 0)

    @torch.no_grad()
    def test_token_activation_scales_preserve_cache_and_causality(self):
        model = self._quantized_model("w8a8").eval()
        expected = model(self.latents, self.times, self.actions)
        cache = model.prefill_history(self.latents[:, :, :2], self.actions[:, :2])
        cached = model.forward_with_history_cache(self.latents[:, :, 2:], self.times[:, 2:], self.actions[:, 2:], cache)
        torch.testing.assert_close(cached, expected[:, :, 2:])

        changed_latents = self.latents.clone()
        changed_actions = self.actions.clone()
        changed_latents[:, :, -1] *= 100
        changed_actions[:, -1] *= 100
        changed = model(changed_latents, self.times, changed_actions)
        torch.testing.assert_close(changed[:, :, :-1], expected[:, :, :-1])
