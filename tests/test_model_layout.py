"""Compatibility and dependency checks for the model and attention packages."""

import subprocess
import sys
from pathlib import Path
from unittest import TestCase

import torch

from src import model, ring_attention, ulysses_attention, video_vae, vsa
from src.inference.kv_cache import TemporalKVCache, offset_temporal_mask
from src.models import dit
from src.models import video_vae as canonical_vae
from src.models.attention import dense, layers, ring, ulysses
from src.models.attention.vsa import SpatialVSA


class ModelLayoutTest(TestCase):
    def test_original_paths_share_implementations_and_class_identity(self):
        for name in ("DiTConfig", "CausalVideoDiT", "CausalVideoDiTBlock", "ActionEmbedder",
                     "TimestepEmbedder", "sample_action_drop_mask", "modulate"):
            self.assertIs(getattr(model, name), getattr(dit, name))
        self.assertIs(model.TemporalKVCache, TemporalKVCache)
        self.assertIs(model.Attention, layers.Attention)
        self.assertIs(model.RMSNorm, layers.RMSNorm)
        self.assertIs(model._dense_attention, dense.dense_attention)
        self.assertIs(ring_attention.ring_attention, ring.ring_attention)
        self.assertIs(ulysses_attention.ulysses_attention, ulysses.ulysses_attention)
        self.assertIs(vsa.SpatialVSA, SpatialVSA)
        self.assertIs(video_vae.VideoVAE, canonical_vae.VideoVAE)
        self.assertIs(video_vae.vae_loss, canonical_vae.vae_loss)

    def test_core_imports_keep_optional_kernels_lazy(self):
        code = """
import sys
import src.inference.kv_cache
assert 'src.models.dit' not in sys.modules
import src.models.dit
import src.models.video_vae
assert 'src.models.attention.ulysses_qkv_triton' not in sys.modules
assert 'src.models.attention.vsa_cuda' not in sys.modules
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)

    def test_legacy_checkpoint_keys_survive_attention_extraction(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        cfg = model.DiTConfig(hidden_dim=16, depth=1, num_heads=2, num_frames=4, spatial_size=4,
                              spatial_attention="vsa", vsa_tile_size=1)
        weights = model.CausalVideoDiT(cfg).state_dict()
        for key, shape in {
            "blocks.0.attn_t.qkv.weight": (48, 16),
            "blocks.0.attn_t.k_norm.weight": (8,),
            "blocks.0.attn_s.vsa.gate.weight": (2, 16),
            "blocks.0.norm_s.weight": (16,),
            "unpatch.weight": (16, 16),
        }.items():
            self.assertEqual(weights[key].shape, shape)
        current = dit.CausalVideoDiT(cfg)
        current.load_state_dict(weights, strict=True)
        self.assertIsInstance(current.blocks[0].attn_s.vsa, vsa.SpatialVSA)
        self.assertIsInstance(current.blocks[0], model.CausalVideoDiTBlock)

    def test_offset_mask_includes_history_without_exposing_future_keys(self):
        mask = offset_temporal_mask(2, 5, torch.device("cpu"))
        expected = torch.tensor([
            [True, True, True, False, False],
            [True, True, True, True, False],
            [True, True, True, True, True],
        ])
        self.assertTrue(torch.equal(mask, expected))
        q = torch.zeros(1, 1, 3, 2)
        k = torch.zeros(1, 1, 5, 2)
        values = torch.arange(5, dtype=torch.float32).view(1, 1, 5, 1)
        output = dense.dense_attention(q, k, values, mask=mask, causal=False)
        torch.testing.assert_close(output.flatten(), torch.tensor([1.0, 1.5, 2.0]))
