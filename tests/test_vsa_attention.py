import unittest

import torch
import torch.nn.functional as F

from src.vsa import SpatialVSA


class SpatialVSATest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            self.x = torch.randn(2, 16, 8)
            qkv = torch.randn(2, 16, 3, 2, 4).permute(2, 0, 3, 1, 4)
            self.q, self.k, self.v = qkv.unbind(0)

    def test_full_selection_matches_dense_and_trains_the_coarse_gate(self):
        vsa = SpatialVSA(8, 2, 4, 2, 4, "flex")
        actual = vsa(self.x, self.q, self.k, self.v)
        expected = F.scaled_dot_product_attention(self.q, self.k, self.v)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(vsa.gate.weight.count_nonzero().item(), 0)

        actual.square().mean().backward()
        self.assertGreater(vsa.gate.weight.grad.abs().sum().item(), 0)

    def test_gathered_attention_matches_an_independent_spatial_mask(self):
        vsa = SpatialVSA(8, 2, 4, 2, 2, "gather")
        with torch.no_grad():
            vsa.gate.weight.fill_(0.05)
        positions = torch.arange(16)
        tile_ids = (positions // 4 // 2) * 2 + positions.remainder(4) // 2
        pooled_q, pooled_k, pooled_v = (
            torch.stack([tensor[..., tile_ids == tile, :].mean(dim=-2) for tile in range(4)], dim=-2)
            for tensor in (self.q, self.k, self.v)
        )
        scores = (pooled_q @ pooled_k.transpose(-2, -1)) * 0.5
        selected = scores.topk(2, dim=-1).indices[..., tile_ids, :]
        token_mask = (selected.unsqueeze(-2) == tile_ids.view(1, 1, 1, 16, 1)).any(dim=-1)
        fine = F.scaled_dot_product_attention(self.q, self.k, self.v, attn_mask=token_mask)
        coarse = (scores.softmax(dim=-1) @ pooled_v)[..., tile_ids, :]
        gate = vsa.gate(self.x).transpose(1, 2).unsqueeze(-1)
        torch.testing.assert_close(vsa(self.x, self.q, self.k, self.v), fine + gate * coarse)

    def test_sparse_reference_propagates_finite_gradients(self):
        vsa = SpatialVSA(8, 2, 4, 2, 2, "gather")
        q, k, v = (tensor.clone().requires_grad_() for tensor in (self.q, self.k, self.v))
        vsa(self.x, q, k, v).square().mean().backward()
        for tensor in (q, k, v, vsa.gate.weight):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_sparse_flex_requires_cuda(self):
        vsa = SpatialVSA(8, 2, 4, 2, 2, "flex")
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            vsa(self.x, self.q, self.k, self.v)


if __name__ == "__main__":
    unittest.main()
