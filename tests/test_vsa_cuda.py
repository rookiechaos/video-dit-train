import unittest

import torch
from torch.torch_version import TorchVersion

from src.model import CausalVideoDiT, DiTConfig
from src.vsa_cuda import _block_mask_from_indices, flex_sparse_attention


_FLEX_AVAILABLE = TorchVersion(torch.__version__) >= "2.13"


def _cuda_flex_available() -> bool:
    return (
        _FLEX_AVAILABLE
        and torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() >= (8, 0)
    )


@unittest.skipUnless(_FLEX_AVAILABLE, "PyTorch 2.13 or newer is required for the FlexAttention BlockMask API.")
class VSAFlexTest(unittest.TestCase):
    def test_full_metadata_uses_key_tile_width(self):
        routes = torch.tensor([[[[3, 1], [3, 0], [2, 1], [0, 3]]]])
        expected = torch.zeros(1, 1, 4, 4, dtype=torch.int32).scatter_(-1, routes, 1)
        mask = _block_mask_from_indices(routes, 64)

        self.assertEqual(mask.shape, (1, 1, 256, 256))
        self.assertEqual(mask.full_kv_indices.shape, routes.shape[:-1] + (4,))
        self.assertEqual(mask.kv_num_blocks.count_nonzero().item(), 0)
        torch.testing.assert_close(mask.to_dense(), expected)
        torch.testing.assert_close(mask.full_q_num_blocks, expected.sum(dim=-2, dtype=torch.int32))

    @unittest.skipUnless(_cuda_flex_available(), "Requires an NVIDIA CUDA GPU with sm_80 or newer.")
    def test_cuda_flex_matches_masked_reference_and_gradients(self):
        device = torch.device("cuda")
        generator = torch.Generator(device=device).manual_seed(41)
        shape = (1, 2, 256, 32)
        block_tokens = 64
        routes = torch.tensor(
            [[[[3, 1], [1, 0], [3, 0], [0, 1]], [[2, 0], [3, 1], [3, 2], [1, 0]]]],
            device=device,
        )
        q, k, v = (
            torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator).requires_grad_()
            for _ in range(3)
        )
        actual = flex_sparse_attention(q, k, v, routes, block_tokens)

        reference_inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in (q, k, v))
        q_ref, k_ref, v_ref = (tensor.float() for tensor in reference_inputs)
        block_mask = torch.zeros((1, 2, 4, 4), device=device, dtype=torch.bool).scatter_(-1, routes, True)
        token_mask = block_mask.repeat_interleave(block_tokens, dim=-2).repeat_interleave(block_tokens, dim=-1)
        scores = (q_ref @ k_ref.transpose(-2, -1)) * (shape[-1] ** -0.5)
        expected = (scores.masked_fill(~token_mask, -torch.inf).softmax(dim=-1) @ v_ref).to(actual.dtype)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.004)

        output_grad = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)
        actual_grads = torch.autograd.grad(actual, (q, k, v), output_grad)
        expected_grads = torch.autograd.grad(expected, reference_inputs, output_grad)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0.03, atol=0.006)
        self.assertEqual(actual_grads[1][0, 0, 128:192].count_nonzero().item(), 0)
        self.assertEqual(actual_grads[2][0, 0, 128:192].count_nonzero().item(), 0)


class VSAQuantizedTrainingTest(unittest.TestCase):
    def _check_update(self, device, backend, tile):
        size = 4 * tile  # Four spatial tiles, with two selected per query.
        for mode in ("w8a8", "w4a16"):
            with self.subTest(mode=mode), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(37)
                model = CausalVideoDiT(DiTConfig(
                    in_channels=1, action_dim=2, action_dropout=0, num_frames=2, spatial_size=size,
                    patch_size=2, hidden_dim=64, depth=1, num_heads=2, spatial_attention="vsa",
                    vsa_tile_size=tile, vsa_top_k=2, vsa_backend=backend, quantization=mode,
                ))
                with torch.no_grad():
                    # Expose gradients through the initially zero residual and output paths.
                    model.blocks[0].adaLN[-1].weight.normal_(std=0.1)
                    model.unpatch.weight.normal_(std=0.1)
                model.to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
                spatial, temporal = model.blocks[0].attn_s, model.blocks[0].attn_t
                self.assertEqual(spatial.qkv.mode, mode)
                before = spatial.qkv.weight.detach().clone()
                x = torch.randn(1, 1, 2, size, size).to(device)
                times = torch.rand(1, 2).to(device)
                actions = torch.randn(1, 2, 2).to(device)
                with torch.autocast(device, dtype=torch.bfloat16):
                    prediction = model(x, times, actions)
                    loss = (prediction.float() - x).square().mean()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for layer in (spatial.qkv, spatial.vsa.gate, temporal.qkv):
                    grad = layer.weight.grad
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0)
                optimizer.step()
                self.assertTrue(torch.isfinite(spatial.qkv.weight).all())
                self.assertFalse(torch.equal(before, spatial.qkv.weight))

    def test_cpu_gather_qat_update(self):
        self._check_update("cpu", "gather", tile=2)

    @unittest.skipUnless(_cuda_flex_available(), "Requires an NVIDIA CUDA GPU with sm_80 or newer.")
    def test_cuda_flex_qat_update(self):
        self._check_update("cuda", "flex", tile=8)


if __name__ == "__main__":
    unittest.main()
