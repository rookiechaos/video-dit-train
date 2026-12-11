import importlib.util
import unittest

import torch

from src.ulysses_qkv_triton import pack_qkv_triton, unpack_qkv_triton, validate_triton_qkv_device


def _triton_cuda_available() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() >= (8, 0)
        and importlib.util.find_spec("triton") is not None
    )


@unittest.skipUnless(_triton_cuda_available(), "Requires Triton and an Ampere or newer NVIDIA GPU.")
class TritonQKVLayoutTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(241)

    def random(self, shape, dtype):
        return torch.randn(shape, generator=self.generator, device=self.device, dtype=dtype)

    def assert_same_bits(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))

    def test_pack_strided_qkv_and_backward_match_reference_bitwise(self):
        batch, heads, frames, channels, groups = 3, 9, 5, 7, 3
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                fused = self.random((batch, frames, 3, heads, channels), dtype)
                q = fused[:, :, 0].transpose(1, 2).detach().requires_grad_()
                k = self.random((batch, heads, frames, channels * 2), dtype)[..., 1::2].requires_grad_()
                v = self.random((heads, batch, frames, channels), dtype).transpose(0, 1).requires_grad_()
                self.assertFalse(any(tensor.is_contiguous() for tensor in (q, k, v)))

                actual = pack_qkv_triton(q, k, v, groups)
                expected = torch.stack([
                    tensor.reshape(batch, groups, heads // groups, frames, channels).transpose(0, 1)
                    for tensor in (q, k, v)
                ], dim=1)
                self.assertTrue(actual.is_contiguous())
                self.assert_same_bits(actual, expected)

                grad = self.random((*actual.shape[:-1], channels * 2), dtype)[..., ::2]
                actual_grads = torch.autograd.grad(actual, (q, k, v), grad)
                expected_grads = torch.autograd.grad(expected, (q, k, v), grad)
                for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
                    self.assert_same_bits(actual_grad, expected_grad)

    def test_unpack_strided_wire_and_backward_match_reference_bitwise(self):
        groups, batch, local_heads, frames, channels = 3, 3, 3, 5, 7
        wire = self.random((groups, 3, batch, frames, local_heads, channels), torch.float32)
        wire = wire.transpose(3, 4).requires_grad_()
        self.assertFalse(wire.is_contiguous())
        actual = unpack_qkv_triton(wire)
        expected = wire.permute(1, 2, 3, 0, 4, 5).reshape(3, batch, local_heads, groups * frames, channels)
        self.assertTrue(actual.is_contiguous())
        self.assert_same_bits(actual, expected)

        # Broadcast gradients include a zero stride along the time axis.
        grad = self.random((3, batch, local_heads, 1, channels), torch.float32).expand_as(actual)
        actual_grad, = torch.autograd.grad(actual, wire, grad)
        expected_grad, = torch.autograd.grad(expected, wire, grad)
        self.assert_same_bits(actual_grad, expected_grad)


class TritonQKVPreflightTest(unittest.TestCase):
    def test_rejects_cpu_before_needing_triton(self):
        with self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
            validate_triton_qkv_device(torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
