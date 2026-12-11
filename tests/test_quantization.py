import unittest

import torch
import torch.nn.functional as F

from src.quantization import QuantizedLinear, _fake_quantize_rows, make_linear


def reference_quantization(value, max_code):
    value = value.detach().float()
    scale = value.abs().amax(dim=-1, keepdim=True) / max_code
    scale = torch.where(scale == 0, 1.0, scale)
    return (value / scale).round().clamp(-max_code, max_code) * scale


class QuantizedLinearTest(unittest.TestCase):
    def setUp(self):
        self.input = torch.tensor([
            [[1.0, -0.65, 0.12, 0.002], [0.0, 0.0, 0.0, 0.0]],
            [[-0.003, -0.0027, 0.0001, 0.0013], [0.3, 0.08, 0.03, -0.88]],
        ])
        self.weight = torch.tensor([
            [0.0, 1.8, 0.91, -1.1],
            [-0.08, 0.0016, -0.003, 0.02],
            [0.0, 0.0, 0.0, 0.0],
        ])
        self.bias = torch.tensor([0.2, 0.02, -0.03])

    def layer(self, mode):
        layer = QuantizedLinear(4, 3, mode=mode)
        layer.load_state_dict({"weight": self.weight, "bias": self.bias})
        return layer

    def test_w8a8_uses_weight_channels_and_activation_tokens(self):
        layer = self.layer("w8a8").eval()
        expected = F.linear(
            reference_quantization(self.input, 127), reference_quantization(self.weight, 127), self.bias,
        )
        torch.testing.assert_close(layer(self.input), expected, atol=1e-7, rtol=1e-6)
        self.assertFalse(torch.equal(layer(self.input), F.linear(self.input, self.weight, self.bias)))

    def test_w4a16_preserves_activations_and_only_quantizes_weights(self):
        layer = self.layer("w4a16")
        expected = F.linear(self.input, reference_quantization(self.weight, 7), self.bias)
        torch.testing.assert_close(layer(self.input), expected, atol=1e-7, rtol=1e-6)

    def test_straight_through_gradients_use_quantized_operands(self):
        for mode, max_code in (("w8a8", 127), ("w4a16", 7)):
            with self.subTest(mode=mode):
                layer = self.layer(mode)
                inputs = self.input.clone().requires_grad_()
                gradient = torch.linspace(-1, 1, 12).reshape(2, 2, 3)
                layer(inputs).backward(gradient)

                quantized_input = reference_quantization(self.input, max_code) if mode == "w8a8" else self.input
                quantized_input = quantized_input.clone().requires_grad_()
                quantized_weight = reference_quantization(self.weight, max_code).requires_grad_()
                bias = self.bias.clone().requires_grad_()
                F.linear(quantized_input, quantized_weight, bias).backward(gradient)
                torch.testing.assert_close(inputs.grad, quantized_input.grad)
                torch.testing.assert_close(layer.weight.grad, quantized_weight.grad)
                torch.testing.assert_close(layer.bias.grad, bias.grad)

    def test_zero_and_tiny_rows_are_finite_with_identity_gradient(self):
        tiny = torch.finfo(torch.float32).tiny
        rows = torch.tensor([[0.0, 0.0], [tiny / 8, -tiny / 4]], requires_grad=True)
        quantized = _fake_quantize_rows(rows, 127)
        self.assertTrue(torch.isfinite(quantized).all())
        self.assertEqual(quantized[0].count_nonzero().item(), 0)
        self.assertEqual(quantized[1, 1].item(), rows[1, 1].item())
        quantized.sum().backward()
        torch.testing.assert_close(rows.grad, torch.ones_like(rows))

    def test_state_keys_initialization_and_meta_match_linear(self):
        for mode in ("none", "w8a8", "w4a16"):
            with self.subTest(mode=mode), torch.random.fork_rng(devices=[]):
                torch.manual_seed(19)
                dense = torch.nn.Linear(4, 3)
                torch.manual_seed(19)
                layer = make_linear(4, 3, mode=mode)
                self.assertEqual(set(layer.state_dict()), {"weight", "bias"})
                for name, parameter in dense.state_dict().items():
                    torch.testing.assert_close(layer.state_dict()[name], parameter, atol=0, rtol=0)
                dense.load_state_dict(layer.state_dict())
                layer.load_state_dict(dense.state_dict())
                if mode == "none":
                    torch.testing.assert_close(layer(self.input), dense(self.input), atol=0, rtol=0)

                meta = make_linear(4, 3, bias=False, mode=mode, device="meta")
                self.assertEqual(set(meta.state_dict()), {"weight"})
                output = meta(torch.empty(2, 2, 4, device="meta"))
                self.assertEqual(output.shape, (2, 2, 3))
                self.assertEqual(output.device.type, "meta")

    def test_linear_compute_respects_autocast(self):
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            output = self.layer("w8a8")(self.input)
        self.assertEqual(output.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
