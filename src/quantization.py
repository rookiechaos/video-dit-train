import torch
import torch.nn as nn
import torch.nn.functional as F


QUANTIZATION_MODES = ("none", "w8a8", "w4a16")


def _fake_quantize_rows(value: torch.Tensor, max_code: int) -> torch.Tensor:
    """Simulate symmetric quantization over the last dimension with an STE."""
    if value.shape[-1] == 0:
        return value
    values = value.detach().float()
    peak = values.abs().amax(dim=-1, keepdim=True)
    peak = torch.where(peak == 0, 1.0, peak)
    # Normalizing before multiplication avoids underflow in an explicit tiny scale.
    codes = ((values / peak) * max_code).round().clamp(-max_code, max_code)
    dequantized = ((codes / max_code) * peak).to(value.dtype)
    return dequantized + (value - value.detach())


class QuantizedLinear(nn.Linear):
    """Linear layer with fake-quantized operands and standard Linear parameters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        mode: str = "none",
        device=None,
        dtype=None,
    ) -> None:
        if mode not in QUANTIZATION_MODES:
            raise ValueError("Linear quantization mode must be 'none', 'w8a8', or 'w4a16'.")
        super().__init__(in_features, out_features, bias, device=device, dtype=dtype)
        self.mode = mode

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return super().forward(input)
        max_code = 127 if self.mode == "w8a8" else 7
        weight = _fake_quantize_rows(self.weight, max_code)
        if self.mode == "w8a8":
            input = _fake_quantize_rows(input, max_code)
        return F.linear(input, weight, self.bias)


def make_linear(
    in_features: int,
    out_features: int,
    bias: bool = True,
    *,
    mode: str = "none",
    device=None,
    dtype=None,
) -> nn.Linear:
    if mode == "none":
        return nn.Linear(in_features, out_features, bias, device=device, dtype=dtype)
    return QuantizedLinear(in_features, out_features, bias, mode=mode, device=device, dtype=dtype)
