"""Attention projections, per-head normalization and backend selection."""

import torch
import torch.nn as nn

from src.models.attention.dense import dense_attention
from src.models.attention.ring import ring_attention
from src.models.attention.ulysses import ulysses_attention
from src.models.attention.vsa import SpatialVSA
from src.quantization import make_linear
from src.runtime import RuntimeContext


class RMSNorm(nn.Module):
    """Forces float32 variance reduction to prevent fp16 NaN overflow on V100."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class Attention(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, is_causal: bool = False, *,
        vsa: SpatialVSA | None = None, quantization: str = "none",
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.is_causal = is_causal
        self.qkv = make_linear(dim, dim * 3, bias=False, mode=quantization)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = make_linear(dim, dim, bias=False, mode=quantization)
        self.vsa = vsa

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        return self.q_norm(q), self.k_norm(k), v

    def forward(self, x: torch.Tensor, sequence_parallel: RuntimeContext | None = None) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        if self.vsa is not None:
            out = self.vsa(x, q, k, v)
        elif sequence_parallel is None:
            out = dense_attention(q, k, v, causal=self.is_causal)
        elif sequence_parallel.sequence_parallel == "ring":
            out = ring_attention(q, k, v, sequence_parallel.sequence_group)
        else:
            out = ulysses_attention(
                q, k, v, sequence_parallel.sequence_group, qkv_pack=sequence_parallel.ulysses_qkv_pack,
            )

        return self.proj(out.transpose(1, 2).flatten(2))

    def forward_with_kv(
        self,
        x: torch.Tensor,
        history_kv: tuple[torch.Tensor, torch.Tensor] | None,
        temporal_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        q, k, v = self._project_qkv(x)
        local_kv = (k, v)
        if history_kv is not None:
            k = torch.cat((history_kv[0], k), dim=-2)
            v = torch.cat((history_kv[1], v), dim=-2)
        out = dense_attention(q, k, v, mask=temporal_mask, causal=temporal_mask is None)
        return self.proj(out.transpose(1, 2).flatten(2)), local_kv
