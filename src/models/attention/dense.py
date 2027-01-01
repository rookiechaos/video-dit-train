"""Dense scaled dot-product attention, including the XLA implementation."""

import torch
import torch.nn.functional as F

from src.runtime import sdpa_attention_context


def _xla_dense_attention(q, k, v, *, causal: bool, mask: torch.Tensor | None):
    # Use XLA-native dense operations and keep softmax in FP32.
    scores = (q @ k.transpose(-2, -1)).float() * (q.shape[-1] ** -0.5)
    if causal:
        query_positions = torch.arange(q.shape[-2], device=q.device)
        key_positions = torch.arange(k.shape[-2], device=q.device)
        mask = query_positions[:, None] >= key_positions[None, :]
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    return scores.softmax(dim=-1).to(v.dtype) @ v


def dense_attention(q, k, v, *, causal: bool, mask: torch.Tensor | None = None):
    if q.device.type == "xla":
        return _xla_dense_attention(q, k, v, causal=causal, mask=mask)
    with sdpa_attention_context(q.device.type):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
