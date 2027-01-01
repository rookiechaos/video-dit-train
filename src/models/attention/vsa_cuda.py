from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask


def _block_mask_from_indices(indices: torch.Tensor, block_tokens: int) -> BlockMask:
    from torch.nn.attention.flex_attention import BlockMask

    num_tiles, selected = indices.shape[-2:]
    full_indices = indices.to(torch.int32, memory_format=torch.contiguous_format)
    if selected < num_tiles:
        # FlexAttention infers the transposed metadata width from the storage width.
        full_indices = F.pad(full_indices, (0, num_tiles - selected))
    full_counts = torch.full(indices.shape[:-1], selected, dtype=torch.int32, device=indices.device)
    num_tokens = num_tiles * block_tokens
    return BlockMask.from_kv_blocks(
        torch.zeros_like(full_counts),
        full_indices,  # No partial entries are active, so their index storage can share the full entries.
        full_kv_num_blocks=full_counts,
        full_kv_indices=full_indices,
        BLOCK_SIZE=block_tokens,
        seq_lengths=(num_tokens, num_tokens),
    )


@lru_cache(maxsize=1)
def _compiled_attention():
    from torch.torch_version import TorchVersion

    if TorchVersion(torch.__version__) < "2.13":
        raise RuntimeError("CUDA VSA requires PyTorch 2.13 or newer with the FlexAttention Triton backend.")

    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, backend="inductor", fullgraph=True)


def flex_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    block_tokens: int,
) -> torch.Tensor:
    """Attend to routed whole tiles using CUDA FlexAttention.

    Q, K and V have shape [frames, heads, tokens, head_dim] in tile-major
    order. Indices have shape [frames, heads, query_tiles, selected_tiles]
    with distinct in-range key-tile IDs in each row, as produced by topk.
    """
    if q.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("The FlexAttention VSA backend requires an NVIDIA CUDA device.")
    if any(tensor.device != q.device for tensor in (k, v, indices)):
        raise ValueError("Q, K, V and routing indices must be on the same CUDA device.")
    if torch.cuda.get_device_capability(q.device) < (8, 0):
        raise ValueError("The FlexAttention VSA backend requires an Ampere or newer NVIDIA GPU (sm_80+).")
    if type(block_tokens) is not int or block_tokens < 64 or block_tokens & (block_tokens - 1):
        raise ValueError("CUDA VSA tile size must be a power of two with at least 64 tokens.")
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("Q, K and V must have the same [frames, heads, tokens, head_dim] shape.")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q, K and V must share a float16, bfloat16 or float32 dtype.")

    frames, heads, tokens, head_dim = q.shape
    if frames < 1 or heads < 1 or tokens < block_tokens or tokens % block_tokens:
        raise ValueError("CUDA VSA requires nonempty frame/head axes and a whole number of tiles.")
    if not 16 <= head_dim <= 256:
        raise ValueError("CUDA VSA requires a head dimension between 16 and 256.")
    num_tiles = tokens // block_tokens
    if (
        indices.ndim != 4
        or indices.shape[:3] != (frames, heads, num_tiles)
        or not 1 <= indices.shape[-1] <= num_tiles
        or indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Routing indices must be int32 or int64 with shape [frames, heads, query_tiles, selected_tiles].")

    compiled_attention = _compiled_attention()
    block_mask = _block_mask_from_indices(indices, block_tokens)
    # Triton honors metadata-only masks across the supported FlexAttention versions.
    kernel_options = {"BACKEND": "TRITON"}
    if block_tokens == 64:
        # Some default forward and backward tiles are 128 tokens.
        kernel_options.update({
            "fwd_BLOCK_M": 64, "fwd_BLOCK_N": 32,
            "bwd_BLOCK_M1": 32, "bwd_BLOCK_N1": 32,
            "bwd_BLOCK_M2": 32, "bwd_BLOCK_N2": 32,
        })
    return compiled_attention(q, k, v, block_mask=block_mask, kernel_options=kernel_options)
