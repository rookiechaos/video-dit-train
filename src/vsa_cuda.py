"""Compatibility imports for src.models.attention.vsa_cuda."""

from src.models.attention.vsa_cuda import (
    _block_mask_from_indices as _block_mask_from_indices,
)
from src.models.attention.vsa_cuda import flex_sparse_attention

__all__ = ["flex_sparse_attention"]
