"""Compatibility imports for src.models.attention.ulysses_qkv_triton."""

from src.models.attention.ulysses_qkv_triton import (
    pack_qkv_triton,
    unpack_qkv_triton,
    validate_triton_qkv_device,
)

__all__ = ["pack_qkv_triton", "unpack_qkv_triton", "validate_triton_qkv_device"]
