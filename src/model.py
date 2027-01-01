"""Compatibility imports for the original DiT module and historical checkpoints."""

from src.inference.kv_cache import TemporalKVCache
from src.models.attention.dense import _xla_dense_attention as _xla_dense_attention
from src.models.attention.dense import dense_attention
from src.models.attention.layers import Attention, RMSNorm
from src.models.attention.ring import ring_attention
from src.models.attention.ulysses import ulysses_attention
from src.models.attention.vsa import SpatialVSA
from src.models.dit import (
    ActionEmbedder,
    CausalVideoDiT,
    CausalVideoDiTBlock,
    DiTConfig,
    TimestepEmbedder,
    modulate,
    sample_action_drop_mask,
)
from src.quantization import QUANTIZATION_MODES, make_linear
from src.runtime import RuntimeContext, sdpa_attention_context
from src.sequence_parallel import gather_frames

_dense_attention = dense_attention

__all__ = [
    "ActionEmbedder", "Attention", "CausalVideoDiT", "CausalVideoDiTBlock", "DiTConfig",
    "RMSNorm", "SpatialVSA", "TemporalKVCache", "TimestepEmbedder", "modulate",
    "ring_attention", "sample_action_drop_mask", "ulysses_attention", "make_linear",
    "RuntimeContext", "sdpa_attention_context", "gather_frames", "QUANTIZATION_MODES",
]
