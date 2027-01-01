"""Runtime API shared with the immutable training and replay implementation."""

from src.runtime import (
    ULYSSES_QKV_PACK_BACKENDS,
    NoOpScaler,
    RuntimeContext,
    all_reduce_sum,
    cleanup_runtime,
    device_batches,
    dispatch_xla_step,
    get_memory_metrics,
    launch_tpu,
    model_initialization_rng,
    optimizer_step,
    reduce_gradients,
    sdpa_attention_context,
    setup_runtime,
    sync_device,
    wrap_model,
)

__all__ = (
    "ULYSSES_QKV_PACK_BACKENDS", "NoOpScaler", "RuntimeContext", "all_reduce_sum",
    "cleanup_runtime", "device_batches", "dispatch_xla_step", "get_memory_metrics",
    "launch_tpu", "model_initialization_rng", "optimizer_step", "reduce_gradients",
    "sdpa_attention_context", "setup_runtime", "sync_device", "wrap_model",
)
