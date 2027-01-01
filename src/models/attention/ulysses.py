import torch
import torch.distributed as dist
import torch.nn.functional as F

from src.runtime import ULYSSES_QKV_PACK_BACKENDS, sdpa_attention_context


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
        ctx.group = group
        received = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        dist.all_to_all_single(received, tensor.contiguous(), group=group)
        return received

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        # An equal-chunk exchange is its own inverse across the group.
        return _AllToAll.apply(grad_output, ctx.group), None


def ulysses_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group: dist.ProcessGroup | None,
    *,
    qkv_pack: str = "torch",
) -> torch.Tensor:
    """Compute causal attention over contiguous time shards ordered by group rank."""
    if qkv_pack not in ULYSSES_QKV_PACK_BACKENDS:
        raise ValueError("Ulysses QKV packing must be 'torch' or 'triton'.")
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Ulysses expects matching [batch, heads, local_time, head_dim] tensors.")

    group_size = dist.get_world_size(group) if dist.is_initialized() else 1
    batch, heads, local_time, head_dim = q.shape
    if group_size < 1 or heads % group_size:
        raise ValueError("Ulysses requires the attention head count to be divisible by the context group size.")
    if group_size == 1:
        if qkv_pack == "triton":
            raise ValueError("Triton QKV packing requires at least two Ulysses ranks.")
        with sdpa_attention_context(q.device.type):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    local_heads = heads // group_size
    # Send a subset of heads to each rank and concatenate the received time shards.
    if qkv_pack == "triton":
        from src.models.attention.ulysses_qkv_triton import (
            pack_qkv_triton,
            unpack_qkv_triton,
        )

        head_shards = pack_qkv_triton(q, k, v, group_size)
    else:
        head_shards = torch.stack([
            tensor.reshape(batch, group_size, local_heads, local_time, head_dim).transpose(0, 1)
            for tensor in (q, k, v)
        ], dim=1)
    time_shards = _AllToAll.apply(head_shards, group)
    if qkv_pack == "triton":
        qkv = unpack_qkv_triton(time_shards)
    else:
        qkv = time_shards.permute(1, 2, 3, 0, 4, 5).reshape(3, batch, local_heads, group_size * local_time, head_dim)
    q, k, v = qkv.unbind(0)

    with sdpa_attention_context(q.device.type):
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # Return all heads for the original local time shard.
    attended = attended.reshape(batch, local_heads, group_size, local_time, head_dim)
    head_shards = _AllToAll.apply(attended.permute(2, 0, 1, 3, 4), group)
    return head_shards.transpose(0, 1).reshape(batch, heads, local_time, head_dim)
