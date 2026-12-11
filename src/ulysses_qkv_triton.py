from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable


_BLOCK_SIZE = 256
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@lru_cache(maxsize=1)
def _layout_kernels():
    # Older Triton versions resolve language intrinsics through kernel globals.
    global tl
    try:
        import triton
        from triton import language as tl
    except ImportError as exc:
        raise RuntimeError("Triton Ulysses Q/K/V staging requires the Triton package.") from exc

    @triton.jit
    def pack_layout(
        q, k, v, wire,
        groups: tl.constexpr, batch: tl.constexpr, local_heads: tl.constexpr,
        frames: tl.constexpr, channels: tl.constexpr,
        q_b: tl.constexpr, q_h: tl.constexpr, q_t: tl.constexpr, q_d: tl.constexpr,
        k_b: tl.constexpr, k_h: tl.constexpr, k_t: tl.constexpr, k_d: tl.constexpr,
        v_b: tl.constexpr, v_h: tl.constexpr, v_t: tl.constexpr, v_d: tl.constexpr,
        reverse: tl.constexpr, block: tl.constexpr,
    ):
        offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
        projection = tl.program_id(1)
        group_width = batch * local_heads * frames * channels
        valid = offset < groups * group_width

        channel = offset % channels
        frame = offset // channels % frames
        local_head = offset // (channels * frames) % local_heads
        example = offset // (channels * frames * local_heads) % batch
        group = offset // group_width
        head = group * local_heads + local_head
        wire_offset = (group * 3 + projection) * group_width + offset % group_width

        if projection == 0:
            source = q
            source_offset = example * q_b + head * q_h + frame * q_t + channel * q_d
        elif projection == 1:
            source = k
            source_offset = example * k_b + head * k_h + frame * k_t + channel * k_d
        else:
            source = v
            source_offset = example * v_b + head * v_h + frame * v_t + channel * v_d

        if reverse:
            values = tl.load(wire + wire_offset, mask=valid)
            tl.store(source + source_offset, values, mask=valid)
        else:
            values = tl.load(source + source_offset, mask=valid)
            tl.store(wire + wire_offset, values, mask=valid)

    @triton.jit
    def unpack_layout(
        wire, time,
        groups: tl.constexpr, batch: tl.constexpr, local_heads: tl.constexpr,
        frames: tl.constexpr, channels: tl.constexpr,
        wire_g: tl.constexpr, wire_p: tl.constexpr, wire_b: tl.constexpr,
        wire_h: tl.constexpr, wire_t: tl.constexpr, wire_d: tl.constexpr,
        reverse: tl.constexpr, block: tl.constexpr,
    ):
        # Decode the contiguous [projection, batch, head, group, frame, channel] order.
        offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
        valid = offset < 3 * batch * local_heads * groups * frames * channels
        channel = offset % channels
        frame = offset // channels % frames
        group = offset // (channels * frames) % groups
        head = offset // (channels * frames * groups) % local_heads
        example = offset // (channels * frames * groups * local_heads) % batch
        projection = offset // (channels * frames * groups * local_heads * batch)
        wire_offset = (
            group * wire_g + projection * wire_p + example * wire_b
            + head * wire_h + frame * wire_t + channel * wire_d
        )

        if reverse:
            values = tl.load(time + offset, mask=valid)
            tl.store(wire + wire_offset, values, mask=valid)
        else:
            values = tl.load(wire + wire_offset, mask=valid)
            tl.store(time + offset, values, mask=valid)

    return pack_layout, unpack_layout


def validate_triton_qkv_device(device: torch.device) -> None:
    """Check the optional NVIDIA Triton backend before starting collectives."""
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        raise ValueError("Triton Ulysses Q/K/V staging requires an NVIDIA CUDA device.")
    if torch.cuda.get_device_capability(device) < (8, 0):
        raise ValueError("Triton Ulysses Q/K/V staging requires an Ampere or newer NVIDIA GPU (sm_80+).")
    _layout_kernels()


def _launch_pack(q, k, v, wire, *, reverse=False):
    if wire.numel() == 0:
        return
    kernel, _ = _layout_kernels()
    groups, _, batch, local_heads, frames, channels = wire.shape
    elements = wire.numel() // 3
    grid = ((elements + _BLOCK_SIZE - 1) // _BLOCK_SIZE, 3)
    with torch.cuda.device(wire.device):
        kernel[grid](
            q, k, v, wire, groups, batch, local_heads, frames, channels,
            *q.stride(), *k.stride(), *v.stride(), reverse, _BLOCK_SIZE,
        )


def _launch_unpack(wire, time, *, reverse=False):
    if wire.numel() == 0:
        return
    _, kernel = _layout_kernels()
    groups, _, batch, local_heads, frames, channels = wire.shape
    grid = ((wire.numel() + _BLOCK_SIZE - 1) // _BLOCK_SIZE,)
    with torch.cuda.device(wire.device):
        kernel[grid](
            wire, time, groups, batch, local_heads, frames, channels, *wire.stride(), reverse, _BLOCK_SIZE,
        )


class _PackQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, group_size):
        ctx.input_shape = q.shape
        batch, heads, frames, channels = q.shape
        wire = q.new_empty((group_size, 3, batch, heads // group_size, frames, channels))
        _launch_pack(q, k, v, wire)
        return wire

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_wire):
        q, k, v = (grad_wire.new_empty(ctx.input_shape) for _ in range(3))
        _launch_pack(q, k, v, grad_wire.contiguous(), reverse=True)
        return q, k, v, None


class _UnpackQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, wire):
        ctx.wire_shape = wire.shape
        groups, _, batch, local_heads, frames, channels = wire.shape
        time = wire.new_empty((3, batch, local_heads, groups * frames, channels))
        _launch_unpack(wire, time)
        return time

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_time):
        wire = grad_time.new_empty(ctx.wire_shape)
        _launch_unpack(wire, grad_time.contiguous(), reverse=True)
        return wire


def pack_qkv_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group_size: int) -> torch.Tensor:
    """Pack strided Q, K and V into contiguous [group, 3, batch, local_heads, time, channels]."""
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("Q, K and V must have the same [batch, heads, time, channels] shape.")
    if type(group_size) is not int or group_size < 1 or q.shape[1] % group_size:
        raise ValueError("The head count must be divisible by the positive group size.")
    if q.dtype not in _DTYPES or any(tensor.dtype != q.dtype or tensor.device != q.device for tensor in (k, v)):
        raise ValueError("Q, K and V must share a supported floating dtype and device.")
    validate_triton_qkv_device(q.device)
    return _PackQKV.apply(q, k, v, group_size)


def unpack_qkv_triton(time_shards: torch.Tensor) -> torch.Tensor:
    """Unpack received shards into contiguous [3, batch, local_heads, full_time, channels]."""
    if time_shards.ndim != 6 or time_shards.shape[0] < 1 or time_shards.shape[1] != 3:
        raise ValueError("Expected time shards with shape [group, 3, batch, local_heads, time, channels].")
    if time_shards.dtype not in _DTYPES:
        raise ValueError("Time shards must have a supported floating dtype.")
    validate_triton_qkv_device(time_shards.device)
    return _UnpackQKV.apply(time_shards)
