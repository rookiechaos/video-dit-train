import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


def _ring_peers(group, rank: int, size: int) -> tuple[int, int]:
    previous_rank = (rank - 1) % size
    next_rank = (rank + 1) % size
    if group is None:
        return previous_rank, next_rank
    return dist.get_global_rank(group, previous_rank), dist.get_global_rank(group, next_rank)


def _rotate(packet: torch.Tensor, group, peers: tuple[int, int]) -> torch.Tensor:
    previous_rank, next_rank = peers
    received = torch.empty_like(packet)
    requests = dist.batch_isend_irecv([
        dist.P2POp(dist.isend, packet, next_rank, group),
        dist.P2POp(dist.irecv, received, previous_rank, group),
    ])
    for request in requests:
        request.wait()
    return received


def _attention_scores(q, k, scale: float, causal_mask: torch.Tensor | None) -> torch.Tensor:
    scores = (q @ k.transpose(-2, -1)).mul_(scale)
    if causal_mask is not None:
        scores.masked_fill_(causal_mask, -torch.inf)
    return scores


def _causal_mask(q: torch.Tensor) -> torch.Tensor:
    length = q.shape[-2]
    return torch.ones((length, length), dtype=torch.bool, device=q.device).triu_(diagonal=1)


class _RingAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group) -> torch.Tensor:
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        peers = _ring_peers(group, rank, size)
        scale = q.shape[-1] ** -0.5
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            query = q.to(dtype)
            mask = _causal_mask(q)
            row_max = torch.full_like(query[..., :1], -torch.inf)
            normalizer = torch.zeros_like(row_max)
            numerator = torch.zeros_like(query)
            packet = torch.stack((k, v))

            for shift in range(size):
                owner = (rank - shift) % size
                if owner <= rank:
                    key, value = packet.to(dtype).unbind(0)
                    scores = _attention_scores(query, key, scale, mask if owner == rank else None)
                    new_max = torch.maximum(row_max, scores.amax(dim=-1, keepdim=True))
                    previous_weight = (row_max - new_max).exp()
                    weights = scores.sub_(new_max).exp_()
                    normalizer = normalizer * previous_weight + weights.sum(dim=-1, keepdim=True)
                    numerator = numerator * previous_weight + weights @ value
                    row_max = new_max
                if shift + 1 < size:
                    packet = _rotate(packet, group, peers)

            output = numerator / normalizer

        ctx.group = group
        ctx.save_for_backward(q, k, v, output, row_max, normalizer)
        return output.to(q.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        q, k, v, output, row_max, normalizer = ctx.saved_tensors
        group = ctx.group
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        peers = _ring_peers(group, rank, size)
        scale = q.shape[-1] ** -0.5
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            query = q.to(output.dtype)
            grad = grad_output.to(output.dtype)
            grad_q = torch.zeros_like(query)
            mask = _causal_mask(q)
            correction = (grad * output).sum(dim=-1, keepdim=True)
            grad_kv = torch.zeros_like(query)
            packet = torch.stack((k.to(output.dtype), v.to(output.dtype), grad_kv, grad_kv))

            for shift in range(size):
                owner = (rank - shift) % size
                if owner <= rank:
                    key, value, grad_key, grad_value = packet.unbind(0)
                    scores = _attention_scores(query, key, scale, mask if owner == rank else None)
                    probabilities = scores.sub_(row_max).exp_().div_(normalizer)
                    grad_scores = (grad @ value.transpose(-2, -1) - correction) * probabilities * scale
                    grad_q.add_(grad_scores @ key)
                    grad_key.add_(grad_scores.transpose(-2, -1) @ query)
                    grad_value.add_(probabilities.transpose(-2, -1) @ grad)
                # Carry the accumulated K/V gradients back to their owner.
                packet = _rotate(packet, group, peers)

        return grad_q.to(q.dtype), packet[2].to(k.dtype), packet[3].to(v.dtype), None


def ring_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group) -> torch.Tensor:
    """Compute causal self-attention on equal time shards ordered by group rank."""
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return _RingAttention.apply(q, k, v, group)
