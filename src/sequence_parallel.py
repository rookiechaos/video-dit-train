import torch
import torch.distributed as dist


class _GatherFrames(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local_frames: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
        shard = local_frames.movedim(2, 0).contiguous()
        size = dist.get_world_size(group)
        output = shard.new_empty((size * shard.shape[0], *shard.shape[1:]))
        dist.all_gather(list(output.chunk(size)), shard, group=group)
        ctx.group = group
        ctx.local_length = shard.shape[0]
        return output.movedim(0, 2)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad = grad_output.movedim(2, 0).contiguous()
        group = ctx.group
        local_length = ctx.local_length
        # Sum the replicated loss gradients before returning each time shard.
        if dist.get_backend(group) == "nccl":
            local_grad = grad.new_empty((local_length, *grad.shape[1:]))
            dist.reduce_scatter_tensor(local_grad, grad, group=group)
        else:
            grad = grad.clone()
            dist.all_reduce(grad, group=group)
            local_grad = grad.narrow(0, dist.get_rank(group) * local_length, local_length)
        return local_grad.movedim(0, 2), None


def gather_frames(local_frames: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """Assemble the output sequence with a summed gradient for its local shard."""
    return _GatherFrames.apply(local_frames, group)
