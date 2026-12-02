import contextlib
import functools
import os
import random
from dataclasses import dataclass
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass
class RuntimeContext:
    device: torch.device
    device_type: str
    dtype: torch.dtype
    scaler: object
    is_dist: bool
    dist_strategy: str
    rank: int
    local_rank: int
    world_size: int
    sequence_parallel: str = "none"
    sequence_parallel_size: int = 1
    sequence_group: dist.ProcessGroup | None = None

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def sequence_rank(self) -> int:
        return self.rank % self.sequence_parallel_size

    @property
    def data_rank(self) -> int:
        return self.rank // self.sequence_parallel_size

    @property
    def data_world_size(self) -> int:
        return self.world_size // self.sequence_parallel_size


class NoOpScaler:
    """Zero-overhead GradScaler drop-in for MPS or bfloat16 execution."""
    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        pass

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        pass

    def get_scale(self) -> float:
        return 1.0

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state_dict: dict) -> None:
        pass


def setup_runtime(
    prefer_fp16: bool = False,
    dist_strategy: str = "ddp",
    seed: int = 42,
    *,
    sequence_parallel: str = "none",
    sequence_parallel_size: int = 1,
) -> RuntimeContext:
    if torch.cuda.is_available():
        device_type = "cuda"
    elif torch.backends.mps.is_available():
        device_type = "mps"
    else:
        device_type = "cpu"

    launched = "RANK" in os.environ
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if launched else 1
    if sequence_parallel not in ("none", "ring", "ulysses"):
        raise ValueError("train.sequence_parallel must be 'none', 'ring', or 'ulysses'.")
    if type(sequence_parallel_size) is not int or sequence_parallel_size < 1:
        raise ValueError("train.sequence_parallel_size must be a positive integer.")
    if (sequence_parallel == "none") != (sequence_parallel_size == 1):
        raise ValueError("Ring and Ulysses require sequence_parallel_size >= 2. Use size 1 with 'none'.")
    if world_size % sequence_parallel_size:
        raise ValueError("The torchrun world size must be divisible by train.sequence_parallel_size.")
    if world_size > 1 and dist_strategy not in ("ddp", "fsdp"):
        raise ValueError("Multi-process torchrun requires train.dist_strategy to be 'ddp' or 'fsdp'.")
    if world_size > 1 and device_type != "cuda":
        if dist_strategy != "ddp":
            raise ValueError("FSDP requires CUDA. Use DDP to run multiple CPU processes with Gloo.")
        device_type = "cpu"

    is_dist = launched and (device_type == "cuda" or world_size > 1) and dist_strategy != "none"
    sequence_group = None
    if is_dist:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if device_type == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend="nccl" if device_type == "cuda" else "gloo")
        if sequence_parallel_size == world_size and sequence_parallel_size > 1:
            sequence_group = dist.group.WORLD
        elif sequence_parallel_size > 1:
            for first in range(0, world_size, sequence_parallel_size):
                ranks = list(range(first, first + sequence_parallel_size))
                group = dist.new_group(ranks)
                if rank in ranks:
                    sequence_group = group
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device(device_type)
        dist_strategy = "none"

    use_fp16 = (device_type == "cuda") and prefer_fp16
    if use_fp16:
        dtype = torch.float16
        if is_dist and dist_strategy == "fsdp":
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
            scaler = ShardedGradScaler(enabled=True)
        else:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
    else:
        dtype = torch.bfloat16 if device_type in ("cuda", "mps") else torch.float32
        scaler = NoOpScaler()

    # Each sequence group processes shards of the same examples and noise.
    full_seed = seed + rank // sequence_parallel_size
    random.seed(full_seed)
    np.random.seed(full_seed)
    torch.manual_seed(full_seed)
    if device_type == "cuda":
        torch.cuda.manual_seed_all(full_seed)

    return RuntimeContext(
        device=device,
        device_type=device_type,
        dtype=dtype,
        scaler=scaler,
        is_dist=is_dist,
        dist_strategy=dist_strategy,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        sequence_parallel=sequence_parallel,
        sequence_parallel_size=sequence_parallel_size,
        sequence_group=sequence_group,
    )


@contextlib.contextmanager
def model_initialization_rng(rt: RuntimeContext, seed: int):
    """Give all ranks the same CPU model initialization and keep their training RNGs."""
    if rt.world_size == 1:
        yield
        return

    with torch.random.fork_rng(devices=[]):
        shared_rng = torch.Generator(device="cpu").manual_seed(seed)
        torch.set_rng_state(shared_rng.get_state())
        yield


def wrap_model(model: torch.nn.Module, rt: RuntimeContext, block_cls: type) -> torch.nn.Module:
    model = model.to(rt.device)
    if not rt.is_dist or rt.dist_strategy == "none":
        return model

    if rt.dist_strategy == "ddp":
        if rt.device_type == "cpu":
            return DDP(model)
        return DDP(model, device_ids=[rt.local_rank], output_device=rt.local_rank)

    if rt.dist_strategy == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        auto_wrap = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={block_cls})
        mp_policy = MixedPrecision(
            param_dtype=rt.dtype,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        )
        return FSDP(
            model,
            auto_wrap_policy=auto_wrap,
            mixed_precision=mp_policy,
            device_id=rt.local_rank,
        )

    raise ValueError(f"Unsupported dist_strategy: {rt.dist_strategy}")


@contextlib.contextmanager
def sdpa_attention_context(device_type: str):
    if device_type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            yield
    else:
        yield


def sync_device(rt: RuntimeContext) -> None:
    if rt.device_type == "cuda":
        torch.cuda.synchronize(rt.device)
    elif rt.device_type == "mps":
        torch.mps.synchronize()


def get_memory_metrics(rt: RuntimeContext) -> dict[str, float]:
    if rt.device_type == "cuda":
        peak_bytes = torch.cuda.max_memory_allocated(rt.device)
        return {"peak_mem_mb": round(peak_bytes / (1024 ** 2), 1)}
    if rt.device_type == "mps":
        current_bytes = torch.mps.current_allocated_memory()
        return {"current_mem_mb": round(current_bytes / (1024 ** 2), 1)}
    return {}


def cleanup_runtime(rt: RuntimeContext) -> None:
    if rt.is_dist and dist.is_initialized():
        dist.destroy_process_group()
