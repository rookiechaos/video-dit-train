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

    @property
    def is_main(self) -> bool:
        return self.rank == 0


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


def setup_runtime(prefer_fp16: bool = False, dist_strategy: str = "ddp", seed: int = 42) -> RuntimeContext:
    if torch.cuda.is_available():
        device_type = "cuda"
    elif torch.backends.mps.is_available():
        device_type = "mps"
    else:
        device_type = "cpu"

    launched = "RANK" in os.environ
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if launched else 1
    if world_size > 1 and device_type != "cuda":
        raise ValueError("Multi-process torchrun requires CUDA.")
    if world_size > 1 and dist_strategy not in ("ddp", "fsdp"):
        raise ValueError("Multi-process torchrun requires train.dist_strategy to be 'ddp' or 'fsdp'.")

    is_dist = launched and device_type == "cuda" and dist_strategy != "none"
    if is_dist:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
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

    full_seed = seed + rank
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
