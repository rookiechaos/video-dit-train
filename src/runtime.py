import contextlib
import functools
import os
import random
from dataclasses import dataclass
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


ULYSSES_QKV_PACK_BACKENDS = ("torch", "triton")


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
    ulysses_qkv_pack: str = "torch"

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
    """Zero-overhead GradScaler drop-in for unscaled execution."""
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


def _import_tpu_runtime():
    if os.environ.setdefault("PJRT_DEVICE", "TPU") != "TPU":
        raise ValueError("TPU execution requires PJRT_DEVICE=TPU.")
    try:
        import torch_xla
    except ImportError as exc:
        raise RuntimeError("Install the TPU environment with python -m pip install -r requirements-tpu.txt.") from exc
    return torch_xla


def launch_tpu(worker, args: tuple, processes: str) -> None:
    """Launch one worker per TPU device or a single debug worker."""
    if processes not in ("1", "all"):
        raise ValueError("Use '1' or 'all' for TPU processes.")
    if dist.is_torchelastic_launched():
        raise ValueError("Use the TPU launcher directly with Python.")
    torch_xla = _import_tpu_runtime()
    torch_xla.launch(worker, args=args, debug_single_process=processes == "1")


def _seed_process(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _setup_tpu_runtime(seed: int) -> RuntimeContext:
    torch_xla = _import_tpu_runtime()
    from torch_xla import runtime as xr
    from torch_xla.core import xla_model as xm

    if xr.is_spmd():
        raise ValueError("This TPU launcher uses replicated data parallelism. Disable XLA SPMD mode.")
    device = torch_xla.device()
    world_size = xr.world_size()
    if world_size > 1 and (xr.addressable_device_count() != 1 or xr.local_device_count() != world_size):
        raise ValueError("Multi-device TPU training requires a single host and one TPU device per process.")
    rank = xr.global_ordinal() if world_size > 1 else 0
    local_rank = xr.local_ordinal() if world_size > 1 else 0
    full_seed = seed + rank
    _seed_process(full_seed)
    xm.set_rng_state(full_seed, device=device)
    return RuntimeContext(
        device=device,
        device_type=device.type,
        dtype=torch.bfloat16,
        scaler=NoOpScaler(),
        is_dist=world_size > 1,
        dist_strategy="xla",
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )


def _validate_mps_bfloat16(device: torch.device) -> None:
    """Check that MPS autocast actually runs a matrix multiply in bfloat16."""
    try:
        with torch.no_grad(), torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
            probe = torch.ones((1, 1), dtype=torch.float32, device=device)
            result = probe @ probe
        if result.dtype != torch.bfloat16:
            raise RuntimeError(f"MPS autocast returned {result.dtype} instead of torch.bfloat16.")
        torch.mps.synchronize()
    except (RuntimeError, TypeError) as exc:
        raise RuntimeError(
            "MPS requires working bfloat16 autocast. Use a compatible build of PyTorch 2.6 or newer "
            "on macOS 14 or newer."
        ) from exc


def setup_runtime(
    prefer_fp16: bool = False,
    dist_strategy: str = "ddp",
    seed: int = 42,
    *,
    sequence_parallel: str = "none",
    sequence_parallel_size: int = 1,
    ulysses_qkv_pack: str = "torch",
    accelerator: str = "auto",
    workers: RuntimeContext | None = None,
) -> RuntimeContext:
    if ulysses_qkv_pack not in ULYSSES_QKV_PACK_BACKENDS:
        raise ValueError("train.ulysses_qkv_pack must be 'torch' or 'triton'.")
    if ulysses_qkv_pack == "triton" and sequence_parallel != "ulysses":
        raise ValueError("Triton QKV packing requires train.sequence_parallel: ulysses.")
    if accelerator == "tpu":
        if dist_strategy != "xla" or sequence_parallel != "none" or sequence_parallel_size != 1 or prefer_fp16:
            raise ValueError("TPU requires dist_strategy='xla', dense attention and bfloat16 precision.")
        if workers is not None:
            if workers.device_type != "xla":
                raise ValueError("Expected TPU workers for XLA evaluation.")
            return workers
        return _setup_tpu_runtime(seed)
    if accelerator != "auto" or dist_strategy == "xla":
        raise ValueError("Use accelerator='tpu' with dist_strategy='xla', or accelerator='auto'.")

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
    if ulysses_qkv_pack == "triton" and device_type != "cuda":
        raise ValueError("Triton QKV packing requires NVIDIA CUDA. Use 'torch' for CPU Gloo.")

    is_dist = launched and (device_type == "cuda" or world_size > 1) and dist_strategy != "none"
    sequence_group = None
    if is_dist:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if device_type == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            if ulysses_qkv_pack == "triton":
                from src.models.attention.ulysses_qkv_triton import validate_triton_qkv_device

                validate_triton_qkv_device(device)
        else:
            device = torch.device("cpu")
        if workers is None:
            dist.init_process_group(backend="nccl" if device_type == "cuda" else "gloo")
        elif (workers.device != device or not workers.is_dist or workers.rank != rank
              or workers.world_size != world_size or not dist.is_initialized()):
            raise ValueError("The distributed worker group changed during input validation.")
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
        if device_type == "mps":
            _validate_mps_bfloat16(device)
        scaler = NoOpScaler()

    # Each sequence group processes shards of the same examples and noise.
    full_seed = seed + rank // sequence_parallel_size
    _seed_process(full_seed)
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
        ulysses_qkv_pack=ulysses_qkv_pack,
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
    if not rt.is_dist or rt.dist_strategy in ("none", "xla"):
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


class _XlaBatchSource:
    def __init__(self, loader):
        self.loader = loader
        self.error: Exception | None = None

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        self.error = None
        try:
            yield from self.loader
        except Exception as exc:
            # XLA 2.9 does not propagate exceptions from its host loader thread.
            self.error = exc


class _XlaDeviceBatches:
    def __init__(self, source: _XlaBatchSource, prefetch):
        self.source = source
        self.prefetch = prefetch

    def __len__(self) -> int:
        return len(self.source)

    def __iter__(self):
        received = 0
        for batch in self.prefetch:
            received += 1
            yield batch
        if self.source.error is not None:
            raise self.source.error
        expected = len(self.source)
        if received != expected:
            raise RuntimeError(f"XLA input prefetch returned {received} batches in an epoch with {expected} expected.")


def device_batches(loader, rt: RuntimeContext, *, batches_per_execution: int = 1):
    """Prefetch CPU batches onto XLA devices while retaining the original sampler."""
    if rt.device_type == "xla":
        from torch_xla.distributed.parallel_loader import MpDeviceLoader

        source = _XlaBatchSource(loader)
        prefetch = MpDeviceLoader(source, rt.device, batches_per_execution=batches_per_execution)
        return _XlaDeviceBatches(source, prefetch)
    return loader


def reduce_gradients(optimizer: torch.optim.Optimizer, rt: RuntimeContext) -> None:
    """Average replicated XLA gradients before clipping and the optimizer update."""
    if rt.device_type == "xla" and rt.is_dist:
        import torch_xla.core.xla_model as xm

        xm.reduce_gradients(optimizer)


def optimizer_step(optimizer: torch.optim.Optimizer, rt: RuntimeContext) -> None:
    if rt.device_type != "xla":
        rt.scaler.step(optimizer)
        return
    # Keep changing learning rates out of the compiled XLA update graph.
    rates = [group["lr"] for group in optimizer.param_groups]
    try:
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = torch.as_tensor(rate, device=rt.device, dtype=torch.float32)
        optimizer.step()
    finally:
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate


def all_reduce_sum(tensor: torch.Tensor, rt: RuntimeContext) -> torch.Tensor:
    """Sum rank statistics using the collective for the active backend."""
    if rt.is_dist:
        if rt.device_type == "xla":
            import torch_xla.core.xla_model as xm

            return xm.all_reduce(xm.REDUCE_SUM, tensor)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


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
    elif rt.device_type == "xla":
        import torch_xla

        torch_xla.sync(wait=True)


def dispatch_xla_step(rt: RuntimeContext) -> None:
    """Submit pending XLA operations without blocking the worker."""
    if rt.device_type == "xla":
        import torch_xla

        torch_xla.sync()


def get_memory_metrics(rt: RuntimeContext) -> dict[str, float]:
    if rt.device_type == "cuda":
        peak_bytes = torch.cuda.max_memory_allocated(rt.device)
        return {"peak_mem_mb": round(peak_bytes / (1024 ** 2), 1)}
    if rt.device_type == "mps":
        current_bytes = torch.mps.current_allocated_memory()
        return {"current_mem_mb": round(current_bytes / (1024 ** 2), 1)}
    return {}


def cleanup_runtime(rt: RuntimeContext) -> None:
    if rt.device_type == "xla":
        sync_device(rt)
    elif rt.is_dist and dist.is_initialized():
        dist.destroy_process_group()
