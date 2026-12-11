from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from src.runtime import sdpa_attention_context
from src.ulysses_attention import ulysses_attention


def _assert_dense_parity(rank: int, rendezvous: str, backend: str, qkv_pack: str) -> None:
    is_cuda = backend == "nccl"
    device = torch.device("cuda", rank) if is_cuda else torch.device("cpu")
    if is_cuda:
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = dist.group.WORLD
        group_rank = dist.get_rank(group)
        batch, heads, local_time, head_dim = 2, 6, 5, 7
        full_time = 2 * local_time
        dtype = torch.float32 if is_cuda else torch.float64
        generator = torch.Generator().manual_seed(71)

        def random_tensor(*shape: int) -> torch.Tensor:
            return torch.randn(shape, dtype=dtype, generator=generator).to(device)

        q = random_tensor(batch, heads, head_dim, full_time).transpose(-2, -1).requires_grad_()
        k = random_tensor(batch, 2 * heads, full_time, head_dim)[:, ::2].requires_grad_()
        v = random_tensor(batch, heads, full_time, 2 * head_dim + 1)[..., 1::2].requires_grad_()
        operands = (q, k, v)
        local_frames = slice(group_rank * local_time, (group_rank + 1) * local_time)
        local_operands = tuple(operand[:, :, local_frames].detach().requires_grad_() for operand in operands)
        if any(operand.is_contiguous() for operand in local_operands):
            raise AssertionError("Parity test requires noncontiguous local Q, K, and V.")
        upstream = random_tensor(batch, heads, full_time, head_dim)

        actual = ulysses_attention(*local_operands, group, qkv_pack=qkv_pack)
        actual.backward(upstream[:, :, local_frames])
        with sdpa_attention_context(device.type):
            expected = F.scaled_dot_product_attention(*operands, is_causal=True)
        expected.backward(upstream)

        tolerances = {"rtol": 2e-4, "atol": 2e-5} if is_cuda else {"rtol": 1e-8, "atol": 1e-9}
        torch.testing.assert_close(actual, expected[:, :, local_frames], **tolerances)
        for local, full in zip(local_operands, operands, strict=True):
            torch.testing.assert_close(local.grad, full.grad[:, :, local_frames], **tolerances)
    finally:
        dist.destroy_process_group()


class UlyssesAttentionTest(unittest.TestCase):
    def assert_dense_parity(self, backend: str, qkv_pack: str) -> None:
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                probe.listen()
        except PermissionError:
            self.skipTest("Distributed attention parity requires permission to listen on loopback.")
        with TemporaryDirectory(prefix="ulysses-parity-") as directory:
            mp.spawn(
                _assert_dense_parity,
                args=((Path(directory) / "rendezvous").as_uri(), backend, qkv_pack),
                nprocs=2,
            )

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is required.")
    def test_torch_packing_matches_dense_attention_and_gradients(self):
        self.assert_dense_parity("gloo", "torch")

    @unittest.skipUnless(
        dist.is_available() and dist.is_nccl_available() and torch.version.cuda is not None
        and torch.cuda.device_count() >= 2 and find_spec("triton")
        and all(torch.cuda.get_device_capability(index)[0] >= 8 for index in range(2)),
        "Triton and two Ampere-or-newer NVIDIA devices with NCCL are required.",
    )
    def test_triton_packing_matches_dense_attention_and_gradients(self):
        self.assert_dense_parity("nccl", "triton")


if __name__ == "__main__":
    unittest.main()
