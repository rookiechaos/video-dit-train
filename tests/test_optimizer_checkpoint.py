from datetime import timedelta
from functools import partial
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.checkpoint import read_checkpoint, restore_checkpoint, save_checkpoint
from src.ema import EMAModel
from src.model import CausalVideoDiT, CausalVideoDiTBlock, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext


def _bundle(rank=0, strategy="none"):
    rt = RuntimeContext(
        torch.device("cpu"), "cpu", torch.float32, NoOpScaler(),
        strategy != "none", strategy, rank, rank, 2 if strategy != "none" else 1,
    )
    model = CausalVideoDiT(DiTConfig(
        in_channels=1, action_dim=2, num_frames=4, spatial_size=4, patch_size=2, hidden_dim=16,
        depth=1, num_heads=2, action_dropout=0,
    ))
    ema = EMAModel(model, rt, update_every=2, half_life_clips=8)
    if strategy == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        wrap = partial(transformer_auto_wrap_policy, transformer_layer_cls={CausalVideoDiTBlock})
        model = FSDP(model, auto_wrap_policy=wrap, device_id=rt.device)
    elif strategy == "ddp":
        model = torch.nn.parallel.DistributedDataParallel(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=False)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    return model, ema, optimizer, scheduler, rt


def _step(model, ema, optimizer, scheduler, rt):
    rng = torch.Generator().manual_seed(7)
    latent = torch.randn(2, 1, 4, 4, 4, generator=rng)
    actions = torch.randn(2, 4, 2, generator=rng)
    optimizer.zero_grad(set_to_none=True)
    loss = (model(latent, torch.ones(2, 4), actions) - latent).square().mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    ema.update(model, scheduler.last_epoch, rt, global_batch_clips=2)


def _cross_backend_resume(rank, root):
    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30),
    )
    try:
        # Only the writer sees the full zero-initialized projection. Both peers must reject it.
        cold = _bundle(rank, "fsdp")
        try:
            save_checkpoint(root / "cold.pt", *cold, 1, {}, benchmark={"best": {"step": 1}})
        except ValueError as exc:
            if "FSDP benchmark weights validation failed on ranks [0]" not in str(exc):
                raise
        else:
            raise AssertionError(f"Rank {rank} accepted a cold FSDP best checkpoint.")
        del cold
        torch.manual_seed(19)
        reference = _bundle()
        _step(*reference)
        _step(*reference)
        path = root / "resume.pt"
        if rank == 0:
            save_checkpoint(path, *reference, 2, {})
        dist.barrier()

        # Exercise both directions, including an intervening sharded resume.
        for step, strategy in enumerate(("fsdp", "fsdp", "ddp", "fsdp", "none"), start=3):
            source = read_checkpoint(path)
            if step == 3:
                # Legacy single-device runs could still have an FSDP YAML.
                source["config"]["train"] = {"dist_strategy": "fsdp"}
                source["optimizer"]["param_groups"][0].pop("param_names")
            restored = _bundle(rank, strategy)
            restore_checkpoint(source, *restored)
            _step(*reference)
            _step(*restored)
            dist.barrier()
            if rank == 0:
                torch.testing.assert_close(restored[1].state_dict(), reference[1].state_dict())
                torch.testing.assert_close(restored[1].schedule_state_dict(), reference[1].schedule_state_dict())
            if strategy != "fsdp":
                plain = restored[0].module if strategy == "ddp" else restored[0]
                torch.testing.assert_close(plain.state_dict(), reference[0].state_dict())
                torch.testing.assert_close(restored[2].state_dict(), reference[2].state_dict())
            if strategy != "none":
                save_checkpoint(path, *restored, step, {}, benchmark={"best": {"step": step}})
                dist.barrier()
    finally:
        dist.destroy_process_group()


class OptimizerCheckpointTest(unittest.TestCase):
    def test_resume_uses_destination_adamw_backend_and_saved_ema_cadence(self):
        source = _bundle()
        _step(*source)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            save_checkpoint(path, *source, 1, {})
            state = read_checkpoint(path)
        state["optimizer"]["param_groups"][0].update(capturable=True, fused=True)
        destination = _bundle()
        destination[1].update_every = 10
        restore_checkpoint(state, *destination, inherit_ema_interval=True)
        self.assertEqual(destination[1].update_every, 2)
        self.assertFalse(destination[2].param_groups[0]["capturable"])
        self.assertFalse(destination[2].param_groups[0]["fused"])
        _step(*source)
        _step(*destination)
        torch.testing.assert_close(destination[0].state_dict(), source[0].state_dict())
        torch.testing.assert_close(destination[1].state_dict(), source[1].state_dict())
        torch.testing.assert_close(destination[2].state_dict(), source[2].state_dict())

    def test_invalid_checkpoint_steps_cannot_start_training(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            for step in (0, -1, 1.5, True):
                torch.save({"step": step}, path)
                with self.subTest(step=step), self.assertRaisesRegex(ValueError, "positive integer"):
                    read_checkpoint(path)

    def test_reordered_plain_optimizer_uses_saved_names(self):
        model, ema, _, _, rt = _bundle()
        optimizer = torch.optim.AdamW(reversed(list(model.parameters())))
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
        _step(model, ema, optimizer, scheduler, rt)
        restored = _bundle()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, ema, optimizer, scheduler, rt, 1, {})
            restore_checkpoint(read_checkpoint(path), *restored)
        for old, new in zip(model.parameters(), restored[0].parameters(), strict=True):
            torch.testing.assert_close(optimizer.state[old], restored[2].state[new], rtol=0, atol=0)

    def test_named_and_numbered_state_match_and_invalid_moments_are_rejected(self):
        bundle = _bundle()
        _step(*bundle)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, *bundle, 1, {})
            ckpt = read_checkpoint(path)
        saved = ckpt["optimizer"]
        group = saved["param_groups"][0]
        names = group.pop("param_names")
        saved["state"] = {names[key]: value for key, value in saved["state"].items()}
        group["params"] = list(reversed(names))
        restored = _bundle()
        restore_checkpoint(ckpt, *restored)
        torch.testing.assert_close(restored[2].state_dict(), bundle[2].state_dict(), rtol=0, atol=0)

        saved["state"][names[0]]["exp_avg"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "exp_avg shape"):
            restore_checkpoint(ckpt, *_bundle())
        group["params"][0] = "unknown"
        with self.assertRaisesRegex(ValueError, "parameter names"):
            restore_checkpoint(ckpt, *_bundle())

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is required.")
    def test_two_rank_fsdp_and_replicated_adamw_resume_match_uninterrupted_updates(self):
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                probe.listen()
        except PermissionError:
            self.skipTest("FSDP checkpoint testing requires permission to listen on loopback.")
        with TemporaryDirectory() as directory:
            mp.spawn(_cross_backend_resume, args=(Path(directory).resolve(),), nprocs=2)


if __name__ == "__main__":
    unittest.main()
