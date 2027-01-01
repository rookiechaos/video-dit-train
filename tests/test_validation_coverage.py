"""Check validation coverage, case-level noise and replica padding on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.train_video import _recipe
from src.data import build_dataloader
from src.ema import EMAModel
from src.model import DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from src.training_loss import evaluate_val_loss
from src.vae_training import _validate
from src.video_vae import VideoVAE


def runtime(rank=0, world=1, sequence=1):
    return RuntimeContext(
        torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), world > 1, "ddp", rank, rank, world,
        sequence_parallel_size=sequence,
    )


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.observed = {}

    def forward(self, x, t, actions):
        for i, key in enumerate(actions[:, 0, 0].tolist()):
            self.observed[int(key)] = (x[i].clone(), t[i].clone())
        return torch.zeros_like(x)


class ValidationCoverageTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = DiTConfig(in_channels=1, spatial_size=4, patch_size=2, num_frames=4, action_dim=1)
        (self.root / "val").mkdir()

    def make_clips(self, count):
        for i in range(count):
            item = {"latent": torch.zeros(1, 4, 4, 4), "action": torch.full((4, 1), float(i)), "episode_index": i // 2}
            torch.save(item, self.root / "val" / f"clip_{i:06}.pt")

    def loader(self, rt, limit, batch_size=4):
        cfg = {
            "data": {"data_dir": str(self.root)},
            "train": {"batch_size": 1, "val_batch_size": batch_size, "val_batches": limit},
        }
        return build_dataloader(cfg, self.model, rt, "val", exact_resume=not rt.is_dist)[0]

    def test_local_defaults_cover_all_vae_and_dit_clips_including_a_partial_batch(self):
        cfg, _, _ = _recipe(Path(__file__).resolve().parents[1] / "configs/local_video.yaml")
        self.assertIsNone(cfg["train"]["val_batches"])
        self.assertIsNone(cfg["vae"]["val_batches"])
        self.make_clips(90)
        loader = self.loader(runtime(), cfg["train"]["val_batches"])
        self.assertEqual(list(loader.sampler), list(range(90)))
        self.assertEqual([len(batch["action"]) for batch in loader], [4] * 22 + [2])

        model = VideoVAE(channels=4, latent_channels=2).eval()
        rgb = torch.randint(256, (19, 3, 4, 16, 16), dtype=torch.uint8)
        reconstruction, temporal = _validate(model, rgb, cfg["vae"], torch.device("cpu"))
        x = rgb.float() / 127.5 - 1
        pred = model(x, sample=False)[0]
        self.assertAlmostEqual(reconstruction, (x - pred).abs().mean().item(), places=5)
        self.assertAlmostEqual(temporal, (x.diff(dim=2) - pred.diff(dim=2)).abs().mean().item(), places=5)

    def test_quick_check_spans_the_sorted_split_with_a_fixed_global_budget(self):
        self.make_clips(90)
        single = self.loader(runtime(), 8)
        chosen = list(single.sampler)
        self.assertEqual(len(single.dataset), 90)
        self.assertEqual(single.dataset.case_id(0), "val/clip_000000.pt")
        self.assertEqual(len(set(chosen)), 32)
        self.assertEqual(len({i // 2 for i in chosen}), 32)
        self.assertEqual({i // 18 for i in chosen}, set(range(5)))
        self.assertEqual(chosen, list(single.sampler))
        ranks = [list(self.loader(runtime(r, 4, 2), 8, batch_size=2).sampler) for r in range(4)]
        self.assertEqual(ranks[0], ranks[1])
        self.assertEqual(ranks[2], ranks[3])
        self.assertEqual(chosen[::2], ranks[0])
        self.assertEqual(chosen[1::2], ranks[2])
        probe, rt = Probe(), runtime()
        full = self.loader(rt, None)
        evaluate_val_loss(probe, EMAModel(probe, rt), full, rt, 0.0, 0.0, max_batches=8)
        self.assertEqual(list(probe.observed), chosen)
        self.assertEqual(list(full.sampler), list(range(90)))
        for invalid in (0, -1, False, 2.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "val_batches"):
                self.loader(runtime(), invalid)

    def test_fixed_case_draws_match_across_caps_batches_ranks_and_ema(self):
        self.make_clips(13)
        for shared in (True, False):
            before = torch.get_rng_state()

            def evaluate(rt, limit, batch_size):
                loader = self.loader(rt, limit, batch_size)
                probe = Probe()
                ema = EMAModel(probe, rt)
                totals = []

                def gather(stats, _rt):
                    totals.append(stats.clone())
                    return stats

                with patch("src.evaluation.flow_loss.all_reduce_sum", side_effect=gather):
                    scores = evaluate_val_loss(
                        probe, ema, loader, rt, 0.0 if shared else 0.8, 0.2,
                        max_batches=limit, shared_clip_time=shared,
                    )
                self.assertEqual(*scores)
                torch.testing.assert_close(probe.observed, ema.ema_model.observed, atol=0, rtol=0)
                return probe.observed, scores[0], totals

            all_inputs, single_loss, _ = evaluate(runtime(), None, 4)
            self.assertEqual(set(all_inputs), set(range(13)))
            partial, _, _ = evaluate(runtime(), 2, 3)
            self.assertEqual(len(partial), 6)
            combined = []
            for rank in range(3):
                inputs, _, totals = evaluate(runtime(rank, 3), None, 2)
                combined.extend(totals)
                for key, value in inputs.items():
                    torch.testing.assert_close(value, all_inputs[key], atol=0, rtol=0)
            for key, value in partial.items():
                torch.testing.assert_close(value, all_inputs[key], atol=0, rtol=0)
            loss, _, samples = torch.stack(combined).sum(0).tolist()
            self.assertEqual(samples, 13)
            self.assertAlmostEqual(loss / samples, single_loss, places=6)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
