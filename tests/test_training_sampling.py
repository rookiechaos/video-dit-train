from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.data import build_dataloader
from src.model import DiTConfig
from src.noise import SamplerAlignedNoise, euler_timesteps
from src.runtime import NoOpScaler, RuntimeContext


def _runtime(rank=0, world_size=1, sequence_size=1):
    return RuntimeContext(
        torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), world_size > 1, "ddp", rank, rank, world_size,
        sequence_parallel_size=sequence_size,
    )


class EpisodeBalancedSamplingTest(unittest.TestCase):
    def test_default_evaluation_iterators_leave_training_rng_untouched(self):
        cfg = {"data": {}, "train": {"batch_size": 2}}
        before = torch.get_rng_state()
        for split in ("val", "test"):
            loader, _ = build_dataloader(cfg, self.model, _runtime(), split=split)
            next(iter(loader))
            next(iter(loader))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "train").mkdir()
        self.model = DiTConfig(in_channels=2, spatial_size=4, patch_size=2, num_frames=4, action_dim=2)
        self.config = {
            "data": {"data_dir": str(self.root), "sampler": "episode_balanced"},
            "train": {"batch_size": 1, "seed": 17},
        }

    def write_clip(self, index, episode=None, *, legacy_format=False, motion=0, split="train"):
        item = {"latent": torch.zeros(2, 4, 4, 4), "action": torch.zeros(4, 2)}
        item["latent"][:, 1:] = motion
        if episode is not None:
            item["episode_index"] = episode
        split_dir = self.root / split
        split_dir.mkdir(exist_ok=True)
        torch.save(item, split_dir / f"clip_{index:04}.pt", _use_new_zipfile_serialization=not legacy_format)

    def test_variable_length_episodes_have_similar_probability(self):
        self.write_clip(0, 13)
        for index in range(1, 10):
            self.write_clip(index, 22)
        _, sampler = build_dataloader(self.config, self.model, _runtime())
        drawn = Counter()
        for epoch in range(200):
            sampler.set_epoch(epoch)
            drawn.update(sampler)
        self.assertGreater(drawn[0], 900)
        self.assertLess(drawn[0], 1100)
        self.assertEqual(len(drawn), 10)

    def test_sequence_peers_share_epoch_and_data_replicas_have_equal_sizes(self):
        self.config["data"].update(data_dir="", synthetic_samples=19)
        samplers = [build_dataloader(self.config, self.model, _runtime(rank, 4, 2))[1] for rank in range(4)]
        original = [list(sampler) for sampler in samplers]
        for sampler in samplers:
            sampler.set_epoch(3)
        draws = [list(sampler) for sampler in samplers]
        self.assertEqual(list(map(len, draws)), [10] * 4)
        self.assertEqual(draws[0], draws[1])
        self.assertEqual(draws[2], draws[3])
        self.assertNotEqual(draws[0], draws[2])
        self.assertNotEqual(draws, original)
        self.assertEqual(draws, [list(sampler) for sampler in samplers])

    def test_legacy_clip_metadata_required_only_when_opted_in(self):
        self.write_clip(0)
        with self.assertRaisesRegex(ValueError, "clip_0000.pt.*episode_index"):
            build_dataloader(self.config, self.model, _runtime())
        self.config["data"].pop("sampler")
        loader, sampler = build_dataloader(self.config, self.model, _runtime())
        self.assertIsNone(sampler)
        self.assertEqual(next(iter(loader))["latent"].shape, (1, 2, 4, 4, 4))

    def test_balance_can_read_episode_metadata_from_legacy_serialization(self):
        self.write_clip(0, 17, legacy_format=True)
        loader, sampler = build_dataloader(self.config, self.model, _runtime())
        self.assertEqual(list(sampler), [0])
        self.assertEqual(next(iter(loader))["latent"].shape, (1, 2, 4, 4, 4))

    def test_motion_sampling_mixes_with_uniform_draws_without_reweighting_episodes(self):
        for index in range(12):
            self.write_clip(index, 17 if index < 8 else 20, motion=index, legacy_format=index == 11)
        _, baseline = build_dataloader(self.config, self.model, _runtime())
        self.config["data"]["motion_sample_fraction"] = 0.0
        _, explicit_default = build_dataloader(self.config, self.model, _runtime())
        self.assertEqual(list(baseline), list(explicit_default))

        self.config["data"]["motion_sample_fraction"] = 0.25
        _, mixed = build_dataloader(self.config, self.model, _runtime())
        drawn = Counter()
        for epoch in range(256):
            mixed.set_epoch(epoch)
            drawn.update(mixed)
        motion_ratio = sum(drawn[index] for index in (6, 7, 11)) / drawn.total()
        episode_ratio = sum(drawn[index] for index in range(8)) / drawn.total()
        self.assertAlmostEqual(motion_ratio, 0.4375, delta=0.04)
        self.assertAlmostEqual(episode_ratio, 0.5, delta=0.04)

    def test_motion_sampling_keeps_ties_and_leaves_other_splits_unsampled(self):
        for index in range(4):
            self.write_clip(index, 12, motion=0 if index == 0 else 2)
        for split in ("val", "test"):
            self.write_clip(0, motion=0, split=split)
            self.write_clip(1, motion=2, split=split)
        self.config["data"]["motion_sample_fraction"] = 1.0
        _, train = build_dataloader(self.config, self.model, _runtime())
        draws = set()
        for epoch in range(16):
            train.set_epoch(epoch)
            draws.update(train)
        self.assertEqual(draws, {1, 2, 3})
        for split in ("val", "test"):
            loader, sampler = build_dataloader(self.config, self.model, _runtime(), split)
            self.assertIsNone(sampler)
            self.assertEqual(len(list(loader)), 2)

    def test_invalid_motion_fraction_requires_a_cached_episode_sampler(self):
        self.config["data"]["sampler"] = "uniform_clip"
        self.config["data"]["motion_sample_fraction"] = 0.5
        with self.assertRaisesRegex(ValueError, "requires data.sampler: episode_balanced"):
            build_dataloader(self.config, self.model, _runtime())
        self.config["data"].update(data_dir="", sampler="episode_balanced")
        with self.assertRaisesRegex(ValueError, "requires cached training clips"):
            build_dataloader(self.config, self.model, _runtime())
        self.config["data"]["motion_sample_fraction"] = float("nan")
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            build_dataloader(self.config, self.model, _runtime())

    def test_exact_resume_sampler_uses_the_epoch_and_leaves_model_rng_untouched(self):
        self.config["data"].update(data_dir="", sampler="uniform_clip", synthetic_samples=7)
        train, sampler = build_dataloader(self.config, self.model, _runtime(), exact_resume=True)
        val, _ = build_dataloader(self.config, self.model, _runtime(), "val", exact_resume=True)
        rng_state = torch.get_rng_state()
        sampler.set_epoch(3)
        expected = list(sampler)
        next(iter(train))
        next(iter(val))
        torch.testing.assert_close(torch.get_rng_state(), rng_state)
        self.assertIsNot(train.generator, val.generator)
        _, rebuilt = build_dataloader(self.config, self.model, _runtime(), exact_resume=True)
        self.assertNotEqual(list(rebuilt), expected)
        rebuilt.set_epoch(3)
        self.assertEqual(list(rebuilt), expected)


class EulerStratificationTest(unittest.TestCase):
    def test_balanced_selected_rows_and_reconstruction_across_microbatches(self):
        sampler = SamplerAlignedNoise(0.65, 2, 3, 7)
        generator = torch.Generator().manual_seed(23)
        indices, selected = sampler.stratified_batch(24, generator=generator)
        counts = indices[selected].bincount(minlength=7)
        self.assertGreater(selected.sum().item(), 0)
        self.assertLess(selected.sum().item(), 24)
        self.assertLessEqual((counts.max() - counts.min()).item(), 1)

        times = torch.full((24, 6), 0.42)
        micros = [sampler.apply(t, step_indices=i, selected=s)
                  for t, i, s in zip(times.split(4), indices.split(4), selected.split(4), strict=True)]
        aligned, mask = (torch.cat(parts) for parts in zip(*micros, strict=True))
        torch.testing.assert_close(aligned[~selected], times[~selected])
        self.assertTrue(mask[~selected].all())
        self.assertTrue(mask[selected, 2:5].all())
        self.assertFalse(mask[selected, :2].any())
        self.assertFalse(mask[selected, 5:].any())
        self.assertEqual(aligned[selected, :2].count_nonzero().item(), 0)
        expected = torch.tensor(euler_timesteps(7))[indices[selected]]
        torch.testing.assert_close(aligned[selected, 2:5], expected[:, None].expand(-1, 3))

    def test_uniform_mode_preserves_unconditioned_random_draws(self):
        sampler = SamplerAlignedNoise(0.5, 2, 2, 4)
        times = torch.full((12, 5), 0.37)
        generator = torch.Generator().manual_seed(19)
        selected = torch.rand(12, generator=generator) < 0.5
        indices = torch.randint(4, (12,), generator=generator)
        expected = sampler.apply(times, selected=selected, step_indices=indices)
        actual = sampler.apply(times, generator=generator.manual_seed(19))
        for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
            torch.testing.assert_close(actual_tensor, expected_tensor)


if __name__ == "__main__":
    unittest.main()
