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

    def write_clip(self, index, episode=None, *, legacy_format=False):
        item = {"latent": torch.zeros(2, 4, 4, 4), "action": torch.zeros(4, 2)}
        if episode is not None:
            item["episode_index"] = episode
        torch.save(item, self.root / "train" / f"clip_{index:04}.pt", _use_new_zipfile_serialization=not legacy_format)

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
