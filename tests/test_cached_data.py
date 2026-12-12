from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.data import CachedEpisodeDataset, CachedVideoActionDataset, build_dataloader
from src.model import DiTConfig
from src.runtime import NoOpScaler, RuntimeContext


class CachedDataValidationTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.data_dir = Path(work.name)
        self.clip = self.data_dir / "val" / "clip_000001.pt"
        self.episode = self.data_dir / "episodes" / "val" / "episode_000001.pt"
        self.clip.parent.mkdir(parents=True)
        self.episode.parent.mkdir(parents=True)
        self.config = DiTConfig(in_channels=2, spatial_size=4, num_frames=2, action_dim=2)

    def write_sample(self, latent, action):
        for path in (self.clip, self.episode):
            torch.save({"latent": latent, "action": action}, path)

    def read_clip(self):
        return CachedVideoActionDataset(str(self.data_dir), "val", 1, self.config)[0]

    def read_episode(self):
        return CachedEpisodeDataset(str(self.data_dir), "val", 2, self.config)[0]

    def test_training_and_validation_cannot_consume_a_replaced_clip(self):
        rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        cfg = {"data": {"data_dir": str(self.data_dir)}, "train": {"batch_size": 1}}
        for split in ("train", "val"):
            path = self.data_dir / split / self.clip.name
            path.parent.mkdir(exist_ok=True)
            sample = {"latent": torch.ones(2, 2, 4, 4), "action": torch.zeros(2, 2)}
            torch.save(sample, path)
            loader, _ = build_dataloader(cfg, self.config, rt, split)
            torch.testing.assert_close(next(iter(loader))["latent"][0], sample["latent"])
            replacement = path.with_suffix(".new")
            torch.save({**sample, "latent": sample["latent"] + 1}, replacement)
            replacement.replace(path)
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "changed after loader creation"):
                next(iter(loader))

    def test_rejects_incompatible_latent_and_action_shapes(self):
        valid_latent = torch.zeros(2, 3, 4, 4)
        valid_action = torch.zeros(3, 2)
        invalid_samples = (
            (torch.zeros(2, 3, 2, 8), valid_action, "latent shape"),
            (torch.zeros(3, 3, 4, 4), valid_action, "latent shape"),
            (valid_latent, torch.zeros(3, 1), "action shape"),
            (valid_latent, torch.zeros(4, 2), "action shape"),
        )
        for latent, action, error in invalid_samples:
            self.write_sample(latent, action)
            for reader in (self.read_clip, self.read_episode):
                with self.subTest(latent=latent.shape, action=action.shape, reader=reader.__name__):
                    with self.assertRaisesRegex(ValueError, error):
                        reader()

    def test_rejects_nonfinite_values_in_consumed_prefix(self):
        for bad_latent, bad_action in ((torch.nan, 0.0), (0.0, -torch.inf), (1e100, 0.0)):
            latent = torch.zeros(2, 3, 4, 4, dtype=torch.float64)
            action = torch.zeros(3, 2)
            latent[0, 0, 0, 0] = bad_latent
            action[1, 0] = bad_action
            self.write_sample(latent, action)
            for reader in (self.read_clip, self.read_episode):
                with self.subTest(latent=bad_latent, action=bad_action, reader=reader.__name__):
                    with self.assertRaisesRegex(ValueError, r"000001\.pt.*nonfinite"):
                        reader()

    def test_untouched_tail_and_short_episodes_do_not_invalidate_prefix(self):
        latent = torch.ones(2, 3, 4, 4, dtype=torch.float16)
        action = torch.ones(3, 2, dtype=torch.float16)
        latent[:, 2] = torch.inf
        action[2] = torch.nan
        self.write_sample(latent, action)
        torch.save(
            {"latent": latent[:, :1], "action": action[:1]},
            self.episode.with_name("episode_000000.pt"),
        )
        for reader in (self.read_clip, self.read_episode):
            sample = reader()
            torch.testing.assert_close(sample["latent"], torch.ones(2, 2, 4, 4))
            torch.testing.assert_close(sample["action"], torch.ones(2, 2))


if __name__ == "__main__":
    unittest.main()
