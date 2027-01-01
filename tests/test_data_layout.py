"""Compatibility tests for the split dataset package and its replay dependencies."""

import subprocess
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from src import data, data_identity
from src.data import cache, datasets, identity, loader, provenance, samplers
from src.models.dit import DiTConfig


class DataLayoutTest(TestCase):
    def test_original_imports_point_to_the_migrated_implementations(self):
        for module, names in (
            (datasets, ("CachedVideoActionDataset", "CachedEpisodeDataset", "simulate_blob", "build_benchmark_dataset")),
            (cache, ("cache_file_version", "uses_video_vae", "_load_cached_prefix", "_load_cached_tensors")),
            (samplers, ("EpisodeBalancedSampler", "ValidationSampler", "_EpochPrefix")),
            (loader, ("build_dataloader",)),
            (provenance, ("benchmark_data_identity",)),
        ):
            for name in names:
                with self.subTest(name=name):
                    implementation = getattr(module, name)
                    self.assertIs(getattr(data, name), implementation)
                    self.assertEqual(implementation.__module__, module.__name__)
        for name in ("training_input_identity", "comparable_data_options", "validation_data_identity"):
            self.assertIs(getattr(data_identity, name), getattr(identity, name))

    def test_original_seed_controls_still_govern_trajectories_and_digests(self):
        model = DiTConfig(num_frames=4, in_channels=1, spatial_size=4, action_dim=2)
        train = datasets.CachedVideoActionDataset("", "train", 99001, model)
        first = train[1]
        original = identity.training_input_identity([train])
        self.assertEqual(data._synthetic_seed("train", 98999), 99999)
        self.assertEqual(data._synthetic_seed("train", 99000), 100032)
        with patch("src.data._SYNTHETIC_TRAIN_SEED_START", 1001):
            torch.testing.assert_close(train[0], first, rtol=0, atol=0)
            self.assertNotEqual(original, identity.training_input_identity([train]))
        self.assertEqual(original, identity.training_input_identity([train]))

    def test_ordered_prefix_hash_matches_the_legacy_wire_format(self):
        # Integer values keep the reference digest independent of random kernels.
        cases = {
            index: {
                "latent": torch.arange(12).reshape(1, 3, 2, 2) + index,
                "action": torch.arange(6).reshape(3, 2) + index,
            }
            for index in (7, 1)
        }
        digest = provenance.benchmark_data_identity(cases, [7, 1], 2)
        self.assertEqual(digest, {"sha256": "8241d435515abb4743f9e68b9789d897a04ba100939552ac705cdb0de3bb12f6"})
        cases[7]["action"][-1] += 1
        self.assertEqual(data.benchmark_data_identity(cases, [7, 1], 2), digest)
        self.assertNotEqual(data.benchmark_data_identity(cases, [1, 7], 2), digest)

    def test_replay_import_does_not_require_training_provenance(self):
        root = Path(__file__).resolve().parents[1]
        probe = """
import sys
import src.data
for name in ("src.data.identity", "src.data_identity", "src.core", "src.pusht_provenance", "src.data.pusht_provenance", "src.data.video_cache", "src.training"):
    if name in sys.modules:
        raise RuntimeError(f"Unexpected training dependency in replay data path: {name}")
"""
        subprocess.run([sys.executable, "-B", "-c", probe], cwd=root, check=True)
