from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from scripts.pusht_baseline import _cache_options, check_cache
from src.data import CachedVideoActionDataset
from src.model import DiTConfig
from src.pusht_provenance import training_cache_provenance, verify_training_split
from src.runtime import NoOpScaler, RuntimeContext
from train import main


class PushTProvenanceTest(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.config = {
            "model": {"num_frames": 4, "in_channels": 1, "spatial_size": 4, "action_dim": 2,
                      "depth": 1, "hidden_dim": 16, "num_heads": 2},
            "train": {"batch_size": 2, "max_steps": 1, "lr": 0.001, "val_batches": 1},
            "benchmark": {"enabled": True, "num_samples": 2, "context_frames": 2, "prediction_frames": 2,
                          "sampling_steps": 1, "rollout_horizon": 4},
            "pusht": {"repo_id": "fixture", "dataset_revision": "d" * 40, "vae_id": "unused",
                      "vae_revision": "e" * 40, "image_size": 32, "stride": 2, "max_episodes": 10,
                      "val_ratio": 0.2, "test_ratio": 0.2, "encode_batch_size": 2},
        }

    def make_cache(self, name, train_count=2):
        cache = self.root / name
        cache.mkdir()
        spec = self.config["pusht"]
        stats = {"min": torch.zeros(2), "max": torch.ones(2), "scale": torch.ones(2)}
        torch.save(stats, cache / "action_stats.pt")
        manifest = {
            "schema_version": 1, "splits": {},
            "preprocessing": {**_cache_options(self.config), "save_episodes": True},
            "dataset": {"repo_id": spec["repo_id"], "revision": spec["dataset_revision"]},
            "vae": {"repo_id": spec["vae_id"], "revision": spec["vae_revision"], "scaling_factor": 1.0},
            "action_normalization": {"fit_split": "train", **{k: v.tolist() for k, v in stats.items()}},
        }
        first = 0
        for split, count in (("train", train_count), ("val", 2), ("test", 2)):
            (cache / split).mkdir()
            episodes = []
            for index in range(count):
                episode = first + index
                entry = {"episode_index": episode, "frames": 8, "clip_count": 3,
                         "first_frame_index": 7, "last_frame_index": 14}
                episodes.append(entry)
                for offset, start in enumerate((0, 2, 4)):
                    item = {"episode_index": episode, "frame_index": torch.arange(7 + start, 11 + start),
                            "action": torch.zeros(4, 2), "latent": torch.full((1, 4, 4, 4), episode, dtype=torch.float16)}
                    torch.save(item, cache / split / f"clip_{3 * index + offset:06d}.pt")
                if split != "train":
                    directory = cache / "episodes" / split
                    directory.mkdir(parents=True, exist_ok=True)
                    item = {"episode_index": episode, "frame_index": torch.arange(7, 15),
                            "action": torch.zeros(8, 2), "latent": torch.full((1, 8, 4, 4), episode, dtype=torch.float16)}
                    torch.save(item, directory / f"episode_{episode:06d}.pt")
            manifest["splits"][split] = {"episode_count": count, "clip_count": 3 * count, "episodes": episodes}
            first += count
        (cache / "cache_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return cache

    def test_baseline_validates_actual_strided_window_starts(self):
        cache = self.make_cache("valid")
        self.assertEqual(check_cache(self.config, cache)["splits"]["train"]["clips"], 6)
        for split in ("train", "val", "test"):
            path = cache / split / "clip_000001.pt"
            sample = torch.load(path, weights_only=True)
            for start in (7, 10):
                with self.subTest(split=split, start=start):
                    torch.save({**sample, "frame_index": torch.arange(start, start + 4)}, path)
                    with self.assertRaisesRegex(ValueError, "window starts differ"):
                        check_cache(self.config, cache)
            torch.save(sample, path)

    def test_training_checkpoint_keeps_original_split_across_warm_start(self):
        a, b = self.make_cache("a"), self.make_cache("b", train_count=6)
        digest = check_cache(self.config, a)["cache_manifest_sha256"]
        check_cache(self.config, b)
        rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        parent = None
        for cache in (b, a):
            output = self.root / f"run_{cache.name}"
            self.config["data"] = {"data_dir": str(cache)}
            self.config["train"]["output_dir"] = str(output)
            path = self.root / "config.yaml"
            path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
            args = ["--config", str(path)] + (["--init-from", str(parent)] if parent else [])
            with patch("train.setup_runtime", return_value=rt), redirect_stdout(StringIO()):
                main(args)
            parent = output / "ckpt_000001.pt"
            state = torch.load(parent, weights_only=True)
            self.assertEqual(state["cache_provenance"]["train_episode_ids"], list(range(6)))
            with self.assertRaisesRegex(ValueError, "trained on held-out"):
                verify_training_split(parent, state, digest, {2, 3, 4, 5}, allow_unverified=True)

    def test_untracked_intermediate_run_preserves_known_conflicts(self):
        cache = self.make_cache("cache")
        config = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, config)
        parent = self.root / "parent.pt"
        torch.save({"cache_provenance": training_cache_provenance(train)}, parent)
        synthetic = CachedVideoActionDataset("", "train", 4, config)
        record = training_cache_provenance(synthetic, parents=(parent,))
        self.assertFalse(record["verified"])
        with self.assertRaisesRegex(ValueError, "trained on held-out"):
            verify_training_split(self.root / "intermediate.pt", {"cache_provenance": record},
                                  record["manifest_sha256s"][0], {1}, allow_unverified=True)

    def test_direct_training_must_not_trust_replaced_clip_or_missing_parent_evidence(self):
        cache = self.make_cache("valid")
        config = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, config)
        original = training_cache_provenance(train)
        self.assertTrue(original["verified"])
        parent = self.root / "legacy.pt"
        torch.save({"config": self.config}, parent)
        self.assertFalse(training_cache_provenance(train, parents=(parent,))["verified"])
        train.files[0].write_bytes((cache / "test" / "clip_000000.pt").read_bytes())
        with self.assertRaisesRegex(ValueError, "outside its manifest split"):
            training_cache_provenance(train)
