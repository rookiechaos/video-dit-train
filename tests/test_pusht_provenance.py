from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from scripts.eval_benchmark import main as evaluate_benchmark
from scripts.eval_pusht import _run as evaluate_pusht, _validate_cache_splits
from scripts.pusht_baseline import _cache_options, check_cache
from src.data import CachedEpisodeDataset, CachedVideoActionDataset
from src.model import DiTConfig
from src.pusht_provenance import (
    benchmark_split_metadata, capture_checkpoint_sources, score_windows, training_cache_provenance, verify_training_split,
)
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

    @staticmethod
    def save_episode(cache, split, episode):
        """Mirror the preprocessor's indexed sliding clips after changing an episode."""
        index = episode["episode_index"]
        torch.save(episode, cache / "episodes" / split / f"episode_{index:06d}.pt")
        for clip in (cache / split).glob("clip_*.pt"):
            item = torch.load(clip, weights_only=True)
            if item["episode_index"] == index:
                offsets = item["frame_index"] - episode["frame_index"][0]
                item.update(latent=episode["latent"][:, offsets], action=episode["action"][offsets])
                torch.save(item, clip)

    def test_framewise_vae_must_match_even_without_selection(self):
        cache = self.make_cache("frame_vae")
        train = CachedVideoActionDataset(str(cache), "train", 0, DiTConfig.from_mapping(self.config["model"]))
        manifest = cache / "cache_manifest.json"
        original = json.loads(manifest.read_bytes())

        def write(**changes):
            entry = {**original["vae"], **changes}
            manifest.write_text(json.dumps({**original, "vae": entry}))

        legacy = training_cache_provenance(train)
        old = capture_checkpoint_sources(self.root / "old.pt", {"cache_provenance": legacy})
        unbound = capture_checkpoint_sources(self.root / "unbound.pt", {
            "cache_provenance": {key: value for key, value in legacy.items() if key != "vae"},
        })
        self.assertTrue(training_cache_provenance(train, parents=(unbound,))["verified"])
        write(weights_sha256="1" * 64)
        with self.assertRaisesRegex(ValueError, "original cache"):
            training_cache_provenance(train, parents=(unbound,), allow_unverified=True)
        pinned = training_cache_provenance(train, parents=(old,))
        self.assertEqual(pinned["vae"]["weights_sha256"], "1" * 64)
        teacher = self.root / "teacher.pt"
        torch.save({"cache_provenance": pinned}, teacher)
        for parent, changes in (
            (old, {"revision": "b" * 40}),
            (teacher, {"weights_sha256": "2" * 64}),
            (teacher, {"weights_sha256": "1" * 64, "scaling_factor": 0.25}),
        ):
            write(**changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "framewise VAE"):
                training_cache_provenance(train, parents=(parent,), benchmark_enabled=False, allow_unverified=True)
        write(repo_id="local-copy", weights_sha256="1" * 64)
        self.assertEqual(training_cache_provenance(train, parents=(teacher,))["vae"]["repo_id"], "local-copy")
        write(weights_sha256="invalid")
        with self.assertRaisesRegex(ValueError, "framewise VAE"):
            training_cache_provenance(train)

    def test_held_out_clips_and_episodes_must_agree_at_the_same_frame(self):
        cache = self.make_cache("representations")
        model = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, model)
        val = CachedEpisodeDataset(str(cache), "val", 6, model)
        manifest = json.loads((cache / "cache_manifest.json").read_bytes())
        clip = cache / "val" / "clip_000002.pt"
        original = clip.read_bytes()
        for field, position in (("latent", (0, -1, 0, 0)), ("action", (-1, 0)), ("action", (0, 0))):
            sample = torch.load(clip, weights_only=True)
            sample[field][position] += 0.5
            torch.save(sample, clip)
            for check in (
                lambda: check_cache(self.config, cache),
                lambda: training_cache_provenance(train, allow_unverified=True),
                lambda: _validate_cache_splits(cache, manifest),
                lambda: benchmark_split_metadata(self.root / "a.pt", {}, str(cache), val, allow_unverified=True),
            ):
                with self.subTest(field=field, position=position), self.assertRaisesRegex(
                    ValueError, "content differs across copies of episode 2, frame",
                ):
                    check()
            clip.write_bytes(original)
        self.assertTrue(training_cache_provenance(train)["verified"])

    def test_shorter_real_history_blocks_and_partial_tail_use_their_actual_offsets(self):
        cache = self.make_cache("offsets")
        model = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, model)
        val = CachedEpisodeDataset(str(cache), "val", 6, model)
        item = torch.load(val.files[0], weights_only=True)
        item["latent"] = torch.arange(30, 38, dtype=torch.float16)[None, :, None, None].expand(1, 8, 4, 4)
        self.save_episode(cache, "val", item)
        options = self.config["benchmark"]
        options.update(context_frames=1, prediction_frames=2)
        # Complete second window [32, 33, 34] and final partial window [34, 35].
        for horizon, copied in ((4, [32, 33, 34]), (5, [34, 35])):
            clip = torch.load(train.files[0], weights_only=True)
            clip["latent"].zero_()
            clip["latent"][:, 1:1 + len(copied)] = torch.tensor(copied)[:, None, None]
            torch.save(clip, train.files[0])
            options["rollout_horizon"] = 2 if horizon == 4 else 4
            state = {"cache_provenance": training_cache_provenance(train, score_frames=score_windows(options))}
            self.assertTrue(state["cache_provenance"]["verified"])
            options["rollout_horizon"] = horizon
            with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "matches held-out scored"):
                check_cache(self.config, cache)
            with self.assertRaisesRegex(ValueError, "matches held-out scored"):
                benchmark_split_metadata(self.root / "model.pt", state, str(cache), val,
                                         score_frames=score_windows(options), allow_unverified=True)

    def test_validation_prefix_cannot_be_a_later_test_forecast_window(self):
        cache = self.make_cache("offsets")
        model = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, model)
        item = torch.load(cache / "episodes" / "test" / "episode_000004.pt", weights_only=True)
        item["latent"][:, 2:5] = 2
        self.save_episode(cache, "test", item)
        options = self.config["benchmark"]
        options.update(context_frames=1, prediction_frames=2, rollout_horizon=2)
        self.assertTrue(training_cache_provenance(train, score_frames=score_windows(options))["verified"])
        options["rollout_horizon"] = 4
        with self.assertRaisesRegex(ValueError, "identical scored"):
            training_cache_provenance(train, score_frames=score_windows(options), allow_unverified=True)

    def test_unbound_validation_representation_requires_a_matching_staged_copy(self):
        cache = self.make_cache("unbound")
        config = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, config)
        detached = (cache / "episodes" / "val").rename(self.root / "val_episodes")
        state = {"cache_provenance": training_cache_provenance(train)}
        detached.rename(cache / "episodes" / "val")
        clips = (cache / "val").rename(self.root / "val")
        args = (self.root / "model.pt", state, str(cache), CachedEpisodeDataset(str(cache), "val", 6, config))
        with self.assertRaisesRegex(ValueError, "Cannot verify the training split"):
            benchmark_split_metadata(*args, allow_unverified=False)
        self.assertFalse(benchmark_split_metadata(*args, allow_unverified=True)["training_split_verified"])
        clips.rename(cache / "val")
        self.assertTrue(benchmark_split_metadata(*args, allow_unverified=False)["training_split_verified"])

    def test_unmounted_test_fingerprints_survive_resume_and_reject_conflicting_parents(self):
        cache = self.make_cache("resume")
        config = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, config)
        parent = self.root / "parent.pt"
        torch.save({"cache_provenance": training_cache_provenance(train)}, parent)
        (cache / "test").rename(self.root / "test")
        detached = (cache / "episodes" / "test").rename(self.root / "test_episodes")
        resumed = training_cache_provenance(train, parents=(parent,))
        self.assertNotIn("test/episodes", resumed["split_sha256s"])
        self.assertEqual(set(resumed["inherited_split_sha256s"]), {"test/clips", "test/episodes"})
        detached.rename(cache / "episodes" / "test")
        test = CachedEpisodeDataset(str(cache), "test", 6, config)
        args = (self.root / "child.pt", {"cache_provenance": resumed}, str(cache), test)
        self.assertTrue(benchmark_split_metadata(*args, allow_unverified=False)["training_split_verified"])
        item = torch.load(test.files[0], weights_only=True)
        item["action"][0, 0] = 0.5
        torch.save(item, test.files[0])
        with self.assertRaisesRegex(ValueError, "test/episodes content differs"):
            benchmark_split_metadata(*args, allow_unverified=True)
        second = self.root / "second.pt"
        torch.save({"cache_provenance": training_cache_provenance(train)}, second)
        (cache / "episodes" / "test").rename(detached)
        with self.assertRaisesRegex(ValueError, "Parent checkpoints disagree"):
            training_cache_provenance(train, parents=(parent, second))

    def test_resume_cannot_promote_an_unlinked_test_representation(self):
        cache = self.make_cache("switched")
        train = CachedVideoActionDataset(str(cache), "train", 0, DiTConfig.from_mapping(self.config["model"]))
        detached = (cache / "episodes" / "test").rename(self.root / "test_episodes")
        parent = self.root / "parent.pt"
        torch.save({"cache_provenance": training_cache_provenance(train)}, parent)
        detached.rename(cache / "episodes" / "test")
        clips = (cache / "test").rename(self.root / "test")
        with self.assertRaisesRegex(ValueError, "Cannot verify the training split"):
            training_cache_provenance(train, parents=(parent,), benchmark_enabled=True)
        self.assertFalse(training_cache_provenance(train, parents=(parent,))["verified"])
        clips.rename(cache / "test")
        self.assertTrue(training_cache_provenance(train, parents=(parent,), benchmark_enabled=True)["verified"])

    def test_direct_training_checks_held_out_membership_and_windows(self):
        cache = self.make_cache("valid")
        train = CachedVideoActionDataset(str(cache), "train", 0, DiTConfig.from_mapping(self.config["model"]))
        clip = cache / "val" / "clip_000000.pt"
        item = torch.load(clip, weights_only=True)
        torch.save({**item, "frame_index": torch.tensor([7, 8, 8, 10])}, clip)
        with self.assertRaisesRegex(ValueError, "frame indices"):
            training_cache_provenance(train)
        torch.save(item, clip)
        episode = cache / "episodes" / "val" / "episode_000002.pt"
        episode.write_bytes((cache / "episodes" / "test" / "episode_000004.pt").read_bytes())
        with self.assertRaisesRegex(ValueError, "episode_index that differs"):
            training_cache_provenance(train)
        manifest = cache / "cache_manifest.json"
        data = json.loads(manifest.read_bytes())
        data["splits"]["test"]["episodes"][0]["episode_index"] = 0
        manifest.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Episode 0 appears more than once"):
            training_cache_provenance(train)

    def test_all_cache_entry_points_validate_actual_strided_window_starts(self):
        cache = self.make_cache("valid")
        manifest = json.loads((cache / "cache_manifest.json").read_bytes())
        train = CachedVideoActionDataset(str(cache), "train", 0, DiTConfig.from_mapping(self.config["model"]))
        self.assertEqual(check_cache(self.config, cache)["splits"]["train"]["clips"], 6)
        for split in ("train", "val", "test"):
            path = cache / split / "clip_000001.pt"
            sample = torch.load(path, weights_only=True)
            for start in (7, 10):
                with self.subTest(split=split, start=start):
                    torch.save({**sample, "frame_index": torch.arange(start, start + 4)}, path)
                    with self.assertRaisesRegex(ValueError, "window starts differ"):
                        check_cache(self.config, cache)
                    with self.assertRaisesRegex(ValueError, "window starts differ"):
                        _validate_cache_splits(cache, manifest)
                    if split != "test":
                        with self.assertRaisesRegex(ValueError, "window starts differ"):
                            training_cache_provenance(train)
            torch.save(sample, path)

    def test_all_cache_entry_points_reject_action_normalization_fitted_on_test(self):
        cache = self.make_cache("bad_fit")
        config = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, config)
        val = CachedVideoActionDataset(str(cache), "val", 0, config)
        path = cache / "cache_manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["action_normalization"]["fit_split"] = "test"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "normalize actions using the training split"):
            check_cache(self.config, cache)
        with self.assertRaisesRegex(ValueError, "normalize actions using the training split"):
            training_cache_provenance(train)
        with self.assertRaisesRegex(ValueError, "normalize actions using the training split"):
            _validate_cache_splits(cache, manifest)
        with self.assertRaisesRegex(ValueError, "normalize actions using the training split"):
            benchmark_split_metadata(self.root / "model.pt", {}, str(cache), val, allow_unverified=True)
        del manifest["splits"]
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "normalize actions using the training split"):
            training_cache_provenance(train)

    def test_manifestless_training_retains_ids_and_checks_both_clips_and_rollouts(self):
        config = DiTConfig.from_mapping(self.config["model"])
        source = self.make_cache("source", train_count=4)
        (source / "cache_manifest.json").unlink()
        parent = training_cache_provenance(CachedVideoActionDataset(str(source), "train", 0, config))
        self.assertFalse(parent["verified"])
        self.assertEqual(parent["manifest_sha256s"], [])
        self.assertEqual(set(parent["split_sha256s"]),
                         {"train/clips", "val/clips", "test/clips", "val/episodes", "test/episodes"})
        self.assertEqual(parent["train_episode_ids"], [0, 1, 2, 3])
        frozen = capture_checkpoint_sources(self.root / "source.pt", {"cache_provenance": parent})
        parent["train_episode_ids"].clear()
        for kept in ("clips", "rollouts"):
            with self.subTest(kept=kept):
                cache = self.make_cache(kept)
                (cache / "cache_manifest.json").unlink()
                unused = cache / "episodes" / "val" if kept == "clips" else cache / "val"
                unused.rename(cache / "unused")
                train = CachedVideoActionDataset(str(cache), "train", 0, config)
                clean = training_cache_provenance(train, benchmark_enabled=True)
                self.assertFalse(clean["verified"])
                with self.assertRaisesRegex(ValueError, r"trained on held-out episodes \[2, 3\]"):
                    training_cache_provenance(train, parents=(frozen,), benchmark_enabled=True)
                carried = training_cache_provenance(train, parents=(frozen,))
                self.assertEqual(carried["train_episode_ids"], [0, 1, 2, 3])
                with self.assertRaisesRegex(ValueError, "trained on held-out"):
                    verify_training_split(self.root / "child.pt", {"cache_provenance": carried},
                                          "a" * 64, {2, 3}, allow_unverified=True)

    def test_manifestless_cache_cannot_select_on_its_own_training_episodes(self):
        cache = self.make_cache("overlap")
        (cache / "cache_manifest.json").unlink()
        train = CachedVideoActionDataset(str(cache), "train", 0, DiTConfig.from_mapping(self.config["model"]))
        train.files[0].write_bytes((cache / "val" / "clip_000000.pt").read_bytes())
        for enabled in (False, True):
            with self.assertRaisesRegex(ValueError, "contains held-out episodes"):
                training_cache_provenance(train, benchmark_enabled=enabled)

    def test_manifestless_split_fingerprint_includes_episode_assignment(self):
        cache = self.make_cache("custom")
        (cache / "cache_manifest.json").unlink()
        train = CachedVideoActionDataset(str(cache), "train", 0, DiTConfig.from_mapping(self.config["model"]))
        original = training_cache_provenance(train)
        training_item = torch.load(train.files[0], weights_only=True)
        torch.save({**training_item, "episode_index": 1}, train.files[0])
        changed = training_cache_provenance(train)
        self.assertEqual(original["train_window_sha256s"], changed["train_window_sha256s"])
        self.assertNotEqual(original["split_sha256s"]["train/clips"], changed["split_sha256s"]["train/clips"])
        path = cache / "test" / "clip_000000.pt"
        torch.save({**torch.load(path, weights_only=True), "episode_index": 2}, path)
        with self.assertRaisesRegex(ValueError, "Validation and test share episode IDs"):
            training_cache_provenance(train)

    def test_relabelled_clip_content_cannot_cross_splits_with_or_without_a_manifest(self):
        cache = self.make_cache("relabelled")
        train = CachedVideoActionDataset(str(cache), "train", 0, DiTConfig.from_mapping(self.config["model"]))
        manifest = cache / "cache_manifest.json"
        item = torch.load(cache / "val" / "clip_000000.pt", weights_only=True)
        item["episode_index"] = 0
        torch.save(item, train.files[0])
        for check in (lambda: check_cache(self.config, cache),
                      lambda: _validate_cache_splits(cache, json.loads(manifest.read_bytes())),
                      lambda: training_cache_provenance(train, benchmark_enabled=True, allow_unverified=True)):
            with self.assertRaisesRegex(ValueError, "training window matches held-out"):
                check()
        manifest.unlink()
        del item["episode_index"]
        torch.save(item, train.files[0])
        for enabled in (False, True):
            with self.assertRaisesRegex(ValueError, "training window matches held-out"):
                training_cache_provenance(train, benchmark_enabled=enabled, allow_unverified=True)

    def test_training_uses_the_consumed_rollout_prefix_for_leakage_checks(self):
        cache = self.make_cache("cropped")
        item = torch.load(cache / "val" / "clip_000000.pt", weights_only=True)
        item["episode_index"] = 0
        item["latent"][:, -1] += 5
        torch.save(item, cache / "train" / "clip_000000.pt")
        self.config["data"] = {"data_dir": str(cache)}
        self.config["train"].update(output_dir=str(self.root / "run"), df_sampler_match_prob=1.0, rollout_context_frames=1)
        recipe = self.root / "train.yaml"
        recipe.write_text(yaml.safe_dump(self.config))
        runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        with (
            patch("train.setup_runtime", return_value=runtime), redirect_stdout(StringIO()),
            self.assertRaisesRegex(ValueError, "training window matches held-out"),
        ):
            main(["--config", str(recipe)])
        self.assertFalse((self.root / "run").exists())

    def test_short_forecast_cannot_match_a_training_subwindow_even_on_an_episode_only_copy(self):
        cache = self.make_cache("short")
        self.config["benchmark"].update(context_frames=1, prediction_frames=2, rollout_horizon=2)
        self.config["data"] = {"data_dir": str(cache)}
        self.config["train"]["output_dir"] = str(self.root / "run")
        config = DiTConfig.from_mapping(self.config["model"])
        training = CachedVideoActionDataset(str(cache), "train", 0, config)
        # The first three held-out frames occur at offset one of a four-frame training clip.
        item = torch.load(training.files[0], weights_only=True)
        item["latent"][:, 1:] = 2
        torch.save(item, training.files[0])
        with self.assertRaisesRegex(ValueError, "training window matches held-out scored"):
            check_cache(self.config, cache)
        recipe = self.root / "config.yaml"
        recipe.write_text(yaml.safe_dump(self.config))
        runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        with (
            patch("train.setup_runtime", return_value=runtime), redirect_stdout(StringIO()),
            self.assertRaisesRegex(ValueError, "training window matches held-out scored"),
        ):
            main(["--config", str(recipe), "--allow-unverified-splits"])
        self.assertFalse((self.root / "run").exists())

        # A longer, non-overlapping validation run may have been scored before the shorter protocol.
        provenance = training_cache_provenance(training, benchmark_enabled=True, score_frames=4)
        path = self.root / "model.pt"
        parent = capture_checkpoint_sources(path, {"cache_provenance": provenance})
        inherited = training_cache_provenance(training, parents=(parent,), training_frames=2)
        val = CachedEpisodeDataset(str(cache), "val", 3, config)
        for split in ("train", "val", "test"):
            (cache / split).rename(self.root / split)
        for record in (provenance, inherited):
            with self.assertRaisesRegex(ValueError, "training window matches held-out scored"):
                benchmark_split_metadata(path, {"cache_provenance": record}, str(cache), val, allow_unverified=True)
        torch.save({"cache_provenance": inherited, "config": self.config}, path)
        options = Namespace(checkpoint=[path], data_dir=cache, output_dir=self.root / "reports",
                            allow_unverified_splits=True)
        with (
            patch("scripts.eval_pusht._run_benchmark") as evaluate,
            self.assertRaisesRegex(ValueError, "training window matches held-out scored"),
        ):
            evaluate_pusht(options)
        evaluate.assert_not_called()

    def test_v2_shorter_forecasts_need_matching_training_clips_to_reconstruct_frame_hashes(self):
        cache = self.make_cache("v2")
        config = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, config)
        legacy = training_cache_provenance(train)
        legacy.pop("train_window_frames")
        legacy["version"] = 2
        val = CachedEpisodeDataset(str(cache), "val", 3, config)
        args = (self.root / "model.pt", {"cache_provenance": legacy}, str(cache), val)
        self.assertTrue(benchmark_split_metadata(*args, allow_unverified=False)["training_split_verified"])
        (cache / "train").rename(self.root / "train")
        with self.assertRaisesRegex(ValueError, "Cannot verify the training split"):
            benchmark_split_metadata(*args, allow_unverified=False)
        self.assertFalse(benchmark_split_metadata(*args, allow_unverified=True)["training_split_verified"])

    def test_deferred_test_checks_scored_prefixes_against_original_validation(self):
        cache = self.make_cache("deferred")
        config = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, config)
        (cache / "test").rename(self.root / "test")
        detached = (cache / "episodes" / "test").rename(self.root / "test_episodes")
        state = {"cache_provenance": training_cache_provenance(train, benchmark_enabled=True, score_frames=3)}
        detached.rename(cache / "episodes" / "test")
        test = CachedEpisodeDataset(str(cache), "test", 6, config)
        args = (self.root / "model.pt", state, str(cache), test)
        item = torch.load(test.files[0], weights_only=True)
        item["latent"][:, :2] = 2
        torch.save(item, test.files[0])
        checked = benchmark_split_metadata(*args, allow_unverified=False, score_frames=3)
        self.assertTrue(checked["training_split_verified"])
        item["latent"][:, 2] = 2
        torch.save(item, test.files[0])
        with self.assertRaisesRegex(ValueError, "identical scored"):
            benchmark_split_metadata(*args, allow_unverified=True, score_frames=3)
        (cache / "episodes" / "val").rename(self.root / "val_episodes")
        (cache / "val").rename(self.root / "val")
        with self.assertRaisesRegex(ValueError, "Cannot verify the training split"):
            benchmark_split_metadata(*args, allow_unverified=False, score_frames=3)
        self.assertFalse(benchmark_split_metadata(*args, allow_unverified=True, score_frames=3)["training_split_verified"])

    def test_generic_test_cli_rejects_deferred_validation_copies_even_with_override(self):
        cache = self.make_cache("deferred")
        (cache / "test").rename(self.root / "test")
        detached = (cache / "episodes" / "test").rename(self.root / "test_episodes")
        self.config["data"] = {"data_dir": str(cache)}
        output = self.root / "run"
        self.config["train"]["output_dir"] = str(output)
        self.config["model"]["action_dropout"] = 0.0
        recipe = self.root / "config.yaml"
        recipe.write_text(yaml.safe_dump(self.config))
        runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        with patch("train.setup_runtime", return_value=runtime), redirect_stdout(StringIO()):
            main(["--config", str(recipe)])
        detached.rename(cache / "episodes" / "test")
        item = torch.load(cache / "episodes" / "val" / "episode_000002.pt", weights_only=True)
        torch.save({**item, "episode_index": 4}, cache / "episodes" / "test" / "episode_000004.pt")
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            evaluate_benchmark([
                "--checkpoint", str(output / "ckpt_000001.pt"), "--split", "test", "--allow-unverified-splits",
                "--test-settings-from", str(output / "ckpt_000001.benchmark.json"),
            ])
        self.assertIn("Validation and test contain identical", errors.getvalue())

    def test_training_membership_and_contents_follow_renamed_ancestor_windows_at_episode_offsets(self):
        parent = self.make_cache("parent")
        child = self.make_cache("child")
        for cache in (parent, child):
            (cache / "cache_manifest.json").unlink()
        cfg = DiTConfig.from_mapping({**self.config["model"], "num_frames": 3})
        training = CachedVideoActionDataset(str(parent), "train", 0, cfg)
        source = torch.load(training.files[0], weights_only=True)
        source["latent"] += 19
        source["action"] = torch.arange(8).reshape(4, 2).float()
        del source["episode_index"]
        torch.save(source, training.files[0])
        state = {"cache_provenance": training_cache_provenance(training)}
        checkpoint = self.root / "parent.pt"
        frozen = capture_checkpoint_sources(checkpoint, state)
        child_train = CachedVideoActionDataset(str(child), "train", 0, cfg)
        intermediate = training_cache_provenance(child_train, parents=(frozen,))
        inherited = capture_checkpoint_sources(self.root / "child.pt", {"cache_provenance": intermediate})
        held_out = CachedEpisodeDataset(str(child), "val", 6, cfg)
        path = held_out.files[0]
        item = torch.load(path, weights_only=True)
        for count in (2, 3):
            item["latent"][:, 1:1 + count] = source["latent"][:, :count]
            item["action"][1:1 + count] = source["action"][:count]
            # Match floating point values even after the cache is reserialized at another precision.
            self.save_episode(child, "val", {**item, "latent": item["latent"].float()})
            if count == 2:
                training_cache_provenance(child_train, parents=(inherited,), benchmark_enabled=True)
        with self.assertRaisesRegex(ValueError, "training window matches held-out"):
            training_cache_provenance(child_train, parents=(inherited,), benchmark_enabled=True, allow_unverified=True)
        with self.assertRaisesRegex(ValueError, "training window matches held-out"):
            benchmark_split_metadata(checkpoint, state, str(child), held_out, allow_unverified=True)

    def test_unverified_parent_requires_exploratory_override_before_selecting_a_best(self):
        cache = self.make_cache("cache")
        cfg = DiTConfig.from_mapping(self.config["model"])
        training = CachedVideoActionDataset(str(cache), "train", 0, cfg)
        legacy = capture_checkpoint_sources(self.root / "unknown.pt", {"run_id": "other"})
        with self.assertRaisesRegex(ValueError, "allow-unverified-splits"):
            training_cache_provenance(training, parents=(legacy,), benchmark_enabled=True)
        record = training_cache_provenance(training, parents=(legacy,), benchmark_enabled=True, allow_unverified=True)
        self.assertFalse(record["verified"])
        path = cache / "cache_manifest.json"
        manifest = json.loads(path.read_bytes())
        del manifest["splits"]["test"]
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "outside the declared manifest"):
            training_cache_provenance(training, benchmark_enabled=True, allow_unverified=True)

    def test_same_manifest_cannot_hide_held_out_replacement_or_validation_test_copy(self):
        cache = self.make_cache("source")
        cfg = DiTConfig.from_mapping(self.config["model"])
        training = CachedVideoActionDataset(str(cache), "train", 0, cfg)
        state = {"cache_provenance": training_cache_provenance(training, benchmark_enabled=True)}
        val = CachedEpisodeDataset(str(cache), "val", 6, cfg)
        episode = torch.load(val.files[0], weights_only=True)
        episode["action"][-1, 0] = 0.5
        torch.save(episode, val.files[0])
        with self.assertRaisesRegex(ValueError, "val/episodes content differs"):
            benchmark_split_metadata(self.root / "model.pt", state, str(cache), val, allow_unverified=True)
        test = cache / "episodes" / "test" / "episode_000004.pt"
        torch.save({**episode, "episode_index": 4}, test)
        with self.assertRaisesRegex(ValueError, "Validation and test contain identical"):
            _validate_cache_splits(cache, json.loads((cache / "cache_manifest.json").read_bytes()))

    def test_legacy_membership_remains_readable_but_partial_new_records_fail_closed(self):
        cache = self.make_cache("cache")
        cfg = DiTConfig.from_mapping(self.config["model"])
        record = training_cache_provenance(CachedVideoActionDataset(str(cache), "train", 0, cfg))
        path = self.root / "model.pt"
        self.assertEqual(record["version"], 3)
        legacy = {"version": 1, "verified": True, "manifest_sha256s": record["manifest_sha256s"],
                  "train_episode_ids": record["train_episode_ids"]}
        self.assertTrue(capture_checkpoint_sources(path, {"cache_provenance": legacy}).verified)
        for key in ("train_window_sha256s", "split_sha256s", "current_manifest_sha256"):
            partial = {k: v for k, v in record.items() if k != key}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "split content provenance"):
                capture_checkpoint_sources(path, {"cache_provenance": partial})
        for frames in (None, [], ["0" * 64]):
            with self.subTest(frames=frames), self.assertRaisesRegex(ValueError, "frame provenance"):
                capture_checkpoint_sources(path, {"cache_provenance": {**record, "train_window_frames": frames}})
        manifest = cache / "cache_manifest.json"
        manifest.write_text(json.dumps({"schema_version": 1, "preprocessing": {}}))
        with self.assertRaisesRegex(ValueError, "must declare its splits"):
            training_cache_provenance(CachedVideoActionDataset(str(cache), "train", 0, cfg))

    def test_checkpoint_replacement_cannot_substitute_clean_provenance_after_weight_load(self):
        self.config["model"]["action_dropout"] = 0.0
        cache, source = self.make_cache("clean"), self.make_cache("overlap", train_count=6)
        runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        recipe = self.root / "recipe.yaml"
        parent = self.root / "parent" / "ckpt_000001.pt"
        self.config["data"] = {"data_dir": str(source)}
        self.config["train"]["output_dir"] = str(parent.parent)
        self.config["benchmark"]["enabled"] = False
        recipe.write_text(yaml.safe_dump(self.config))
        with patch("train.setup_runtime", return_value=runtime), redirect_stdout(StringIO()):
            main(["--config", str(recipe)])
        config = DiTConfig.from_mapping(self.config["model"])
        clean = training_cache_provenance(CachedVideoActionDataset(str(cache), "train", 0, config))
        self.config["data"]["data_dir"] = str(cache)
        self.config["train"]["max_steps"] = 2
        self.config["benchmark"]["enabled"] = True
        for route in ("init-from", "resume", "teacher"):
            path = self.root / f"{route}.pt"
            path.write_bytes(parent.read_bytes())
            output = self.root / route
            self.config["train"]["output_dir"] = str(output)
            args = ["--config", str(recipe)]
            if route == "teacher":
                self.config["distillation"] = {"mode": "velocity", "teacher_checkpoint": str(path)}
            else:
                args.extend((f"--{route}", str(path)))
            recipe.write_text(yaml.safe_dump(self.config))

            def replace_parent(*args, **kwargs):
                replacement = self.root / "replacement.pt"
                torch.save({"cache_provenance": clean}, replacement)
                replacement.replace(path)
                return training_cache_provenance(*args, **kwargs)

            with (
                self.subTest(route=route), patch("train.setup_runtime", return_value=runtime),
                patch("src.training.setup.training_cache_provenance", side_effect=replace_parent), redirect_stdout(StringIO()),
                self.assertRaisesRegex(ValueError, "trained on held-out"),
            ):
                main(args)
            self.assertFalse(output.exists())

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
            if parent:
                with patch("train.setup_runtime", return_value=rt), redirect_stdout(StringIO()):
                    with self.assertRaisesRegex(ValueError, "trained on held-out"):
                        main(args)
                    manifest = cache / "cache_manifest.json"
                    moved = manifest.rename(cache / "detached.json")
                    with self.assertRaisesRegex(ValueError, "trained on held-out"):
                        main(args)
                    moved.rename(manifest)
                self.assertFalse(output.exists())
                # Mixing training sources without checkpoint selection still retains all evidence.
                self.config["benchmark"]["enabled"] = False
                path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=rt), redirect_stdout(StringIO()):
                main(args)
            parent = output / "ckpt_000001.pt"
            state = torch.load(parent, weights_only=True)
            self.assertEqual(state["cache_provenance"]["train_episode_ids"], list(range(6)))
            self.assertEqual(state["cache_provenance"]["verified"], cache == b)
            self.assertEqual(state["cache_provenance"]["current_manifest_sha256"],
                             hashlib.sha256((cache / "cache_manifest.json").read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "trained on held-out"):
                verify_training_split(parent, state, digest, {2, 3, 4, 5}, allow_unverified=True)

    def test_archived_fork_replays_its_best_after_cache_relocation(self):
        cache = self.make_cache("cache")
        fingerprint = check_cache(self.config, cache)["cache_manifest_sha256"]
        self.config["data"] = {"data_dir": str(cache)}
        self.config["model"]["action_dropout"] = 0.0
        self.config["train"].update(lr=1e-12, save_every=1)  # Keep the first score tied across resumes.
        self.config["benchmark"].update(every=1, selection_weights="model")
        runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)

        def train(output, steps, resume=None):
            self.config["train"].update(max_steps=steps, output_dir=str(output))
            recipe = self.root / "config.yaml"
            recipe.write_text(yaml.safe_dump(self.config), encoding="utf-8")
            main(["--config", str(recipe)] + (["--resume", str(resume)] if resume else []))

        source, fork, recovered = (self.root / name for name in ("source", "fork", "recovered"))
        with patch("train.setup_runtime", return_value=runtime), redirect_stdout(StringIO()):
            train(source, 1)
            train(fork, 3, source / "ckpt_000001.pt")
            original_best = json.loads((fork / "best_benchmark.json").read_bytes())
            source.rename(self.root / "detached")
            train(fork, 3, fork / "ckpt_000002.pt")
            archived, = (fork / "archived_checkpoints").rglob("ckpt_000003.pt")
            train(recovered, 4, archived)

        best = json.loads((recovered / "best_benchmark.json").read_bytes())
        pinned = recovered / best["checkpoint"]
        self.assertEqual(best, original_best)
        self.assertTrue(pinned.is_relative_to(recovered / "inherited_best"))
        self.assertEqual(hashlib.sha256(pinned.read_bytes()).hexdigest(), best["sha256"])
        relocated = cache.rename(self.root / "relocated")
        for split in ("train", "val", "test"):
            (relocated / split).rename(self.root / split)  # An evaluation-only cache uses complete episodes.
        output = self.root / "reports"
        options = Namespace(
            checkpoint=[pinned, recovered / "ckpt_000004.pt"], data_dir=relocated, output_dir=output,
            weights=None, selection_metric=None, num_videos=0, rollout_horizon=None, allow_unverified_splits=False,
        )
        with (
            patch("scripts.eval_benchmark.setup_runtime", return_value=runtime),
            patch("scripts.eval_pusht.subprocess.run", side_effect=lambda command, **_: evaluate_benchmark(command[2:])),
            redirect_stdout(StringIO()),
        ):
            evaluate_pusht(options)
        selection = json.loads((output / "selection.json").read_bytes())
        self.assertTrue(selection["all_training_splits_verified"])
        self.assertEqual(selection["cache_manifest_sha256"], fingerprint)
        self.assertEqual(selection["selected"]["checkpoint"], str(pinned))
        self.assertEqual(selection["selected"]["value"], best["value"])
        validation = json.loads(pinned.with_suffix(".benchmark.json").read_bytes())
        test = json.loads((output / "test.json").read_bytes())
        self.assertTrue(set(test["protocol"]["noise_seeds"]).isdisjoint(validation["protocol"]["noise_seeds"]))

    def test_untracked_intermediate_run_preserves_known_conflicts(self):
        cache = self.make_cache("cache")
        config = DiTConfig.from_mapping(self.config["model"])
        train = CachedVideoActionDataset(str(cache), "train", 0, config)
        parent = self.root / "parent.pt"
        torch.save({"cache_provenance": training_cache_provenance(train)}, parent)
        synthetic = CachedVideoActionDataset("", "train", 4, config)
        record = training_cache_provenance(synthetic, parents=(parent,))
        self.assertFalse(record["verified"])
        self.assertIsNone(record["current_manifest_sha256"])
        with self.assertRaisesRegex(ValueError, "trained on held-out"):
            verify_training_split(self.root / "intermediate.pt", {"cache_provenance": record},
                                  record["manifest_sha256s"][0], {1}, allow_unverified=True)

    def test_current_run_cannot_borrow_an_adjacent_legacy_manifest(self):
        path = self.root / "foreign.pt"
        digest = "a" * 64
        (self.root / "run_manifest.json").write_text(json.dumps({"cache": {"cache_manifest_sha256": digest}}))
        self.assertTrue(verify_training_split(path, {}, digest, set(), allow_unverified=False))
        with self.assertRaisesRegex(ValueError, "Cannot verify"):
            verify_training_split(path, {"run_id": "foreign"}, digest, set(), allow_unverified=False)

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
