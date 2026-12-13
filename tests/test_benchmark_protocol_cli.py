from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.compare_self_rollout import _build_config as build_comparison
from scripts.compare_self_rollout import main as compare_self_rollout
from scripts.eval_benchmark import main as evaluate_benchmark
from scripts.eval_pusht import _run as evaluate_pusht
from src.benchmark import resolve_benchmark_selection
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from train import main as train


class BenchmarkProtocolCLITest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model_cfg = DiTConfig(
            in_channels=2, spatial_size=4, patch_size=2, num_frames=16,
            hidden_dim=32, depth=1, num_heads=4, action_dim=2,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.weights = CausalVideoDiT(self.model_cfg).state_dict()
        self.options = {
            "enabled": True, "num_samples": 2, "context_frames": 4, "prediction_frames": 4,
            "sampling_steps": 2, "rollout_horizon": 4, "batch_size": 1, "seed": 19,
        }
        runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "ddp", 0, 0, 1)
        runtime_patch = patch("scripts.eval_benchmark.setup_runtime", return_value=runtime)
        self.setup_runtime = runtime_patch.start()
        self.addCleanup(runtime_patch.stop)

    def save_checkpoint(self, name, step, options, *, data_dir="", protocol=None, selection=None, ema_weights=None):
        path = self.root / name
        config = {
            "model": asdict(self.model_cfg), "data": {"data_dir": str(data_dir)},
            "train": {"batch_size": 2}, "benchmark": options,
        }
        benchmark = {"protocol": protocol}
        if selection is not None:
            benchmark["selection"] = selection
        torch.save({
            "model": self.weights, "ema": self.weights if ema_weights is None else ema_weights,
            "config": config, "step": step, "benchmark": benchmark,
        }, path)
        return path

    def evaluate(self, checkpoint, *arguments):
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(StringIO()):
            evaluate_benchmark(("--checkpoint", str(checkpoint), *arguments))
        return json.loads(output.getvalue())

    def test_fresh_test_noise_is_independent_but_pairing_keeps_reference_seeds(self):
        checkpoint = self.save_checkpoint("student.pt", 1, self.options)
        validation = self.evaluate(checkpoint)
        reference = self.root / "reference.json"
        reference.write_text(json.dumps(validation), encoding="utf-8")
        self.save_checkpoint(checkpoint.name, 1, self.options, protocol=validation["protocol"])
        fresh = self.evaluate(checkpoint, "--split", "test")
        from_validation = self.evaluate(checkpoint, "--split", "test", "--test-settings-from", str(reference))
        self.assertEqual(fresh, from_validation)
        self.assertTrue(set(fresh["protocol"]["noise_seeds"]).isdisjoint(validation["protocol"]["noise_seeds"]))
        reference.write_text(json.dumps(fresh), encoding="utf-8")
        self.assertEqual(self.evaluate(checkpoint, "--split", "test", "--protocol-from", str(reference)), fresh)

    def test_torchrun_can_evaluate_single_device_weights(self):
        checkpoint = self.save_checkpoint("single.pt", 1, self.options)
        state = torch.load(checkpoint, weights_only=True)
        state["config"]["train"]["dist_strategy"] = "none"
        torch.save(state, checkpoint)
        with patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "2"}):
            for backend in ("ring", "ulysses"):
                self.evaluate(checkpoint, "--sequence-parallel", backend, "--sequence-parallel-size", "2")
                self.assertEqual(self.setup_runtime.call_args.kwargs["dist_strategy"], "ddp")
                self.assertEqual(self.setup_runtime.call_args.kwargs["sequence_parallel"], backend)

    def test_comparison_resets_source_selection_for_short_two_block_runs(self):
        source = {
            "model": asdict(self.model_cfg), "data": {}, "train": {"batch_size": 2},
            "benchmark": {**self.options, "selection_weights": "ema",
                          "selection_metric": "benchmark_rollout_generated_mse_h64", "rollout_horizon": 64},
        }
        args = Namespace(config=None, num_samples=2, rollout_horizon=16, steps=1)
        options = build_comparison(source, args)["benchmark"]
        self.assertEqual(resolve_benchmark_selection(options, options),
                         {"weights": "model", "metric": "benchmark_two_block_generated_mse"})

    def test_legacy_three_block_check_and_current_pairing(self):
        options = {**self.options, "three_block_rollout": True, "rollout_horizon": 15}
        checkpoint = self.save_checkpoint("student.pt", 1, options)
        fresh = self.evaluate(checkpoint)
        self.assertEqual(fresh["protocol"]["version"], 4)
        legacy_protocol = {**fresh["protocol"], "version": 3}
        legacy = {**fresh, "protocol": legacy_protocol}
        self.save_checkpoint(checkpoint.name, 1, options, protocol=legacy_protocol)
        reference = checkpoint.with_suffix(".benchmark.json")
        reference.write_text(json.dumps(legacy), encoding="utf-8")

        self.assertEqual(self.evaluate(checkpoint, "--check"), legacy)
        self.assertEqual(self.evaluate(checkpoint), fresh)
        self.assertEqual(self.evaluate(checkpoint, "--protocol-from", str(reference)), fresh)
        reference.write_text(json.dumps(fresh), encoding="utf-8")
        self.assertEqual(self.evaluate(checkpoint, "--protocol-from", str(reference)), fresh)

    def test_ema_selection_replays_saved_weight_source(self):
        metric = "benchmark_rollout_generated_mse_h4"
        options = {**self.options, "selection_weights": "ema", "selection_metric": metric}
        ema = {**self.weights, "unpatch.bias": torch.full_like(self.weights["unpatch.bias"], 0.5)}
        checkpoint = self.save_checkpoint("ema.pt", 1, options, ema_weights=ema)
        expected = self.evaluate(checkpoint)
        self.assertEqual(expected["weights"], "ema")
        ordinary = self.evaluate(checkpoint, "--weights", "model")
        self.assertNotEqual(expected["metrics"][metric], ordinary["metrics"][metric])
        selection = {"weights": "ema", "metric": metric}
        self.save_checkpoint(checkpoint.name, 1, options, protocol=expected["protocol"], selection=selection, ema_weights=ema)
        expected["selection"] = selection
        report_path = checkpoint.with_suffix(".benchmark.json")
        report_path.write_text(json.dumps(expected), encoding="utf-8")
        self.assertEqual(self.evaluate(checkpoint, "--check", "--atol", "0", "--rtol", "0"), expected)
        self.assertEqual(self.evaluate(checkpoint, "--check", "--weights", "ema"), expected)
        with self.assertRaises(SystemExit):
            self.evaluate(checkpoint, "--check", "--weights", "model")
        report_path.write_text(json.dumps({**expected, "selection": {**selection, "metric": "benchmark_latent_mse"}}),
                               encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.evaluate(checkpoint, "--check")

    def test_selection_metric_must_be_available_target_error(self):
        protocol = {**self.options, "rollout_horizon": 64, "two_block_rollout": True}
        metric = "benchmark_rollout_generated_mse_h64"
        self.assertEqual(resolve_benchmark_selection({"selection_metric": metric}, protocol)["metric"], metric)
        for metric in ("benchmark_rollout_generated_mse_h65", "benchmark_three_block_generated_mse",
                       "benchmark_action_gap", "benchmark_mismatched_action_mse", "benchmark_counterfactual_latent_mse"):
            with self.subTest(metric=metric), self.assertRaisesRegex(ValueError, "benchmark.selection_metric"):
                resolve_benchmark_selection({"selection_metric": metric}, protocol)

    def make_pusht_cache(self):
        data_dir = self.root / "cache"
        records = {"train": {"episode_count": 1, "episodes": [{"episode_index": 100}]}}
        for seed, split in enumerate(("val", "test")):
            directory = data_dir / "episodes" / split
            directory.mkdir(parents=True)
            generator = torch.Generator().manual_seed(seed)
            entries = []
            for index, frames in enumerate((22, 22, 22, 3)):
                episode_id = 10 * seed + index
                first_frame = 5
                entries.append({
                    "episode_index": episode_id, "frames": frames,
                    "first_frame_index": first_frame, "last_frame_index": first_frame + frames - 1,
                })
                torch.save({
                    "episode_index": episode_id,
                    "latent": torch.randn(2, frames, 4, 4, generator=generator),
                    "action": torch.randn(frames, 2, generator=generator),
                    "frame_index": torch.arange(first_frame, first_frame + frames),
                }, directory / f"episode_{episode_id:06d}.pt")
            records[split] = {"episode_count": len(entries), "episodes": entries}
        manifest = {"schema_version": 1, "splits": records,
                    "vae": {"repo_id": "unused/test", "revision": "0" * 40, "scaling_factor": 1.0}}
        raw = json.dumps(manifest).encode()
        (data_dir / "cache_manifest.json").write_bytes(raw)
        cache = {"cache_manifest_sha256": hashlib.sha256(raw).hexdigest()}
        (self.root / "run_manifest.json").write_text(json.dumps({"cache": cache}), encoding="utf-8")
        return data_dir

    def run_pusht(self, **options):
        def run_evaluator(command, *, check):
            self.assertTrue(check)
            self.assertEqual(Path(command[1]).name, "eval_benchmark.py")
            evaluate_benchmark(command[2:])

        defaults = {
            "weights": None, "selection_metric": None, "rollout_horizon": 5, "num_videos": 0,
            "allow_unverified_splits": False,
        }
        with patch("scripts.eval_pusht.subprocess.run", side_effect=run_evaluator), redirect_stdout(StringIO()):
            evaluate_pusht(Namespace(**(defaults | options)))

    def test_pusht_uses_validation_settings_on_independent_test_cases(self):
        data_dir = self.make_pusht_cache()
        options = {**self.options, "three_block_rollout": True, "guidance_mode": "cfg", "guidance_scale": 2.0}
        anchor = self.save_checkpoint("anchor.pt", 2, options, data_dir=data_dir)
        winner = self.save_checkpoint("winner.pt", 1, {
            **self.options, "context_frames": 4, "prediction_frames": 6, "rollout_horizon": 6,
            "batch_size": 2, "seed": 24, "num_samples": 3, "guidance_mode": "cfg", "guidance_scale": 2.0,
        }, data_dir=data_dir)
        output_dir = self.root / "reports"

        self.run_pusht(checkpoint=[anchor, winner], data_dir=data_dir, output_dir=output_dir)

        selection = json.loads((output_dir / "selection.json").read_text(encoding="utf-8"))
        self.assertEqual(selection["selected"]["step"], 1)
        self.assertEqual(selection["weights"], "ema")
        self.assertEqual(selection["validation_metric"], "benchmark_three_block_generated_mse")
        val = json.loads((output_dir / selection["selected"]["report"]).read_text(encoding="utf-8"))["protocol"]
        report = json.loads((output_dir / "test.json").read_text(encoding="utf-8"))
        test = report["protocol"]
        independent = {"case_ids", "noise_seeds", "seed", "data_identity", "rollout_horizon"}
        self.assertEqual({key: value for key, value in test.items() if key not in independent},
                         {key: value for key, value in val.items() if key not in independent})
        self.assertEqual(len(test["case_ids"]), len(val["case_ids"]))
        self.assertTrue(all(case.startswith("episodes/test/") for case in test["case_ids"]))
        self.assertNotIn("episodes/test/episode_000013.pt", test["case_ids"])
        self.assertTrue(set(test["noise_seeds"]).isdisjoint(val["noise_seeds"]))
        self.assertNotEqual(test["data_identity"], val["data_identity"])
        self.assertEqual(test["rollout_horizon"], 5)
        self.assertIn("benchmark_three_block_generated_mse_h12", report["metrics"])
        self.assertIn("benchmark_rollout_persistence_mse_h5", report["metrics"])

        alternate = self.save_checkpoint("alternate.pt", 1, {**self.options, "sampling_steps": 7}, data_dir=data_dir)
        inherited = self.evaluate(alternate, "--split", "test", "--test-settings-from",
                                  str(output_dir / selection["selected"]["report"]), "--rollout-horizon", "5")
        self.assertEqual(inherited["protocol"], test)

    def test_pusht_uses_the_recorded_policy_and_recovers_older_model_defaults(self):
        cache = self.make_pusht_cache()
        saved = {"weights": "model", "metric": "benchmark_latent_mse"}
        for version in ("recorded", "implicit"):
            with self.subTest(version=version):
                checkpoint = self.save_checkpoint(f"{version}.pt", 1, self.options, data_dir=cache)
                state = torch.load(checkpoint, weights_only=True)
                state["benchmark"]["result_sha256"] = None
                if version == "recorded":
                    state["benchmark"]["selection"] = saved
                torch.save(state, checkpoint)
                output = self.root / version
                self.run_pusht(checkpoint=[checkpoint], data_dir=cache, output_dir=output)
                selected = json.loads((output / "selection.json").read_bytes())
                self.assertEqual(selected["weights"], "model")
                if version == "recorded":
                    self.assertEqual(selected["validation_metric"], saved["metric"])
                self.assertEqual(json.loads((output / "test.json").read_bytes())["weights"], "model")

    def test_pusht_selects_with_shared_weights_and_metric_on_validation_only(self):
        data_dir = self.make_pusht_cache()
        metric = "benchmark_rollout_generated_mse_h6"
        options = {**self.options, "rollout_horizon": 6, "selection_metric": metric}
        first = self.save_checkpoint("first.pt", 1, options, data_dir=data_dir)
        second = self.save_checkpoint("second.pt", 2, options, data_dir=data_dir)
        output_dir = self.root / "reports"
        self.run_pusht(checkpoint=[first, second], data_dir=data_dir, output_dir=output_dir)
        selection = json.loads((output_dir / "selection.json").read_text(encoding="utf-8"))
        val = json.loads((output_dir / selection["selected"]["report"]).read_text(encoding="utf-8"))
        test = json.loads((output_dir / "test.json").read_text(encoding="utf-8"))
        self.assertEqual(selection["validation_metric"], metric)
        self.assertEqual(selection["selected"]["value"], val["metrics"][metric])
        self.assertEqual(selection["weights"], "model")
        self.assertEqual(test["weights"], "model")
        self.assertEqual(test["protocol"]["rollout_horizon"], 5)
        self.assertNotIn(metric, test["metrics"])

        self.save_checkpoint(second.name, 2, {**options, "selection_metric": "benchmark_latent_mse"}, data_dir=data_dir)
        with self.assertRaisesRegex(ValueError, "same selection metric"):
            self.run_pusht(checkpoint=[first, second], data_dir=data_dir, output_dir=self.root / "conflict")
        self.run_pusht(checkpoint=[first, second], data_dir=data_dir, output_dir=self.root / "overridden",
                       weights="ema", selection_metric=metric)

    def test_generic_cli_rejects_cross_run_overlap_even_on_paired_and_manifestless_replays(self):
        cache = self.make_pusht_cache()
        anchor = self.save_checkpoint("anchor.pt", 1, self.options, data_dir=cache)
        report = self.evaluate(anchor)
        self.assertTrue(report["training_split_verified"])
        reference = self.root / "reference.json"
        reference.write_text(json.dumps(report), encoding="utf-8")
        candidate = self.save_checkpoint("other.pt", 2, self.options, data_dir=self.root / "old_cache")
        state = torch.load(candidate, weights_only=True)
        arguments = ("--data-dir", str(cache), "--allow-unverified-splits")
        for episode, problem in ((0, "trained on held-out"), (100, "different PushT cache manifest")):
            state["cache_provenance"] = {
                "version": 1, "manifest_sha256s": ["f" * 64], "train_episode_ids": [episode], "verified": True,
            }
            torch.save(state, candidate)
            for extra in ((), ("--protocol-from", str(reference)), ("--split", "test", "--test-settings-from", str(reference))):
                errors = StringIO()
                with self.subTest(episode=episode, flags=extra), redirect_stderr(errors), self.assertRaises(SystemExit):
                    evaluate_benchmark(("--checkpoint", str(candidate), *arguments, *extra))
                self.assertIn(problem, errors.getvalue())
        (cache / "cache_manifest.json").unlink()
        state["cache_provenance"]["train_episode_ids"] = [1]
        torch.save(state, candidate)
        with self.assertRaises(SystemExit):
            self.evaluate(candidate, *arguments)

    def test_generic_cli_marks_unknown_training_and_keeps_legacy_check_and_custom_caches(self):
        cache = self.make_pusht_cache()
        student = self.save_checkpoint("student.pt", 1, self.options, data_dir=cache)
        verified = self.evaluate(student)
        self.save_checkpoint(student.name, 1, self.options, data_dir=cache, protocol=verified["protocol"])
        (self.root / "run_manifest.json").unlink()
        with self.assertRaises(SystemExit):
            self.evaluate(student)
        exploratory = self.evaluate(student, "--allow-unverified-splits")
        self.assertFalse(exploratory["training_split_verified"])
        student.with_suffix(".benchmark.json").write_text(json.dumps(verified), encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.evaluate(student, "--check")
        legacy = {k: v for k, v in verified.items() if k not in ("training_split_verified", "cache_manifest_sha256")}
        student.with_suffix(".benchmark.json").write_text(json.dumps(legacy), encoding="utf-8")
        self.assertEqual(self.evaluate(student, "--check"), exploratory)
        (cache / "cache_manifest.json").unlink()
        custom = self.evaluate(student)
        self.assertFalse(custom["training_split_verified"])
        self.assertNotIn("cache_manifest_sha256", custom)
        self.assertEqual(custom["metrics"], verified["metrics"])

    def test_reference_manifest_must_match_even_when_forecast_tensors_are_identical(self):
        cache = self.make_pusht_cache()
        checkpoint = self.save_checkpoint("student.pt", 1, self.options, data_dir=cache)
        report = self.evaluate(checkpoint)
        path = self.root / "report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        manifest = cache / "cache_manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        (self.root / "run_manifest.json").write_text(json.dumps({"cache": {"cache_manifest_sha256": digest}}))
        self.assertEqual(self.evaluate(checkpoint)["protocol"], report["protocol"])
        with self.assertRaises(SystemExit):
            self.evaluate(checkpoint, "--protocol-from", str(path))
        with self.assertRaises(SystemExit):
            self.evaluate(checkpoint, "--split", "test", "--test-settings-from", str(path))

    def test_comparison_preflights_parent_provenance_and_propagates_legacy_override(self):
        cache = self.make_pusht_cache()
        (self.root / "run_manifest.json").unlink()
        for split, episode in (("train", 100), ("val", 0)):
            directory = cache / split
            directory.mkdir()
            for index in range(2):
                torch.save({"latent": torch.full((2, 16, 4, 4), float(episode)), "action": torch.zeros(16, 2),
                            "episode_index": episode}, directory / f"clip_{index}.pt")
        checkpoint = self.save_checkpoint("source.pt", 1, self.options, data_dir=cache)
        state = torch.load(checkpoint, weights_only=True)
        state["config"]["post_training"] = {"sampling_steps": 4}
        state["config"]["train"].update(lr=0.001, val_batches=1)
        torch.save(state, checkpoint)
        output = self.root / "comparison"
        args = ["--checkpoint", str(checkpoint), "--output-dir", str(output), "--steps", "1", "--rollout-horizon", "4"]

        def run(script, *command):
            if script.name == "train.py":
                train(list(command))
            else:
                evaluate_benchmark(command)
            return 0.1

        with (
            patch("scripts.compare_self_rollout._run", side_effect=run),
            patch("train.setup_runtime", return_value=self.setup_runtime.return_value),
            redirect_stdout(StringIO()), redirect_stderr(StringIO()),
        ):
            with self.assertRaises(SystemExit):
                compare_self_rollout(args)
            self.assertFalse(output.exists())
            compare_self_rollout([*args, "--allow-unverified-splits"])
        summary = json.loads((output / "summary.json").read_bytes())
        self.assertFalse(summary["all_training_splits_verified"])
        self.assertTrue(all(not arm["training_split_verified"] for arm in summary["results"].values()))

    def test_pusht_checks_every_candidate_before_evaluating_even_when_allowing_unknown_sources(self):
        data_dir = self.make_pusht_cache()
        anchor = self.save_checkpoint("anchor.pt", 1, self.options, data_dir=data_dir)
        candidate = self.save_checkpoint("candidate.pt", 2, self.options, data_dir=data_dir)
        state = torch.load(candidate, weights_only=True)
        output_dir = self.root / "reports"
        for episode, message in ((0, "trained on held-out"), (10, "trained on held-out"), (100, "different PushT")):
            with self.subTest(episode=episode), patch("scripts.eval_pusht._run_benchmark") as evaluate:
                state["cache_provenance"] = {
                    "version": 1, "manifest_sha256s": ["0" * 64], "train_episode_ids": [episode], "verified": True,
                }
                torch.save(state, candidate)
                with self.assertRaisesRegex(ValueError, message):
                    self.run_pusht(checkpoint=[anchor, candidate], data_dir=data_dir, output_dir=output_dir,
                                   allow_unverified_splits=True)
                evaluate.assert_not_called()
                self.assertFalse(output_dir.exists())

    def test_pusht_missing_provenance_requires_explicit_opt_in_and_flags_reports(self):
        data_dir = self.make_pusht_cache()
        (self.root / "run_manifest.json").unlink()
        student = self.save_checkpoint("student.pt", 2, self.options, data_dir=data_dir)
        output_dir = self.root / "reports"
        with self.assertRaisesRegex(ValueError, "Cannot verify the training split"):
            self.run_pusht(checkpoint=[student], data_dir=data_dir, output_dir=output_dir)
        self.assertFalse(output_dir.exists())
        self.run_pusht(checkpoint=[student], data_dir=data_dir, output_dir=output_dir, allow_unverified_splits=True)
        selection = json.loads((output_dir / "selection.json").read_bytes())
        self.assertFalse(selection["all_training_splits_verified"])
        self.assertFalse(selection["selected"]["training_split_verified"])
        validation = json.loads((output_dir / selection["selected"]["report"]).read_bytes())
        self.assertFalse(validation["training_split_verified"])
        self.assertFalse(json.loads((output_dir / "test.json").read_bytes())["training_split_verified"])

    def test_pusht_legacy_archive_checks_original_manifest_even_after_cache_relocation(self):
        cache = self.make_pusht_cache()
        student = self.save_checkpoint("ckpt_000003.pt", 3, self.options, data_dir=cache)
        archive = self.root / "archived_checkpoints" / ("after_000001_" + "d" * 32)
        archive.mkdir(parents=True)
        student = student.rename(archive / student.name)
        data_dir = cache.rename(self.root / "relocated")
        self.run_pusht(checkpoint=[student], data_dir=data_dir, output_dir=self.root / "reports")
        manifest = data_dir / "cache_manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "different PushT cache manifest"):
            self.run_pusht(checkpoint=[student], data_dir=data_dir, output_dir=self.root / "again",
                           allow_unverified_splits=True)

    def test_pusht_rejects_validation_episode_copied_into_test_split(self):
        data_dir = self.make_pusht_cache()
        checkpoint = self.save_checkpoint("student.pt", 1, self.options, data_dir=data_dir)
        output_dir = self.root / "reports"
        val = data_dir / "episodes" / "val" / "episode_000000.pt"
        test = data_dir / "episodes" / "test" / "episode_000010.pt"

        duplicate = test.with_name(val.name)
        duplicate.write_bytes(val.read_bytes())
        with self.assertRaisesRegex(ValueError, "Held-out test episode files do not match"):
            self.run_pusht(checkpoint=[checkpoint], data_dir=data_dir, output_dir=output_dir)
        duplicate.unlink()

        test.write_bytes(val.read_bytes())
        with self.assertRaisesRegex(ValueError, "episode_index .* differs from the manifest"):
            self.run_pusht(checkpoint=[checkpoint], data_dir=data_dir, output_dir=output_dir)
        self.assertFalse(output_dir.exists())

    def test_pusht_rejects_overlapping_manifest_splits(self):
        data_dir = self.make_pusht_cache()
        checkpoint = self.save_checkpoint("student.pt", 1, self.options, data_dir=data_dir)
        path = data_dir / "cache_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["splits"]["train"]["episodes"][0]["episode_index"] = 10
        path.write_text(json.dumps(manifest), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Episode 10 appears more than once"):
            self.run_pusht(checkpoint=[checkpoint], data_dir=data_dir, output_dir=self.root / "reports")

    def test_pusht_rejects_truncated_episode_and_misplaced_optional_clips(self):
        data_dir = self.make_pusht_cache()
        checkpoint = self.save_checkpoint("student.pt", 1, self.options, data_dir=data_dir)
        path = data_dir / "episodes" / "test" / "episode_000010.pt"
        original = path.read_bytes()
        episode = torch.load(path, weights_only=True)
        episode["frame_index"][0] -= 1
        torch.save(episode, path)
        with self.assertRaisesRegex(ValueError, "does not contain the complete frame range"):
            self.run_pusht(checkpoint=[checkpoint], data_dir=data_dir, output_dir=self.root / "reports")

        path.write_bytes(original)
        episode_dir = data_dir / "train"
        episode_dir.mkdir()
        clip = episode_dir / "clip_000000.pt"
        clip.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "Cached train clip .* outside its manifest split"):
            self.run_pusht(checkpoint=[checkpoint], data_dir=data_dir, output_dir=self.root / "reports")
        episode.update(episode_index=100)
        torch.save(episode, clip)
        with self.assertRaisesRegex(ValueError, "training window matches held-out"):
            self.run_pusht(checkpoint=[checkpoint], data_dir=data_dir, output_dir=self.root / "reports")
        episode["latent"] += 1
        torch.save(episode, clip)
        self.run_pusht(checkpoint=[checkpoint], data_dir=data_dir, output_dir=self.root / "reports")


if __name__ == "__main__":
    unittest.main()
