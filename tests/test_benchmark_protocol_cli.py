from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.eval_benchmark import main as evaluate_benchmark
from scripts.eval_pusht import _run as evaluate_pusht
from src.benchmark import resolve_benchmark_selection
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext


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
        runtime_patch.start()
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
        for seed, split in enumerate(("val", "test")):
            directory = data_dir / "episodes" / split
            directory.mkdir(parents=True)
            generator = torch.Generator().manual_seed(seed)
            for index in range(3):
                torch.save({
                    "latent": torch.randn(2, 22, 4, 4, generator=generator),
                    "action": torch.randn(22, 2, generator=generator),
                }, directory / f"episode_{index:06d}.pt")
        manifest = {"vae": {"repo_id": "unused/test", "revision": "0" * 40, "scaling_factor": 1.0}}
        (data_dir / "cache_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return data_dir

    def run_pusht(self, **options):
        def run_evaluator(command, *, check):
            self.assertTrue(check)
            self.assertEqual(Path(command[1]).name, "eval_benchmark.py")
            evaluate_benchmark(command[2:])

        defaults = {"weights": None, "selection_metric": None, "rollout_horizon": 5, "num_videos": 0}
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
        self.assertTrue(set(test["noise_seeds"]).isdisjoint(val["noise_seeds"]))
        self.assertNotEqual(test["data_identity"], val["data_identity"])
        self.assertEqual(test["rollout_horizon"], 5)
        self.assertIn("benchmark_three_block_generated_mse_h12", report["metrics"])
        self.assertIn("benchmark_rollout_persistence_mse_h5", report["metrics"])

        alternate = self.save_checkpoint("alternate.pt", 1, {**self.options, "sampling_steps": 7}, data_dir=data_dir)
        inherited = self.evaluate(alternate, "--split", "test", "--test-settings-from",
                                  str(output_dir / selection["selected"]["report"]), "--rollout-horizon", "5")
        self.assertEqual(inherited["protocol"], test)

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


if __name__ == "__main__":
    unittest.main()
