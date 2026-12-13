from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from scripts.eval_benchmark import main as evaluate
from src.benchmark import BenchmarkResult, build_quality_benchmark
from src.benchmark_results import weights_sha256
from src.data import build_benchmark_dataset
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from src.training_benchmark import TrainingBenchmark
from train import main as train


class BenchmarkIntegrityTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.run = self.root / "run"
        self.checkpoint = self.run / "ckpt_000001.pt"
        self.report = self.checkpoint.with_suffix(".benchmark.json")
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.enterContext(patch("train.setup_runtime", return_value=self.rt))
        self.enterContext(patch("scripts.eval_benchmark.setup_runtime", return_value=self.rt))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        self.config = {
            "model": {"in_channels": 1, "action_dim": 2, "spatial_size": 4, "num_frames": 4,
                      "hidden_dim": 16, "depth": 1, "num_heads": 2, "action_dropout": 0.0},
            "data": {"synthetic_samples": 4},
            "train": {"batch_size": 2, "max_steps": 1, "val_batches": 1, "lr": 1e-12,
                      "output_dir": str(self.run), "save_every": 1},
            "benchmark": {"enabled": True, "num_samples": 2, "context_frames": 2, "prediction_frames": 2,
                          "sampling_steps": 1, "seed": 2026000},
        }

    def run_training(self, *args):
        recipe = self.root / "train.yaml"
        recipe.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        train(["--config", str(recipe), *args])

    def replay(self):
        evaluate(["--checkpoint", str(self.checkpoint), "--check", "--rtol", "1", "--atol", "1"])

    def test_default_policy_is_saved_with_the_training_score(self):
        self.run_training()
        state = torch.load(self.checkpoint, weights_only=True)
        report = json.loads(self.report.read_bytes())
        policy = {"weights": "model", "metric": "benchmark_latent_mse"}
        self.assertEqual(state["benchmark"]["selection"], policy)
        self.assertEqual(report["selection"], policy)
        self.assertEqual(state["benchmark"]["best"]["weights"], "model")
        self.replay()

    def test_nonfinite_unused_branch_blocks_selected_weights_and_training_parents(self):
        self.run_training()
        self.config["train"].update(output_dir=str(self.root / "fork"), max_steps=2)
        for damaged, valid in (("ema", "model"), ("model", "ema")):
            with self.subTest(damaged=damaged):
                state = torch.load(self.checkpoint, weights_only=True)
                key = next(name for name in state[damaged] if name.endswith("null_action"))
                state[damaged][key].fill_(float("nan"))
                path = self.root / f"bad_{damaged}.pt"
                torch.save(state, path)
                evaluate(["--checkpoint", str(path), "--weights", valid])
                with self.assertRaises(SystemExit):
                    evaluate(["--checkpoint", str(path), "--weights", damaged])
                for flag in ("--resume", "--init-from"):
                    with self.assertRaisesRegex(ValueError, "Nonfinite"):
                        self.run_training(flag, str(path))
                self.assertFalse((self.root / "fork" / "ckpt_000002.pt").exists())

    def test_nonfinite_unused_branch_cannot_win_a_live_benchmark(self):
        original = TrainingBenchmark.evaluate

        def corrupt_then_score(benchmark, model, *args, **kwargs):
            with torch.no_grad():
                next(p for name, p in model.named_parameters() if name.endswith("null_action")).fill_(float("nan"))
            return original(benchmark, model, *args, **kwargs)

        with patch.object(TrainingBenchmark, "evaluate", corrupt_then_score):
            self.run_training()
        report = json.loads(self.report.read_bytes())
        self.assertTrue(torch.isfinite(torch.tensor(report["metrics"]["benchmark_latent_mse"])))
        self.assertIn("Nonfinite", report["diagnostic_reason"])
        self.assertIsNone(json.loads((self.run / "best_benchmark.json").read_bytes()))
        self.replay()

    def test_resume_and_replay_apply_the_same_report_metadata_checks(self):
        self.run_training()
        original = self.report.read_bytes()
        for key, value in (("dtype", "torch.bfloat16"), ("quantization", "w8a8"),
                           ("schema_version", 2), ("diagnostic_reason", "altered")):
            with self.subTest(field=key):
                report = json.loads(original)
                target = report["runtime"] if key in ("dtype", "quantization") else report
                target[key] = value
                self.report.write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaises(SystemExit):
                    self.replay()
                fork = self.root / key
                self.config["train"].update(output_dir=str(fork), max_steps=2)
                self.run_training("--resume", str(self.checkpoint))
                self.assertFalse((fork / "inherited_best").exists())
                self.assertEqual(json.loads((fork / "best_benchmark.json").read_bytes())["step"], 2)

    def test_tolerance_only_applies_to_recomputed_floating_scores(self):
        self.run_training()
        original = self.report.read_bytes()
        self.replay()
        for change in ("weight_source", "missing_digest", "protocol", "runtime", "metric", "case"):
            with self.subTest(change=change):
                report = json.loads(original)
                if change == "weight_source":
                    report["weights"] = "ema"
                elif change == "missing_digest":
                    del report["weights_sha256"]
                elif change == "protocol":
                    report["protocol"]["guidance_scale"] += 1e-7
                elif change == "runtime":
                    report["runtime"]["world_size"] += 1
                elif change == "metric":
                    report["metrics"]["benchmark_latent_mse"] += 1e-7
                else:
                    report["cases"][0]["latent_mse_by_frame"][1] += 1e-7
                self.report.write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaises(SystemExit):
                    self.replay()

    def test_legacy_reports_still_replay_but_case_identifiers_must_be_exact(self):
        self.run_training()
        state = torch.load(self.checkpoint, weights_only=True)
        del state["benchmark"]["result_sha256"]
        torch.save(state, self.checkpoint)
        report = json.loads(self.report.read_bytes())
        del report["weights_sha256"]
        self.report.write_text(json.dumps(report), encoding="utf-8")
        self.replay()
        report["cases"][0]["noise_seed"] += 1.0
        self.report.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.replay()

    def test_replay_and_resume_reject_replaced_weights_even_when_scores_are_identical(self):
        self.run_training()
        state = torch.load(self.checkpoint, weights_only=True)
        # The conditional-only forecast never uses this parameter.
        key = next(name for name in state["model"] if name.endswith("null_action"))
        state["ema"][key].add_(1)
        torch.save(state, self.checkpoint)
        self.replay()
        state["model"][key].add_(1)
        torch.save(state, self.checkpoint)
        with self.assertRaises(SystemExit):
            self.replay()
        fork = self.root / "fork"
        self.config["train"].update(output_dir=str(fork), max_steps=2)
        self.run_training("--resume", str(self.checkpoint))
        self.assertEqual(json.loads((fork / "best_benchmark.json").read_bytes())["step"], 2)

    def test_off_cadence_checkpoint_cannot_adopt_an_offline_report(self):
        self.config["train"]["max_steps"] = 2
        self.config["benchmark"]["every"] = 2
        self.run_training()
        self.assertFalse(self.report.exists())
        output = self.root / "offline.json"
        evaluate(["--checkpoint", str(self.checkpoint), "--output", str(output)])
        output.rename(self.report)
        with self.assertRaises(SystemExit):
            self.replay()

    def test_training_report_cannot_drop_or_upgrade_unverified_cache_evidence(self):
        for offset, split in ((0, "train"), (2, "val")):
            folder = self.root / split
            folder.mkdir()
            for index in range(2):
                episode = index + offset
                torch.save({
                    "latent": torch.full((1, 4, 4, 4), float(episode)), "action": torch.zeros(4, 2),
                    "episode_index": episode,
                }, folder / f"clip_{index}.pt")
        self.config["data"]["data_dir"] = str(self.root)
        self.run_training()
        self.replay()
        report = json.loads(self.report.read_bytes())
        self.assertIs(report.pop("training_split_verified"), False)
        for altered in (report, {**report, "training_split_verified": True}):
            self.report.write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.replay()

    def test_cache_replacement_before_or_during_live_evaluation_cannot_change_a_score(self):
        folder = self.root / "val"
        folder.mkdir()
        self.config["data"]["data_dir"] = str(self.root)
        for index in range(2):
            torch.save({"latent": torch.zeros(1, 4, 4, 4), "action": torch.zeros(4, 2)}, folder / f"clip_{index}.pt")
        cfg = DiTConfig.from_mapping(self.config["model"])
        dataset = build_benchmark_dataset(self.config, cfg, "val", 0, 2)
        bench = build_quality_benchmark(self.config["benchmark"], dataset, cfg, 2)
        model = CausalVideoDiT(cfg)
        bench.evaluate(model, self.rt)

        def replace_clip(*args, **kwargs):
            replacement = self.root / "changed.pt"
            torch.save({"latent": torch.ones(1, 4, 4, 4), "action": torch.ones(4, 2)}, replacement)
            replacement.replace(folder / "clip_0.pt")

        with model.register_forward_hook(replace_clip), self.assertRaisesRegex(ValueError, "cache changed"):
            bench.evaluate(model, self.rt)
        with self.assertRaisesRegex(ValueError, "cache changed"):
            bench.evaluate(model, self.rt)

    def test_nonfinite_rollout_disqualifies_a_finite_short_horizon_score(self):
        cfg = DiTConfig.from_mapping(self.config["model"])
        dataset = build_benchmark_dataset(self.config, cfg, "val", 0, 2)
        bench = build_quality_benchmark(self.config["benchmark"], dataset, cfg, 2)
        training = TrainingBenchmark(bench, {"weights": "model", "metric": "benchmark_latent_mse"}, {})
        result = BenchmarkResult({"benchmark_latent_mse": 1.0, "benchmark_action_gap": float("nan")}, [])
        self.assertIsNone(training.checkpoint_state(self.checkpoint, 1, result)["best"])

    def test_weight_fingerprint_ignores_tensor_layout_and_mapping_order(self):
        values = torch.arange(12, dtype=torch.bfloat16).view(3, 4).t()
        scalar = torch.tensor(4)
        digest = weights_sha256({"values": values, "scalar": scalar})
        self.assertEqual(digest, weights_sha256({"scalar": scalar, "values": values.contiguous()}))
        self.assertNotEqual(digest, weights_sha256({"scalar": scalar, "values": values.flatten()}))
