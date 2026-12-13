from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import yaml

from scripts.benchmark_training import ROOT, build_plan, compare, main, measure
from src.data import CachedVideoActionDataset, build_dataloader
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from train import infinite_batches, main as train_main


class TrainingTimingTest(unittest.TestCase):
    def test_dry_run_resolves_sparse_cuda_and_tpu_jobs_without_creating_output(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "runs"
            for preset, flags, count in (("cuda_compression", ["--flex"], 7), ("tpu_pusht", ["--processes", "both"], 4)):
                log = StringIO()
                with redirect_stdout(log):
                    main(["--config", str(ROOT / f"configs/{preset}.yaml"), "--output-dir", str(output), "--dry-run", *flags])
                plan = json.loads(log.getvalue())
                self.assertEqual(len(plan), count)
                self.assertEqual(len({arm["config"]["train"]["output_dir"] for arm in plan.values()}), count)
                for arm in plan.values():
                    train = arm["config"]["train"]
                    self.assertEqual(train["log_every"], 1)
                    self.assertEqual(train["max_steps"], train["val_every"])
                    self.assertEqual(train["batch_size"] * train["grad_accum"], 8 if preset == "tpu_pusht" else 2)
                self.assertFalse(output.exists())

    def test_measure_uses_total_warmed_time_and_rejects_invalid_updates(self):
        source = yaml.safe_load((ROOT / "configs/cuda_compression.yaml").read_text())
        job = build_plan(source, Path("."), 1, 2)["dense_none"]
        run = {"device": "cpu", "data_replicas": 1, "world_size": 1, "run_id": "original"}
        checkpoint = {
            "step": 3, "scheduler": {"last_epoch": 3}, "run_id": "original",
            "model": {"weight": torch.ones(1)}, "ema": {"weight": torch.ones(1)},
        }
        rows = [
            dict(step=i, data_tokens=4096, step_time_ms=t, train_loss=1.2, grad_norm=2.0)
            for i, t in enumerate((900, 10, 30), 1)
        ]
        rows[-1].update(val_loss=1.1, val_ema_loss=0.9)
        result = measure(job, run, rows, checkpoint)
        self.assertEqual(result["median_step_ms"], 20)
        self.assertEqual(result["p95_step_ms"], 30)
        self.assertEqual(result["data_tokens_per_sec"], 4096 * 50)
        self.assertEqual(result["clips_per_sec"], 100)
        for bad in ({"grad_norm": -1}, {"train_loss": None}, {"data_tokens": 0}, {"step": 2}, {"step_time_ms": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                measure(job, run, [*rows[:-1], {**rows[-1], **bad}], checkpoint)
        for bad in ({"run_id": "other"}, {"scheduler": {"last_epoch": 2}}):
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                measure(job, run, rows, {**checkpoint, **bad})
        for key in ("val_loss", "val_ema_loss"):
            for value in (None, float("inf"), float("nan")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    measure(job, run, [*rows[:-1], {**rows[-1], key: value}], checkpoint)
        for key in ("model", "ema"):
            invalid = {**checkpoint, key: {"weight": torch.tensor(float("nan"))}}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"{key} weights"):
                measure(job, run, rows, invalid)

    def test_matrix_loaders_use_matching_clips_across_model_initializations_and_epochs(self):
        source = yaml.safe_load((ROOT / "configs/cuda_compression.yaml").read_text())
        source["data"]["synthetic_samples"] = 11
        runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        orders = {}
        with torch.random.fork_rng(devices=[]), patch.object(CachedVideoActionDataset, "__getitem__", lambda _, idx: idx):
            for name, job in build_plan(source, Path("."), 1, 9, flex=True).items():
                config = job["config"]
                cfg = DiTConfig.from_mapping(config["model"])
                torch.manual_seed(config["train"]["seed"])
                loader, sampler = build_dataloader(config, cfg, runtime)
                CausalVideoDiT(cfg)
                model_rng = torch.get_rng_state()
                batches = infinite_batches(loader, sampler)
                orders[name] = [next(batches).tolist() for _ in range(10)]
                torch.testing.assert_close(torch.get_rng_state(), model_rng)
        self.assertNotIn("loader_seed", source["data"])
        self.assertNotEqual(orders["dense_none"][:5], orders["dense_none"][5:])
        for name, order in orders.items():
            self.assertEqual(order, orders["dense_none"], name)

    def test_matrix_requires_matching_cached_inputs_across_jobs(self):
        source = yaml.safe_load((ROOT / "configs/cuda_compression.yaml").read_text())
        source["data"]["data_dir"] = "cache"
        plan = build_plan(source, Path("."), 1, 1)
        run = {"device": "cpu", "dtype": "torch.float32", "data_replicas": 1, "world_size": 1, "run_id": "run"}
        checkpoint = {
            "step": 2, "scheduler": {"last_epoch": 2}, "run_id": "run",
            "model": {"weight": torch.ones(1)}, "ema": {"weight": torch.ones(1)},
        }
        rows = [
            dict(step=i, data_tokens=4096, step_time_ms=10, train_loss=1.2, grad_norm=2.0, val_loss=1.1, val_ema_loss=0.9)
            for i in (1, 2)
        ]
        with self.assertRaisesRegex(ValueError, "cache fingerprints"):
            measure(plan["dense_none"], run, rows, checkpoint)
        splits = {"train/clips": "a" * 64, "val/clips": "b" * 64}
        checkpoint["cache_provenance"] = {"current_manifest_sha256": "c" * 64, "split_sha256s": splits}
        results = {name: measure(job, run, rows, checkpoint) for name, job in plan.items()}
        self.assertEqual(results["dense_none"]["split_sha256s"], splits)
        self.assertEqual(results["dense_none"]["cache_manifest_sha256"], "c" * 64)
        for key in splits:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "fingerprints differ"):
                changed = {**results["dense_w8a8"], "split_sha256s": {**splits, key: "d" * 64}}
                compare({**results, "dense_w8a8": changed})
        self.assertNotIn("throughput_ratio", results["dense_none"])
        compare(results)
        self.assertEqual(results["dense_w8a8"]["throughput_ratio"], 1)

    def test_tpu_microbatch_arms_drop_the_same_incomplete_update_per_replica(self):
        source = yaml.safe_load((ROOT / "configs/tpu_synthetic.yaml").read_text())
        source["data"]["synthetic_samples"] = 24
        runtime = RuntimeContext(torch.device("cpu"), "xla", torch.float32, NoOpScaler(), True, "xla", 1, 1, 2)
        orders = {}
        with patch.object(CachedVideoActionDataset, "__getitem__", lambda _, idx: idx):
            for name, job in build_plan(source, Path("."), 1, 2, processes="all").items():
                config = job["config"]
                cfg = DiTConfig.from_mapping(config["model"])
                loader, sampler = build_dataloader(config, cfg, runtime)
                accum = config["train"]["grad_accum"]
                self.assertEqual(len(loader), accum)
                batches = infinite_batches(loader, sampler)
                orders[name] = [torch.cat([next(batches) for _ in range(accum)]).tolist() for _ in range(3)]
        self.assertEqual(orders["xla_all_4x2"], orders["xla_all_8x1"])
        self.assertNotEqual(orders["xla_all_4x2"][0], orders["xla_all_4x2"][1])
        self.assertEqual(len(build_dataloader(source, cfg, runtime)[0]), 3)

    def test_direct_tpu_presets_match_the_timing_matrix_loader_settings(self):
        recipe = ROOT / "configs/tpu_pusht.yaml"
        source = yaml.safe_load(recipe.read_text())
        matrix = build_plan(source, Path("."), 1, 2)
        for preset in ("4x2", "8x1"):
            with (
                self.subTest(preset=preset), patch("train.setup_runtime"), patch("train.cleanup_runtime"),
                patch("train._train") as worker,
            ):
                train_main(["--config", str(recipe), "--microbatch", preset], tpu_worker=True)
                resolved = worker.call_args.args[0]
                expected = matrix[f"xla_1_{preset}"]["config"]
                self.assertEqual(resolved["data"], expected["data"])
                for key in ("batch_size", "grad_accum"):
                    self.assertEqual(resolved["train"][key], expected["train"][key])
                self.assertEqual(resolved["train"]["val_batch_size"], source["train"]["batch_size"])

    def test_tpu_scaling_uses_actual_replica_count_and_matched_microbatches(self):
        def arm(rate, replicas):
            return {
                "runtime": {"device": "xla", "dtype": "torch.bfloat16", "data_replicas": replicas},
                "global_batch": replicas * 8, "data_tokens_per_sec": rate,
            }

        results = {
            "xla_1_4x2": arm(100, 1), "xla_1_8x1": arm(200, 1),
            "xla_all_4x2": arm(300, 4), "xla_all_8x1": arm(400, 4),
        }
        compare(results)
        self.assertAlmostEqual(results["xla_all_8x1"]["throughput_ratio"], 4 / 3)
        self.assertEqual(results["xla_all_8x1"]["scaling_efficiency"], 0.5)
        self.assertEqual(results["xla_all_4x2"]["scaling_efficiency"], 0.75)
        self.assertNotIn("scaling_efficiency", results["xla_1_8x1"])
        for name, result in results.items():
            result["split_sha256s"] = {"train/clips": ("a" if "_all_" in name else "b") * 64}
        with self.assertRaisesRegex(ValueError, "fingerprints differ"):
            compare(results)

    def test_cannot_label_full_attention_as_sparse(self):
        source = yaml.safe_load((ROOT / "configs/cuda_compression.yaml").read_text())
        source["model"]["vsa_top_k"] = 4
        with self.assertRaisesRegex(ValueError, "below the number"):
            build_plan(source, Path("."), 1, 2, flex=True)
