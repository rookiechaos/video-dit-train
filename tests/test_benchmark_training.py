from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from scripts.benchmark_training import ROOT, build_plan, compare, main, measure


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
        checkpoint = {"step": 3, "scheduler": {"last_epoch": 3}, "run_id": "original"}
        rows = [
            dict(step=i, data_tokens=4096, step_time_ms=t, train_loss=1.2, grad_norm=2.0)
            for i, t in enumerate((900, 10, 30), 1)
        ]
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

    def test_cannot_label_full_attention_as_sparse(self):
        source = yaml.safe_load((ROOT / "configs/cuda_compression.yaml").read_text())
        source["model"]["vsa_top_k"] = 4
        with self.assertRaisesRegex(ValueError, "below the number"):
            build_plan(source, Path("."), 1, 2, flex=True)
