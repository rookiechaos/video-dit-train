"""Compatibility checks for shared training files, recipes and dependency boundaries."""

from contextlib import redirect_stderr
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from scripts import benchmark_training, scale_model, train_tpu
from src import benchmark_results, distillation, dmd, runtime as legacy_runtime, training_config, video_cache
from src.checkpoint import read_checkpoint, save_checkpoint
from src.core import config, hashing, runtime, serialization
from src.ema import EMAModel
from src.objectives import distillation as velocity, dmd as distribution_matching


class CoreCompatibilityTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_legacy_imports_and_tensor_digests(self):
        self.assertIs(config.validate_training_recipe, training_config.validate_training_recipe)
        self.assertIs(runtime.RuntimeContext, legacy_runtime.RuntimeContext)
        self.assertIs(hashing.file_sha256, video_cache.file_sha256)
        weights = {
            "z": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).transpose(0, 1),
            "a": torch.tensor(42),
            "empty": torch.empty(0),
        }
        digest = benchmark_results.weights_sha256(weights)
        self.assertEqual(hashing.weights_sha256(dict(reversed(weights.items()))), digest)
        self.assertNotEqual(hashing.weights_sha256({**weights, "a": torch.tensor(41)}), digest)
        with self.assertRaisesRegex(ValueError, "CPU"):
            hashing.weights_sha256({"bad": torch.empty(1, device="meta")})

    def test_legacy_objective_imports_resolve_to_the_same_classes_and_functions(self):
        for legacy, current in ((distillation, velocity), (dmd, distribution_matching)):
            for name in legacy.__all__:
                self.assertIs(getattr(legacy, name), getattr(current, name))
        self.assertEqual(distillation.VelocityDistillation.__module__, "src.objectives.distillation")
        self.assertEqual(dmd.DMD.__module__, "src.objectives.dmd")

    def test_video_cache_loads_without_evaluation_modules(self):
        root = Path(__file__).resolve().parents[1]
        probe = (
            "import sys; import src.video_cache; "
            "assert not {'src.benchmark', 'src.benchmark_results'}.intersection(sys.modules)"
        )
        subprocess.run([sys.executable, "-B", "-c", probe], cwd=root, check=True)

    def test_legacy_json_digests_and_nonfinite_reports(self):
        value = {"z": [1.3, 4], "a": {"name": "café"}}
        for compact in (False, True):
            args = {"separators": (",", ":")} if compact else {}
            encoded = json.dumps(value, sort_keys=True, allow_nan=False, **args).encode()
            self.assertEqual(serialization.json_bytes(value, compact=compact), encoded)
            self.assertEqual(hashing.json_sha256(value, compact=compact), hashlib.sha256(encoded).hexdigest())
        report = {**value, "metrics": (float("nan"), float("inf"), 1)}
        with self.assertRaises(ValueError):
            hashing.json_sha256(report)
        previous, current = (self.root / name for name in ("previous.json", "current.json"))
        benchmark_results.write_json(previous, report)
        serialization.write_json(current, report)
        self.assertEqual(current.read_bytes(), previous.read_bytes())
        self.assertEqual(hashing.file_sha256(current), hashlib.sha256(previous.read_bytes()).hexdigest())

    def test_interrupted_write_does_not_publish_partial_metadata(self):
        path = self.root / "metadata.json"
        serialization.write_json(path, {"version": 1})
        with self.assertRaises(TypeError):
            serialization.write_json(path, {"version": 2, "unsupported": object()})
        with patch.object(Path, "replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            serialization.write_text_atomic(path, "replacement")
        self.assertEqual(list(self.root.iterdir()), [path])
        self.assertEqual(json.loads(path.read_bytes()), {"version": 1})

    def test_complete_recipe_and_scaling_template_use_one_schema(self):
        recipe = self.root / "recipe.yaml"
        recipe.write_text("model: {}\ndata: {}\ntrain: {batch_size: 1, lr: 3e-4, max_steps: 1}\n")
        with self.assertRaisesRegex(ValueError, "output_dir"):
            config.read_training_recipe(recipe)
        options = config.read_training_recipe(recipe, output_override=True)
        self.assertEqual(options["train"]["lr"], 0.0003)
        template = {"model": options["model"], "train": {"lr": "3e-4"}}
        config.validate_training_template(template)
        self.assertEqual(template["train"]["lr"], options["train"]["lr"])

    def test_timing_plan_validates_before_normalizing_a_copy(self):
        source = {"model": {}, "data": {}, "train": {"device": "xla", "lr": "3e-4"}}
        plan = benchmark_training.build_plan(source, self.root, 1, 1)
        self.assertEqual(source["train"]["lr"], "3e-4")
        for job in plan.values():
            self.assertEqual(job["config"]["train"]["lr"], 0.0003)
        source["train"] = list(source["train"].items())
        with self.assertRaisesRegex(ValueError, "train.*mapping"):
            benchmark_training.build_plan(source, self.root, 1, 1)

    def test_launchers_reject_invalid_options_before_writing_or_launching(self):
        path, output = self.root / "recipe.yaml", self.root / "output"
        self.enterContext(redirect_stderr(StringIO()))
        for field in ("depth: 1, depth: 2", "action_dropuot: 1", "grad_checkpoint: 'false'"):
            path.write_text(
                "model: {" + field + "}\ndata: {}\n"
                "train: {device: xla, output_dir: base, batch_size: 1, lr: 0.001, max_steps: 1}\n"
            )
            args = ["--config", str(path)]
            with patch("scripts.train_tpu.launch_tpu") as launch:
                with self.subTest(field=field, cli="tpu"), self.assertRaises(SystemExit):
                    train_tpu.main(args)
                launch.assert_not_called()
            with self.subTest(field=field, cli="timing"), self.assertRaises(SystemExit):
                benchmark_training.main([*args, "--output-dir", str(output), "--dry-run"])
            argv = ["scale_model.py", *args, "--target-params", "100000", "--output", str(output), "--run-dir", "new"]
            with self.subTest(field=field, cli="scale"), patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                scale_model.main()
            self.assertFalse(output.exists())

    def test_checkpoint_validation_metadata_is_optional(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        rt = runtime.RuntimeContext(torch.device("cpu"), "cpu", torch.float32, runtime.NoOpScaler(), False, "none", 0, 0, 1)
        model = torch.nn.Linear(2, 2)
        ema = EMAModel(model, rt)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        path = self.root / "checkpoint.pt"
        args = (path, model, ema, optimizer, scheduler, rt, 1, {})
        save_checkpoint(*args)
        self.assertNotIn("validation", read_checkpoint(path))
        record = {"version": 1, "cases_sha256": "a" * 64}
        save_checkpoint(*args, validation=record)
        self.assertEqual(read_checkpoint(path)["validation"], record)
