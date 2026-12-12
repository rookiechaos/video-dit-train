from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from train import main


class DMDUpdateRatioTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "run"
        self.recipe = self.root / "dmd.yaml"
        self.teacher = self.root / "teacher.pt"
        self.student = self.root / "student.pt"
        model_config = DiTConfig(
            in_channels=1, action_dim=2, spatial_size=2, patch_size=1, num_frames=6,
            hidden_dim=8, depth=1, num_heads=2,
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(9)
            teacher = CausalVideoDiT(model_config)
            teacher.unpatch.weight.normal_(std=0.01)
            student = CausalVideoDiT(model_config)
            teacher.unpatch.bias.fill_(0.25)
        model = asdict(model_config)
        torch.save({"config": {"model": model}, "ema": teacher.state_dict()}, self.teacher)
        torch.save({
            "config": {"model": model, "post_training": {"sampling_steps": 4}},
            "model": student.state_dict(), "ema": student.state_dict(),
        }, self.student)
        self.config = {
            "model": model,
            "data": {"synthetic_samples": 4},
            "train": {
                "output_dir": str(self.output), "batch_size": 2, "grad_accum": 2, "max_steps": 1,
                "warmup_steps": 0, "log_every": 1, "save_every": 1, "val_batches": 1, "lr": 0.001,
            },
            "benchmark": {"enabled": False, "context_frames": 2, "prediction_frames": 2},
            "distillation": {
                "mode": "dmd", "teacher_checkpoint": str(self.teacher), "fake_updates_per_student_step": 2,
            },
        }
        self.runtime = RuntimeContext(
            torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1,
        )

    def _run(self, source_flag: str, source: Path):
        self.recipe.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        with patch("train.setup_runtime", return_value=self.runtime), redirect_stdout(StringIO()):
            main(["--config", str(self.recipe), source_flag, str(source)])

    def _check_optimizer_steps(self, step: int):
        path = self.output / f"ckpt_{step:06d}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["step"], step)
        dmd = checkpoint["dmd"]
        self.assertEqual(dmd["identity"]["fake_updates_per_student_step"], 2)
        student_steps = {int(state["step"]) for state in checkpoint["optimizer"]["state"].values()}
        fake_steps = {int(state["step"]) for state in dmd["optimizer"]["state"].values()}
        self.assertEqual(student_steps, {step})
        self.assertEqual(fake_steps, {2 * step})
        return path

    def test_fake_optimizer_steps_and_logs_persist_through_resume(self):
        self._run("--init-from", self.student)
        checkpoint = self._check_optimizer_steps(1)
        self.config["train"]["max_steps"] = 2
        self._run("--resume", checkpoint)
        self._check_optimizer_steps(2)

        metrics_path = self.output / "metrics.jsonl"
        records = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([record["step"] for record in records], [1, 2])
        self.assertEqual([record["dmd_fake_score_updates"] for record in records], [2, 2])
        self.assertTrue(all(math.isfinite(record["dmd_fake_score_loss"]) for record in records))

        self.config["train"]["max_steps"] = 3
        self.config["distillation"]["fake_updates_per_student_step"] = 1
        with self.assertRaisesRegex(ValueError, "DMD resume requires matching teacher and score settings"):
            self._run("--resume", self.output / "ckpt_000002.pt")

    def test_ratio_must_be_positive_integer(self):
        for value in (True, 0, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, r"distillation\.fake_updates_per_student_step must be a positive integer",
            ):
                self.config["distillation"]["fake_updates_per_student_step"] = value
                self._run("--init-from", self.student)
