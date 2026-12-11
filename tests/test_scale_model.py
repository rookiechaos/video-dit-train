from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from scripts.scale_model import main


class ScaleModelTest(unittest.TestCase):
    def scale(self, extra_config):
        config = {
            "model": {"hidden_dim": 16, "depth": 1, "num_heads": 2},
            "train": {"output_dir": "runs/source"},
            **extra_config,
        }
        with TemporaryDirectory() as work:
            source = Path(work) / "source.yaml"
            output = Path(work) / "scaled.yaml"
            source.write_text(yaml.safe_dump(config), encoding="utf-8")
            argv = [
                "scale_model.py", "--config", str(source), "--target-params", "60000",
                "--output", str(output), "--run-dir", "runs/scaled",
            ]
            stdout = StringIO()
            with patch.object(sys, "argv", argv), redirect_stdout(stdout):
                main()
            scaled = yaml.safe_load(output.read_text(encoding="utf-8"))
        self.assertNotEqual(scaled["model"], config["model"])
        return scaled, stdout.getvalue()

    def test_inherited_sampling_budget_does_not_trigger_euler_warm_start(self):
        post_training = {"sampling_steps": 4, "guidance_scale": 3.0}
        disabled_euler = {"mode": "euler", "teacher_checkpoint": "teacher.pt", "weight": 0.0}
        for recipe in ({}, {"distillation": disabled_euler}):
            with self.subTest(recipe=recipe):
                scaled, stdout = self.scale({**recipe, "post_training": post_training})
                self.assertEqual(scaled["post_training"], post_training)
                self.assertEqual(scaled.get("distillation"), recipe.get("distillation"))
                self.assertNotIn("initialize the resized student", stdout)

    def test_active_euler_recipe_disables_warm_start_on_resize(self):
        scaled, stdout = self.scale({
            "distillation": {"mode": "euler", "teacher_checkpoint": "teacher.pt", "teacher_sampling_steps": 8},
        })
        self.assertIs(scaled["distillation"]["init_from_teacher"], False)
        self.assertEqual(scaled["distillation"]["teacher_sampling_steps"], 8)
        self.assertIn("initialize the resized student", stdout)


if __name__ == "__main__":
    unittest.main()
