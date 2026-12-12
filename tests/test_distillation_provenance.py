from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from scripts.eval_benchmark import main as evaluate
from src.distillation import inherited_sampler, load_velocity_distillation
from src.dmd import build_dmd
from src.model import CausalVideoDiT, DiTConfig
from src.research.common import load_model
from src.runtime import NoOpScaler, RuntimeContext
from train import main


class DistillationProvenanceTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        self.config = {
            "model": {"num_frames": 6, "in_channels": 1, "spatial_size": 4, "action_dim": 2,
                      "depth": 1, "hidden_dim": 16, "num_heads": 2, "action_dropout": 0.25},
            "data": {"synthetic_samples": 4},
            "train": {"batch_size": 2, "max_steps": 1, "lr": 0.001, "val_batches": 1},
            "benchmark": {"enabled": True, "num_samples": 2, "context_frames": 2, "prediction_frames": 2,
                          "sampling_steps": 1},
        }

    def train(self, name, steps, *args):
        recipe = self.root / "train.yaml"
        self.config["train"].update(max_steps=steps, output_dir=str(self.root / name))
        recipe.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        with redirect_stdout(StringIO()), patch("train.setup_runtime", return_value=self.runtime):
            main(["--config", str(recipe), *args])
        return self.root / name / f"ckpt_{steps:06d}.pt"

    def test_legacy_exact_resume_preserves_metadata_unless_superseded_by_euler(self):
        metadata = {"sampling_steps": None, "guidance_scale": None}
        self.assertIsNone(inherited_sampler({}))
        self.assertEqual(inherited_sampler({"post_training": metadata}), metadata)
        euler = {"mode": "euler", "teacher_checkpoint": "teacher.pt", "teacher_sampling_steps": 8}
        saved = {"post_training": metadata, "distillation": euler}
        self.assertEqual(inherited_sampler(saved), {"sampling_steps": 4, "guidance_scale": None})

    def test_active_cfg_beats_stale_sampler_metadata_on_both_load_paths(self):
        teacher = self.train("teacher", 1)
        self.config["distillation"] = {"mode": "cfg", "teacher_checkpoint": str(teacher), "guidance_scale": 2.5}
        student = self.train("student", 2, "--resume", str(teacher))
        state = torch.load(student, weights_only=True)
        # Older training YAML could carry unrelated four-step metadata through CFG training.
        state["config"]["post_training"] = {"sampling_steps": 4, "guidance_scale": 7.0}
        torch.save(state, student)
        expected = {"sampling_steps": None, "guidance_scale": 2.5}
        self.assertEqual(inherited_sampler(state["config"]), expected)
        del self.config["distillation"]
        for flag in ("--init-from", "--resume"):
            with self.subTest(flag=flag):
                output = self.train(flag, 3 if flag == "--resume" else 1, flag, str(student))
                saved = torch.load(output, weights_only=True)
                self.assertEqual(saved["config"]["post_training"], expected)
                self.assertEqual(saved["benchmark"]["protocol"]["sampling_steps"], 1)

    def test_effective_dropout_protects_all_cfg_consumers_and_preserves_legacy_replay(self):
        self.config["benchmark"].update(guidance_mode="cfg", guidance_scale=2.0)
        self.config["model"]["action_dropout"] = 0.0
        with self.assertRaisesRegex(ValueError, "action_dropout"):
            self.train("conditional", 1)
        self.assertFalse((self.root / "conditional").exists())
        self.config["model"]["action_dropout"] = 0.25
        checkpoint = self.train("teacher", 1)
        state = torch.load(checkpoint, weights_only=True)
        state["effective_action_dropout"] = 0.0
        torch.save(state, checkpoint)
        model_cfg = DiTConfig.from_mapping(state["config"]["model"])
        teacher = {"teacher_checkpoint": str(checkpoint)}
        with self.assertRaisesRegex(ValueError, "action_dropout"):
            load_velocity_distillation({**teacher, "mode": "cfg"}, model_cfg, self.runtime)
        with self.assertRaisesRegex(ValueError, "null-action"):
            load_model(checkpoint, require_cfg=True)
        with self.assertRaisesRegex(ValueError, "action_dropout"):
            build_dmd({**teacher, "mode": "dmd"}, CausalVideoDiT(model_cfg), self.runtime, guidance_scale=2.0)
        args = ["--checkpoint", str(checkpoint)]
        stderr = StringIO()
        with (
            patch("scripts.eval_benchmark.setup_runtime", return_value=self.runtime),
            redirect_stdout(StringIO()), redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit):
                evaluate(args)
            self.assertIn("action dropout", stderr.getvalue())
            evaluate([*args, "--guidance-scale", "1"])
            evaluate([*args, "--check"])
