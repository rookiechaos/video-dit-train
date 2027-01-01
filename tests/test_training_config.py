"""CLI recipe validation and compatibility with archived configuration dictionaries."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from src.model import DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from src.training_config import comparable_training_options, load_recipe_yaml, validate_training_recipe
from train import main


class TrainingConfigTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "recipe.yaml"
        self.output = self.root / "run"
        self.config = {
            "model": {"in_channels": 1, "action_dim": 2, "num_frames": 4, "spatial_size": 4,
                      "hidden_dim": 16, "depth": 1, "num_heads": 2},
            "data": {"synthetic_samples": 4},
            "train": {"output_dir": str(self.output), "batch_size": 2, "max_steps": 1, "lr": 0.001,
                      "val_batches": 1},
        }

    def reject(self, section, key, value):
        config = {**self.config, section: {**self.config.get(section, {}), key: value}}
        self.path.write_text(yaml.safe_dump(config))
        with patch("train.setup_runtime") as setup, self.assertRaisesRegex(ValueError, rf"{section}\.{key}"):
            main(["--config", str(self.path)])
        setup.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_unknown_settings_fail_before_starting_training(self):
        for section, key in (
            ("train", "temporal_delta_weigth"), ("model", "action_dropuot"), ("data", "loader_seeed"),
            ("benchmark", "samplig_steps"), ("distillation", "teacher_chekpoint"), ("pusht", "strdie"),
        ):
            with self.subTest(section=section):
                self.reject(section, key, 1)
        self.reject("train", "workbench", {"enabled": False, "noise_level": [0.5]})
        with self.assertRaisesRegex(ValueError, "distilation"):
            validate_training_recipe({**self.config, "distilation": {}})

    def test_no_implicit_bool_or_dimension_coercion(self):
        for section, key, value in (
            ("model", "grad_checkpoint", "false"), ("model", "action_dropout", False),
            ("model", "depth", 1.5), ("model", "num_heads", 0), ("model", "mlp_ratio", float("nan")),
            ("train", "prefer_fp16", "false"), ("train", "batch_size", True),
            ("train", "max_steps", 1.5), ("train", "lr", "0.0003"), ("train", "weight_decay", -1),
            ("data", "num_workers", -1), ("benchmark", "enabled", "false"),
            ("distillation", "init_from_teacher", 1),
        ):
            with self.subTest(section=section, key=key, value=value):
                self.reject(section, key, value)

    def test_context_noise_and_sampling_probabilities_are_bounded(self):
        for key in ("df_ctx_aug_prob", "df_max_ctx_noise", "df_sampler_match_prob"):
            for value in (-0.2, 2, True, "0.5", float("inf"), float("nan")):
                with self.subTest(key=key, value=value):
                    self.reject("train", key, value)
            for endpoint in (0, 1):
                self.config["train"][key] = endpoint
                validate_training_recipe(self.config)

    def test_duplicate_keys_and_non_mapping_recipes_are_rejected(self):
        for contents in ("", "[]", "train: {}\ntrain: {}", "train: {lr: 0.1, lr: 0.2}", "train: {42: 1}"):
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                load_recipe_yaml(contents)

    def test_shipped_training_recipes_and_learning_rates(self):
        for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"):
            if path.name == "local_video.yaml":
                continue  # The two-stage launcher derives its own DiT recipe.
            with self.subTest(preset=path.name):
                cfg = load_recipe_yaml(path.read_bytes())
                validate_training_recipe(cfg)
                self.assertIsInstance(cfg["train"]["lr"], float)
                self.assertEqual(comparable_training_options(yaml.safe_load(path.read_bytes())["train"]), cfg["train"])

    def test_checkpoint_contains_applied_overrides_and_normalized_lr(self):
        self.config["train"]["lr"] = "3e-4"  # Older PyYAML-generated presets.
        self.config["model"]["grad_checkpoint"] = False
        self.path.write_text(yaml.safe_dump(self.config))
        cpu = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "none", 0, 0, 1)
        destination = self.root / "override"
        with patch("train.setup_runtime", return_value=cpu), torch.random.fork_rng(devices=[]), redirect_stdout(StringIO()):
            main(["--config", str(self.path), "--output-dir", str(destination)])
        state = torch.load(destination / "ckpt_000001.pt", map_location="cpu", weights_only=True)
        self.assertEqual(state["config"]["train"]["lr"], state["optimizer"]["param_groups"][0]["initial_lr"])
        self.assertEqual(state["config"]["train"]["output_dir"], str(destination))
        self.assertIs(state["config"]["model"]["grad_checkpoint"], False)
        self.assertFalse(self.output.exists())

    def test_archived_model_metadata_remains_readable(self):
        model = self.config["model"]
        self.assertEqual(DiTConfig.from_mapping({**model, "retired_flag": True}), DiTConfig(**model))
