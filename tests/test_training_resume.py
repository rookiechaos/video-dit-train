from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import yaml

from src.logger import MetricLogger
from src.runtime import NoOpScaler, RuntimeContext
from train import main


def _cpu_runtime() -> RuntimeContext:
    return RuntimeContext(
        device=torch.device("cpu"), device_type="cpu", dtype=torch.float32, scaler=NoOpScaler(),
        is_dist=False, dist_strategy="none", rank=0, local_rank=0, world_size=1,
    )


def _tiny_config(output_dir: Path) -> dict:
    return {
        "model": {
            "in_channels": 1, "action_dim": 2, "spatial_size": 4, "patch_size": 2, "num_frames": 4,
            "hidden_dim": 16, "depth": 1, "num_heads": 2,
        },
        "data": {"synthetic_samples": 4},
        "train": {
            "batch_size": 2, "max_steps": 1, "warmup_steps": 0, "val_batches": 1, "lr": 0.001,
            "output_dir": str(output_dir),
        },
        "benchmark": {
            "enabled": True, "num_samples": 2, "context_frames": 2, "prediction_frames": 2, "sampling_steps": 1,
        },
    }


class TrainingResumeTest(TestCase):
    def test_resuming_retires_future_metrics_and_a_partial_tail(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text('{"step": 1}\n{"step": 2}\n{"step": 3}\n{"step":', encoding="utf-8")
            logger = MetricLogger(path.parent, _cpu_runtime(), resume_step=1)
            try:
                logger.log(2, {"train_loss": 0.5})
            finally:
                logger.close()
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records, [{"step": 1}, {"step": 2, "train_loss": 0.5}])

    def test_in_place_resume_leaves_only_the_active_checkpoints_at_top_level(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run"
            config = _tiny_config(output)
            config["train"].update(max_steps=3, save_every=1, log_every=1)
            config["benchmark"]["every"] = 1
            recipe = root / "train.yaml"
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(["--config", str(recipe)])
                former_weights = (output / "ckpt_000003.pt").read_bytes()
                former_report = (output / "ckpt_000003.benchmark.json").read_bytes()
                config["train"]["max_steps"] = 2
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                main(["--config", str(recipe), "--resume", str(output / "ckpt_000001.pt")])
            self.assertEqual(sorted(path.name for path in output.glob("ckpt_*.pt")), ["ckpt_000001.pt", "ckpt_000002.pt"])
            archived, = (output / "archived_checkpoints").rglob("ckpt_000003.pt")
            self.assertEqual(archived.read_bytes(), former_weights)
            self.assertEqual(archived.with_suffix(".benchmark.json").read_bytes(), former_report)
            current_best = json.loads((output / "best_benchmark.json").read_text(encoding="utf-8"))
            self.assertLessEqual(current_best["step"], 2)

    def test_new_and_forked_training_leave_existing_run_artifacts_intact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run"
            output.mkdir()
            config = _tiny_config(output)
            recipe = output / "config.yaml"
            manifest = output / "run_manifest.json"
            manifest.write_text('{"schema_version": 1}\n', encoding="utf-8")
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            arguments = ["--config", str(recipe)]
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(arguments)
                original = {path.name: path.read_bytes() for path in output.iterdir()}
                fork_source = root / "fork_source.pt"
                fork_source.write_bytes(original["ckpt_000001.pt"])
                for extra in ([], ["--init-from", str(fork_source)], ["--resume", str(fork_source)]):
                    with self.subTest(extra=extra):
                        with self.assertRaisesRegex(ValueError, "Choose a fresh train.output_dir"):
                            main(arguments + extra)
                        self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, original)

    def test_new_log_writer_cannot_append_to_another_run(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            writer = MetricLogger(output, _cpu_runtime(), new_run=True)
            try:
                with self.assertRaises(FileExistsError):
                    MetricLogger(output, _cpu_runtime(), new_run=True)
            finally:
                writer.close()

    def test_counterfactual_forward_tokens_are_separate_from_data_throughput(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "run"
            config = _tiny_config(output)
            config["train"].update(grad_accum=2, counterfactual_pair_prob=1.0)
            config["benchmark"]["enabled"] = False
            recipe = root / "train.yaml"
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(["--config", str(recipe)])
            metrics = json.loads((output / "metrics.jsonl").read_text(encoding="utf-8"))

        self.assertEqual(metrics["data_tokens"], 64)
        self.assertEqual(metrics["counterfactual_forward_tokens"], 128)
        self.assertEqual(metrics["student_training_forward_tokens"], 192)
        self.assertEqual(metrics["tokens_per_sec"], metrics["data_tokens_per_sec"])

    def test_sparse_resume_selects_within_the_new_tile_budget(self):
        self._assert_best_is_reset({"spatial_attention": "vsa", "vsa_tile_size": 1}, {"vsa_top_k": 1})

    def test_quantization_change_starts_new_best_selection(self):
        self._assert_best_is_reset({}, {"quantization": "w8a8"})

    def test_legacy_three_block_protocol_upgrade_retains_comparable_best(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output_alias = root / "alias"
            output_alias.symlink_to(root, target_is_directory=True)
            output = root / "original"
            config = _tiny_config(output)
            config["model"]["num_frames"] = 8
            config["benchmark"].update(three_block_rollout=True, every=1)
            recipe = root / "train.yaml"
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(["--config", str(recipe)])
                checkpoint = output / "ckpt_000001.pt"
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                state["benchmark"]["protocol"]["version"] = 3
                state["benchmark"]["best"]["value"] = 0.0
                torch.save(state, checkpoint)

                config["train"].update(max_steps=2, output_dir=str(output_alias / "resumed"))
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                main(["--config", str(recipe), "--resume", str(checkpoint)])
            resumed = torch.load(root / "resumed" / "ckpt_000002.pt", map_location="cpu", weights_only=True)
            self.assertEqual(resumed["benchmark"]["protocol"]["version"], 4)
            self.assertEqual(resumed["benchmark"]["best"]["checkpoint"], "../original/ckpt_000001.pt")

    def _assert_best_is_reset(self, original_options: dict, resumed_options: dict):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            recipe = root / "train.yaml"
            config = _tiny_config(root / "original")
            config["model"].update(original_options)
            recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch("train.setup_runtime", return_value=_cpu_runtime()), redirect_stdout(StringIO()):
                main(["--config", str(recipe)])
                checkpoint = root / "original" / "ckpt_000001.pt"
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                state["benchmark"]["best"]["value"] = 0.0
                torch.save(state, checkpoint)

                config["model"].update(resumed_options)
                config["train"].update(max_steps=2, output_dir=str(root / "resumed"))
                recipe.write_text(yaml.safe_dump(config), encoding="utf-8")
                main(["--config", str(recipe), "--resume", str(checkpoint)])
            best = json.loads((root / "resumed" / "best_benchmark.json").read_text(encoding="utf-8"))

        self.assertEqual(best["checkpoint"], "ckpt_000002.pt")
        self.assertGreater(best["value"], 0.0)
