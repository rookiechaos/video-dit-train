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

    def test_sparse_resume_selects_within_the_new_tile_budget(self):
        self._assert_best_is_reset({"spatial_attention": "vsa", "vsa_tile_size": 1}, {"vsa_top_k": 1})

    def test_quantization_change_starts_new_best_selection(self):
        self._assert_best_is_reset({}, {"quantization": "w8a8"})

    def _assert_best_is_reset(self, original_options: dict, resumed_options: dict):
        config = {
            "model": {
                "in_channels": 1, "action_dim": 2, "spatial_size": 4, "patch_size": 2, "num_frames": 4,
                "hidden_dim": 16, "depth": 1, "num_heads": 2, **original_options,
            },
            "data": {"synthetic_samples": 4},
            "train": {
                "batch_size": 2, "max_steps": 1, "warmup_steps": 0, "val_batches": 1, "lr": 0.001,
            },
            "benchmark": {
                "enabled": True, "num_samples": 2, "context_frames": 2, "prediction_frames": 2, "sampling_steps": 1,
            },
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            recipe = root / "train.yaml"
            config["train"]["output_dir"] = str(root / "original")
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
