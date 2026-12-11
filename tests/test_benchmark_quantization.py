from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.eval_benchmark import main
from src.benchmark import build_quality_benchmark
from src.data import build_benchmark_dataset
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext


class BenchmarkQuantizationTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.checkpoint = self.directory / "checkpoint.pt"
        self.model_cfg = DiTConfig(
            in_channels=2, spatial_size=4, patch_size=2, num_frames=4,
            hidden_dim=32, depth=1, num_heads=4, action_dim=2,
        )
        self.options = {
            "enabled": True, "num_samples": 2, "context_frames": 2,
            "prediction_frames": 2, "sampling_steps": 2,
        }
        dataset = build_benchmark_dataset({"data": {}}, self.model_cfg, "val", 0, 2)
        self.protocol = build_quality_benchmark(self.options, dataset, self.model_cfg, 2).protocol
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(17)
            model = CausalVideoDiT(self.model_cfg)
            model.blocks[0].adaLN[-1].weight.normal_(std=0.1)
            model.final_adaLN[-1].weight.normal_(std=0.1)
            model.unpatch.weight.normal_(std=0.1)
        self.weights = model.state_dict()
        runtime = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "ddp", 0, 0, 1)
        mock_runtime = patch("scripts.eval_benchmark.setup_runtime", return_value=runtime)
        mock_runtime.start()
        self.addCleanup(mock_runtime.stop)

    def save_checkpoint(self, quantization=None):
        model_options = asdict(self.model_cfg)
        if quantization is None:
            model_options.pop("quantization", None)
        else:
            model_options["quantization"] = quantization
        config = {"model": model_options, "data": {}, "train": {"batch_size": 2}, "benchmark": self.options}
        torch.save({"model": self.weights, "config": config, "step": 1,
                    "benchmark": {"protocol": self.protocol}}, self.checkpoint)

    def evaluate(self, *arguments):
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(StringIO()):
            main(("--checkpoint", str(self.checkpoint), *arguments))
        return json.loads(output.getvalue())

    def test_paired_modes_preserve_checkpoint_and_case_protocol(self):
        self.save_checkpoint()
        before = self.checkpoint.read_bytes()
        baseline = self.evaluate("--split", "test")
        self.assertNotIn("quantization", baseline["runtime"])
        reference = self.directory / "test.json"
        reference.write_text(json.dumps(baseline))
        for mode in ("w8a8", "w4a16"):
            with self.subTest(mode=mode):
                comparison = self.evaluate("--split", "test", "--protocol-from", str(reference), "--quantization", mode)
                self.assertEqual(comparison["protocol"], baseline["protocol"])
                self.assertEqual(comparison["runtime"]["quantization"], mode)
                self.assertEqual(comparison["weights"], baseline["weights"])
                self.assertNotEqual(comparison["metrics"], baseline["metrics"])
        self.assertEqual(self.checkpoint.read_bytes(), before)

    def test_check_replays_configured_mode_and_rejects_override(self):
        self.save_checkpoint("w8a8")
        saved = self.evaluate()
        self.assertEqual(saved["runtime"]["quantization"], "w8a8")
        unquantized = self.evaluate("--quantization", "none")
        self.assertNotIn("quantization", unquantized["runtime"])
        self.assertEqual(unquantized["protocol"], saved["protocol"])
        report_path = self.checkpoint.with_suffix(".benchmark.json")
        report_path.write_text(json.dumps(saved))
        self.assertEqual(self.evaluate("--check"), saved)
        with self.assertRaises(SystemExit) as error:
            self.evaluate("--check", "--quantization", "w8a8")
        self.assertEqual(error.exception.code, 2)
        report_path.write_text(json.dumps(unquantized))
        with self.assertRaises(SystemExit) as error:
            self.evaluate("--check")
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
