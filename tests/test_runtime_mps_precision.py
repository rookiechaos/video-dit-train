import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from src.runtime import setup_runtime


class MPSPrecisionTest(unittest.TestCase):
    def setUp(self):
        environment = self.enterContext(patch.dict(os.environ))
        environment.pop("RANK", None)
        self.enterContext(patch("src.runtime._seed_process"))
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.enterContext(patch("torch.backends.mps.is_available", return_value=True))
        self.autocast = self.enterContext(patch("torch.amp.autocast", return_value=nullcontext()))
        self.synchronize = self.enterContext(patch("torch.mps.synchronize"))
        self.matrix = MagicMock()
        self.create_probe = self.enterContext(patch("torch.ones", return_value=self.matrix))

    def test_native_autocast_retains_bfloat16(self):
        self.matrix.__matmul__.return_value = SimpleNamespace(dtype=torch.bfloat16)

        runtime = setup_runtime()

        self.assertEqual(runtime.device, torch.device("mps"))
        self.assertEqual(runtime.dtype, torch.bfloat16)
        self.autocast.assert_called_once_with(device_type="mps", dtype=torch.bfloat16)
        self.create_probe.assert_called_once_with((1, 1), dtype=torch.float32, device=runtime.device)
        self.synchronize.assert_called_once_with()

    def test_silently_disabled_autocast_fails_before_training(self):
        self.matrix.__matmul__.return_value = SimpleNamespace(dtype=torch.float32)

        with self.assertRaisesRegex(RuntimeError, "MPS requires working bfloat16 autocast"):
            setup_runtime()

        self.synchronize.assert_not_called()

    def test_unsupported_autocast_gives_compatible_versions(self):
        self.autocast.side_effect = RuntimeError("Unsupported autocast device")

        with self.assertRaisesRegex(RuntimeError, r"PyTorch 2\.6 or newer on macOS 14 or newer"):
            setup_runtime()

        self.create_probe.assert_not_called()

    def test_cpu_runtime_does_not_probe_mps_precision(self):
        with patch("torch.backends.mps.is_available", return_value=False):
            runtime = setup_runtime()

        self.assertEqual(runtime.device, torch.device("cpu"))
        self.assertEqual(runtime.dtype, torch.float32)
        self.autocast.assert_not_called()
