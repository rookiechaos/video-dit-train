import sys
from threading import Thread
from types import ModuleType
import unittest
from unittest.mock import patch

import torch

from src.runtime import NoOpScaler, RuntimeContext, device_batches


class _ThreadedDeviceLoader:
    """Model the XLA 2.9 CPU prefetch thread's end-of-input behavior."""

    def __init__(self, source, device, *, batches_per_execution):
        self.source = source

    def __iter__(self):
        received = []

        def prefetch():
            try:
                received.extend(self.source)
            except Exception:
                # The pinned XLA producer closes its queue without forwarding input errors.
                pass

        worker = Thread(target=prefetch)
        worker.start()
        worker.join()
        return iter(received)


class _ShortDeviceLoader(_ThreadedDeviceLoader):
    def __iter__(self):
        return iter(list(super().__iter__())[:-1])


class _FailedInput:
    def __init__(self, good_batches):
        self.good_batches = good_batches

    def __len__(self):
        return len(self.good_batches) + 1

    def __iter__(self):
        yield from self.good_batches
        raise ValueError("Cached clip has too few frames")


class XlaInputTest(unittest.TestCase):
    def setUp(self):
        self.rt = RuntimeContext(torch.device("cpu"), "xla", torch.float32, NoOpScaler(), False, "xla", 0, 0, 1)

    def device_loader(self, source, prefetch=_ThreadedDeviceLoader):
        module = ModuleType("torch_xla.distributed.parallel_loader")
        module.MpDeviceLoader = prefetch
        with patch.dict(sys.modules, {module.__name__: module}):
            return device_batches(source, self.rt, batches_per_execution=2)

    def test_loader_errors_reach_the_consumer_at_the_failed_batch(self):
        empty = self.device_loader(_FailedInput([]))
        with self.assertRaisesRegex(ValueError, "Cached clip has too few frames"):
            next(iter(empty))

        partial = iter(self.device_loader(_FailedInput(["good"])))
        self.assertEqual(next(partial), "good")
        with self.assertRaisesRegex(ValueError, "Cached clip has too few frames"):
            next(partial)

    def test_successive_epochs_keep_length_and_order(self):
        batches = self.device_loader(["a", "b"])
        self.assertEqual(len(batches), 2)
        self.assertEqual(list(batches), ["a", "b"])
        self.assertEqual(list(batches), ["a", "b"])

    def test_short_prefetch_fails_instead_of_repeating_an_epoch(self):
        batches = iter(self.device_loader(["a", "b"], _ShortDeviceLoader))
        self.assertEqual(next(batches), "a")
        with self.assertRaisesRegex(RuntimeError, "returned 1 batches in an epoch with 2 expected"):
            next(batches)


if __name__ == "__main__":
    unittest.main()
