import unittest

from src.compression_schedule import CompressionState, apply_compression, build_compression_schedule
from src.model import CausalVideoDiT, DiTConfig
from src.quantization import QuantizedLinear
from src.vsa import SpatialVSA


class CompressionScheduleTest(unittest.TestCase):
    def setUp(self):
        self.cfg = DiTConfig(
            in_channels=1, spatial_size=4, patch_size=1, num_frames=4,
            hidden_dim=8, depth=1, num_heads=2, action_dim=2,
            quantization="w8a8", spatial_attention="vsa", vsa_tile_size=2, vsa_top_k=2,
        )
        self.train = {
            "qat_start_step": 4,
            "vsa_top_k_schedule": [{"step": 1, "top_k": None}, {"step": 3, "top_k": 3}, {"step": 6, "top_k": 2}],
        }

    def assert_active(self, model, state):
        quantization = {module.mode for module in model.modules() if isinstance(module, QuantizedLinear)}
        top_k = {module.top_k for module in model.modules() if isinstance(module, SpatialVSA)}
        self.assertEqual(quantization, {state.quantization})
        self.assertEqual(top_k, {state.vsa_top_k})

    def test_target_benchmark_restores_compression_after_error(self):
        model = CausalVideoDiT(self.cfg)
        ema = CausalVideoDiT(self.cfg)
        initial = tuple(model.parameters())
        schedule = build_compression_schedule(self.train, self.cfg)
        self.assertEqual(schedule.at(1), CompressionState("none", 4))
        self.assertEqual(schedule.at(3), CompressionState("none", 3))
        self.assertEqual(schedule.at(4), CompressionState("w8a8", 3))
        self.assertEqual(schedule.at(6), schedule.target)
        for current in (model, ema):
            apply_compression(current, schedule.at(3))
            self.assert_active(current, schedule.at(3))
        with self.assertRaisesRegex(RuntimeError, "benchmark stopped"):
            with schedule.benchmark(3, model, ema, None):
                for current in (model, ema):
                    self.assert_active(current, schedule.target)
                raise RuntimeError("benchmark stopped")
        for current in (model, ema):
            self.assert_active(current, schedule.at(3))
        self.assertEqual(tuple(map(id, model.parameters())), tuple(map(id, initial)))
        self.assertEqual(model.cfg.quantization, "w8a8")
        self.assertEqual(model.cfg.vsa_top_k, 2)

    def test_invalid_stage_settings(self):
        for settings in (
            {"qat_start_step": True},
            {"vsa_top_k_schedule": None},
            {"vsa_top_k_schedule": [{"step": 2, "top_k": 2}]},
            {"vsa_top_k_schedule": [{"step": 1, "top_k": 5}]},
            {"vsa_top_k_schedule": [{"step": 1, "top_k": None}]},
            {"vsa_top_k_schedule": [{"step": 1, "top_k": None}, {"step": 1, "top_k": 2}]},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                build_compression_schedule(settings, self.cfg)
        with self.assertRaisesRegex(ValueError, "requires model.quantization"):
            build_compression_schedule({"qat_start_step": 2}, DiTConfig())
        with self.assertRaisesRegex(ValueError, "requires model.spatial_attention"):
            build_compression_schedule({"vsa_top_k_schedule": [{"step": 1, "top_k": 2}]}, DiTConfig())


if __name__ == "__main__":
    unittest.main()
