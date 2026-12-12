import unittest

import torch

from src.benchmark import _case_noise, _frame_mse, benchmark_primary_metric, benchmark_required_horizon, build_quality_benchmark
from src.data import build_benchmark_dataset
from src.dmd_rollout import generate_dmd_rollout
from src.model import CausalVideoDiT, DiTConfig
from src.runtime import NoOpScaler, RuntimeContext
from src.sampling import forecast_cached_block, rollout_cached_blocks


class TwoBlockBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.model_cfg = DiTConfig(
            in_channels=2, spatial_size=4, patch_size=2, num_frames=12,
            hidden_dim=32, depth=2, num_heads=4, action_dim=2,
        )
        self.options = {
            "enabled": True, "num_samples": 2, "context_frames": 4,
            "prediction_frames": 4, "sampling_steps": 4, "rollout_horizon": 13,
        }
        self.rt = RuntimeContext(torch.device("cpu"), "cpu", torch.float32, NoOpScaler(), False, "ddp", 0, 0, 1)

    def build(self, options, *, protocol=None):
        dataset = build_benchmark_dataset(
            {"data": {}}, self.model_cfg, "val",
            benchmark_required_horizon(protocol if protocol is not None else options), options["context_frames"],
        )
        return build_quality_benchmark(options, dataset, self.model_cfg, 2, protocol=protocol)

    def make_model(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(17)
            model = CausalVideoDiT(self.model_cfg).eval()
            for block in model.blocks:
                block.adaLN[-1].weight.normal_(std=0.1)
                block.adaLN[-1].bias.normal_(std=0.1)
            model.final_adaLN[-1].weight.normal_(std=0.1)
            model.unpatch.weight.normal_(std=0.1)
        return model

    @torch.no_grad()
    def test_second_block_matches_training_rollout_and_preserves_sliding_metrics(self):
        model = self.make_model()
        benchmark = self.build({**self.options, "two_block_rollout": True})
        result = benchmark.evaluate_cases(model, self.rt)
        legacy = self.build(self.options).evaluate_cases(model, self.rt)
        self.assertEqual(legacy.metrics, {key: result.metrics[key] for key in legacy.metrics})
        self.assertIn("benchmark_rollout_generated_mse_h13", result.metrics)

        clips = [benchmark.dataset[index] for index in benchmark.clip_indices]
        latents = torch.stack([clip["latent"][:, :12] for clip in clips])
        actions = torch.stack([clip["action"][:12] for clip in clips])
        context, target = latents[:, :, :4], latents[:, :, 4:]
        noise = torch.stack([_case_noise(seed, target.shape[1:], 4) for seed in benchmark.noise_seeds])
        generated = generate_dmd_rollout(
            model, context, actions, noise, block_frames=4, sampling_steps=4, dtype=torch.float32,
            gradient_steps=(0, 3),
        )
        true_prefix = model.prefill_history(context, actions[:, :4])
        true_prefix = model.append_history(target[:, :, :4], actions[:, 4:8], true_prefix)
        second_real = forecast_cached_block(model, true_prefix, actions[:, 8:], noise[:, :, 4:], 4, torch.float32)
        expected_generated = _frame_mse(generated, target)
        expected_real = torch.cat((expected_generated[:, :4], _frame_mse(second_real, target[:, :, 4:])), dim=1)
        for name, expected in (("generated", expected_generated), ("real", expected_real)):
            field = f"two_block_{name}_mse"
            actual = torch.tensor([case[f"{field}_by_frame"] for case in result.cases])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            self.assertAlmostEqual(result.metrics[f"benchmark_{field}"], expected.mean().item(), places=6)

    def test_protocol_replay_and_effective_dataset_horizon(self):
        options = {**self.options, "rollout_horizon": 0}
        self.assertEqual(benchmark_required_horizon(options), 0)
        legacy = self.build(options).protocol
        self.assertEqual(legacy["version"], 3)
        enabled = {**options, "two_block_rollout": True}
        self.assertEqual(benchmark_required_horizon(enabled), 8)
        new = self.build(enabled).protocol
        self.assertEqual(new["version"], 3)
        self.assertTrue(new["two_block_rollout"])
        self.assertEqual(self.build(options, protocol=new).protocol, new)
        self.assertEqual(self.build(enabled, protocol=legacy).protocol, legacy)
        self.assertEqual(self.build({**options, "two_block_rollout": False}).protocol, legacy)

    def test_two_blocks_must_fit_model_capacity(self):
        with self.assertRaisesRegex(ValueError, r"2 \* benchmark.prediction_frames"):
            self.build({**self.options, "context_frames": 5, "two_block_rollout": True})

    @torch.no_grad()
    def test_third_block_matches_cached_prefix_and_reuses_second_block(self):
        self.model_cfg.num_frames = 16
        model = self.make_model()
        options = {**self.options, "rollout_horizon": 0, "two_block_rollout": True, "three_block_rollout": True}
        benchmark = self.build(options)
        result = benchmark.evaluate_cases(model, self.rt, measure_time=True)
        self.assertEqual(result.timing["forecast_batches"], 6)
        self.assertEqual(benchmark_primary_metric(benchmark.protocol), "benchmark_three_block_generated_mse")
        self.assertEqual(benchmark_required_horizon(options), 12)
        self.assertEqual(self.build(self.options, protocol=benchmark.protocol).protocol, benchmark.protocol)

        clips = [benchmark.dataset[index] for index in benchmark.clip_indices]
        latents = torch.stack([clip["latent"] for clip in clips])
        actions = torch.stack([clip["action"] for clip in clips])
        context, target = latents[:, :, :4], latents[:, :, 4:]
        noise = torch.stack([_case_noise(seed, target.shape[1:], 4) for seed in benchmark.noise_seeds])
        generated = rollout_cached_blocks(model, context, actions, noise, 4, torch.float32, block_frames=4)
        true_prefix = model.prefill_history(context, actions[:, :4])
        real = [generated[:, :, :4]]
        for stop in (12, 16):
            true_prefix = model.append_history(latents[:, :, stop - 8:stop - 4], actions[:, stop - 8:stop - 4], true_prefix)
            real.append(forecast_cached_block(model, true_prefix, actions[:, stop - 4:stop], noise[:, :, stop - 8:stop - 4], 4, torch.float32))

        for history, predicted in (("generated", generated), ("real", torch.cat(real, dim=2))):
            actual = torch.tensor([case[f"three_block_{history}_mse_by_frame"] for case in result.cases])
            torch.testing.assert_close(actual, _frame_mse(predicted, target), rtol=1e-5, atol=1e-6)
            first_two = torch.tensor([case[f"two_block_{history}_mse_by_frame"] for case in result.cases])
            torch.testing.assert_close(first_two, actual[:, :8], rtol=0, atol=0)

    def test_three_blocks_must_fit_model_capacity(self):
        with self.assertRaisesRegex(ValueError, r"3 \* benchmark.prediction_frames"):
            self.build({**self.options, "three_block_rollout": True})


if __name__ == "__main__":
    unittest.main()
