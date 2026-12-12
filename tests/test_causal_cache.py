from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.causal_fixtures import _inference_fixtures
from src.research.causal_cache import _causal_anchors, calibrate_motion, forecast_stream
from src.research.common import load_model, load_tensors


class CausalCacheTest(unittest.TestCase):
    def test_anchor_budget_matches_online_decisions(self):
        history = torch.ones(3, 2)
        scores = torch.tensor([[0, 2, 0, 4, 5], [2, 2, 0, 4, 5], [1, 1, 1, 1, 1]], dtype=torch.float32)
        for count in range(1, scores.shape[1] + 1):
            expected = []
            for prior, row in zip(history.tolist(), scores.tolist(), strict=True):
                anchors = []
                for index, score in enumerate(row):
                    remaining = count - len(anchors)
                    if remaining and (score > sum(prior) / len(prior) or remaining == len(row) - index):
                        anchors.append(index)
                    prior.append(score)
                expected.append(anchors)
            self.assertEqual(_causal_anchors(scores, history, count).tolist(), expected)

    def test_sparse_forecast_is_causal_within_and_across_blocks(self):
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            root = Path(directory)
            _inference_fixtures(root, seed=42)
            model = load_model(root / "checkpoint.pt")
            data = load_tensors(root / "forecast.pt")
            context, actions, noise = data["context"], data["actions"], data["noise"]
            calibration = calibrate_motion(model, context, actions, noise, probes=2, validation_samples=2)

        for frames in (2, 3, 4):
            options = dict(budget=3, block_size=frames, steps=4, anchor_fraction=0.5, appearance_refresh=4)
            baseline, report = forecast_stream(model, context, actions, noise, calibration, **options)
            self.assertEqual(report["anchor_policy"], "prefix_mean")
            # Both CFG branches run 8 heads once, then 4 motion heads on half of each block (rounded up).
            sites = 2 * context.shape[0] * model.pos_spatial.shape[2]
            reused = slots = 0
            for block in noise.split(frames, dim=2):
                length = block.shape[2]
                computed = 8 * length + 3 * 4 * ((length + 1) // 2)
                reused += 4 * 8 * length - computed
                slots += computed * (3 + length)
            self.assertEqual(report["reused_temporal_queries"], sites * reused)
            self.assertEqual(report["denoise_temporal_query_key_slots"], sites * slots)

            for index in range(1, noise.shape[2]):
                for change in ("action", "noise"):
                    with self.subTest(block_size=frames, index=index, change=change):
                        changed_actions, changed_noise = actions.clone(), noise.clone()
                        if change == "action":
                            changed_actions[:, context.shape[2] + index] = -1
                        else:
                            changed_noise[:, :, index].neg_()
                        actual, _ = forecast_stream(model, context, changed_actions, changed_noise, calibration, **options)
                        torch.testing.assert_close(actual[:, :, :index], baseline[:, :, :index], rtol=0, atol=0)
                        self.assertGreater((actual[:, :, index] - baseline[:, :, index]).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
