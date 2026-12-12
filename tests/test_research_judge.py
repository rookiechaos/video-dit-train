from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from src.research.deconfound_judge import frame_style_features, style_stress_test


class ResearchJudgeTest(TestCase):
    def test_rgb_statistics_are_invariant_to_pixel_encoding(self):
        frames = np.zeros((2, 2, 2, 3), dtype=np.uint8)
        frames[1, ..., 0] = 255
        features = frame_style_features(frames, fps=24)
        self.assertEqual(features, frame_style_features(frames / 255, fps=24))
        self.assertEqual(features["saturation"], 0.5)
        self.assertEqual(features["sharpness"], 0.0)
        self.assertAlmostEqual(features["frame_difference"], 0.2126)

    @skipUnless(find_spec("sklearn"), "DeconfoundJudge requires scikit-learn.")
    def test_paired_cross_fit_recovers_quality_after_style_reverses_raw_ranking(self):
        qualities = {"a": 0.8, "b": 0.5}
        original, shifted = [], []
        for index, style in enumerate(np.linspace(-2, 2, 12)):
            for model, shift in (("a", -0.5), ("b", 0.5)):
                for rows, variant, feature in ((original, "base", style), (shifted, "new", style + shift)):
                    rows.append({
                        "model": model, "group_id": f"prompt-{index}", "variant": variant,
                        "features": {"style": feature}, "score": qualities[model] + feature,
                    })
        report = style_stress_test(original + shifted[::-1], "base", folds=3, ridge=1e-8, human_scores=qualities)
        stress = report["variants"]["new"]
        self.assertAlmostEqual(stress["jcsi_mean_absolute_score_shift"], 0.5)
        self.assertEqual(stress["rank_flips"]["raw_mean"]["rate"], 1.0)
        self.assertEqual(stress["rank_flips"]["aipw_mean"]["rate"], 0.0)
        fit = stress["calibration"]
        self.assertEqual(fit["groups"], 12)
        self.assertEqual(fit["aipw_reference"], "paired_baseline")
        self.assertAlmostEqual(fit["human_agreement"]["aipw_mean_kendall_tau_b"], 1.0)
        for model, quality in qualities.items():
            self.assertAlmostEqual(fit["models"][model]["aipw_mean"], quality, places=6)
        with self.assertRaisesRegex(ValueError, "same group_id and model"):
            style_stress_test(original + shifted[1:], "base", folds=3)
