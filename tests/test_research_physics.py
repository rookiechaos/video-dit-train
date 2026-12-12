from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.paired_physics import main
from src.research.paired_physics import (
    BRANCHES, baseline_predictions, generate_manifest, normalized_dtw, score_cf_world, score_chronos,
)


class ResearchPhysicsTest(TestCase):
    def test_world_tracks_separate_treatment_effect_from_distractor_drift(self):
        manifest = generate_manifest("cf-world", cases_per_scenario=1, frames=5)
        oracle = baseline_predictions(manifest, "oracle")
        self.assertAlmostEqual(score_cf_world(manifest, oracle)["metrics"]["ccws"], 1.0)
        static = baseline_predictions(manifest, "static")
        self.assertEqual(score_cf_world(manifest, static)["metrics"]["ccws"], 0.0)
        branches = oracle["cases"][0]["branches"]
        branches["factual"]["distractor"] = [[0, 0]]
        branches["counterfactual"]["distractor"] = [[3, 4], [3, 4]]
        row = score_cf_world(manifest, oracle)["cases"][0]
        self.assertAlmostEqual(row["sensitivity"], 1.0)
        self.assertAlmostEqual(row["ccws"], math.exp(-5))
        self.assertEqual(normalized_dtw([[1], [2]], [[1], [1], [2]]), 0.0)

    def test_cli_rejects_manifest_substitution_even_when_ids_and_seeds_match(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source, predictions, report = (root / name for name in ("cases.json", "tracks.json", "scores.json"))
        manifest = generate_manifest("cf-world", cases_per_scenario=1, frames=3)
        source.write_text(json.dumps(manifest), encoding="utf-8")
        with patch.object(sys, "argv", [
            "paired_physics.py", "baseline", "--manifest", str(source), "--method", "oracle", "--output", str(predictions),
        ]), redirect_stdout(StringIO()):
            main()
        manifest["cases"][0]["branches"]["factual"]["target"][-1][0] += 0.1
        source.write_text(json.dumps(manifest), encoding="utf-8")
        error = StringIO()
        with patch.object(sys, "argv", [
            "paired_physics.py", "score", "--manifest", str(source), "--predictions", str(predictions), "--output", str(report),
        ]), redirect_stderr(error), redirect_stdout(StringIO()), self.assertRaises(SystemExit):
            main()
        self.assertIn("manifest_sha256", error.getvalue())
        self.assertFalse(report.exists())

    def test_camera_failures_affect_joint_but_not_conditional_integration(self):
        manifest = generate_manifest("chronos", cases_per_scenario=1)
        predictions = baseline_predictions(manifest, "oracle")
        # One failed middle lag invalidates two adjacent comparisons, never the other groups.
        predictions["cases"][1]["branches"]["factual"].update(returned=False, return_state=None)
        predictions["cases"].reverse()
        scores = score_chronos(manifest, predictions)["metrics"]
        self.assertEqual(scores["lag_comparisons"], 8)
        self.assertEqual(scores["camera_successful_lag_comparisons"], 6)
        self.assertEqual(scores["joint_camera_integration_success_rate"], 0.75)
        self.assertEqual(scores["time_lagged_integration_accuracy_given_camera_success"], 1.0)
        self.assertEqual(scores["amnesia_eligible_cases"], 10)
        self.assertEqual(scores["freeze_eligible_cases"], 10)

    def test_static_return_misses_a_change_exactly_at_the_eligibility_threshold(self):
        manifest = generate_manifest("chronos", cases_per_scenario=1, lags=(1, 2))
        manifest["cases"] = manifest["cases"][:2]
        for index, case in enumerate(manifest["cases"]):
            for name in BRANCHES:
                state = 0.25 * index if name == "counterfactual" else 0.0
                case["branches"][name].update(departure_state=0.0, return_state=state)
        metrics = score_chronos(manifest, baseline_predictions(manifest, "static"), epsilon=0.25)["metrics"]
        self.assertEqual(metrics["amnesia_eligible_cases"], 1)
        self.assertEqual(metrics["static_kv_freeze_rate_given_camera_success"], 1.0)
        self.assertEqual(metrics["joint_camera_integration_success_rate"], 0.0)

    def test_chronos_requires_matched_inputs_across_lags(self):
        original = generate_manifest("chronos", cases_per_scenario=1)
        for field in ("noise_seed", "scenario", "departure_state", "treatment"):
            manifest = deepcopy(original)
            case = manifest["cases"][1]
            if field == "departure_state":
                for branch in case["branches"].values():
                    branch[field] += 0.5
            elif field == "treatment":
                case[field] = {**case[field], "variable": "another intervention"}
            else:
                case[field] = manifest["cases"][-1][field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "lag group"):
                score_chronos(manifest, baseline_predictions(manifest, "oracle"))
