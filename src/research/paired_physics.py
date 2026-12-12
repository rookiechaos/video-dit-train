"""Analytic paired-trajectory suites and evaluation for external trackers."""

from collections import defaultdict
from copy import deepcopy
import math

import numpy as np


BRANCHES = ("factual", "counterfactual")
SUITES = ("cf-world", "chronos")
WORLD_SCENARIOS = ("gravity", "incline_friction", "support", "buoyancy", "shadow_projection", "collision")
CHRONOS_SCENARIOS = ("accumulation", "tunnel", "delayed_response", "dissipation")


def _track(value, label: str) -> np.ndarray:
    track = np.asarray(value, dtype=np.float64)
    if track.ndim != 2 or not all(track.shape) or not np.isfinite(track).all():
        raise ValueError(f"{label} must be a nonempty finite [frames, features] track.")
    return track


def _number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number.")
    return float(value)


def normalized_dtw(first: np.ndarray, second: np.ndarray) -> float:
    """Euclidean dynamic time warping cost per frame of the longer track."""
    first = _track(first, "First DTW track")
    second = _track(second, "Second DTW track")
    if first.shape[1] != second.shape[1]:
        raise ValueError("DTW tracks must have matching feature dimensions.")
    if np.array_equal(first, second):
        return 0.0
    previous = np.full(len(second) + 1, np.inf)
    previous[0] = 0.0
    current = np.full_like(previous, np.inf)
    for frame in first:
        costs = np.linalg.norm(second - frame, axis=1)
        for j, cost in enumerate(costs, start=1):
            current[j] = cost + min(previous[j], previous[j - 1], current[j - 1])
        previous, current = current, previous
        current[0] = np.inf
    return float(previous[-1] / max(len(first), len(second)))


def _world_tracks(scenario: str, t: np.ndarray, rng: np.random.Generator) -> tuple[str, tuple, list[np.ndarray]]:
    speed = rng.uniform(0.4, 0.65)
    height = rng.uniform(0.7, 0.9)
    event = rng.uniform(0.2, 0.4)
    after = np.maximum(t - event, 0.0)
    zero = np.zeros_like(t)
    if scenario == "gravity":
        variable, levels = "gravity", (0.65, 1.1)
        tracks = [(speed * t, height + 0.05 * t - 0.5 * g * t**2) for g in levels]
    elif scenario == "incline_friction":
        variable, levels = "friction", (0.1, 0.4)
        theta = math.pi / 6
        distance = [0.5 * (math.sin(theta) - mu * math.cos(theta)) * t**2 for mu in levels]
        tracks = [(s * math.cos(theta), height - s * math.sin(theta)) for s in distance]
    elif scenario == "support":
        variable, levels = "support_present", (True, False)
        tracks = [(zero, height - 0.5 * after**2 * (not support)) for support in levels]
    elif scenario == "buoyancy":
        variable, levels = "fluid_density", (0.8, 1.2)
        # Linear drag and constant buoyant force with unit response time.
        response = t + np.expm1(-t)
        tracks = [(zero, height + (density - 1.0) * response) for density in levels]
    elif scenario == "shadow_projection":
        variable, levels = "light_incidence_radians", (0.12, 0.45)
        tracks = [(speed * t + height * np.tan(angle) * (t >= event), zero) for angle in levels]
    else:
        variable, levels = "coefficient_of_restitution", (0.3, 0.9)
        # Closed-form velocity of the struck body for equal masses.
        tracks = [(0.5 * (1 + restitution) * speed * after, zero) for restitution in levels]
    return variable, levels, [np.stack(track, axis=1) for track in tracks]


def _world_case(index: int, scenario: str, seed: int, frames: int) -> dict:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, frames)
    variable, levels, targets = _world_tracks(scenario, t, rng)
    phase = rng.uniform(0, 2 * np.pi)
    distractor = np.stack((0.8 + 0.05 * np.cos(2 * np.pi * t + phase), 0.4 + 0.05 * np.sin(2 * np.pi * t + phase)), axis=1)
    background = np.broadcast_to([0.75, -0.5], distractor.shape)
    return {
        "case_id": f"{scenario}-{index:04d}", "scenario": scenario, "noise_seed": seed,
        "treatment": {"variable": variable, **dict(zip(BRANCHES, levels, strict=True))},
        "times_seconds": t.tolist(),
        "branches": {
            name: {"target": target.tolist(), "distractor": distractor.tolist(), "background": background.tolist()}
            for name, target in zip(BRANCHES, targets, strict=True)
        },
    }


def _return_state(scenario: str, initial: float, scale: float, delay: float, lag: float, intervention: bool) -> float:
    if scenario == "accumulation":
        return initial + (scale * lag if intervention else 0.0)
    if scenario == "tunnel":
        return initial + scale * lag * (1.0 if intervention else 0.35)
    if scenario == "delayed_response":
        return initial + (scale * max(lag - delay, 0.0) if intervention else 0.0)
    return initial * math.exp(-scale * lag * (1.0 if intervention else 0.35))


def _chronos_cases(index: int, scenario: str, seed: int, lags: tuple[float, ...]) -> list[dict]:
    rng = np.random.default_rng(seed)
    initial = float(rng.uniform(0.4, 0.6))
    scale = float(rng.uniform(0.022, 0.034))
    delay = float(rng.uniform(5.0, 7.0))
    group = f"{scenario}-{index:04d}"
    return [
        {
            "case_id": f"{group}-lag-{lag!r}", "group_id": group, "scenario": scenario, "noise_seed": seed,
            "lag_seconds": lag, "phase_times_seconds": {"departure": 1.0, "return": 1.0 + lag},
            "treatment": {"variable": "intervention", "factual": False, "counterfactual": True},
            "branches": {
                name: {
                    "departure_state": initial,
                    "return_state": _return_state(scenario, initial, scale, delay, lag, intervention),
                }
                for name, intervention in zip(BRANCHES, (False, True), strict=True)
            },
        }
        for lag in lags
    ]


def _lags(values) -> tuple[float, ...]:
    lags = tuple(sorted(_number(value, "Lag") for value in values))
    if len(lags) < 2 or lags[0] <= 0 or len(lags) != len(set(lags)):
        raise ValueError("Lag values must contain at least two distinct positive durations.")
    return lags


def generate_manifest(
    suite: str, *, cases_per_scenario: int = 2, seed: int = 42, frames: int = 24, lags=(4.0, 8.0, 16.0),
) -> dict:
    """Generate replayable analytic tracks with one intervention per twin pair."""
    if suite not in SUITES:
        raise ValueError(f"Unknown paired-physics suite {suite!r}.")
    if type(seed) is not int or seed < 0 or type(cases_per_scenario) is not int or cases_per_scenario < 1:
        raise ValueError("Use a nonnegative integer seed and a positive integer case count.")
    if suite == "cf-world" and (type(frames) is not int or frames < 2):
        raise ValueError("CF-WorldBench needs at least two frames.")
    if suite == "chronos":
        lags = _lags(lags)
    scenarios = WORLD_SCENARIOS if suite == "cf-world" else CHRONOS_SCENARIOS
    rng = np.random.default_rng(seed)
    cases = []
    for scenario in scenarios:
        for index in range(cases_per_scenario):
            case_seed = int(rng.integers(0, 2**32))
            if suite == "cf-world":
                cases.append(_world_case(index, scenario, case_seed, frames))
            else:
                cases.extend(_chronos_cases(index, scenario, case_seed, lags))
    return {"schema_version": 1, "suite": suite, "seed": seed, "source": "analytic_fixtures", "cases": cases}


def _case_records(payload: dict) -> dict[str, dict]:
    if (not isinstance(payload, dict) or payload.get("suite") not in SUITES or
            type(payload.get("schema_version")) is not int or payload["schema_version"] != 1):
        raise ValueError("Expected a paired-physics JSON payload with a known suite and schema_version 1.")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("The paired-physics payload must contain at least one case.")
    indexed = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each case must be a mapping.")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in indexed:
            raise ValueError(f"Invalid or duplicate case ID {case_id!r}.")
        branches = case.get("branches")
        if not isinstance(branches, dict) or any(not isinstance(branches.get(name), dict) for name in BRANCHES):
            raise ValueError(f"Case {case_id!r} must have factual and counterfactual branches.")
        indexed[case_id] = case
    return indexed


def baseline_predictions(manifest: dict, method: str) -> dict:
    """Emit oracle or intervention-insensitive predictions in the tracker format."""
    if method not in ("oracle", "static"):
        raise ValueError("Baseline method must be 'oracle' or 'static'.")
    indexed = _case_records(manifest)
    predictions = []
    for case_id, case in indexed.items():
        branches = case["branches"]
        if manifest["suite"] == "cf-world":
            outputs = {name: deepcopy(branches[name if method == "oracle" else "factual"]) for name in BRANCHES}
        else:
            state_key = "return_state" if method == "oracle" else "departure_state"
            outputs = {
                name: {"return_state": branches[name][state_key], "occluded": True, "returned": True}
                for name in BRANCHES
            }
        record = {"case_id": case_id, "branches": outputs}
        if "noise_seed" in case:
            record["noise_seed"] = case["noise_seed"]
        predictions.append(record)
    return {"schema_version": 1, "suite": manifest["suite"], "method": method, "cases": predictions}


def _matching_cases(manifest: dict, predictions: dict, suite: str):
    expected = _case_records(manifest)
    actual = _case_records(predictions)
    if manifest["suite"] != suite or predictions["suite"] != suite:
        raise ValueError(f"Manifest and predictions must both use the {suite!r} suite.")
    if expected.keys() != actual.keys():
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        raise ValueError(f"Prediction case IDs differ from the manifest. Missing={missing[:5]}, extra={extra[:5]}.")
    for case_id, truth in expected.items():
        prediction = actual[case_id]
        if "noise_seed" in truth and (type(prediction.get("noise_seed")) is not int or truth["noise_seed"] != prediction["noise_seed"]):
            raise ValueError(f"Prediction noise seed differs for case {case_id!r}.")
        yield case_id, truth, prediction


def _paired_tracks(case: dict, track: str) -> tuple[np.ndarray, np.ndarray]:
    return tuple(_track(case["branches"][name][track], f"{case['case_id']} {name} {track}") for name in BRANCHES)


def _mean(rows: list[dict], field: str) -> float | None:
    values = [row[field] for row in rows if row[field] is not None]
    return sum(values) / len(values) if values else None


def score_cf_world(manifest: dict, predictions: dict, *, alpha: float = 1.0, beta: float = 1.0, epsilon: float = 1e-8) -> dict:
    """Score the conjoined treatment-effect agreement and nuisance-track invariance."""
    alpha = _number(alpha, "Alpha")
    beta = _number(beta, "Beta")
    epsilon = _number(epsilon, "Epsilon")
    if min(alpha, beta) < 0 or epsilon <= 0:
        raise ValueError("Alpha and beta must be nonnegative, and epsilon must be positive.")
    rows = []
    groups = defaultdict(list)
    for case_id, truth, prediction in _matching_cases(manifest, predictions, "cf-world"):
        factual, counterfactual = _paired_tracks(truth, "target")
        predicted_factual, predicted_counterfactual = _paired_tracks(prediction, "target")
        if any(x.shape != factual.shape for x in (counterfactual, predicted_factual, predicted_counterfactual)):
            raise ValueError(f"Target tracks must share an aligned shape for case {case_id!r}.")
        expected_effect = (counterfactual - factual).ravel()
        effect = (predicted_counterfactual - predicted_factual).ravel()
        expected_norm, effect_norm = float(np.linalg.norm(expected_effect)), float(np.linalg.norm(effect))
        if expected_norm <= epsilon:
            raise ValueError(f"Case {case_id!r} needs a nonzero reference treatment effect.")
        cosine = 0.0 if effect_norm <= epsilon else float(np.clip(
            np.dot(effect / effect_norm, expected_effect / expected_norm), 0.0, 1.0,
        ))
        magnitude_error = abs(effect_norm - expected_norm) / (expected_norm + epsilon)
        sensitivity = cosine * math.exp(-alpha * magnitude_error)
        distractor = _paired_tracks(prediction, "distractor")
        background_dtw = 0.0
        if any("background" in truth["branches"][name] for name in BRANCHES):
            background_dtw = normalized_dtw(*_paired_tracks(prediction, "background"))
        distractor_dtw = normalized_dtw(*distractor)
        invariance = math.exp(-beta * (distractor_dtw + background_dtw))
        scenario = truth.get("scenario", "external")
        if not isinstance(scenario, str) or not scenario:
            raise ValueError(f"Case {case_id!r} needs a nonempty scenario name.")
        row = {
            "case_id": case_id, "scenario": scenario,
            "sensitivity": sensitivity, "invariance": invariance, "ccws": sensitivity * invariance,
            "relative_effect_magnitude_error": magnitude_error,
            "distractor_dtw": distractor_dtw, "background_dtw": background_dtw,
        }
        rows.append(row)
        groups[scenario].append(row)

    def summarize(selected: list[dict]) -> dict:
        return {"cases": len(selected), **{field: _mean(selected, field) for field in (
            "sensitivity", "invariance", "ccws", "relative_effect_magnitude_error", "distractor_dtw", "background_dtw",
        )}}

    return {
        "schema_version": 1, "suite": "cf-world", "settings": {"alpha": alpha, "beta": beta, "epsilon": epsilon},
        "metrics": summarize(rows), "by_scenario": {name: summarize(group) for name, group in groups.items()}, "cases": rows,
    }


def _camera_return(branch: dict, label: str) -> tuple[bool, float | None]:
    occluded, returned = branch.get("occluded"), branch.get("returned")
    if type(occluded) is not bool or type(returned) is not bool:
        raise ValueError(f"{label} requires boolean occluded and returned flags.")
    value = branch.get("return_state")
    passed = occluded and returned
    if value is None and not passed:
        return False, None
    return passed, _number(value, f"{label} return state")


def _trend(delta: float, epsilon: float) -> int:
    # A change at the eligibility threshold also counts as a trend.
    return int(delta >= epsilon) - int(delta <= -epsilon)


def score_chronos(manifest: dict, predictions: dict, *, epsilon: float = 1e-3) -> dict:
    """Separate camera failures, memory failures, static freeze, and lag integration."""
    epsilon = _number(epsilon, "Epsilon")
    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")
    rows = []
    groups = defaultdict(list)
    group_inputs = {}
    for case_id, truth, prediction in _matching_cases(manifest, predictions, "chronos"):
        group = truth.get("group_id")
        lag = _number(truth.get("lag_seconds"), "Lag")
        if not isinstance(group, str) or not group or lag <= 0:
            raise ValueError(f"Case {case_id!r} requires a group ID and positive lag.")
        states = {name: _number(truth["branches"][name].get("return_state"), "Truth return state") for name in BRANCHES}
        departure = _number(truth["branches"]["counterfactual"].get("departure_state"), "Truth departure state")
        # A lag comparison is only meaningful with the other experimental inputs held fixed.
        inputs = (
            truth.get("scenario", "external"), truth.get("noise_seed"), truth.get("treatment"),
            truth["branches"]["factual"].get("departure_state"), departure,
        )
        if group_inputs.setdefault(group, inputs) != inputs:
            raise ValueError(f"Cases in lag group {group!r} must share scenario, seed, treatment, and departure states.")
        outcomes = {name: _camera_return(prediction["branches"][name], f"{case_id} {name}") for name in BRANCHES}
        camera_ok = all(outcome[0] for outcome in outcomes.values())
        true_effect = states["counterfactual"] - states["factual"]
        predicted_effect = None
        active_state = outcomes["counterfactual"][1]
        if camera_ok:
            predicted_effect = active_state - outcomes["factual"][1]
        row = {
            "case_id": case_id, "group_id": group, "scenario": truth.get("scenario", "external"), "lag_seconds": lag,
            "camera_success": camera_ok,
            "factual_return_state": outcomes["factual"][1], "counterfactual_return_state": active_state,
            "true_counterfactual_return_state": states["counterfactual"],
            "true_treatment_effect": true_effect, "predicted_treatment_effect": predicted_effect,
            "effect_absolute_error": abs(predicted_effect - true_effect) if camera_ok else None,
            "return_state_absolute_error": abs(active_state - states["counterfactual"]) if camera_ok else None,
            "causal_amnesia": abs(predicted_effect) < epsilon if camera_ok and abs(true_effect) >= epsilon else None,
            "static_kv_freeze": abs(active_state - departure) < epsilon if camera_ok and abs(states["counterfactual"] - departure) >= epsilon else None,
        }
        rows.append(row)
        groups[group].append(row)

    comparisons = []
    for group, cases in groups.items():
        ordered = sorted(cases, key=lambda case: case["lag_seconds"])
        _lags(case["lag_seconds"] for case in ordered)
        for shorter, longer in zip(ordered, ordered[1:]):
            true_delta = longer["true_counterfactual_return_state"] - shorter["true_counterfactual_return_state"]
            camera_ok = shorter["camera_success"] and longer["camera_success"]
            integrated = None
            if camera_ok:
                delta = longer["counterfactual_return_state"] - shorter["counterfactual_return_state"]
                integrated = _trend(delta, epsilon) == _trend(true_delta, epsilon)
            comparisons.append({
                "group_id": group, "short_case_id": shorter["case_id"], "long_case_id": longer["case_id"],
                "camera_success": camera_ok, "integration_correct": integrated, "joint_success": camera_ok and integrated,
            })

    metrics = {
        "cases": len(rows), "camera_success_rate": _mean(rows, "camera_success"),
        "causal_amnesia_rate_given_camera_success": _mean(rows, "causal_amnesia"),
        "static_kv_freeze_rate_given_camera_success": _mean(rows, "static_kv_freeze"),
        "treatment_effect_mae_given_camera_success": _mean(rows, "effect_absolute_error"),
        "return_state_mae_given_camera_success": _mean(rows, "return_state_absolute_error"),
        "time_lagged_integration_accuracy_given_camera_success": _mean(comparisons, "integration_correct"),
        "joint_camera_integration_success_rate": _mean(comparisons, "joint_success"),
        "amnesia_eligible_cases": sum(row["causal_amnesia"] is not None for row in rows),
        "freeze_eligible_cases": sum(row["static_kv_freeze"] is not None for row in rows),
        "lag_comparisons": len(comparisons),
        "camera_successful_lag_comparisons": sum(row["camera_success"] for row in comparisons),
    }
    return {
        "schema_version": 1, "suite": "chronos", "settings": {"epsilon": epsilon},
        "metrics": metrics, "lag_comparisons": comparisons, "cases": rows,
    }
