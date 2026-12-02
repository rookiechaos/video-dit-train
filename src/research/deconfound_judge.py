from itertools import combinations
import math

import numpy as np


def frame_style_features(frames: np.ndarray, fps: float) -> dict[str, float]:
    """Measure simple style covariates on equally sampled RGB video frames."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or min(frames.shape[:3]) < 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Use RGB frames [T,H,W,3] with T,H,W >= 2 and a positive frame rate.")
    rgb = frames.astype(np.float64) / 255 if frames.dtype == np.uint8 else frames.astype(np.float64)
    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("RGB values must be uint8 or finite floats in [0,1].")
    brightest = rgb.max(axis=-1)
    saturation = (brightest - rgb.min(axis=-1)) / np.maximum(brightest, 1e-8)
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
    sharpness = np.square(np.diff(luma, axis=1)).mean() + np.square(np.diff(luma, axis=2)).mean()
    return {
        "saturation": float(saturation.mean()), "sharpness": float(sharpness),
        "frame_difference": float(np.abs(np.diff(luma, axis=0)).mean()), "fps": float(fps),
    }


def _observations(rows: list[dict]):
    if not rows:
        raise ValueError("At least one score row is required.")
    features = tuple(sorted(rows[0]["features"]))
    if not features or any(set(row["features"]) != set(features) for row in rows):
        raise ValueError("Every row must have the same nonempty feature names.")
    labels = [row["model"] for row in rows]
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("Model names must be nonempty strings.")
    names, action = np.unique(labels, return_inverse=True)
    groups = [row.get("group_id") for row in rows]
    if all(group is None for group in groups):
        groups = np.arange(len(rows))
    elif any(not isinstance(group, str) or not group for group in groups):
        raise ValueError("Provide nonempty string group_id values for every row, or omit them all.")
    x = np.asarray([[row["features"][name] for name in features] for row in rows], dtype=np.float64)
    y = np.asarray([row["score"] for row in rows], dtype=np.float64)
    if x.ndim != 2 or y.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Features and scores must be finite scalars.")
    return features, names, action, np.asarray(groups), x, y


def _cross_fit(x, y, model_ids, groups, *, folds: int, seed: int, ridge: float, reference_x):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    model_count = len(np.unique(model_ids))
    propensity = np.empty((len(y), model_count))
    regression = np.empty_like(propensity)
    reference_regression = np.empty_like(propensity) if reference_x is not None else regression
    reference_probability = np.full(len(y), 0.5)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, holdout in splitter.split(x, model_ids, groups):
        labels = model_ids[train]
        if not len(holdout) or len(np.unique(labels)) != model_count:
            raise ValueError("A fold lacks observations or training coverage. Use fewer folds or more groups per model.")
        scaler = StandardScaler().fit(x[train])
        train_x, test_x = scaler.transform(x[train]), scaler.transform(x[holdout])
        classifier = LogisticRegression(max_iter=1000).fit(train_x, labels)
        propensity[holdout] = classifier.predict_proba(test_x)
        if reference_x is not None:
            ref_train = scaler.transform(reference_x[train])
            ref_test = scaler.transform(reference_x[holdout])
            # The two equally sampled domains identify the reference-to-observed density ratio.
            domain = LogisticRegression(max_iter=1000).fit(
                np.concatenate((train_x, ref_train)), np.repeat([0, 1], len(train)),
            )
            reference_probability[holdout] = domain.predict_proba(test_x)[:, 1]
        for model in range(model_count):
            selected = labels == model
            fit = Ridge(alpha=ridge).fit(train_x[selected], y[train][selected])
            regression[holdout, model] = fit.predict(test_x)
            if reference_x is not None:
                reference_regression[holdout, model] = fit.predict(ref_test)
    return propensity, regression, reference_regression, reference_probability


def _effective_sample_size(weights: np.ndarray) -> float:
    return float(weights.sum() ** 2 / np.square(weights).sum())


def _human_agreement(estimates: dict, human: dict) -> dict:
    from scipy.stats import kendalltau

    models = sorted(estimates.keys() & human.keys())
    result = {"models": models}
    reference = [float(human[name]) for name in models]
    if not all(map(math.isfinite, reference)):
        raise ValueError("Human scores must be finite.")
    for metric in ("raw_mean", "aipw_mean", "overlap_mean"):
        values = [estimates[name][metric] for name in models]
        tau = float(kendalltau(reference, values).statistic) if len(models) >= 2 else math.nan
        result[f"{metric}_kendall_tau_b"] = tau if math.isfinite(tau) else None
    return result


def calibrate_leaderboard(
    rows: list[dict], *, folds: int = 5, seed: int = 42, clip: float = 0.025,
    ridge: float = 1.0, human_scores: dict | None = None, reference_features: np.ndarray | None = None,
) -> dict:
    """Compare scores standardized to pooled and generalized-overlap style distributions."""
    features, names, model_ids, groups, x, y = _observations(rows)
    if (not 0 < clip < 0.5 or not math.isfinite(ridge) or ridge <= 0 or
            type(folds) is not int or folds < 2 or len(names) < 2 or
            np.bincount(model_ids).min() < folds or len(np.unique(groups)) < folds):
        raise ValueError("Use positive ridge, 0 < clip < 0.5, and enough observations and groups for each model and fold.")
    if reference_features is not None and (reference_features.shape != x.shape or not np.isfinite(reference_features).all()):
        raise ValueError("Reference features must align with score rows and contain finite values.")
    propensity, regression, reference, ref_probability = _cross_fit(
        x, y, model_ids, groups, folds=folds, seed=seed, ridge=ridge, reference_x=reference_features,
    )
    observed = propensity[np.arange(len(y)), model_ids]
    clipped = np.clip(observed, clip, 1 - clip)
    clipped_reference = np.clip(ref_probability, clip, 1 - clip)
    density_ratio = clipped_reference / (1 - clipped_reference)
    safe_propensity = np.maximum(propensity, 1e-15)
    overlap = 1.0 / np.sum(1.0 / safe_propensity, axis=1)
    estimates = {}
    for model, name in enumerate(names):
        treated = model_ids == model
        response = regression[:, model]
        residual = y[treated] - response[treated]
        ipw = density_ratio[treated] / clipped[treated]
        overlap_ipw = overlap[treated] / safe_propensity[treated, model]
        estimates[str(name)] = {
            "count": int(treated.sum()), "raw_mean": float(y[treated].mean()),
            "aipw_mean": float(reference[:, model].mean() + np.dot(ipw, residual) / len(y)),
            "overlap_mean": float((np.dot(overlap, response) + np.dot(overlap_ipw, residual)) / overlap.sum()),
            "effective_sample_size": _effective_sample_size(ipw),
            "overlap_effective_sample_size": _effective_sample_size(overlap_ipw),
            "observed_propensity_p05": float(np.quantile(observed[treated], 0.05)),
            "clipped_fraction": float(np.mean(observed[treated] != clipped[treated])),
        }
    result = {
        "features": list(features), "folds": folds, "seed": seed, "ridge": ridge, "clip": clip,
        "observations": len(y), "groups": len(np.unique(groups)), "models": estimates,
        "aipw_reference": "paired_baseline" if reference_features is not None else "pooled_observed",
        "reference_density_clipped_fraction": float(np.mean(ref_probability != clipped_reference)),
        "rankings": {
            metric: sorted(estimates, key=lambda name: (-estimates[name][metric], name))
            for metric in ("raw_mean", "aipw_mean", "overlap_mean")
        },
    }
    if human_scores is not None:
        result["human_agreement"] = _human_agreement(estimates, human_scores)
    return result


def _rank_flips(original: dict, changed: dict, metric: str) -> dict:
    compared, flipped = 0, 0
    for first, second in combinations(original, 2):
        a = original[first][metric] - original[second][metric]
        b = changed[first][metric] - changed[second][metric]
        if a and b:
            compared += 1
            flipped += a * b < 0
    return {"compared_model_pairs": compared, "rate": flipped / compared if compared else None}


def style_stress_test(rows: list[dict], baseline: str, **calibration) -> dict:
    """Measure paired score shifts and raw/adjusted ranking flips under style variants."""
    variants = {}
    for row in rows:
        style = row["variant"]
        group = row["group_id"]
        key = (group, row["model"])
        bucket = variants.setdefault(style, {})
        if not isinstance(style, str) or not style or not isinstance(group, str) or not group or key in bucket:
            raise ValueError("Use exactly one score per variant, group_id and model.")
        bucket[key] = row
    if baseline not in variants or len(variants) < 2:
        raise ValueError("Style stress tests require the named baseline and another variant.")
    original = variants[baseline]
    reference = calibrate_leaderboard(list(original.values()), **calibration)
    feature_names = reference["features"]
    reference_features = np.asarray([[row["features"][key] for key in feature_names] for row in original.values()], dtype=np.float64)
    result = {"baseline_name": baseline, "baseline": reference, "variants": {}}
    for name, pairs in sorted(variants.items()):
        if name == baseline:
            continue
        if pairs.keys() != original.keys():
            raise ValueError("All variants must score the same group_id and model pairs.")
        if any(set(row["features"]) != set(feature_names) for row in pairs.values()):
            raise ValueError("All variants must record the same feature names.")
        estimates = calibrate_leaderboard([pairs[key] for key in original], reference_features=reference_features, **calibration)
        result["variants"][name] = {
            "jcsi_mean_absolute_score_shift": float(np.mean([
                abs(float(pairs[key]["score"]) - float(original[key]["score"])) for key in original
            ])),
            "rank_flips": {
                metric: _rank_flips(reference["models"], estimates["models"], metric)
                for metric in ("raw_mean", "aipw_mean", "overlap_mean")
            },
            "calibration": estimates,
        }
    return result
