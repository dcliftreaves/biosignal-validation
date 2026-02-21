"""Quality gating and threshold optimization."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def extract_features(
    pred_t: np.ndarray,
    pred: np.ndarray,
    warmup_s: float = 120.0,
    cooldown_s: float = 60.0,
) -> Dict[str, np.ndarray]:
    """Extract per-epoch quality features from a prediction timeseries.

    Returns a dict of feature arrays, each aligned with pred_t.

    Features:
    - epoch_std: rolling std (3-epoch window)
    - epoch_range: rolling range (3-epoch window)
    - time_from_start: seconds since first epoch
    - time_to_end: seconds until last epoch
    - in_warmup: boolean, within warmup period
    - in_cooldown: boolean, within cooldown period
    - diff_magnitude: absolute change from previous epoch
    """
    pred_t = np.asarray(pred_t, dtype=float)
    pred = np.asarray(pred, dtype=float)
    n = len(pred)

    features: Dict[str, np.ndarray] = {}

    # Rolling stats (window=3)
    w = 3
    epoch_std = np.full(n, np.nan)
    epoch_range = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - w // 2)
        hi = min(n, i + w // 2 + 1)
        chunk = pred[lo:hi]
        valid = chunk[np.isfinite(chunk)]
        if len(valid) >= 2:
            epoch_std[i] = float(np.std(valid))
            epoch_range[i] = float(np.max(valid) - np.min(valid))
    features["epoch_std"] = epoch_std
    features["epoch_range"] = epoch_range

    # Temporal position
    features["time_from_start"] = pred_t - pred_t[0]
    features["time_to_end"] = pred_t[-1] - pred_t
    features["in_warmup"] = (pred_t - pred_t[0]) < warmup_s
    features["in_cooldown"] = (pred_t[-1] - pred_t) < cooldown_s

    # Diff magnitude
    diff_mag = np.full(n, np.nan)
    diff_mag[1:] = np.abs(np.diff(pred))
    diff_mag[0] = diff_mag[1] if n > 1 else 0.0
    features["diff_magnitude"] = diff_mag

    return features


def composite_score(
    features: Dict[str, np.ndarray],
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Combine features into a single quality score (0=bad, 1=good).

    Default weights penalize high variability and edge epochs.
    """
    if weights is None:
        weights = {
            "epoch_std": -0.3,
            "diff_magnitude": -0.3,
            "in_warmup": -0.2,
            "in_cooldown": -0.2,
        }

    n = len(next(iter(features.values())))
    score = np.ones(n, dtype=float)

    for feat_name, w in weights.items():
        if feat_name not in features:
            continue
        vals = np.asarray(features[feat_name], dtype=float)
        # Normalize to 0-1
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            continue
        vmin, vmax = float(np.min(finite)), float(np.max(finite))
        if vmax > vmin:
            normed = (vals - vmin) / (vmax - vmin)
        else:
            normed = np.zeros_like(vals)
        normed = np.nan_to_num(normed, nan=0.5)
        score += w * normed

    # Clip to [0, 1]
    score = np.clip(score, 0.0, 1.0)
    return score


def find_threshold(
    scores: np.ndarray,
    errors: np.ndarray,
    target_rmse: float,
    direction: str = "above",
    min_availability: float = 0.3,
) -> dict:
    """Find the quality-score threshold that achieves a target RMSE.

    Parameters
    ----------
    scores : per-epoch quality scores
    errors : per-epoch absolute errors (|pred - ref|)
    target_rmse : desired RMSE after gating
    direction : "above" keeps epochs with score >= threshold
    min_availability : minimum fraction of epochs to keep

    Returns
    -------
    dict with keys: threshold, rmse, availability_pct, n_kept, n_total
    """
    scores = np.asarray(scores, dtype=float)
    errors = np.asarray(errors, dtype=float)
    valid = np.isfinite(scores) & np.isfinite(errors)
    scores, errors = scores[valid], errors[valid]
    n_total = len(scores)

    best = {"threshold": 0.0, "rmse": np.nan, "availability_pct": 100.0,
            "n_kept": n_total, "n_total": n_total}

    thresholds = np.linspace(0, 1, 101)
    for thr in thresholds:
        if direction == "above":
            mask = scores >= thr
        else:
            mask = scores <= thr

        n_kept = int(np.sum(mask))
        avail = n_kept / n_total if n_total > 0 else 0
        if avail < min_availability:
            continue

        if n_kept < 3:
            continue

        rmse = float(np.sqrt(np.mean(errors[mask] ** 2)))
        if rmse <= target_rmse:
            best = {
                "threshold": float(thr),
                "rmse": rmse,
                "availability_pct": float(avail * 100),
                "n_kept": n_kept,
                "n_total": n_total,
            }
            break  # First threshold meeting target = most permissive

    return best
