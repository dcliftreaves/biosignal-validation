"""Principle 2: Temporal alignment checking and correction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy import interpolate


@dataclass
class AlignmentResult:
    """Result of a clock-offset sweep."""

    best_offset_s: float
    best_rmse: float
    zero_offset_rmse: float
    improvement_pct: float
    edge_analysis: dict
    lag_curve: List[Tuple[float, float]]


def check_alignment(
    pred_t: np.ndarray,
    pred: np.ndarray,
    ref_t: np.ndarray,
    ref: np.ndarray,
    max_lag: float = 120.0,
    step: float = 1.0,
    window: float = 30.0,
    warmup_s: float = 120.0,
    cooldown_s: float = 60.0,
) -> AlignmentResult:
    """Sweep clock offsets to find best alignment between prediction and reference.

    Parameters
    ----------
    pred_t, pred : prediction timestamps and values
    ref_t, ref : reference timestamps and values
    max_lag : maximum offset to sweep in each direction (seconds)
    step : offset step size (seconds)
    window : tolerance for matching pred to ref epochs (seconds)
    warmup_s : seconds to treat as warmup for edge analysis
    cooldown_s : seconds to treat as cooldown for edge analysis
    """
    pred_t = np.asarray(pred_t, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ref_t = np.asarray(ref_t, dtype=float)
    ref = np.asarray(ref, dtype=float)

    offsets = np.arange(-max_lag, max_lag + step / 2, step)
    lag_curve = []

    for offset in offsets:
        shifted_pred_t = pred_t + offset
        rmse = _rmse_at_offset(shifted_pred_t, pred, ref_t, ref, window)
        if np.isfinite(rmse):
            lag_curve.append((float(offset), float(rmse)))

    if not lag_curve:
        return AlignmentResult(
            best_offset_s=0.0, best_rmse=np.nan,
            zero_offset_rmse=np.nan, improvement_pct=0.0,
            edge_analysis={}, lag_curve=[],
        )

    best_offset, best_rmse = min(lag_curve, key=lambda x: x[1])

    # Zero-offset RMSE
    zero_rmse = _rmse_at_offset(pred_t, pred, ref_t, ref, window)

    improvement_pct = 0.0
    if np.isfinite(zero_rmse) and zero_rmse > 0:
        improvement_pct = float((zero_rmse - best_rmse) / zero_rmse * 100)

    # Edge analysis at best offset
    edge_analysis = _edge_analysis(
        pred_t + best_offset, pred, ref_t, ref, window, warmup_s, cooldown_s,
    )

    return AlignmentResult(
        best_offset_s=best_offset,
        best_rmse=best_rmse,
        zero_offset_rmse=zero_rmse,
        improvement_pct=improvement_pct,
        edge_analysis=edge_analysis,
        lag_curve=lag_curve,
    )


def _rmse_at_offset(
    pred_t: np.ndarray, pred: np.ndarray,
    ref_t: np.ndarray, ref: np.ndarray,
    tolerance: float,
) -> float:
    """Compute RMSE after nearest-neighbour matching within tolerance."""
    matched_pred, matched_ref = _match_nearest(pred_t, pred, ref_t, ref, tolerance)
    if len(matched_pred) < 3:
        return np.nan
    diff = matched_pred - matched_ref
    return float(np.sqrt(np.mean(diff**2)))


def _match_nearest(
    pred_t: np.ndarray, pred: np.ndarray,
    ref_t: np.ndarray, ref: np.ndarray,
    tolerance: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Match each prediction epoch to nearest reference within tolerance."""
    matched_p, matched_r = [], []
    for i, pt in enumerate(pred_t):
        dists = np.abs(ref_t - pt)
        j = np.argmin(dists)
        if dists[j] <= tolerance and np.isfinite(pred[i]) and np.isfinite(ref[j]):
            matched_p.append(pred[i])
            matched_r.append(ref[j])
    return np.array(matched_p), np.array(matched_r)


def _edge_analysis(
    pred_t: np.ndarray, pred: np.ndarray,
    ref_t: np.ndarray, ref: np.ndarray,
    tolerance: float, warmup_s: float, cooldown_s: float,
) -> dict:
    """Compute RMSE for warmup, interior, and cooldown segments."""
    t_start = max(pred_t[0], ref_t[0])
    t_end = min(pred_t[-1], ref_t[-1])

    segments = {
        "warmup": (t_start, t_start + warmup_s),
        "interior": (t_start + warmup_s, t_end - cooldown_s),
        "cooldown": (t_end - cooldown_s, t_end),
    }

    result = {}
    for name, (s, e) in segments.items():
        mask_p = (pred_t >= s) & (pred_t <= e)
        mask_r = (ref_t >= s) & (ref_t <= e)
        if np.sum(mask_p) < 2 or np.sum(mask_r) < 2:
            result[f"{name}_rmse"] = np.nan
            result[f"{name}_n"] = 0
            continue
        mp, mr = _match_nearest(pred_t[mask_p], pred[mask_p], ref_t[mask_r], ref[mask_r], tolerance)
        result[f"{name}_n"] = len(mp)
        if len(mp) < 2:
            result[f"{name}_rmse"] = np.nan
        else:
            result[f"{name}_rmse"] = float(np.sqrt(np.mean((mp - mr) ** 2)))
    return result


def align_to_common_grid(
    pred_t: np.ndarray, pred: np.ndarray,
    ref_t: np.ndarray, ref: np.ndarray,
    spacing: float = 10.0,
    tolerance: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate both signals onto a common time grid.

    Returns (grid_t, interp_pred, interp_ref) with NaN where source data
    is too far from grid points.
    """
    t_start = max(pred_t[0], ref_t[0])
    t_end = min(pred_t[-1], ref_t[-1])
    grid_t = np.arange(t_start, t_end, spacing)

    interp_pred = _safe_interp(grid_t, pred_t, pred, tolerance)
    interp_ref = _safe_interp(grid_t, ref_t, ref, tolerance)

    return grid_t, interp_pred, interp_ref


def _safe_interp(
    query_t: np.ndarray, source_t: np.ndarray, source_v: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Interpolate with NaN where query is too far from source."""
    mask = np.isfinite(source_v)
    if np.sum(mask) < 2:
        return np.full_like(query_t, np.nan)
    f = interpolate.interp1d(
        source_t[mask], source_v[mask],
        kind="linear", bounds_error=False, fill_value=np.nan,
    )
    result = f(query_t)
    # Mask points too far from any source sample
    valid = valid_interp_mask(query_t, source_t[mask], tolerance)
    result[~valid] = np.nan
    return result


def valid_interp_mask(
    query_t: np.ndarray,
    source_t: np.ndarray,
    tolerance: float = 15.0,
) -> np.ndarray:
    """Boolean mask: True where query timestamp is within tolerance of a source sample."""
    query_t = np.asarray(query_t, dtype=float)
    source_t = np.asarray(source_t, dtype=float)
    mask = np.zeros(len(query_t), dtype=bool)
    j = 0
    for i, qt in enumerate(query_t):
        while j < len(source_t) - 1 and source_t[j + 1] < qt - tolerance:
            j += 1
        # Check neighbours
        for k in range(max(0, j - 1), min(len(source_t), j + 3)):
            if abs(source_t[k] - qt) <= tolerance:
                mask[i] = True
                break
    return mask
