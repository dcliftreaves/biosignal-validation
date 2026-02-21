"""Principle 3: Data availability analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Availability:
    """Availability report for a prediction/reference pair."""

    pred_domain: Tuple[float, float, float]   # (start, end, duration)
    ref_domain: Tuple[float, float, float]
    overlap_s: float
    overlap_pct: float
    pred_gap_count: int
    ref_gap_count: int
    pred_valid_pct: float
    ref_valid_pct: float
    coexist_pct: float


def check_availability(
    pred_t: np.ndarray,
    pred: np.ndarray,
    ref_t: np.ndarray,
    ref: np.ndarray,
    gap_threshold: float = 60.0,
    coexist_resolution: float = 10.0,
) -> Availability:
    """Analyze data availability and overlap between prediction and reference.

    Parameters
    ----------
    pred_t, pred : prediction timestamps and values
    ref_t, ref : reference timestamps and values
    gap_threshold : time gap (seconds) considered a dropout
    coexist_resolution : grid spacing (seconds) for co-existence check
    """
    pred_t = np.asarray(pred_t, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ref_t = np.asarray(ref_t, dtype=float)
    ref = np.asarray(ref, dtype=float)

    # Domains
    pred_start, pred_end = float(pred_t[0]), float(pred_t[-1])
    ref_start, ref_end = float(ref_t[0]), float(ref_t[-1])
    pred_dur = pred_end - pred_start
    ref_dur = ref_end - ref_start

    # Overlap
    overlap_start = max(pred_start, ref_start)
    overlap_end = min(pred_end, ref_end)
    overlap_s = max(0.0, overlap_end - overlap_start)
    shorter = min(pred_dur, ref_dur)
    overlap_pct = (overlap_s / shorter * 100) if shorter > 0 else 0.0

    # Gap counts
    pred_gaps = int(np.sum(np.diff(pred_t) > gap_threshold))
    ref_gaps = int(np.sum(np.diff(ref_t) > gap_threshold))

    # Valid percentages (non-NaN, non-zero within domain)
    pred_valid_pct = float(np.sum(np.isfinite(pred) & (pred != 0)) / len(pred) * 100)
    ref_valid_pct = float(np.sum(np.isfinite(ref) & (ref != 0)) / len(ref) * 100)

    # Co-existence: check on a fine grid within overlap
    coexist_pct = _coexistence(
        pred_t, pred, ref_t, ref, overlap_start, overlap_end, coexist_resolution,
    )

    return Availability(
        pred_domain=(pred_start, pred_end, pred_dur),
        ref_domain=(ref_start, ref_end, ref_dur),
        overlap_s=overlap_s,
        overlap_pct=overlap_pct,
        pred_gap_count=pred_gaps,
        ref_gap_count=ref_gaps,
        pred_valid_pct=pred_valid_pct,
        ref_valid_pct=ref_valid_pct,
        coexist_pct=coexist_pct,
    )


def _coexistence(
    pred_t: np.ndarray, pred: np.ndarray,
    ref_t: np.ndarray, ref: np.ndarray,
    start: float, end: float,
    resolution: float,
) -> float:
    """Percentage of grid points where both signals have nearby valid data."""
    if end <= start:
        return 0.0

    grid = np.arange(start, end, resolution)
    if len(grid) == 0:
        return 0.0

    # Valid source timestamps
    pred_valid_t = pred_t[np.isfinite(pred) & (pred != 0)]
    ref_valid_t = ref_t[np.isfinite(ref) & (ref != 0)]

    tolerance = resolution * 2  # generous matching

    both_count = 0
    for gt in grid:
        has_pred = np.any(np.abs(pred_valid_t - gt) <= tolerance) if len(pred_valid_t) > 0 else False
        has_ref = np.any(np.abs(ref_valid_t - gt) <= tolerance) if len(ref_valid_t) > 0 else False
        if has_pred and has_ref:
            both_count += 1

    return float(both_count / len(grid) * 100)
