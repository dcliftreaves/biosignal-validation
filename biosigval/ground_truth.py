"""Principle 1: Reference signal quality assessment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ReferenceQuality:
    """Quality report for a reference signal."""

    n_samples: int
    duration_s: float
    valid_pct: float
    mean: float
    std: float
    n_zero: int
    n_nan: int
    n_out_of_bounds: int
    median_diff: float
    max_diff: float
    pct_large_jump: float
    pct_flat: float
    median_interval_s: float
    max_gap_s: float
    n_large_gaps: int
    histogram: dict
    warnings: List[str] = field(default_factory=list)


def assess(
    ref_t: np.ndarray,
    ref_values: np.ndarray,
    valid_range: Tuple[float, float] = (4.0, 40.0),
    jump_threshold: float = 5.0,
    flat_min_run: int = 3,
    gap_threshold_s: float = 120.0,
) -> ReferenceQuality:
    """Assess reference signal quality.

    Parameters
    ----------
    ref_t : timestamps (seconds, monotonic)
    ref_values : reference measurements
    valid_range : (min, max) for physiologically plausible values
    jump_threshold : absolute change between consecutive samples flagged as jump
    flat_min_run : minimum consecutive identical values to count as "flat"
    gap_threshold_s : time gap (seconds) considered "large"
    """
    ref_t = np.asarray(ref_t, dtype=float)
    ref_values = np.asarray(ref_values, dtype=float)
    n = len(ref_values)
    if n == 0:
        return ReferenceQuality(
            n_samples=0, duration_s=0, valid_pct=0, mean=np.nan, std=np.nan,
            n_zero=0, n_nan=0, n_out_of_bounds=0,
            median_diff=np.nan, max_diff=np.nan,
            pct_large_jump=0, pct_flat=0,
            median_interval_s=np.nan, max_gap_s=np.nan, n_large_gaps=0,
            histogram={}, warnings=["empty_signal"],
        )

    duration_s = float(ref_t[-1] - ref_t[0]) if n > 1 else 0.0

    # Basic counts
    n_nan = int(np.sum(np.isnan(ref_values)))
    n_zero = int(np.sum(ref_values == 0))
    in_range = (ref_values >= valid_range[0]) & (ref_values <= valid_range[1])
    n_out_of_bounds = int(np.sum(~in_range & np.isfinite(ref_values)))

    valid_mask = np.isfinite(ref_values) & (ref_values != 0) & in_range
    valid_pct = float(np.sum(valid_mask) / n * 100) if n > 0 else 0.0

    valid_vals = ref_values[np.isfinite(ref_values) & (ref_values != 0)]
    mean_val = float(np.mean(valid_vals)) if len(valid_vals) > 0 else np.nan
    std_val = float(np.std(valid_vals)) if len(valid_vals) > 0 else np.nan

    # Jumps
    diffs = np.abs(np.diff(ref_values))
    finite_diffs = diffs[np.isfinite(diffs)]
    median_diff = float(np.median(finite_diffs)) if len(finite_diffs) > 0 else np.nan
    max_diff = float(np.max(finite_diffs)) if len(finite_diffs) > 0 else np.nan
    n_large_jump = int(np.sum(finite_diffs > jump_threshold))
    pct_large_jump = float(n_large_jump / len(finite_diffs) * 100) if len(finite_diffs) > 0 else 0.0

    # Flat detection (consecutive identical values)
    flat_count = 0
    if n > 1:
        run = 1
        for i in range(1, n):
            if ref_values[i] == ref_values[i - 1] and np.isfinite(ref_values[i]):
                run += 1
            else:
                if run >= flat_min_run:
                    flat_count += run
                run = 1
        if run >= flat_min_run:
            flat_count += run
    pct_flat = float(flat_count / n * 100) if n > 0 else 0.0

    # Temporal gaps
    dt = np.diff(ref_t)
    median_interval = float(np.median(dt)) if len(dt) > 0 else np.nan
    max_gap = float(np.max(dt)) if len(dt) > 0 else np.nan
    n_large_gaps = int(np.sum(dt > gap_threshold_s))

    # Histogram (10 bins within valid range)
    hist_vals = ref_values[valid_mask]
    histogram = {}
    if len(hist_vals) > 0:
        counts, edges = np.histogram(hist_vals, bins=10, range=valid_range)
        for i, c in enumerate(counts):
            bin_label = f"{edges[i]:.1f}-{edges[i+1]:.1f}"
            histogram[bin_label] = int(c)

    # Warnings
    warnings = _generate_warnings(
        valid_pct, pct_flat, pct_large_jump, mean_val, valid_range,
        max_gap, gap_threshold_s, n,
    )

    return ReferenceQuality(
        n_samples=n, duration_s=duration_s, valid_pct=valid_pct,
        mean=mean_val, std=std_val,
        n_zero=n_zero, n_nan=n_nan, n_out_of_bounds=n_out_of_bounds,
        median_diff=median_diff, max_diff=max_diff,
        pct_large_jump=pct_large_jump, pct_flat=pct_flat,
        median_interval_s=median_interval, max_gap_s=max_gap,
        n_large_gaps=n_large_gaps,
        histogram=histogram, warnings=warnings,
    )


def _generate_warnings(
    valid_pct, pct_flat, pct_large_jump, mean_val, valid_range,
    max_gap, gap_threshold_s, n,
) -> List[str]:
    warnings = []
    if valid_pct < 50:
        warnings.append("critically_low_availability")
    elif valid_pct < 80:
        warnings.append("low_availability")
    if pct_flat > 20:
        warnings.append("sensor_stuck")
    if pct_large_jump > 5:
        warnings.append("excessive_jumps")
    if np.isfinite(mean_val):
        mid = (valid_range[0] + valid_range[1]) / 2
        span = valid_range[1] - valid_range[0]
        if abs(mean_val - mid) > span * 0.35:
            warnings.append("implausible_mean")
    if np.isfinite(max_gap) and max_gap > gap_threshold_s:
        warnings.append("large_temporal_gap")
    if n < 30:
        warnings.append("insufficient_samples")
    return warnings


def flag_suspect(quality: ReferenceQuality) -> List[str]:
    """Return list of human-readable concern flags for a reference quality report."""
    return list(quality.warnings)
