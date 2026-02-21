"""Principle 4: Per-trial structured reports and grading."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .metrics import Metrics
from .ground_truth import ReferenceQuality, assess
from .alignment import AlignmentResult, check_alignment
from .availability import Availability, check_availability


@dataclass
class TrialReport:
    """Complete validation report card for a single trial."""

    trial_id: str
    reference_quality: ReferenceQuality
    alignment: AlignmentResult
    availability: Availability
    metrics: Metrics
    warnings: List[str] = field(default_factory=list)
    grade: str = "?"


def full_trial_report(
    trial_id: str,
    pred_t: np.ndarray,
    pred: np.ndarray,
    ref_t: np.ndarray,
    ref: np.ndarray,
    valid_range: Tuple[float, float] = (4.0, 40.0),
    jump_threshold: float = 5.0,
    max_lag: float = 120.0,
    gap_threshold: float = 60.0,
) -> TrialReport:
    """Run all four principle checks and produce a graded report.

    Parameters
    ----------
    trial_id : identifier for this trial
    pred_t, pred : prediction timestamps and values
    ref_t, ref : reference timestamps and values
    valid_range : physiological bounds for reference assessment
    jump_threshold : reference jump detection threshold
    max_lag : max clock offset to sweep (seconds)
    gap_threshold : gap duration threshold (seconds)
    """
    # Principle 1: Reference quality
    ref_quality = assess(ref_t, ref, valid_range=valid_range, jump_threshold=jump_threshold)

    # Principle 2: Alignment
    alignment = check_alignment(pred_t, pred, ref_t, ref, max_lag=max_lag)

    # Principle 3: Availability
    avail = check_availability(pred_t, pred, ref_t, ref, gap_threshold=gap_threshold)

    # Compute metrics (nearest-neighbour matching)
    from .alignment import _match_nearest
    mp, mr = _match_nearest(pred_t, pred, ref_t, ref, tolerance=30.0)
    metrics = Metrics.compute(mp, mr, label=trial_id)

    # Aggregate warnings
    warnings = list(ref_quality.warnings)
    if alignment.improvement_pct > 20:
        warnings.append(f"alignment_offset_{alignment.best_offset_s:.0f}s")
    if avail.coexist_pct < 70:
        warnings.append("low_coexistence")
    if avail.overlap_pct < 80:
        warnings.append("low_overlap")
    edge = alignment.edge_analysis
    if edge.get("warmup_rmse") and edge.get("interior_rmse"):
        wr = edge["warmup_rmse"]
        ir = edge["interior_rmse"]
        if np.isfinite(wr) and np.isfinite(ir) and ir > 0 and wr / ir > 2.0:
            warnings.append("warmup_edge_effect")

    # Grade
    grade = _compute_grade(metrics, ref_quality, avail)

    return TrialReport(
        trial_id=trial_id,
        reference_quality=ref_quality,
        alignment=alignment,
        availability=avail,
        metrics=metrics,
        warnings=warnings,
        grade=grade,
    )


def _compute_grade(metrics: Metrics, ref_qual: ReferenceQuality, avail: Availability) -> str:
    """Assign A/B/C/F grade based on data quality and metrics."""
    # F: fundamentally unusable data
    if ref_qual.valid_pct < 50 or avail.coexist_pct < 40 or metrics.n < 10:
        return "F"
    # C: suspect data quality
    if ref_qual.valid_pct < 80 or avail.coexist_pct < 70 or len(ref_qual.warnings) >= 3:
        return "C"
    # B: usable with caveats
    if metrics.n < 60 or ref_qual.pct_flat > 10 or avail.coexist_pct < 85:
        return "B"
    # A: good
    return "A"


def dataset_report(trials: List[TrialReport]) -> str:
    """Format a summary table across all trials, sorted by RMSE."""
    lines = [
        f"{'Trial':<16} {'Grade':>5} {'n':>5} {'RMSE':>7} {'r':>7} "
        f"{'RefValid%':>9} {'Coexist%':>9} {'Warnings'}"
    ]
    lines.append("-" * 90)

    sorted_trials = sorted(trials, key=lambda t: t.metrics.rmse if np.isfinite(t.metrics.rmse) else 999)
    for t in sorted_trials:
        m = t.metrics
        warn_str = ", ".join(t.warnings[:3]) if t.warnings else ""
        rmse_str = f"{m.rmse:.2f}" if np.isfinite(m.rmse) else "N/A"
        r_str = f"{m.pearson_r:.3f}" if np.isfinite(m.pearson_r) else "N/A"
        lines.append(
            f"{t.trial_id:<16} {t.grade:>5} {m.n:>5} {rmse_str:>7} {r_str:>7} "
            f"{t.reference_quality.valid_pct:>8.1f}% {t.availability.coexist_pct:>8.1f}% "
            f"{warn_str}"
        )

    # Summary stats
    grades = [t.grade for t in trials]
    lines.append("-" * 90)
    lines.append(
        f"Total: {len(trials)} trials | "
        f"A:{grades.count('A')} B:{grades.count('B')} C:{grades.count('C')} F:{grades.count('F')}"
    )
    return "\n".join(lines)
