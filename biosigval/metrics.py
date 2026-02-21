"""Standard validation metrics: RMSE, MAE, Pearson r, Bland-Altman."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import stats


@dataclass
class Metrics:
    """Paired-sample agreement metrics."""

    n: int
    rmse: float
    mae: float
    pearson_r: float
    pearson_p: float
    bias: float
    loa_lower: float
    loa_upper: float
    pct_within: Dict[float, float] = field(default_factory=dict)

    @staticmethod
    def compute(
        pred: np.ndarray,
        ref: np.ndarray,
        label: str = "",
        bands: Optional[List[float]] = None,
    ) -> Metrics:
        """Compute agreement metrics between paired prediction and reference arrays.

        Parameters
        ----------
        pred, ref : array-like, same length
        label : optional label (stored in repr, not in dataclass)
        bands : absolute-error thresholds for pct_within (default [1, 2, 3])
        """
        pred = np.asarray(pred, dtype=float)
        ref = np.asarray(ref, dtype=float)
        if pred.shape != ref.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs ref {ref.shape}")

        # Drop pairs where either is NaN
        mask = np.isfinite(pred) & np.isfinite(ref)
        pred, ref = pred[mask], ref[mask]
        n = len(pred)
        if n < 3:
            return Metrics(
                n=n, rmse=np.nan, mae=np.nan,
                pearson_r=np.nan, pearson_p=np.nan,
                bias=np.nan, loa_lower=np.nan, loa_upper=np.nan,
            )

        diff = pred - ref
        rmse = float(np.sqrt(np.mean(diff**2)))
        mae = float(np.mean(np.abs(diff)))

        r, p = stats.pearsonr(pred, ref)

        # Bland-Altman
        bias = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        loa_lower = bias - 1.96 * sd
        loa_upper = bias + 1.96 * sd

        if bands is None:
            bands = [1.0, 2.0, 3.0]
        pct_within = {}
        abs_diff = np.abs(diff)
        for b in bands:
            pct_within[b] = float(np.mean(abs_diff <= b) * 100)

        return Metrics(
            n=n, rmse=rmse, mae=mae,
            pearson_r=float(r), pearson_p=float(p),
            bias=bias, loa_lower=loa_lower, loa_upper=loa_upper,
            pct_within=pct_within,
        )

    def to_dict(self) -> dict:
        return {
            "n": self.n, "rmse": self.rmse, "mae": self.mae,
            "pearson_r": self.pearson_r, "pearson_p": self.pearson_p,
            "bias": self.bias, "loa_lower": self.loa_lower, "loa_upper": self.loa_upper,
            "pct_within": self.pct_within,
        }


@dataclass
class TrialResult:
    """Single-trial validation result with timeseries."""

    trial_id: str
    metrics: Metrics
    pred_times: np.ndarray
    predictions: np.ndarray
    reference: np.ndarray
    metadata: dict = field(default_factory=dict)


@dataclass
class DatasetResult:
    """Aggregate result across multiple trials."""

    name: str
    trials: List[TrialResult] = field(default_factory=list)
    aggregate: Optional[Metrics] = None

    def compute_aggregate(self) -> Metrics:
        """Pool all trial predictions/references and compute aggregate metrics."""
        all_pred = np.concatenate([t.predictions for t in self.trials])
        all_ref = np.concatenate([t.reference for t in self.trials])
        self.aggregate = Metrics.compute(all_pred, all_ref, label=self.name)
        return self.aggregate

    def summary(self) -> str:
        """Human-readable summary table."""
        lines = [f"Dataset: {self.name}  ({len(self.trials)} trials)"]
        lines.append(f"{'Trial':<16} {'n':>5} {'RMSE':>7} {'MAE':>7} {'r':>7}")
        lines.append("-" * 48)
        for t in sorted(self.trials, key=lambda t: t.metrics.rmse):
            m = t.metrics
            lines.append(
                f"{t.trial_id:<16} {m.n:>5} {m.rmse:>7.2f} {m.mae:>7.2f} {m.pearson_r:>7.3f}"
            )
        if self.aggregate:
            a = self.aggregate
            lines.append("-" * 48)
            lines.append(
                f"{'AGGREGATE':<16} {a.n:>5} {a.rmse:>7.2f} {a.mae:>7.2f} {a.pearson_r:>7.3f}"
            )
        return "\n".join(lines)
