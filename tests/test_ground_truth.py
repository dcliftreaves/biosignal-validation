"""Tests for biosigval.ground_truth."""

import numpy as np
import pytest

from biosigval.ground_truth import assess, flag_suspect


class TestAssess:
    def test_clean_signal(self):
        t = np.arange(0, 600, 10, dtype=float)
        vals = 14.0 + np.sin(t / 60) * 2
        q = assess(t, vals, valid_range=(4, 40))
        assert q.n_samples == 60
        assert q.valid_pct > 99
        assert q.pct_flat < 1
        assert q.n_nan == 0
        assert q.n_zero == 0
        assert len(q.warnings) == 0

    def test_flat_signal_detected(self):
        t = np.arange(0, 300, 10, dtype=float)
        vals = np.full(30, 15.0)  # all identical
        q = assess(t, vals, valid_range=(4, 40))
        assert q.pct_flat == 100.0
        assert "sensor_stuck" in q.warnings

    def test_nan_handling(self):
        t = np.arange(0, 100, 10, dtype=float)
        vals = np.array([14, np.nan, np.nan, np.nan, np.nan, 15, 14, 15, 14, 15], dtype=float)
        q = assess(t, vals, valid_range=(4, 40))
        assert q.n_nan == 4
        assert q.valid_pct < 70
        assert "low_availability" in q.warnings

    def test_out_of_bounds(self):
        t = np.arange(0, 100, 10, dtype=float)
        vals = np.array([14, 15, 50, 60, 14, 15, -5, 14, 15, 14], dtype=float)
        q = assess(t, vals, valid_range=(4, 40))
        assert q.n_out_of_bounds == 3  # 50, 60, -5

    def test_jumps(self):
        t = np.arange(0, 100, 10, dtype=float)
        vals = np.array([14, 14, 14, 30, 14, 14, 14, 14, 14, 14], dtype=float)
        q = assess(t, vals, valid_range=(4, 40), jump_threshold=5.0)
        assert q.pct_large_jump > 0
        assert q.max_diff >= 16.0

    def test_large_gap(self):
        t = np.array([0, 10, 20, 300, 310, 320], dtype=float)
        vals = np.array([14, 15, 14, 15, 14, 15], dtype=float)
        q = assess(t, vals, valid_range=(4, 40), gap_threshold_s=120)
        assert q.n_large_gaps == 1
        assert q.max_gap_s == 280
        assert "large_temporal_gap" in q.warnings

    def test_empty_signal(self):
        q = assess(np.array([]), np.array([]), valid_range=(4, 40))
        assert q.n_samples == 0
        assert "empty_signal" in q.warnings

    def test_implausible_mean(self):
        t = np.arange(0, 300, 10, dtype=float)
        vals = np.full(30, 38.0)  # very high mean near upper bound
        q = assess(t, vals, valid_range=(4, 40))
        assert "implausible_mean" in q.warnings

    def test_histogram(self):
        t = np.arange(0, 300, 10, dtype=float)
        vals = 14.0 + np.random.RandomState(42).randn(30) * 1.0
        q = assess(t, vals, valid_range=(4, 40))
        assert len(q.histogram) > 0
        assert sum(q.histogram.values()) == q.n_samples  # all valid

    def test_insufficient_samples(self):
        t = np.array([0, 10, 20], dtype=float)
        vals = np.array([14, 15, 14], dtype=float)
        q = assess(t, vals, valid_range=(4, 40))
        assert "insufficient_samples" in q.warnings


class TestFlagSuspect:
    def test_returns_warnings(self):
        t = np.arange(0, 300, 10, dtype=float)
        vals = np.full(30, 15.0)
        q = assess(t, vals, valid_range=(4, 40))
        flags = flag_suspect(q)
        assert "sensor_stuck" in flags
