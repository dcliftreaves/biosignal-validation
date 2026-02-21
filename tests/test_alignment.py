"""Tests for biosigval.alignment."""

import numpy as np
import pytest

from biosigval.alignment import check_alignment, align_to_common_grid, valid_interp_mask


class TestCheckAlignment:
    def test_zero_offset_when_aligned(self):
        # Use 1s sampling for precise alignment detection
        t = np.arange(0, 600, 1, dtype=float)
        signal = 14.0 + np.sin(t / 60) * 3
        result = check_alignment(t, signal, t, signal, max_lag=30, step=1, window=1)
        assert result.best_rmse < 0.1
        # When perfectly aligned, improvement should be minimal
        assert result.zero_offset_rmse < 0.1

    def test_detects_known_offset(self):
        # 1s sampling so nearest-neighbour matching has sub-second resolution
        ref_t = np.arange(0, 600, 1, dtype=float)
        ref = 14.0 + np.sin(ref_t / 60) * 3
        # Prediction is 20s behind reference (phase-shifted)
        pred_t = ref_t.copy()
        pred = 14.0 + np.sin((ref_t - 20) / 60) * 3
        result = check_alignment(pred_t, pred, ref_t, ref, max_lag=60, step=1, window=1)
        # Offset is -20: shifting pred_t by -20 aligns sin((t-20)/60) with sin(t/60)
        assert abs(result.best_offset_s - (-20)) <= 2.0
        assert result.best_rmse < result.zero_offset_rmse
        assert result.improvement_pct > 10

    def test_lag_curve_populated(self):
        t = np.arange(0, 300, 10, dtype=float)
        signal = np.sin(t / 30) * 5 + 15
        result = check_alignment(t, signal, t, signal, max_lag=20, step=5)
        assert len(result.lag_curve) > 0

    def test_edge_analysis(self):
        t = np.arange(0, 1200, 10, dtype=float)
        signal = 14.0 + np.sin(t / 60) * 2
        result = check_alignment(t, signal, t, signal, max_lag=10, step=1,
                                 warmup_s=120, cooldown_s=60)
        ea = result.edge_analysis
        assert "warmup_rmse" in ea
        assert "interior_rmse" in ea
        assert "cooldown_rmse" in ea

    def test_no_overlap_returns_nan(self):
        pred_t = np.arange(0, 100, 10, dtype=float)
        ref_t = np.arange(1000, 1100, 10, dtype=float)
        pred = np.ones(10) * 14
        ref = np.ones(10) * 14
        result = check_alignment(pred_t, pred, ref_t, ref, max_lag=5, step=1)
        assert np.isnan(result.best_rmse) or result.best_rmse > 0


class TestAlignToCommonGrid:
    def test_identical_signals(self):
        t = np.arange(0, 300, 10, dtype=float)
        signal = np.sin(t / 30) * 3 + 15
        grid_t, ip, ir = align_to_common_grid(t, signal, t, signal, spacing=10)
        np.testing.assert_allclose(ip, ir, atol=1e-10)

    def test_different_sampling_rates(self):
        pred_t = np.arange(0, 300, 30, dtype=float)  # 30s epochs
        ref_t = np.arange(0, 300, 10, dtype=float)    # 10s epochs
        pred = np.sin(pred_t / 60) * 3 + 15
        ref = np.sin(ref_t / 60) * 3 + 15
        grid_t, ip, ir = align_to_common_grid(pred_t, pred, ref_t, ref, spacing=10, tolerance=15)
        assert len(grid_t) > 0
        # Reference should be well-populated
        assert np.sum(np.isfinite(ir)) > 0.9 * len(grid_t)

    def test_nan_for_distant_points(self):
        pred_t = np.array([0, 100, 200], dtype=float)  # very sparse
        ref_t = np.arange(0, 200, 5, dtype=float)
        pred = np.array([14, 15, 14], dtype=float)
        ref = np.sin(ref_t / 30) + 14
        grid_t, ip, ir = align_to_common_grid(pred_t, pred, ref_t, ref, spacing=5, tolerance=10)
        # Many grid points far from pred should be NaN
        assert np.sum(np.isnan(ip)) > 0


class TestValidInterpMask:
    def test_all_within_tolerance(self):
        query = np.arange(0, 100, 10, dtype=float)
        source = np.arange(0, 100, 10, dtype=float)
        mask = valid_interp_mask(query, source, tolerance=15)
        assert np.all(mask)

    def test_gap_creates_false(self):
        query = np.arange(0, 200, 10, dtype=float)
        source = np.array([0, 10, 20, 150, 160, 170, 180, 190], dtype=float)
        mask = valid_interp_mask(query, source, tolerance=15)
        # Points around 50-140 should be False
        assert not mask[5]   # t=50
        assert not mask[10]  # t=100
        assert mask[0]       # t=0
        assert mask[15]      # t=150
