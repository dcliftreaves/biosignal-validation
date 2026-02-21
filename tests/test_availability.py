"""Tests for biosigval.availability."""

import numpy as np
import pytest

from biosigval.availability import check_availability


class TestCheckAvailability:
    def test_perfect_overlap(self):
        t = np.arange(0, 600, 10, dtype=float)
        signal = np.sin(t / 60) * 3 + 15
        avail = check_availability(t, signal, t, signal)
        assert avail.overlap_pct == pytest.approx(100.0)
        assert avail.coexist_pct > 95
        assert avail.pred_gap_count == 0
        assert avail.ref_gap_count == 0

    def test_partial_overlap(self):
        pred_t = np.arange(0, 600, 10, dtype=float)
        ref_t = np.arange(300, 900, 10, dtype=float)
        pred = np.ones(60) * 15
        ref = np.ones(60) * 15
        avail = check_availability(pred_t, pred, ref_t, ref)
        assert avail.overlap_s == pytest.approx(300.0, abs=10)
        assert avail.overlap_pct < 60

    def test_no_overlap(self):
        pred_t = np.arange(0, 100, 10, dtype=float)
        ref_t = np.arange(500, 600, 10, dtype=float)
        pred = np.ones(10) * 15
        ref = np.ones(10) * 15
        avail = check_availability(pred_t, pred, ref_t, ref)
        assert avail.overlap_s == 0.0

    def test_gaps_detected(self):
        # Signal with a 120s gap
        pred_t = np.concatenate([np.arange(0, 100, 10), np.arange(220, 400, 10)])
        ref_t = np.arange(0, 400, 10, dtype=float)
        pred = np.ones(len(pred_t)) * 15
        ref = np.ones(len(ref_t)) * 15
        avail = check_availability(pred_t, pred, ref_t, ref, gap_threshold=60)
        assert avail.pred_gap_count >= 1

    def test_nan_reduces_valid_pct(self):
        t = np.arange(0, 300, 10, dtype=float)
        pred = np.ones(30) * 15
        ref = np.ones(30) * 15
        ref[10:20] = np.nan  # 10 of 30 samples NaN
        avail = check_availability(t, pred, t, ref)
        assert avail.ref_valid_pct < 70
        assert avail.pred_valid_pct > 99

    def test_domain_info(self):
        pred_t = np.arange(100, 500, 10, dtype=float)
        ref_t = np.arange(0, 600, 10, dtype=float)
        pred = np.ones(40) * 15
        ref = np.ones(60) * 15
        avail = check_availability(pred_t, pred, ref_t, ref)
        assert avail.pred_domain[0] == 100
        assert avail.pred_domain[1] == 490
        assert avail.ref_domain[0] == 0

    def test_zero_values_excluded(self):
        t = np.arange(0, 300, 10, dtype=float)
        pred = np.ones(30) * 15
        ref = np.ones(30) * 15
        ref[0:15] = 0.0  # half are zero
        avail = check_availability(t, pred, t, ref)
        assert avail.ref_valid_pct == pytest.approx(50.0)
