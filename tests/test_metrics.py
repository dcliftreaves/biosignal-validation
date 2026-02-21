"""Tests for biosigval.metrics."""

import numpy as np
import pytest

from biosigval.metrics import Metrics, TrialResult, DatasetResult


class TestMetrics:
    def test_perfect_agreement(self):
        values = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
        m = Metrics.compute(values, values)
        assert m.n == 5
        assert m.rmse == 0.0
        assert m.mae == 0.0
        assert m.pearson_r == pytest.approx(1.0)
        assert m.bias == 0.0
        assert m.pct_within[1.0] == 100.0

    def test_known_error(self):
        pred = np.array([11.0, 13.0, 15.0, 17.0, 19.0])
        ref = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
        m = Metrics.compute(pred, ref)
        assert m.rmse == pytest.approx(1.0)
        assert m.mae == pytest.approx(1.0)
        assert m.bias == pytest.approx(1.0)
        assert m.pearson_r == pytest.approx(1.0)
        assert m.pct_within[1.0] == 100.0
        assert m.pct_within[0.5] == 0.0 if 0.5 in m.pct_within else True

    def test_nan_handling(self):
        pred = np.array([10.0, np.nan, 14.0, 16.0, np.nan, 18.0])
        ref = np.array([10.0, 12.0, 14.0, np.nan, 18.0, 18.0])
        m = Metrics.compute(pred, ref)
        assert m.n == 3  # indices 0, 2, 5 are both finite
        assert m.rmse == 0.0

    def test_insufficient_data(self):
        m = Metrics.compute(np.array([1.0]), np.array([2.0]))
        assert m.n == 1
        assert np.isnan(m.rmse)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="Shape mismatch"):
            Metrics.compute(np.array([1, 2, 3]), np.array([1, 2]))

    def test_bland_altman_limits(self):
        np.random.seed(42)
        ref = np.random.normal(15, 2, 100)
        pred = ref + np.random.normal(0.5, 1.0, 100)
        m = Metrics.compute(pred, ref)
        assert m.loa_lower < m.bias < m.loa_upper
        assert m.loa_upper - m.loa_lower == pytest.approx(2 * 1.96 * np.std(pred - ref, ddof=1), rel=0.01)

    def test_custom_bands(self):
        pred = np.array([11.0, 12.5, 14.0])
        ref = np.array([10.0, 12.0, 14.0])
        m = Metrics.compute(pred, ref, bands=[0.5, 1.0, 2.0])
        assert 0.5 in m.pct_within
        assert 1.0 in m.pct_within
        assert 2.0 in m.pct_within

    def test_to_dict(self):
        m = Metrics.compute(np.arange(5.0), np.arange(5.0))
        d = m.to_dict()
        assert "rmse" in d
        assert "pearson_r" in d
        assert "pct_within" in d


class TestTrialResult:
    def test_creation(self):
        m = Metrics.compute(np.arange(5.0), np.arange(5.0))
        t = TrialResult("trial_01", m, np.arange(5.0), np.arange(5.0), np.arange(5.0))
        assert t.trial_id == "trial_01"
        assert t.metrics.n == 5


class TestDatasetResult:
    def test_aggregate(self):
        pred1 = np.array([10.0, 12.0, 14.0])
        ref1 = np.array([10.0, 12.0, 14.0])
        pred2 = np.array([11.0, 13.0, 15.0])
        ref2 = np.array([10.0, 12.0, 14.0])

        t1 = TrialResult("t1", Metrics.compute(pred1, ref1), np.arange(3), pred1, ref1)
        t2 = TrialResult("t2", Metrics.compute(pred2, ref2), np.arange(3), pred2, ref2)

        ds = DatasetResult("test", [t1, t2])
        agg = ds.compute_aggregate()
        assert agg.n == 6

    def test_summary(self):
        pred = np.arange(10.0)
        ref = np.arange(10.0)
        t = TrialResult("trial", Metrics.compute(pred, ref), np.arange(10), pred, ref)
        ds = DatasetResult("test", [t])
        ds.compute_aggregate()
        s = ds.summary()
        assert "trial" in s
        assert "AGGREGATE" in s
