from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import intervals as ci
from investval.base import BaseEstimator, clone
from investval.exceptions import InvalidInputWarning, NotFittedError


def _sample(n, *, seed=0, spread_effect=0.0, groups=None):
    """Estimates and outcomes with a log-normal error.

    ``spread_effect`` makes the error scale grow with a per-object spread
    (the dispersion of the comparables behind an estimate); ``groups`` maps a
    group label to its error scale.
    """
    rng = np.random.default_rng(seed)
    estimate = np.exp(rng.normal(12.0, 0.4, n))
    spread = rng.uniform(0.05, 0.6, n)
    scale = np.full(n, 0.15) + spread_effect * spread
    labels = None
    if groups is not None:
        names = list(groups)
        labels = np.array(names)[rng.integers(0, len(names), n)]
        scale = scale * np.array([groups[g] for g in labels])
    actual = estimate * np.exp(rng.normal(0.0, scale))
    return estimate, actual, spread, labels


# ---------------------------------------------------------------------------
# Split conformal quantiles
# ---------------------------------------------------------------------------


class TestConformalQuantiles:
    def test_equal_tails_order_statistics(self):
        # n = 99, alpha = 0.2: k = floor(0.1 * 100) = 10, the 10th smallest
        # and the 10th largest residual.
        scores = np.arange(1.0, 100.0)
        lo, hi = ci.conformal_quantiles(scores, 0.2)
        assert (lo, hi) == (10.0, 90.0)

    def test_symmetric(self):
        # |scores| 1..99: k = ceil(0.8 * 100) = 80.
        scores = np.arange(1.0, 100.0) * np.where(np.arange(99) % 2, 1, -1)
        lo, hi = ci.conformal_quantiles(scores, 0.2, tails="symmetric")
        assert (lo, hi) == (-80.0, 80.0)

    def test_too_few_scores_give_an_infinite_interval(self):
        # With n = 8 and alpha = 0.2, k = floor(0.1 * 9) = 0: no finite bound
        # keeps the guarantee.
        lo, hi = ci.conformal_quantiles(np.arange(8.0), 0.2)
        assert lo == -math.inf and hi == math.inf
        lo, hi = ci.conformal_quantiles(np.arange(3.0), 0.2, tails="symmetric")
        assert hi == math.inf

    def test_nan_scores_are_ignored(self):
        scores = np.r_[np.arange(1.0, 100.0), np.nan]
        assert ci.conformal_quantiles(scores, 0.2) == (10.0, 90.0)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
    def test_alpha_outside_unit_interval_raises(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            ci.conformal_quantiles([1.0, 2.0], alpha)

    def test_unknown_tails_raises(self):
        with pytest.raises(ValueError, match="tails"):
            ci.conformal_quantiles([1.0, 2.0], 0.2, tails="upper")

    @settings(max_examples=100, deadline=None)
    @given(
        st.lists(st.floats(-1e3, 1e3), min_size=1, max_size=300),
        st.floats(0.01, 0.99),
    )
    def test_in_sample_tails_never_exceed_the_budget(self, scores, alpha):
        """At most floor(alpha/2 (n+1)) - 1 scores lie strictly beyond each bound."""
        s = np.asarray(scores)
        lo, hi = ci.conformal_quantiles(s, alpha)
        k = math.floor(alpha / 2 * (s.size + 1))
        assert np.sum(s < lo) <= max(k - 1, 0)
        assert np.sum(s > hi) <= max(k - 1, 0)

    def test_marginal_coverage_guarantee(self):
        """Exchangeable data: coverage on new points is at least 1 - alpha."""
        rng = np.random.default_rng(1)
        hits = []
        for _ in range(400):
            cal = rng.standard_t(3, 50)
            new = rng.standard_t(3, 200)
            lo, hi = ci.conformal_quantiles(cal, 0.2)
            hits.append(np.mean((new >= lo) & (new <= hi)))
        # Expected coverage is (n + 1 - 2k) / (n + 1) = 41 / 51 = 0.804.
        assert np.mean(hits) == pytest.approx(41 / 51, abs=0.01)
        assert np.mean(hits) >= 0.8 - 0.005


# ---------------------------------------------------------------------------
# Interval quality
# ---------------------------------------------------------------------------


class TestWinklerScore:
    def test_formula(self):
        # Width 2; a miss by 1 below costs 2 / alpha = 10 per unit.
        assert ci.winkler_score(0.5, 1.0, 3.0, 0.2) == pytest.approx(2.0 + 10.0 * 0.5)
        assert ci.winkler_score(2.0, 1.0, 3.0, 0.2) == pytest.approx(2.0)
        assert ci.winkler_score(4.0, 1.0, 3.0, 0.2) == pytest.approx(12.0)
        assert isinstance(ci.winkler_score(2.0, 1.0, 3.0, 0.2), float)

    def test_broadcasting(self):
        actual = np.array([[0.0], [2.0], [5.0]])
        lower = np.array([1.0, 1.5])
        out = ci.winkler_score(actual, lower, 3.0, 0.5)
        assert out.shape == (3, 2)
        assert_allclose(out[1], [2.0, 1.5])

    def test_series_keep_labels(self):
        idx = ["a", "b", "c"]
        out = ci.winkler_score(
            pd.Series([0.0, 2.0, 5.0], idx), pd.Series(1.0, idx), 3.0, 0.2
        )
        assert list(out.index) == idx
        assert out["b"] == pytest.approx(2.0)

    def test_crossed_bounds_raise(self):
        with pytest.raises(ValueError, match="lower"):
            ci.winkler_score(1.0, 3.0, 1.0, 0.2)

    def test_crossed_bounds_under_nan_policy(self):
        with iv.config_context(invalid="nan"):
            out = ci.winkler_score([1.0, 1.0], [3.0, 0.0], [1.0, 2.0], 0.2)
        assert np.isnan(out[0]) and out[1] == pytest.approx(2.0)

    def test_crossed_bounds_under_warn_policy(self):
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            ci.winkler_score(1.0, 3.0, 1.0, 0.2)

    @settings(max_examples=100, deadline=None)
    @given(
        st.floats(-100, 100),
        st.floats(-100, 100),
        st.floats(0, 50),
        st.floats(0.01, 0.99),
    )
    def test_score_is_width_exactly_when_covered(self, y, lower, width, alpha):
        upper = lower + width
        score = ci.winkler_score(y, lower, upper, alpha)
        miss = max(lower - y, 0.0) + max(y - upper, 0.0)
        assert score >= width - 1e-9
        assert score == pytest.approx(width + 2.0 / alpha * miss)
        if lower <= y <= upper:
            assert score == pytest.approx(width)

    def test_proper_scoring(self):
        """The true alpha/2 and 1 - alpha/2 quantiles minimise the mean score."""
        rng = np.random.default_rng(0)
        y = rng.normal(size=200_000)
        best = ci.winkler_score(y, -1.6449, 1.6449, 0.1).mean()
        for lo, hi in [(-1.4, 1.4), (-1.9, 1.9), (-1.4, 1.9)]:
            assert ci.winkler_score(y, lo, hi, 0.1).mean() > best


class TestIntervalCoverage:
    def test_overall(self):
        assert ci.interval_coverage([1.0, 2.0, 3.0, 4.0], 1.5, 3.5) == 0.5

    def test_missing_bounds_are_left_out(self):
        cov = ci.interval_coverage([1.0, 2.0, 3.0], [0.0, np.nan, 3.5], [2.0, 3.0, 4.0])
        assert cov == 0.5

    def test_by_group(self):
        cov = ci.interval_coverage(
            [1.0, 2.0, 3.0, 4.0], 1.5, 3.5, groups=["a", "a", "b", "b"]
        )
        assert isinstance(cov, pd.Series)
        assert cov.to_dict() == {"a": 0.5, "b": 0.5}

    def test_series_paired_by_label(self):
        y = pd.Series([1.0, 2.0, 3.0], index=["x", "y", "z"])
        lower = pd.Series([0.0, 5.0, 2.5], index=["x", "y", "z"])[::-1]
        assert ci.interval_coverage(y, lower, 3.5) == pytest.approx(2 / 3)

    def test_groups_length_mismatch(self):
        with pytest.raises(ValueError, match="groups"):
            ci.interval_coverage([1.0, 2.0], 0.0, 3.0, groups=["a"])


# ---------------------------------------------------------------------------
# The estimator
# ---------------------------------------------------------------------------


class TestConformalRegressorPlain:
    def test_coverage_on_new_data(self):
        est, act, _, _ = _sample(4000, seed=1)
        model = ci.ConformalRegressor().fit(est[:2000], act[:2000])
        point, bounds = model.predict(est[2000:], alpha=0.2)
        assert_allclose(point, est[2000:])
        assert bounds.shape == (2000, 2)
        assert np.all(bounds[:, 0] < point) and np.all(point < bounds[:, 1])
        cov = ci.interval_coverage(act[2000:], bounds[:, 0], bounds[:, 1])
        assert cov == pytest.approx(0.8, abs=0.03)

    def test_bounds_are_estimate_times_residual_quantiles(self):
        est, act, _, _ = _sample(500, seed=2)
        model = ci.ConformalRegressor().fit(est, act)
        lo, hi = ci.conformal_quantiles(np.log(act / est), 0.2)
        _, bounds = model.predict(np.array([100.0, 200.0]), alpha=0.2)
        assert_allclose(
            bounds,
            [
                [100 * np.exp(lo), 100 * np.exp(hi)],
                [200 * np.exp(lo), 200 * np.exp(hi)],
            ],
        )

    def test_predict_without_alpha_is_the_point_estimate(self):
        est, act, _, _ = _sample(100)
        model = ci.ConformalRegressor().fit(est, act)
        assert_allclose(model.predict(est), est)

    def test_pandas_in_pandas_out(self):
        est, act, _, _ = _sample(300)
        idx = pd.Index([f"lot{i}" for i in range(300)])
        model = ci.ConformalRegressor().fit(pd.Series(est, idx), pd.Series(act, idx))
        point, bounds = model.predict(pd.Series(est[:5], idx[:5]), alpha=0.1)
        assert isinstance(point, pd.Series) and list(point.index) == list(idx[:5])
        assert isinstance(bounds, pd.DataFrame)
        assert list(bounds.columns) == ["lower", "upper"]
        assert list(bounds.index) == list(idx[:5])

    def test_calibration_pairs_by_label(self):
        est, act, _, _ = _sample(300)
        idx = pd.RangeIndex(300)
        a = ci.ConformalRegressor().fit(pd.Series(est, idx), pd.Series(act, idx)[::-1])
        b = ci.ConformalRegressor().fit(est, act)
        assert_allclose(a.predict([1.0], alpha=0.2)[1], b.predict([1.0], alpha=0.2)[1])

    def test_unusable_calibration_pairs_are_dropped(self):
        est, act, _, _ = _sample(100)
        act[:3] = [0.0, np.nan, -1.0]
        model = ci.ConformalRegressor().fit(est, act)
        assert model.n_calibration_ == 97
        assert model.n_excluded_ == 3

    def test_small_calibration_set_gives_no_interval(self):
        est, act, _, _ = _sample(20)
        model = ci.ConformalRegressor().fit(est, act)
        _, bounds = model.predict(est[:2], alpha=0.2)
        assert np.isnan(bounds).all()

    def test_nonpositive_estimate_under_policies(self):
        est, act, _, _ = _sample(100)
        model = ci.ConformalRegressor().fit(est, act)
        with pytest.raises(ValueError, match="positive"):
            model.predict([100.0, -5.0], alpha=0.2)
        with iv.config_context(invalid="nan"):
            _, bounds = model.predict([100.0, -5.0], alpha=0.2)
        assert np.isfinite(bounds[0]).all() and np.isnan(bounds[1]).all()

    def test_bad_alpha(self):
        est, act, _, _ = _sample(100)
        model = ci.ConformalRegressor().fit(est, act)
        with pytest.raises(ValueError, match="alpha"):
            model.predict(est, alpha=1.2)

    def test_two_columns_without_estimator_raise(self):
        with pytest.raises(ValueError, match="estimate"):
            ci.ConformalRegressor().fit(np.ones((40, 2)), np.ones(40))

    def test_not_fitted(self):
        with pytest.raises(NotFittedError):
            ci.ConformalRegressor().predict([1.0], alpha=0.2)

    def test_clone_and_params(self):
        model = ci.ConformalRegressor(min_samples=50, random_state=3)
        copy = clone(model)
        assert copy.get_params() == model.get_params()
        assert "min_samples=50" in repr(model)


class TestConformalRegressorMondrian:
    def test_each_group_gets_its_own_coverage(self):
        """A pooled interval over-covers the precise group and under-covers
        the noisy one; per-group calibration covers both."""
        scales = {"own building": 0.5, "neighbourhood": 3.0}
        est, act, _, g = _sample(6000, seed=4, groups=scales)
        cal, test = slice(0, 3000), slice(3000, None)
        pooled = ci.ConformalRegressor().fit(est[cal], act[cal])
        _, b = pooled.predict(est[test], alpha=0.2)
        by_group = ci.interval_coverage(act[test], b[:, 0], b[:, 1], groups=g[test])
        assert by_group["own building"] > 0.9 and by_group["neighbourhood"] < 0.7

        mondrian = ci.ConformalRegressor().fit(est[cal], act[cal], groups=g[cal])
        _, b = mondrian.predict(est[test], alpha=0.2, groups=g[test])
        by_group = ci.interval_coverage(act[test], b[:, 0], b[:, 1], groups=g[test])
        assert_allclose(by_group.to_numpy(), 0.8, atol=0.04)
        assert set(mondrian.groups_) == set(scales)

    def test_unknown_or_small_group_has_no_interval(self):
        est, act, _, _ = _sample(200)
        groups = np.where(np.arange(200) < 190, "big", "small")
        model = ci.ConformalRegressor().fit(est, act, groups=groups)
        _, b = model.predict(est[:3], alpha=0.2, groups=["big", "small", "new"])
        assert np.isfinite(b[0]).all()
        assert np.isnan(b[1:]).all()

    def test_groups_required_at_predict(self):
        est, act, _, _ = _sample(100)
        model = ci.ConformalRegressor().fit(est, act, groups=["a"] * 100)
        with pytest.raises(ValueError, match="groups"):
            model.predict(est, alpha=0.2)

    def test_groups_length_mismatch(self):
        est, act, _, _ = _sample(100)
        with pytest.raises(ValueError, match="groups"):
            ci.ConformalRegressor().fit(est, act, groups=["a"] * 99)

    def test_groups_as_series_follow_labels(self):
        est, act, _, _ = _sample(300)
        idx = pd.RangeIndex(300)
        g = pd.Series(np.where(np.arange(300) % 2, "a", "b"), idx)
        a = ci.ConformalRegressor().fit(
            pd.Series(est, idx), pd.Series(act, idx), groups=g[::-1]
        )
        b = ci.ConformalRegressor().fit(est, act, groups=g.to_numpy())
        x = pd.Series([1.0, 1.0], index=[7, 8])
        assert_allclose(
            a.predict(x, alpha=0.2, groups=pd.Series(["b", "a"], index=[8, 7]))[1],
            b.predict([1.0, 1.0], alpha=0.2, groups=["a", "b"])[1],
        )


class TestConformalRegressorNormalized:
    def test_scale_follows_the_spread(self):
        est, act, spread, _ = _sample(6000, seed=5, spread_effect=1.0)
        cal, test = slice(0, 3000), slice(3000, None)
        model = ci.ConformalRegressor(random_state=0).fit(
            est[cal], act[cal], spread=spread[cal]
        )
        _, slope, floor = model.scale_[None]
        assert slope > 0 and floor > 0
        _, b = model.predict(est[test], alpha=0.2, spread=spread[test])
        width = np.log(b[:, 1] / b[:, 0])
        assert np.corrcoef(width, spread[test])[0, 1] > 0.95
        tercile = pd.qcut(spread[test], 3, labels=["narrow", "middle", "wide"])
        cov = ci.interval_coverage(act[test], b[:, 0], b[:, 1], groups=tercile)
        assert_allclose(cov.to_numpy(), 0.8, atol=0.05)

    def test_normalized_beats_plain_on_winkler_score(self):
        est, act, spread, _ = _sample(6000, seed=6, spread_effect=1.0)
        cal, test = slice(0, 3000), slice(3000, None)
        e = np.log(act[test] / est[test])
        plain = ci.ConformalRegressor().fit(est[cal], act[cal])
        norm = ci.ConformalRegressor(random_state=0).fit(
            est[cal], act[cal], spread=spread[cal]
        )
        _, bp = plain.predict(est[test], alpha=0.2)
        _, bn = norm.predict(est[test], alpha=0.2, spread=spread[test])
        wp = ci.winkler_score(
            e, np.log(bp[:, 0] / est[test]), np.log(bp[:, 1] / est[test]), 0.2
        )
        wn = ci.winkler_score(
            e, np.log(bn[:, 0] / est[test]), np.log(bn[:, 1] / est[test]), 0.2
        )
        assert wn.mean() < wp.mean()

    def test_floor_keeps_sigma_positive(self):
        est, act, spread, _ = _sample(400, seed=7)
        model = ci.ConformalRegressor(random_state=0).fit(est, act, spread=spread)
        _, b = model.predict([100.0], alpha=0.2, spread=[-50.0])
        assert np.isfinite(b).all() and b[0, 0] < 100.0 < b[0, 1]

    def test_random_state_makes_it_reproducible(self):
        est, act, spread, _ = _sample(400, seed=8)
        a = ci.ConformalRegressor(random_state=1).fit(est, act, spread=spread)
        b = ci.ConformalRegressor(random_state=1).fit(est, act, spread=spread)
        assert a.scale_[None] == b.scale_[None]

    def test_spread_required_at_predict(self):
        est, act, spread, _ = _sample(200)
        model = ci.ConformalRegressor().fit(est, act, spread=spread)
        with pytest.raises(ValueError, match="spread"):
            model.predict(est, alpha=0.2)

    def test_mondrian_and_normalized_together(self):
        scales = {"a": 0.5, "b": 2.0}
        est, act, spread, g = _sample(4000, seed=9, spread_effect=1.0, groups=scales)
        model = ci.ConformalRegressor(random_state=0).fit(
            est[:2000], act[:2000], groups=g[:2000], spread=spread[:2000]
        )
        assert set(model.scale_) == {"a", "b"}
        _, b = model.predict(
            est[2000:], alpha=0.2, groups=g[2000:], spread=spread[2000:]
        )
        cov = ci.interval_coverage(act[2000:], b[:, 0], b[:, 1], groups=g[2000:])
        assert_allclose(cov.to_numpy(), 0.8, atol=0.05)

    def test_bad_scale_fraction(self):
        est, act, spread, _ = _sample(200)
        with pytest.raises(ValueError, match="scale_fraction"):
            ci.ConformalRegressor(scale_fraction=1.0).fit(est, act, spread=spread)


class _Multiplier(BaseEstimator):
    """A toy investval estimator: value = factor x area."""

    def __init__(self, factor=1.0):
        self.factor = factor

    def fit(self, X, y):
        X = np.asarray(X, dtype=float).reshape(len(y), -1)
        self.factor_ = float(np.median(np.asarray(y) / X[:, 0]))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float).reshape(-1, 1) if np.ndim(X) == 1 else X
        return self.factor_ * np.asarray(X, dtype=float)[:, 0]


class TestWrapping:
    def test_wraps_an_investval_estimator(self):
        rng = np.random.default_rng(0)
        area = rng.uniform(10, 30, 3000)
        price = 100.0 * area * np.exp(rng.normal(0, 0.2, 3000))
        X = area.reshape(-1, 1)
        base = _Multiplier().fit(X[:1000], price[:1000])
        model = ci.ConformalRegressor(base).fit(X[1000:2000], price[1000:2000])
        point, b = model.predict(X[2000:], alpha=0.1)
        assert_allclose(point, base.predict(X[2000:]))
        assert ci.interval_coverage(price[2000:], b[:, 0], b[:, 1]) == pytest.approx(
            0.9, abs=0.03
        )
        assert model.get_params()["estimator__factor"] == 1.0

    def test_wraps_a_scikit_learn_pipeline(self):
        sklearn = pytest.importorskip("sklearn")
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.linear_model import LinearRegression

        rng = np.random.default_rng(1)
        X = pd.DataFrame({"area": rng.uniform(10, 30, 3000)})
        y = np.exp(np.log(100.0) + np.log(X["area"]) + rng.normal(0, 0.2, 3000))
        base = TransformedTargetRegressor(
            LinearRegression(), func=np.log, inverse_func=np.exp
        ).fit(np.log(X[:1000]), y[:1000])
        model = ci.ConformalRegressor(base).fit(np.log(X[1000:2000]), y[1000:2000])
        _, b = model.predict(np.log(X[2000:]), alpha=0.2)
        assert isinstance(b, pd.DataFrame)
        assert list(b.index) == list(X.index[2000:])
        cov = ci.interval_coverage(y[2000:], b["lower"], b["upper"])
        assert cov == pytest.approx(0.8, abs=0.03)
        assert sklearn.base.clone(model).get_params()["estimator"] is not base

    def test_split_inside_fit_works_with_cross_validation(self):
        """With calibration_size, fit trains a clone and calibrates on the rest."""
        pytest.importorskip("sklearn")
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import cross_val_score

        rng = np.random.default_rng(2)
        X = rng.uniform(10, 30, (2000, 1))
        y = 100.0 * X[:, 0] * np.exp(rng.normal(0, 0.1, 2000))
        base = LinearRegression()
        model = ci.ConformalRegressor(base, calibration_size=0.5, random_state=0)
        model.fit(X, y)
        assert model.estimator_ is not base and model.n_calibration_ == 1000
        assert not hasattr(base, "coef_")
        scores = cross_val_score(model, X, y, cv=3)
        assert scores.shape == (3,) and np.all(scores > 0.8)

    def test_calibration_size_needs_an_estimator(self):
        with pytest.raises(ValueError, match="calibration_size"):
            ci.ConformalRegressor(calibration_size=0.5).fit([1.0] * 40, [1.0] * 40)
