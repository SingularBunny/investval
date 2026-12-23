from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from scipy import stats

import investval as iv
from investval import risk
from investval.base import clone
from investval.cost_of_capital import capm_cost_of_equity
from investval.exceptions import InvalidInputWarning, NotFittedError

# Review questions of ch. 4 (pp. 134-140, Russian ed.). The book prints the
# data but no answers, so the tests below check them against independent
# hand or NumPy calculations; only the numbers printed in the text of the
# chapter are marked ``book``.
MSFT_PRICES = [1.20, 2.09, 4.64, 5.34, 5.05, 7.64, 10.97, 20.66, 32.31, 69.34]
UNICOM_PRICES = [36.10, 33.60, 37.80, 30.90, 26.80, 24.80, 31.60, 28.50, 24.25, 35.60]
UNICOM_DIVIDENDS = [3.00, 3.00, 3.00, 2.30, 1.60, 1.60, 1.60, 1.60, 1.60, 1.60]
SCIENTIFIC_ATLANTA = np.array(
    [80.95, -47.37, 31.00, 132.44, 32.02, 25.37, -28.57, 0.00, 11.67, 36.19]
)
ATT = np.array([58.26, -33.79, 29.88, 30.35, 2.94, -4.29, 28.86, -6.36, 48.64, 23.55])
MARKET = np.array([31.49, -3.17, 30.57, 7.58, 10.36, 2.55, 37.57, 22.68, 33.10, 28.32])

POLICIES = ["nan", "warn"]


def _under_policy(policy, func, *args, **kwargs):
    """Call ``func`` under a non-raising policy, checking the warning."""
    with iv.config_context(invalid=policy):
        if policy == "warn":
            with pytest.warns(InvalidInputWarning):
                return func(*args, **kwargs)
        return func(*args, **kwargs)


# ---------------------------------------------------------------------------
# Returns and their distribution
# ---------------------------------------------------------------------------


class TestHoldingPeriodReturns:
    def test_prices_only(self):
        # Review question 1 (p. 134, Russian ed.): Microsoft paid no dividends.
        out = risk.holding_period_returns(MSFT_PRICES)
        assert out.shape == (9,)
        assert out[0] == pytest.approx(2.09 / 1.20 - 1.0)
        assert out[-1] == pytest.approx(69.34 / 32.31 - 1.0)

    def test_with_dividends(self):
        # Review question 2 (pp. 134-135, Russian ed.): Unicom, 1990 return
        # = (33.60 + 3.00 - 36.10) / 36.10.
        out = risk.holding_period_returns(UNICOM_PRICES, UNICOM_DIVIDENDS)
        assert out[0] == pytest.approx((33.60 + 3.00 - 36.10) / 36.10)
        assert out[-1] == pytest.approx((35.60 + 1.60 - 24.25) / 24.25)

    def test_series_keeps_labels(self):
        prices = pd.Series(MSFT_PRICES, index=range(1989, 1999), name="MSFT")
        out = risk.holding_period_returns(prices)
        assert isinstance(out, pd.Series)
        assert list(out.index) == list(range(1990, 1999))
        assert out.name == "MSFT"

    def test_dividends_align_on_labels(self):
        years = list(range(1989, 1999))
        prices = pd.Series(UNICOM_PRICES, index=years)
        dividends = pd.Series(UNICOM_DIVIDENDS, index=years)[::-1]  # reversed order
        out = risk.holding_period_returns(prices, dividends)
        expected = risk.holding_period_returns(UNICOM_PRICES, UNICOM_DIVIDENDS)
        assert_allclose(out.to_numpy(), expected)

    def test_dataframe_and_two_dimensional_arrays(self):
        frame = pd.DataFrame(
            {"MSFT": MSFT_PRICES, "UCM": UNICOM_PRICES}, index=range(1989, 1999)
        )
        out = risk.holding_period_returns(frame)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["MSFT", "UCM"]
        assert out.shape == (9, 2)
        arr = risk.holding_period_returns(frame.to_numpy())
        assert_allclose(arr, out.to_numpy())

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="at least two"):
            risk.holding_period_returns([1.0])
        with pytest.raises(ValueError, match="same shape"):
            risk.holding_period_returns([1.0, 2.0, 3.0], [0.1, 0.1])
        with pytest.raises(TypeError):
            risk.holding_period_returns(["a", "b"])
        frame = pd.DataFrame({"x": [1.0, 2.0]})
        with pytest.raises(ValueError, match="same kind"):
            risk.holding_period_returns(frame, pd.Series([0.0, 0.1]))

    def test_nonpositive_price(self):
        with pytest.raises(ValueError, match="prices must be positive"):
            risk.holding_period_returns([1.0, 0.0, 2.0])

    @pytest.mark.parametrize("policy", POLICIES)
    def test_nonpositive_price_policies(self, policy):
        out = _under_policy(policy, risk.holding_period_returns, [1.0, 0.0, 2.0])
        assert out[0] == pytest.approx(-1.0)
        assert np.isnan(out[1])


class TestReturnMoments:
    def test_probability_distribution(self):
        res = risk.return_moments([-0.10, 0.05, 0.30], [0.25, 0.50, 0.25])
        assert res.expected_return == pytest.approx(0.075)
        assert res.variance == pytest.approx(0.020625)
        assert res.standard_deviation == pytest.approx(math.sqrt(0.020625))
        # 0.25 * (-0.175)**3 + 0.5 * (-0.025)**3 + 0.25 * 0.225**3
        third = 0.25 * (-0.175) ** 3 + 0.5 * (-0.025) ** 3 + 0.25 * 0.225**3
        assert res.skewness == pytest.approx(third / 0.020625**1.5)
        fourth = 0.25 * 0.175**4 + 0.5 * 0.025**4 + 0.25 * 0.225**4
        assert res.excess_kurtosis == pytest.approx(fourth / 0.020625**2 - 3.0)
        assert res.n_observations == 3

    def test_riskless_investment(self):
        # Figure 4.1 (p. 105, Russian ed.): a one-year T-bill bought to yield
        # 5 % returns 5 % with probability one.
        res = risk.return_moments([0.05], [1.0])
        assert res.expected_return == pytest.approx(0.05)
        assert res.variance == 0.0
        assert np.isnan(res.skewness)

    def test_historical_sample_matches_numpy_and_scipy(self):
        returns = risk.holding_period_returns(MSFT_PRICES)
        res = risk.return_moments(returns)
        assert res.expected_return == pytest.approx(np.mean(returns))
        assert res.variance == pytest.approx(np.var(returns, ddof=1))
        assert res.standard_deviation == pytest.approx(np.std(returns, ddof=1))
        assert res.skewness == pytest.approx(stats.skew(returns, bias=False))
        assert res.excess_kurtosis == pytest.approx(
            stats.kurtosis(returns, fisher=True, bias=False)
        )
        assert type(res.expected_return) is float

    def test_small_samples_give_nan_higher_moments(self):
        res = risk.return_moments([0.1, 0.2, 0.4])
        assert np.isfinite(res.skewness)
        assert np.isnan(res.excess_kurtosis)
        res = risk.return_moments([0.1, 0.2])
        assert np.isnan(res.skewness)

    @given(st.lists(st.floats(-0.9, 2.0), min_size=2, max_size=30))
    def test_equal_probabilities_give_population_moments(self, values):
        n = len(values)
        res = risk.return_moments(values, np.full(n, 1.0 / n))
        assert res.expected_return == pytest.approx(np.mean(values), abs=1e-12)
        assert res.variance == pytest.approx(np.var(values), abs=1e-12)

    def test_dataframe_gives_series_per_asset(self):
        frame = pd.DataFrame({"SA": SCIENTIFIC_ATLANTA, "T": ATT}) / 100.0
        res = risk.return_moments(frame)
        assert isinstance(res.expected_return, pd.Series)
        assert list(res.variance.index) == ["SA", "T"]
        assert res.variance["T"] == pytest.approx(np.var(ATT / 100.0, ddof=1))
        arr = risk.return_moments(frame.to_numpy())
        assert_allclose(arr.standard_deviation, res.standard_deviation.to_numpy())

    def test_probabilities_with_columns(self):
        values = np.array([[0.1, 0.0], [0.3, 0.2]])
        res = risk.return_moments(values, [0.5, 0.5])
        assert_allclose(res.expected_return, [0.2, 0.1])
        assert_allclose(res.variance, [0.01, 0.01])

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="at least two"):
            risk.return_moments([0.1])
        with pytest.raises(ValueError, match="one value per observation"):
            risk.return_moments([0.1, 0.2], [1.0])

    def test_probabilities_must_sum_to_one(self):
        with pytest.raises(ValueError, match="sum to 1"):
            risk.return_moments([0.1, 0.2], [0.5, 0.6])
        with pytest.raises(ValueError, match="sum to 1"):
            risk.return_moments([0.1, 0.2], [1.5, -0.5])

    @pytest.mark.parametrize("policy", POLICIES)
    def test_probabilities_policies(self, policy):
        res = _under_policy(policy, risk.return_moments, [0.1, 0.2], [0.5, 0.6])
        assert np.isnan(res.expected_return) and np.isnan(res.variance)


class TestExceedanceProbability:
    @pytest.mark.book
    def test_normal_book(self):
        # Ch. 4, "Fat tails and power law distributions" (p. 121, Russian
        # ed.): with a mean of 10 % and a standard deviation of 15 %, a return
        # above 40 % occurs once in 44 years, above 55 % once in 740 years and
        # above 85 % once in 3.5 million years under a normal distribution.
        years = 1.0 / risk.exceedance_probability_normal(
            np.array([0.40, 0.55, 0.85]), 0.10, 0.15
        )
        assert years[0] == pytest.approx(44.0, abs=0.5)
        # 1 / P(Z > 3) = 740.8: the book truncates instead of rounding.
        assert years[1] == pytest.approx(740.0, rel=2e-3)
        assert years[2] / 1e6 == pytest.approx(3.5, abs=0.05)

    @pytest.mark.book
    def test_power_law_book(self):
        # Same section (p. 121, Russian ed.): with an exponent of two, a return
        # above 25 % once in 6 years gives above 50 % once in 24 years and
        # above 100 % once in 96 years.
        p = risk.exceedance_probability_power_law(
            [0.25, 0.50, 1.00],
            2.0,
            reference_threshold=0.25,
            reference_probability=1 / 6,
        )
        assert_allclose(1.0 / p, [6.0, 24.0, 96.0])

    @given(st.floats(-0.5, 0.5), st.floats(0.0, 1.0), st.floats(0.01, 1.0))
    def test_normal_symmetry(self, mean, distance, sd):
        above = risk.exceedance_probability_normal(mean + distance, mean, sd)
        below = risk.exceedance_probability_normal(mean - distance, mean, sd)
        assert above + below == pytest.approx(1.0)

    @given(st.floats(0.01, 5.0), st.floats(0.1, 4.0))
    def test_power_law_doubling(self, threshold, exponent):
        p1 = risk.exceedance_probability_power_law(threshold * 2, exponent, 1e-3, 1.0)
        p2 = risk.exceedance_probability_power_law(threshold * 4, exponent, 1e-3, 1.0)
        assert p2 / p1 == pytest.approx(2.0**-exponent)

    def test_series(self):
        thresholds = pd.Series([0.40, 0.55], index=["2 sd", "3 sd"])
        out = risk.exceedance_probability_normal(thresholds, 0.10, 0.15)
        assert list(out.index) == ["2 sd", "3 sd"]
        out = risk.exceedance_probability_power_law(thresholds, 2.0, 0.25, 1 / 6)
        assert list(out.index) == ["2 sd", "3 sd"]

    def test_broadcasting(self):
        out = risk.exceedance_probability_normal(
            np.array([0.2, 0.4]), 0.10, np.array([[0.1], [0.2], [0.3]])
        )
        assert out.shape == (3, 2)

    def test_invalid_normal(self):
        with pytest.raises(ValueError, match="standard_deviation must be positive"):
            risk.exceedance_probability_normal(0.4, 0.1, 0.0)

    @pytest.mark.parametrize("policy", POLICIES)
    def test_invalid_normal_policies(self, policy):
        out = _under_policy(
            policy, risk.exceedance_probability_normal, 0.4, 0.1, np.array([0.1, -0.1])
        )
        assert np.isfinite(out[0]) and np.isnan(out[1])

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            ((-0.1, 2.0, 0.25, 0.1), "must be positive"),
            ((0.5, 0.0, 0.25, 0.1), "exponent must be positive"),
            ((0.5, 2.0, 0.25, 1.5), "reference_probability"),
            ((0.1, 2.0, 0.25, 0.9), "below the power-law tail"),
        ],
    )
    def test_invalid_power_law(self, args, message):
        with pytest.raises(ValueError, match=message):
            risk.exceedance_probability_power_law(*args)

    @pytest.mark.parametrize("policy", POLICIES)
    def test_invalid_power_law_policies(self, policy):
        out = _under_policy(
            policy,
            risk.exceedance_probability_power_law,
            np.array([0.5, 0.5]),
            np.array([2.0, -1.0]),
            0.25,
            0.1,
        )
        assert out[0] == pytest.approx(0.025) and np.isnan(out[1])


# ---------------------------------------------------------------------------
# Diversification and portfolios
# ---------------------------------------------------------------------------


class TestPortfolios:
    def test_two_assets_review_question_5(self):
        # Review question 5 (p. 136, Russian ed.): 60 % Coca-Cola (25 %, sd
        # 36 %) and 40 % Texas Utilities (12 %, sd 22 %), correlation 0.28.
        assert risk.portfolio_expected_return([0.6, 0.4], [0.25, 0.12]) == (
            pytest.approx(0.198)
        )
        variance = risk.two_asset_portfolio_variance(0.6, 0.36, 0.22, 0.28)
        expected = 0.36 * 0.36**2 + 0.16 * 0.22**2 + 2 * 0.6 * 0.4 * 0.28 * 0.36 * 0.22
        assert variance == pytest.approx(expected)
        assert math.sqrt(variance) == pytest.approx(0.2550, abs=5e-5)

    def test_correlation_grid_review_question_6(self):
        # Review question 6 (pp. 136-137, Russian ed.): 50 % Times Mirror (sd
        # 25 %), 50 % Unilever (sd 40 %), correlation from -1 to +1 by 0.2.
        rho = np.linspace(-1.0, 1.0, 11)
        out = risk.two_asset_portfolio_variance(0.5, 0.25, 0.40, rho)
        assert out.shape == (11,)
        assert out[0] == pytest.approx((0.5 * 0.25 - 0.5 * 0.40) ** 2)
        assert out[-1] == pytest.approx((0.5 * 0.25 + 0.5 * 0.40) ** 2)
        assert np.all(np.diff(out) > 0)  # diversification gains fall with rho

    def test_three_assets_review_question_7(self):
        # Review question 7 (p. 137, Russian ed.): Sony, Tesoro, Storage Tech.
        sd = np.array([0.23, 0.27, 0.50])
        corr = np.array([[1.0, -0.15, 0.20], [-0.15, 1.0, -0.25], [0.20, -0.25, 1.0]])
        weights = np.full(3, 1 / 3)
        expected = sum(
            weights[i] * weights[j] * corr[i, j] * sd[i] * sd[j]
            for i in range(3)
            for j in range(3)
        )
        cov = risk.covariance_matrix(sd, corr)
        assert risk.portfolio_variance(weights, cov) == pytest.approx(expected)
        assert math.sqrt(expected) == pytest.approx(0.1931, abs=5e-5)
        assert risk.portfolio_expected_return(weights, [0.11, 0.09, 0.16]) == (
            pytest.approx(0.12)
        )

    def test_two_asset_review_question_4(self):
        # Review question 4 (pp. 135-136, Russian ed.): gold (8 %, sd 25 %) and
        # stocks (20 %, sd 22 %), correlation -0.4, half in each.
        variance = risk.two_asset_portfolio_variance(0.5, 0.25, 0.22, -0.4)
        assert math.sqrt(variance) == pytest.approx(math.sqrt(0.016725))
        assert variance < min(0.25**2, 0.22**2)  # below either asset

    def test_riskless_asset_combination_review_question_9(self):
        # Review question 9 (p. 137, Russian ed.): move $200,000 of $1 million
        # from the index fund (12 %, sd 25 %) into T-bills at 5 %.
        assert risk.portfolio_expected_return([0.8, 0.2], [0.12, 0.05]) == (
            pytest.approx(0.106)
        )
        variance = risk.two_asset_portfolio_variance(0.8, 0.25, 0.0, 0.0)
        assert math.sqrt(variance) == pytest.approx(0.20)

    def test_market_variance_after_adding_an_asset(self):
        # Ch. 4, "Measuring non-diversifiable risk" (p. 114, Russian ed.): the
        # variance of the market after adding asset i at weight w_i.
        w, var_i, var_m, cov_im = 0.01, 0.16, 0.04, 0.05
        rho = cov_im / math.sqrt(var_i * var_m)
        out = risk.two_asset_portfolio_variance(
            w, math.sqrt(var_i), math.sqrt(var_m), rho
        )
        assert out == pytest.approx(
            w**2 * var_i + (1 - w) ** 2 * var_m + 2 * w * (1 - w) * cov_im
        )

    @given(
        st.floats(-1.0, 2.0),
        st.floats(0.0, 1.0),
        st.floats(0.0, 1.0),
        st.floats(-1.0, 1.0),
    )
    def test_general_formula_matches_two_asset_formula(self, w, sa, sb, rho):
        cov = risk.covariance_matrix([sa, sb], rho)
        general = risk.portfolio_variance([w, 1 - w], cov)
        assert general == pytest.approx(
            risk.two_asset_portfolio_variance(w, sa, sb, rho), abs=1e-12
        )

    def test_covariance_matrix_labels(self):
        sd = pd.Series({"A": 0.2, "B": 0.3})
        corr = pd.DataFrame(
            [[1.0, 0.5], [0.5, 1.0]], index=["B", "A"], columns=["B", "A"]
        )
        cov = risk.covariance_matrix(sd, corr)
        assert list(cov.index) == ["B", "A"]
        assert cov.loc["A", "A"] == pytest.approx(0.04)
        assert cov.loc["A", "B"] == pytest.approx(0.5 * 0.2 * 0.3)
        from_series = risk.covariance_matrix(sd, 0.5)
        assert list(from_series.columns) == ["A", "B"]

    def test_pandas_weights_align_with_covariance(self):
        cov = risk.covariance_matrix(
            pd.Series({"A": 0.2, "B": 0.3}), 0.5
        )  # DataFrame labelled A, B
        weights = pd.Series({"B": 0.75, "A": 0.25})
        expected = risk.two_asset_portfolio_variance(0.25, 0.2, 0.3, 0.5)
        assert risk.portfolio_variance(weights, cov) == pytest.approx(expected)
        er = risk.portfolio_expected_return(weights, pd.Series({"A": 0.1, "B": 0.2}))
        assert er == pytest.approx(0.25 * 0.1 + 0.75 * 0.2)

    def test_several_portfolios(self):
        cov = risk.covariance_matrix(pd.Series({"A": 0.2, "B": 0.3}), 0.0)
        weights = pd.DataFrame(
            {"A": [1.0, 0.5], "B": [0.0, 0.5]}, index=["all A", "half"]
        )
        out = risk.portfolio_variance(weights, cov)
        assert list(out.index) == ["all A", "half"]
        assert out["half"] == pytest.approx(0.25 * 0.04 + 0.25 * 0.09)
        returns = risk.portfolio_expected_return(
            weights, pd.Series({"A": 0.1, "B": 0.2})
        )
        assert list(returns.index) == ["all A", "half"]
        arr = risk.portfolio_variance(weights.to_numpy(), cov.to_numpy())
        assert_allclose(arr, out.to_numpy())

    def test_label_and_shape_mismatches(self):
        cov = risk.covariance_matrix(pd.Series({"A": 0.2, "B": 0.3}), 0.0)
        with pytest.raises(ValueError, match="same labels"):
            risk.portfolio_variance(pd.Series({"A": 0.5, "C": 0.5}), cov)
        with pytest.raises(ValueError, match="square"):
            risk.portfolio_variance([0.5, 0.5], np.ones((2, 3)))
        with pytest.raises(ValueError, match="symmetric"):
            risk.portfolio_variance([0.5, 0.5], np.array([[1.0, 0.2], [0.1, 1.0]]))
        with pytest.raises(ValueError, match="elements"):
            risk.portfolio_expected_return([0.5, 0.5], [0.1, 0.2, 0.3])
        with pytest.raises(ValueError, match="symmetric"):
            risk.covariance_matrix([0.1, 0.2], [[1.0, 0.3], [0.2, 1.0]])
        with pytest.raises(ValueError, match="scalar correlation"):
            risk.covariance_matrix([0.1, 0.2, 0.3], 0.5)
        with pytest.raises(ValueError, match="shape"):
            risk.covariance_matrix([0.1, 0.2, 0.3], np.eye(2))

    def test_invalid_correlation(self):
        with pytest.raises(ValueError, match=r"correlation must lie in \[-1, 1\]"):
            risk.two_asset_portfolio_variance(0.5, 0.2, 0.3, 1.2)
        with pytest.raises(ValueError, match="ones on the diagonal"):
            risk.covariance_matrix([0.1, 0.2], [[1.0, 1.5], [1.5, 1.0]])
        with pytest.raises(ValueError, match="non-negative"):
            risk.two_asset_portfolio_variance(0.5, -0.2, 0.3, 0.2)

    @pytest.mark.parametrize("policy", POLICIES)
    def test_invalid_correlation_policies(self, policy):
        out = _under_policy(
            policy,
            risk.two_asset_portfolio_variance,
            0.5,
            0.2,
            0.3,
            np.array([0.2, 1.2]),
        )
        assert np.isfinite(out[0]) and np.isnan(out[1])
        cov = _under_policy(policy, risk.covariance_matrix, [0.1, -0.2], 0.5)
        assert cov[0, 0] == pytest.approx(0.01)
        assert np.isnan(cov[0, 1]) and np.isnan(cov[1, 1])

    def test_not_positive_semidefinite(self):
        bad = np.array([[1.0, 2.0], [2.0, 1.0]])
        with pytest.raises(ValueError, match="positive semi-definite"):
            risk.portfolio_variance([0.5, -0.5], bad)

    @pytest.mark.parametrize("policy", POLICIES)
    def test_not_positive_semidefinite_policies(self, policy):
        bad = np.array([[1.0, 2.0], [2.0, 1.0]])
        weights = np.array([[0.5, 0.5], [0.5, -0.5]])
        out = _under_policy(policy, risk.portfolio_variance, weights, bad)
        assert out[0] == pytest.approx(1.5) and np.isnan(out[1])


class TestDiversification:
    def test_review_question_8(self):
        # Review question 8 (p. 137, Russian ed.): average variance 50, average
        # covariance 10, portfolios of 5, 10, 20, 50 and 100 securities.
        n = np.array([5, 10, 20, 50, 100])
        out = risk.equally_weighted_portfolio_variance(n, 50.0, 10.0)
        assert_allclose(out, [18.0, 14.0, 12.0, 10.8, 10.4])
        # The variance can never fall below the average covariance; it is 10 %
        # above that floor with 40 securities.
        assert risk.equally_weighted_portfolio_variance(40, 50.0, 10.0) == (
            pytest.approx(11.0)
        )

    @given(st.floats(0.0, 1.0), st.floats(-0.1, 0.5))
    def test_limits(self, variance, covariance):
        assert risk.equally_weighted_portfolio_variance(1, variance, covariance) == (
            pytest.approx(variance)
        )
        assert risk.equally_weighted_portfolio_variance(
            1e12, variance, covariance
        ) == pytest.approx(covariance, abs=1e-11)

    def test_matches_portfolio_variance(self):
        n, var, cov = 4, 0.09, 0.02
        matrix = np.full((n, n), cov) + np.eye(n) * (var - cov)
        assert risk.portfolio_variance(np.full(n, 1 / n), matrix) == pytest.approx(
            risk.equally_weighted_portfolio_variance(n, var, cov)
        )

    def test_series(self):
        n = pd.Series([1, 10], index=["one", "ten"])
        out = risk.equally_weighted_portfolio_variance(n, 0.09, 0.01)
        assert list(out.index) == ["one", "ten"]

    def test_invalid(self):
        with pytest.raises(ValueError, match="n_assets"):
            risk.equally_weighted_portfolio_variance(0, 0.09, 0.01)

    @pytest.mark.parametrize("policy", POLICIES)
    def test_invalid_policies(self, policy):
        out = _under_policy(
            policy,
            risk.equally_weighted_portfolio_variance,
            np.array([2, 0]),
            0.09,
            0.01,
        )
        assert np.isfinite(out[0]) and np.isnan(out[1])


# ---------------------------------------------------------------------------
# Market risk: beta
# ---------------------------------------------------------------------------


class TestBeta:
    def test_review_question_11(self):
        # Review question 11 (p. 138, Russian ed.): Scientific Atlanta against
        # the market, 1989-1998. Beta = covariance / variance of the market,
        # the slope of the least-squares line.
        cov = np.cov(SCIENTIFIC_ATLANTA, MARKET)[0, 1]
        beta = risk.beta_from_covariance(cov, np.var(MARKET, ddof=1))
        slope = np.polyfit(MARKET, SCIENTIFIC_ATLANTA, 1)[0]
        assert beta == pytest.approx(slope)

    def test_market_and_riskless_asset(self):
        # Ch. 4 (p. 114, Russian ed.): the market has a beta of one, a riskless
        # asset a beta of zero.
        assert risk.beta_from_covariance(0.04, 0.04) == pytest.approx(1.0)
        assert risk.beta_from_covariance(0.0, 0.04) == 0.0

    def test_series(self):
        cov = pd.Series({"x": 0.02, "y": 0.06})
        out = risk.beta_from_covariance(cov, 0.04)
        assert list(out.index) == ["x", "y"]
        assert out["y"] == pytest.approx(1.5)

    def test_invalid(self):
        with pytest.raises(ValueError, match="market_variance must be positive"):
            risk.beta_from_covariance(0.02, 0.0)

    @pytest.mark.parametrize("policy", POLICIES)
    def test_invalid_policies(self, policy):
        out = _under_policy(
            policy, risk.beta_from_covariance, 0.02, np.array([0.04, -0.01])
        )
        assert out[0] == pytest.approx(0.5) and np.isnan(out[1])

    @pytest.mark.book
    def test_portfolio_beta_arbitrage_example(self):
        # Ch. 4, "Expected returns and betas" (p. 117, Russian ed.): half in
        # portfolio A (beta 2.0, 20 %) and half in B (beta 1.0, 12 %) gives a
        # beta of 1.5 and an expected return of 16 %, so portfolio C (beta 1.5,
        # 14 %) offers an arbitrage of 2 %.
        weights = [0.5, 0.5]
        assert risk.portfolio_beta(weights, [2.0, 1.0]) == pytest.approx(1.5)
        replicated = risk.portfolio_expected_return(weights, [0.20, 0.12])
        assert replicated == pytest.approx(0.16, abs=5e-3)
        assert replicated - 0.14 == pytest.approx(0.02, abs=5e-3)

    def test_portfolio_factor_betas(self):
        # Ch. 4 (p. 117, Russian ed.): portfolio factor betas are the weighted
        # averages of the assets' factor betas.
        betas = pd.DataFrame({"f1": [1.0, 2.0], "f2": [0.5, -0.5]}, index=["a", "b"])
        weights = pd.Series({"b": 0.25, "a": 0.75})
        out = risk.portfolio_beta(weights, betas)
        assert list(out.index) == ["f1", "f2"]
        assert out["f1"] == pytest.approx(1.25)
        assert out["f2"] == pytest.approx(0.25)
        arr = risk.portfolio_beta(
            np.array([[1.0, 0.0], [0.75, 0.25]]), betas.to_numpy()
        )
        assert arr.shape == (2, 2)


class TestRiskDecomposition:
    def test_review_question_12(self):
        # Review question 12 (p. 138, Russian ed.): United Airlines, beta 1.5,
        # sd 66 %, market sd 22 %.
        res = risk.risk_decomposition(1.5, 0.66, 0.22)
        assert res.correlation == pytest.approx(0.5)
        assert res.market_risk_share == pytest.approx(0.25)
        assert res.systematic_variance == pytest.approx(1.5**2 * 0.22**2)
        assert res.firm_specific_variance == pytest.approx(0.66**2 - 1.5**2 * 0.22**2)

    @given(st.floats(-2.0, 3.0), st.floats(0.05, 1.0))
    def test_components_add_up(self, beta, market_sd):
        sd = abs(beta) * market_sd + 0.1
        res = risk.risk_decomposition(beta, sd, market_sd)
        assert res.systematic_variance + res.firm_specific_variance == pytest.approx(
            res.total_variance
        )
        assert res.correlation**2 == pytest.approx(res.market_risk_share)

    def test_series(self):
        betas = pd.Series({"UAL": 1.5, "KO": 0.6})
        res = risk.risk_decomposition(betas, pd.Series({"UAL": 0.66, "KO": 0.2}), 0.22)
        assert list(res.correlation.index) == ["UAL", "KO"]

    def test_inconsistent_inputs(self):
        with pytest.raises(ValueError, match="cannot exceed"):
            risk.risk_decomposition(2.0, 0.3, 0.2)
        with pytest.raises(ValueError, match="must be positive"):
            risk.risk_decomposition(1.0, 0.0, 0.2)

    @pytest.mark.parametrize("policy", POLICIES)
    def test_inconsistent_inputs_policies(self, policy):
        res = _under_policy(
            policy, risk.risk_decomposition, np.array([1.0, 2.0]), 0.3, 0.2
        )
        assert np.isfinite(res.correlation[0]) and np.isnan(res.correlation[1])
        assert np.isnan(res.firm_specific_variance[1])


# ---------------------------------------------------------------------------
# Models of expected returns
# ---------------------------------------------------------------------------


class TestFactorModels:
    def test_review_question_13(self):
        # Review question 13 (pp. 138-139, Russian ed.): Bethlehem Steel, five
        # factors, risk-free rate 5 %.
        betas = [1.2, 0.6, 1.5, 2.2, 0.5]
        premiums = [0.025, 0.015, 0.010, 0.008, 0.012]
        out = risk.factor_model_expected_return(0.05, betas, premiums)
        assert out == pytest.approx(0.05 + 0.03 + 0.009 + 0.015 + 0.0176 + 0.006)
        # and with the CAPM: beta 1.1, market premium 5 %.
        assert capm_cost_of_equity(0.05, 1.1, 0.05) == pytest.approx(0.105)

    @given(st.floats(0.0, 0.1), st.floats(-1.0, 3.0), st.floats(0.0, 0.1))
    def test_capm_is_the_one_factor_case(self, rf, beta, erp):
        # Ch. 4 (p. 118, Russian ed.): the CAPM is the APM with one factor,
        # the market portfolio.
        assert risk.factor_model_expected_return(rf, [beta], [erp]) == pytest.approx(
            capm_cost_of_equity(rf, beta, erp)
        )

    def test_dataframe_of_firms(self):
        betas = pd.DataFrame(
            {"market": [1.0, 1.2], "smb": [0.3, -0.2], "hml": [0.1, 0.4]},
            index=["small value", "large growth"],
        )
        premiums = pd.Series({"hml": 0.04, "market": 0.05, "smb": 0.03})
        out = risk.factor_model_expected_return(0.03, betas, premiums)
        assert list(out.index) == ["small value", "large growth"]
        assert out["small value"] == pytest.approx(0.03 + 0.05 + 0.009 + 0.004)
        arr = risk.factor_model_expected_return(
            np.array([0.03, 0.04]), betas.to_numpy(), premiums[betas.columns].to_numpy()
        )
        assert_allclose(arr, out.to_numpy() + np.array([0.0, 0.01]))

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            risk.factor_model_expected_return(0.03, [1.0], [[0.05]])
        with pytest.raises(ValueError, match="same labels"):
            risk.factor_model_expected_return(
                0.03, pd.Series({"a": 1.0}), pd.Series({"b": 0.05})
            )

    def test_composite_cost_of_equity(self):
        # Ch. 4, "Regression or proxy models" (p. 125, Russian ed.): CAPM
        # plus a small-cap premium.
        assert risk.composite_cost_of_equity(0.03, 1.2, 0.05, 0.02) == (
            pytest.approx(0.11)
        )

    @given(st.floats(0.0, 0.1), st.floats(-1.0, 3.0), st.floats(0.0, 0.1))
    def test_composite_without_premium_is_capm(self, rf, beta, erp):
        assert risk.composite_cost_of_equity(rf, beta, erp, 0.0) == pytest.approx(
            capm_cost_of_equity(rf, beta, erp)
        )

    def test_composite_series(self):
        premiums = pd.Series({"micro": 0.04, "large": 0.0})
        out = risk.composite_cost_of_equity(0.03, 1.0, 0.05, premiums)
        assert list(out.index) == ["micro", "large"]


class TestFamaFrench:
    @pytest.mark.book
    def test_defaults_are_the_book_coefficients(self):
        # Ch. 4, "Regression or proxy models" (p. 124, Russian ed.): expected
        # monthly return = 1.77 % - 0.11 ln(market value in $ million)
        # + 0.35 ln(book / price). A firm with a market value of $1 million and
        # a book-to-price ratio of one earns the intercept.
        assert risk.fama_french_expected_return(1.0, 1.0) == pytest.approx(0.0177)
        e = math.e
        assert risk.fama_french_expected_return(e, 1.0) == pytest.approx(0.0166)
        assert risk.fama_french_expected_return(1.0, e) == pytest.approx(0.0212)

    def test_lucent_review_question_15(self):
        # Review question 15 (pp. 139-140, Russian ed.): Lucent, market value
        # $180 billion, book value $73.5 billion.
        monthly = 0.0177 - 0.0011 * math.log(180_000.0) + 0.0035 * math.log(73.5 / 180)
        out = risk.fama_french_expected_return(180_000.0, 73.5 / 180)
        assert out == pytest.approx(monthly)
        annual = risk.fama_french_expected_return(180_000.0, 73.5 / 180, annualize=True)
        assert annual == pytest.approx((1 + monthly) ** 12 - 1)

    def test_size_and_value_effects(self):
        small, large = risk.fama_french_expected_return(np.array([100.0, 1e5]), 1.0)
        assert small > large
        growth, value = risk.fama_french_expected_return(1e3, np.array([0.3, 2.0]))
        assert value > growth

    def test_series(self):
        mv = pd.Series({"x": 100.0, "y": 1000.0})
        out = risk.fama_french_expected_return(mv, 0.5)
        assert list(out.index) == ["x", "y"]

    def test_invalid(self):
        with pytest.raises(ValueError, match="must be positive"):
            risk.fama_french_expected_return(-1.0, 0.5)

    @pytest.mark.parametrize("policy", POLICIES)
    def test_invalid_policies(self, policy):
        out = _under_policy(
            policy, risk.fama_french_expected_return, 100.0, np.array([0.5, 0.0])
        )
        assert np.isfinite(out[0]) and np.isnan(out[1])


class TestFactorRegression:
    @staticmethod
    def _data(noise=0.01, n=120, seed=0):
        rng = np.random.default_rng(seed)
        factors = rng.normal(0.01, 0.04, size=(n, 3))
        returns = 0.002 + factors @ np.array([1.1, 0.4, -0.3])
        returns = returns + rng.normal(0.0, noise, size=n)
        return factors, returns

    def test_recovers_betas(self):
        X, y = self._data(noise=0.0)
        est = risk.FactorRegression().fit(X, y)
        assert_allclose(est.coef_, [1.1, 0.4, -0.3])
        assert est.intercept_ == pytest.approx(0.002)
        assert est.r2_ == pytest.approx(1.0)
        assert_allclose(est.coef_standard_error_, 0.0, atol=1e-10)

    def test_single_factor_matches_covariance_beta(self):
        # Review question 11 (p. 138, Russian ed.): the regression slope of
        # Scientific Atlanta on the market equals cov / var.
        est = risk.FactorRegression().fit(MARKET / 100, SCIENTIFIC_ATLANTA / 100)
        cov = np.cov(SCIENTIFIC_ATLANTA, MARKET)[0, 1]
        assert est.coef_[0] == pytest.approx(
            risk.beta_from_covariance(cov, np.var(MARKET, ddof=1))
        )

    def test_standard_errors_of_simple_regression(self):
        x, y = MARKET / 100, SCIENTIFIC_ATLANTA / 100
        est = risk.FactorRegression().fit(x.reshape(-1, 1), y)
        resid = y - est.predict(x.reshape(-1, 1))
        n = x.size
        s = math.sqrt(resid @ resid / (n - 2))
        sxx = np.sum((x - x.mean()) ** 2)
        assert est.residual_std_ == pytest.approx(s)
        assert est.coef_standard_error_[0] == pytest.approx(s / math.sqrt(sxx))
        assert est.intercept_standard_error_ == pytest.approx(
            s * math.sqrt(1 / n + x.mean() ** 2 / sxx)
        )
        assert est.score(x.reshape(-1, 1), y) == pytest.approx(est.r2_)

    def test_pandas_names_and_expected_return(self):
        X, y = self._data()
        frame = pd.DataFrame(X, columns=["market", "smb", "hml"])
        est = risk.FactorRegression().fit(frame, pd.Series(y))
        assert list(est.feature_names_in_) == ["market", "smb", "hml"]
        pred = est.predict(frame.iloc[:5])
        assert isinstance(pred, pd.Series)
        assert list(pred.index) == list(frame.index[:5])
        premiums = pd.Series({"hml": 0.04, "smb": 0.03, "market": 0.05})
        expected = 0.03 + est.coef_ @ np.array([0.05, 0.03, 0.04])
        assert est.expected_return(0.03, premiums) == pytest.approx(expected)
        assert est.expected_return(0.03, [0.05, 0.03, 0.04]) == pytest.approx(expected)
        with pytest.raises(ValueError, match="feature names"):
            est.predict(frame.rename(columns={"hml": "value"}))

    def test_without_intercept(self):
        X, y = self._data(noise=0.0)
        est = risk.FactorRegression(fit_intercept=False).fit(X, y - 0.002)
        assert est.intercept_ == 0.0
        assert np.isnan(est.intercept_standard_error_)
        assert_allclose(est.coef_, [1.1, 0.4, -0.3])

    def test_cross_sectional_proxy_model(self):
        # Ch. 4, table 4.1 (p. 127, Russian ed.): a proxy model regresses
        # returns on firm characteristics, E(R) = a + b X1 + c X2.
        rng = np.random.default_rng(1)
        size = rng.uniform(3.0, 12.0, 200)
        value = rng.uniform(-2.0, 1.0, 200)
        returns = 0.0177 - 0.0011 * size + 0.0035 * value
        est = risk.FactorRegression().fit(np.column_stack([size, value]), returns)
        assert_allclose(est.coef_, [-0.0011, 0.0035], atol=1e-12)
        assert est.intercept_ == pytest.approx(0.0177)

    def test_not_fitted(self):
        with pytest.raises(NotFittedError):
            risk.FactorRegression().predict(np.zeros((2, 1)))
        with pytest.raises(NotFittedError):
            risk.FactorRegression().expected_return(0.03, [0.05])

    def test_structural_errors(self):
        X, y = self._data()
        with pytest.raises(ValueError, match="same number of observations"):
            risk.FactorRegression().fit(X, y[:-1])
        with pytest.raises(ValueError, match="more observations"):
            risk.FactorRegression().fit(X[:4], y[:4])
        with pytest.raises(ValueError, match="collinear"):
            risk.FactorRegression().fit(np.column_stack([X[:, 0], 2 * X[:, 0]]), y)
        with pytest.raises(ValueError, match="finite"):
            bad = X.copy()
            bad[0, 0] = np.nan
            risk.FactorRegression().fit(bad, y)
        est = risk.FactorRegression().fit(X, y)
        with pytest.raises(ValueError, match="3 features"):
            est.predict(X[:, :2])
        with pytest.raises(ValueError, match="one-dimensional"):
            risk.FactorRegression().fit(X, np.column_stack([y, y]))

    def test_estimator_api(self):
        est = risk.FactorRegression(fit_intercept=False)
        assert est.get_params() == {"fit_intercept": False}
        assert repr(est) == "FactorRegression(fit_intercept=False)"
        assert clone(est).get_params() == {"fit_intercept": False}


# ---------------------------------------------------------------------------
# Default risk
# ---------------------------------------------------------------------------


class TestDefaultRisk:
    @pytest.mark.book
    def test_table_4_3(self):
        # Table 4.3 (p. 132, Russian ed.): median ratios of S&P-rated
        # industrial firms, 2007-2009.
        table = risk.sp_ratio_medians()
        assert list(table.columns) == ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
        assert table.loc["ebit_interest_coverage", "AAA"] == pytest.approx(26.2)
        assert table.loc["ebitda_interest_coverage", "BB"] == pytest.approx(4.8)
        assert table.loc["ebitda_to_revenue", "AA"] == pytest.approx(0.265)
        assert table.loc["pretax_return_on_capital", "B"] == pytest.approx(0.087)
        assert table.loc["funds_from_operations_to_debt", "AAA"] == pytest.approx(1.555)
        assert table.loc["free_operating_cash_flow_to_debt", "CCC"] == pytest.approx(
            -0.036
        )
        assert table.loc["discretionary_cash_flow_to_debt", "A"] == pytest.approx(0.199)
        assert table.loc["debt_to_ebitda", "B"] == pytest.approx(5.5)
        assert table.loc["book_debt_to_capital", "CCC"] == pytest.approx(0.989)
        assert table.attrs["as_of"] == "2007-2009"
        assert "table 4.3" in table.attrs["source"]

    def test_table_monotone_where_the_book_says(self):
        # Coverage falls and leverage rises down the rating scale.
        table = risk.sp_ratio_medians()
        assert np.all(np.diff(table.loc["ebit_interest_coverage"]) < 0)
        assert np.all(np.diff(table.loc["debt_to_ebitda"]) > 0)
        # Discretionary cash flow is free operating cash flow after dividends.
        assert np.all(
            table.loc["discretionary_cash_flow_to_debt"]
            <= table.loc["free_operating_cash_flow_to_debt"]
        )

    def test_table_is_a_fresh_copy(self):
        table = risk.sp_ratio_medians()
        table.loc["debt_to_ebitda", "AAA"] = 99.0
        assert risk.sp_ratio_medians().loc["debt_to_ebitda", "AAA"] == 0.4

    def test_credit_ratios(self):
        res = risk.credit_ratios(
            revenue=1000.0,
            ebit=150.0,
            depreciation=50.0,
            interest_expense=20.0,
            net_income=80.0,
            capex=70.0,
            change_in_working_capital=10.0,
            dividends=30.0,
            book_debt=400.0,
            book_equity=600.0,
            cash=100.0,
        )
        assert res.ebitda_to_revenue == pytest.approx(0.20)
        assert res.pretax_return_on_capital == pytest.approx(150.0 / 900.0)
        assert res.ebit_interest_coverage == pytest.approx(7.5)
        assert res.ebitda_interest_coverage == pytest.approx(10.0)
        assert res.funds_from_operations_to_debt == pytest.approx(0.325)
        assert res.free_operating_cash_flow_to_debt == pytest.approx(0.125)
        assert res.discretionary_cash_flow_to_debt == pytest.approx(0.05)
        assert res.debt_to_ebitda == pytest.approx(2.0)
        assert res.book_debt_to_capital == pytest.approx(0.4)
        # The ratios line up with the rows of table 4.3.
        assert list(res.to_series().index) == list(risk.sp_ratio_medians().index)

    def test_credit_ratios_vectorised(self):
        res = risk.credit_ratios(
            revenue=pd.Series({"x": 100.0, "y": 200.0}),
            ebit=20.0,
            depreciation=5.0,
            interest_expense=np.array([0.0, 5.0]),
            net_income=10.0,
            capex=8.0,
            change_in_working_capital=1.0,
            dividends=0.0,
            book_debt=50.0,
            book_equity=50.0,
            cash=0.0,
        )
        assert list(res.ebitda_to_revenue.index) == ["x", "y"]
        assert np.isinf(res.ebit_interest_coverage[0])
        assert res.ebit_interest_coverage[1] == pytest.approx(4.0)

    def test_investment_grade(self):
        # Ch. 4 (p. 131, Russian ed.): BBB (S&P) or Baa (Moody's) and above is
        # investment grade.
        assert risk.is_investment_grade("BBB") is True
        assert risk.is_investment_grade("BBB-") is True
        assert risk.is_investment_grade("BB+") is False
        assert risk.is_investment_grade("Baa3") is True
        assert risk.is_investment_grade("Ba1") is False
        assert risk.is_investment_grade("D") is False
        out = risk.is_investment_grade(["AAA", "CCC", "A2"])
        assert out.dtype == bool
        assert out.tolist() == [True, False, True]

    def test_investment_grade_series_and_missing(self):
        ratings = pd.Series(["A", None, "B"], index=["x", "y", "z"])
        out = risk.is_investment_grade(ratings)
        assert list(out.index) == ["x", "y", "z"]
        assert out["x"] and pd.isna(out["y"]) and not out["z"]
        assert risk.is_investment_grade(None) is None
        full = risk.is_investment_grade(pd.Series(["AA", "BB"]))
        assert full.dtype == bool

    def test_investment_grade_errors(self):
        with pytest.raises(ValueError, match="unknown rating"):
            risk.is_investment_grade("ZZZ")
        with pytest.raises(TypeError):
            risk.is_investment_grade([1.5])
