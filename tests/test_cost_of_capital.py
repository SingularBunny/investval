from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from scipy import stats

import investval as iv
from investval import cost_of_capital as cc
from investval import tvm
from investval.base import clone
from investval.exceptions import InvalidInputWarning, NotFittedError

betas = st.floats(0.1, 3.0)
leverage = st.floats(0.0, 5.0)
taxes = st.floats(0.0, 0.6)

# Illustration 8.4 (pp. 294-295, Russian ed.): publicly traded footwear firms,
# January 2001. Beta, market debt/equity, effective tax rate and fixed over
# variable costs (SG&A over other operating expenses).
SHOE_FIRMS = pd.DataFrame(
    [
        ("Barry (R. G.)", 1.00, 40.51, 36.89, 75.66),
        ("Brown Shoe", 0.80, 106.64, 37.06, 61.41),
        ("Candie's Inc.", 1.20, 75.86, 0.00, 29.78),
        ("Converse Inc.", 0.60, 653.46, 0.00, 39.64),
        ("Deckers Outdoor Corp.", 0.80, 82.43, 0.00, 62.52),
        ("Florsheim Group Inc.", 0.65, 96.79, 32.47, 79.03),
        ("K-Swiss Inc.", 0.65, 0.69, 40.94, 56.92),
        ("Kenneth Cole 'A'", 1.05, 0.29, 39.50, 56.97),
        ("LaCrosse Footwear Inc.", 0.55, 81.15, 39.25, 30.36),
        ("Maxwell Shoe Inc.", 0.75, 2.24, 33.28, 20.97),
        ("Nike Inc. 'B'", 0.90, 9.47, 39.50, 46.07),
        ("Reebok Int'l.", 1.05, 171.90, 32.28, 35.03),
        ("Rocky Shoes & Boots Inc.", 0.80, 93.51, 0.00, 26.89),
        ("Saucony Inc.", 0.15, 34.93, 31.11, 49.33),
        ("Shoe Carnival", 0.85, 2.18, 39.97, 35.03),
        ("Stride Rite Corp.", 0.80, 0.00, 36.80, 48.23),
        ("Timberland Co. 'A'", 1.10, 15.23, 32.00, 49.50),
        ("Vulcan Int'l.", 0.65, 3.38, 5.61, 11.92),
        ("Wellco Enterprises Inc.", 0.60, 48.89, 0.00, 11.52),
        ("Weyco Group", 0.30, 11.91, 35.74, 24.69),
        ("Wolverine World Wide", 1.35, 44.37, 32.62, 32.31),
    ],
    columns=["firm", "beta", "debt_to_equity", "tax_rate", "fixed_to_variable"],
).set_index("firm")
SHOE_FIRMS[["debt_to_equity", "tax_rate", "fixed_to_variable"]] /= 100.0

# Illustration 8.8 (p. 300): annual changes in earnings, 1980-1994.
# fmt: off
SP500_EARNINGS_CHANGE = np.array([
    -2.10, -6.70, -45.50, 37.70, 41.80, -11.80, 7.00, 41.50,
    41.80, 2.60, -18.00, -47.40, 64.50, 20.00, 25.30,
]) / 100.0
BOEING_DEFENSE_EARNINGS_CHANGE = np.array([
    -12.70, -35.56, 27.59, 159.36, 13.11, -26.81, -16.83, 20.24,
    18.81, -29.70, -40.00, -35.00, 10.00, -7.00, 11.00,
]) / 100.0
# fmt: on


def _returns_with_regression(alpha, beta, r2, n, seed=0):
    """Market and stock returns whose OLS regression has exactly these statistics.

    The book prints the outputs of its return regressions but not the
    returns. Residuals orthogonal to the regressors and scaled to the
    requested R-squared reproduce the printed intercept, slope and
    R-squared exactly; the standard error then follows from n.
    """
    rng = np.random.default_rng(seed)
    market = rng.normal(0.01, 0.05, n)
    design = np.column_stack([np.ones(n), market])
    noise = rng.normal(size=n)
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    sxx = np.sum((market - market.mean()) ** 2)
    scale = np.sqrt(beta**2 * sxx * (1.0 - r2) / (r2 * (noise @ noise)))
    return market, alpha + beta * market + scale * noise


class TestCapm:
    @pytest.mark.book
    def test_con_ed(self):
        # Book, illustration 13.1 (p. 466): 3.5 % + 0.8 x 5 % = 7.5 %.
        assert cc.capm_cost_of_equity(0.035, 0.8, 0.05) == pytest.approx(0.075)

    def test_series(self):
        betas = pd.Series({"a": 1.0, "b": 2.0})
        out = cc.capm_cost_of_equity(0.03, betas, 0.05)
        assert list(out.index) == ["a", "b"]
        assert out["b"] == pytest.approx(0.13)

    @pytest.mark.book
    def test_boeing(self):
        # Illustration 8.9 (p. 304): 5 % + 0.9585 x 5.51 % = 10.28 %; with the
        # implied premium of 2.87 %, 7.75 %.
        assert cc.capm_cost_of_equity(0.05, 0.9585, 0.0551) == pytest.approx(
            0.1028, abs=5e-5
        )
        assert cc.capm_cost_of_equity(0.05, 0.9585, 0.0287) == pytest.approx(
            0.0775, abs=5e-5
        )

    @pytest.mark.book
    def test_embraer(self):
        # Illustration 8.10 (pp. 304-305): 3.8 % + 0.88 (4.00 % + 3.66 %) = 10.54 %.
        assert cc.capm_cost_of_equity(0.038, 0.88, 0.04 + 0.0366) == pytest.approx(
            0.1054, abs=5e-5
        )
        # With a lambda of 0.27 on the country risk premium (the lambda term is
        # computed inline; country risk belongs to investval.rates): 8.31 % in
        # dollars, 12.51 % in nominal reais from the 8 % riskless rate in
        # reais, 6.01 % in real terms from a 1.5 % real riskless rate.
        lambda_term = 0.27 * 0.0366
        assert cc.capm_cost_of_equity(0.038, 0.88, 0.04) + lambda_term == (
            pytest.approx(0.0831, abs=5e-5)
        )
        assert cc.capm_cost_of_equity(0.08, 0.88, 0.04) + lambda_term == (
            pytest.approx(0.1251, abs=5e-5)
        )
        assert cc.capm_cost_of_equity(0.015, 0.88, 0.04) + lambda_term == (
            pytest.approx(0.0601, abs=5e-5)
        )

    @pytest.mark.book
    def test_small_firm_premium(self):
        # Box "Cost of equity and the small firm premium" (p. 306):
        # 3.5 % + 1.2 x 5 % + 4 % = 13.5 %.
        assert cc.capm_cost_of_equity(0.035, 1.2, 0.05) + 0.04 == pytest.approx(0.135)


class TestBetaLeverage:
    @given(
        st.floats(0.1, 3.0),
        st.floats(0.0, 5.0),
        st.floats(0.0, 0.6),
    )
    def test_round_trip(self, bu, de, t):
        bl = cc.lever_beta(bu, de, t)
        assert cc.unlever_beta(bl, de, t) == pytest.approx(bu)

    def test_values(self):
        assert cc.lever_beta(1.0, 0.5, 0.4) == pytest.approx(1.3)

    def test_array_broadcast(self):
        out = cc.lever_beta(0.8, np.array([0.0, 0.25, 1.0]), 0.3)
        assert out.shape == (3,)
        assert out[0] == pytest.approx(0.8)

    def test_unlever_invalid_denominator(self):
        with pytest.raises(ValueError, match="must be positive"):
            cc.unlever_beta(1.0, -2.0, 0.0)

    @pytest.mark.book
    def test_boeing_unlevered(self):
        # Illustration 8.3 (p. 288): 0.56 / [1 + (1 - 0.35) 0.1556] = 0.51.
        assert cc.unlever_beta(0.56, 0.1556, 0.35) == pytest.approx(0.51, abs=0.005)

    @pytest.mark.book
    def test_boeing_relevered(self):
        # Illustration 8.3 (p. 288): 0.51 [1 + 0.65 x 0.10] = 0.543; at a
        # debt/equity ratio of 25 %, 0.59.
        assert cc.lever_beta(0.51, 0.10, 0.35) == pytest.approx(0.543, abs=5e-4)
        assert cc.lever_beta(0.51, 0.25, 0.35) == pytest.approx(0.59, abs=0.005)

    @pytest.mark.book
    def test_boeing_leverage_table(self):
        # Illustration 8.3, table (p. 288). The table relevers the unrounded
        # unlevered beta 0.5086 (the rounded 0.51 would give 3.49 at 90 %).
        bu = cc.unlever_beta(0.56, 0.1556, 0.35)
        debt_to_capital = np.arange(10) / 10.0
        debt_to_equity = debt_to_capital / (1.0 - debt_to_capital)
        assert_allclose(
            debt_to_equity,
            [0.0, 0.1111, 0.25, 0.4286, 0.6667, 1.0, 1.5, 2.3333, 4.0, 9.0],
            atol=5e-5,
        )
        levered = cc.lever_beta(bu, debt_to_equity, 0.35)
        assert_allclose(
            levered,
            [0.51, 0.55, 0.59, 0.65, 0.73, 0.84, 1.00, 1.28, 1.83, 3.48],
            atol=0.005,
        )
        assert_allclose(
            levered - bu,
            [0.00, 0.04, 0.08, 0.14, 0.22, 0.33, 0.50, 0.77, 1.32, 2.98],
            atol=0.005,
        )

    @pytest.mark.book
    def test_titan_cement(self):
        # Illustration 8.6 (pp. 297-298): 0.99 / [1 + (1 - 0.342) 0.2706] = 0.84,
        # relevered at Titan's 13.38 / 566.95 and 24.14 % tax rate: 0.86.
        assert cc.unlever_beta(0.99, 0.2706, 0.342) == pytest.approx(0.84, abs=0.005)
        assert cc.lever_beta(0.84, 13.38 / 566.95, 0.2414) == pytest.approx(
            0.86, abs=0.005
        )

    @pytest.mark.book
    def test_embraer(self):
        # Illustration 8.10 (p. 305): 0.75 [1 + (1 - 0.34) 0.2684] = 0.88.
        assert cc.lever_beta(0.75, 0.2684, 0.34) == pytest.approx(0.88, abs=0.005)
        # Illustration 8.18 (p. 321): with net debt/equity of -11.17 %, 0.695.
        assert cc.lever_beta(0.75, -0.1117, 0.34) == pytest.approx(0.695, abs=5e-4)

    def test_no_tax_variant(self):
        # Footnote, p. 287: ignoring taxes, beta_L = beta_u (1 + D/E). The
        # translation prints a stray (1 - t); tax_rate=0 gives the formula.
        assert cc.lever_beta(1.0, 0.5, 0.0) == pytest.approx(1.5)

    def test_debt_beta(self):
        # Footnote, p. 287: beta_L = beta_u [1 + (1 - t) D/E] - beta_D (1 - t) D/E.
        out = cc.lever_beta(0.9, 0.5, 0.3, debt_beta=0.2)
        assert out == pytest.approx(0.9 * (1 + 0.7 * 0.5) - 0.2 * 0.7 * 0.5)
        back = cc.unlever_beta(out, 0.5, 0.3, debt_beta=0.2)
        assert back == pytest.approx(0.9)

    @given(betas, leverage, taxes, st.floats(0.0, 0.5))
    def test_round_trip_with_debt_beta(self, bu, de, t, bd):
        bl = cc.lever_beta(bu, de, t, debt_beta=bd)
        assert cc.unlever_beta(bl, de, t, debt_beta=bd) == pytest.approx(bu)

    @given(betas, leverage, taxes)
    def test_zero_debt_beta_is_default(self, bu, de, t):
        assert cc.lever_beta(bu, de, t, debt_beta=0.0) == pytest.approx(
            cc.lever_beta(bu, de, t)
        )

    def test_debt_beta_equal_to_asset_beta(self):
        # Debt as risky as the assets leaves equity with the asset beta when
        # there are no taxes.
        assert cc.lever_beta(0.7, 2.0, 0.0, debt_beta=0.7) == pytest.approx(0.7)


class TestRegressionBeta:
    @pytest.mark.book
    def test_boeing(self):
        # Illustration 8.1 (pp. 273-275): monthly returns, January 1996 -
        # December 2000, give an intercept of 0.54 %, a slope of 0.56, an
        # R-squared of 9.43 % and a standard error of 0.23. The returns are
        # not printed; the test builds 60 months of returns with these
        # regression statistics.
        market, boeing = _returns_with_regression(0.0054, 0.56, 0.0943, n=60)
        est = cc.RegressionBeta().fit(market, boeing)
        assert est.beta_ == pytest.approx(0.56, abs=0.005)
        assert est.alpha_ == pytest.approx(0.0054, abs=5e-5)
        assert est.r2_ == pytest.approx(0.0943, abs=5e-5)
        assert est.beta_stderr_ == pytest.approx(0.23, abs=0.005)
        assert est.n_observations_ == 60
        # 67 % and 95 % ranges (p. 275): 0.33 to 0.79 and 0.10 to 1.02.
        low, high = est.beta_interval(1.0)
        assert low == pytest.approx(0.33, abs=0.005)
        assert high == pytest.approx(0.79, abs=0.005)
        low, high = est.beta_interval(2.0)
        assert low == pytest.approx(0.10, abs=0.005)
        assert high == pytest.approx(1.02, abs=0.005)
        # Jensen's alpha with a monthly riskless rate of 0.4 % (p. 274): 0.36 %.
        assert est.jensens_alpha(0.004) == pytest.approx(0.0036, abs=5e-5)

    @pytest.mark.book
    def test_titan_cement(self):
        # Illustration 8.2 (p. 280): two years of weekly returns against the
        # Athens index: 0.31 % + 0.93 R_ASE, R-squared 57 %, standard error 0.08.
        market, titan = _returns_with_regression(0.0031, 0.93, 0.57, n=104, seed=3)
        est = cc.RegressionBeta().fit(market, titan)
        assert est.beta_ == pytest.approx(0.93, abs=0.005)
        assert est.alpha_ == pytest.approx(0.0031, abs=5e-5)
        assert est.r2_ == pytest.approx(0.57, abs=0.005)
        assert est.beta_stderr_ == pytest.approx(0.08, abs=0.005)

    @pytest.mark.book
    def test_accounting_beta_boeing_defense(self):
        # Illustration 8.8 (p. 300): changes in the earnings of Boeing's
        # defense business regressed on changes in S&P 500 earnings,
        # 1980-1994: -0.03 + 0.65 x change in S&P 500 earnings.
        est = cc.RegressionBeta().fit(
            SP500_EARNINGS_CHANGE, BOEING_DEFENSE_EARNINGS_CHANGE
        )
        assert est.beta_ == pytest.approx(0.65, abs=0.005)
        assert est.alpha_ == pytest.approx(-0.03, abs=0.005)
        assert est.n_observations_ == 15

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_linregress(self, seed):
        rng = np.random.default_rng(seed)
        market = rng.normal(0.01, 0.04, 50)
        stock = 0.002 + 1.3 * market + rng.normal(0.0, 0.05, 50)
        est = cc.RegressionBeta().fit(market, stock)
        ref = stats.linregress(market, stock)
        assert est.beta_ == pytest.approx(ref.slope)
        assert est.alpha_ == pytest.approx(ref.intercept)
        assert est.r2_ == pytest.approx(ref.rvalue**2)
        assert est.beta_stderr_ == pytest.approx(ref.stderr)
        assert est.alpha_stderr_ == pytest.approx(ref.intercept_stderr)
        residuals = stock - ref.intercept - ref.slope * market
        assert est.residual_std_ == pytest.approx(np.sqrt(residuals @ residuals / 48))

    def test_scalar_attributes_are_floats(self):
        market, stock = _returns_with_regression(0.001, 1.1, 0.3, n=40)
        est = cc.RegressionBeta().fit(market, stock)
        for name in ("beta_", "alpha_", "r2_", "beta_stderr_", "alpha_stderr_"):
            assert type(getattr(est, name)) is float, name
        assert type(est.n_observations_) is int
        assert est.n_features_in_ == 1

    def test_two_dimensional_single_column_market(self):
        market, stock = _returns_with_regression(0.001, 1.1, 0.3, n=40)
        est = cc.RegressionBeta().fit(market[:, None], stock)
        assert est.beta_ == pytest.approx(1.1)
        assert est.predict(market[:, None]).shape == (40,)

    def test_pandas_in_pandas_out(self):
        idx = pd.date_range("2020-01-31", periods=36, freq="ME")
        x, y = _returns_with_regression(0.002, 0.9, 0.4, n=36)
        market = pd.Series(x, index=idx, name="SPX")
        stock = pd.Series(y, index=idx, name="BA")
        est = cc.RegressionBeta().fit(market, stock)
        assert est.beta_ == pytest.approx(0.9)
        pred = est.predict(market)
        assert isinstance(pred, pd.Series)
        assert pred.index.equals(idx)
        assert pred.name == "BA"
        assert est.score(market, stock) == pytest.approx(est.r2_)

    def test_dataframe_market_records_feature_name(self):
        idx = pd.date_range("2020-01-31", periods=24, freq="ME")
        x, y = _returns_with_regression(0.002, 0.9, 0.4, n=24)
        est = cc.RegressionBeta().fit(pd.DataFrame({"SPX": x}, index=idx), y)
        assert list(est.feature_names_in_) == ["SPX"]

    def test_series_are_aligned_on_dates(self):
        idx = pd.date_range("2020-01-31", periods=30, freq="ME")
        x, y = _returns_with_regression(0.002, 0.9, 0.4, n=30)
        market = pd.Series(x, index=idx)
        stock = pd.Series(
            np.append(y, 0.5), index=idx.append(pd.DatetimeIndex(["2030-01-31"]))
        )
        est = cc.RegressionBeta().fit(market, stock.iloc[::-1])
        assert est.n_observations_ == 30
        assert est.beta_ == pytest.approx(0.9)

    def test_several_assets(self):
        idx = pd.date_range("2018-01-31", periods=48, freq="ME")
        x, a = _returns_with_regression(0.001, 0.8, 0.3, n=48, seed=1)
        rng = np.random.default_rng(5)
        b = 0.002 + 1.4 * x + rng.normal(0, 0.03, 48)
        market = pd.Series(x, index=idx)
        frame = pd.DataFrame({"A": a, "B": b}, index=idx)
        est = cc.RegressionBeta().fit(market, frame)
        assert isinstance(est.beta_, pd.Series)
        assert list(est.beta_.index) == ["A", "B"]
        single = cc.RegressionBeta().fit(market, frame["B"])
        assert est.beta_["B"] == pytest.approx(single.beta_)
        assert est.beta_stderr_["B"] == pytest.approx(single.beta_stderr_)
        assert est.beta_["A"] == pytest.approx(0.8)
        pred = est.predict(market)
        assert isinstance(pred, pd.DataFrame)
        assert list(pred.columns) == ["A", "B"]
        assert pred.index.equals(idx)
        alphas = est.jensens_alpha(0.002)
        assert alphas["A"] == pytest.approx(0.001 - 0.002 * (1 - 0.8))
        low, high = est.beta_interval(2.0)
        assert high["B"] - low["B"] == pytest.approx(4 * single.beta_stderr_)

    def test_several_assets_as_arrays(self):
        x, a = _returns_with_regression(0.001, 0.8, 0.3, n=48, seed=1)
        est = cc.RegressionBeta().fit(x, np.column_stack([a, 2 * a]))
        assert isinstance(est.beta_, np.ndarray)
        assert_allclose(est.beta_, [0.8, 1.6])
        assert est.predict(x).shape == (48, 2)

    def test_missing_values_dropped_per_asset(self):
        idx = pd.date_range("2018-01-31", periods=48, freq="ME")
        x, a = _returns_with_regression(0.001, 0.8, 0.3, n=48, seed=1)
        frame = pd.DataFrame({"A": a, "B": 1.5 * a}, index=idx)
        frame.loc[idx[:6], "B"] = np.nan
        est = cc.RegressionBeta().fit(pd.Series(x, index=idx), frame)
        assert est.n_observations_["A"] == 48
        assert est.n_observations_["B"] == 42
        ref = cc.RegressionBeta().fit(x[6:], 1.5 * a[6:])
        assert est.beta_["B"] == pytest.approx(ref.beta_)

    def test_dimson_without_lags_is_ols(self):
        x, y = _returns_with_regression(0.001, 1.2, 0.5, n=60)
        ols = cc.RegressionBeta().fit(x, y)
        dimson = cc.RegressionBeta(method="dimson", n_lags=0).fit(x, y)
        assert dimson.beta_ == pytest.approx(ols.beta_)
        assert dimson.beta_stderr_ == pytest.approx(ols.beta_stderr_)

    def test_dimson_captures_lagged_response(self):
        # A thinly traded stock reacts to the market with a one-period delay:
        # the contemporaneous regression understates its beta of 1.0 (the
        # non-trading bias of p. 277); the Dimson estimator sums the slopes.
        rng = np.random.default_rng(7)
        market = rng.normal(0.0, 0.05, 401)
        stock = 0.4 * market[1:] + 0.6 * market[:-1] + rng.normal(0, 0.001, 400)
        ols = cc.RegressionBeta().fit(market[1:], stock)
        dimson = cc.RegressionBeta(method="dimson", n_lags=1).fit(market[1:], stock)
        assert ols.beta_ == pytest.approx(0.4, abs=0.05)
        assert dimson.beta_ == pytest.approx(1.0, abs=0.01)
        assert dimson.n_observations_ == 398
        assert_allclose(dimson.lag_betas_, [0.6, 0.4, 0.0], atol=0.01)
        assert dimson.beta_stderr_ < 0.01

    def test_return_interval_compounds_returns(self):
        idx = pd.bdate_range("2020-01-01", "2021-12-31")
        rng = np.random.default_rng(11)
        market = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
        stock = 0.0001 + 1.2 * market + rng.normal(0, 0.01, len(idx))
        est = cc.RegressionBeta(return_interval="ME").fit(market, stock)
        monthly_market = (1 + market).resample("ME").prod() - 1
        monthly_stock = (1 + stock).resample("ME").prod() - 1
        ref = cc.RegressionBeta().fit(monthly_market, monthly_stock)
        assert est.n_observations_ == 24
        assert est.beta_ == pytest.approx(ref.beta_)
        assert est.alpha_ == pytest.approx(ref.alpha_)

    def test_n_years_keeps_the_latest_period(self):
        idx = pd.date_range("2011-01-31", periods=120, freq="ME")
        rng = np.random.default_rng(2)
        market = pd.Series(rng.normal(0.01, 0.04, 120), index=idx)
        stock = 1.1 * market + rng.normal(0, 0.05, 120)
        est = cc.RegressionBeta(n_years=5).fit(market, stock)
        ref = cc.RegressionBeta().fit(market.iloc[-60:], stock.iloc[-60:])
        assert est.n_observations_ == 60
        assert est.beta_ == pytest.approx(ref.beta_)

    def test_interval_and_period_need_dates(self):
        x, y = _returns_with_regression(0.001, 1.2, 0.5, n=60)
        with pytest.raises(ValueError, match="DatetimeIndex"):
            cc.RegressionBeta(return_interval="W").fit(x, y)
        with pytest.raises(ValueError, match="DatetimeIndex"):
            cc.RegressionBeta(n_years=2).fit(x, y)

    def test_market_with_several_columns_rejected(self):
        x = np.zeros((10, 2))
        with pytest.raises(ValueError, match="one market index"):
            cc.RegressionBeta().fit(x, np.zeros(10))

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="same number"):
            cc.RegressionBeta().fit(np.arange(10.0), np.arange(9.0))

    def test_too_few_observations(self):
        with pytest.raises(ValueError, match="at least 3 periods"):
            cc.RegressionBeta().fit([0.01, 0.02], [0.03, 0.01])

    def test_constant_market(self):
        with pytest.raises(ValueError, match="variance"):
            cc.RegressionBeta().fit(np.full(10, 0.01), np.arange(10.0))

    def test_bad_hyper_parameters(self):
        x, y = _returns_with_regression(0.001, 1.2, 0.5, n=60)
        with pytest.raises(ValueError, match="method"):
            cc.RegressionBeta(method="blume").fit(x, y)
        with pytest.raises(ValueError, match="n_lags"):
            cc.RegressionBeta(method="dimson", n_lags=-1).fit(x, y)
        with pytest.raises(ValueError, match="n_years"):
            idx = pd.date_range("2011-01-31", periods=60, freq="ME")
            cc.RegressionBeta(n_years=0).fit(pd.Series(x, idx), pd.Series(y, idx))

    def test_not_fitted(self):
        est = cc.RegressionBeta()
        with pytest.raises(NotFittedError):
            est.jensens_alpha(0.004)
        with pytest.raises(NotFittedError):
            est.beta_interval()
        with pytest.raises(NotFittedError):
            est.predict(np.zeros(3))

    def test_clone_and_params(self):
        est = cc.RegressionBeta(method="dimson", n_lags=2, return_interval="W")
        assert clone(est).get_params() == est.get_params()
        assert "n_lags=2" in repr(est)

    def test_predict_is_regression_line(self):
        x, y = _returns_with_regression(0.003, 0.7, 0.2, n=30)
        est = cc.RegressionBeta().fit(x, y)
        assert est.predict([0.0, 0.1]) == pytest.approx([0.003, 0.003 + 0.07])

    @staticmethod
    def _lagged_stock(n=401, seed=7):
        rng = np.random.default_rng(seed)
        market = rng.normal(0.0, 0.05, n)
        stock = 0.4 * market[1:] + 0.6 * market[:-1] + rng.normal(0, 0.001, n - 1)
        idx = pd.date_range("2000-01-31", periods=n - 1, freq="ME")
        return pd.Series(market[1:], index=idx), pd.Series(stock, index=idx)

    def test_dimson_lags_by_date_when_rows_are_missing(self):
        market, stock = self._lagged_stock()
        dropped = stock.iloc[np.arange(len(stock)) % 3 != 0]  # rows absent
        est = cc.RegressionBeta(method="dimson").fit(market, dropped)
        assert est.beta_ == pytest.approx(1.0, abs=0.01)
        assert_allclose(est.lag_betas_.to_numpy(), [0.6, 0.4, 0.0], atol=0.01)

    def test_dimson_predict_and_score_use_the_lags(self):
        market, stock = self._lagged_stock()
        est = cc.RegressionBeta(method="dimson").fit(market, stock)
        pred = est.predict(market)
        assert np.isnan(pred.iloc[0]) and np.isnan(pred.iloc[-1])
        assert est.score(market, stock) == pytest.approx(est.r2_)
        assert est.r2_ > 0.99

    def test_score_equals_r2_on_training_data(self):
        idx = pd.date_range("2015-01-31", periods=60, freq="ME")
        x, y = _returns_with_regression(0.002, 0.9, 0.4, n=60)
        market, stock = pd.Series(x, index=idx), pd.Series(y, index=idx)
        est = cc.RegressionBeta().fit(market, stock)
        assert est.score(market, stock.iloc[::-1]) == pytest.approx(est.r2_)
        gappy = stock.copy()
        gappy.iloc[5] = np.nan
        refit = cc.RegressionBeta().fit(market, gappy)
        assert refit.score(market, gappy) == pytest.approx(refit.r2_)

    def test_score_averages_assets(self):
        x, a = _returns_with_regression(0.001, 0.8, 0.3, n=48, seed=1)
        rng = np.random.default_rng(3)
        b = 1.5 * x + rng.normal(0, 0.01, 48)
        frame = pd.DataFrame({"A": a, "B": b})
        est = cc.RegressionBeta().fit(pd.Series(x), frame)
        assert est.score(pd.Series(x), frame) == pytest.approx(est.r2_.mean())
        assert est.score(pd.Series(x), frame[["B", "A"]]) == pytest.approx(
            est.r2_.mean()
        )
        with pytest.raises(ValueError, match="assets"):
            est.score(pd.Series(x), frame[["A"]])

    def test_score_with_sample_weight(self):
        x, y = _returns_with_regression(0.001, 0.8, 0.3, n=40)
        est = cc.RegressionBeta().fit(x, y)
        assert est.score(x, y, sample_weight=np.ones(40)) == pytest.approx(est.r2_)
        with pytest.raises(ValueError, match="one weight per row"):
            est.score(x, y, sample_weight=np.ones(3))

    def test_return_interval_drops_incomplete_intervals(self):
        idx = pd.bdate_range("2016-01-01", "2020-12-31")
        rng = np.random.default_rng(4)
        market = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
        stock = 1.2 * market + rng.normal(0, 0.005, len(idx))
        gappy = stock.copy()
        gappy.iloc[rng.choice(len(idx), size=len(idx) // 10, replace=False)] = np.nan
        full = cc.RegressionBeta(return_interval="ME").fit(market, stock)
        est = cc.RegressionBeta(return_interval="ME").fit(market, gappy)
        assert est.n_observations_ < full.n_observations_
        assert est.beta_ == pytest.approx(1.2, abs=0.05)
        assert est.score(market, gappy) == pytest.approx(est.r2_)

    def test_predict_compounds_to_the_return_interval(self):
        idx = pd.bdate_range("2020-01-01", "2020-12-31")
        rng = np.random.default_rng(6)
        market = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
        stock = 0.001 + 1.1 * market + rng.normal(0, 0.005, len(idx))
        est = cc.RegressionBeta(return_interval="ME").fit(market, stock)
        pred = est.predict(market)
        assert len(pred) == 12
        monthly = (1 + market).resample("ME").prod() - 1
        assert_allclose(pred.to_numpy(), est.alpha_ + est.beta_ * monthly.to_numpy())

    @pytest.mark.parametrize("end", ["2021-02-28", "2025-02-28", "2020-02-29"])
    def test_n_years_counts_calendar_months(self, end):
        idx = pd.date_range(end=end, periods=120, freq="ME")
        rng = np.random.default_rng(8)
        market = pd.Series(rng.normal(0.01, 0.04, 120), index=idx)
        stock = 1.1 * market + rng.normal(0, 0.05, 120)
        assert cc.RegressionBeta(n_years=1).fit(market, stock).n_observations_ == 12
        assert cc.RegressionBeta(n_years=5).fit(market, stock).n_observations_ == 60

    def test_constant_asset_return(self):
        x, _ = _returns_with_regression(0.001, 0.8, 0.3, n=24)
        est = cc.RegressionBeta().fit(x, np.full(24, 0.1))
        assert 0.0 <= est.r2_ <= 1.0
        assert est.beta_ == pytest.approx(0.0, abs=1e-12)

    def test_short_history_names_the_asset(self):
        idx = pd.date_range("2018-01-31", periods=24, freq="ME")
        x, a = _returns_with_regression(0.001, 0.8, 0.3, n=24)
        frame = pd.DataFrame({"old": a, "new": np.nan}, index=idx)
        frame.loc[idx[-2:], "new"] = [0.01, 0.02]
        with pytest.raises(ValueError, match="asset 'new'"):
            cc.RegressionBeta().fit(pd.Series(x, index=idx), frame)

    def test_indexes_without_common_labels(self):
        idx = pd.date_range("2018-01-31", periods=24, freq="ME")
        x, a = _returns_with_regression(0.001, 0.8, 0.3, n=24)
        with pytest.raises(ValueError, match="share no index labels"):
            cc.RegressionBeta().fit(pd.Series(x, index=idx), pd.Series(a))

    def test_more_lags_than_data(self):
        with pytest.raises(ValueError, match="periods"):
            cc.RegressionBeta(method="dimson", n_lags=7).fit(
                np.linspace(0.0, 0.05, 6), np.linspace(0.01, 0.02, 6)
            )


class TestJensensAlpha:
    @pytest.mark.book
    def test_boeing(self):
        # Illustration 8.1 (p. 274): Rf (1 - beta) = 0.4 % (1 - 0.56) = 0.18 %;
        # 0.54 % - 0.18 % = 0.36 % a month.
        assert cc.jensens_alpha(0.0054, 0.56, 0.004) == pytest.approx(0.0036, abs=5e-5)
        assert cc.jensens_alpha(0.0, 0.56, 0.004) == pytest.approx(-0.0018, abs=5e-5)

    @pytest.mark.book
    def test_boeing_annualised(self):
        # p. 274: (1 + 0.0036)^12 - 1 = 4.41 % (printed with a minus sign by
        # mistake). The book compounds its rounded monthly figure of 0.36 %;
        # the unrounded 0.364 % would give 4.46 %, so the test feeds an
        # intercept whose Jensen's alpha is exactly 0.36 %.
        intercept = 0.0036 + 0.004 * (1 - 0.56)
        annual = cc.jensens_alpha(intercept, 0.56, 0.004, periods_per_year=12)
        assert annual == pytest.approx(0.0441, abs=5e-5)

    @given(st.floats(-0.05, 0.05), st.floats(0.0, 0.01))
    def test_unit_beta_leaves_intercept(self, intercept, rf):
        assert cc.jensens_alpha(intercept, 1.0, rf) == pytest.approx(intercept)

    def test_excess_return_regression(self):
        # Footnote 1, p. 272: with excess returns the intercept is Jensen's
        # alpha itself (riskless rate zero).
        assert cc.jensens_alpha(0.002, 1.3, 0.0) == pytest.approx(0.002)

    def test_bad_periods_per_year(self):
        with pytest.raises(ValueError, match="periods_per_year"):
            cc.jensens_alpha(0.001, 1.0, 0.0, periods_per_year=0)


class TestAdjustedBeta:
    @pytest.mark.book
    def test_bloomberg_boeing(self):
        # Figure 8.2 (p. 276): adjusted beta = 0.67 x 0.57 + 0.33 x 1.00 = 0.71.
        assert cc.adjusted_beta(0.57) == pytest.approx(0.71, abs=0.005)

    @given(betas)
    def test_full_weight_is_identity(self, b):
        assert cc.adjusted_beta(b, weight=1.0) == pytest.approx(b)

    @given(betas, st.floats(0.0, 1.0))
    def test_moves_towards_target(self, b, w):
        out = cc.adjusted_beta(b, weight=w, target_beta=1.0)
        assert abs(out - 1.0) <= abs(b - 1.0) + 1e-12

    def test_custom_target(self):
        assert cc.adjusted_beta(1.5, weight=0.5, target_beta=1.1) == pytest.approx(1.3)


class TestOperatingLeverage:
    def test_degree_of_operating_leverage(self):
        # Question 9 (p. 326): changes in revenue and operating income of four
        # drug firms; the degree of operating leverage rises with beta.
        out = cc.degree_of_operating_leverage(
            [0.25, 0.32, 0.36, 0.40], [0.27, 0.25, 0.23, 0.21]
        )
        assert_allclose(out, [25 / 27, 32 / 25, 36 / 23, 40 / 21])
        assert np.all(np.diff(out) > 0)

    @given(betas, st.floats(0.0, 3.0))
    def test_round_trip(self, bu, fv):
        business = cc.remove_operating_leverage(bu, fv)
        assert cc.add_operating_leverage(business, fv) == pytest.approx(bu)

    def test_no_fixed_costs(self):
        assert cc.remove_operating_leverage(0.8, 0.0) == pytest.approx(0.8)


class TestComparablesUnleveredBeta:
    @pytest.mark.book
    def test_vans_shoes_table_averages(self):
        # Illustration 8.4 (p. 295): simple averages of the table.
        assert SHOE_FIRMS["beta"].mean() == pytest.approx(0.79, abs=0.005)
        assert SHOE_FIRMS["debt_to_equity"].mean() == pytest.approx(0.7504, abs=5e-5)
        assert SHOE_FIRMS["tax_rate"].mean() == pytest.approx(0.2595, abs=5e-5)
        assert SHOE_FIRMS["fixed_to_variable"].mean() == pytest.approx(0.4208, abs=5e-5)

    @pytest.mark.book
    def test_vans_shoes(self):
        # Illustration 8.4 (p. 295): unlevered beta of the business
        # 0.79 / [1 + (1 - 0.2595) 0.7504] = 0.5081. The book divides the
        # unrounded average beta (0.7905); the printed 0.79 would give 0.5078.
        bu = cc.comparables_unlevered_beta(
            SHOE_FIRMS["beta"], SHOE_FIRMS["debt_to_equity"], SHOE_FIRMS["tax_rate"]
        )
        assert type(bu) is float
        assert bu == pytest.approx(0.5081, abs=5e-5)
        # Vans' levered beta at its 9.41 % D/E and 34.06 % tax rate: 0.5397.
        assert cc.lever_beta(bu, 0.0941, 0.3406) == pytest.approx(0.5397, abs=5e-5)
        # Correcting for operating leverage (pp. 295-296): business beta
        # 0.5081 / 1.4208 = 0.3576; Vans' unlevered beta at fixed/variable
        # costs of 31.16 % (the text's "31.6 %" is a typo for the table's
        # 31.16 %) is 0.4691 ...
        business = cc.remove_operating_leverage(
            bu, SHOE_FIRMS["fixed_to_variable"].mean()
        )
        assert business == pytest.approx(0.3576, abs=5e-5)
        vans_unlevered = cc.add_operating_leverage(business, 0.3116)
        assert vans_unlevered == pytest.approx(0.4691, abs=5e-5)
        # ... and levered 0.4981. The book relevers the rounded
        # 0.3576 x 1.3116 = 0.4690 rather than its printed 0.4691; the
        # unrounded chain gives 0.4982.
        assert cc.lever_beta(vans_unlevered, 0.0941, 0.3406) == pytest.approx(
            0.4981, rel=5e-3
        )

    def test_unlever_each_firm(self):
        firms = SHOE_FIRMS
        out = cc.comparables_unlevered_beta(
            firms["beta"], firms["debt_to_equity"], firms["tax_rate"], unlever_each=True
        )
        expected = cc.unlever_beta(
            firms["beta"], firms["debt_to_equity"], firms["tax_rate"]
        ).mean()
        assert out == pytest.approx(expected)

    def test_median(self):
        out = cc.comparables_unlevered_beta(
            [0.8, 1.0, 1.6], [0.2, 0.3, 0.9], 0.3, average="median"
        )
        assert out == pytest.approx(1.0 / (1 + 0.7 * 0.3))

    def test_market_value_weights(self):
        out = cc.comparables_unlevered_beta(
            [0.8, 1.2], [0.0, 0.5], [0.3, 0.3], weights=[3.0, 1.0]
        )
        avg_beta = 0.75 * 0.8 + 0.25 * 1.2
        avg_de = 0.75 * 0.0 + 0.25 * 0.5
        assert out == pytest.approx(avg_beta / (1 + 0.7 * avg_de))

    @given(betas, leverage, taxes, st.integers(1, 6))
    def test_identical_firms(self, b, de, t, n):
        expected = cc.unlever_beta(b, de, t)
        for each in (False, True):
            out = cc.comparables_unlevered_beta([b] * n, [de] * n, t, unlever_each=each)
            assert out == pytest.approx(expected)

    def test_cash_correction(self):
        out = cc.comparables_unlevered_beta(
            [1.30, 1.30], [0.5, 0.5], 0.40, cash_to_value=[0.05, 0.15]
        )
        assert out == pytest.approx(1.0 / 0.9)

    def test_series_are_aligned_by_firm(self):
        b = pd.Series({"x": 1.0, "y": 1.4})
        de = pd.Series({"y": 1.0, "x": 0.0})
        out = cc.comparables_unlevered_beta(b, de, 0.0, unlever_each=True)
        assert out == pytest.approx((1.0 + 0.7) / 2)

    def test_mismatched_labels(self):
        with pytest.raises(ValueError, match="labels"):
            cc.comparables_unlevered_beta(
                pd.Series({"x": 1.0}), pd.Series({"z": 0.5}), 0.3
            )

    @pytest.mark.parametrize("average", ["mean", "median"])
    def test_no_comparables(self, average):
        with pytest.raises(ValueError, match="at least one comparable"):
            cc.comparables_unlevered_beta([], [], 0.3, average=average)

    def test_bad_options(self):
        with pytest.raises(ValueError, match="average"):
            cc.comparables_unlevered_beta([1.0], [0.5], 0.3, average="mode")
        with pytest.raises(ValueError, match="weights"):
            cc.comparables_unlevered_beta(
                [1.0, 1.1], [0.5, 0.4], 0.3, average="median", weights=[1.0, 2.0]
            )
        with pytest.raises(ValueError, match="same length"):
            cc.comparables_unlevered_beta([1.0, 1.1], [0.5], 0.3)
        with pytest.raises(ValueError, match="weights must be non-negative"):
            cc.comparables_unlevered_beta([1.0, 1.1], [0.5, 0.4], 0.3, weights=[1, -1])


class TestCashAdjustedBeta:
    @pytest.mark.book
    def test_entertainment_example(self):
        # Box "Cash and betas" (p. 293): 1.30 / [1 + (1 - 0.40) 0.50] = 1.00;
        # with 10 % of value in cash, 1.00 / 0.90 = 1.11.
        bu = cc.unlever_beta(1.30, 0.50, 0.40)
        assert bu == pytest.approx(1.00, abs=0.005)
        assert cc.cash_adjusted_beta(bu, 0.10) == pytest.approx(1.11, abs=0.005)

    @given(betas)
    def test_no_cash(self, b):
        assert cc.cash_adjusted_beta(b, 0.0) == pytest.approx(b)


class TestBottomUpBeta:
    @pytest.mark.book
    def test_boeing_2000(self):
        # Illustration 8.5 (pp. 296-297): segment values are revenues times
        # EV/sales (30,160 and 12,688), weights 70.39 % and 29.61 %, unlevered
        # beta 0.8774; levered at D/E 7.85 / 55.2 and a 35 % tax rate: 0.9585.
        values = pd.Series(
            {"Commercial aircraft": 26_929 * 1.12, "ISDS": 18_125 * 0.70}
        )
        unlevered = pd.Series({"Commercial aircraft": 0.91, "ISDS": 0.80})
        res = cc.bottom_up_beta(unlevered, values, 7.85 / 55.2, 0.35)
        assert isinstance(res, cc.BottomUpBetaResult)
        assert res.weights["Commercial aircraft"] == pytest.approx(0.7039, abs=5e-5)
        assert res.weights["ISDS"] == pytest.approx(0.2961, abs=5e-5)
        assert res.unlevered_beta == pytest.approx(0.8774, abs=5e-5)
        assert res.levered_beta == pytest.approx(0.9585, abs=5e-5)
        assert res.levered_beta_with_cash == pytest.approx(res.levered_beta)

    @pytest.mark.book
    def test_boeing_mcdonnell_douglas(self):
        # Illustration 8.7 (pp. 298-299): unlevered betas 0.88 and 0.81,
        # weighted by firm values 36,418 and 14,698: 0.86; relevered at the
        # combined D/E of 6,123 / 44,993 = 13.61 %: 0.94.
        assert cc.unlever_beta(0.95, 3_980 / 32_438, 0.35) == pytest.approx(
            0.88, abs=0.005
        )
        assert cc.unlever_beta(0.90, 2_143 / 12_555, 0.35) == pytest.approx(
            0.81, abs=0.005
        )
        res = cc.bottom_up_beta([0.88, 0.81], [36_418, 14_698], 6_123 / 44_993, 0.35)
        assert res.unlevered_beta == pytest.approx(0.86, abs=0.005)
        assert res.levered_beta == pytest.approx(0.94, abs=0.005)
        assert isinstance(res.weights, np.ndarray)

    def test_cash_as_zero_beta_asset(self):
        # Box "Cash and betas" (p. 293): cash enters as an asset with a beta
        # of zero when the beta of the whole firm is wanted.
        res = cc.bottom_up_beta([1.2, 0.8], [60.0, 40.0], 0.25, 0.3, cash=25.0)
        assert res.unlevered_beta == pytest.approx(1.04)
        assert res.unlevered_beta_with_cash == pytest.approx(1.04 * 100 / 125)
        assert res.levered_beta == pytest.approx(cc.lever_beta(1.04, 0.25, 0.3))
        assert res.levered_beta_with_cash == pytest.approx(
            cc.lever_beta(0.832, 0.25, 0.3)
        )
        assert_allclose(res.weights, [0.6, 0.4])

    @given(betas, st.floats(0.1, 1e6))
    def test_single_segment(self, b, value):
        res = cc.bottom_up_beta([b], [value], 0.0, 0.3)
        assert res.unlevered_beta == pytest.approx(b)
        assert res.levered_beta == pytest.approx(b)

    @given(
        st.lists(betas, min_size=2, max_size=5),
        st.floats(0.01, 100.0),
    )
    def test_value_scale_does_not_matter(self, segment_betas, scale):
        values = np.arange(1.0, len(segment_betas) + 1)
        a = cc.bottom_up_beta(segment_betas, values, 0.3, 0.25)
        b = cc.bottom_up_beta(segment_betas, values * scale, 0.3, 0.25)
        assert a.unlevered_beta == pytest.approx(b.unlevered_beta)
        assert np.sum(a.weights) == pytest.approx(1.0)

    def test_debt_to_equity_grid(self):
        res = cc.bottom_up_beta([1.0, 0.6], [1.0, 1.0], np.array([0.0, 0.5, 1.0]), 0.4)
        assert_allclose(res.levered_beta, 0.8 * (1 + 0.6 * np.array([0.0, 0.5, 1.0])))

    def test_summary(self):
        res = cc.bottom_up_beta([1.0, 0.6], [1.0, 1.0], 0.5, 0.4)
        assert "levered_beta" in res.summary()

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="same length"):
            cc.bottom_up_beta([1.0, 0.6], [1.0], 0.5, 0.4)
        with pytest.raises(ValueError, match="labels"):
            cc.bottom_up_beta(pd.Series({"a": 1.0}), pd.Series({"b": 1.0}), 0.5, 0.4)
        with pytest.raises(ValueError, match="one-dimensional"):
            cc.bottom_up_beta([[1.0, 0.6]], [[1.0, 1.0]], 0.5, 0.4)

    def test_invalid_values(self):
        with pytest.raises(ValueError, match="values must be non-negative"):
            cc.bottom_up_beta([1.0, 0.6], [1.0, -1.0], 0.5, 0.4)
        with pytest.raises(ValueError, match="positive total"):
            cc.bottom_up_beta([1.0, 0.6], [0.0, 0.0], 0.5, 0.4)
        with pytest.raises(ValueError, match="cash"):
            cc.bottom_up_beta([1.0, 0.6], [1.0, 1.0], 0.5, 0.4, cash=-1.0)
        with iv.config_context(invalid="nan"):
            res = cc.bottom_up_beta([1.0, 0.6], [1.0, -1.0], 0.5, 0.4)
        assert np.isnan(res.unlevered_beta) and np.isnan(res.levered_beta)

    @pytest.mark.book
    def test_standard_error_of_average(self):
        # pp. 290-291: an average standard error of 0.50 over 100 firms gives
        # a standard error of 0.05 for the average beta.
        assert cc.bottom_up_beta_standard_error(0.50, 100) == pytest.approx(0.05)


class TestCostOfDebt:
    @pytest.mark.book
    def test_boeing(self):
        # Illustration 8.11 (p. 311): 5 % + 1 % = 6 %; after tax at the 35 %
        # marginal rate, 3.90 %. (The book calls 1.00 % the AA spread "from
        # table 8.2", whose AA row reads 0.65 %; 1.00 % is the A spread.)
        kd = cc.pretax_cost_of_debt(0.05, 0.01)
        assert kd == pytest.approx(0.06)
        assert cc.after_tax_cost_of_debt(kd, 0.35) == pytest.approx(0.039, abs=5e-5)

    @pytest.mark.book
    def test_embraer(self):
        # Illustration 8.12 (pp. 312-313): coverage 527 / 176 = 2.99, rating
        # BBB (table 8.2, large firms); 3.8 % + 2.00 % sovereign spread +
        # 1.50 % company spread = 7.30 %; after tax 4.82 %.
        coverage = cc.interest_coverage_ratio(527.0, 176.0)
        assert coverage == pytest.approx(2.99, abs=0.005)
        assert cc.synthetic_rating(coverage, table="large") == "BBB"
        kd = cc.pretax_cost_of_debt(0.038, 0.015, country_default_spread=0.02)
        assert kd == pytest.approx(0.073)
        assert cc.after_tax_cost_of_debt(kd, 0.34) == pytest.approx(0.0482, abs=5e-5)

    def test_rating_default_spread(self):
        assert cc.rating_default_spread("AA") == pytest.approx(0.0065)
        assert cc.rating_default_spread("D") == pytest.approx(0.15)
        assert cc.rating_default_spread("D", table="large") == pytest.approx(0.14)
        assert_allclose(cc.rating_default_spread(["AAA", "BBB"]), [0.005, 0.016])
        out = cc.rating_default_spread(pd.Series(["A-", None], index=["x", "y"]))
        assert out["x"] == pytest.approx(0.011) and np.isnan(out["y"])
        assert type(cc.rating_default_spread("A")) is float

    def test_rating_default_spread_unknown(self):
        with pytest.raises(ValueError, match="unknown rating"):
            cc.rating_default_spread("Baa2")
        with pytest.raises(ValueError, match="unknown rating"):
            cc.rating_default_spread("BB+", table="small")
        with pytest.raises(ValueError, match="table must be one of"):
            cc.rating_default_spread("A", table="medium")

    @pytest.mark.book
    def test_rating_spread_and_cost_of_debt_table_7_6(self):
        # Table 7.6 (pp. 262-263, Russian ed.): BBB spread 1.60 %, interest rate
        # 5.10 % with a 3.5 % T-bond rate; BB+ 3.00 %, D 15.00 % (18.50 %).
        assert cc.rating_default_spread("BBB") == pytest.approx(0.016)
        assert cc.rating_default_spread("BB+") == pytest.approx(0.03)
        kd = cc.pretax_cost_of_debt(0.035, cc.rating_default_spread(["BBB", "D"]))
        assert_allclose(kd, [0.051, 0.185], atol=5e-5)

    def test_rating_lookup_kinds_and_dashes(self):
        # The Russian edition prints minus notches with an en dash ("A–").
        assert_allclose(
            cc.rating_default_spread(["AAA", "A–", "CCC"]), [0.005, 0.011, 0.08]
        )
        ratings = pd.Series({"x": "AA", "y": None})
        out = cc.pretax_cost_of_debt(0.035, cc.rating_default_spread(ratings))
        assert list(out.index) == ["x", "y"]
        assert out["x"] == pytest.approx(0.0415) and np.isnan(out["y"])
        grid = cc.pretax_cost_of_debt(
            np.array([[0.03], [0.04]]), cc.rating_default_spread(["AAA", "B"])
        )
        assert grid.shape == (2, 2)

    def test_rating_custom_table(self):
        table = pd.DataFrame(
            {"rating": ["good", "bad"], "default_spread": [0.01, 0.05]}
        )
        assert cc.rating_default_spread("bad", table=table) == pytest.approx(0.05)
        with pytest.raises(ValueError, match="lacks columns"):
            cc.rating_default_spread("A", table=pd.DataFrame({"rating": ["A"]}))

    def test_dataframe_in_dataframe_out(self):
        coverage = pd.DataFrame(
            {"2010": [10.0, 2.2], "2011": [5.0, np.nan]}, index=["x", "y"]
        )
        ratings = cc.synthetic_rating(coverage)
        assert isinstance(ratings, pd.DataFrame)
        assert ratings.loc["x", "2010"] == "AA" and pd.isna(ratings.loc["y", "2011"])
        spreads = cc.synthetic_default_spread(coverage)
        assert isinstance(spreads, pd.DataFrame)
        assert spreads.loc["x", "2011"] == pytest.approx(0.011)
        back = cc.rating_default_spread(ratings, table="small")
        assert isinstance(back, pd.DataFrame)
        assert_allclose(back.to_numpy(), spreads.to_numpy())

    def test_rating_round_trip_with_synthetic_spread(self):
        coverage = np.array([20.0, 8.0, 5.0, 3.2, 1.0, 0.1])
        assert_allclose(
            cc.rating_default_spread(cc.synthetic_rating(coverage), table="small"),
            cc.synthetic_default_spread(coverage),
        )

    def test_pretax_broadcasting(self):
        out = cc.pretax_cost_of_debt(
            np.array([0.03, 0.04])[:, None], np.array([0.01, 0.02, 0.03])
        )
        assert out.shape == (2, 3)
        assert out[1, 2] == pytest.approx(0.07)

    def test_lease_adjusted_coverage(self):
        # p. 316: modified coverage = (EBIT + lease expense) / (interest +
        # lease expense).
        assert cc.interest_coverage_ratio(100.0, 20.0, lease_expense=30.0) == (
            pytest.approx(130.0 / 50.0)
        )
        assert cc.interest_coverage_ratio(100.0, 20.0) == pytest.approx(5.0)


class TestMarketValueOfDebt:
    @pytest.mark.book
    def test_textbook_example(self):
        # p. 318: $1 billion of book debt, $60 million of interest, six years
        # to maturity, a 7.5 % cost of debt: $930 million.
        assert cc.market_value_of_debt(1000.0, 60.0, 0.075, 6.0) == pytest.approx(
            930.0, abs=0.5
        )

    @pytest.mark.book
    def test_boeing(self):
        # Illustration 8.16 (pp. 319-320): book debt $6,972 million, interest
        # $453 million, average maturity 13.76 years, 6 %: $7,291 million;
        # with $556 million of operating leases, $7,847 million.
        mv = cc.market_value_of_debt(6972.0, 453.0, 0.06, 13.76)
        assert mv == pytest.approx(7291.0, abs=0.5)
        assert mv + 556.0 == pytest.approx(7847.0, abs=0.5)

    @given(st.floats(1.0, 1e5), st.floats(0.0, 0.2), st.floats(0.0, 30.0))
    def test_par_when_interest_matches_cost_of_debt(self, book, kd, n):
        assert cc.market_value_of_debt(book, book * kd, kd, n) == pytest.approx(book)

    def test_equals_bond_price(self):
        out = cc.market_value_of_debt(800.0, 40.0, 0.07, 9.0)
        assert out == pytest.approx(tvm.bond_price(800.0, 0.05, 0.07, 9.0))

    def test_no_debt(self):
        assert cc.market_value_of_debt(0.0, 0.0, 0.06, 5.0) == 0.0

    def test_series_are_matched_by_label(self):
        kd = pd.Series({"B": 0.10, "A": 0.05})
        maturity = pd.Series({"A": 1.0, "B": 30.0})
        out = cc.market_value_of_debt(1000.0, 60.0, kd, maturity)
        assert out["A"] == pytest.approx(
            cc.market_value_of_debt(1000.0, 60.0, 0.05, 1.0)
        )
        assert out["B"] == pytest.approx(
            cc.market_value_of_debt(1000.0, 60.0, 0.10, 30.0)
        )

    def test_zero_cost_of_debt(self):
        assert cc.market_value_of_debt(100.0, 5.0, 0.0, 4.0) == pytest.approx(120.0)
        out = cc.market_value_of_debt(100.0, 5.0, np.array([0.0, 0.05]), 4.0)
        assert_allclose(out, [120.0, 100.0])
        series = cc.market_value_of_debt(
            100.0, 5.0, 0.0, pd.Series({"a": 2.0, "b": 4.0})
        )
        assert_allclose(series.to_numpy(), [110.0, 120.0])

    def test_cost_of_debt_domain(self):
        with pytest.raises(ValueError, match="cost_of_debt"):
            cc.market_value_of_debt(100.0, 5.0, -1.0, 4.0)


class TestHybrids:
    @pytest.mark.book
    def test_ford_preferred(self):
        # Illustration 8.13 (p. 314): $1.875 / $26.475 = 7.08 %. Ford's cost
        # of equity 3.5 % + 1.40 x 5 % = 10.5 % (the translation drops the
        # 5 % premium) and after-tax cost of debt 8.50 % (1 - 0.40) = 5.10 %.
        assert cc.cost_of_preferred_stock(1.875, 26.475) == pytest.approx(
            0.0708, abs=5e-5
        )
        assert cc.capm_cost_of_equity(0.035, 1.40, 0.05) == pytest.approx(0.105)
        assert cc.after_tax_cost_of_debt(0.085, 0.40) == pytest.approx(0.051)

    @pytest.mark.book
    def test_mgm_convertible(self):
        # Illustration 8.14 (p. 314): a 4.25 % convertible with four years
        # left, trading at 112 % of par, when straight debt would cost 10 %
        # (annual coupons): straight bond $818, conversion option $302.
        res = cc.convertible_bond_components(1120.0, 1000.0, 0.0425, 0.10, 4.0)
        assert isinstance(res, cc.ConvertibleBondResult)
        assert res.straight_debt == pytest.approx(818.0, abs=0.5)
        assert res.conversion_option == pytest.approx(302.0, abs=0.5)

    @pytest.mark.book
    def test_mgm_convertible_issue(self):
        # p. 314: for the whole $1.15 billion issue worth $1.288 billion the
        # book prints debt $916 million and equity $372 million. 916 is
        # 0.818 x 1,120: the per-bond straight value applied to $1,120 million
        # instead of the $1,150 million face value. The split consistent with
        # the per-bond figures is $940 million of debt and $348 million of
        # equity.
        res = cc.convertible_bond_components(1288.0, 1150.0, 0.0425, 0.10, 4.0)
        assert res.straight_debt == pytest.approx(940.0, abs=0.5)
        assert res.conversion_option == pytest.approx(348.0, abs=0.5)

    @given(
        st.floats(500.0, 2000.0),
        st.floats(0.0, 0.1),
        st.floats(0.01, 0.2),
        st.floats(0.5, 20.0),
    )
    def test_components_add_up(self, price, coupon, kd, n):
        res = cc.convertible_bond_components(price, 1000.0, coupon, kd, n)
        assert res.straight_debt + res.conversion_option == pytest.approx(price)

    def test_semiannual_coupons(self):
        res = cc.convertible_bond_components(
            1050.0, 1000.0, 0.06, 0.06, 5.0, frequency=2
        )
        assert res.straight_debt == pytest.approx(1000.0)
        assert res.conversion_option == pytest.approx(50.0)

    def test_series(self):
        prices = pd.Series([1100.0, 1200.0], index=["A", "B"])
        res = cc.convertible_bond_components(prices, 1000.0, 0.03, 0.08, 4.0)
        assert list(res.conversion_option.index) == ["A", "B"]

    def test_series_are_matched_by_label(self):
        kd = pd.Series({"B": 0.10, "A": 0.05})
        maturity = pd.Series({"A": 1.0, "B": 30.0})
        res = cc.convertible_bond_components(1100.0, 1000.0, 0.05, kd, maturity)
        assert res.straight_debt["A"] == pytest.approx(1000.0)
        single = cc.convertible_bond_components(1100.0, 1000.0, 0.05, 0.10, 30.0)
        assert res.straight_debt["B"] == pytest.approx(single.straight_debt)

    def test_matches_tvm_bond_price(self):
        res = cc.convertible_bond_components(
            1100.0, 1000.0, 0.05, 0.07, 6.5, frequency=2
        )
        expected = tvm.bond_price(1000.0, 0.05, 0.07, 6.5, frequency=2)
        assert res.straight_debt == pytest.approx(expected)

    def test_low_cost_of_debt_gives_negative_option(self):
        # A convertible worth less than its straight bond: the straight-debt
        # rate is too low for the issuer.
        low = cc.convertible_bond_components(900.0, 1000.0, 0.05, 0.03, 5.0)
        high = cc.convertible_bond_components(900.0, 1000.0, 0.05, 0.08, 5.0)
        assert low.conversion_option < 0.0 < high.conversion_option

    @pytest.mark.parametrize("frequency", [0, -1, 1.5, True])
    def test_bad_frequency(self, frequency):
        with pytest.raises(ValueError, match="frequency"):
            cc.convertible_bond_components(
                1100.0, 1000.0, 0.05, 0.08, 4.0, frequency=frequency
            )


class TestWacc:
    def test_basic(self):
        assert cc.wacc(0.10, 0.06, 0.40, 0.30) == pytest.approx(0.07 + 0.06 * 0.6 * 0.3)

    def test_preferred(self):
        out = cc.wacc(
            0.10, 0.06, 0.40, 0.30, preferred_to_capital=0.1, cost_of_preferred=0.08
        )
        assert out == pytest.approx(0.10 * 0.6 + 0.06 * 0.6 * 0.3 + 0.08 * 0.1)

    def test_no_debt_equals_cost_of_equity(self):
        assert cc.wacc(0.09, 0.05, 0.3, 0.0) == pytest.approx(0.09)

    def test_invalid_weights(self):
        with pytest.raises(ValueError, match="capital weights"):
            cc.wacc(0.1, 0.05, 0.3, 1.2)
        with iv.config_context(invalid="nan"):
            out = cc.wacc(0.1, 0.05, 0.3, np.array([0.3, 1.2]))
        assert np.isnan(out[1])

    def test_after_tax_cost_of_debt(self):
        assert cc.after_tax_cost_of_debt(0.05, 0.4) == pytest.approx(0.03)

    @pytest.mark.book
    def test_market_versus_book_weights(self):
        # p. 318: cost of equity 15 %, after-tax cost of debt 5 %; market
        # debt/capital 10 % gives 14 %, book debt/capital 30 % gives 12 %.
        assert cc.wacc(0.15, 0.05, 0.0, 0.10) == pytest.approx(0.14)
        assert cc.wacc(0.15, 0.05, 0.0, 0.30) == pytest.approx(0.12)

    @pytest.mark.book
    def test_boeing(self):
        # Illustration 8.17 (p. 321): 10.28 % (0.8755) + 3.90 % (0.1245) = 9.49 %.
        assert cc.wacc(0.1028, 0.06, 0.35, 0.1245) == pytest.approx(0.0949, abs=5e-5)


class TestCostOfCapital:
    @pytest.mark.book
    def test_boeing(self):
        # Illustration 8.17 with the market values of illustration 8.16
        # (pp. 320-321): debt $7,847 million, equity $55,197 million.
        res = cc.cost_of_capital(0.1028, 0.06, 0.35, equity=55_197.0, debt=7_847.0)
        assert isinstance(res, cc.CostOfCapitalResult)
        assert res.debt_weight == pytest.approx(0.1245, abs=5e-5)
        assert res.equity_weight == pytest.approx(0.8755, abs=5e-5)
        assert res.after_tax_cost_of_debt == pytest.approx(0.039)
        assert res.debt_to_equity == pytest.approx(0.1422, abs=5e-5)
        assert res.cost_of_capital == pytest.approx(0.0949, abs=5e-5)

    @pytest.mark.book
    def test_embraer_gross_debt(self):
        # Illustration 8.18 (p. 321): 8.31 % [12,729 / 15,644] +
        # 4.82 % [2,915 / 15,644] = 7.66 %.
        res = cc.cost_of_capital(0.0831, 0.073, 0.34, equity=12_729.0, debt=2_915.0)
        assert res.cost_of_capital == pytest.approx(0.0766, abs=5e-5)

    @pytest.mark.book
    def test_embraer_net_debt(self):
        # Illustration 8.18 (p. 321), net debt version. The book prints cash
        # of 4,437, which would make net debt -1,522; all its ratios use the
        # printed net debt of -1,422.
        net_debt = -1_422.0
        beta = cc.lever_beta(0.75, net_debt / 12_729.0, 0.34)
        assert beta == pytest.approx(0.695, abs=5e-4)
        # 3.8 % + 0.695 (4 %) + 0.27 (3.66 %) = 7.57 % (lambda term inline).
        ke = cc.capm_cost_of_equity(0.038, 0.695, 0.04) + 0.27 * 0.0366
        assert ke == pytest.approx(0.0757, abs=5e-5)
        res = cc.cost_of_capital(ke, 0.073, 0.34, equity=12_729.0, debt=net_debt)
        # Weights: the book prints 112.57 % and -12.57 % (truncated; also
        # -12.58 % two lines earlier) for 112.58 % and -12.58 %.
        assert res.equity_weight == pytest.approx(1.1257, abs=1e-4)
        assert res.debt_weight == pytest.approx(-0.1258, abs=5e-5)
        # 7.57 % [12,729 / 11,307] + 4.82 % [-1,422 / 11,307] = 7.91 % (the
        # translation prints the first term as "0,75 %").
        assert res.cost_of_capital == pytest.approx(0.0791, abs=5e-5)

    @given(
        st.floats(0.02, 0.3),
        st.floats(0.0, 0.2),
        taxes,
        st.floats(1.0, 1e6),
        st.floats(0.0, 1e6),
    )
    def test_matches_wacc(self, ke, kd, t, equity, debt):
        res = cc.cost_of_capital(ke, kd, t, equity=equity, debt=debt)
        assert res.cost_of_capital == pytest.approx(
            cc.wacc(ke, kd, t, debt / (debt + equity))
        )
        assert res.equity_weight + res.debt_weight == pytest.approx(1.0)

    def test_preferred_stock(self):
        res = cc.cost_of_capital(
            0.10,
            0.06,
            0.4,
            equity=60.0,
            debt=30.0,
            preferred=10.0,
            cost_of_preferred=0.08,
        )
        assert res.preferred_weight == pytest.approx(0.1)
        assert res.cost_of_capital == pytest.approx(
            cc.wacc(
                0.10, 0.06, 0.4, 0.3, preferred_to_capital=0.1, cost_of_preferred=0.08
            )
        )

    def test_series_inputs(self):
        equity = pd.Series([100.0, 50.0], index=["A", "B"])
        res = cc.cost_of_capital(0.1, 0.05, 0.3, equity=equity, debt=50.0)
        assert list(res.cost_of_capital.index) == ["A", "B"]
        assert res.debt_weight["B"] == pytest.approx(0.5)

    def test_array_broadcasting(self):
        res = cc.cost_of_capital(
            np.array([0.09, 0.11])[:, None],
            0.05,
            0.3,
            equity=100.0,
            debt=np.array([0.0, 25.0, 50.0]),
        )
        assert res.cost_of_capital.shape == (2, 3)
        assert res.cost_of_capital[0, 0] == pytest.approx(0.09)

    def test_result_views(self):
        res = cc.cost_of_capital(0.1, 0.05, 0.3, equity=80.0, debt=20.0)
        assert "cost_of_capital" in res.summary()
        assert res.to_series()["debt_weight"] == pytest.approx(0.2)


class TestRatios:
    def test_ratios(self):
        assert cc.debt_to_capital_ratio(30.0, 70.0) == pytest.approx(0.3)
        assert cc.debt_to_equity_ratio(30.0, 70.0) == pytest.approx(30 / 70)
        assert cc.interest_coverage_ratio(615.0, 100.0) == pytest.approx(6.15)

    def test_ratio_domain(self):
        with pytest.raises(ValueError):
            cc.debt_to_equity_ratio(1.0, 0.0)
        with pytest.raises(ValueError):
            cc.debt_to_capital_ratio(0.0, 0.0)

    def test_zero_interest_is_infinite_coverage(self):
        assert np.isinf(cc.interest_coverage_ratio(10.0, 0.0))
        assert cc.synthetic_rating(cc.interest_coverage_ratio(10.0, 0.0)) == "AAA"

    @pytest.mark.book
    def test_boeing_market_and_book_ratios(self):
        # Illustration 8.16 (p. 320): market D/E 14.22 %, D/(D+E) 12.45 %;
        # book D/E 56.61 %, D/(D+E) 36.15 %.
        assert cc.debt_to_equity_ratio(7_847.0, 55_197.0) == pytest.approx(
            0.1422, abs=5e-5
        )
        assert cc.debt_to_capital_ratio(7_847.0, 55_197.0) == pytest.approx(
            0.1245, abs=5e-5
        )
        assert cc.debt_to_equity_ratio(6_972.0, 12_316.0) == pytest.approx(
            0.5661, abs=5e-5
        )
        assert cc.debt_to_capital_ratio(6_972.0, 12_316.0) == pytest.approx(
            0.3615, abs=5e-5
        )


class TestSyntheticRating:
    @pytest.mark.book
    def test_book_small_firm(self):
        # Book, ch. 8 (p. 309): coverage 6.15 for a small firm -> A, spread 1.00 %.
        assert cc.synthetic_rating(6.15) == "A"
        assert cc.synthetic_default_spread(6.15) == pytest.approx(0.01)

    @pytest.mark.parametrize(
        ("coverage", "small", "large"),
        [
            (13.0, "AAA", "AAA"),
            (12.5, "AAA", "AAA"),
            (9.0, "A+", "AAA"),
            (5.0, "A-", "A"),
            (3.2, "BB", "A-"),
            (1.0, "CC", "CCC"),
            (0.3, "D", "C"),
            (-5.0, "D", "D"),
        ],
    )
    def test_table_boundaries(self, coverage, small, large):
        assert cc.synthetic_rating(coverage, table="small") == small
        assert cc.synthetic_rating(coverage, table="large") == large

    def test_vectorised_and_series(self):
        cov = pd.Series([10.0, np.nan], index=["x", "y"])
        ratings = cc.synthetic_rating(cov)
        assert ratings["x"] == "AA" and pd.isna(ratings["y"])
        spreads = cc.synthetic_default_spread(cov)
        assert spreads["x"] == pytest.approx(0.0065) and np.isnan(spreads["y"])

    def test_custom_table(self):
        table = pd.DataFrame(
            {
                "min_coverage": [-np.inf, 3.0],
                "rating": ["junk", "good"],
                "default_spread": [0.05, 0.01],
            }
        )
        assert cc.synthetic_rating(4.0, table=table) == "good"
        assert cc.synthetic_default_spread(1.0, table=table) == pytest.approx(0.05)

    def test_custom_table_missing_columns(self):
        with pytest.raises(ValueError, match="lacks columns"):
            cc.synthetic_rating(1.0, table=pd.DataFrame({"rating": ["A"]}))

    def test_unknown_table(self):
        with pytest.raises(ValueError, match="kind must be one of"):
            cc.synthetic_rating(1.0, table="medium")


# --------------------------------------------------------------------------
# Kinds: every vectorised formula keeps pandas labels, returns floats for
# floats and broadcasts arrays.
# --------------------------------------------------------------------------

KINDS = [
    pytest.param(lambda x: cc.jensens_alpha(0.005, x, 0.004), id="jensens_alpha"),
    pytest.param(
        lambda x: cc.jensens_alpha(0.005 * x, 0.9, 0.004, periods_per_year=12),
        id="jensens_alpha_annual",
    ),
    pytest.param(lambda x: cc.adjusted_beta(x), id="adjusted_beta"),
    pytest.param(
        lambda x: cc.bottom_up_beta_standard_error(x, 25), id="bottom_up_stderr"
    ),
    pytest.param(lambda x: cc.degree_of_operating_leverage(x, 0.1), id="dol"),
    pytest.param(lambda x: cc.remove_operating_leverage(x, 0.3), id="remove_op"),
    pytest.param(lambda x: cc.add_operating_leverage(x, 0.3), id="add_op"),
    pytest.param(lambda x: cc.cash_adjusted_beta(x, 0.1), id="cash_adjusted_beta"),
    pytest.param(lambda x: cc.pretax_cost_of_debt(0.04, 0.01 * x), id="pretax"),
    pytest.param(
        lambda x: cc.market_value_of_debt(100.0, 6.0, 0.05, 5.0 * x), id="mv_debt"
    ),
    pytest.param(lambda x: cc.cost_of_preferred_stock(x, 25.0), id="preferred"),
    pytest.param(lambda x: cc.lever_beta(x, 0.4, 0.3, debt_beta=0.1), id="lever"),
    pytest.param(lambda x: cc.unlever_beta(x, 0.4, 0.3, debt_beta=0.1), id="unlever"),
    pytest.param(
        lambda x: cc.interest_coverage_ratio(100.0 * x, 10.0, lease_expense=5.0),
        id="coverage",
    ),
    pytest.param(
        lambda x: (
            cc.convertible_bond_components(
                1100.0, 1000.0, 0.03, 0.08, 4.0 * x
            ).straight_debt
        ),
        id="convertible",
    ),
    pytest.param(
        lambda x: (
            cc.cost_of_capital(
                0.1, 0.05, 0.3, equity=100.0 * x, debt=20.0
            ).cost_of_capital
        ),
        id="cost_of_capital",
    ),
]


@pytest.mark.parametrize("func", KINDS)
def test_series_keeps_index(func):
    out = func(pd.Series([0.8, 1.2], index=["x", "y"]))
    assert isinstance(out, pd.Series)
    assert list(out.index) == ["x", "y"]


@pytest.mark.parametrize("func", KINDS)
def test_float_gives_float(func):
    assert type(func(1.0)) is float


@pytest.mark.parametrize("func", KINDS)
def test_array_gives_array(func):
    out = func(np.array([[0.8], [1.2]]))
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 1)


def test_two_argument_broadcasting():
    out = cc.remove_operating_leverage(
        np.array([0.8, 1.0])[:, None], np.array([0.1, 0.2, 0.3])
    )
    assert out.shape == (2, 3)
    assert out[1, 2] == pytest.approx(1.0 / 1.3)
    out = cc.market_value_of_debt(
        np.array([100.0, 200.0])[:, None], 6.0, np.array([0.05, 0.06, 0.07]), 5.0
    )
    assert out.shape == (2, 3)


# --------------------------------------------------------------------------
# Invalid inputs: every domain check under each policy.
# --------------------------------------------------------------------------

DOMAIN_CASES = [
    pytest.param(
        lambda x: cc.remove_operating_leverage(0.5, x),
        0.3,
        -0.2,
        "fixed_to_variable",
        id="remove_operating_leverage",
    ),
    pytest.param(
        lambda x: cc.add_operating_leverage(0.5, x),
        0.3,
        -0.2,
        "fixed_to_variable",
        id="add_operating_leverage",
    ),
    pytest.param(
        lambda x: cc.cash_adjusted_beta(1.0, x),
        0.1,
        1.0,
        "cash_to_value",
        id="cash_adjusted_beta",
    ),
    pytest.param(
        lambda x: cc.adjusted_beta(0.8, weight=x),
        0.67,
        1.5,
        "weight",
        id="adjusted_beta",
    ),
    pytest.param(
        lambda x: cc.degree_of_operating_leverage(0.1, x),
        0.05,
        0.0,
        "revenue_growth",
        id="degree_of_operating_leverage",
    ),
    pytest.param(
        lambda x: cc.bottom_up_beta_standard_error(0.5, x),
        25.0,
        0.0,
        "n_firms",
        id="stderr_n_firms",
    ),
    pytest.param(
        lambda x: cc.bottom_up_beta_standard_error(x, 25.0),
        0.5,
        -0.1,
        "standard_error",
        id="stderr_negative",
    ),
    pytest.param(
        lambda x: cc.jensens_alpha(x, 1.0, 0.0, periods_per_year=12),
        0.01,
        -1.5,
        "greater than -1",
        id="jensens_alpha_compounding",
    ),
    pytest.param(
        lambda x: cc.cost_of_preferred_stock(1.0, x),
        20.0,
        0.0,
        "preferred_price",
        id="cost_of_preferred_stock",
    ),
    pytest.param(
        lambda x: cc.market_value_of_debt(100.0, 5.0, 0.06, x),
        5.0,
        -1.0,
        "maturity",
        id="market_value_of_debt_maturity",
    ),
    pytest.param(
        lambda x: cc.market_value_of_debt(x, 5.0, 0.06, 5.0),
        100.0,
        -1.0,
        "book_debt",
        id="market_value_of_debt_book",
    ),
    pytest.param(
        lambda x: (
            cc.convertible_bond_components(x, 1000.0, 0.04, 0.08, 4.0).conversion_option
        ),
        1100.0,
        -1.0,
        "market_value",
        id="convertible_price",
    ),
    pytest.param(
        lambda x: (
            cc.convertible_bond_components(1100.0, x, 0.04, 0.08, 4.0).straight_debt
        ),
        1000.0,
        0.0,
        "face_value",
        id="convertible_face",
    ),
    pytest.param(
        lambda x: (
            cc.convertible_bond_components(1100.0, 1000.0, 0.04, 0.08, x).straight_debt
        ),
        4.0,
        -1.0,
        "maturity",
        id="convertible_maturity",
    ),
    pytest.param(
        lambda x: (
            cc.cost_of_capital(0.1, 0.05, 0.3, equity=x, debt=10.0).cost_of_capital
        ),
        90.0,
        -5.0,
        "equity",
        id="cost_of_capital_equity",
    ),
    pytest.param(
        lambda x: cc.cost_of_capital(0.1, 0.05, 0.3, equity=10.0, debt=x).debt_weight,
        5.0,
        -20.0,
        "positive",
        id="cost_of_capital_total",
    ),
    pytest.param(
        lambda x: (
            cc.cost_of_capital(
                0.1, 0.05, 0.3, equity=10.0, debt=5.0, preferred=x
            ).preferred_weight
        ),
        1.0,
        -1.0,
        "preferred",
        id="cost_of_capital_preferred",
    ),
    pytest.param(
        lambda x: cc.unlever_beta(1.0, x, 0.0, debt_beta=0.2),
        0.5,
        -2.0,
        "positive",
        id="unlever_beta_debt_beta",
    ),
]


@pytest.mark.parametrize(("func", "good", "bad", "match"), DOMAIN_CASES)
def test_domain_raise(func, good, bad, match):
    assert np.isfinite(func(good))
    with pytest.raises(ValueError, match=match):
        func(bad)


@pytest.mark.parametrize(("func", "good", "bad", "match"), DOMAIN_CASES)
def test_domain_nan(func, good, bad, match):
    with iv.config_context(invalid="nan"):
        out = func(np.array([good, bad]))
    assert np.isfinite(out[0])
    assert np.isnan(out[1])


@pytest.mark.parametrize(("func", "good", "bad", "match"), DOMAIN_CASES)
def test_domain_warn(func, good, bad, match):
    with (
        iv.config_context(invalid="warn"),
        pytest.warns(InvalidInputWarning, match=match),
    ):
        out = func(np.array([good, bad]))
    assert np.isnan(out[1])
