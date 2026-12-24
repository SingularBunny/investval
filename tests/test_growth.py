from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import tvm
from investval.exceptions import InvalidInputWarning, NotFittedError
from investval.growth import (
    GrowthRangeResult,
    HistoricalGrowth,
    LogLinearGrowthResult,
    QuarterlyEarningsModel,
    RealGrowthResult,
    ShrinkageResult,
    compound_growth_rate,
    deflated_growth,
    earnings_growth_rate,
    empirical_bayes_shrinkage,
    equity_reinvestment_rate,
    fundamental_growth_ebit,
    fundamental_growth_eps,
    fundamental_growth_net_income,
    growth_range,
    log_linear_growth,
    marginal_return,
    real_growth,
    reinvestment_from_sales_to_capital,
    reinvestment_rate,
    return_on_capital,
    revenue_growth_from_market_share,
    revenue_projection,
    roe_from_roc,
    slope_standard_error,
    transition_path,
    weighted_growth_estimate,
)

PCT = 5e-5  # half a unit of the last digit of a percentage printed as 12.34 %

# Illustration 11.1, Motorola 1994-1999, pp. 391-392 (Russian ed.).
MOTOROLA = pd.DataFrame(
    {
        "revenue": [22245, 27037, 27973, 29794, 29398, 30931],
        "ebitda": [4151, 4850, 4268, 4276, 3019, 5398],
        "ebit": [2604, 2931, 1960, 1947, 822, 3216],
        "net_income": [1560, 1781, 1154, 1180, 212, 817],
    },
    index=pd.Index(range(1994, 2000), name="year"),
    dtype=float,
)

# Illustration 11.2, General Electric EPS 1991-2000, p. 393 (Russian ed.).
GE_EPS = pd.Series(
    [0.42, 0.41, 0.40, 0.58, 0.65, 0.72, 0.82, 0.93, 1.07, 1.27],
    index=pd.Index(range(1991, 2001), name="year"),
)


class TestHistoricalGrowth:
    @pytest.mark.book
    def test_motorola_arithmetic_geometric_and_std(self):
        # Illustration 11.1, pp. 391-392 (Russian ed.).
        est = HistoricalGrowth().fit(MOTOROLA)
        assert list(est.feature_names_in_) == list(MOTOROLA.columns)
        assert isinstance(est.arithmetic_mean_, pd.Series)
        assert_allclose(
            est.arithmetic_mean_, [0.0708, 0.1089, 0.4245, 0.3691], atol=PCT
        )
        assert_allclose(
            est.geometric_mean_, [0.0682, 0.0539, 0.0431, -0.1213], atol=PCT
        )
        assert_allclose(est.std_, [0.0861, 0.4156, 1.4178, 1.4388], atol=PCT)
        # Year-by-year changes printed in the table.
        assert est.growth_rates_.loc[1999, "ebit"] == pytest.approx(2.9124, abs=PCT)
        assert est.growth_rates_.loc[1996, "net_income"] == pytest.approx(
            -0.3520, abs=PCT
        )
        assert list(est.growth_rates_.index) == list(range(1995, 2000))

    @pytest.mark.book
    def test_general_electric_means_and_regressions(self):
        # Illustration 11.2, pp. 393-394 (Russian ed.).
        est = HistoricalGrowth().fit(GE_EPS)
        assert est.arithmetic_mean_ == pytest.approx(0.1379, abs=PCT)
        assert est.geometric_mean_ == pytest.approx(0.1308, abs=PCT)
        # Linear regression EPS = 0.2033 + 0.0952 t, R^2 = 94.5 %. (The
        # Russian text prints "0.0952 EPS" and numbers the years "-1, -2, ...";
        # the time variable is t = 1, 2, ..., 10.)
        assert est.linear_intercept_ == pytest.approx(0.2033, abs=5e-5)
        assert est.linear_slope_ == pytest.approx(0.0952, abs=5e-5)
        assert est.linear_r2_ == pytest.approx(0.945, abs=5e-4)
        # Growth = slope / average EPS = 0.0952 / 0.727 = 13.10 %.
        assert est.linear_ == pytest.approx(0.1310, abs=PCT)
        # Log-linear regression ln(EPS) = -1.1288 + 0.1335 t: the book reads
        # the slope itself as the compounded growth rate, 13.35 %.
        assert est.log_linear_intercept_ == pytest.approx(-1.1288, abs=5e-5)
        assert est.log_linear_ == pytest.approx(0.1335, abs=PCT)
        assert est.log_linear_annual_ == pytest.approx(np.expm1(est.log_linear_))
        # The book prints R^2 = 95.8 % for the log-linear fit; that is the
        # adjusted R^2, 1 - (1 - R^2)(n - 1)/(n - 2), of an unadjusted 96.25 %.
        n = GE_EPS.size
        adjusted = 1 - (1 - est.log_linear_r2_) * (n - 1) / (n - 2)
        assert adjusted == pytest.approx(0.958, abs=5e-4)
        assert est.n_features_in_ == 1
        assert isinstance(est.arithmetic_mean_, float)
        assert list(est.growth_rates_.index) == list(range(1992, 2001))

    @pytest.mark.book
    def test_aracruz_negative_earnings(self):
        # Illustration 11.3, Aracruz EPS 1995-2000, p. 395 (Russian ed.).
        eps = [0.302, 0.041, 0.017, -0.067, 0.065, 0.437]
        standard = HistoricalGrowth().fit(eps)
        # Growth out of the loss year (1999) has a negative base and is
        # undefined, and so is the arithmetic mean of the yearly rates.
        assert np.isnan(standard.growth_rates_[3])
        assert np.isfinite(np.delete(standard.growth_rates_, 3)).all()
        assert np.isnan(standard.arithmetic_mean_)
        assert np.isnan(standard.log_linear_)
        # The geometric mean only looks at the end points, both positive.
        assert standard.geometric_mean_ == pytest.approx((0.437 / 0.302) ** 0.2 - 1)
        # The linear regression still works: average EPS is positive.
        assert np.isfinite(standard.linear_)
        absolute = HistoricalGrowth(method="absolute").fit(eps)
        assert absolute.growth_rates_[3] == pytest.approx(1.97, abs=0.005)
        assert np.isfinite(absolute.arithmetic_mean_)
        largest = HistoricalGrowth(method="max").fit(eps)
        assert largest.growth_rates_[3] == pytest.approx(2.03, abs=0.005)

    def test_two_dimensional_array(self):
        est = HistoricalGrowth().fit(MOTOROLA.to_numpy())
        assert isinstance(est.geometric_mean_, np.ndarray)
        assert est.geometric_mean_.shape == (4,)
        assert est.n_features_in_ == 4
        assert not hasattr(est, "feature_names_in_")

    @given(
        st.floats(0.1, 100.0),
        st.floats(-0.5, 1.0),
        st.integers(2, 30),
    )
    def test_constant_growth_identities(self, start, growth, n):
        # Earnings growing at a constant rate: every measure recovers it.
        eps = start * (1 + growth) ** np.arange(n)
        est = HistoricalGrowth().fit(eps)
        assert est.arithmetic_mean_ == pytest.approx(growth, abs=1e-9)
        assert est.geometric_mean_ == pytest.approx(growth, abs=1e-9)
        assert est.log_linear_annual_ == pytest.approx(growth, abs=1e-9)

    def test_too_short_series(self):
        with pytest.raises(ValueError, match="at least two"):
            HistoricalGrowth().fit([1.0])

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="method"):
            HistoricalGrowth(method="median").fit([1.0, 2.0])

    def test_not_fitted(self):
        est = HistoricalGrowth()
        assert est.get_params() == {"method": "standard"}
        with pytest.raises(NotFittedError):
            iv.base.check_is_fitted(est)


def _simulate_quarterly(model, params, n, seed):
    """Simulate one of the three seasonal models of ch. 11 (season of 4)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, 0.05, n)
    y = np.zeros(n)
    y[:5] = 1.0 + 0.1 * np.arange(5) % 4
    for t in range(5, n):
        if model == "foster":
            w_prev = y[t - 1] - y[t - 5]
            y[t] = y[t - 4] + params["ar"] * w_prev + params["intercept"] + e[t]
        elif model == "griffin_watts":
            th, big = params["ma"], params["seasonal_ma"]
            y[t] = (
                y[t - 1]
                + y[t - 4]
                - y[t - 5]
                + e[t]
                - th * e[t - 1]
                - big * e[t - 4]
                + th * big * e[t - 5]
            )
        else:
            w_prev = y[t - 1] - y[t - 5]
            y[t] = (
                y[t - 4]
                + params["ar"] * w_prev
                + params["intercept"]
                + e[t]
                - params["seasonal_ma"] * e[t - 4]
            )
    return y


class TestQuarterlyEarningsModel:
    @pytest.mark.parametrize(
        ("model", "params"),
        [
            ("foster", {"ar": 0.4, "intercept": 0.02}),
            ("griffin_watts", {"ma": 0.3, "seasonal_ma": 0.6}),
            ("brown_rozeff", {"ar": 0.5, "seasonal_ma": 0.4, "intercept": 0.01}),
        ],
    )
    def test_recovers_parameters(self, model, params):
        y = _simulate_quarterly(model, params, 1200, seed=7)
        est = QuarterlyEarningsModel(model=model).fit(y)
        assert sorted(est.params_.index) == sorted(params)
        for name, value in params.items():
            assert est.params_[name] == pytest.approx(value, abs=0.08)
        assert est.sigma_ == pytest.approx(0.05, rel=0.1)

    def test_forecast_continues_seasonal_pattern(self):
        # Quarterly pattern growing by 0.1 a year: every model forecasts the
        # next year as last year's quarters plus 0.1.
        pattern = np.array([1.0, 1.4, 0.8, 1.2])
        y = np.concatenate([pattern + 0.1 * k for k in range(8)])
        est = QuarterlyEarningsModel(model="foster").fit(y)
        assert_allclose(est.forecast(4), pattern + 0.8, atol=1e-8)
        assert_allclose(est.residuals_, 0.0, atol=1e-8)

    def test_griffin_watts_forecast_is_seasonal_random_walk_without_shocks(self):
        pattern = np.array([1.0, 1.4, 0.8, 1.2])
        y = np.concatenate([pattern + 0.1 * k for k in range(8)])
        est = QuarterlyEarningsModel(model="griffin_watts").fit(y)
        assert_allclose(est.forecast(2), pattern[:2] + 0.8, atol=1e-6)

    def test_series_input_labels_residuals(self):
        y = pd.Series(
            _simulate_quarterly("foster", {"ar": 0.2, "intercept": 0.0}, 40, 1)
        )
        est = QuarterlyEarningsModel().fit(y)
        assert isinstance(est.residuals_, pd.Series)
        assert est.residuals_.index[0] == 5
        assert est.forecast(3).shape == (3,)

    def test_errors(self):
        with pytest.raises(ValueError, match="model"):
            QuarterlyEarningsModel(model="arima").fit(np.ones(20))
        with pytest.raises(ValueError, match="observations"):
            QuarterlyEarningsModel().fit(np.ones(8))
        with pytest.raises(ValueError, match="missing"):
            QuarterlyEarningsModel().fit(np.r_[np.ones(19), np.nan])
        est = QuarterlyEarningsModel()
        with pytest.raises(NotFittedError):
            est.forecast(1)
        assert est.get_params() == {"model": "foster", "season": 4}


class TestEarningsGrowthRate:
    @pytest.mark.book
    def test_aracruz_denominators(self):
        # Illustration 11.3, p. 395 (Russian ed.). The book prints 192 % for
        # the absolute-value denominator; 0.132 / 0.067 = 197 % (typo).
        assert earnings_growth_rate(0.065, -0.067, method="absolute") == (
            pytest.approx(1.97, abs=0.005)
        )
        assert earnings_growth_rate(0.065, -0.067, method="max") == pytest.approx(
            2.03, abs=0.005
        )

    @pytest.mark.book
    def test_tesla_standard_formula_is_flagged(self):
        # Illustration 11.3, p. 394 (Russian ed.): EBIT of -$52m and -$154m.
        # The standard formula gives (-154 + 52) / -52 = +196.15 % although
        # earnings got worse; investval refuses to compute it.
        standard_formula = (-154.0 + 52.0) / -52.0
        assert standard_formula == pytest.approx(1.9615, abs=PCT)
        with pytest.raises(ValueError, match="previous_earnings must be positive"):
            earnings_growth_rate(-154.0, -52.0)
        # Dividing by the absolute value gives the economically right sign.
        assert earnings_growth_rate(-154.0, -52.0, method="absolute") == (
            pytest.approx(-1.9615, abs=PCT)
        )

    def test_standard(self):
        assert earnings_growth_rate(110.0, 100.0) == pytest.approx(0.10)
        assert type(earnings_growth_rate(110.0, 100.0)) is float

    def test_series_and_broadcasting(self):
        s = pd.Series([1.1, 2.4], index=["a", "b"])
        out = earnings_growth_rate(s, 1.0)
        assert list(out.index) == ["a", "b"]
        grid = earnings_growth_rate(np.array([[1.0], [2.0]]), np.array([0.5, 1.0]))
        assert_allclose(grid, [[1.0, 0.0], [3.0, 1.0]])

    def test_policies(self):
        with iv.config_context(invalid="nan"):
            out = earnings_growth_rate(np.array([1.0, 1.0]), np.array([0.5, -1.0]))
        assert out[0] == pytest.approx(1.0) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(earnings_growth_rate(1.0, 0.0, method="absolute"))
        with pytest.raises(ValueError, match="max"):
            earnings_growth_rate(-1.0, -2.0, method="max")

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="method"):
            earnings_growth_rate(1.0, 1.0, method="log")


class TestCompoundGrowthRate:
    @pytest.mark.book
    def test_footnote_three_year_growth(self):
        # Ch. 11 footnote, p. 420 (Russian ed.): 25 % over three years.
        assert compound_growth_rate(1.0, 1.25, 3) == pytest.approx(1.25 ** (1 / 3) - 1)

    @pytest.mark.book
    def test_general_electric_geometric_mean(self):
        # Illustration 11.2, p. 393: (1.27 / 0.42)^(1/9) - 1 = 13.08 %.
        assert compound_growth_rate(0.42, 1.27, 9) == pytest.approx(0.1308, abs=PCT)

    def test_kinds(self):
        s = pd.Series([2.0, 4.0], index=["x", "y"])
        out = compound_growth_rate(1.0, s, 1)
        assert list(out.index) == ["x", "y"]
        grid = compound_growth_rate(1.0, np.array([[1.21], [1.44]]), np.array([1, 2]))
        assert_allclose(grid, [[0.21, 0.1], [0.44, 0.2]])

    def test_policies(self):
        with pytest.raises(ValueError, match="positive"):
            compound_growth_rate(-1.0, 2.0, 3)
        with iv.config_context(invalid="nan"):
            assert np.isnan(compound_growth_rate(1.0, 2.0, 0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(compound_growth_rate(1.0, -2.0, 3))


class TestFundamentalGrowth:
    @pytest.mark.book
    def test_eps_growth_three_firms(self):
        # Illustration 11.5, p. 409 (Russian ed.): g = retention x ROE.
        firms = ["Consolidated Edison", "Procter & Gamble", "Intel"]
        roe = pd.Series([0.0979, 0.2009, 0.32], index=firms)
        retention = pd.Series([0.36, 0.5026, 0.70], index=firms)
        out = fundamental_growth_eps(retention, roe)
        assert list(out.index) == firms
        assert_allclose(out, [0.0352, 0.1010, 0.2240], atol=PCT)

    @pytest.mark.book
    def test_eps_growth_changing_roe_con_ed(self):
        # Illustration 11.8, pp. 413-414 (Russian ed.).
        # ROE rises from 9.79 % to 11 % on existing and new investments.
        assert fundamental_growth_eps(0.36, 0.11, base_roe=0.0979) == pytest.approx(
            0.1632, abs=PCT
        )
        # A year later growth settles at 0.11 x 0.36 = 3.96 %; the same as when
        # only new investments earn 11 %.
        assert fundamental_growth_eps(0.36, 0.11) == pytest.approx(0.0396, abs=PCT)
        # Only existing assets improve: new investments still earn 9.79 %.
        assert fundamental_growth_eps(
            0.36, 0.0979, base_roe=0.0979, existing_roe=0.11
        ) == pytest.approx(0.1588, abs=PCT)

    @pytest.mark.book
    def test_net_income_growth_three_firms(self):
        # Illustration 11.6, p. 410 (Russian ed.): Coca-Cola, Nestle, Sony.
        # Only net capital expenditure is printed, so depreciation is zero.
        net_income = np.array([11809.0, 34233.0, 126.33])
        net_capex = np.array([3006.0, 1394.0, -33.0])
        change_wc = np.array([335.0, 828.0, -15.0])
        net_debt = np.array([1848.0, 292.0, -14.0])
        rate = equity_reinvestment_rate(net_capex, 0.0, change_wc, net_debt, net_income)
        assert_allclose(rate, [0.1264, 0.0564, -0.2691], atol=PCT)
        growth = fundamental_growth_net_income(rate, np.array([0.4659, 0.6383, 0.0330]))
        assert_allclose(growth, [0.0589, 0.0360, -0.0089], atol=PCT)

    @pytest.mark.book
    def test_ebit_growth_changing_roc(self):
        # P. 419 (Russian ed.): ROC from 10 % to 11 %, reinvestment rate 40 %.
        # The text prints the extra term as (ROC_t - ROC_t-1) / ROC_t, but the
        # example divides by ROC_t-1, as for ROE in illustration 11.8.
        assert fundamental_growth_ebit(0.40, 0.11, base_roc=0.10) == pytest.approx(
            0.1440, abs=PCT
        )

    @pytest.mark.book
    def test_titan_cement_and_motorola(self):
        # Illustration 11.11, pp. 419-420 (Russian ed.).
        roc = return_on_capital(55467.0, 0.245, 135376.0)
        # 55467 x 0.755 / 135376 = 30.934 %; the book prints 30.94 % (rounding).
        assert roc == pytest.approx(0.3094, rel=5e-3)
        assert fundamental_growth_ebit(0.35, 0.29, base_roc=0.3094) == pytest.approx(
            0.0388, abs=PCT
        )
        # Motorola: ROC rises from 12.18 % to 17.22 % linearly over five years.
        assert fundamental_growth_ebit(
            0.5299, 0.1722, base_roc=0.1218, n_years=5
        ) == pytest.approx(0.1630, abs=PCT)

    @given(
        st.floats(0.0, 1.0),
        st.floats(0.01, 0.5),
        st.floats(0.01, 0.5),
        st.integers(1, 10),
    )
    def test_efficiency_term_identity(self, retention, roe, base_roe, n):
        # Growth with a changing ROE = steady-state growth + efficiency growth.
        steady = fundamental_growth_eps(retention, roe)
        total = fundamental_growth_eps(retention, roe, base_roe=base_roe, n_years=n)
        assert total - steady == pytest.approx((roe / base_roe) ** (1 / n) - 1)
        assert fundamental_growth_eps(retention, roe, base_roe=roe) == pytest.approx(
            steady
        )

    def test_broadcasting(self):
        out = fundamental_growth_ebit(np.array([[0.2], [0.5]]), np.array([0.1, 0.2]))
        assert_allclose(out, [[0.02, 0.04], [0.05, 0.10]])

    def test_policies(self):
        with pytest.raises(ValueError, match="base_roe"):
            fundamental_growth_eps(0.5, 0.1, base_roe=0.0)
        with iv.config_context(invalid="nan"):
            out = fundamental_growth_net_income(
                0.5, 0.1, base_roe=np.array([0.1, -0.1])
            )
        assert out[0] == pytest.approx(0.05) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(fundamental_growth_ebit(0.5, 0.1, base_roc=0.1, n_years=0))


class TestRoeFromRoc:
    @pytest.mark.book
    def test_three_firms(self):
        # Illustration 11.7, p. 411 (Russian ed.). Book inputs are rounded to
        # two decimals of a percent, so P&G and Intel are off by 0.01 point
        # (18.21 % and 29.17 % against 18.22 % and 29.16 %): rel=5e-3.
        roc = np.array([0.0666, 0.1219, 0.2789])
        de = np.array([1.0341, 0.5833, 0.0532])
        rate = np.array([0.0575, 0.0256, 0.0549])
        tax = np.array([0.3533, 0.2725, 0.2855])
        out = roe_from_roc(roc, de, rate, tax)
        assert out[0] == pytest.approx(0.0970, abs=PCT)
        assert_allclose(out, [0.0970, 0.1822, 0.2916], rtol=5e-3)

    @given(
        st.floats(0.0, 0.5),
        st.floats(0.0, 3.0),
        st.floats(0.0, 0.15),
        st.floats(0.0, 0.5),
    )
    def test_accounting_identity(self, roc, de, rate, tax):
        # Footnote p. 411: with E = 1, D = de and EBIT(1 - t) = ROC (D + E),
        # net income = ROC (D + E) - i (1 - t) D and ROE = NI / E.
        net_income = roc * (1 + de) - rate * (1 - tax) * de
        assert roe_from_roc(roc, de, rate, tax) == pytest.approx(net_income, abs=1e-12)

    def test_series(self):
        s = pd.Series([0.1, 0.2], index=["a", "b"])
        out = roe_from_roc(s, 0.5, 0.05, 0.4)
        assert list(out.index) == ["a", "b"]


class TestMarginalReturn:
    @pytest.mark.book
    def test_disney_marginal_roe(self):
        # Box "Average and marginal returns", p. 412 (Russian ed.).
        out = marginal_return(3963.0 - 3307.0, 35425.0 - 33667.0)
        assert out == pytest.approx(0.3732, abs=PCT)

    def test_kinds_and_policy(self):
        s = pd.Series([10.0, 20.0], index=["a", "b"])
        assert list(marginal_return(s, 100.0).index) == ["a", "b"]
        assert_allclose(marginal_return(np.array([1.0, 2.0]), 10.0), [0.1, 0.2])
        with pytest.raises(ValueError, match="change_in_capital"):
            marginal_return(1.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(marginal_return(1.0, 0.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            marginal_return(1.0, 0.0)


TATA = pd.DataFrame(
    {
        "ebit_after_tax": [12197, 12322, 25203, 15160, 13846],
        "capex": [8175, 11235, 24612, 44113, 40291],
        "depreciation": [5377, 6274, 6850, 7826, 25072],
        "change_in_working_capital": [4410, 23191, 4520, -37137, 957],
        "book_debt": [33621, 27142, 63293, 97479, 62805],
        "book_equity": [37019, 44602, 63054, 79717, 78395],
        "cash": [5546, 20209, 4838, 6998, 23973],
    },
    index=pd.Index(range(2005, 2010), name="year"),
    dtype=float,
)


class TestReinvestmentAndReturnOnCapital:
    @pytest.mark.book
    def test_tata_motors_2009(self):
        # Illustration 11.9, pp. 416-417 (Russian ed.), effective tax 21 %.
        rate = reinvestment_rate(40291.0, 25072.0, 957.0, 17527.0, 0.21)
        roc = return_on_capital(17527.0, 0.21, 78395.0 + 62805.0 - 23973.0)
        assert rate == pytest.approx(1.1683, abs=PCT)
        assert roc == pytest.approx(0.1181, abs=PCT)
        assert fundamental_growth_ebit(rate, roc) == pytest.approx(0.1380, abs=PCT)

    @pytest.mark.book
    def test_tata_motors_history(self):
        # Illustration 11.10, p. 417 (Russian ed.). Operating income is given
        # after taxes, hence tax_rate=0.
        t = TATA
        capital = t["book_debt"] + t["book_equity"] - t["cash"]
        rates = reinvestment_rate(
            t["capex"],
            t["depreciation"],
            t["change_in_working_capital"],
            t["ebit_after_tax"],
            0.0,
        )
        assert list(rates.index) == list(t.index)
        # 2006 is printed as 228.46 % where 28,152 / 12,322 = 228.469 %
        # (truncated, not rounded), hence rel=5e-3.
        assert_allclose(rates, [0.5910, 2.2846, 0.8841, -0.0561, 1.1683], rtol=5e-3)
        assert_allclose(rates.drop(2006), [0.5910, 0.8841, -0.0561, 1.1683], atol=PCT)
        rocs = return_on_capital(t["ebit_after_tax"], 0.0, capital)
        assert_allclose(rocs, [0.1874, 0.2391, 0.2074, 0.0891, 0.1181], atol=PCT)
        pooled_roc = return_on_capital(
            t["ebit_after_tax"], 0.0, capital, aggregate=True
        )
        assert pooled_roc == pytest.approx(0.1498, abs=PCT)
        # The book's aggregate column (capex 120,251, depreciation 46,022,
        # working capital -8,469, reinvestment 65,760, rate 83.53 %) is not the
        # sum of its yearly columns (128,426; 51,399; -4,059; 72,968): the
        # pooled rate of the printed years is 72,968 / 78,728 = 92.68 %.
        pooled_rate = reinvestment_rate(
            t["capex"],
            t["depreciation"],
            t["change_in_working_capital"],
            t["ebit_after_tax"],
            0.0,
            aggregate=True,
        )
        assert pooled_rate == pytest.approx(72968 / 78728)
        assert isinstance(pooled_rate, float)
        # The book's growth from its own (inconsistent) averages.
        assert fundamental_growth_ebit(0.8353, 0.1498) == pytest.approx(0.1251, abs=PCT)

    def test_aggregate_over_last_axis_of_a_dataframe(self):
        frame = pd.DataFrame([[1.0, 3.0], [2.0, 2.0]], index=["a", "b"])
        out = return_on_capital(frame, 0.0, 10.0, aggregate=True)
        assert list(out.index) == ["a", "b"]
        assert_allclose(out, [0.2, 0.2])
        arr = equity_reinvestment_rate(
            np.array([[2.0, 2.0]]),
            1.0,
            0.0,
            0.0,
            np.array([[4.0, 4.0]]),
            aggregate=True,
        )
        assert_allclose(arr, [0.25])

    def test_broadcasting(self):
        out = return_on_capital(
            np.array([[100.0], [200.0]]), 0.25, np.array([500.0, 1000.0])
        )
        assert_allclose(out, [[0.15, 0.075], [0.3, 0.15]])

    def test_policies(self):
        with pytest.raises(ValueError, match="positive"):
            reinvestment_rate(1.0, 0.0, 0.0, -10.0, 0.3)
        with pytest.raises(ValueError, match="net_income"):
            equity_reinvestment_rate(1.0, 0.0, 0.0, 0.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(return_on_capital(10.0, 0.3, 0.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(equity_reinvestment_rate(1.0, 0.0, 0.0, 0.0, -5.0))


class TestNegativeEarningsGrowth:
    @pytest.mark.book
    def test_market_share_box(self):
        # Box "Market size, market share and revenue growth", p. 426:
        # $70 bn toy market growing 3 % a year, 5 % share in ten years,
        # current revenue $100 m: compounded revenue growth of 46.98 %.
        out = revenue_growth_from_market_share(0.1, 70.0, 0.03, 0.05, 10)
        assert out == pytest.approx(0.4698, abs=PCT)

    @pytest.mark.book
    def test_linkedin_projection(self):
        # Illustrations 11.12-11.14, pp. 421-428 (Russian ed.). Linkedin:
        # revenue $243 m, margin 8.23 % moving halfway to 15 % every year,
        # sales-to-capital 2.20, invested capital $126 m, tax rate 40 %.
        growth = [0.80, 0.70, 0.60, 0.50, 0.40, 0.32, 0.24, 0.16, 0.08, 0.04]
        margins = transition_path(0.0823, 0.15, 10, gap_closed=0.5)
        assert_allclose(
            margins,
            [
                0.1162,
                0.1331,
                0.1415,
                0.1458,
                0.1479,
                0.1489,
                0.1495,
                0.1497,
                0.1499,
                0.1499,
            ],
            atol=PCT,
        )
        table = revenue_projection(
            243.0,
            growth,
            margins,
            sales_to_capital=2.20,
            base_invested_capital=126.0,
            tax_rate=0.40,
        )
        # Revenue (the EBIT table of p. 424 misprints year 1 as 473).
        assert_allclose(
            table["revenue"],
            [437, 744, 1190, 1785, 2498, 3298, 4089, 4744, 5123, 5328],
            atol=0.5,
        )
        assert_allclose(
            table["ebit"], [51, 99, 168, 260, 369, 491, 611, 710, 768, 799], atol=0.5
        )
        assert_allclose(
            table["reinvestment"],
            [88, 139, 203, 270, 324, 363, 360, 297, 172, 93],
            atol=0.5,
        )
        # Invested capital at the start of each year; the book prints 354 in
        # year 3 where the rounded columns sum to 353.
        assert_allclose(
            table["invested_capital"],
            [126, 214, 354, 556, 827, 1151, 1515, 1874, 2172, 2344],
            atol=1.0,
        )
        # Return on capital, years 2-10 (book: 27.70 ... 20.45 %). Year 1 in
        # the book reflects a loss carryforward the text does not give; the
        # rounded inputs move year 2 by 0.04 point, hence rel=5e-3.
        assert_allclose(
            table["roc"].iloc[1:],
            [0.2770, 0.2858, 0.2806, 0.2682, 0.2560, 0.2421, 0.2274, 0.2121, 0.2045],
            rtol=5e-3,
        )

    @pytest.mark.book
    def test_tesla_projection(self):
        # Illustrations 11.12-11.14, pp. 421-428 (Russian ed.). Tesla: revenue
        # $117 m, margin -69.87 % closing a third of the gap to 10 % each year,
        # sales-to-capital 2.00, invested capital $311 m. The printed revenue
        # path implies an unrounded base of about $116.8 m, so revenues match
        # to 0.2 %: rel=5e-3.
        growth = [1.50, 1.00, 0.80, 0.60, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05]
        margins = transition_path(-0.6987, 0.10, 10, gap_closed=1 / 3)
        assert_allclose(
            margins,
            [
                -0.4325,
                -0.2550,
                -0.1367,
                -0.0578,
                -0.0052,
                0.0299,
                0.0533,
                0.0688,
                0.0792,
                0.0861,
            ],
            atol=PCT,
        )
        table = revenue_projection(
            117.0, growth, margins, sales_to_capital=2.0, base_invested_capital=311.0
        )
        # Values printed as integers: half a unit plus the 0.2 % base effect.
        assert_allclose(
            table["revenue"],
            [292, 584, 1051, 1681, 2354, 3060, 3672, 4222, 4645, 4877],
            rtol=5e-3,
            atol=0.5,
        )
        assert_allclose(
            table["ebit"],
            [-126, -149, -144, -97, -12, 91, 196, 291, 368, 420],
            rtol=5e-3,
            atol=0.5,
        )
        assert_allclose(
            table["reinvestment"],
            [88, 146, 233, 315, 336, 353, 306, 275, 211, 116],
            rtol=5e-3,
            atol=0.5,
        )
        assert_allclose(
            table["invested_capital"].iloc[:3], [311, 398, 544], rtol=5e-3, atol=0.5
        )
        assert "roc" not in table.columns  # no tax rate given

    def test_loss_carryforward_shields_profits(self):
        table = revenue_projection(
            100.0, [0.0, 0.0, 0.0], [-0.10, 0.05, 0.10], tax_rate=0.25, nol=5.0
        )
        # Year 1 loss adds 10 to the 5 carried forward; year 2 profit of 5
        # uses 5 of 15; year 3 profit of 10 uses the last 10: no tax at all.
        assert_allclose(table["taxes"], [0.0, 0.0, 0.0])
        assert_allclose(table["nol"], [15.0, 10.0, 0.0])
        assert_allclose(table["ebit_after_tax"], [-10.0, 5.0, 10.0])

    def test_series_index_and_scalar_margin(self):
        growth = pd.Series([0.1, 0.1], index=[2026, 2027])
        table = revenue_projection(100.0, growth, 0.2)
        assert list(table.index) == [2026, 2027]
        assert_allclose(table["ebit"], [22.0, 24.2])

    def test_reinvestment_from_sales_to_capital(self):
        # P. 425 (Russian ed.): $1 bn of extra revenue at 2.5 needs $400 m.
        assert reinvestment_from_sales_to_capital(1000.0, 2.5) == pytest.approx(400.0)
        s = pd.Series([100.0, 200.0], index=["a", "b"])
        assert list(reinvestment_from_sales_to_capital(s, 2.0).index) == ["a", "b"]
        grid = reinvestment_from_sales_to_capital(
            np.array([[10.0], [20.0]]), np.array([1.0, 2.0])
        )
        assert_allclose(grid, [[10.0, 5.0], [20.0, 10.0]])
        with pytest.raises(ValueError, match="sales_to_capital"):
            reinvestment_from_sales_to_capital(1.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(reinvestment_from_sales_to_capital(1.0, -1.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            reinvestment_from_sales_to_capital(1.0, 0.0)

    def test_market_share_kinds_and_policies(self):
        s = pd.Series([0.05, 0.10], index=["low", "high"])
        out = revenue_growth_from_market_share(0.1, 70.0, 0.03, s, 10)
        assert list(out.index) == ["low", "high"]
        grid = revenue_growth_from_market_share(
            0.1, 70.0, np.array([[0.0], [0.03]]), np.array([0.05, 0.1]), 10
        )
        assert grid.shape == (2, 2)
        with pytest.raises(ValueError, match="positive"):
            revenue_growth_from_market_share(0.0, 70.0, 0.03, 0.05, 10)
        with iv.config_context(invalid="nan"):
            assert np.isnan(
                revenue_growth_from_market_share(0.1, 70.0, 0.03, -0.05, 10)
            )
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            revenue_growth_from_market_share(0.1, 70.0, -1.5, 0.05, 10)

    def test_projection_input_errors(self):
        with pytest.raises(ValueError, match="operating_margin"):
            revenue_projection(100.0, [0.1, 0.1], [0.1, 0.1, 0.1])
        with pytest.raises(ValueError, match="sales_to_capital"):
            revenue_projection(100.0, [0.1], 0.1, base_invested_capital=10.0)


class TestTransitionPath:
    @pytest.mark.book
    def test_linear_transition_coca_cola(self):
        # Illustration 13.8, p. 483 (Russian ed.): growth falls from 9.10 % to
        # 3 % and the payout ratio rises from 63.60 % to 80 % over five years.
        assert_allclose(
            transition_path(0.091, 0.03, 5),
            [0.0788, 0.0666, 0.0544, 0.0422, 0.0300],
            atol=PCT,
        )
        assert_allclose(
            transition_path(0.636, 0.80, 5),
            [0.6688, 0.7016, 0.7344, 0.7672, 0.8000],
            atol=PCT,
        )

    def test_kinds(self):
        start = pd.Series([0.2, 0.1], index=["a", "b"])
        out = transition_path(start, 0.05, 3)
        assert isinstance(out, pd.DataFrame)
        assert list(out.index) == ["a", "b"]
        assert list(out.columns) == [1, 2, 3]
        grid = transition_path(np.array([0.2, 0.1]), np.array([[0.0], [0.05]]), 2)
        assert grid.shape == (2, 2, 2)

    @given(st.floats(-1.0, 1.0), st.floats(-1.0, 1.0), st.integers(1, 20))
    def test_linear_path_ends_at_target(self, start, end, n):
        path = transition_path(start, end, n)
        assert path[-1] == pytest.approx(end, abs=1e-12)
        assert np.allclose(np.diff(path), (end - start) / n)

    def test_errors(self):
        with pytest.raises(ValueError, match="n_years"):
            transition_path(0.1, 0.0, 0)
        with pytest.raises(ValueError, match="gap_closed"):
            transition_path(0.1, 0.0, 3, gap_closed=1.5)
        with iv.config_context(invalid="nan"):
            assert np.isnan(transition_path(0.1, 0.0, 3, gap_closed=0.0)).all()


class TestWeightedGrowthEstimate:
    def test_weighted_average(self):
        out = weighted_growth_estimate([0.10, 0.20, 0.06], [0.5, 0.25, 0.25])
        assert out == pytest.approx(0.115)
        assert type(out) is float

    def test_series_aligns_and_dataframe_rows(self):
        estimates = pd.Series({"historical": 0.10, "analysts": 0.20})
        weights = pd.Series({"analysts": 3.0, "historical": 1.0})
        assert weighted_growth_estimate(estimates, weights) == pytest.approx(0.175)
        frame = pd.DataFrame(
            {"historical": [0.1, 0.0], "analysts": [0.2, 0.1]}, index=["x", "y"]
        )
        out = weighted_growth_estimate(frame, [1.0, 1.0])
        assert list(out.index) == ["x", "y"]
        assert_allclose(out, [0.15, 0.05])

    def test_array_rows(self):
        out = weighted_growth_estimate(np.array([[0.1, 0.3], [0.0, 0.2]]), [1.0, 3.0])
        assert_allclose(out, [0.25, 0.15])

    def test_policies(self):
        with pytest.raises(ValueError, match="weights"):
            weighted_growth_estimate([0.1, 0.2], [1.0, -1.0])
        with iv.config_context(invalid="nan"):
            assert np.isnan(weighted_growth_estimate([0.1, 0.2], [0.0, 0.0]))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            weighted_growth_estimate([0.1, 0.2], [0.0, 0.0])
        with pytest.raises(ValueError, match="length"):
            weighted_growth_estimate([0.1, 0.2], [1.0])


# ---------------------------------------------------------------------------
# Addition to the book: price growth from small samples
# ---------------------------------------------------------------------------

DAYS_PER_YEAR = 365.25


def _years(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((index - index[0]).days, dtype=float) / DAYS_PER_YEAR


def _exponential(growth, start="2024-01-01", periods=24, freq="MS", base=100.0):
    """Series growing at exactly ``growth`` a year, on actual calendar days."""
    dates = pd.date_range(start, periods=periods, freq=freq)
    return pd.Series(base * (1.0 + growth) ** _years(dates), index=dates)


def _noisy(growth, noise, *, periods=36, freq="MS", seed=0):
    series = _exponential(growth, periods=periods, freq=freq)
    rng = np.random.default_rng(seed)
    return series * np.exp(noise * rng.standard_normal(series.size))


class TestLogLinearGrowth:
    def test_exact_exponential_growth_is_recovered(self):
        fit = log_linear_growth(_exponential(0.21))
        assert isinstance(fit, LogLinearGrowthResult)
        assert type(fit.growth) is float and type(fit.n_obs) is int
        assert type(fit.spans_zero) is bool
        assert fit.growth == pytest.approx(0.21, abs=1e-12)
        assert fit.log_growth == pytest.approx(np.log(1.21), abs=1e-12)
        assert fit.standard_error == pytest.approx(0.0, abs=1e-12)
        assert fit.low == pytest.approx(0.21, abs=1e-9)
        assert fit.high == pytest.approx(0.21, abs=1e-9)
        assert fit.r_squared == pytest.approx(1.0)
        assert fit.n_obs == 24
        assert fit.n_years == pytest.approx(_years(_exponential(0.21).index)[-1])
        assert not fit.spans_zero

    def test_matches_ordinary_least_squares(self):
        from scipy import stats

        prices = _noisy(0.08, 0.05)
        fit = log_linear_growth(prices, confidence=0.90)
        ols = stats.linregress(_years(prices.index), np.log(prices.to_numpy()))
        assert fit.log_growth == pytest.approx(ols.slope)
        assert fit.standard_error == pytest.approx(ols.stderr)
        assert fit.r_squared == pytest.approx(ols.rvalue**2)
        half = stats.t.ppf(0.95, prices.size - 2) * ols.stderr
        assert fit.low == pytest.approx(np.expm1(ols.slope - half))
        assert fit.high == pytest.approx(np.expm1(ols.slope + half))
        assert fit.confidence == 0.90

    def test_times_in_years_for_arrays(self):
        prices = _noisy(0.08, 0.05)
        from_series = log_linear_growth(prices)
        from_array = log_linear_growth(prices.to_numpy(), _years(prices.index))
        assert from_array.growth == pytest.approx(from_series.growth)
        assert from_array.standard_error == pytest.approx(from_series.standard_error)

    def test_dataframe_one_fit_per_column_skipping_gaps(self):
        a = _noisy(0.08, 0.05, seed=1)
        b = _noisy(-0.03, 0.02, seed=2)
        b.iloc[[3, 10, 11]] = np.nan
        fit = log_linear_growth(pd.DataFrame({"a": a, "b": b}))
        assert isinstance(fit.growth, pd.Series)
        assert list(fit.growth.index) == ["a", "b"]
        assert fit.growth["a"] == pytest.approx(log_linear_growth(a).growth)
        assert fit.growth["b"] == pytest.approx(log_linear_growth(b.dropna()).growth)
        assert fit.n_obs.tolist() == [36, 33]
        assert fit.spans_zero.dtype == bool

    def test_two_dimensional_array_gives_arrays(self):
        a, b = _noisy(0.08, 0.05, seed=1), _noisy(0.02, 0.05, seed=2)
        values = np.column_stack([a.to_numpy(), b.to_numpy()])
        fit = log_linear_growth(values, _years(a.index))
        assert isinstance(fit.growth, np.ndarray) and fit.growth.shape == (2,)
        assert fit.growth[1] == pytest.approx(log_linear_growth(b).growth)

    def test_more_observations_give_a_narrower_range(self):
        # The interval shrinks as the sample grows: that makes it a
        # measurement, unlike a fixed "plus or minus two points".
        monthly = log_linear_growth(_noisy(0.08, 0.05, periods=36, freq="MS"))
        weekly = log_linear_growth(_noisy(0.08, 0.05, periods=156, freq="W"))
        assert weekly.high - weekly.low < monthly.high - monthly.low

    def test_range_is_asymmetric_and_bounded_below(self):
        # Computed on the log scale: a price cannot fall by more than 100 %.
        fit = log_linear_growth(_noisy(0.20, 0.30, periods=15))
        assert fit.high - fit.growth > fit.growth - fit.low
        assert fit.low > -1.0

    def test_window_shorter_than_a_year_is_not_annualised(self):
        short = _exponential(0.10, periods=6)
        with pytest.raises(ValueError, match="min_years"):
            log_linear_growth(short)
        assert log_linear_growth(short, min_years=0.0).growth == pytest.approx(0.10)
        with iv.config_context(invalid="nan"):
            fit = log_linear_growth(short)
        assert np.isnan(fit.growth) and np.isnan(fit.low) and fit.spans_zero
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            log_linear_growth(short)

    def test_policies(self):
        prices = _exponential(0.10)
        bad = prices.copy()
        bad.iloc[4] = 0.0
        with pytest.raises(ValueError, match="positive"):
            log_linear_growth(bad)
        with iv.config_context(invalid="nan"):
            assert np.isnan(log_linear_growth(bad).growth)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            log_linear_growth(bad)
        with pytest.raises(ValueError, match="three observations"):
            log_linear_growth(prices.iloc[[0, -1]])
        with iv.config_context(invalid="nan"):
            assert np.isnan(log_linear_growth(prices.iloc[[0, -1]]).growth)

    def test_structural_errors(self):
        with pytest.raises(TypeError, match="times"):
            log_linear_growth([100.0, 110.0, 121.0])
        with pytest.raises(ValueError, match="times"):
            log_linear_growth([100.0, 110.0, 121.0], [0.0, 1.0])
        with pytest.raises(ValueError, match="confidence"):
            log_linear_growth(_exponential(0.1), confidence=1.5)

    @given(
        growth=st.floats(-0.6, 1.5),
        periods=st.integers(13, 60),
    )
    def test_identity_exact_growth(self, growth, periods):
        fit = log_linear_growth(_exponential(growth, periods=periods))
        assert fit.growth == pytest.approx(growth, abs=1e-9)
        assert fit.standard_error == pytest.approx(0.0, abs=1e-9)


class TestSlopeStandardError:
    @given(seed=st.integers(0, 10_000), n=st.integers(4, 80))
    def test_identity_with_ordinary_least_squares(self, seed, n):
        from scipy import stats

        rng = np.random.default_rng(seed)
        t = np.arange(n, dtype=float)
        y = 0.05 * t + rng.standard_normal(n)
        ols = stats.linregress(t, y)
        if ols.rvalue**2 < 1e-9:
            return
        se = slope_standard_error(ols.slope, ols.rvalue**2, n)
        assert se == pytest.approx(ols.stderr, rel=1e-6)

    def test_higher_r_squared_means_smaller_error(self):
        weak, strong = slope_standard_error(0.086, [0.05, 0.60], 50)
        assert strong < weak

    def test_kinds(self):
        out = slope_standard_error(
            pd.Series([0.08, 0.10], index=["x", "y"]),
            0.3,
            pd.Series({"y": 60, "x": 40}),
        )
        assert list(out.index) == ["x", "y"]
        assert out["x"] == pytest.approx(slope_standard_error(0.08, 0.3, 40))
        grid = slope_standard_error(0.08, np.array([0.1, 0.5])[:, None], [10, 50, 200])
        assert grid.shape == (2, 3)
        assert type(slope_standard_error(0.08, 0.3, 40)) is float

    def test_perfect_fit_has_zero_error(self):
        assert slope_standard_error(0.08, 1.0, 10) == 0.0

    @pytest.mark.parametrize(
        ("slope", "r_squared", "n_obs", "match"),
        [
            (0.08, 0.0, 50, "r_squared"),
            (0.08, 1.2, 50, "r_squared"),
            (0.08, 0.3, 2, "n_obs"),
            (0.0, 0.3, 50, "slope"),
        ],
    )
    def test_policies(self, slope, r_squared, n_obs, match):
        with pytest.raises(ValueError, match=match):
            slope_standard_error(slope, r_squared, n_obs)
        with iv.config_context(invalid="nan"):
            assert np.isnan(slope_standard_error(slope, r_squared, n_obs))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            slope_standard_error(slope, r_squared, n_obs)


class TestGrowthRange:
    def test_estimate_is_kept_and_bracketed(self):
        out = growth_range(0.0934, 0.012, df=142)
        assert isinstance(out, GrowthRangeResult)
        assert out.estimate == 0.0934
        assert out.low < out.estimate < out.high
        assert type(out.low) is float and type(out.spans_zero) is bool

    def test_agrees_with_log_linear_growth(self):
        fit = log_linear_growth(_noisy(0.08, 0.05), confidence=0.9)
        out = growth_range(
            fit.growth,
            fit.standard_error,
            df=fit.n_obs - 2,
            confidence=0.9,
            n_years=fit.n_years,
        )
        assert out.low == pytest.approx(fit.low)
        assert out.high == pytest.approx(fit.high)
        assert out.spans_zero == fit.spans_zero

    def test_normal_quantile_without_degrees_of_freedom(self):
        out = growth_range(0.10, 0.02)
        z = 1.959963984540054
        assert out.low == pytest.approx(np.expm1(np.log1p(0.10) - z * 0.02))
        assert out.high == pytest.approx(np.expm1(np.log1p(0.10) + z * 0.02))

    def test_from_stored_r_squared_and_count(self):
        # Only the growth, R^2 and the number of points are stored: the
        # standard error follows from them exactly.
        def width(g, r2, n):
            se = slope_standard_error(np.log1p(g), r2, n)
            out = growth_range(g, se, df=n - 2)
            return out.high - out.low

        assert width(0.09, 0.2, 200) < width(0.09, 0.2, 10)
        assert width(0.09, 0.6, 50) < width(0.09, 0.05, 50)

    def test_spans_zero(self):
        # The practical question: is the asset getting dearer at all?
        wide = growth_range(0.03, slope_standard_error(np.log1p(0.03), 0.02, 40), df=38)
        assert wide.spans_zero
        sure = growth_range(
            0.09, slope_standard_error(np.log1p(0.09), 0.8, 200), df=198
        )
        assert not sure.spans_zero and sure.low > 0
        falling = growth_range(-0.09, 0.01, df=50)
        assert not falling.spans_zero and falling.high < 0
        # An unknown range cannot show that growth differs from zero.
        assert growth_range(np.nan, 0.01).spans_zero

    def test_kinds(self):
        g = pd.Series([0.05, 0.10], index=["a", "b"])
        out = growth_range(g, 0.02, df=30)
        assert list(out.low.index) == ["a", "b"]
        assert out.spans_zero.dtype == bool
        assert out.estimate.equals(g)
        grid = growth_range(np.array([0.0, 0.05, 0.1]), np.array([[0.01], [0.05]]))
        assert grid.low.shape == (2, 3) and grid.estimate.shape == (2, 3)

    def test_window_shorter_than_a_year(self):
        with pytest.raises(ValueError, match="min_years"):
            growth_range(0.10, 0.02, n_years=0.5)
        with iv.config_context(invalid="nan"):
            out = growth_range(0.10, 0.02, n_years=0.5)
        assert np.isnan(out.low) and out.spans_zero
        assert np.isfinite(growth_range(0.10, 0.02, n_years=0.5, min_years=0.25).low)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"growth": -1.0, "standard_error": 0.02}, "growth"),
            ({"growth": 0.1, "standard_error": -0.02}, "standard_error"),
            ({"growth": 0.1, "standard_error": 0.02, "df": 0}, "df"),
        ],
    )
    def test_policies(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            growth_range(**kwargs)
        with iv.config_context(invalid="nan"):
            assert np.isnan(growth_range(**kwargs).low)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            growth_range(**kwargs)


def _monthly_index(rate, start="2023-01-01", end="2026-10-01", skip=()):
    dates = pd.date_range(start, end, freq="MS")
    dates = dates[~dates.isin(pd.DatetimeIndex(skip))]
    t = np.asarray((dates - pd.Timestamp(start)).days, dtype=float) / DAYS_PER_YEAR
    return pd.Series(100.0 * (1.0 + rate) ** t, index=dates)


def _prices_21(start="2025-03-01", periods=19):
    return _exponential(0.21, start=start, periods=periods)


class TestRealGrowth:
    def test_fisher_identity_on_the_same_window(self):
        prices = _prices_21()  # March 2025 - September 2026
        out = real_growth(prices, _monthly_index(0.10))
        assert isinstance(out, RealGrowthResult)
        assert out.nominal_growth == pytest.approx(0.21, abs=1e-9)
        assert out.inflation == pytest.approx(0.10, abs=1e-9)
        assert out.growth == pytest.approx(0.10, abs=1e-9)
        assert out.growth == pytest.approx(tvm.nominal_to_real(0.21, 0.10))
        assert out.index_end == pd.Timestamp("2026-09-01")
        assert type(out.growth) is float and type(out.spans_zero) is bool

    def test_interval_deflates_the_nominal_interval(self):
        prices = _noisy(0.12, 0.04)
        index = _monthly_index(0.05, start="2023-06-01", end="2027-01-01")
        out = real_growth(prices, index)
        nominal = log_linear_growth(prices)
        assert out.low == pytest.approx(tvm.nominal_to_real(nominal.low, out.inflation))
        assert out.high == pytest.approx(
            tvm.nominal_to_real(nominal.high, out.inflation)
        )
        assert out.standard_error == pytest.approx(nominal.standard_error)

    def test_publication_lag_up_to_three_months_is_tolerated(self):
        prices = _prices_21()  # ends September 2026
        ends_june = _monthly_index(0.10, end="2026-06-01")
        assert real_growth(prices, ends_june).growth == pytest.approx(0.10, abs=1e-9)
        assert real_growth(prices, ends_june).index_end == pd.Timestamp("2026-06-01")
        ends_may = _monthly_index(0.10, end="2026-05-01")
        with pytest.raises(ValueError, match="max_lag_months"):
            real_growth(prices, ends_may)
        with iv.config_context(invalid="nan"):
            assert np.isnan(real_growth(prices, ends_may).growth)
        with pytest.raises(ValueError, match="max_lag_months"):
            real_growth(prices, ends_june, max_lag_months=0)

    def test_missing_month_inside_the_window_is_fine(self):
        # A statistics office may skip a month (no October 2025 CPI in the US).
        index = _monthly_index(0.03, skip=["2025-10-01"])
        out = real_growth(_prices_21(), index)
        assert out.inflation == pytest.approx(0.03, abs=1e-9)

    def test_index_starting_after_the_window_is_refused(self):
        index = _monthly_index(0.03, start="2025-06-01")
        with pytest.raises(ValueError, match="price_index"):
            real_growth(_prices_21(), index)

    def test_window_ends_at_the_last_price_date(self):
        # No inflation until September 2026, then a jump: the jump falls
        # after the last price and must not enter the window.
        dates = pd.date_range("2023-01-01", "2026-12-01", freq="MS")
        level = np.where(dates <= "2026-09-01", 100.0, 200.0)
        out = real_growth(_prices_21(), pd.Series(level, index=dates))
        assert out.growth == pytest.approx(0.21, abs=1e-9)

    def test_policies_and_structure(self):
        index = _monthly_index(0.03)
        bad = index.copy()
        bad.iloc[30] = -1.0
        with pytest.raises(ValueError, match="price_index must be positive"):
            real_growth(_prices_21(), bad)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            real_growth(_prices_21(), bad)
        with pytest.raises(TypeError, match="dates"):
            real_growth(_prices_21().reset_index(drop=True), index)
        with pytest.raises(TypeError, match="Series"):
            real_growth(_prices_21().to_numpy(), index)


def _rate(growth, start="2024-01-01", periods=36):
    return _exponential(growth, start=start, periods=periods, base=80.0)


class TestDeflatedGrowth:
    def test_growth_in_another_currency(self):
        # Prices every quarter, exchange rate monthly, both on the first day.
        prices = _exponential(0.21, start="2025-01-01", periods=7, freq="3MS")
        out = deflated_growth(prices, _rate(0.10))
        assert isinstance(out, LogLinearGrowthResult)
        assert out.growth == pytest.approx(0.10, abs=1e-9)
        assert out.growth == pytest.approx(tvm.nominal_to_real(0.21, 0.10))
        # Gold priced in the same currency rising as fast as the asset.
        assert deflated_growth(prices, _rate(0.21)).growth == pytest.approx(
            0.0, abs=1e-9
        )

    def test_real_growth_in_another_currency(self):
        prices = _exponential(0.21, start="2025-01-01", periods=7, freq="3MS")
        deflator = _rate(0.10) * _monthly_index(0.04, start="2024-01-01")
        out = deflated_growth(prices, deflator.dropna())
        assert out.growth == pytest.approx(1.10 / 1.04 - 1.0, abs=1e-9)

    def test_each_price_uses_the_rate_of_its_own_day(self):
        prices = pd.Series(
            [100.0, 110.0, 125.0],
            index=pd.to_datetime(["2025-01-10", "2025-07-03", "2026-01-20"]),
        )
        rate = pd.Series(
            [2.0, 4.0, 2.2, 2.5],
            index=pd.to_datetime(
                ["2025-01-01", "2025-07-04", "2025-07-01", "2026-01-15"]
            ),
        )
        out = deflated_growth(prices, rate)
        expected = log_linear_growth(prices / np.array([2.0, 2.2, 2.5]))
        assert out.growth == pytest.approx(expected.growth)

    def test_stale_or_missing_rate_is_refused(self):
        rate = pd.Series([80.0], index=pd.to_datetime(["2025-01-01"]))

        def prices(last_day):
            return pd.Series(
                [100.0, 101.0, 102.0],
                index=pd.to_datetime(["2025-01-02", "2025-01-05", last_day]),
            )

        ok = deflated_growth(
            prices("2025-01-10"), rate, max_staleness_days=14, min_years=0.0
        )
        assert np.isfinite(ok.growth)
        with pytest.raises(ValueError, match="max_staleness_days"):
            deflated_growth(
                prices("2025-01-20"), rate, max_staleness_days=14, min_years=0.0
            )
        before = pd.Series(
            [1.0, 2.0, 3.0],
            index=pd.to_datetime(["2024-12-31", "2025-01-05", "2025-01-09"]),
        )
        with pytest.raises(ValueError, match="deflator"):
            deflated_growth(before, rate, min_years=0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(deflated_growth(before, rate, min_years=0.0).growth)

    @given(seed=st.integers(0, 10_000), periods=st.integers(14, 40))
    def test_identity_slopes_subtract(self, seed, periods):
        # The least-squares slope is linear in the response: on the same
        # dates, slope of ln(P / D) = slope of ln P - slope of ln D.
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2024-01-01", periods=periods, freq="MS")
        p = pd.Series(np.exp(rng.normal(4.0, 0.3, periods)), index=dates)
        d = pd.Series(np.exp(rng.normal(1.0, 0.3, periods)), index=dates)
        out = deflated_growth(p, d)
        diff = log_linear_growth(p).log_growth - log_linear_growth(d).log_growth
        assert out.log_growth == pytest.approx(diff, abs=1e-9)

    def test_policies_and_structure(self):
        prices = _prices_21()
        rate = _rate(0.1)
        bad = rate.copy()
        bad.iloc[20] = 0.0
        with pytest.raises(ValueError, match="deflator must be positive"):
            deflated_growth(prices, bad)
        with iv.config_context(invalid="nan"):
            assert np.isnan(deflated_growth(prices, bad).growth)
        with pytest.raises(ValueError, match="duplicate"):
            deflated_growth(prices, pd.concat([rate, rate]))
        with pytest.raises(TypeError, match="dates"):
            deflated_growth(prices, rate.reset_index(drop=True))


# Efron and Morris (1977), Scientific American 236(5), p. 119: batting
# averages of 18 major-league players after their first 45 times at bat in
# 1970 (hits out of 45).
BASEBALL_HITS = pd.Series(
    [18, 17, 16, 15, 14, 14, 13, 12, 11, 11, 10, 10, 10, 10, 10, 9, 8, 7],
    index=[
        "Clemente", "F. Robinson", "F. Howard", "Johnstone", "Berry", "Spencer",
        "Kessinger", "L. Alvarado", "Santo", "Swoboda", "Unser", "Williams",
        "Scott", "Petrocelli", "E. Rodriguez", "Campaneris", "Munson", "Alvis",
    ],
)  # fmt: skip


def _corpus(n=100, mean=0.08, spread=0.03, se=0.02, seed=0):
    """Group growth rates with a real spread between groups plus noise."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(mean, spread, n)
    return truth + rng.normal(0.0, se, n), np.full(n, se)


class TestEmpiricalBayesShrinkage:
    def test_efron_morris_baseball(self):
        # Published example: grand average .265, shrinking factor c = .212,
        # Clemente .400 -> .294, Munson .178 -> .247 (p. 119).
        y = BASEBALL_HITS / 45.0
        se = np.sqrt(y.mean() * (1.0 - y.mean()) / 45.0)
        out = empirical_bayes_shrinkage(y, se, method="james_stein")
        assert isinstance(out, ShrinkageResult)
        assert out.mean == pytest.approx(0.265, abs=5e-4)
        assert 1.0 - out.shrinkage_factors["Clemente"] == pytest.approx(0.212, abs=5e-4)
        assert out.shrunk["Clemente"] == pytest.approx(0.294, abs=5e-4)
        assert out.shrunk["Munson"] == pytest.approx(0.247, abs=5e-4)
        assert out.shrunk["Alvis"] == pytest.approx(0.242, abs=5e-4)
        assert out.n_groups == 18

    def test_prasad_rao_is_the_moment_estimator(self):
        rng = np.random.default_rng(3)
        y = rng.normal(0.05, 0.04, 60)
        se = rng.uniform(0.005, 0.03, 60)
        out = empirical_bayes_shrinkage(y, se, method="prasad_rao")
        expected = y.var(ddof=1) - np.mean(se**2)
        assert out.between_variance == pytest.approx(expected)

    def test_fay_herriot_solves_its_moment_equation(self):
        rng = np.random.default_rng(4)
        y = rng.normal(0.05, 0.04, 40)
        se = rng.uniform(0.005, 0.05, 40)
        out = empirical_bayes_shrinkage(y, se)
        assert out.method == "fay_herriot"
        w = 1.0 / (se**2 + out.between_variance)
        mu = np.sum(w * y) / np.sum(w)
        assert out.mean == pytest.approx(mu)
        assert np.sum(w * (y - mu) ** 2) == pytest.approx(y.size - 1)

    @given(seed=st.integers(0, 10_000), k=st.integers(5, 60))
    def test_identities_fay_herriot(self, seed, k):
        rng = np.random.default_rng(seed)
        y = rng.normal(0.0, 1.0, k)
        se = rng.uniform(0.1, 1.0, k)
        with iv.config_context(invalid="nan"):
            out = empirical_bayes_shrinkage(y, se)
        if np.isnan(out.mean):
            return  # no spread between groups beyond sampling error
        b = out.shrinkage_factors
        assert np.all((b >= 0.0) & (b <= 1.0))
        assert np.all(out.posterior_standard_errors <= se + 1e-12)
        # The shrunk value lies between the group's own estimate and the mean.
        lo, hi = np.minimum(y, out.mean), np.maximum(y, out.mean)
        assert np.all((out.shrunk >= lo - 1e-12) & (out.shrunk <= hi + 1e-12))
        # With the precision-weighted mean, the shrunk values average to it.
        assert out.shrunk.mean() == pytest.approx(out.mean, abs=1e-9)

    @given(seed=st.integers(0, 10_000), k=st.integers(5, 40))
    def test_identity_equal_errors(self, seed, k):
        rng = np.random.default_rng(seed)
        y = rng.normal(0.0, 2.0, k)
        se = 0.5
        s = np.sum((y - y.mean()) ** 2)
        with iv.config_context(invalid="nan"):
            pr = empirical_bayes_shrinkage(y, se, method="prasad_rao")
            js = empirical_bayes_shrinkage(y, se, method="james_stein")
        if (k - 1) * se**2 < s:
            assert pr.shrinkage_factors[0] == pytest.approx((k - 1) * se**2 / s)
        if (k - 3) * se**2 < s:
            assert js.shrinkage_factors[0] == pytest.approx((k - 3) * se**2 / s)
            assert js.mean == pytest.approx(y.mean())

    def test_precise_estimate_barely_moves_noisy_one_is_pulled(self):
        y, se = _corpus()
        y = np.append(y, [0.0862, 0.40])
        se = np.append(se, [0.001, 0.5])
        out = empirical_bayes_shrinkage(y, se)
        assert out.shrinkage_factors[-2] < 0.01
        assert abs(out.shrunk[-2] - 0.0862) < 5e-4
        assert abs(out.shrunk[-1] - out.mean) < 0.1 * abs(0.40 - out.mean)

    def test_group_without_its_own_estimate_gets_the_mean(self):
        # "As in the market on average" is not an answer about this group:
        # its shrinkage factor of one says so.
        y, se = _corpus()
        y = pd.Series(np.append(y, np.nan))
        se = pd.Series(np.append(se, np.nan))
        out = empirical_bayes_shrinkage(y, se)
        assert out.shrunk.iloc[-1] == pytest.approx(out.mean)
        assert out.shrinkage_factors.iloc[-1] == 1.0
        assert out.posterior_standard_errors.iloc[-1] == pytest.approx(
            np.sqrt(out.between_variance)
        )
        assert out.n_groups == 100

    def test_shrinkage_narrows_the_interval(self):
        y, se = _corpus()
        out = empirical_bayes_shrinkage(y, se)
        assert np.all(out.posterior_standard_errors < se)

    def test_more_precise_estimates_are_shrunk_less(self):
        y, _ = _corpus()
        se = np.linspace(0.005, 0.08, y.size)
        out = empirical_bayes_shrinkage(y, se)
        assert np.all(np.diff(out.shrinkage_factors) > 0)

    def test_overshrinkage_is_measurable(self):
        y, se = _corpus(n=200, spread=0.04)
        out = empirical_bayes_shrinkage(y, se)
        assert out.retained_spread == pytest.approx(
            np.std(out.shrunk, ddof=1) / np.std(y, ddof=1)
        )
        assert 0.3 < out.retained_spread < 1.0

    def test_no_spread_between_groups_is_refused(self):
        # All the observed spread is sampling error: pooling would collapse
        # every group onto the mean, so it is not done silently.
        y, se = _corpus(spread=0.0, se=0.02)
        with pytest.raises(ValueError, match="between-group variance"):
            empirical_bayes_shrinkage(y, se * 3)
        with iv.config_context(invalid="nan"):
            out = empirical_bayes_shrinkage(y, se * 3)
        assert np.isnan(out.shrunk).all() and np.isnan(out.between_variance)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            empirical_bayes_shrinkage(y, se * 3)
        pooled = empirical_bayes_shrinkage(y, se * 3, allow_complete_pooling=True)
        assert pooled.between_variance == 0.0
        assert_allclose(pooled.shrunk, pooled.mean)
        assert pooled.retained_spread == pytest.approx(0.0, abs=1e-12)

    def test_unusable_groups_are_skipped(self):
        y, se = _corpus(n=60)
        y = np.append(y, [np.nan, 0.09, 0.09])
        se = np.append(se, [0.02, np.nan, np.inf])
        out = empirical_bayes_shrinkage(y, se)
        assert out.n_groups == 60
        assert_allclose(out.shrunk[-3:], out.mean)

    def test_kinds(self):
        y, se = _corpus(n=30)
        labels = [f"g{i}" for i in range(30)]
        ys = pd.Series(y, index=labels)
        ses = pd.Series(se, index=labels)[::-1]
        out = empirical_bayes_shrinkage(ys, ses)
        assert list(out.shrunk.index) == labels
        assert out.shrunk.equals(empirical_bayes_shrinkage(ys, se).shrunk)
        arr = empirical_bayes_shrinkage(y, se)
        assert isinstance(arr.shrunk, np.ndarray)
        assert type(arr.mean) is float and type(arr.n_groups) is int

    def test_policies_and_structure(self):
        y, se = _corpus(n=30)
        bad = se.copy()
        bad[0] = 0.0
        with pytest.raises(ValueError, match="standard_errors must be positive"):
            empirical_bayes_shrinkage(y, bad)
        with iv.config_context(invalid="nan"):
            out = empirical_bayes_shrinkage(y, bad)
        assert np.isnan(out.shrunk[0]) and np.isfinite(out.shrunk[1:]).all()
        assert out.n_groups == 29
        with pytest.raises(ValueError, match="method"):
            empirical_bayes_shrinkage(y, se, method="median")
        with pytest.raises(ValueError, match="one-dimensional"):
            empirical_bayes_shrinkage(np.ones((3, 3)), 0.1)
        with pytest.raises(ValueError, match="at least"):
            empirical_bayes_shrinkage([0.1, 0.2, 0.3], 0.1, method="james_stein")
        with pytest.raises(ValueError, match="equal"):
            empirical_bayes_shrinkage(
                y, np.linspace(0.01, 0.02, 30), method="james_stein"
            )
