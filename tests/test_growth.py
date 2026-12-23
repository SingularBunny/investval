from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.exceptions import InvalidInputWarning, NotFittedError
from investval.growth import (
    HistoricalGrowth,
    QuarterlyEarningsModel,
    compound_growth_rate,
    earnings_growth_rate,
    equity_reinvestment_rate,
    fundamental_growth_ebit,
    fundamental_growth_eps,
    fundamental_growth_net_income,
    marginal_return,
    reinvestment_from_sales_to_capital,
    reinvestment_rate,
    return_on_capital,
    revenue_growth_from_market_share,
    revenue_projection,
    roe_from_roc,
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
