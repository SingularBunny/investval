from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from scipy import stats

import investval as iv
from investval import efficiency as eff
from investval.exceptions import InvalidInputWarning, NotFittedError

# Illustration 6.1 (Conrad, 1989), p. 182 (Russian ed.): average excess return,
# cumulative excess return (printed in % with two decimals, here as decimals)
# and t-statistic around the listing of options on the Chicago Board Options
# Exchange, trading days -10 ... +10.
CONRAD_DAYS = list(range(-10, 11))
CONRAD_AAR_PCT = [0.17, 0.48, -0.24, 0.28, 0.04, -0.46, -0.26, -0.11, 0.26, 0.29]
CONRAD_AAR_PCT += [0.01, 0.17, 0.14, 0.04, 0.18, 0.56, 0.22, 0.05, -0.13, 0.09, 0.02]
CONRAD_CAR_PCT = [0.17, 0.65, 0.41, 0.69, 0.73, 0.27, 0.01, -0.10, 0.16, 0.45]
CONRAD_CAR_PCT += [0.46, 0.63, 0.77, 0.81, 0.99, 1.55, 1.77, 1.82, 1.69, 1.78, 1.80]
CONRAD_AAR = [x / 100 for x in CONRAD_AAR_PCT]
CONRAD_CAR = [x / 100 for x in CONRAD_CAR_PCT]
CONRAD_T = [1.30, 1.66, 1.43, 1.62, 1.62, 1.24, 1.02, 0.93, 1.09, 1.28, 1.27]
CONRAD_T += [1.37, 1.44, 1.44, 1.54, 1.88, 1.99, 2.00, 1.89, 1.92, 1.91]

# Illustration 6.2, p. 185 (Russian ed.): annual excess returns (%) of five
# portfolios formed on PE ratios at the end of 1987 (1 = lowest PE).
PE_EXCESS_PCT = pd.DataFrame(
    {
        1: [3.84, -0.83, 2.10, 6.68, 0.64],
        2: [1.75, 2.26, 0.19, 1.09, 1.13],
        3: [0.20, -3.15, -0.20, -0.17, 0.12],
        4: [-1.25, -0.94, -0.65, -1.99, -0.48],
        5: [-1.74, -0.63, -1.44, -4.06, -1.25],
    },
    index=pd.Index([1988, 1989, 1990, 1991, 1992], name="year"),
)
PE_BOOK_AVERAGE_PCT = [2.61, 1.56, -0.59, -1.15, -1.95]  # column "1988-1992"

# Runs test, p. 192 (Russian ed.): 33 price changes, 18 runs.
BOOK_RUNS = "UUU DD U DDD UU DD U D UU DD U DD UUU DD UU D UU D"


def _event_panel():
    """Three events, exact market model plus known abnormal returns on day 0."""
    days = pd.Index(range(-5, 2), name="event_day")
    market = pd.Series([0.01, -0.02, 0.015, 0.005, 0.0, 0.01, -0.01], index=days)
    alpha = pd.Series([0.0, 0.001, -0.001], index=["A", "B", "C"])
    beta = pd.Series([1.0, 1.5, 0.5], index=["A", "B", "C"])
    injected = pd.DataFrame(0.0, index=days, columns=["A", "B", "C"])
    injected.loc[0] = [0.01, 0.02, 0.03]
    returns = injected + alpha + np.outer(market, beta)
    return returns, market, alpha, beta


class TestAbnormalReturn:
    @pytest.mark.book
    def test_illustration_6_1_form(self):
        # Illustration 6.1, step 6 (p. 182): ER = R - beta * Rm.
        assert eff.abnormal_return(0.015, 0.01, beta=1.2) == pytest.approx(0.003)

    def test_market_adjusted_default(self):
        out = eff.abnormal_return(0.02, 0.015)
        assert type(out) is float
        assert out == pytest.approx(0.005)

    def test_market_model(self):
        out = eff.abnormal_return(0.03, 0.02, beta=1.5, alpha=0.001)
        assert out == pytest.approx(0.03 - 0.001 - 1.5 * 0.02)

    def test_capm_problem_14(self):
        # End-of-chapter problem 14 (p. 228, Russian ed.): total returns of
        # 16 % for the market and both funds, riskless rate 6 %, betas 0.8 and
        # 1.2 -> risk-adjusted excess returns of +2 % and -2 % (by hand).
        value = eff.abnormal_return(0.16, 0.16, beta=0.8, riskfree_rate=0.06)
        growth = eff.abnormal_return(0.16, 0.16, beta=1.2, riskfree_rate=0.06)
        assert value == pytest.approx(0.02)
        assert growth == pytest.approx(-0.02)

    @given(
        st.floats(-0.5, 0.5),
        st.floats(-0.5, 0.5),
        st.floats(-1.0, 3.0),
        st.floats(0.0, 0.1),
    )
    def test_jensen_identity(self, r, m, beta, rf):
        # rf + beta (Rm - rf) = rf (1 - beta) + beta Rm.
        capm = eff.abnormal_return(r, m, beta, riskfree_rate=rf)
        intercept = eff.abnormal_return(r, m, beta, alpha=rf * (1 - beta))
        assert capm == pytest.approx(intercept, abs=1e-12)

    def test_series_keeps_index(self):
        dates = pd.date_range("2024-01-01", periods=3)
        r = pd.Series([0.01, 0.02, -0.01], index=dates, name="XYZ")
        m = pd.Series([0.0, 0.01, -0.02], index=dates)
        out = eff.abnormal_return(r, m, beta=2.0)
        assert list(out.index) == list(dates)
        assert_allclose(out.to_numpy(), [0.01, 0.0, 0.03])

    def test_dataframe_with_market_per_row(self):
        dates = pd.date_range("2024-01-01", periods=2)
        r = pd.DataFrame({"A": [0.02, 0.01], "B": [0.03, -0.01]}, index=dates)
        m = pd.Series([0.01, -0.01], index=dates)
        beta = pd.Series({"A": 1.0, "B": 2.0})
        out = eff.abnormal_return(r, m, beta)
        expected = pd.DataFrame({"A": [0.01, 0.02], "B": [0.01, 0.01]}, index=dates)
        pd.testing.assert_frame_equal(out, expected)

    def test_array_broadcasting(self):
        r = np.array([[0.01, 0.02], [0.03, 0.04], [0.0, 0.0]])
        m = np.array([[0.01], [0.02], [-0.01]])
        out = eff.abnormal_return(r, m, np.array([1.0, 2.0]))
        assert out.shape == (3, 2)
        assert_allclose(out[:, 1], [0.0, 0.0, 0.02], atol=1e-15)


class TestCumulativeAbnormalReturn:
    @pytest.mark.book
    def test_conrad_cumulative_column(self):
        # Illustration 6.1, p. 182: the CAR column is the running sum of the
        # average excess return column (both printed with two decimals, in %;
        # half a unit of the last digit is 0.005 % = 5e-5).
        aar = pd.Series(CONRAD_AAR, index=pd.Index(CONRAD_DAYS, name="event_day"))
        car = eff.cumulative_abnormal_return(aar)
        assert list(car.index) == CONRAD_DAYS
        assert_allclose(car.to_numpy(), CONRAD_CAR, atol=5e-5)

    def test_dataframe_cumulates_each_event(self):
        ar = pd.DataFrame({"x": [0.01, 0.02, -0.01], "y": [0.0, -0.01, 0.03]})
        out = eff.cumulative_abnormal_return(ar)
        assert_allclose(out["x"], [0.01, 0.03, 0.02])
        assert_allclose(out["y"], [0.0, -0.01, 0.02])

    def test_array_along_rows(self):
        ar = np.array([[0.01, 0.0], [0.02, -0.01], [-0.01, 0.03]])
        assert_allclose(
            eff.cumulative_abnormal_return(ar),
            [[0.01, 0.0], [0.03, -0.01], [0.02, 0.02]],
        )
        assert_allclose(
            eff.cumulative_abnormal_return(ar, axis=1)[:, 1], [0.01, 0.01, 0.02]
        )

    def test_missing_values_skipped_like_pandas(self):
        values = [0.01, np.nan, 0.02]
        from_array = eff.cumulative_abnormal_return(np.array(values))
        from_series = eff.cumulative_abnormal_return(pd.Series(values))
        assert_allclose(from_array, from_series.to_numpy())
        assert np.isnan(from_array[1]) and from_array[2] == pytest.approx(0.03)

    @given(st.lists(st.floats(-0.2, 0.2), min_size=1, max_size=30))
    def test_differences_recover_input(self, values):
        car = eff.cumulative_abnormal_return(np.array(values))
        assert_allclose(np.diff(car, prepend=0.0), values, atol=1e-12)


class TestAbnormalReturnStatistics:
    def test_hand_computed(self):
        ar = pd.DataFrame(
            {
                "e1": [0.0, 0.01, 0.0],
                "e2": [0.01, 0.02, -0.01],
                "e3": [-0.01, 0.03, 0.01],
            },
            index=pd.Index([-1, 0, 1], name="event_day"),
        )
        table = eff.abnormal_return_statistics(ar)
        assert list(table.index) == [-1, 0, 1]
        day0 = table.loc[0]
        assert day0["n_events"] == 3
        assert day0["average_abnormal_return"] == pytest.approx(0.02)
        assert day0["standard_error"] == pytest.approx(0.01 / np.sqrt(3))
        assert day0["t_statistic"] == pytest.approx(2 * np.sqrt(3))
        assert day0["p_value"] == pytest.approx(2 * stats.t.sf(2 * np.sqrt(3), 2))
        # CAR on day 1 per event: 0.01, 0.02, 0.03.
        day1 = table.loc[1]
        assert day1["cumulative_abnormal_return"] == pytest.approx(0.02)
        assert day1["car_standard_error"] == pytest.approx(0.01 / np.sqrt(3))
        assert day1["car_t_statistic"] == pytest.approx(2 * np.sqrt(3))

    def test_missing_values_reduce_count(self):
        ar = pd.DataFrame({"a": [0.01, np.nan], "b": [0.03, 0.02], "c": [0.02, 0.04]})
        table = eff.abnormal_return_statistics(ar)
        assert list(table["n_events"]) == [3, 2]
        assert table["average_abnormal_return"].iloc[1] == pytest.approx(0.03)

    def test_array_input(self):
        table = eff.abnormal_return_statistics(np.array([[0.01, 0.03], [0.0, 0.02]]))
        assert isinstance(table, pd.DataFrame)
        assert table["average_abnormal_return"].tolist() == pytest.approx([0.02, 0.01])

    @settings(max_examples=40, deadline=None)
    @given(
        st.integers(2, 6),
        st.integers(2, 8),
        st.randoms(use_true_random=False),
    )
    def test_caar_is_running_sum_of_aar(self, n_days, n_events, rnd):
        values = np.array(
            [[rnd.uniform(-0.05, 0.05) for _ in range(n_events)] for _ in range(n_days)]
        )
        table = eff.abnormal_return_statistics(values)
        assert_allclose(
            table["cumulative_abnormal_return"],
            np.cumsum(table["average_abnormal_return"]),
            atol=1e-12,
        )


class TestCriticalValue:
    @pytest.mark.book
    def test_footnote_table(self):
        # Footnote to step 5 of the event study, p. 181 (Russian ed.).
        assert eff.critical_t_value(0.05) == pytest.approx(1.96, abs=0.005)
        assert eff.critical_t_value(0.01, tails=1) == pytest.approx(2.33, abs=0.005)
        # The printed one-tailed 5 % value, 1.66, is Student's t with about 100
        # degrees of freedom; the normal value is 1.645.
        assert eff.critical_t_value(0.05, tails=1, df=100) == pytest.approx(
            1.66, abs=0.005
        )
        assert eff.critical_t_value(0.05, tails=1) == pytest.approx(1.645, abs=5e-4)

    @pytest.mark.book
    def test_two_tailed_one_percent_misprint(self):
        # The book prints 2.55; the two-tailed 1 % critical value is 2.576 for
        # the normal distribution and larger for any Student t.
        value = eff.critical_t_value(0.01)
        assert value == pytest.approx(2.5758, abs=5e-5)
        assert eff.critical_t_value(0.01, df=30) > value

    @pytest.mark.book
    def test_conrad_significance(self):
        # Illustration 6.1, p. 182: no announcement-day effect (t = 1.27), weak
        # evidence over the window: only days +6 and +7 pass the 5 % two-tailed
        # level of the footnote.
        crit = eff.critical_t_value(0.05)
        significant = [
            d for d, t in zip(CONRAD_DAYS, CONRAD_T, strict=True) if t > crit
        ]
        assert significant == [6, 7]

    def test_broadcasting_and_series(self):
        out = eff.critical_t_value(
            np.array([[0.05], [0.01]]), df=np.array([5, 50, 500])
        )
        assert out.shape == (2, 3)
        assert out[0, 2] == pytest.approx(stats.t.ppf(0.975, 500))
        s = pd.Series([0.05, 0.10], index=["5%", "10%"])
        out = eff.critical_t_value(s, tails=1)
        assert list(out.index) == ["5%", "10%"]
        assert out["10%"] == pytest.approx(stats.norm.ppf(0.90))

    def test_invalid_significance_policies(self):
        with pytest.raises(ValueError, match="significance"):
            eff.critical_t_value(1.5)
        with iv.config_context(invalid="nan"):
            out = eff.critical_t_value(np.array([0.05, 0.0]))
        assert np.isnan(out[1]) and out[0] == pytest.approx(1.96, abs=0.005)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(eff.critical_t_value(-0.1))

    def test_invalid_df_policies(self):
        with pytest.raises(ValueError, match="df"):
            eff.critical_t_value(0.05, df=0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(eff.critical_t_value(0.05, df=-3))

    def test_tails_option(self):
        with pytest.raises(ValueError, match="tails"):
            eff.critical_t_value(0.05, tails=3)


class TestEventStudy:
    def test_event_time_layout_recovers_model_and_abnormal_returns(self):
        returns, market, alpha, beta = _event_panel()
        est = eff.EventStudy(event_window=(-1, 1), estimation_window=(-5, -2))
        assert est.fit(returns, market) is est
        assert_allclose(est.alpha_, alpha, atol=1e-12)
        assert_allclose(est.beta_, beta, atol=1e-12)
        assert list(est.n_estimation_) == [4, 4, 4]
        assert list(est.abnormal_returns_.index) == [-1, 0, 1]
        assert list(est.abnormal_returns_.columns) == ["A", "B", "C"]
        assert_allclose(est.abnormal_returns_.loc[0], [0.01, 0.02, 0.03], atol=1e-12)
        assert_allclose(est.abnormal_returns_.loc[[-1, 1]], 0.0, atol=1e-12)
        day0 = est.statistics_.loc[0]
        assert day0["average_abnormal_return"] == pytest.approx(0.02)
        assert day0["t_statistic"] == pytest.approx(2 * np.sqrt(3), rel=1e-9)
        # Three events: Student t with 2 degrees of freedom, two-sided.
        assert day0["p_value"] == pytest.approx(2 * stats.t.sf(2 * np.sqrt(3), 2))
        assert day0["p_value"] == pytest.approx(0.0742, abs=5e-5)
        assert est.cumulative_abnormal_returns_.loc[1].tolist() == pytest.approx(
            [0.01, 0.02, 0.03], abs=1e-12
        )
        assert list(est.feature_names_in_) == ["A", "B", "C"]
        assert est.n_features_in_ == 3

    def test_market_returns_per_event(self):
        returns, market, _, beta = _event_panel()
        per_event = pd.DataFrame(dict.fromkeys(returns.columns, market))
        est = eff.EventStudy(event_window=(-1, 1), estimation_window=(-5, -2))
        est.fit(returns, per_event)
        assert_allclose(est.beta_, beta, atol=1e-12)

    def test_numpy_input_needs_event_days(self):
        returns, market, _, beta = _event_panel()
        est = eff.EventStudy(event_window=(-1, 1), estimation_window=(-5, -2))
        with pytest.raises(ValueError, match="event_days"):
            est.fit(returns.to_numpy(), market.to_numpy())
        est.fit(returns.to_numpy(), market.to_numpy(), event_days=range(-5, 2))
        assert_allclose(est.beta_, beta, atol=1e-12)
        assert list(est.abnormal_returns_.index) == [-1, 0, 1]

    def test_calendar_layout_with_event_dates(self):
        dates = pd.bdate_range("2024-01-01", periods=40)
        rng = np.random.default_rng(0)
        market = pd.Series(rng.normal(0.0, 0.01, 40), index=dates)
        returns = pd.DataFrame(
            {"A": 0.001 + 1.2 * market, "B": -0.002 + 0.7 * market, "C": market}
        )
        returns.iloc[20, 0] += 0.05  # 2024-01-29, a Monday
        returns.iloc[25, 1] += 0.04  # 2024-02-05, first trading day after 2024-02-03
        est = eff.EventStudy(event_window=(-2, 2), estimation_window=(-15, -3))
        est.fit(returns, market, event_dates={"A": "2024-01-29", "B": "2024-02-03"})
        assert list(est.abnormal_returns_.columns) == ["A", "B"]
        assert_allclose(est.beta_, [1.2, 0.7], atol=1e-10)
        assert_allclose(est.alpha_, [0.001, -0.002], atol=1e-10)
        assert_allclose(est.abnormal_returns_.loc[0], [0.05, 0.04], atol=1e-10)
        assert_allclose(est.abnormal_returns_.loc[[-2, -1, 1, 2]], 0.0, atol=1e-10)

    def test_event_date_out_of_range(self):
        dates = pd.bdate_range("2024-01-01", periods=10)
        returns = pd.DataFrame({"A": np.linspace(-0.01, 0.01, 10)}, index=dates)
        market = pd.Series(np.linspace(0.01, -0.01, 10), index=dates)
        est = eff.EventStudy(event_window=(-1, 1), estimation_window=(-5, -2))
        with pytest.raises(ValueError, match="after the last"):
            est.fit(returns, market, event_dates={"A": "2025-01-01"})
        with pytest.raises(ValueError, match="not a column"):
            est.fit(returns, market, event_dates={"Z": "2024-01-08"})

    def test_market_adjusted_model(self):
        returns, market, _, _ = _event_panel()
        est = eff.EventStudy(event_window=(-1, 1), model="market_adjusted").fit(
            returns, market
        )
        expected = returns.loc[-1:1].sub(market.loc[-1:1], axis=0)
        assert_allclose(est.abnormal_returns_, expected, atol=1e-15)
        assert list(est.beta_) == [1.0, 1.0, 1.0]

    def test_mean_adjusted_model(self):
        returns, _, _, _ = _event_panel()
        est = eff.EventStudy(
            event_window=(-1, 1), estimation_window=(-5, -2), model="mean_adjusted"
        ).fit(returns)
        means = returns.loc[-5:-2].mean()
        assert_allclose(est.alpha_, means)
        assert_allclose(est.abnormal_returns_, returns.loc[-1:1] - means, atol=1e-15)

    def test_capm_model(self):
        returns, market, _, beta = _event_panel()
        rf = 0.0002
        est = eff.EventStudy(
            event_window=(-1, 1),
            estimation_window=(-5, -2),
            model="capm",
            riskfree_rate=rf,
        ).fit(returns, market)
        assert_allclose(est.beta_, beta, atol=1e-12)
        assert_allclose(est.alpha_, rf * (1 - beta), atol=1e-15)
        window = returns.loc[-1:1]
        expected = window - rf - np.outer(market.loc[-1:1] - rf, beta)
        assert_allclose(est.abnormal_returns_, expected, atol=1e-12)

    def test_two_estimation_windows_pool_before_and_after(self):
        # Conrad (1989) estimated betas on 100 days before and 100 days after
        # the event window (Illustration 6.1, step 4).
        days = pd.Index(range(-10, 11), name="event_day")
        rng = np.random.default_rng(3)
        market = pd.Series(rng.normal(0, 0.01, days.size), index=days)
        stock = pd.Series(np.where(days < 0, 1.0, 2.0) * market, index=days)
        est = eff.EventStudy(
            event_window=(-2, 2), estimation_window=((-10, -3), (3, 10))
        )
        est.fit(stock.to_frame("S"), market)
        sample = (days <= -3) | (days >= 3)
        slope, intercept = np.polyfit(market[sample], stock[sample], 1)
        assert est.beta_["S"] == pytest.approx(slope)
        assert est.alpha_["S"] == pytest.approx(intercept, abs=1e-12)
        assert est.n_estimation_["S"] == 16

    def test_predict(self):
        returns, market, alpha, beta = _event_panel()
        est = eff.EventStudy(event_window=(-1, 1), estimation_window=(-5, -2))
        est.fit(returns, market)
        m = pd.Series([0.01, -0.02], index=["d1", "d2"])
        out = est.predict(m)
        assert list(out.index) == ["d1", "d2"]
        assert list(out.columns) == ["A", "B", "C"]
        assert_allclose(out.loc["d1"], alpha + beta * 0.01, atol=1e-12)
        arr = est.predict(np.array([0.01]))
        assert arr.shape == (1, 3)
        frame = est.predict(pd.DataFrame({"A": [0.02], "B": [0.0], "C": [0.01]}))
        assert_allclose(frame.iloc[0], [0.02, 0.001, -0.001 + 0.005], atol=1e-12)

    def test_predict_before_fit(self):
        with pytest.raises(NotFittedError):
            eff.EventStudy().predict(np.zeros(3))

    def test_validation(self):
        returns, market, _, _ = _event_panel()
        with pytest.raises(ValueError, match="overlap"):
            eff.EventStudy(event_window=(-3, 1), estimation_window=(-5, -2)).fit(
                returns, market
            )
        with pytest.raises(ValueError, match="model must be one of"):
            eff.EventStudy(model="fama-french").fit(returns, market)
        with pytest.raises(ValueError, match="event_window"):
            eff.EventStudy(event_window=(1, -1)).fit(returns, market)
        with pytest.raises(ValueError, match="estimation_window"):
            eff.EventStudy(event_window=(-1, 1), estimation_window=(-2, -5)).fit(
                returns, market
            )
        with pytest.raises(ValueError, match="market returns"):
            eff.EventStudy(event_window=(-1, 1), estimation_window=(-5, -2)).fit(
                returns
            )
        dated = returns.set_axis(pd.date_range("2024-01-01", periods=7))
        with pytest.raises(ValueError, match="event day"):
            eff.EventStudy(event_window=(-1, 1)).fit(dated, market.to_numpy())

    def test_too_short_estimation_gives_nan(self):
        returns, market, _, _ = _event_panel()
        est = eff.EventStudy(event_window=(-1, 1), estimation_window=(-5, -5))
        est.fit(returns, market)
        assert est.beta_.isna().all()
        assert est.abnormal_returns_.isna().all().all()
        assert (est.statistics_["n_events"] == 0).all()

    @settings(max_examples=30, deadline=None)
    @given(
        st.floats(-0.01, 0.01),
        st.floats(-1.0, 3.0),
        st.lists(st.floats(-0.05, 0.05), min_size=12, max_size=12),
    )
    def test_exact_market_model_has_zero_abnormal_returns(self, alpha, beta, m):
        market = pd.Series(m, index=range(-10, 2))
        assume(market.loc[-10:-2].std() > 1e-4)
        stock = (alpha + beta * market).to_frame("S")
        est = eff.EventStudy(event_window=(-1, 1), estimation_window=(-10, -2))
        est.fit(stock, market)
        assert est.beta_["S"] == pytest.approx(beta, abs=1e-8)
        assert est.alpha_["S"] == pytest.approx(alpha, abs=1e-9)
        assert_allclose(est.abnormal_returns_["S"], 0.0, atol=1e-10)


class TestPortfolios:
    def test_assign_series(self):
        pe = pd.Series([12.0, 5.0, np.nan, 30.0, 8.0, 20.0], index=list("abcdef"))
        out = eff.assign_portfolios(pe, 2)
        assert list(out.index) == list("abcdef")
        assert_allclose(out.to_numpy(), [2, 1, np.nan, 2, 1, 2])

    def test_assign_dataframe_by_period(self):
        pe = pd.DataFrame(
            [[10.0, 20.0, 30.0, 40.0], [40.0, 30.0, 20.0, 10.0]],
            index=[1987, 1988],
            columns=list("wxyz"),
        )
        out = eff.assign_portfolios(pe, 4)
        assert_allclose(out.loc[1987], [1, 2, 3, 4])
        assert_allclose(out.loc[1988], [4, 3, 2, 1])
        assert list(out.columns) == list("wxyz")

    def test_assign_array(self):
        out = eff.assign_portfolios(np.array([[3.0, 1.0, 2.0], [1.0, 2.0, 3.0]]), 3)
        assert_allclose(out, [[3, 1, 2], [1, 2, 3]])
        assert_allclose(
            eff.assign_portfolios([5.0, 1.0, 3.0, 2.0, 4.0], 5), [5, 1, 3, 2, 4]
        )

    @pytest.mark.parametrize("n", [0, 2.5, -1])
    def test_assign_invalid_n(self, n):
        with pytest.raises(ValueError, match="n_portfolios"):
            eff.assign_portfolios([1.0, 2.0], n)

    def test_portfolio_return_equal_and_value_weighted(self):
        returns = pd.DataFrame(
            [[0.10, 0.20, -0.10, 0.00], [0.05, np.nan, 0.15, -0.05]],
            index=[1988, 1989],
            columns=list("abcd"),
        )
        groups = pd.Series([1, 1, 2, 2], index=list("abcd"))
        equal = eff.portfolio_return(returns, groups)
        assert list(equal.index) == [1988, 1989]
        assert list(equal.columns) == [1, 2]
        assert_allclose(equal.to_numpy(), [[0.15, -0.05], [0.05, 0.05]])
        weights = pd.Series([1.0, 3.0, 1.0, 1.0], index=list("abcd"))
        value = eff.portfolio_return(returns, groups, weights=weights)
        assert_allclose(value.to_numpy(), [[0.175, -0.05], [0.05, 0.05]])

    def test_portfolio_return_reformed_each_period(self):
        # Portfolios re-formed every period: a DataFrame of labels.
        pe = pd.DataFrame(
            [[5.0, 10.0, 20.0, 40.0], [40.0, 20.0, 10.0, 5.0]],
            index=[1988, 1989],
            columns=list("abcd"),
        )
        returns = pd.DataFrame(
            [[0.10, 0.20, 0.00, -0.10], [0.05, 0.15, 0.25, 0.35]],
            index=[1988, 1989],
            columns=list("abcd"),
        )
        out = eff.portfolio_return(returns, eff.assign_portfolios(pe, 2))
        assert_allclose(out.to_numpy(), [[0.15, -0.05], [0.30, 0.10]])

    def test_portfolio_return_single_period_and_arrays(self):
        r = pd.Series([0.1, 0.3, -0.2], index=list("abc"))
        out = eff.portfolio_return(r, pd.Series([2, 2, 1], index=list("abc")))
        assert list(out.index) == [1, 2]
        assert_allclose(out.to_numpy(), [-0.2, 0.2])
        arr = eff.portfolio_return(np.array([[0.1, 0.3, -0.2]]), np.array([2, 2, 1]))
        assert_allclose(arr, [[-0.2, 0.2]])

    def test_portfolio_return_negative_weights_policies(self):
        r = pd.Series([0.1, 0.3], index=list("ab"))
        g = pd.Series([1, 1], index=list("ab"))
        w = pd.Series([1.0, -1.0], index=list("ab"))
        with pytest.raises(ValueError, match="weights"):
            eff.portfolio_return(r, g, weights=w)
        with iv.config_context(invalid="nan"):
            out = eff.portfolio_return(r, g, weights=w)
        assert out[1] == pytest.approx(0.1)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            eff.portfolio_return(r, g, weights=w)

    @pytest.mark.book
    def test_compare_illustration_6_2_ranking(self):
        # Illustration 6.2, p. 185: excess returns fall from the lowest-PE to
        # the highest-PE class. The printed "1988-1992" column (2.61, 1.56,
        # -0.59, -1.15, -1.95) is not the mean of the printed annual columns
        # (2.49, 1.28, -0.64, -1.06, -1.82); it comes from whole-period returns
        # not given in the book, so only the ranking is compared.
        result = eff.compare_portfolios(PE_EXCESS_PCT / 100)
        means = result.portfolio_statistics["mean"].to_numpy() * 100
        assert_allclose(means, [2.486, 1.284, -0.64, -1.062, -1.824], atol=5e-4)
        assert list(np.argsort(-means)) == list(
            np.argsort(-np.array(PE_BOOK_AVERAGE_PCT))
        )
        assert np.all(np.diff(means) < 0)

    def test_compare_paired_by_default(self):
        # Every quintile is observed in the same five years, so the default
        # tests block on the year: paired t-test, Friedman test, blocked F.
        data = PE_EXCESS_PCT / 100
        result = eff.compare_portfolios(data)
        assert result.paired
        assert (result.f_test, result.rank_test, result.t_test) == (
            "blocked",
            "friedman",
            "paired",
        )
        paired = stats.ttest_rel(data[1], data[5])
        assert result.extreme_difference == pytest.approx((data[1] - data[5]).mean())
        assert result.extreme_t_statistic == pytest.approx(paired.statistic)
        assert result.extreme_t_statistic == pytest.approx(2.3080, abs=5e-4)
        assert result.extreme_df == 4
        assert result.extreme_p_value == pytest.approx(paired.pvalue)
        friedman = stats.friedmanchisquare(*[data[c] for c in data.columns])
        assert result.rank_statistic == pytest.approx(14.08)
        assert result.rank_p_value == pytest.approx(friedman.pvalue)
        assert result.rank_p_value == pytest.approx(0.0070, abs=5e-5)

    def test_blocked_f_matches_two_way_anova(self):
        data = (PE_EXCESS_PCT / 100).to_numpy()
        n, k = data.shape
        grand = data.mean()
        ss_portfolio = n * ((data.mean(axis=0) - grand) ** 2).sum()
        ss_year = k * ((data.mean(axis=1) - grand) ** 2).sum()
        ss_error = ((data - grand) ** 2).sum() - ss_portfolio - ss_year
        f = (ss_portfolio / (k - 1)) / (ss_error / ((k - 1) * (n - 1)))
        result = eff.compare_portfolios(PE_EXCESS_PCT / 100)
        assert result.f_statistic == pytest.approx(f)
        assert result.f_p_value == pytest.approx(
            stats.f.sf(f, k - 1, (k - 1) * (n - 1))
        )

    @settings(max_examples=40, deadline=None)
    @given(
        st.lists(
            st.tuples(st.floats(-0.2, 0.2), st.floats(-0.2, 0.2)),
            min_size=3,
            max_size=12,
        )
    )
    def test_blocked_f_with_two_portfolios_is_paired_t_squared(self, pairs):
        frame = pd.DataFrame(pairs, columns=["low", "high"])
        diff = frame["low"] - frame["high"]
        assume(diff.std() > 1e-6)
        result = eff.compare_portfolios(frame)
        assert result.f_statistic == pytest.approx(
            result.extreme_t_statistic**2, rel=1e-6
        )
        assert result.f_p_value == pytest.approx(
            result.extreme_p_value, rel=1e-6, abs=1e-12
        )
        assert np.isnan(result.rank_statistic)  # Friedman needs three portfolios

    def test_paired_uses_complete_periods(self):
        data = (PE_EXCESS_PCT / 100).copy()
        data.loc[1990, 3] = np.nan
        result = eff.compare_portfolios(data)
        complete = data.drop(index=1990)
        assert result.extreme_t_statistic == pytest.approx(
            stats.ttest_rel(complete[1], complete[5]).statistic
        )
        assert result.extreme_df == 3
        assert result.portfolio_statistics.loc[3, "n_periods"] == 4

    def test_compare_unpaired_t_tests(self):
        data = PE_EXCESS_PCT / 100
        welch = eff.compare_portfolios(data, paired=False)
        assert welch.t_test == "welch"
        reference = stats.ttest_ind(data[1], data[5], equal_var=False)
        assert welch.extreme_t_statistic == pytest.approx(reference.statistic)
        assert welch.extreme_t_statistic == pytest.approx(3.0145, abs=5e-4)
        assert welch.extreme_p_value == pytest.approx(reference.pvalue)
        assert welch.extreme_p_value == pytest.approx(0.0259, abs=5e-5)
        low, high = data[1], data[5]
        u1, u2 = low.var() / 5, high.var() / 5
        assert welch.extreme_df == pytest.approx((u1 + u2) ** 2 / ((u1**2 + u2**2) / 4))
        student = eff.compare_portfolios(data, paired=False, equal_var=True)
        assert student.t_test == "student"
        assert student.extreme_df == 8
        assert student.extreme_p_value == pytest.approx(
            stats.ttest_ind(data[1], data[5], equal_var=True).pvalue
        )

    def test_compare_unpaired_f_and_kruskal(self):
        data = PE_EXCESS_PCT / 100
        groups = [data[c].to_numpy() for c in data.columns]
        result = eff.compare_portfolios(data, paired=False, equal_var=True)
        f = stats.f_oneway(*groups)
        h = stats.kruskal(*groups)
        assert (result.f_test, result.rank_test) == ("classical", "kruskal")
        assert result.f_statistic == pytest.approx(f.statistic)
        assert result.f_p_value == pytest.approx(f.pvalue)
        assert result.rank_statistic == pytest.approx(h.statistic)
        assert result.rank_p_value == pytest.approx(h.pvalue)
        summary = result.portfolio_statistics
        assert list(summary.index) == [1, 2, 3, 4, 5]
        assert summary.loc[1, "standard_error"] == pytest.approx(
            data[1].std() / np.sqrt(5)
        )

    def test_welch_anova(self):
        # Welch (1951): weighted means with weights n / s^2.
        data = PE_EXCESS_PCT / 100
        groups = [data[c].to_numpy() for c in data.columns]
        k = len(groups)
        n = np.array([g.size for g in groups], dtype=float)
        w = n / np.array([g.var(ddof=1) for g in groups])
        means = np.array([g.mean() for g in groups])
        center = (w * means).sum() / w.sum()
        h = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
        f = ((w * (means - center) ** 2).sum() / (k - 1)) / (
            1 + 2 * (k - 2) / (k**2 - 1) * h
        )
        p = stats.f.sf(f, k - 1, (k**2 - 1) / (3 * h))
        result = eff.compare_portfolios(data, paired=False)
        assert result.f_test == "welch"
        assert result.f_statistic == pytest.approx(f)
        assert result.f_p_value == pytest.approx(p)
        if "equal_var" in inspect.signature(stats.f_oneway).parameters:
            scipy_welch = stats.f_oneway(*groups, equal_var=False)
            assert result.f_statistic == pytest.approx(scipy_welch.statistic)

    def test_compare_needs_two_portfolios(self):
        with pytest.raises(ValueError, match="two portfolios"):
            eff.compare_portfolios(pd.DataFrame({"only": [0.01, 0.02]}))


class TestSerialCorrelation:
    def test_alternating_series(self):
        result = eff.serial_correlation([0.01, -0.01] * 10)
        assert result.coefficient == pytest.approx(-1.0)
        assert result.n_observations == 19
        assert result.standard_error == pytest.approx(1 / np.sqrt(19))
        assert result.z_statistic == pytest.approx(-np.sqrt(19))

    def test_matches_pandas_autocorr(self):
        rng = np.random.default_rng(42)
        s = pd.Series(rng.normal(0, 0.01, 250))
        for lag in (1, 2, 5):
            result = eff.serial_correlation(s, lag)
            assert result.coefficient == pytest.approx(s.autocorr(lag))
            assert result.p_value == pytest.approx(
                2 * stats.norm.sf(abs(result.z_statistic))
            )

    def test_dataframe_gives_series_fields(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame(rng.normal(size=(60, 2)), columns=["IBM", "GE"])
        result = eff.serial_correlation(df)
        assert list(result.coefficient.index) == ["IBM", "GE"]
        assert result.coefficient["GE"] == pytest.approx(df["GE"].autocorr())

    def test_invalid_lag(self):
        with pytest.raises(ValueError, match="lag"):
            eff.serial_correlation([0.1, 0.2, 0.3], 0)


class TestRunsTest:
    @pytest.mark.book
    def test_book_sequence(self):
        # p. 192: "this series of 33 periods contains 18 runs".
        result = eff.runs_test(BOOK_RUNS)
        assert result.n_observations == 33
        assert result.n_runs == 18

    def test_book_sequence_expected_runs(self):
        result = eff.runs_test(BOOK_RUNS)
        n_up, n_down = BOOK_RUNS.count("U"), BOOK_RUNS.count("D")
        assert (n_up, n_down) == (17, 16)
        expected = 2 * n_up * n_down / 33 + 1
        var = 2 * n_up * n_down * (2 * n_up * n_down - 33) / (33**2 * 32)
        assert result.expected_runs == pytest.approx(expected)
        assert result.standard_deviation == pytest.approx(np.sqrt(var))
        assert result.z_statistic == pytest.approx((18 - expected) / np.sqrt(var))
        assert result.z_statistic == pytest.approx(0.1824, abs=5e-5)

    def test_numeric_input_uses_signs(self):
        signs = [1.0 if c == "U" else -1.0 for c in BOOK_RUNS if not c.isspace()]
        returns = np.array(signs) * 0.01
        assert eff.runs_test(returns).n_runs == 18
        with_zero = np.insert(returns, 3, 0.0)
        assert eff.runs_test(with_zero).n_observations == 33
        separate = eff.runs_test(with_zero, zeros="separate")
        assert separate.n_observations == 34

    def test_three_categories(self):
        labels = list("aabbbcca")
        result = eff.runs_test(labels)
        counts = np.array([3, 3, 2])
        n = 8
        s2, s3 = (counts**2).sum(), (counts**3).sum()
        expected = (n * (n + 1) - s2) / n
        var = (s2 * (s2 + n * (n + 1)) - 2 * n * s3 - n**3) / (n**2 * (n - 1))
        assert result.n_runs == 4
        assert result.expected_runs == pytest.approx(expected)
        assert result.standard_deviation == pytest.approx(np.sqrt(var))

    @given(st.lists(st.sampled_from("UD"), min_size=2, max_size=60))
    def test_two_category_formula(self, labels):
        result = eff.runs_test(labels)
        n1, n2 = labels.count("U"), labels.count("D")
        assume(n1 > 0 and n2 > 0)
        assert 1 <= result.n_runs <= len(labels)
        assert result.expected_runs == pytest.approx(2 * n1 * n2 / len(labels) + 1)

    def test_dataframe(self):
        df = pd.DataFrame({"x": [0.1, -0.1, 0.2, -0.2], "y": [0.1, 0.2, -0.1, -0.2]})
        result = eff.runs_test(df)
        assert list(result.n_runs.index) == ["x", "y"]
        assert result.n_runs.tolist() == [4, 2]

    def test_invalid_zeros_option(self):
        with pytest.raises(ValueError, match="zeros"):
            eff.runs_test([0.1, -0.1], zeros="keep")


class TestRollSpread:
    def test_simulated_roll_model(self):
        # Trades at the bid or the ask around a constant value: the serial
        # covariance of price changes is -s^2 / 4 (Roll, 1984).
        rng = np.random.default_rng(7)
        side = rng.choice([-1.0, 1.0], size=200_000)
        prices = 100.0 + 0.25 * side
        assert eff.roll_spread(np.diff(prices)) == pytest.approx(0.5, rel=0.02)

    def test_hand_computed(self):
        x = np.array([0.01, -0.02, 0.015, -0.01, 0.0, 0.005, -0.012])
        cov = np.cov(x[1:], x[:-1])[0, 1]
        assert cov < 0
        assert eff.roll_spread(x) == pytest.approx(2 * np.sqrt(-cov))

    def test_dataframe(self):
        df = pd.DataFrame(
            {"a": [0.01, -0.01, 0.01, -0.01], "b": [0.02, -0.02, 0.0, 0.01]}
        )
        out = eff.roll_spread(df)
        assert list(out.index) == ["a", "b"]
        assert out["a"] == pytest.approx(2 * np.sqrt(-df["a"].cov(df["a"].shift())))

    def test_positive_covariance_policies(self):
        trending = [0.01, 0.02, 0.03, 0.04, 0.05]
        with pytest.raises(ValueError, match="serial covariance"):
            eff.roll_spread(trending)
        with iv.config_context(invalid="nan"):
            assert np.isnan(eff.roll_spread(trending))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(eff.roll_spread(trending))


class TestFilterRule:
    PRICES = (100.0, 95.0, 100.0, 106.0, 110.0, 104.0, 99.0, 105.0)

    def test_hand_example(self):
        # Buy at 100 (5 % above the low of 95), sell at 104 (5 % below the
        # high of 110), buy again at 105 (5 % above the low of 99).
        result = eff.filter_rule(self.PRICES, 0.05)
        assert result.n_transactions == 3
        assert result.strategy_return == pytest.approx(0.04)
        assert result.buy_and_hold_return == pytest.approx(0.05)
        assert result.return_after_costs == pytest.approx(0.04)
        assert list(result.positions) == [0, 0, 1, 1, 1, 0, 0, 1]
        assert list(result.trades["action"]) == ["buy", "sell", "buy"]
        assert list(result.trades["price"]) == [100.0, 104.0, 105.0]

    def test_transaction_costs(self):
        result = eff.filter_rule(self.PRICES, 0.05, transaction_cost=0.01)
        assert result.return_after_costs == pytest.approx(1.04 * 0.99**3 - 1)

    def test_no_trades(self):
        result = eff.filter_rule(self.PRICES, 0.50)
        assert result.n_transactions == 0
        assert result.strategy_return == 0.0
        assert result.trades.empty

    def test_annualised(self):
        result = eff.filter_rule(self.PRICES, 0.05, periods_per_year=7)
        assert result.strategy_return == pytest.approx(0.04)  # 7 periods = 1 year
        result = eff.filter_rule(self.PRICES, 0.05, periods_per_year=14)
        assert result.buy_and_hold_return == pytest.approx(1.05**2 - 1)

    def test_series_labels(self):
        dates = pd.bdate_range("2024-01-01", periods=len(self.PRICES))
        result = eff.filter_rule(pd.Series(self.PRICES, index=dates), 0.05)
        assert list(result.trades.index) == [dates[2], dates[5], dates[7]]
        assert list(result.positions.index) == list(dates)

    @settings(max_examples=40, deadline=None)
    @given(
        st.lists(st.floats(50.0, 150.0), min_size=2, max_size=40),
        st.floats(0.005, 0.2),
        st.floats(0.0, 0.05),
    )
    def test_cost_identity(self, prices, threshold, cost):
        result = eff.filter_rule(prices, threshold, transaction_cost=cost)
        gross = 1 + result.strategy_return
        assert 1 + result.return_after_costs == pytest.approx(
            gross * (1 - cost) ** result.n_transactions
        )
        assert result.n_transactions == len(result.trades)

    def test_invalid_inputs(self):
        with pytest.raises(ValueError, match="threshold"):
            eff.filter_rule(self.PRICES, 0.0)
        with pytest.raises(ValueError, match="transaction_cost"):
            eff.filter_rule(self.PRICES, 0.05, transaction_cost=1.0)
        with pytest.raises(ValueError, match="prices"):
            eff.filter_rule([100.0, -5.0, 100.0], 0.05)
        with iv.config_context(invalid="nan"):
            result = eff.filter_rule(self.PRICES, -0.05)
        assert np.isnan(result.strategy_return)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            eff.filter_rule(self.PRICES, -0.05)
        with pytest.raises(ValueError, match="two prices"):
            eff.filter_rule([100.0], 0.05)


class TestRelativeStrength:
    def test_average_and_start(self):
        prices = [10.0, 11.0, 12.0, 13.0]
        avg = eff.relative_strength(prices, 2)
        assert np.isnan(avg[0])
        assert_allclose(avg[1:], [11 / 10.5, 12 / 11.5, 13 / 12.5])
        start = eff.relative_strength(prices, 2, method="start")
        assert_allclose(start[2:], [1.2, 13 / 11])
        assert np.isnan(start[:2]).all()

    def test_pandas_kinds(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="MS")
        s = pd.Series([10.0, 11.0, 12.0, 13.0], index=dates, name="P")
        out = eff.relative_strength(s, 3)
        assert list(out.index) == list(dates)
        assert out.iloc[-1] == pytest.approx(13 / 12)
        df = pd.DataFrame({"a": s, "b": s * 2})
        out = eff.relative_strength(df, 3)
        assert list(out.columns) == ["a", "b"]
        assert_allclose(out["a"], out["b"])

    def test_two_dimensional_array(self):
        prices = np.array([[10.0, 20.0], [11.0, 18.0], [12.0, 16.0]])
        out = eff.relative_strength(prices, 2, method="start")
        assert out.shape == (3, 2)
        assert_allclose(out[2], [1.2, 0.8])

    def test_invalid_prices_policies(self):
        with pytest.raises(ValueError, match="prices"):
            eff.relative_strength([10.0, 0.0, 12.0], 2)
        with iv.config_context(invalid="nan"):
            out = eff.relative_strength([10.0, 11.0, -12.0], 2, method="start")
        assert np.isnan(out[2])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            eff.relative_strength([10.0, -11.0], 1)

    def test_invalid_options(self):
        with pytest.raises(ValueError, match="window"):
            eff.relative_strength([1.0, 2.0], 0)
        with pytest.raises(ValueError, match="method"):
            eff.relative_strength([1.0, 2.0], 1, method="wilder")


class TestCalendarReturns:
    def test_weekend_effect(self):
        dates = pd.bdate_range("2023-01-02", periods=260)
        wiggle = 0.0005 * np.sin(np.arange(260))
        returns = pd.Series(
            np.where(dates.day_of_week == 0, -0.002, 0.001) + wiggle, dates
        )
        table = eff.calendar_returns(returns, by="weekday")
        assert list(table.index) == [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
        ]
        monday = returns[dates.day_of_week == 0]
        others = returns[dates.day_of_week != 0]
        row = table.loc["Monday"]
        assert row["n_observations"] == monday.size
        assert row["mean_return"] == pytest.approx(monday.mean())
        assert row["standard_error"] == pytest.approx(
            monday.std() / np.sqrt(monday.size)
        )
        assert row["mean_other"] == pytest.approx(others.mean())
        assert row["difference"] == pytest.approx(monday.mean() - others.mean())
        welch = stats.ttest_ind(monday, others, equal_var=False)
        assert row["t_statistic"] == pytest.approx(welch.statistic)
        assert row["p_value"] == pytest.approx(welch.pvalue)
        assert row["t_statistic"] < -10

    def test_january_effect(self):
        dates = pd.date_range("2000-01-01", periods=120, freq="MS")
        returns = pd.Series(np.where(dates.month == 1, 0.04, 0.01), dates)
        returns += 0.001 * np.cos(np.arange(120))
        table = eff.calendar_returns(returns)
        assert table.index.name == "month"
        assert table.index[0] == "January" and table.shape[0] == 12
        assert table.loc["January", "mean_return"] == pytest.approx(
            returns[dates.month == 1].mean()
        )

    def test_requires_datetime_index(self):
        with pytest.raises(TypeError, match="DatetimeIndex"):
            eff.calendar_returns(pd.Series([0.01, 0.02]))

    def test_invalid_by(self):
        returns = pd.Series([0.01], index=pd.date_range("2024-01-01", periods=1))
        with pytest.raises(ValueError, match="by"):
            eff.calendar_returns(returns, by="quarter")


class TestPerformancePersistence:
    def test_hand_counts(self):
        returns = pd.DataFrame(
            {
                "A": [0.10, 0.00, 0.05],
                "B": [0.05, 0.10, -0.05],
                "C": [0.00, -0.05, 0.10],
                "D": [-0.05, 0.05, 0.00],
            },
            index=[1988, 1989, 1990],
        )
        result = eff.performance_persistence(returns)
        expected = np.zeros((4, 4))
        for i, j in [(1, 3), (2, 1), (3, 4), (4, 2), (3, 2), (1, 4), (4, 1), (2, 3)]:
            expected[i - 1, j - 1] = 1
        assert_allclose(result.counts.to_numpy(), expected)
        assert_allclose(result.probabilities.loc[1], [0, 0, 0.5, 0.5])
        assert list(result.counts.index) == [1, 2, 3, 4]
        assert result.probabilities.columns.name == "next_group"

    def test_perfect_persistence(self):
        rng = np.random.default_rng(5)
        skill = np.linspace(0.05, -0.05, 20)
        noise = rng.normal(0, 0.001, size=(6, 1))
        returns = pd.DataFrame(skill + noise)
        result = eff.performance_persistence(returns)
        assert_allclose(result.probabilities.to_numpy(), np.eye(4))
        assert result.p_value < 1e-6

    def test_table_6_4_is_close_to_independence(self):
        # Table 6.4, p. 221 (Russian ed.): transition probabilities between
        # quartiles of fund managers; every row sums to 100 % and no cell is
        # far from 25 %, which is what the function reports for random ranks.
        table = np.array(
            [[26, 24, 23, 27], [20, 26, 29, 25], [22, 28, 26, 24], [32, 22, 22, 24]]
        )
        assert (table.sum(axis=1) == 100).all()
        rng = np.random.default_rng(11)
        result = eff.performance_persistence(pd.DataFrame(rng.normal(size=(40, 200))))
        assert_allclose(result.probabilities.sum(axis=1), 1.0)
        assert np.abs(result.probabilities.to_numpy() - 0.25).max() < 0.05
        assert result.p_value > 0.001

    def test_requires_two_periods(self):
        with pytest.raises(ValueError, match="two periods"):
            eff.performance_persistence(pd.DataFrame([[0.1, 0.2]]))
