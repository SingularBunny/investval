from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.dcf import (
    cash_burn_ratio,
    discount_cash_flows,
    distress_adjusted_value,
    liquidation_value_book,
    liquidation_value_cash_flows,
    stable_growth_checks,
    stable_reinvestment_rate,
    terminal_value_from_earnings,
    terminal_value_multiple,
    terminal_value_stable_growth,
)
from investval.exceptions import InvalidInputWarning


class TestLiquidationValue:
    @pytest.mark.book
    def test_book_value_adjusted_for_inflation(self):
        # Ch. 12, "Liquidation value", p. 435 (Russian ed.): $2 bn of assets,
        # average age five years, 3 % inflation: $2.319 bn.
        assert liquidation_value_book(2.0, 0.03, 5) == pytest.approx(2.319, abs=5e-4)

    @pytest.mark.book
    def test_earning_power(self):
        # P. 435: $400 m a year for 15 years at a 10 % cost of capital: $3.042 bn.
        assert liquidation_value_cash_flows(400.0, 0.10, 15) == pytest.approx(
            3042.0, abs=0.5
        )

    def test_equity_subtracts_debt(self):
        assert liquidation_value_book(2.0, 0.03, 5, debt=0.5) == pytest.approx(
            2.0 * 1.03**5 - 0.5
        )
        assert liquidation_value_cash_flows(400.0, 0.10, 15, debt=1000.0) == (
            pytest.approx(liquidation_value_cash_flows(400.0, 0.10, 15) - 1000.0)
        )

    def test_kinds(self):
        s = pd.Series([1.0, 2.0], index=["plant", "fleet"])
        assert list(liquidation_value_book(s, 0.03, 5).index) == ["plant", "fleet"]
        grid = liquidation_value_cash_flows(100.0, np.array([[0.05], [0.10]]), [5, 10])
        assert grid.shape == (2, 2)
        assert type(liquidation_value_cash_flows(1.0, 0.1, 1)) is float

    def test_policies(self):
        with pytest.raises(ValueError, match="inflation"):
            liquidation_value_book(1.0, -1.0, 5)
        with iv.config_context(invalid="nan"):
            assert np.isnan(liquidation_value_book(1.0, -2.0, 5))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(liquidation_value_cash_flows(1.0, -1.5, 5))


class TestMultiple:
    @pytest.mark.book
    def test_value_to_sales(self):
        # P. 435 (Russian ed.): revenue of $6 bn in year 10 at two times sales.
        assert terminal_value_multiple(6.0, 2.0) == pytest.approx(12.0)

    def test_kinds(self):
        s = pd.Series([6.0, 8.0], index=["low", "high"])
        assert list(terminal_value_multiple(s, 2.0).index) == ["low", "high"]
        assert_allclose(
            terminal_value_multiple(np.array([[1.0], [2.0]]), np.array([8.0, 10.0])),
            [[8.0, 10.0], [16.0, 20.0]],
        )


class TestStableGrowth:
    @pytest.mark.book
    def test_negative_stable_growth(self):
        # Box "Can stable growth be negative?", p. 438 (Russian ed.): $100 m of
        # cash flow shrinking 5 % a year forever at a 10 % cost of capital.
        out = terminal_value_stable_growth(100.0 * (1 - 0.05), 0.10, -0.05)
        assert out == pytest.approx(633.0, abs=0.5)

    @pytest.mark.book
    def test_stable_reinvestment_rates(self):
        # Pp. 445-446 and illustration 12.3, pp. 449-450 (Russian ed.):
        # P&G retention 3 % / 12 % = 25 %, Coca-Cola equity reinvestment
        # 3 % / 15 % = 20 %, Amgen reinvestment 3 % / 10 % = 30 %.
        out = stable_reinvestment_rate(0.03, np.array([0.12, 0.15, 0.10]))
        assert_allclose(out, [0.25, 0.20, 0.30])

    @pytest.mark.book
    def test_alloy_mills(self):
        # Illustration 12.2, pp. 448-449 (Russian ed.). After-tax operating
        # income of $100 m grows 10 % for five years (ROC 20 %, reinvestment
        # 50 %), then at the stable rate; cost of capital 10 %.
        ebit_5 = 100.0 * 1.10**5
        flows = 0.5 * 100.0 * 1.10 ** np.arange(1, 6)  # 55, 60.5, ..., 80.53
        # Stable growth 5 %, ROC stays at 20 %: reinvestment 25 %.
        tv = terminal_value_from_earnings(ebit_5 * 1.05, 0.10, 0.05, 0.20)
        assert ebit_5 * 1.05 == pytest.approx(169.10, abs=0.005)
        assert tv == pytest.approx(2537.0, abs=0.5)
        value = discount_cash_flows(flows, 0.10, terminal_value=tv).value
        # The book prints $2,075 m; its own expression (the five flows plus
        # $2,537 m, discounted at 10 %) evaluates to $1,825 m: misprint.
        assert value == pytest.approx(1825.0, abs=0.5)
        # Stable ROC of 10 % = cost of capital: reinvestment 50 %.
        tv = terminal_value_from_earnings(ebit_5 * 1.05, 0.10, 0.05, 0.10)
        assert tv == pytest.approx(1691.0, abs=0.5)
        value = discount_cash_flows(flows, 0.10, terminal_value=tv).value
        assert value == pytest.approx(1300.0, abs=0.5)
        # Stable growth 4 %: reinvestment 40 %; the book also lowers the
        # reinvestment of year 5, raising its cash flow to $96.63 m.
        tv = terminal_value_from_earnings(ebit_5 * 1.04, 0.10, 0.04, 0.10)
        assert ebit_5 * 1.04 == pytest.approx(167.49, abs=0.005)
        assert tv == pytest.approx(1675.0, abs=0.5)
        flows_4 = flows.copy()
        flows_4[-1] = ebit_5 * (1 - 0.04 / 0.10)
        assert flows_4[-1] == pytest.approx(96.63, abs=0.005)
        value = discount_cash_flows(flows_4, 0.10, terminal_value=tv).value
        assert value == pytest.approx(1300.0, abs=0.5)
        # No growth at all: no reinvestment, value still $1,300 m.
        tv = terminal_value_from_earnings(ebit_5, 0.10, 0.0, 0.10)
        assert tv == pytest.approx(1610.5, abs=0.05)
        flows_0 = flows.copy()
        flows_0[-1] = ebit_5
        value = discount_cash_flows(flows_0, 0.10, terminal_value=tv).value
        assert value == pytest.approx(1300.0, abs=0.5)

    @given(
        st.floats(1.0, 1e4),
        st.floats(0.02, 0.2),
        st.floats(-0.1, 0.015),
    )
    def test_growth_is_worthless_when_roc_equals_cost_of_capital(self, e, r, g):
        # P. 447 (Russian ed.): with ROC = cost of capital the terminal value
        # is EBIT(n+1)(1 - t) / cost of capital whatever the growth rate.
        assert terminal_value_from_earnings(e, r, g, r) == pytest.approx(e / r)

    @given(
        st.floats(1.0, 1e4),
        st.floats(0.02, 0.2),
        st.floats(-0.1, 0.015),
        st.floats(0.01, 0.5),
    )
    def test_from_earnings_matches_stable_growth(self, e, r, g, roc):
        cash_flow = e * (1 - stable_reinvestment_rate(g, roc))
        assert terminal_value_from_earnings(e, r, g, roc) == pytest.approx(
            terminal_value_stable_growth(cash_flow, r, g)
        )

    def test_kinds(self):
        rates = pd.Series([0.08, 0.10], index=["base", "high"])
        out = terminal_value_stable_growth(100.0, rates, 0.03)
        assert list(out.index) == ["base", "high"]
        grid = terminal_value_from_earnings(
            100.0, np.array([[0.08], [0.10]]), np.array([0.02, 0.03]), 0.12
        )
        assert grid.shape == (2, 2)
        assert type(terminal_value_stable_growth(1.0, 0.1, 0.0)) is float
        s = pd.Series([0.1, 0.2], index=["a", "b"])
        assert list(stable_reinvestment_rate(0.03, s).index) == ["a", "b"]

    def test_policies(self):
        with pytest.raises(ValueError, match="greater than stable_growth"):
            terminal_value_stable_growth(1.0, 0.05, 0.05)
        with pytest.raises(ValueError, match="roc"):
            terminal_value_from_earnings(1.0, 0.10, 0.03, 0.0)
        with iv.config_context(invalid="nan"):
            out = terminal_value_stable_growth(1.0, 0.08, np.array([0.03, 0.09]))
        assert out[0] == pytest.approx(20.0) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(stable_reinvestment_rate(0.03, -0.1))
        with iv.config_context(invalid="nan"):
            assert np.isnan(terminal_value_from_earnings(1.0, 0.03, 0.04, 0.1))


class TestSurvival:
    @pytest.mark.book
    def test_cash_burn_ratio(self):
        # P. 453 (Russian ed.): $1 bn of cash and EBITDA of -$1.5 bn last
        # eight months.
        assert cash_burn_ratio(1000.0, -1500.0) * 12 == pytest.approx(8.0)

    @pytest.mark.book
    def test_distress_adjusted_value(self):
        # Pp. 454-455 (Russian ed.): DCF value $1,000 m, distress sale value
        # $500 m, probability of distress 20 %.
        assert distress_adjusted_value(1000.0, 500.0, 0.2) == pytest.approx(900.0)

    def test_positive_ebitda_never_burns_cash(self):
        assert cash_burn_ratio(100.0, 50.0) == np.inf
        out = cash_burn_ratio(
            pd.Series([100.0, 100.0], index=["a", "b"]), [-50.0, 10.0]
        )
        assert list(out.index) == ["a", "b"]
        assert out["a"] == pytest.approx(2.0) and np.isinf(out["b"])

    def test_kinds(self):
        p = pd.Series([0.1, 0.5], index=["safe", "risky"])
        out = distress_adjusted_value(1000.0, 500.0, p)
        assert list(out.index) == ["safe", "risky"]
        grid = distress_adjusted_value(
            1000.0, np.array([[0.0], [500.0]]), np.array([0.0, 1.0])
        )
        assert_allclose(grid, [[1000.0, 0.0], [1000.0, 500.0]])
        assert cash_burn_ratio(
            np.array([[10.0], [20.0]]), np.array([-5.0, -10.0])
        ).shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="probability_of_distress"):
            distress_adjusted_value(1.0, 0.5, 1.2)
        with iv.config_context(invalid="nan"):
            assert np.isnan(distress_adjusted_value(1.0, 0.5, -0.1))
        with pytest.raises(ValueError, match="cash"):
            cash_burn_ratio(-1.0, -1.0)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(cash_burn_ratio(-1.0, -1.0))


class TestStableGrowthChecks:
    @pytest.mark.book
    def test_procter_and_gamble_stable_inputs_pass(self):
        # Illustration 12.3, p. 449 (Russian ed.): stable growth 3 % below the
        # 3.5 % risk-free rate, beta 1, ROE 12 %, payout 75 %.
        report = stable_growth_checks(
            0.03, 0.035, beta=1.0, payout_ratio=0.75, roc=0.12, reinvestment_rate=0.25
        )
        assert report["passed"].all()
        assert list(report.index) == [
            "growth",
            "beta",
            "payout_ratio",
            "reinvestment_rate",
        ]

    def test_failures(self):
        report = stable_growth_checks(
            0.05,
            0.035,
            beta=1.6,
            payout_ratio=0.30,
            roc=0.08,
            cost_of_capital=0.09,
            reinvestment_rate=0.0,
        )
        assert not report["passed"].any()
        assert "excess_return" in report.index

    def test_custom_thresholds(self):
        report = stable_growth_checks(0.02, 0.03, beta=1.3, beta_range=(0.8, 1.4))
        assert report.loc["beta", "passed"]

    def test_only_growth(self):
        report = stable_growth_checks(0.02, 0.03)
        assert list(report.index) == ["growth"]
        assert list(report.columns) == ["value", "lower", "upper", "passed", "rule"]
        assert report.loc["growth", "upper"] == pytest.approx(0.03)
        assert np.isnan(report.loc["growth", "lower"])
