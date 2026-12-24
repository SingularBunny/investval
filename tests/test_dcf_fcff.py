"""Tests for the free cash flow to the firm models (book chapter 15)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.cost_of_capital import capm_cost_of_equity, cost_of_capital, wacc
from investval.dcf import (
    DCFResult,
    FCFFFixedPointResult,
    FCFFResult,
    fcff_from_fcfe,
    fcff_n_stage,
    fcff_stable,
    fcff_stable_fixed_point,
    fcff_three_stage,
    fcff_two_stage,
    net_debt_cost_of_debt,
    terminal_value_from_earnings,
)
from investval.exceptions import InvalidInputWarning
from investval.growth import transition_path
from investval.rates import convert_rate_currency

PCT = 5e-5  # half a unit of the last digit of a percentage printed as 12.34 %

rates = st.floats(min_value=0.0, max_value=0.25)
growths = st.floats(min_value=-0.03, max_value=0.05)
amounts = st.floats(min_value=1.0, max_value=1e5)


# ---------------------------------------------------------------------------
# Telesp, illustration 15.1, pp. 539-540 (Russian ed.)
# ---------------------------------------------------------------------------


def _telesp():
    """Inputs of the Telesp valuation computed from the printed numbers."""
    ebit, tax, capex, dep, dwc = 3544.0, 0.30, 1659.0, 1914.0, 1119.0
    after_tax = ebit * (1.0 - tax)
    # 864 / 2480.8 = 34.83 %; p. 539 prints 34.82 % (truncated).
    reinvestment_rate = (capex - dep + dwc) / after_tax
    # The text prints the 2009 cash as 12 277; ROC = 15.68 % needs 2277
    # (10 057 + 8042 - 2277 = 15 822): a misprint.
    roc = after_tax / (10_057.0 + 8042.0 - 2277.0)
    growth = reinvestment_rate * roc
    fcff0 = after_tax + dep - capex - dwc
    ke = capm_cost_of_equity(0.07, 0.8, 0.08)
    kc = cost_of_capital(ke, 0.095, tax, equity=21_982.0, debt=5519.0)
    return {
        "reinvestment_rate": reinvestment_rate,
        "roc": roc,
        "growth": growth,
        "fcff0": fcff0,
        "cost_of_equity": ke,
        "cost_of_capital": kc,
    }


class TestFcffStable:
    @pytest.mark.book
    def test_telesp_inputs(self):
        # Illustration 15.1, pp. 539-540 (Russian ed.).
        d = _telesp()
        # 864 / 2480.8 = 34.8275 %: the book truncates it to 34.82 %.
        assert d["reinvestment_rate"] == pytest.approx(0.3482, abs=1e-4)
        assert d["roc"] == pytest.approx(0.1568, abs=PCT)
        assert d["growth"] == pytest.approx(0.0546, abs=PCT)
        assert d["fcff0"] == pytest.approx(1617.0, abs=0.5)
        assert d["cost_of_equity"] == pytest.approx(0.1340, abs=PCT)
        assert d["cost_of_capital"].debt_weight == pytest.approx(0.2007, abs=PCT)
        assert d["cost_of_capital"].cost_of_capital == pytest.approx(0.1205, abs=PCT)

    @pytest.mark.book
    def test_telesp_value(self):
        # Illustration 15.1, p. 540 (Russian ed.): BR25 901 million and an
        # equity value of BR21 939 million. Computed from the printed inputs
        # the value is BR25 895 million (0.02 % lower): the book's
        # spreadsheet carries slightly different unrounded inputs.
        d = _telesp()
        value = fcff_stable(
            d["fcff0"] * (1.0 + d["growth"]),
            d["cost_of_capital"].cost_of_capital,
            d["growth"],
        )
        assert value == pytest.approx(25_901.0, rel=5e-4)
        assert value + 1557.0 - 5519.0 == pytest.approx(21_939.0, rel=5e-4)

    @pytest.mark.book
    def test_telesp_rounded_inputs(self):
        # The printed rounded inputs give BR25 877 million, 0.09 % below the
        # printed BR25 901 million (rounding of WACC and growth).
        assert fcff_stable(1617.0 * 1.0546, 0.1205, 0.0546) == pytest.approx(
            25_901.0, rel=1e-3
        )

    @pytest.mark.book
    def test_fcff_fcfe_consistency_example(self):
        # Box "Will the equity value be the same?", pp. 552-553 (Russian ed.):
        # EBIT $166.67 million (printed once as 167.67, a misprint: 166.67
        # gives the printed $1000 million and net income of $83.202 million),
        # equity $600 million at 13.87 %, debt $400 million at 7 % (the
        # weights are misprinted as 700/1000 and 300/1000).
        kc = wacc(0.1387, 0.07, 0.40, 400.0 / 1000.0)
        assert kc == pytest.approx(0.10, abs=PCT)
        firm = fcff_stable(166.67 * (1.0 - 0.40), kc, 0.0)
        assert firm == pytest.approx(1000.0, abs=0.5)
        net_income = (166.67 - 0.07 * 400.0) * (1.0 - 0.40)
        assert net_income == pytest.approx(83.202, abs=5e-4)
        assert firm - 400.0 == pytest.approx(net_income / 0.1387, abs=0.5)

    def test_formula(self):
        assert fcff_stable(100.0, 0.10, 0.05) == pytest.approx(2000.0)
        assert isinstance(fcff_stable(100.0, 0.10, 0.05), float)

    def test_series_keeps_index(self):
        flows = pd.Series([100.0, 200.0], index=["a", "b"])
        out = fcff_stable(flows, 0.10, 0.02)
        assert list(out.index) == ["a", "b"]
        assert_allclose(out, [1250.0, 2500.0])

    def test_broadcasting(self):
        out = fcff_stable(100.0, np.array([0.08, 0.10])[:, None], [0.01, 0.02, 0.03])
        assert out.shape == (2, 3)
        assert out[1, 1] == pytest.approx(1250.0)

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="cost_of_capital"):
            fcff_stable(100.0, 0.05, 0.05)

    def test_invalid_nan(self):
        with iv.config_context(invalid="nan"):
            out = fcff_stable(100.0, 0.10, [0.02, 0.12])
        assert out[0] == pytest.approx(1250.0)
        assert np.isnan(out[1])

    def test_invalid_warn(self):
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = fcff_stable(100.0, 0.10, 0.10)
        assert np.isnan(out)

    @given(amounts, rates, growths)
    def test_inverse(self, flow, kc, g):
        if kc - g < 0.005:
            return
        value = fcff_stable(flow, kc, g)
        assert value * (kc - g) == pytest.approx(flow, rel=1e-9)

    @given(
        st.floats(min_value=10.0, max_value=1e4),
        st.floats(min_value=0.0, max_value=0.5),
        st.floats(min_value=0.0, max_value=1e4),
        st.floats(min_value=0.01, max_value=0.15),
        st.floats(min_value=10.0, max_value=1e5),
    )
    def test_firm_and_equity_valuations_agree(self, ebit, tax, debt, kd, equity):
        # Zero-growth perpetuity with interest = cost of debt x debt and a
        # cost of equity consistent with the market values (p. 553): the
        # firm value minus debt equals net income over the cost of equity.
        net_income = (ebit - kd * debt) * (1.0 - tax)
        if net_income <= 0.0:
            return
        ke = net_income / equity
        kc = wacc(ke, kd, tax, debt / (debt + equity))
        firm = fcff_stable(ebit * (1.0 - tax), kc, 0.0)
        assert firm - debt == pytest.approx(equity, rel=1e-9)


# ---------------------------------------------------------------------------
# Target, illustration 15.2, pp. 543-545 (Russian ed.)
# ---------------------------------------------------------------------------


def _target_cost_of_capital() -> float:
    # Cost of equity 3.5 % + 1.05 x 5 %, pre-tax cost of debt 4.5 %, tax
    # 35 %, debt with leases $18 162 million, equity $34 346 million. The book
    # prints 6.74 %; its terminal value of $65 597 million uses the unrounded
    # 6.7352 %.
    ke = capm_cost_of_equity(0.035, 1.05, 0.05)
    return cost_of_capital(ke, 0.045, 0.35, equity=34_346.0, debt=18_162.0)


def _target_roc() -> float:
    # Lease-adjusted ROC: 5346 (1 - 0.35) / (16 814 + 2353 + 15 347 - 2200),
    # printed 10.75 %; growth = 40 % x ROC = 4.30 %. The book's terminal
    # value needs the unrounded growth (4.3014 %).
    return 5346.0 * (1.0 - 0.35) / (16_814.0 + 2353.0 + 15_347.0 - 2200.0)


def _target(**kwargs):
    kc = _target_cost_of_capital().cost_of_capital
    return fcff_two_stage(
        5346.0,
        0.35,
        0.40 * _target_roc(),
        5,
        kc,
        0.03,
        reinvestment_rate=0.40,
        stable_roc=kc,
        cash=1712.0,
        debt=18_162.0,
        shares_outstanding=689.13,
        **kwargs,
    )


class TestFcffTwoStage:
    @pytest.mark.book
    def test_target_inputs(self):
        # Illustration 15.2, p. 544 (Russian ed.).
        res = _target_cost_of_capital()
        assert _target_roc() == pytest.approx(0.1075, abs=PCT)
        assert res.cost_of_equity == pytest.approx(0.0875, abs=PCT)
        # 4.5 % x 0.65 = 2.925 %, printed rounded up to 2.93 %.
        assert res.after_tax_cost_of_debt == pytest.approx(0.02925)
        assert res.debt_weight == pytest.approx(0.3459, abs=PCT)
        assert res.cost_of_capital == pytest.approx(0.0674, abs=PCT)

    @pytest.mark.book
    def test_target_projection(self):
        # Illustration 15.2, p. 544 (Russian ed.). The year-1 reinvestment is
        # printed as 1149; 40 % of 3624 is 1450, and the printed FCFF of 2175
        # confirms it: a misprint. Year 4 is printed 4113 and 2468 where the
        # book's own growth gives 4112.47 and 2467.48, and year-5 reinvestment
        # 1715 where 40 % of 4289.37 is 1715.75: rows rounded in a
        # spreadsheet, so a unit of slack.
        res = _target()
        p = res.projection
        assert_allclose(p["ebit_after_tax"], [3624, 3780, 3943, 4113, 4289], atol=1.0)
        assert_allclose(p["reinvestment"], [1450, 1512, 1577, 1645, 1715], atol=1.0)
        assert_allclose(p["fcff"], [2175, 2268, 2366, 2468, 2574], atol=1.0)
        assert_allclose(p["present_value"], [2037, 1991, 1946, 1901, 1858], atol=0.5)
        assert_allclose(p["reinvestment_rate"], 0.40)

    @pytest.mark.book
    def test_target_value(self):
        # Illustration 15.2, pp. 544-545 (Russian ed.): stable reinvestment
        # 3 % / 6.74 % = 44.54 %, terminal value $65 597 million, equity
        # $40 636 million, $58.97 per share.
        res = _target()
        assert isinstance(res, FCFFResult)
        assert isinstance(res, DCFResult)
        assert res.stable_reinvestment_rate == pytest.approx(0.4454, abs=PCT)
        assert res.terminal_value == pytest.approx(65_597.0, abs=0.5)
        # Equity 40 635.4 against the printed 40 636 (the comparison table on
        # p. 545 prints 40 633): rounding of the operating asset value.
        assert res.equity_value == pytest.approx(40_636.0, abs=1.0)
        assert res.value_per_share == pytest.approx(58.97, abs=0.005)
        assert res.firm_value == pytest.approx(res.value + 1712.0)
        assert res.equity_value == pytest.approx(res.firm_value - 18_162.0)

    @pytest.mark.book
    def test_target_rounded_inputs(self):
        # With the printed 4.30 % and 6.74 % the terminal value is $65 505
        # million, 0.14 % below the printed $65 597 million, which uses the
        # unrounded rates.
        res = fcff_two_stage(
            5346.0,
            0.35,
            0.043,
            5,
            0.0674,
            0.03,
            reinvestment_rate=0.40,
            stable_roc=0.0674,
            cash=1712.0,
            debt=18_162.0,
            shares_outstanding=689.13,
        )
        assert res.terminal_value == pytest.approx(65_597.0, rel=2e-3)
        assert res.value_per_share == pytest.approx(58.97, rel=2e-3)

    def test_roc_instead_of_reinvestment_rate(self):
        # Growth 4.30 % = ROC 10.75 % x reinvestment rate 40 % (p. 544).
        a = _target()
        kc = _target_cost_of_capital().cost_of_capital
        b = fcff_two_stage(
            5346.0,
            0.35,
            0.40 * _target_roc(),
            5,
            kc,
            0.03,
            roc=_target_roc(),
            stable_roc=kc,
            cash=1712.0,
            debt=18_162.0,
            shares_outstanding=689.13,
        )
        assert b.value == pytest.approx(a.value)

    def test_stable_inputs_default(self):
        res = fcff_two_stage(
            100.0, 0.25, 0.08, 3, 0.09, 0.03, reinvestment_rate=0.5, stable_roc=0.09
        )
        assert res.stable_cost_of_capital == pytest.approx(0.09)
        assert res.stable_tax_rate == pytest.approx(0.25)
        assert np.isnan(res.value_per_share)
        assert res.equity_value == pytest.approx(res.value)

    def test_stable_tax_rate(self):
        res = fcff_two_stage(
            100.0,
            0.20,
            0.08,
            3,
            0.09,
            0.03,
            reinvestment_rate=0.5,
            stable_reinvestment_rate=0.3,
            stable_tax_rate=0.35,
        )
        ebit_next = 100.0 * 1.08**3 * 1.03
        assert res.terminal_fcff == pytest.approx(ebit_next * 0.65 * 0.7)

    def test_zero_years_is_stable_model(self):
        res = fcff_two_stage(
            100.0, 0.3, 0.10, 0, 0.09, 0.03, reinvestment_rate=0.5, stable_roc=0.12
        )
        expected = fcff_stable(100.0 * 0.7 * 1.03 * (1 - 0.25), 0.09, 0.03)
        assert res.value == pytest.approx(expected)
        assert res.projection.empty

    @given(
        st.floats(min_value=1.0, max_value=1e4),
        st.floats(min_value=0.0, max_value=0.4),
        st.floats(min_value=-0.02, max_value=0.04),
        st.floats(min_value=0.0, max_value=0.9),
        st.floats(min_value=0.06, max_value=0.15),
        st.integers(min_value=0, max_value=12),
    )
    def test_collapses_to_stable_model(self, ebit, tax, g, rr, kc, n):
        # Equal high-growth and stable inputs give the stable model.
        res = fcff_two_stage(
            ebit,
            tax,
            g,
            n,
            kc,
            g,
            reinvestment_rate=rr,
            stable_reinvestment_rate=rr,
        )
        expected = fcff_stable(ebit * (1 - tax) * (1 + g) * (1 - rr), kc, g)
        assert res.value == pytest.approx(expected, rel=1e-9)

    def test_exactly_one_reinvestment_input(self):
        with pytest.raises(ValueError, match="reinvestment_rate"):
            fcff_two_stage(100.0, 0.3, 0.1, 5, 0.09, 0.03, stable_roc=0.1)
        with pytest.raises(ValueError, match="reinvestment_rate"):
            fcff_two_stage(
                100.0,
                0.3,
                0.1,
                5,
                0.09,
                0.03,
                reinvestment_rate=0.5,
                roc=0.2,
                stable_roc=0.1,
            )
        with pytest.raises(ValueError, match="stable_reinvestment_rate"):
            fcff_two_stage(100.0, 0.3, 0.1, 5, 0.09, 0.03, reinvestment_rate=0.5)

    def test_structural_errors(self):
        with pytest.raises(TypeError, match="n_years"):
            fcff_two_stage(
                100.0, 0.3, 0.1, 2.5, 0.09, 0.03, reinvestment_rate=0.5, stable_roc=0.1
            )
        with pytest.raises(TypeError, match="high_growth"):
            fcff_two_stage(
                100.0,
                0.3,
                [0.1, 0.2],
                2,
                0.09,
                0.03,
                reinvestment_rate=0.5,
                stable_roc=0.1,
            )

    def test_invalid_stable_cost_raises(self):
        with pytest.raises(ValueError, match="stable_cost_of_capital"):
            fcff_two_stage(
                100.0, 0.3, 0.1, 5, 0.09, 0.09, reinvestment_rate=0.5, stable_roc=0.1
            )

    def test_invalid_stable_cost_nan_and_warn(self):
        kwargs = {"reinvestment_rate": 0.5, "stable_roc": 0.1}
        with iv.config_context(invalid="nan"):
            res = fcff_two_stage(100.0, 0.3, 0.1, 5, 0.09, 0.10, **kwargs)
        assert np.isnan(res.value)
        assert np.isnan(res.terminal_value)
        assert np.isfinite(res.pv_cash_flows)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = fcff_two_stage(100.0, 0.3, 0.1, 5, 0.09, 0.10, **kwargs)
        assert np.isnan(res.equity_value)

    def test_invalid_roc(self):
        with pytest.raises(ValueError, match="stable_roc"):
            fcff_two_stage(
                100.0, 0.3, 0.1, 5, 0.09, 0.03, reinvestment_rate=0.5, stable_roc=0.0
            )
        with iv.config_context(invalid="nan"):
            res = fcff_two_stage(
                100.0, 0.3, 0.1, 5, 0.09, 0.03, reinvestment_rate=0.5, stable_roc=-0.1
            )
        assert np.isnan(res.value)

    def test_invalid_shares(self):
        with pytest.raises(ValueError, match="shares_outstanding"):
            fcff_two_stage(
                100.0,
                0.3,
                0.1,
                5,
                0.09,
                0.03,
                reinvestment_rate=0.5,
                stable_roc=0.1,
                shares_outstanding=0.0,
            )

    def test_summary_and_series(self):
        res = _target()
        assert "value_per_share" in res.summary()
        assert res.to_series()["stable_growth"] == pytest.approx(0.03)


# ---------------------------------------------------------------------------
# Gerdau Steel, illustration 15.4, pp. 547-550 (Russian ed.)
# ---------------------------------------------------------------------------


class TestGerdau:
    @pytest.mark.book
    def test_reais_projection(self):
        # Illustration 15.4, pp. 548 and 550 (Russian ed.): EBIT R$8005
        # million, 34 % tax, 60 % reinvested at 16 % ROC = 9.6 % growth; the
        # cost of capital in reais is 10.79 % converted with 5 % and 2 %
        # inflation, 14.05 %.
        kc = convert_rate_currency(0.1079, 0.02, 0.05)
        assert kc == pytest.approx(0.1405, abs=PCT)
        stable_kc = convert_rate_currency(0.0868, 0.02, 0.05)
        stable_g = convert_rate_currency(0.03, 0.02, 0.05)
        assert stable_kc == pytest.approx(0.1189, abs=1.5e-4)  # printed 11.89 %
        assert stable_g == pytest.approx(0.0603, abs=PCT)
        res = fcff_two_stage(
            8005.0,
            0.34,
            0.60 * 0.16,
            5,
            0.1405,
            0.0603,
            reinvestment_rate=0.60,
            stable_reinvestment_rate=0.3457,
            stable_cost_of_capital=0.1189,
        )
        p = res.projection
        assert_allclose(p["ebit_after_tax"], [5790, 6346, 6956, 7623, 8355], atol=0.5)
        assert_allclose(p["reinvestment"], [3474, 3808, 4173, 4574, 5013], atol=0.5)
        assert_allclose(p["fcff"], [2316, 2539, 2782, 3049, 3342], atol=0.5)
        assert_allclose(p["present_value"][:4], [2031, 1952, 1875, 1802], atol=0.5)

    @pytest.mark.book
    def test_reais_terminal_value(self):
        # p. 550 (Russian ed.) prints a terminal value of R$96 230 million for
        # [8355 (1.0603)(1 - 0.3457)] / (0.1189 - 0.0603); those printed
        # inputs give R$98 913 million. The present values and the R$59 261
        # million total use 96 230, so the book's spreadsheet must have used
        # other inputs; we assert the formula on the printed inputs.
        res = fcff_two_stage(
            8005.0,
            0.34,
            0.096,
            5,
            0.1405,
            0.0603,
            reinvestment_rate=0.60,
            stable_reinvestment_rate=0.3457,
            stable_cost_of_capital=0.1189,
        )
        last = res.projection["ebit_after_tax"].iloc[-1]
        assert res.terminal_value == pytest.approx(
            last * 1.0603 * (1 - 0.3457) / (0.1189 - 0.0603)
        )
        # 98 916 from the unrounded EBIT (1 - t) of 8355.4; 98 913 from 8355.
        assert res.terminal_value == pytest.approx(98_913.0, rel=5e-5)

    @pytest.mark.book
    def test_dollar_terminal_value(self):
        # p. 549 (Russian ed.): $3213 = 8355 / 2.60 (printed "8335", a
        # misprint), stable reinvestment 3 % / 8.68 % = 34.57 %, terminal value
        # $38 096 million; the printed inputs give $38 128 million (0.08 %):
        # the book used the unrounded exchange rate and cost of capital.
        tv = terminal_value_from_earnings(8355.0 / 2.60 * 1.03, 0.0868, 0.03, 0.0868)
        assert tv == pytest.approx(38_096.0, rel=1e-3)


# ---------------------------------------------------------------------------
# Amgen, illustration 15.3, pp. 545-547 (Russian ed.)
# ---------------------------------------------------------------------------


def _amgen(**kwargs):
    # EBIT (1 - t) of $5811 million at a 20 % tax rate: EBIT $7263.75
    # million; 5.86 % growth for five years, a linear transition to 3 % over
    # the next five; reinvestment 34.13 % -> 30 % (stable ROC 10 %); cost of
    # capital 11.23 % -> 8.23 %; the tax rate rises to 35 % in stable growth.
    return fcff_three_stage(
        5811.0 / 0.80,
        0.20,
        0.0586,
        5,
        5,
        0.1123,
        0.03,
        reinvestment_rate=0.3413,
        stable_roc=0.10,
        stable_cost_of_capital=0.0823,
        stable_tax_rate=0.35,
        cash=9552.0,
        debt=9714.0,
        **kwargs,
    )


class TestFcffThreeStage:
    @pytest.mark.book
    def test_amgen_projection(self):
        # Figure 15.1, p. 546 (Russian ed.). The figure's rows are rounded to
        # whole millions; its EBIT row is EBIT (1 - t) / 0.8 of rounded
        # values and runs up to $1.2 million (0.01 %) above ours in years 8-9.
        res = _amgen()
        p = res.projection
        assert_allclose(
            p["ebit"],
            [7690, 8140, 8617, 9122, 9657, 10168, 10647, 11089, 11485, 11829],
            rtol=2e-4,
        )
        assert_allclose(
            p["ebit_after_tax"],
            [6152, 6512, 6894, 7298, 7726, 8134, 8518, 8871, 9188, 9463],
            atol=1.0,
        )
        assert_allclose(
            p["reinvestment"],
            [2100, 2223, 2353, 2491, 2637, 2709, 2767, 2808, 2832, 2839],
            atol=1.0,
        )
        assert_allclose(
            p["fcff"],
            [4052, 4289, 4541, 4807, 5089, 5425, 5751, 6063, 6355, 6624],
            atol=1.0,
        )
        assert_allclose(
            p["discount_rate"],
            [0.1123] * 5 + [0.1063, 0.1003, 0.0943, 0.0883, 0.0823],
            atol=1e-12,
        )

    @pytest.mark.book
    def test_amgen_value(self):
        # Figure 15.1, p. 546 (Russian ed.): terminal-year EBIT 12 184,
        # EBIT (1 - t) 7920, reinvestment 2376, FCFF 5544; operating assets
        # $69 598 million; equity $69 436 million. The figure prints the
        # terminal value as 5544 / (0.0823 - 0.03) = 105 950, but that
        # quotient is 106 004 (from unrounded FCFF 5543.4: 105 992); the
        # operating assets agree with the quotient, so the label is the
        # misprint. Rounding in the figure leaves the value $1.1 million
        # (0.002 %) above the printed one.
        res = _amgen()
        assert res.terminal_fcff == pytest.approx(5544.0, abs=1.0)
        assert res.terminal_value == pytest.approx(res.terminal_fcff / 0.0523)
        assert res.value == pytest.approx(69_598.0, rel=5e-5)
        assert res.equity_value == pytest.approx(69_436.0, rel=5e-5)
        assert res.stable_reinvestment_rate == pytest.approx(0.30)

    @pytest.mark.book
    def test_amgen_as_n_stage(self):
        # The same valuation with explicit year-by-year inputs.
        growth = np.r_[np.full(5, 0.0586), transition_path(0.0586, 0.03, 5)]
        rr = np.r_[np.full(5, 0.3413), transition_path(0.3413, 0.30, 5)]
        kc = np.r_[np.full(5, 0.1123), transition_path(0.1123, 0.0823, 5)]
        res = fcff_n_stage(
            5811.0 / 0.80,
            0.20,
            pd.Series(growth, index=pd.RangeIndex(2009, 2019, name="year")),
            rr,
            kc,
            0.03,
            stable_roc=0.10,
            stable_tax_rate=0.35,
            cash=9552.0,
            debt=9714.0,
        )
        assert list(res.projection.index) == list(range(2009, 2019))
        assert res.value == pytest.approx(_amgen().value, rel=1e-12)
        assert res.stable_cost_of_capital == pytest.approx(0.0823)

    def test_no_transition_is_two_stage(self):
        a = fcff_three_stage(
            100.0,
            0.3,
            0.10,
            5,
            0,
            0.10,
            0.03,
            reinvestment_rate=0.5,
            stable_roc=0.12,
            stable_cost_of_capital=0.09,
        )
        b = fcff_two_stage(
            100.0,
            0.3,
            0.10,
            5,
            0.10,
            0.03,
            reinvestment_rate=0.5,
            stable_roc=0.12,
            stable_cost_of_capital=0.09,
        )
        assert a.value == pytest.approx(b.value)

    def test_transition_reaches_stable_inputs(self):
        res = fcff_three_stage(
            100.0,
            0.3,
            0.12,
            2,
            4,
            0.11,
            0.03,
            reinvestment_rate=0.6,
            stable_reinvestment_rate=0.25,
            stable_cost_of_capital=0.08,
        )
        p = res.projection
        assert len(p) == 6
        assert p["growth"].iloc[-1] == pytest.approx(0.03)
        assert p["reinvestment_rate"].iloc[-1] == pytest.approx(0.25)
        assert p["discount_rate"].iloc[-1] == pytest.approx(0.08)

    def test_roc_input(self):
        a = fcff_three_stage(
            100.0,
            0.3,
            0.12,
            2,
            2,
            0.11,
            0.03,
            roc=0.24,
            stable_reinvestment_rate=0.25,
        )
        assert_allclose(a.projection["reinvestment_rate"].iloc[:2], 0.5)


class TestFcffNStage:
    def test_scalar_inputs_broadcast(self):
        res = fcff_n_stage(
            100.0,
            0.25,
            [0.10, 0.08],
            0.4,
            0.09,
            0.03,
            stable_reinvestment_rate=0.2,
        )
        ebit = 100.0 * np.cumprod([1.10, 1.08])
        assert_allclose(res.projection["ebit"], ebit)
        assert_allclose(res.projection["fcff"], ebit * 0.75 * 0.6)
        assert_allclose(res.projection["tax_rate"], 0.25)

    def test_per_year_tax_rate(self):
        res = fcff_n_stage(
            100.0,
            [0.0, 0.2],
            [0.0, 0.0],
            0.0,
            0.10,
            0.0,
            stable_reinvestment_rate=0.0,
        )
        assert_allclose(res.projection["ebit_after_tax"], [100.0, 80.0])
        assert res.stable_tax_rate == pytest.approx(0.2)
        assert res.terminal_value == pytest.approx(800.0)

    def test_wrong_length(self):
        with pytest.raises(ValueError, match="tax_rate"):
            fcff_n_stage(
                100.0,
                [0.2, 0.2, 0.2],
                [0.1, 0.1],
                0.5,
                0.09,
                0.03,
                stable_reinvestment_rate=0.2,
            )

    def test_two_dimensional_growth(self):
        with pytest.raises(ValueError, match="growth"):
            fcff_n_stage(
                100.0,
                0.2,
                [[0.1, 0.1]],
                0.5,
                0.09,
                0.03,
                stable_reinvestment_rate=0.2,
            )

    def test_negative_fcff_allowed(self):
        res = fcff_n_stage(
            100.0,
            0.3,
            [0.5, 0.3],
            [1.5, 1.2],
            0.12,
            0.03,
            stable_reinvestment_rate=0.25,
        )
        assert (res.projection["fcff"] < 0).all()
        assert np.isfinite(res.value)

    def test_no_forecast_years_requires_scalars(self):
        res = fcff_n_stage(
            100.0, 0.25, [], 0.4, 0.09, 0.03, stable_reinvestment_rate=0.2
        )
        assert res.value == pytest.approx(
            fcff_stable(100 * 0.75 * 1.03 * 0.8, 0.09, 0.03)
        )
        with pytest.raises(ValueError, match="stable_cost_of_capital"):
            fcff_n_stage(100.0, 0.25, [], 0.4, [], 0.03, stable_reinvestment_rate=0.2)


# ---------------------------------------------------------------------------
# Other formulas
# ---------------------------------------------------------------------------


class TestFcffFromFcfe:
    @pytest.mark.book
    def test_consistency_example(self):
        # pp. 534 and 553 (Russian ed.): with no reinvestment and no net
        # borrowing FCFE is net income, $83.202 million; adding after-tax
        # interest of 0.07 x 400 x (1 - 0.4) gives EBIT (1 - t) = $100.002m.
        out = fcff_from_fcfe(83.202, 28.0, 0.40, 0.0)
        assert out == pytest.approx(166.67 * 0.6, abs=5e-4)

    def test_formula(self):
        out = fcff_from_fcfe(50.0, 20.0, 0.25, 10.0, preferred_dividends=5.0)
        assert out == pytest.approx(50.0 + 15.0 - 10.0 + 5.0)

    def test_series_and_broadcast(self):
        fcfe = pd.Series([10.0, 20.0], index=[2020, 2021])
        out = fcff_from_fcfe(fcfe, 4.0, 0.25, pd.Series([1.0, 2.0], index=[2020, 2021]))
        assert list(out.index) == [2020, 2021]
        assert_allclose(out, [12.0, 21.0])
        arr = fcff_from_fcfe([10.0, 20.0], 4.0, np.array([[0.0], [0.5]]), 0.0)
        assert arr.shape == (2, 2)


class TestNetDebtCostOfDebt:
    @pytest.mark.book
    def test_box_example(self):
        # Box "Net debt versus gross debt", pp. 551-552 (Russian ed.).
        assert net_debt_cost_of_debt(0.07, 400.0, 200.0, 0.05) == pytest.approx(0.09)

    def test_series_and_broadcast(self):
        out = net_debt_cost_of_debt(
            0.07, 400.0, pd.Series([0.0, 200.0], index=["x", "y"]), 0.05
        )
        assert list(out.index) == ["x", "y"]
        assert_allclose(out, [0.07, 0.09])
        assert net_debt_cost_of_debt(
            0.07, 400.0, [[0.0], [100.0]], [0.05, 0.03]
        ).shape == (
            2,
            2,
        )

    def test_invalid(self):
        with pytest.raises(ValueError, match="cash"):
            net_debt_cost_of_debt(0.07, 400.0, 400.0, 0.05)
        with iv.config_context(invalid="nan"):
            assert np.isnan(net_debt_cost_of_debt(0.07, 400.0, 500.0, 0.05))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            net_debt_cost_of_debt(0.07, 400.0, 400.0, 0.05)


class TestFixedPoint:
    @pytest.mark.book
    def test_telesp_iteration(self):
        # Box "Market value weights, cost of capital and circular reasoning",
        # p. 541 (Russian ed.): starting from the market value of equity,
        # BR21 982 million, the estimate is BR21 939 million; iterating the
        # weights converges to BR21 946 million. From the printed inputs the
        # fixed point is BR21 941 million (the book's spreadsheet carries
        # slightly different unrounded inputs, as in test_telesp_value).
        d = _telesp()
        res = fcff_stable_fixed_point(
            d["fcff0"] * (1.0 + d["growth"]),
            d["cost_of_equity"],
            0.095,
            0.30,
            5519.0,
            d["growth"],
            cash=1557.0,
        )
        assert isinstance(res, FCFFFixedPointResult)
        assert res.equity_value == pytest.approx(21_946.0, rel=5e-4)
        # At the fixed point the weights reproduce the value.
        kc = wacc(d["cost_of_equity"], 0.095, 0.30, res.debt_to_capital)
        assert kc == pytest.approx(res.cost_of_capital)
        assert fcff_stable(
            d["fcff0"] * (1.0 + d["growth"]), kc, d["growth"]
        ) == pytest.approx(res.operating_asset_value)
        assert res.equity_value == pytest.approx(
            res.operating_asset_value + 1557.0 - 5519.0
        )

    @given(
        st.floats(min_value=1.0, max_value=1e4),
        st.floats(min_value=0.08, max_value=0.20),
        st.floats(min_value=0.02, max_value=0.10),
        st.floats(min_value=0.0, max_value=0.4),
        st.floats(min_value=0.0, max_value=1e5),
        st.floats(min_value=-0.02, max_value=0.04),
        st.floats(min_value=0.0, max_value=1e4),
    )
    def test_fixed_point_property(self, flow, ke, kd, tax, debt, g, cash):
        if kd * (1 - tax) - g < 0.005 or kd > ke:
            return
        with iv.config_context(invalid="nan"):
            res = fcff_stable_fixed_point(flow, ke, kd, tax, debt, g, cash=cash)
        if not np.isfinite(res.equity_value):
            return
        kc = wacc(ke, kd, tax, res.debt_to_capital)
        assert fcff_stable(flow, kc, g) == pytest.approx(
            res.operating_asset_value, rel=1e-8
        )

    def test_no_positive_equity(self):
        with pytest.raises(ValueError, match="equity"):
            fcff_stable_fixed_point(10.0, 0.12, 0.06, 0.3, 1000.0, 0.02)
        with iv.config_context(invalid="nan"):
            res = fcff_stable_fixed_point(10.0, 0.12, 0.06, 0.3, 1000.0, 0.02)
        assert np.isnan(res.equity_value)

    def test_scalar_only(self):
        with pytest.raises(TypeError, match="next_fcff"):
            fcff_stable_fixed_point([10.0, 20.0], 0.12, 0.06, 0.3, 100.0, 0.02)


class TestReviewRegressions:
    """Defects found by an independent review of the area (R6)."""

    def test_n_stage_series_aligned_on_labels(self):
        # Per-year Series are matched by year, not by position.
        growth = pd.Series([0.10, 0.08], index=[2011, 2012])
        tax = pd.Series([0.30, 0.25], index=[2012, 2011])
        rr = pd.Series([0.5, 0.4], index=[2012, 2011])
        kc = pd.Series([0.10, 0.09], index=[2012, 2011])
        res = fcff_n_stage(
            100.0, tax, growth, rr, kc, 0.03, stable_reinvestment_rate=0.2
        )
        expected = fcff_n_stage(
            100.0,
            [0.25, 0.30],
            [0.10, 0.08],
            [0.4, 0.5],
            [0.09, 0.10],
            0.03,
            stable_reinvestment_rate=0.2,
        )
        assert list(res.projection.index) == [2011, 2012]
        assert_allclose(res.projection["tax_rate"], [0.25, 0.30])
        assert_allclose(res.projection["discount_rate"], [0.09, 0.10])
        assert res.value == pytest.approx(expected.value)
        # A year missing from one Series gives missing values, as in pandas.
        partial = pd.Series([0.25, 0.30], index=[2012, 2013])
        res = fcff_n_stage(
            100.0, partial, growth, 0.4, 0.09, 0.03, stable_reinvestment_rate=0.2
        )
        assert list(res.projection.index) == [2011, 2012, 2013]
        assert np.isnan(res.value)

    def test_fixed_point_missing_input_propagates(self):
        # nan is a missing input: it propagates without an error or warning.
        for args in (
            (np.nan, 0.134, 0.095, 0.30, 5519.0, 0.0546),
            (1705.0, np.nan, 0.095, 0.30, 5519.0, 0.0546),
            (1705.0, 0.134, 0.095, np.nan, 5519.0, 0.0546),
            (1705.0, 0.134, 0.095, 0.30, 5519.0, np.nan),
        ):
            res = fcff_stable_fixed_point(*args, cash=1557.0)
            assert np.isnan(res.equity_value)
            assert np.isnan(res.cost_of_capital)
        res = fcff_stable_fixed_point(
            1705.0, 0.134, 0.095, 0.30, 5519.0, 0.0546, cash=np.nan
        )
        assert np.isnan(res.equity_value)

    def test_fixed_point_scale_invariant(self):
        # Money amounts scale the solution; huge inputs overflowed the
        # quadratic and raised "no positive equity value".
        base = fcff_stable_fixed_point(
            1705.0, 0.134, 0.095, 0.30, 5519.0, 0.0546, cash=1557.0
        )
        scale = 1e300 / 5519.0
        big = fcff_stable_fixed_point(
            1705.0 * scale,
            0.134,
            0.095,
            0.30,
            5519.0 * scale,
            0.0546,
            cash=1557.0 * scale,
        )
        assert big.equity_value == pytest.approx(base.equity_value * scale, rel=1e-12)
        assert big.debt_to_capital == pytest.approx(base.debt_to_capital, rel=1e-12)

    def test_fixed_point_rejects_spurious_root(self):
        # With no cash flow the quadratic has a spurious root where the cost of
        # capital equals the growth rate; it was returned with equity -100.
        with pytest.raises(ValueError, match="equity"):
            fcff_stable_fixed_point(0.0, 0.10, 0.01, 0.0, 100.0, 0.03)
        # With enough cash the meaningful root remains: equity = cash - debt.
        res = fcff_stable_fixed_point(0.0, 0.10, 0.01, 0.0, 100.0, 0.03, cash=200.0)
        assert res.equity_value == pytest.approx(100.0)
        assert res.operating_asset_value == pytest.approx(0.0, abs=1e-9)
        assert res.cost_of_capital > 0.03

    @given(
        st.floats(min_value=10.0, max_value=1e4),
        st.floats(min_value=0.0, max_value=0.5),
        st.floats(min_value=0.0, max_value=0.15),
        st.floats(min_value=0.0, max_value=0.05),
        st.integers(min_value=0, max_value=15),
        st.floats(min_value=0.06, max_value=0.14),
    )
    def test_roc_equal_cost_of_capital(self, ebit, tax, high, stable, n, kc):
        # Book convention (ch. 15): the reinvestment of each year is g / ROC of
        # that year and next year's income grows from the base year. With
        # ROC = WACC the value is X0 / k [(1 + g) + (gn - g) q**n], q = (1 + g) /
        # (1 + k): next year's after-tax income capitalised at the cost of
        # capital when g = gn, so growth after the first year adds no value.
        if kc - max(high, stable) < 0.005:
            return
        res = fcff_two_stage(ebit, tax, high, n, kc, stable, roc=kc, stable_roc=kc)
        x0 = ebit * (1.0 - tax)
        q = (1.0 + high) / (1.0 + kc)
        expected = x0 / kc * ((1.0 + high) + (stable - high) * q**n)
        if n == 0:
            expected = x0 * (1.0 + stable) / kc
        assert res.value == pytest.approx(expected, rel=1e-9)
        flat = fcff_two_stage(ebit, tax, stable, n, kc, stable, roc=kc, stable_roc=kc)
        assert flat.value == pytest.approx(x0 * (1.0 + stable) / kc, rel=1e-9)
