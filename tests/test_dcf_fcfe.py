from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.cost_of_capital import capm_cost_of_equity
from investval.dcf import (
    DCFResult,
    FCFEResult,
    cash_to_fcfe_ratio,
    ddm_gordon,
    ddm_three_stage,
    ddm_two_stage,
    fcfe,
    fcfe_n_stage,
    fcfe_stable,
    fcfe_three_stage,
    fcfe_two_stage,
    noncash_roe,
    stable_reinvestment_rate,
)
from investval.exceptions import InvalidInputWarning
from investval.growth import equity_reinvestment_rate, fundamental_growth_net_income

PCT = 5e-5

# Illustration 14.1, Disney 2001-2010, pp. 498-499 (Russian ed.). The first
# table prints 2001 net income as 158; the second table and the FCFE of -586
# show it is -158.
DISNEY = pd.DataFrame(
    {
        "net_income": [-158, 1236, 1267, 2345, 2533, 3374, 4687, 4427, 3307, 3963],
        "depreciation": [1754, 1042, 1077, 1210, 1339, 1437, 1491, 1582, 1631, 1713],
        "capex": [2015, 3176, 2755, 1484, 1691, 1300, 597, 2162, 1940, 4693],
        "change_in_working_capital": [244, -59, -47, 51, 270, -136, 45, 485, -109, 308],
        "debt_issued": [2884, 4005, 899, 276, 422, 2891, 4990, 1006, 1750, 1190],
        "debt_repaid": [2807, 2113, 2059, 2479, 1775, 1950, 2294, 477, 1617, 1371],
    },
    index=pd.Index(range(2001, 2011), name="year"),
    dtype=float,
)


class TestFcfeFormula:
    @pytest.mark.book
    def test_disney_full_formula(self):
        # Illustration 14.1, pp. 498-499 (Russian ed.).
        d = DISNEY
        out = fcfe(
            d["net_income"],
            d["capex"],
            d["depreciation"],
            d["change_in_working_capital"],
            d["debt_issued"] - d["debt_repaid"],
        )
        assert list(out.index) == list(d.index)
        assert_allclose(
            out, [-586, 1053, -1524, -183, 558, 4588, 8232, 3891, 3240, 494], atol=0.5
        )
        assert out.sum() == pytest.approx(19763.0, abs=0.5)

    @pytest.mark.book
    def test_disney_debt_ratio_formula(self):
        # Illustration 14.1, p. 499: net debt as a share of reinvestment over
        # the whole period, 15.96 %, gives a smoother FCFE with the same total.
        d = DISNEY
        totals = d.sum()
        debt_ratio = (totals["debt_issued"] - totals["debt_repaid"]) / (
            totals["capex"]
            - totals["depreciation"]
            + totals["change_in_working_capital"]
        )
        assert debt_ratio == pytest.approx(0.1596, abs=PCT)
        out = fcfe(
            d["net_income"],
            d["capex"],
            d["depreciation"],
            d["change_in_working_capital"],
            debt_ratio=debt_ratio,
        )
        assert_allclose(
            out, [-582, -508, -104, 2072, 2010, 3603, 5400, 3532, 3139, 1200], atol=0.5
        )
        assert out.sum() == pytest.approx(19763.0, abs=0.5)

    @pytest.mark.book
    def test_nestle_current_fcfe(self):
        # Illustration 14.4, p. 512 (Russian ed.).
        assert fcfe(5763.0, 5058.0, 3330.0, 368.0, 272.0) == pytest.approx(3939.0)
        rate = equity_reinvestment_rate(5058.0, 3330.0, 368.0, 272.0, 5763.0)
        assert rate == pytest.approx(0.3165, abs=PCT)
        roe = 5763.0 / 25078.0
        assert roe == pytest.approx(0.2298, abs=PCT)
        assert fundamental_growth_net_income(0.3165, 0.2298) == pytest.approx(
            0.0727, abs=PCT
        )

    @given(
        st.floats(-100.0, 1000.0),
        st.floats(0.0, 500.0),
        st.floats(0.0, 500.0),
        st.floats(-100.0, 100.0),
        st.floats(0.0, 1.0),
    )
    def test_debt_ratio_form_is_full_form_with_proportional_borrowing(
        self, ni, capex, dep, dwc, ratio
    ):
        borrowing = ratio * (capex - dep + dwc)
        assert fcfe(ni, capex, dep, dwc, debt_ratio=ratio) == pytest.approx(
            fcfe(ni, capex, dep, dwc, borrowing), abs=1e-9
        )

    def test_preferred_dividends(self):
        assert fcfe(100.0, 50.0, 20.0, 10.0, 0.0, preferred_dividends=5.0) == (
            pytest.approx(55.0)
        )
        assert fcfe(
            100.0, 50.0, 20.0, 10.0, debt_ratio=0.5, preferred_dividends=5.0
        ) == pytest.approx(75.0)

    def test_broadcasting(self):
        out = fcfe(np.array([[100.0], [200.0]]), 50.0, 20.0, 0.0, np.array([0.0, 10.0]))
        assert_allclose(out, [[70.0, 80.0], [170.0, 180.0]])
        assert type(fcfe(1.0, 0.0, 0.0, 0.0, 0.0)) is float

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="exactly one"):
            fcfe(1.0, 0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="exactly one"):
            fcfe(1.0, 0.0, 0.0, 0.0, 0.0, debt_ratio=0.2)

    def test_policies(self):
        with pytest.raises(ValueError, match="debt_ratio"):
            fcfe(1.0, 0.0, 0.0, 0.0, debt_ratio=1.5)
        with iv.config_context(invalid="nan"):
            out = fcfe(1.0, 0.0, 0.0, 0.0, debt_ratio=np.array([0.5, -0.1]))
        assert out[0] == pytest.approx(1.0) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            fcfe(1.0, 0.0, 0.0, 0.0, debt_ratio=2.0)


class TestNoncashRoeAndPayouts:
    @pytest.mark.book
    def test_coca_cola_noncash_roe(self):
        # Illustration 14.6, p. 524 (Russian ed.).
        assert noncash_roe(11809.0, 105.0, 25346.0, 7021.0) == pytest.approx(
            0.6387, abs=PCT
        )
        # Equity reinvestment rate of 2010: 957 / 11,704 = 8.18 %; the book
        # prints 8.19 % (unrounded interest income), hence rel=5e-3.
        rate = equity_reinvestment_rate(2215.0, 1443.0, 335.0, 150.0, 11809.0 - 105.0)
        assert rate == pytest.approx(0.0819, rel=5e-3)

    def test_noncash_roe_kinds_and_policy(self):
        s = pd.Series([100.0, 200.0], index=["a", "b"])
        assert list(noncash_roe(s, 5.0, 1000.0, 200.0).index) == ["a", "b"]
        grid = noncash_roe(
            np.array([[100.0], [200.0]]), 0.0, 1000.0, np.array([0.0, 500.0])
        )
        assert_allclose(grid, [[0.1, 0.2], [0.2, 0.4]])
        with pytest.raises(ValueError, match="book_equity"):
            noncash_roe(10.0, 0.0, 100.0, 100.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(noncash_roe(10.0, 0.0, 100.0, 150.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            noncash_roe(10.0, 0.0, 100.0, 100.0)

    def test_cash_to_fcfe_ratio(self):
        # Ch. 14, p. 499 (Russian ed.): cash returned over FCFE.
        assert cash_to_fcfe_ratio(40.0, 20.0, 100.0) == pytest.approx(0.6)
        years = pd.Series([50.0, 150.0], index=[2009, 2010])
        out = cash_to_fcfe_ratio(years, 0.0, 100.0)
        assert list(out.index) == [2009, 2010]
        pooled = cash_to_fcfe_ratio(years, 0.0, [100.0, 100.0], aggregate=True)
        assert pooled == pytest.approx(1.0)
        grid = cash_to_fcfe_ratio(
            np.array([[10.0], [20.0]]), 0.0, np.array([10.0, 20.0])
        )
        assert_allclose(grid, [[1.0, 0.5], [2.0, 1.0]])
        with pytest.raises(ValueError, match="fcfe"):
            cash_to_fcfe_ratio(1.0, 0.0, -1.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(cash_to_fcfe_ratio(1.0, 0.0, 0.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            cash_to_fcfe_ratio(1.0, 0.0, 0.0)


class TestStable:
    @pytest.mark.book
    def test_volkswagen(self):
        # Illustration 14.2, pp. 507-508 (Russian ed.).
        rate = stable_reinvestment_rate(0.03, 0.10)
        assert rate == pytest.approx(0.30)
        # The text computes the 2010 rate as (11,462 - 10,089 + 423) / 5,279
        # = 20.41 %, but that expression is 34.02 %; the printed 20.41 % is
        # 60 % of it, i.e. 40 % of the reinvestment financed with debt (a
        # step the text omits).
        reinvestment = 11462.0 - 10089.0 + 423.0
        gross = equity_reinvestment_rate(11462.0, 10089.0, 423.0, 0.0, 5279.0)
        assert gross == pytest.approx(0.3402, abs=PCT)
        current = equity_reinvestment_rate(
            11462.0, 10089.0, 423.0, 0.40 * reinvestment, 5279.0
        )
        assert current == pytest.approx(0.2041, abs=PCT)
        assert fundamental_growth_net_income(current, 0.10) == pytest.approx(
            0.0204, abs=PCT
        )
        ke = capm_cost_of_equity(0.032, 1.20, 0.05)
        assert ke == pytest.approx(0.092)
        value = fcfe_stable(5279.0 * 1.03 * (1 - rate), ke, 0.03)
        # 5,279 x 1.03 x 0.70 / 0.062 = 61,389.7; the book prints 61,392 (its
        # net income is unrounded), hence rel=5e-3.
        assert value == pytest.approx(61392.0, rel=5e-3)
        assert value + 18670.0 == pytest.approx(80062.0, rel=5e-3)
        # A two-stage model with no high-growth years is the stable model.
        res = fcfe_two_stage(
            5279.0,
            0.03,
            0,
            ke,
            0.03,
            equity_reinvestment_rate=0.3,
            stable_roe=0.10,
            cash=18670.0,
        )
        assert res.value == pytest.approx(value)
        assert res.equity_value == pytest.approx(value + 18670.0)

    @pytest.mark.book
    def test_reinvestment_of_a_stable_firm(self):
        # P. 507 (Russian ed.): 4 % growth and a 12 % ROE: reinvest a third,
        # pay out two thirds.
        assert 1 - stable_reinvestment_rate(0.04, 0.12) == pytest.approx(2 / 3)

    @given(st.floats(0.1, 100.0), st.floats(0.05, 0.15), st.floats(-0.02, 0.04))
    def test_equals_gordon_when_fcfe_is_paid_out(self, cash_flow, ke, g):
        assert fcfe_stable(cash_flow, ke, g) == pytest.approx(
            ddm_gordon(cash_flow, ke, g)
        )

    def test_kinds_and_policies(self):
        growth = pd.Series([0.02, 0.03], index=["low", "high"])
        assert list(fcfe_stable(10.0, 0.09, growth).index) == ["low", "high"]
        grid = fcfe_stable(10.0, np.array([[0.08], [0.10]]), np.array([0.02, 0.04]))
        assert grid.shape == (2, 2)
        with pytest.raises(ValueError, match="greater than stable_growth"):
            fcfe_stable(1.0, 0.05, 0.05)
        with iv.config_context(invalid="nan"):
            assert np.isnan(fcfe_stable(1.0, 0.05, 0.06))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            fcfe_stable(1.0, 0.05, 0.06)


class TestTwoStage:
    @pytest.mark.book
    def test_capex_and_depreciation_in_the_terminal_year(self):
        # Illustration 14.3, pp. 510-511 (Russian ed.): EPS $2.50, capex $2.00,
        # depreciation $1.00, all growing 20 % for five years, then 5 %. The
        # book gives no cost of equity; it does not affect the cash flows.
        common = {"base_capex": 2.00, "base_depreciation": 1.00}
        naive = fcfe_two_stage(
            2.50, 0.20, 5, 0.10, 0.05, stable_equity_reinvestment_rate=0.40, **common
        )
        year5 = naive.projection.iloc[-1]
        assert year5["net_income"] == pytest.approx(6.22, abs=0.005)
        assert year5["capex"] == pytest.approx(4.98, abs=0.005)
        assert year5["depreciation"] == pytest.approx(2.49, abs=0.005)
        assert year5["fcfe"] == pytest.approx(3.73, abs=0.005)
        # Carrying the high-growth imbalance into stable growth (reinvestment
        # 40 % of earnings): FCFE of year 6 = 3.73 x 1.05.
        assert naive.terminal_fcfe == pytest.approx(3.92, abs=0.005)
        # Fix 1: capital expenditure at 150 % of depreciation (industry).
        fix1 = fcfe_two_stage(
            2.50, 0.20, 5, 0.10, 0.05, stable_capex_to_depreciation=1.5, **common
        )
        assert fix1.terminal_fcfe == pytest.approx(5.23, abs=0.005)
        # Fix 2: equity reinvestment = g / ROE = 5 % / 15 %.
        fix2 = fcfe_two_stage(2.50, 0.20, 5, 0.10, 0.05, stable_roe=0.15, **common)
        assert fix2.terminal_fcfe == pytest.approx(4.35, abs=0.005)
        assert fix2.stable_equity_reinvestment_rate == pytest.approx(1 / 3)

    @pytest.mark.book
    def test_nestle(self):
        # Illustration 14.4, pp. 511-513 (Russian ed.), per share in Swiss
        # francs. The book's growth rate is 7.27 % rounded from about 7.274 %,
        # so its yearly figures drift up to 0.04 % above ours by year 10:
        # rel=5e-3 for the table, the value itself matches to the centime.
        ke = capm_cost_of_equity(0.04, 0.85, 0.0526)
        assert ke == pytest.approx(0.0847, abs=PCT)
        res = fcfe_two_stage(
            148.33,
            0.0727,
            10,
            0.0847,
            0.04,
            base_capex=130.18,
            base_depreciation=85.71,
            base_working_capital=149.74,
            debt_ratio=0.3392,
            stable_roe=0.15,
        )
        assert isinstance(res, FCFEResult) and isinstance(res, DCFResult)
        t = res.projection
        assert_allclose(
            t["net_income"],
            [
                159.12,
                170.69,
                183.10,
                196.42,
                210.71,
                226.03,
                242.47,
                260.11,
                279.03,
                299.32,
            ],
            rtol=5e-3,
        )
        assert_allclose(
            t["capex"] - t["depreciation"],
            [47.71, 51.18, 54.90, 58.90, 63.18, 67.77, 72.70, 77.99, 83.67, 89.75],
            rtol=5e-3,
        )
        assert_allclose(
            t["change_in_working_capital"],
            [10.89, 11.68, 12.53, 13.44, 14.42, 15.47, 16.60, 17.80, 19.10, 20.49],
            rtol=5e-3,
        )
        assert_allclose(
            t["equity_reinvestment"],
            [38.72, 41.54, 44.56, 47.80, 51.28, 55.01, 59.01, 63.30, 67.91, 72.85],
            rtol=5e-3,
        )
        assert_allclose(
            t["fcfe"],
            [
                120.39,
                129.15,
                138.54,
                148.62,
                159.43,
                171.02,
                183.46,
                196.81,
                211.12,
                226.48,
            ],
            rtol=5e-3,
        )
        assert_allclose(
            t["present_value"],
            [
                110.99,
                109.76,
                108.55,
                107.35,
                106.17,
                105.00,
                103.84,
                102.69,
                101.56,
                100.44,
            ],
            rtol=5e-3,
        )
        assert res.pv_cash_flows == pytest.approx(1056.34, rel=5e-3)
        assert res.stable_equity_reinvestment_rate == pytest.approx(0.2667, abs=PCT)
        assert res.terminal_fcfe == pytest.approx(228.28, rel=5e-3)
        assert res.terminal_value == pytest.approx(5105.88, rel=5e-3)
        assert res.value == pytest.approx(3320.65, abs=0.005)
        # Box "Reinvestment assumptions", p. 514: no reinvestment in stable
        # growth overstates the terminal value (6,962.57) and the value
        # (Sfr 4,144). The book calls the overstatement "about 22 %";
        # 4,144 / 3,320.65 - 1 is 24.8 %.
        lazy = fcfe_two_stage(
            148.33,
            0.0727,
            10,
            0.0847,
            0.04,
            base_capex=130.18,
            base_depreciation=85.71,
            base_working_capital=149.74,
            debt_ratio=0.3392,
            stable_equity_reinvestment_rate=0.0,
        )
        assert lazy.terminal_value == pytest.approx(6962.57, rel=5e-3)
        assert lazy.value == pytest.approx(4144.0, abs=0.5)
        assert lazy.value / res.value - 1 == pytest.approx(0.25, abs=0.01)

    @given(
        st.floats(0.5, 10.0),
        st.floats(0.0, 0.25),
        st.integers(0, 10),
        st.floats(0.06, 0.15),
        st.floats(0.0, 0.04),
        st.floats(0.1, 0.9),
        st.floats(0.3, 1.0),
    )
    def test_equals_ddm_when_fcfe_equals_dividends(
        self, eps, g, n, ke, gn, pay, pay_st
    ):
        fcfe_value = fcfe_two_stage(
            eps,
            g,
            n,
            ke,
            gn,
            equity_reinvestment_rate=1 - pay,
            stable_equity_reinvestment_rate=1 - pay_st,
        ).value
        ddm_value = ddm_two_stage(
            eps, g, n, ke, gn, payout_ratio=pay, stable_payout_ratio=pay_st
        ).value
        assert fcfe_value == pytest.approx(ddm_value, rel=1e-12)

    def test_projection_columns(self):
        res = fcfe_two_stage(
            100.0, 0.1, 2, 0.1, 0.03, equity_reinvestment_rate=0.4, stable_roe=0.12
        )
        assert list(res.projection.columns[:5]) == [
            "growth",
            "net_income",
            "equity_reinvestment_rate",
            "equity_reinvestment",
            "fcfe",
        ]
        assert_allclose(res.projection["fcfe"], [66.0, 72.6])

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="equity_reinvestment_rate"):
            fcfe_two_stage(1.0, 0.1, 5, 0.1, 0.03, stable_roe=0.1)
        with pytest.raises(ValueError, match="equity_reinvestment_rate"):
            fcfe_two_stage(
                1.0,
                0.1,
                5,
                0.1,
                0.03,
                equity_reinvestment_rate=0.3,
                base_capex=1.0,
                base_depreciation=0.5,
                stable_roe=0.1,
            )
        with pytest.raises(ValueError, match="base_depreciation"):
            fcfe_two_stage(1.0, 0.1, 5, 0.1, 0.03, base_capex=1.0, stable_roe=0.1)
        with pytest.raises(ValueError, match="exactly one"):
            fcfe_two_stage(1.0, 0.1, 5, 0.1, 0.03, equity_reinvestment_rate=0.3)
        with pytest.raises(ValueError, match="stable_capex_to_depreciation"):
            fcfe_two_stage(
                1.0,
                0.1,
                5,
                0.1,
                0.03,
                equity_reinvestment_rate=0.3,
                stable_capex_to_depreciation=1.5,
            )
        with pytest.raises(ValueError, match="debt_ratio"):
            fcfe_two_stage(
                1.0,
                0.1,
                5,
                0.1,
                0.03,
                equity_reinvestment_rate=0.3,
                debt_ratio=0.3,
                stable_roe=0.1,
            )

    def test_policies(self):
        kwargs = {
            "equity_reinvestment_rate": 0.3,
            "stable_equity_reinvestment_rate": 0.3,
        }
        with pytest.raises(ValueError, match="stable_cost_of_equity"):
            fcfe_two_stage(1.0, 0.1, 5, 0.05, 0.06, **kwargs)
        with iv.config_context(invalid="nan"):
            res = fcfe_two_stage(1.0, 0.1, 5, 0.05, 0.06, **kwargs)
        assert np.isnan(res.value) and np.isnan(res.equity_value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = fcfe_two_stage(1.0, 0.1, 5, 0.05, 0.06, **kwargs)
        assert np.isnan(res.terminal_value)


class TestThreeStage:
    @pytest.mark.book
    def test_tsingtao(self):
        # Illustration 14.5, pp. 517-519 (Russian ed.), millions of yuan.
        # Normalised equity reinvestment of 2000: (335 - 204 + 52.3) x
        # (1 - 0.4094) / 72.36 = 149.6 %; the book prints 149.94 % and then
        # uses 149.97 %, which we feed as given.
        rate_2000 = equity_reinvestment_rate(335.0, 204.0, 52.3, 183.3 * 0.4094, 72.36)
        assert rate_2000 == pytest.approx(1.496, abs=0.0005)
        # Expected growth with ROE rising from 2.80 % to 12 % over five years.
        # Chapter 11's formula gives 51.78 %; the book's 44.91 % comes from
        # dropping the "1 +" inside the efficiency term, i.e.
        # [(ROE_5 - ROE_0) / ROE_0]^(1/5) - 1, with ROE_0 = 72.36 / 2588.
        correct = fundamental_growth_net_income(1.4997, 0.12, base_roe=0.028, n_years=5)
        assert correct == pytest.approx(0.5178, abs=PCT)
        roe_0 = 72.36 / 2588.0
        book = 1.5 * 0.12 + ((0.12 - roe_0) / roe_0) ** (1 / 5) - 1
        assert book == pytest.approx(0.4491, abs=PCT)
        ke = capm_cost_of_equity(0.10, 0.75, 0.0628)
        stable_ke = capm_cost_of_equity(0.10, 0.80, 0.0495)
        assert (ke, stable_ke) == (
            pytest.approx(0.1471, abs=PCT),
            pytest.approx(0.1396, abs=PCT),
        )
        res = fcfe_three_stage(
            72.36,
            0.4491,
            5,
            5,
            0.1471,
            0.10,
            equity_reinvestment_rate=1.4997,
            stable_roe=0.20,
            stable_cost_of_equity=0.1396,
        )
        t = res.projection
        # Book figures are rounded (growth 30.94 % for 30.946 %, net income
        # from an unrounded base): rel=5e-3.
        assert_allclose(
            t["growth"],
            [0.4491] * 5 + [0.3793, 0.3094, 0.2396, 0.1698, 0.10],
            rtol=5e-3,
        )
        assert_allclose(
            t["equity_reinvestment_rate"],
            [1.4997] * 5 + [1.2998, 1.0998, 0.8999, 0.6999, 0.50],
            atol=PCT,
        )
        assert_allclose(
            t["net_income"],
            [
                104.85,
                151.93,
                220.16,
                319.03,
                462.29,
                637.61,
                834.92,
                1034.98,
                1210.74,
                1331.81,
            ],
            rtol=5e-3,
        )
        # The book prints the FCFE of year 7 without its minus sign (+83.35);
        # its present value, -32.02, is negative.
        assert_allclose(
            t["fcfe"],
            [
                -52.40,
                -75.92,
                -110.02,
                -159.43,
                -231.02,
                -191.14,
                -83.35,
                103.61,
                363.29,
                665.91,
            ],
            rtol=5e-3,
        )
        assert_allclose(
            t["discount_rate"],
            [0.1471] * 5 + [0.1456, 0.1441, 0.1426, 0.1411, 0.1396],
            atol=PCT,
        )
        assert_allclose(
            t["present_value"],
            [
                -45.68,
                -57.70,
                -72.89,
                -92.08,
                -116.32,
                -84.01,
                -32.02,
                34.83,
                107.04,
                172.16,
            ],
            rtol=5e-3,
        )
        assert res.pv_cash_flows == pytest.approx(-186.65, rel=5e-3)
        assert res.terminal_fcfe == pytest.approx(732.50, rel=5e-3)
        assert res.terminal_value == pytest.approx(18497.0, rel=5e-3)
        assert res.value == pytest.approx(4596.0, rel=5e-3)
        assert res.value / 653.15 == pytest.approx(7.04, abs=0.005)

    @pytest.mark.book
    def test_coca_cola(self):
        # Illustration 14.6, pp. 524-526 (Russian ed.), $ millions.
        res = fcfe_three_stage(
            11809.0 - 105.32,
            0.30 * 0.25,
            5,
            5,
            0.0845,
            0.03,
            equity_reinvestment_rate=0.25,
            stable_roe=0.15,
            stable_cost_of_equity=0.09,
            cash=8517.0,
        )
        t = res.projection
        # Net income printed to the cent; the book's spreadsheet carries more
        # digits of the base (differences of one cent): rel=5e-3.
        assert_allclose(
            t["net_income"],
            [
                12581.46,
                13525.07,
                14539.45,
                15629.91,
                16802.15,
                17911.10,
                18932.03,
                19840.77,
                20614.56,
                21232.99,
            ],
            rtol=5e-3,
        )
        assert_allclose(
            t["fcfe"],
            [
                9436.10,
                10143.80,
                10904.59,
                11722.43,
                12601.62,
                13612.43,
                14577.66,
                15475.80,
                16285.50,
                16986.39,
            ],
            rtol=5e-3,
        )
        assert_allclose(
            t["present_value"],
            [
                8700.87,
                8624.65,
                8549.10,
                8474.22,
                8399.98,
                8358.30,
                8236.84,
                8038.53,
                7768.49,
                7433.79,
            ],
            atol=0.01,
        )
        # The book prints the sum of present values as $82,285 m; its table
        # sums to $82,585 m, which its total of $218,715 m requires.
        assert res.pv_cash_flows == pytest.approx(82585.0, abs=0.5)
        assert res.terminal_value == pytest.approx(291600.0, abs=0.5)
        assert res.equity_value == pytest.approx(218715.0, abs=0.5)
        assert res.cash == pytest.approx(8517.0)
        assert res.equity_value / 2289.254 == pytest.approx(95.54, abs=0.005)

    @given(
        st.floats(1.0, 100.0),
        st.floats(0.0, 0.3),
        st.integers(1, 6),
        st.integers(1, 6),
        st.floats(0.08, 0.14),
        st.floats(0.0, 0.03),
    )
    def test_equals_ddm_when_fcfe_equals_dividends(self, eps, g, n1, n2, ke, gn):
        fcfe_value = fcfe_three_stage(
            eps,
            g,
            n1,
            n2,
            ke,
            gn,
            equity_reinvestment_rate=0.6,
            stable_equity_reinvestment_rate=0.3,
            stable_cost_of_equity=0.09,
        ).value
        ddm_value = ddm_three_stage(
            eps,
            g,
            n1,
            n2,
            ke,
            gn,
            payout_ratio=0.4,
            stable_payout_ratio=0.7,
            stable_cost_of_equity=0.09,
        ).value
        assert fcfe_value == pytest.approx(ddm_value, rel=1e-12)


class TestNStage:
    def test_series_index_and_negative_cash_flows(self):
        growth = pd.Series([0.5, 0.3, 0.1], index=[2026, 2027, 2028])
        res = fcfe_n_stage(
            10.0,
            growth,
            [1.5, 1.0, 0.4],
            0.12,
            0.03,
            stable_equity_reinvestment_rate=0.2,
        )
        assert list(res.projection.index) == [2026, 2027, 2028]
        ni = 10.0 * np.cumprod([1.5, 1.3, 1.1])
        assert_allclose(res.projection["fcfe"], ni * np.array([-0.5, 0.0, 0.6]))
        assert res.terminal_fcfe == pytest.approx(ni[-1] * 1.03 * 0.8)

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="equity_reinvestment_rate"):
            fcfe_n_stage(1.0, [0.1, 0.1], [0.5], 0.1, 0.03, stable_roe=0.1)


def test_n_stage_inputs_matched_by_year_label():
    growth = pd.Series([0.5, 0.3, 0.1], index=[2026, 2027, 2028])
    rr = pd.Series([0.4, 1.5, 1.0], index=[2028, 2026, 2027])
    ke = pd.Series([0.12, 0.12, 0.11], index=[2028, 2027, 2026])
    by_label = fcfe_n_stage(
        10.0, growth, rr, ke, 0.03, stable_equity_reinvestment_rate=0.2
    )
    by_position = fcfe_n_stage(
        10.0,
        [0.5, 0.3, 0.1],
        [1.5, 1.0, 0.4],
        [0.11, 0.12, 0.12],
        0.03,
        stable_equity_reinvestment_rate=0.2,
    )
    assert by_label.value == pytest.approx(by_position.value)
