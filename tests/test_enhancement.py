from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import enhancement as en
from investval import tvm
from investval.cost_of_capital import capm_cost_of_equity, lever_beta, wacc
from investval.dcf import discount_cash_flows, fcff_two_stage
from investval.exceptions import InvalidInputWarning

# ---------------------------------------------------------------------------
# Economic value added (ch. 32)
# ---------------------------------------------------------------------------


class TestEVA:
    @pytest.mark.book
    def test_definition_illustration_32_1(self):
        # Illustration 32.1, p. 1193 (Russian ed.): (0.15 - 0.10) x 100 = $5 million.
        assert en.eva(0.15, 0.10, 100.0) == pytest.approx(5.0)
        assert type(en.eva(0.15, 0.10, 100.0)) is float

    @given(
        st.floats(-0.5, 0.8), st.floats(0.0, 0.3), st.floats(0.0, 1e6, allow_nan=False)
    )
    def test_spread_form_equals_income_form(self, roc, k, capital):
        # EVA = (ROC - k) C = EBIT(1 - t) - k C (p. 1188).
        assert en.eva(roc, k, capital) == pytest.approx(
            roc * capital - k * capital, abs=1e-6
        )

    def test_series_keeps_index(self):
        roc = pd.Series([0.15, 0.08], index=["A", "B"])
        out = en.eva(roc, 0.10, pd.Series({"B": 50.0, "A": 100.0}))
        assert list(out.index) == ["A", "B"]
        assert out["A"] == pytest.approx(5.0)
        assert out["B"] == pytest.approx(-1.0)

    def test_broadcasting(self):
        out = en.eva(np.array([[0.10], [0.20]]), np.array([0.08, 0.09, 0.10]), 100.0)
        assert out.shape == (2, 3)
        assert_allclose(out[1], [12.0, 11.0, 10.0])

    def test_equity_eva(self):
        # Equity EVA = (ROE - k_e) x equity = net income - k_e x equity (p. 1206).
        assert en.equity_eva(0.12, 0.10, 1000.0) == pytest.approx(20.0)
        out = en.equity_eva(pd.Series([0.12, 0.08], index=["x", "y"]), 0.10, 100.0)
        assert list(out.index) == ["x", "y"]
        assert out["y"] == pytest.approx(-2.0)

    @pytest.mark.book
    def test_market_value_added_illustration_32_1(self):
        # Illustration 32.1, p. 1193: MVA = 170.85 - 100 = $70.85 million.
        assert en.market_value_added(170.85, 100.0) == pytest.approx(70.85, abs=0.005)
        out = en.market_value_added(np.array([170.85, 90.0]), 100.0)
        assert_allclose(out, [70.85, -10.0])


class TestFirmValueFromEVA:
    @pytest.mark.book
    def test_illustration_32_1(self):
        # Illustration 32.1, p. 1192-1193: $100 million in assets in place earning
        # 15 %, five $10 million investments at the start of years 1-5 earning
        # 15 %, cost of capital 10 %. Firm value $170.85 million.
        res = en.firm_value_from_eva(
            100.0, 0.15, 0.10, new_investments=[10.0] * 5, new_investment_roc=0.15
        )
        assert res.value == pytest.approx(170.85, abs=0.005)
        assert res.invested_capital == pytest.approx(100.0)
        assert res.pv_eva_assets_in_place == pytest.approx(50.0, abs=0.005)
        assert res.pv_eva_future_projects == pytest.approx(20.85, abs=0.005)
        assert res.value_of_assets_in_place == pytest.approx(150.0, abs=0.005)
        assert res.market_value_added == pytest.approx(70.85, abs=0.005)
        assert_allclose(
            res.projects["present_value"].round(2), [5.0, 4.55, 4.13, 3.76, 3.42]
        )
        # Annual EVA behind figure 32.1 (original firm): 5.5, 6.0, ..., 7.5.
        assert_allclose(res.annual_eva.to_numpy(), [5.5, 6.0, 6.5, 7.0, 7.5])

    @pytest.mark.book
    def test_table_32_1_smaller_capital(self):
        # Table 32.1, p. 1199: capital measured at $50 million (ROC 30 %): the value
        # is unchanged, only shifted into EVA.
        res = en.firm_value_from_eva(
            50.0, 0.30, 0.10, new_investments=[10.0] * 5, new_investment_roc=0.15
        )
        assert res.pv_eva_assets_in_place == pytest.approx(100.0, abs=0.005)
        assert res.value == pytest.approx(170.85, abs=0.005)

    @pytest.mark.book
    def test_table_32_2_leasing_lowers_value_raises_eva(self):
        # Table 32.2, p. 1200: capital $90 million earning $14.8 million (ROC printed
        # as 16.44 %): value falls by $2 million while EVA rises by $8 million.
        res = en.firm_value_from_eva(
            90.0, 14.8 / 90.0, 0.10, new_investments=[10.0] * 5, new_investment_roc=0.15
        )
        assert res.pv_eva_assets_in_place == pytest.approx(58.0, abs=0.005)
        assert res.value == pytest.approx(168.85, abs=0.005)

    @pytest.mark.book
    def test_table_32_3_growth_trade_off(self):
        # Table 32.3, p. 1202: ROC on assets in place 16 %, on new investments 12 %.
        res = en.firm_value_from_eva(
            100.0, 0.16, 0.10, new_investments=[10.0] * 5, new_investment_roc=0.12
        )
        assert res.pv_eva_assets_in_place == pytest.approx(60.0, abs=0.005)
        assert_allclose(
            res.projects["present_value"].round(2), [2.0, 1.82, 1.65, 1.50, 1.37]
        )
        assert res.value == pytest.approx(168.34, abs=0.005)
        # Figure 32.1: the trade-off has a higher EVA in each of the first three
        # years and a lower one afterwards.
        base = en.firm_value_from_eva(
            100.0, 0.15, 0.10, new_investments=[10.0] * 5, new_investment_roc=0.15
        )
        higher = res.annual_eva.to_numpy() > base.annual_eva.to_numpy()
        assert higher.tolist() == [True, True, True, False, False]

    @pytest.mark.book
    def test_table_32_4_risk_shifting(self):
        # Table 32.4, p. 1204: ROC 16.25 % everywhere, cost of capital 11 %. The
        # year-2 line prints "(0.1625 - 0.10)"; its value 4.30 uses 0.11.
        res = en.firm_value_from_eva(
            100.0, 0.1625, 0.11, new_investments=[10.0] * 5, new_investment_roc=0.1625
        )
        assert res.pv_eva_assets_in_place == pytest.approx(47.73, abs=0.005)
        assert_allclose(
            res.projects["present_value"].round(2), [4.77, 4.30, 3.87, 3.49, 3.14]
        )
        assert res.value == pytest.approx(167.31, abs=0.005)
        # Figure 32.2: annual EVA higher in every year than the original firm's.
        base = en.firm_value_from_eva(
            100.0, 0.15, 0.10, new_investments=[10.0] * 5, new_investment_roc=0.15
        )
        assert np.all(res.annual_eva.to_numpy() > base.annual_eva.to_numpy())

    def test_no_new_investments(self):
        res = en.firm_value_from_eva(100.0, 0.12, 0.10)
        assert res.value == pytest.approx(120.0)
        assert res.pv_eva_future_projects == 0.0
        assert len(res.projects) == 0

    def test_per_year_new_investment_roc(self):
        res = en.firm_value_from_eva(
            100.0,
            0.10,
            0.10,
            new_investments=[10.0, 20.0],
            new_investment_roc=[0.2, 0.1],
        )
        assert res.value == pytest.approx(110.0)
        assert res.pv_eva_future_projects == pytest.approx(10.0)

    def test_series_of_investments_labels_projects(self):
        inv = pd.Series([10.0, 10.0], index=[2026, 2027])
        res = en.firm_value_from_eva(
            100.0, 0.15, 0.10, new_investments=inv, new_investment_roc=0.15
        )
        assert list(res.projects.index) == [2026, 2027]

    @given(
        st.floats(1.0, 1e4),
        st.floats(0.02, 0.3),
        st.lists(st.floats(0.0, 100.0), min_size=0, max_size=6),
    )
    def test_returns_equal_to_cost_of_capital_add_nothing(self, capital, k, inv):
        res = en.firm_value_from_eva(
            capital, k, k, new_investments=inv or None, new_investment_roc=k
        )
        assert res.value == pytest.approx(capital, rel=1e-12)
        assert res.market_value_added == pytest.approx(0.0, abs=1e-9 * capital)

    @given(
        st.floats(1.0, 1e3),
        st.floats(0.0, 0.4),
        st.floats(0.04, 0.2),
        st.lists(st.floats(0.0, 50.0), min_size=1, max_size=5),
        st.floats(0.0, 0.4),
        st.floats(0.05, 0.4),
    )
    @settings(max_examples=50)
    def test_matches_growth_eva_valuation(self, capital, roc, k, inv, new_roc, roc_st):
        # Perpetual-life projects: the decomposition of illustration 32.1 equals the
        # year-by-year EVA valuation of the same firm (investments of year t made
        # at the start of year t, the first one at time 0), whatever the stable ROC
        # when nothing grows after the forecast.
        res = en.firm_value_from_eva(
            capital, roc, k, new_investments=inv, new_investment_roc=new_roc
        )
        n = len(inv)
        cum = np.cumsum(inv)
        nopat = roc * capital + new_roc * cum
        reinvestment = np.r_[inv[1:], 0.0]
        growth = en.eva_valuation(
            capital + inv[0],
            nopat,
            reinvestment,
            k,
            stable_growth=0.0,
            stable_roc=roc_st,
        )
        assert n == len(nopat)
        assert res.value == pytest.approx(growth.value - inv[0], rel=1e-9, abs=1e-9)

    def test_requires_roc_of_new_investments(self):
        with pytest.raises(ValueError, match="new_investment_roc"):
            en.firm_value_from_eva(100.0, 0.15, 0.10, new_investments=[10.0])

    def test_roc_length_mismatch(self):
        with pytest.raises(ValueError, match="length"):
            en.firm_value_from_eva(
                100.0, 0.15, 0.10, new_investments=[10.0], new_investment_roc=[0.1, 0.2]
            )

    def test_scalar_inputs_required(self):
        with pytest.raises(TypeError):
            en.firm_value_from_eva(np.array([100.0, 50.0]), 0.15, 0.10)

    def test_nonpositive_cost_of_capital(self):
        with pytest.raises(ValueError, match="cost_of_capital"):
            en.firm_value_from_eva(100.0, 0.15, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(en.firm_value_from_eva(100.0, 0.15, 0.0).value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(en.firm_value_from_eva(100.0, 0.15, -0.1).value)


class TestEVAValuation:
    @staticmethod
    def _lululemon_projection():
        # Illustration 32.2, p. 1194-1195: EBIT(1 - t) of $106,756 thousand growing
        # 17.5 % (reinvestment rate 50 %, ROC 35 %) for five years, then a linear
        # move to 3 % growth and a 30 % reinvestment rate (stable ROC 10 %). The
        # cost of capital path is the printed one.
        rates = [0.105] * 5 + [0.0998, 0.0945, 0.0891, 0.0836, 0.078]
        return en.firm_value_from_drivers(
            106_756.0,
            0.0,
            0.50,
            0.35,
            5,
            rates,
            stable_growth=0.03,
            stable_roc=0.10,
            n_transition_years=5,
        )

    @pytest.mark.book
    def test_lululemon_dcf(self):
        # Illustration 32.2, p. 1195. The book's spreadsheet uses unrounded costs of
        # capital in the transition (9.9792 %, 9.4488 %, ... printed as 9.98 %,
        # 9.45 %, ...), hence rel=1e-4 rather than half a thousand.
        res = self._lululemon_projection()
        assert res.high_growth == pytest.approx(0.175)
        proj = res.projection
        assert_allclose(
            proj["ebit_after_tax"],
            [
                125438,
                147389,
                173183,
                203490,
                239100,
                274009,
                306068,
                333002,
                352649,
                363228,
            ],
            rtol=1e-5,
        )
        assert_allclose(
            proj["fcff"],
            [
                62719,
                73695,
                86591,
                101745,
                119550,
                147965,
                177519,
                206461,
                232748,
                254260,
            ],
            rtol=1e-5,
        )
        assert res.pv_cash_flows == pytest.approx(789_123.02, rel=1e-4)
        assert res.terminal_value == pytest.approx(5_455_994, rel=1e-4)
        assert res.value == pytest.approx(2_951_809, rel=1e-4)

    @pytest.mark.book
    def test_lululemon_eva_equals_dcf(self):
        # Illustration 32.2, p. 1196-1197: capital of $358,394 thousand at the start
        # of year 1 (the text misprints it as 353,394). Same rel=1e-4 as above.
        drv = self._lululemon_projection()
        proj = drv.projection
        res = en.eva_valuation(
            358_394.0,
            proj["ebit_after_tax"],
            proj["reinvestment"],
            proj["discount_rate"],
            stable_growth=0.03,
            stable_roc=0.10,
        )
        table = res.projection
        assert_allclose(
            table["invested_capital"].iloc[[0, 1, 5, 9]],
            [358394, 421113, 802694, 1303728],
            rtol=1e-5,
        )
        assert_allclose(
            table["roc"].iloc[5:], [0.3414, 0.3296, 0.3150, 0.2979, 0.2786], atol=5e-5
        )
        assert_allclose(
            table["eva"].iloc[[0, 4, 9]], [87806, 167370, 261538], rtol=1e-4
        )
        assert res.pv_eva == pytest.approx(990_704, rel=1e-4)
        assert res.terminal_eva_value == pytest.approx(1_714_741, rel=1e-4)
        assert res.imputed_capital == pytest.approx(3_741_253, rel=1e-4)
        # Printed as "1 303 728 + 108 109 = 1 412 696": the year-10 reinvestment
        # is 108,969 (table above); the sum is right.
        assert res.ending_capital == pytest.approx(1_412_696, rel=1e-5)
        assert res.capital_adjustment == pytest.approx(2_328_557, rel=1e-4)
        assert res.pv_capital_adjustment == pytest.approx(923_010, rel=1e-4)
        assert res.pv_eva + res.pv_terminal_eva == pytest.approx(1_670_405, rel=1e-4)
        assert res.value == pytest.approx(2_951_809, rel=1e-4)
        assert res.value == pytest.approx(drv.value, rel=1e-12)
        assert res.dcf_value == pytest.approx(drv.value, rel=1e-12)

    @pytest.mark.book
    def test_illustration_32_1_as_growth_valuation(self):
        # Illustration 32.1 table, p. 1193-1194: the same firm valued year by year.
        # The $10 million invested at time 0 is part of the capital of year 1; the
        # year-5 reinvestment of $11.25 million supports 5 % growth at a 10 % ROC.
        res = en.eva_valuation(
            110.0,
            [16.5, 18.0, 19.5, 21.0, 22.5],
            [10.0, 10.0, 10.0, 10.0, 11.25],
            0.10,
            stable_growth=0.05,
            stable_roc=0.10,
        )
        assert res.value - 10.0 == pytest.approx(170.85, abs=0.005)
        assert_allclose(res.projection["eva"], [5.5, 6.0, 6.5, 7.0, 7.5])
        assert res.imputed_capital == pytest.approx(236.25)
        assert res.terminal_eva_value == pytest.approx(0.0, abs=1e-9)

    @given(
        st.integers(1, 7),
        st.data(),
        st.floats(0.0, 0.04),
        st.floats(0.05, 0.4),
        st.floats(0.01, 0.1),
    )
    @settings(max_examples=60)
    def test_eva_value_equals_dcf_value(self, n, data, g, roc_st, spread):
        # The EVA-DCF equivalence of p. 1197: with capital rolled forward by the
        # reinvestment and the terminal capital set from the stable ROC.
        nopat = data.draw(st.lists(st.floats(1.0, 100.0), min_size=n, max_size=n))
        reinv = data.draw(st.lists(st.floats(-5.0, 60.0), min_size=n, max_size=n))
        rates = data.draw(st.lists(st.floats(0.03, 0.2), min_size=n, max_size=n))
        capital = data.draw(st.floats(1.0, 500.0))
        k_st = g + spread
        res = en.eva_valuation(
            capital,
            nopat,
            reinv,
            rates,
            stable_growth=g,
            stable_roc=roc_st,
            stable_cost_of_capital=k_st,
        )
        fcff = np.asarray(nopat) - np.asarray(reinv)
        tv = nopat[-1] * (1 + g) * (1 - g / roc_st) / (k_st - g)
        dcf = discount_cash_flows(fcff, rates, terminal_value=tv).value
        assert res.value == pytest.approx(dcf, rel=1e-9, abs=1e-7)
        assert res.dcf_value == pytest.approx(dcf, rel=1e-9, abs=1e-7)

    def test_terminal_income_override(self):
        base = en.eva_valuation(
            100.0, [12.0], [5.0], 0.10, stable_growth=0.02, stable_roc=0.10
        )
        same = en.eva_valuation(
            100.0,
            [12.0],
            [5.0],
            0.10,
            stable_growth=0.02,
            stable_roc=0.10,
            terminal_ebit_after_tax=12.0 * 1.02,
        )
        assert same.value == pytest.approx(base.value)
        # A different first stable year moves the value by its terminal FCFF
        # multiple, (1 - g / ROC) / (k - g), discounted one year; EVA = DCF holds.
        other = en.eva_valuation(
            100.0,
            [12.0],
            [5.0],
            0.10,
            stable_growth=0.02,
            stable_roc=0.10,
            terminal_ebit_after_tax=13.0,
        )
        slope = (1 - 0.02 / 0.10) / (0.10 - 0.02) / 1.10
        assert other.value - base.value == pytest.approx((13.0 - 12.24) * slope)
        assert other.value == pytest.approx(other.dcf_value)

    def test_series_index_labels_projection(self):
        nopat = pd.Series([12.0, 13.0], index=[2026, 2027])
        res = en.eva_valuation(
            100.0, nopat, [5.0, 5.0], 0.10, stable_growth=0.02, stable_roc=0.1
        )
        assert list(res.projection.index) == [2026, 2027]

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="length"):
            en.eva_valuation(
                100.0, [12.0, 13.0], [5.0], 0.1, stable_growth=0.02, stable_roc=0.1
            )

    def test_stable_cost_not_above_growth(self):
        kwargs = {
            "stable_growth": 0.05,
            "stable_roc": 0.1,
            "stable_cost_of_capital": 0.05,
        }
        with pytest.raises(ValueError, match="stable_cost_of_capital"):
            en.eva_valuation(100.0, [12.0], [5.0], 0.1, **kwargs)
        with iv.config_context(invalid="nan"):
            assert np.isnan(en.eva_valuation(100.0, [12.0], [5.0], 0.1, **kwargs).value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            en.eva_valuation(100.0, [12.0], [5.0], 0.1, **kwargs)

    def test_nonpositive_stable_roc(self):
        with pytest.raises(ValueError, match="stable_roc"):
            en.eva_valuation(
                100.0, [12.0], [5.0], 0.1, stable_growth=0.02, stable_roc=0.0
            )


# ---------------------------------------------------------------------------
# Cash flow return on investment (ch. 32)
# ---------------------------------------------------------------------------


class TestCFROI:
    @pytest.mark.book
    def test_irr_definition(self):
        # p. 1208-1209: gross investment $2,431 million (the time line misprints it
        # as 2.341), gross cash flow $390 million for 10 years, salvage $607.8
        # million: CFROI = 11.71 %.
        assert en.cfroi(2431.0, 390.0, 10, 607.8) == pytest.approx(0.1171, abs=5e-5)

    @pytest.mark.book
    def test_economic_depreciation_definition(self):
        # p. 1209: economic depreciation at the real cost of capital of 8 %, then
        # CFROI = (390 - 125.86) / 2431 = 10.87 %. The book prints 125.86;
        # 1823.2 x 0.08 / (1.08^10 - 1) = 125.855, which rounds to 125.85.
        assert en.economic_depreciation(2431.0 - 607.8, 0.08, 10) == pytest.approx(
            125.85, abs=0.005
        )
        out = en.cfroi(
            2431.0,
            390.0,
            10,
            607.8,
            method="economic_depreciation",
            cost_of_capital=0.08,
        )
        assert out == pytest.approx(0.1087, abs=5e-5)

    @pytest.mark.book
    def test_methods_agree_at_the_irr(self):
        # Footnote, p. 1209: at 11.71 % economic depreciation is $105.37 million and
        # both definitions give 11.71 %. The book uses the unrounded IRR (at exactly
        # 11.71 % the depreciation is 105.36).
        rate = en.cfroi(2431.0, 390.0, 10, 607.8)
        assert en.economic_depreciation(2431.0 - 607.8, rate, 10) == pytest.approx(
            105.37, abs=0.005
        )
        alt = en.cfroi(
            2431.0,
            390.0,
            10,
            607.8,
            method="economic_depreciation",
            cost_of_capital=rate,
        )
        assert alt == pytest.approx(rate, abs=1e-12)

    @pytest.mark.book
    def test_irr_on_current_market_value(self):
        # p. 1210-1211: three years on, the asset is worth $2.5 billion with seven
        # years left: IRR = 6.80 % although CFROI is still 11.71 %.
        assert en.cfroi(2500.0, 390.0, 7, 607.8) == pytest.approx(0.0680, abs=5e-5)

    @given(
        st.floats(10.0, 1e4),
        st.floats(0.5, 2e3),
        st.integers(1, 40),
        st.floats(0.0, 2e3),
    )
    def test_irr_identity_and_method_agreement(self, gi, gcf, n, sv):
        rate = en.cfroi(gi, gcf, n, sv)
        flows = np.r_[-gi, np.full(n, gcf)]
        flows[-1] += sv
        assert tvm.npv(rate, flows) == pytest.approx(0.0, abs=1e-6 * gi)
        if rate > -0.9:
            alt = en.cfroi(
                gi, gcf, n, sv, method="economic_depreciation", cost_of_capital=rate
            )
            assert alt == pytest.approx(rate, abs=1e-7)

    @pytest.mark.parametrize(
        ("gi", "gcf", "n", "sv", "expected"),
        [
            # Almost all of the investment lost in one year: CFROI = -1 + 1e-17,
            # which rounds to -1 (used to raise ZeroDivisionError).
            (1.0, 1e-17, 1, 0.0, -1.0),
            # Paying 1 a year for 40 years to get 1 + 1e-9 back: CFROI about
            # -1 + 1e-9 (used to raise OverflowError).
            (100.0, -1.0, 40, 1.0 + 1e-9, -1.0 + 1e-9),
            # (1 + r) = 1/3 solves 15 ((1 + r)^n - 1) + 15 = 100 (1 + r)^n up to
            # 100 / 3^n; n = 1100 used to overflow.
            (100.0, -10.0, 40, 15.0, -2.0 / 3.0),
            (100.0, -10.0, 1100, 15.0, -2.0 / 3.0),
            # Long life: the perpetuity rate 10 / 100 (used to overflow).
            (100.0, 10.0, 2000, 0.0, 0.10),
            # Very high CFROI, about gcf / gi (used to give nan silently).
            (1.0, 1e13, 10, 0.0, 1e13),
        ],
    )
    def test_extreme_inputs_give_the_root(self, gi, gcf, n, sv, expected):
        assert en.cfroi(gi, gcf, n, sv) == pytest.approx(expected, rel=1e-12, abs=1e-12)

    def test_cfroi_beyond_the_float_range_is_inf(self):
        assert en.cfroi(1e-300, 1e10, 1, 0.0) == np.inf

    @given(
        st.floats(1e-3, 1e6),
        st.floats(-1e3, 1e3),
        st.integers(1, 3000),
        st.floats(0.0, 1e4),
    )
    @settings(max_examples=200)
    def test_never_fails_on_valid_inputs(self, gi, gcf, n, sv):
        # Valid inputs always give the root: the exact NPV (50-digit decimals)
        # changes sign across it, from positive below to negative above.
        if gcf + sv <= 0.0:
            return
        rate = en.cfroi(gi, gcf, n, sv)
        assert isinstance(rate, float) and rate >= -1.0

        def npv(u):  # u = 1 + rate
            v = 1 / u
            annuity = Decimal(n) if v == 1 else v * (1 - v**n) / (1 - v)
            return -Decimal(gi) + Decimal(gcf) * annuity + Decimal(sv) * v**n

        with localcontext() as ctx:
            ctx.prec = 50
            u = Decimal(1) + Decimal(rate)
            # Accurate to 1e-9 in the rate (relative above 100 %); subnormal
            # amounts such as a salvage value of 5e-324 allow no better.
            width = Decimal("1e-9") * max(1, abs(Decimal(rate)))
            assert npv(u + width) <= 0
            if u > width:
                assert npv(u - width) >= 0

    def test_economic_depreciation_method_checks_cost_of_capital(self):
        # Same domain as economic_depreciation itself (cost of capital > -100 %).
        kw = {"method": "economic_depreciation", "cost_of_capital": -1.5}
        with pytest.raises(ValueError, match="cost_of_capital"):
            en.economic_depreciation(100.0, -1.5, 10)
        with pytest.raises(ValueError, match="cost_of_capital"):
            en.cfroi(2431.0, 390.0, 10, 607.8, **kw)
        with pytest.raises(ValueError, match="cost_of_capital"):
            en.cfroi(2431.0, 390.0, 10, 607.8, **{**kw, "cost_of_capital": -1.0})
        with iv.config_context(invalid="nan"):
            assert np.isnan(en.economic_depreciation(100.0, -1.5, 10))
            out = en.cfroi(
                2431.0,
                390.0,
                10,
                607.8,
                method="economic_depreciation",
                cost_of_capital=np.array([0.08, -1.5]),
            )
        assert out[0] == pytest.approx(0.1087, abs=5e-5) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            en.cfroi(2431.0, 390.0, 10, 607.8, **kw)

    def test_invalid_inflation(self):
        with pytest.raises(ValueError, match="inflation"):
            en.cfroi(2431.0, 390.0, 10, 607.8, inflation=-2.0)
        with iv.config_context(invalid="nan"):
            out = en.cfroi(2431.0, 390.0, 10, 607.8, inflation=np.array([0.02, -1.0]))
        assert np.isfinite(out[0]) and np.isnan(out[1])

    def test_nominal_option(self):
        real = en.cfroi(2431.0, 390.0, 10, 607.8)
        nominal = en.cfroi(2431.0, 390.0, 10, 607.8, inflation=0.02)
        assert nominal == pytest.approx((1 + real) * 1.02 - 1)

    def test_series_and_broadcasting(self):
        gcf = pd.Series([390.0, 300.0], index=["a", "b"])
        out = en.cfroi(2431.0, gcf, 10, 607.8)
        assert list(out.index) == ["a", "b"]
        assert out["a"] == pytest.approx(0.11708, abs=1e-5)
        grid = en.cfroi(
            np.array([[2000.0], [2431.0]]), np.array([300.0, 390.0]), 10, 0.0
        )
        assert grid.shape == (2, 2)
        assert grid[1, 1] == pytest.approx(en.cfroi(2431.0, 390.0, 10, 0.0))

    def test_economic_depreciation_kinds(self):
        out = en.economic_depreciation(
            pd.Series([100.0, 200.0], index=["x", "y"]), 0.1, 5
        )
        assert list(out.index) == ["x", "y"]
        # Zero cost of capital: straight-line depreciation.
        assert en.economic_depreciation(100.0, 0.0, 4) == pytest.approx(25.0)
        grid = en.economic_depreciation(100.0, np.array([0.0, 0.1])[:, None], [5, 10])
        assert grid.shape == (2, 2)

    @given(st.floats(1.0, 1e4), st.floats(0.001, 0.3), st.integers(1, 50))
    def test_economic_depreciation_funds_replacement(self, cost, k, n):
        payment = en.economic_depreciation(cost, k, n)
        assert tvm.annuity_future_value(payment, k, n) == pytest.approx(cost)

    def test_gross_investment_and_cash_flow(self):
        # p. 1207 definitions; Healthy Foods (problem 6, p. 1219): book value 100,
        # accumulated depreciation 50, five years of 2 % inflation.
        assert en.gross_investment(100.0, 50.0) == pytest.approx(150.0)
        assert en.gross_investment(100.0, 50.0, inflation=0.02, asset_age=5) == (
            pytest.approx(150.0 * 1.02**5)
        )
        assert en.gross_cash_flow(15.0, 5.0) == pytest.approx(20.0)
        s = pd.Series([15.0, 10.0], index=["p", "q"])
        assert list(en.gross_cash_flow(s, 5.0).index) == ["p", "q"]
        assert list(en.gross_investment(s, 5.0).index) == ["p", "q"]

    def test_method_requires_cost_of_capital(self):
        with pytest.raises(ValueError, match="cost_of_capital"):
            en.cfroi(100.0, 20.0, 10, 0.0, method="economic_depreciation")

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="method"):
            en.cfroi(100.0, 20.0, 10, 0.0, method="mirr")

    def test_invalid_gross_investment(self):
        with pytest.raises(ValueError, match="gross_investment"):
            en.cfroi(0.0, 20.0, 10, 0.0)
        with iv.config_context(invalid="nan"):
            out = en.cfroi(np.array([100.0, -1.0]), 20.0, 10, 0.0)
        assert np.isnan(out[1]) and np.isfinite(out[0])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(en.cfroi(-5.0, 20.0, 10, 0.0))

    def test_no_cash_ever_returned(self):
        with pytest.raises(ValueError, match="never"):
            en.cfroi(100.0, -10.0, 5, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(en.cfroi(100.0, 0.0, 5, 0.0))

    def test_invalid_life(self):
        with pytest.raises(ValueError, match="n_years"):
            en.economic_depreciation(100.0, 0.1, 0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(en.cfroi(100.0, 20.0, 0, 0.0))

    def test_invalid_asset_age(self):
        with pytest.raises(ValueError, match="asset_age"):
            en.gross_investment(100.0, 50.0, inflation=0.02, asset_age=-1.0)

    @pytest.mark.book
    def test_firm_value_from_cfroi(self):
        # p. 1211-1212: CFROI 30 %, gross investment $100 million, capex $15 million,
        # depreciation $10 million, tax rate 40 %, cost of capital 10 %, growth 5 %:
        # value $140 million.
        out = en.firm_value_from_cfroi(0.30, 100.0, 10.0, 0.40, 15.0, 0.0, 0.10, 0.05)
        assert out == pytest.approx(140.0, abs=0.5)

    def test_firm_value_from_cfroi_kinds_and_domain(self):
        k = pd.Series([0.10, 0.12], index=["base", "high"])
        out = en.firm_value_from_cfroi(0.30, 100.0, 10.0, 0.40, 15.0, 0.0, k, 0.05)
        assert list(out.index) == ["base", "high"]
        assert out["high"] == pytest.approx(100.0)
        with pytest.raises(ValueError, match="greater than stable_growth"):
            en.firm_value_from_cfroi(0.3, 100.0, 10.0, 0.4, 15.0, 0.0, 0.05, 0.05)
        with iv.config_context(invalid="nan"):
            grid = en.firm_value_from_cfroi(
                0.3, 100.0, 10.0, 0.4, 15.0, 0.0, np.array([0.04, 0.10]), 0.05
            )
        assert np.isnan(grid[0]) and grid[1] == pytest.approx(140.0)


class TestCFROIValueComponents:
    def test_assets_in_place_annuity(self):
        res = en.cfroi_value_components(0.12, 100.0, 0.08, 10)
        assert res.pv_assets_in_place == pytest.approx(
            tvm.annuity_present_value(12.0, 0.08, 10)
        )
        assert res.value == pytest.approx(res.pv_assets_in_place)

    def test_new_investments_at_cost_of_capital_add_nothing(self):
        # p. 1212: when CFROI on new investment equals the real cost of capital the
        # present value of the excess cash flows is zero.
        res = en.cfroi_value_components(
            0.12,
            100.0,
            0.08,
            10,
            new_investments=[10.0, 20.0],
            new_investment_cfroi=0.08,
        )
        assert res.pv_future_investments == pytest.approx(0.0, abs=1e-12)

    def test_new_investment_excess_cash_flows(self):
        res = en.cfroi_value_components(
            0.12,
            100.0,
            0.08,
            10,
            new_investments=[10.0, 10.0],
            new_investment_cfroi=0.1,
        )
        npv = 10.0 * 0.1 / 0.08 - 10.0
        assert res.pv_future_investments == pytest.approx(npv + npv / 1.08)
        assert list(res.investments.columns) == [
            "investment",
            "cfroi",
            "npv",
            "discount_factor",
            "present_value",
        ]

    def test_requires_cfroi_of_new_investments(self):
        with pytest.raises(ValueError, match="new_investment_cfroi"):
            en.cfroi_value_components(0.12, 100.0, 0.08, 10, new_investments=[1.0])

    def test_negative_life_is_invalid(self):
        # A remaining life of -5 years used to give a negative value (-70.40).
        with pytest.raises(ValueError, match="n_years"):
            en.cfroi_value_components(0.12, 100.0, 0.08, -5)
        with iv.config_context(invalid="nan"):
            res = en.cfroi_value_components(
                0.12, 100.0, 0.08, -5, new_investments=[10.0], new_investment_cfroi=0.1
            )
        assert np.isnan(res.pv_assets_in_place) and np.isnan(res.value)
        assert res.pv_future_investments == pytest.approx(10.0 * 0.1 / 0.08 - 10.0)
        assert en.cfroi_value_components(0.12, 100.0, 0.08, 0).value == 0.0


# ---------------------------------------------------------------------------
# Value enhancement levers (ch. 31)
# ---------------------------------------------------------------------------


class TestRestructuringChoice:
    @pytest.mark.book
    def test_boeing_divestiture_illustration_31_1(self):
        # Illustration 31.1, p. 1153-1154: the division's continuing value is
        # 393 x 1.05 / (0.09 - 0.05) = $10,316 million; a buyer offers $11 billion:
        # selling adds $684 million.
        continuing = tvm.growing_perpetuity_present_value(393.0 * 1.05, 0.09, 0.05)
        assert continuing == pytest.approx(10_316, abs=0.5)
        res = en.restructuring_choice(continuing, divestiture_value=11_000.0)
        assert res.action == "divest"
        assert res.value == pytest.approx(11_000.0)
        assert res.value_increase == pytest.approx(684, abs=0.5)

    def test_continue_when_best(self):
        res = en.restructuring_choice(100.0, 80.0, 90.0)
        assert res.action == "continue"
        assert res.value_increase == 0.0

    def test_liquidate(self):
        res = en.restructuring_choice(100.0, 130.0, 120.0)
        assert res.action == "liquidate"
        assert res.value_increase == pytest.approx(30.0)

    def test_vectorised_and_series(self):
        res = en.restructuring_choice(
            np.array([100.0, 100.0, 100.0]), np.array([130.0, 50.0, 90.0]), 120.0
        )
        assert res.action.tolist() == ["liquidate", "divest", "divest"]
        assert_allclose(res.value_increase, [30.0, 20.0, 20.0])
        s = pd.Series([100.0, 150.0], index=["plant A", "plant B"])
        res = en.restructuring_choice(s, liquidation_value=120.0)
        assert list(res.action.index) == ["plant A", "plant B"]
        assert res.action.tolist() == ["liquidate", "continue"]
        assert res.value_increase["plant B"] == 0.0

    def test_needs_an_alternative(self):
        with pytest.raises(ValueError, match="liquidation_value"):
            en.restructuring_choice(100.0)

    def test_missing_value_gives_no_decision(self):
        # A comparison with nan used to fall through to "divest" (or "liquidate").
        res = en.restructuring_choice(100.0, float("nan"), 50.0)
        assert res.action is None
        assert np.isnan(res.value) and np.isnan(res.value_increase)
        assert en.restructuring_choice(float("nan"), 80.0, 50.0).action is None
        res = en.restructuring_choice(
            pd.Series({"A": 100.0, "B": 100.0}),
            pd.Series({"A": 130.0}),  # no liquidation value for B
            pd.Series({"A": 50.0, "B": 60.0}),
        )
        assert res.action["A"] == "liquidate" and pd.isna(res.action["B"])
        assert res.action.isna().tolist() == [False, True]
        assert np.isnan(res.value["B"]) and res.value_increase["A"] == 30.0
        arr = en.restructuring_choice(
            np.array([100.0, np.nan]), divestiture_value=120.0
        )
        assert arr.action.tolist() == ["divest", None]


class TestWorkingCapitalEffect:
    @pytest.mark.book
    def test_angelos_stores_illustration_31_4(self):
        # Illustration 31.4, p. 1160: EBIT(1 - t) $10 million, revenue $200 million,
        # capex $5 million, depreciation $3 million, working capital $40 million
        # (20 % of revenue), growth 3 %, cost of capital 10 %. Cutting working
        # capital to 10 % of revenue.
        res = en.working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, 0.10, 0.03, 0.10)
        assert res.status_quo_fcff == pytest.approx(7.04, abs=0.005)
        assert res.status_quo_value == pytest.approx(100.57, abs=0.005)
        assert res.fcff == pytest.approx(7.64, abs=0.005)
        assert res.one_time_cash_flow == pytest.approx(20.0)
        assert res.total_value == pytest.approx(129.14, abs=0.005)
        assert res.value_change == pytest.approx(129.14 - 100.57, abs=0.01)

    def test_figure_31_4_curve(self):
        # Figure 31.4: value against working capital as a share of revenue.
        ratios = np.linspace(0.0, 0.30, 7)
        res = en.working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, ratios, 0.03, 0.10)
        assert res.total_value.shape == (7,)
        assert np.all(np.diff(res.total_value) < 0)
        assert np.all(np.diff(res.one_time_cash_flow) < 0)
        assert res.one_time_cash_flow[-1] == pytest.approx(-20.0)

    def test_same_ratio_changes_nothing(self):
        res = en.working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, 0.20, 0.03, 0.10)
        assert res.value_change == pytest.approx(0.0, abs=1e-12)

    def test_series_keeps_index(self):
        ratios = pd.Series([0.1, 0.15], index=["aggressive", "moderate"])
        res = en.working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, ratios, 0.03, 0.10)
        assert list(res.total_value.index) == ["aggressive", "moderate"]

    def test_domain(self):
        with pytest.raises(ValueError, match="greater than growth"):
            en.working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, 0.1, 0.10, 0.10)
        with pytest.raises(ValueError, match="target_working_capital_ratio"):
            en.working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, -0.1, 0.03, 0.10)
        with iv.config_context(invalid="nan"):
            res = en.working_capital_effect(
                10.0, 5.0, 3.0, 200.0, 40.0, 0.1, np.array([0.03, 0.12]), 0.10
            )
        assert np.isnan(res.total_value[1]) and np.isfinite(res.total_value[0])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            en.working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, 0.1, 0.10, 0.10)

    def test_each_output_blanked_only_by_its_own_inputs(self):
        # A negative target ratio used to blank the status-quo value (which does
        # not use it) and leave the target FCFF and the cash released finite.
        with iv.config_context(invalid="nan"):
            bad_ratio = en.working_capital_effect(
                10.0, 5.0, 3.0, 200.0, 40.0, -0.1, 0.03, 0.10
            )
            bad_rate = en.working_capital_effect(
                10.0, 5.0, 3.0, 200.0, 40.0, 0.1, 0.10, 0.10
            )
        assert bad_ratio.status_quo_value == pytest.approx(100.57, abs=0.005)
        assert np.isnan(bad_ratio.fcff) and np.isnan(bad_ratio.one_time_cash_flow)
        assert np.isnan(bad_ratio.total_value) and np.isnan(bad_ratio.value_change)
        assert np.isnan(bad_rate.status_quo_value) and np.isnan(bad_rate.total_value)
        assert np.isfinite(bad_rate.fcff) and bad_rate.one_time_cash_flow == 20.0


class TestFirmValueFromDrivers:
    @pytest.mark.book
    def test_less_is_more_box(self):
        # Box "less is more", p. 1166: EBIT(1 - t) $10 million, half reinvested at a
        # 6 % ROC (3 % growth), cost of capital 10 %: $73.57 million; stopping new
        # investment raises the value to $100 million.
        as_is = en.firm_value_from_drivers(
            10.0,
            0.0,
            0.50,
            0.06,
            0,
            0.10,
            stable_growth=0.03,
            stable_reinvestment_rate=0.5,
        )
        assert as_is.value == pytest.approx(73.57, abs=0.005)
        restructured = en.firm_value_from_drivers(
            10.0,
            0.0,
            0.0,
            0.06,
            0,
            0.10,
            stable_growth=0.0,
            stable_reinvestment_rate=0.0,
        )
        assert restructured.value == pytest.approx(100.0, abs=0.005)

    @pytest.mark.book
    def test_expected_growth_illustration_31_5(self):
        # Illustration 31.5, p. 1163: growth = reinvestment rate x ROC.
        boeing = en.firm_value_from_drivers(
            100.0,
            0.35,
            0.6598,
            0.0659,
            5,
            0.0917,
            stable_growth=0.03,
            stable_roc=0.0917,
        )
        assert boeing.high_growth == pytest.approx(0.0435, abs=5e-5)
        home_depot = en.firm_value_from_drivers(
            100.0,
            0.35,
            0.8862,
            0.1638,
            10,
            0.0951,
            stable_growth=0.03,
            stable_roc=0.0951,
        )
        # Printed 14.51 %; 0.8862 x 0.1638 = 14.516 % (the book truncates).
        assert home_depot.high_growth == pytest.approx(0.14516, abs=5e-6)

    def test_reinvesting_more_below_cost_of_capital_destroys_value(self):
        # Illustration 31.5 / figure 31.5: with ROC below the cost of capital a lower
        # reinvestment rate raises value; with ROC above it, a higher one does.
        def value(rr, roc):
            return en.firm_value_from_drivers(
                100.0, 0.35, rr, roc, 10, 0.0951, stable_growth=0.03, stable_roc=0.0951
            ).value

        assert value(0.4598, 0.0659) > value(0.6598, 0.0659)
        assert value(0.9862, 0.1638) > value(0.8862, 0.1638)

    def test_longer_high_growth_adds_value_only_with_excess_returns(self):
        def value(n, roc):
            return en.firm_value_from_drivers(
                100.0, 0.3, 0.5, roc, n, 0.10, stable_growth=0.03, stable_roc=0.10
            ).value

        assert value(10, 0.20) > value(5, 0.20) + 50.0
        # At ROC = cost of capital the length adds almost nothing; what it adds
        # is the book's two-stage convention: the year-n reinvestment (50 %) funds
        # only stable growth (3 %, a 30 % reinvestment at 10 %), a loss of
        # (0.5 - 0.3) NOPAT_n / 1.1^n that shrinks as n grows (ch. 31 says growth
        # at ROC = k adds no value; this is the exact size of the model's drift).
        nopat_1 = 100.0 * 1.05 * 0.7
        for n in (1, 5, 10, 20, 50):
            nopat_n = nopat_1 * 1.05 ** (n - 1)
            drift = (0.5 - 0.3) * nopat_n / 1.1**n
            assert value(n, 0.10) == pytest.approx(nopat_1 / 0.10 - drift, rel=1e-12)
        assert value(0, 0.10) == pytest.approx(100.0 * 1.03 * 0.7 / 0.10, rel=1e-12)
        assert value(1, 0.10) == pytest.approx(721.64, abs=0.005)
        assert value(20, 0.10) == pytest.approx(729.48, abs=0.005)

    def test_same_convention_as_the_two_stage_fcff_model(self):
        # The drift above is not specific to this module: the ch. 15 two-stage
        # FCFF model of investval.dcf gives the same values.
        for n in (0, 1, 7, 20):
            ours = en.firm_value_from_drivers(
                100.0, 0.3, 0.5, 0.12, n, 0.10, stable_growth=0.03, stable_roc=0.10
            ).value
            theirs = fcff_two_stage(
                100.0, 0.3, 0.06, n, 0.10, 0.03, reinvestment_rate=0.5, stable_roc=0.10
            ).value
            assert ours == pytest.approx(theirs, rel=1e-12)

    @pytest.mark.book
    def test_sap_status_quo_illustration_31_6(self):
        # Illustration 31.6, figure 31.7, p. 1176: EBIT(1 - t) 1414 (tax 36.54 %),
        # reinvestment rate 57.42 %, ROC 19.93 % for five years, then five years of
        # transition to 3.41 % growth, a 51.54 % reinvestment rate, a 6.62 % cost
        # of capital and a 35 % tax rate; cost of capital 8.68 % before.
        res = en.firm_value_from_drivers(
            1414.0 / (1 - 0.3654),
            0.3654,
            0.5742,
            0.1993,
            5,
            0.0868,
            stable_growth=0.0341,
            stable_reinvestment_rate=0.5154,
            stable_cost_of_capital=0.0662,
            stable_tax_rate=0.35,
            n_transition_years=5,
        )
        assert res.high_growth == pytest.approx(0.1144, abs=5e-5)
        proj = res.projection
        # The figure starts from EBIT(1 - t) rounded to 1414 (about 1413.7 in the
        # spreadsheet): the year-by-year numbers differ by up to one unit (rel 1e-3).
        assert_allclose(
            proj["ebit"],
            [2483, 2767, 3083, 3436, 3829, 4206, 4552, 4854, 5097, 5271],
            rtol=1e-3,
        )
        assert_allclose(
            proj["reinvestment"],
            [905, 1008, 1124, 1252, 1395, 1501, 1591, 1660, 1705, 1724],
            rtol=1e-3,
        )
        assert_allclose(
            proj["fcff"],
            [671, 748, 833, 929, 1035, 1168, 1298, 1420, 1530, 1621],
            rtol=1e-3,
        )
        assert res.terminal_fcff == pytest.approx(1717, rel=1e-3)
        assert res.terminal_value == pytest.approx(53_489, rel=1e-3)
        # The book's spreadsheet moves beta and the debt ratio (not the cost of
        # capital itself) linearly to their stable values; a linear path of the
        # cost of capital gives 31,583, 0.1 % below the printed 31,615.
        assert res.value == pytest.approx(31_615, rel=5e-3)

    @pytest.mark.book
    def test_sap_cost_of_capital_table(self):
        # Illustration 31.6, table p. 1176, rebuilt with the core cost of capital
        # functions: the financing-mix lever. Rows 50-90 % use the reduced tax
        # rate printed in the table (interest exceeds operating income there).
        ratios = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        tax = np.array([0.3654] * 5 + [0.2208, 0.1840, 0.1577, 0.1380, 0.1226])
        beta = lever_beta(1.25, ratios / (1 - ratios), tax)
        # Printed 3.70, 5.55 and 11.11 for 70-90 %: the spreadsheet's unlevered
        # beta is about 1.2485, shown rounded as 1.25.
        assert_allclose(
            beta,
            [1.25, 1.34, 1.45, 1.59, 1.78, 2.22, 2.78, 3.71, 5.56, 11.12],
            atol=0.005,
        )
        # The cost of equity of the table is 3.41 % + beta x (4 % + 0.10 x 2.50 %):
        # figure 31.7 writes the lambda term outside the beta product, which would
        # give 8.66 % instead of the printed 8.72 % at zero debt.
        assert capm_cost_of_equity(0.0341, 1.25, 0.04 + 0.10 * 0.025) == (
            pytest.approx(0.0872, abs=5e-5)
        )
        printed_ke = np.array(
            [8.72, 9.09, 9.56, 10.16, 10.96, 12.85, 15.21, 19.15, 27.01, 50.62]
        )
        interest_rate = np.array(
            [3.76, 3.76, 4.26, 4.41, 11.41, 15.41, 15.41, 15.41, 15.41, 15.41]
        )
        cost = wacc(printed_ke / 100, interest_rate / 100, tax, ratios)
        assert_allclose(
            cost * 100,
            [8.72, 8.42, 8.19, 7.95, 9.47, 12.43, 13.63, 14.83, 16.03, 17.23],
            atol=0.005,
        )
        assert ratios[np.argmin(cost)] == pytest.approx(0.3)

    @given(
        st.floats(1.0, 1e4),
        st.floats(0.0, 0.4),
        st.floats(0.0, 0.03),
        st.floats(0.05, 0.4),
        st.floats(0.01, 0.1),
        st.integers(0, 12),
        st.integers(0, 5),
    )
    @settings(max_examples=60)
    def test_collapses_to_stable_model(self, ebit, t, g, roc, spread, n, n_tr):
        # A two-stage model with both stages equal is the stable model.
        k = g + spread
        rr = g / roc
        res = en.firm_value_from_drivers(
            ebit,
            t,
            rr,
            roc,
            n,
            k,
            stable_growth=g,
            stable_roc=roc,
            n_transition_years=n_tr,
        )
        stable = ebit * (1 + g) * (1 - t) * (1 - rr) / (k - g)
        assert res.value == pytest.approx(stable, rel=1e-9)

    def test_projection_columns(self):
        res = en.firm_value_from_drivers(
            100.0, 0.3, 0.5, 0.2, 3, 0.1, stable_growth=0.03, stable_roc=0.1
        )
        assert list(res.projection.columns) == [
            "growth",
            "ebit",
            "ebit_after_tax",
            "reinvestment_rate",
            "reinvestment",
            "fcff",
            "cash_flow",
            "discount_rate",
            "discount_factor",
            "present_value",
        ]
        assert res.stable_reinvestment_rate == pytest.approx(0.3)

    def test_input_errors(self):
        kw = {"stable_growth": 0.03, "stable_roc": 0.1}
        with pytest.raises(ValueError, match="exactly one"):
            en.firm_value_from_drivers(100.0, 0.3, 0.5, 0.2, 3, 0.1, stable_growth=0.03)
        with pytest.raises(TypeError, match="n_years"):
            en.firm_value_from_drivers(100.0, 0.3, 0.5, 0.2, 2.5, 0.1, **kw)
        with pytest.raises(ValueError, match="n_years"):
            en.firm_value_from_drivers(100.0, 0.3, 0.5, 0.2, -1, 0.1, **kw)
        with pytest.raises(ValueError, match="length"):
            en.firm_value_from_drivers(100.0, 0.3, 0.5, 0.2, 3, [0.1, 0.1], **kw)
        with pytest.raises(TypeError, match="ebit"):
            en.firm_value_from_drivers(
                np.array([1.0, 2.0]), 0.3, 0.5, 0.2, 3, 0.1, **kw
            )

    def test_stable_cost_not_above_growth(self):
        kw = {"stable_growth": 0.05, "stable_roc": 0.1, "stable_cost_of_capital": 0.04}
        with pytest.raises(ValueError, match="stable_cost_of_capital"):
            en.firm_value_from_drivers(100.0, 0.3, 0.5, 0.2, 3, 0.1, **kw)
        with iv.config_context(invalid="nan"):
            res = en.firm_value_from_drivers(100.0, 0.3, 0.5, 0.2, 3, 0.1, **kw)
        assert np.isnan(res.value) and np.isfinite(res.pv_cash_flows)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            en.firm_value_from_drivers(100.0, 0.3, 0.5, 0.2, 3, 0.1, **kw)


_DRIVERS_BASE = {
    "ebit": 100.0,
    "tax_rate": 0.3,
    "reinvestment_rate": 0.5,
    "roc": 0.15,
    "n_years": 5,
    "cost_of_capital": 0.10,
    "stable_growth": 0.03,
    "stable_roc": 0.10,
}


class TestSensitivity:
    BASE = _DRIVERS_BASE

    @staticmethod
    def _model(**kwargs):
        return en.firm_value_from_drivers(**kwargs)

    def test_one_at_a_time_table(self):
        table = en.value_driver_sensitivity(
            self._model,
            self.BASE,
            {"reinvestment_rate": [-0.2, -0.1, 0.1, 0.2], "cost_of_capital": [0.01]},
        )
        assert table.index.names == ["driver", "change"]
        assert list(table.columns) == [
            "input_value",
            "value",
            "value_change",
            "percent_change",
        ]
        base = self._model(**self.BASE).value
        assert table.attrs["base_value"] == pytest.approx(base)
        row = table.loc[("reinvestment_rate", 0.1)]
        assert row["input_value"] == pytest.approx(0.6)
        expected = self._model(**{**self.BASE, "reinvestment_rate": 0.6}).value
        assert row["value"] == pytest.approx(expected)
        assert row["percent_change"] == pytest.approx(expected / base - 1)
        assert table.loc[("cost_of_capital", 0.01), "value_change"] < 0

    def test_modes(self):
        f = lambda a, b: a * b  # noqa: E731
        mult = en.value_driver_sensitivity(
            f, {"a": 2.0, "b": 3.0}, {"a": [0.5]}, mode="multiply"
        )
        assert mult["value"].iloc[0] == pytest.approx(9.0)
        repl = en.value_driver_sensitivity(
            f, {"a": 2.0, "b": 3.0}, {"b": [10.0]}, mode="replace"
        )
        assert repl["value"].iloc[0] == pytest.approx(20.0)

    def test_two_way_table(self):
        table = en.sensitivity_table(
            self._model,
            self.BASE,
            ("cost_of_capital", [0.09, 0.10, 0.11]),
            ("stable_growth", [0.02, 0.03]),
        )
        assert table.shape == (3, 2)
        assert table.index.name == "cost_of_capital"
        assert table.columns.name == "stable_growth"
        assert table.loc[0.10, 0.03] == pytest.approx(self._model(**self.BASE).value)
        assert table.loc[0.09, 0.03] > table.loc[0.11, 0.03]

    def test_same_driver_on_both_axes_raises(self):
        # The column value used to override the row value silently.
        f = lambda a, b: a * 10 + b  # noqa: E731
        with pytest.raises(ValueError, match="different drivers"):
            en.sensitivity_table(
                f, {"a": 1.0, "b": 0.0}, ("a", [1.0, 2.0]), ("a", [3.0, 4.0])
            )

    def test_integer_driver_stays_integer(self):
        # n_years=5 changed by +20 % used to reach the model as 6.0 and raise
        # "n_years must be an integer"; 10 x 1.1 is 11.000000000000002 in floats.
        table = en.value_driver_sensitivity(
            self._model, self.BASE, {"n_years": [0.2, -0.4]}, mode="multiply"
        )
        assert table["input_value"].tolist() == [6, 3]
        expected = self._model(**{**self.BASE, "n_years": 6}).value
        assert table.loc[("n_years", 0.2), "value"] == pytest.approx(expected)
        longer = en.value_driver_sensitivity(
            self._model,
            {**self.BASE, "n_years": 10},
            {"n_years": [0.1]},
            mode="multiply",
        )
        assert longer["input_value"].iloc[0] == 11
        added = en.value_driver_sensitivity(self._model, self.BASE, {"n_years": [1.0]})
        assert added["input_value"].iloc[0] == 6
        with pytest.raises(TypeError, match="n_years must be an integer"):
            en.value_driver_sensitivity(
                self._model, self.BASE, {"n_years": [0.1]}, mode="multiply"
            )

    def test_errors(self):
        f = lambda a: a  # noqa: E731
        with pytest.raises(ValueError, match="unknown"):
            en.value_driver_sensitivity(f, {"a": 1.0}, {"b": [1.0]})
        with pytest.raises(ValueError, match="mode"):
            en.value_driver_sensitivity(f, {"a": 1.0}, {"a": [1.0]}, mode="pow")
        with pytest.raises(ValueError, match="unknown"):
            en.sensitivity_table(f, {"a": 1.0}, ("a", [1.0]), ("c", [1.0]))
