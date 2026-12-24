from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import acquisitions as acq
from investval.acquisitions import (
    AcquisitionDCFResult,
    CombinedCostOfCapitalResult,
    CombinedFirmResult,
    LBOCostOfCapitalResult,
    LBOResult,
    TaxBenefitResult,
    acquisition_dcf,
    acquisition_premium,
    combined_cost_of_capital,
    combined_firm_value,
    combined_operating_margin,
    control_value,
    debt_schedule,
    delayed_synergy_value,
    exchange_ratio,
    goodwill,
    lbo_cost_of_capital,
    lbo_valuation,
    market_implied_synergy,
    maximum_acquisition_premium,
    maximum_acquisition_price,
    nol_tax_benefit,
    offer_value_per_share,
    step_up_tax_benefit,
    synergy_value,
)
from investval.cashflows import fcff, taxes_with_nol
from investval.cost_of_capital import (
    bottom_up_beta,
    capm_cost_of_equity,
    lever_beta,
    unlever_beta,
    wacc,
)
from investval.dcf import discount_cash_flows
from investval.exceptions import InvalidInputWarning

# ---------------------------------------------------------------------------
# Inputs of the Compaq / Digital illustrations 25.1-25.5, pp. 975-997
# (Russian ed.). The after-tax costs of debt are given, so the tax rate in
# ``wacc`` is zero.
# ---------------------------------------------------------------------------
RF, ERP = 0.06, 0.055

DIGITAL = {
    "base_ebit": 391.38,
    "tax_rate": 0.36,
    "base_revenue": 13_046.0,
    "base_capex": 475.0,
    "base_depreciation": 461.0,
    "working_capital_ratio": 0.15,
    "n_years": 5,
    "stable_growth": 0.05,
    "stable_capex_to_depreciation": 1.10,
}


def digital_status_quo() -> AcquisitionDCFResult:
    # Illustration 25.1: beta 1.15, after-tax cost of debt 5 %, debt ratio
    # 10 %; after year 5 a beta of 1 and an after-tax cost of debt of 4 %.
    k = wacc(capm_cost_of_equity(RF, 1.15, ERP), 0.05, 0.0, 0.10)
    k_stable = wacc(capm_cost_of_equity(RF, 1.00, ERP), 0.04, 0.0, 0.10)
    return acquisition_dcf(
        **DIGITAL,
        high_growth=0.06,
        cost_of_capital=k,
        stable_cost_of_capital=k_stable,
    )


def digital_optimal() -> AcquisitionDCFResult:
    # Illustration 25.2: a 4 % pre-tax margin, 10 % growth, beta 1.25, a
    # 20 % debt ratio at an after-tax cost of debt of 5.25 %; after year 5
    # a beta of 1 and a 4 % after-tax cost of debt at the same debt ratio.
    params = {**DIGITAL, "base_ebit": 0.04 * 13_046.0}
    k = wacc(capm_cost_of_equity(RF, 1.25, ERP), 0.0525, 0.0, 0.20)
    k_stable = wacc(capm_cost_of_equity(RF, 1.00, ERP), 0.04, 0.0, 0.20)
    return acquisition_dcf(
        **params, high_growth=0.10, cost_of_capital=k, stable_cost_of_capital=k_stable
    )


def compaq() -> AcquisitionDCFResult:
    # Illustration 25.3: beta 1.25, debt ratio 10 %, after-tax cost of debt
    # 5 %; after year 5 a beta of 1, debt ratio 20 % at 4 % after taxes.
    k = wacc(capm_cost_of_equity(RF, 1.25, ERP), 0.05, 0.0, 0.10)
    k_stable = wacc(capm_cost_of_equity(RF, 1.00, ERP), 0.04, 0.0, 0.20)
    return acquisition_dcf(
        2987.0,
        0.36,
        25_484.0,
        729.0,
        545.0,
        0.15,
        0.10,
        5,
        k,
        0.05,
        k_stable,
        1.10,
    )


def combined_with_synergy() -> AcquisitionDCFResult:
    # Illustration 25.3: $100 million of cost savings, 10.5 % growth, cost
    # of capital 12.93 % (0.88) + 5 % (0.12); stable as for Compaq (10 %).
    revenue = 25_484.0 + 13_046.0
    margin = combined_operating_margin(
        [2987.0, 522.0], [25_484.0, 13_046.0], cost_savings=100.0
    )
    k = wacc(0.1293, 0.05, 0.0, 0.12)
    return acquisition_dcf(
        margin * revenue,
        0.36,
        revenue,
        729.0 + 475.0,
        545.0 + 461.0,
        0.15,
        0.105,
        5,
        k,
        0.05,
        0.10,
        1.10,
    )


class TestPremiumAndGoodwill:
    @pytest.mark.book
    def test_att_ncr_premium(self):
        # AT&T and NCR, p. 962 (Russian ed.): an offer of $80, a premium of
        # $25 over the market price (so $55); AT&T finally paid $110.
        assert acquisition_premium(80.0, 55.0) == pytest.approx(25.0)
        assert acquisition_premium(110.0, 55.0, relative=True) == pytest.approx(1.0)

    @pytest.mark.book
    def test_goodwill(self):
        # Firm A buys firm B for $2.5 billion; adjusted book value of B's
        # assets $1.5 billion; goodwill $1 billion (p. 998, Russian ed.).
        assert goodwill(2.5, 1.5) == pytest.approx(1.0)

    @pytest.mark.book
    def test_maximum_premium_for_undervalued_target(self):
        # p. 965 (Russian ed.): value $100 million, market price $75
        # million; a premium above 33 % of the price destroys value.
        assert maximum_acquisition_premium(100.0, 75.0) == pytest.approx(
            0.33, abs=0.005
        )

    def test_scalar_returns_float(self):
        assert type(acquisition_premium(80.0, 55.0)) is float
        assert type(goodwill(2.5, 1.5)) is float

    def test_goodwill_and_ceiling_kinds(self):
        price = pd.Series({"A": 2.5, "B": 4.0})
        out = goodwill(price, [1.5, 1.0])
        assert list(out.index) == ["A", "B"]
        assert_allclose(out.to_numpy(), [1.0, 3.0])
        top = maximum_acquisition_price(np.array([[100.0], [200.0]]), [10.0, 20.0], 5.0)
        assert top.shape == (2, 2)
        assert top[1, 1] == pytest.approx(225.0)
        s = maximum_acquisition_price(price, 1.0, 2.0, synergy_needs_target=False)
        assert list(s.index) == ["A", "B"]
        assert_allclose(s.to_numpy(), [3.5, 5.0])

    def test_series_keeps_index(self):
        # Two Series are matched by label (pandas aligns them by an outer join).
        price = pd.Series({"NCR": 110.0, "DEC": 55.58})
        before = pd.Series({"DEC": 30.0, "NCR": 55.0})
        out = acquisition_premium(price, before, relative=True)
        assert isinstance(out, pd.Series)
        assert sorted(out.index) == ["DEC", "NCR"]
        assert out["NCR"] == pytest.approx(1.0)
        assert out["DEC"] == pytest.approx(55.58 / 30.0 - 1.0)
        same = acquisition_premium(price, 50.0)
        assert list(same.index) == ["NCR", "DEC"]

    def test_broadcasting(self):
        out = maximum_acquisition_premium(np.array([[100.0], [120.0]]), [75.0, 100.0])
        assert out.shape == (2, 2)
        assert out[1, 1] == pytest.approx(0.2)

    def test_nonpositive_market_price_raises(self):
        with pytest.raises(ValueError, match="market_price"):
            maximum_acquisition_premium(100.0, 0.0)
        with pytest.raises(ValueError, match="market_price"):
            acquisition_premium(100.0, -1.0, relative=True)

    def test_nonpositive_market_price_nan_policy(self):
        with iv.config_context(invalid="nan"):
            out = maximum_acquisition_premium(100.0, np.array([50.0, 0.0]))
        assert out[0] == pytest.approx(1.0)
        assert np.isnan(out[1])

    def test_nonpositive_market_price_warn_policy(self):
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = acquisition_premium(10.0, 0.0, relative=True)
        assert np.isnan(out)


class TestAcquisitionDCF:
    @pytest.mark.book
    def test_digital_status_quo(self):
        # Illustration 25.1, pp. 975-976 (Russian ed.). The printed cost of
        # capital 11.59 % is 12.325 % (0.9) + 5 % (0.1) = 11.5925 %.
        res = digital_status_quo()
        p = res.projection
        assert_allclose(
            p["ebit_after_tax"], [265.51, 281.44, 298.33, 316.23, 335.20], atol=0.005
        )
        assert_allclose(p["net_capex"], [14.84, 15.73, 16.67, 17.67, 18.74], atol=0.005)
        assert_allclose(
            p["change_in_working_capital"],
            [117.41, 124.46, 131.93, 139.84, 148.23],
            atol=0.005,
        )
        assert_allclose(
            p["cash_flow"], [133.26, 141.25, 149.73, 158.71, 168.24], atol=0.005
        )
        # The book's year-5 present value (1,667.47) includes the terminal value.
        assert_allclose(
            p["present_value"][:4], [119.42, 113.43, 107.75, 102.35], atol=0.005
        )
        assert p["present_value"].iloc[-1] + res.pv_terminal_value == pytest.approx(
            1667.47, abs=0.005
        )
        term = res.terminal_year
        assert term["ebit_after_tax"] == pytest.approx(351.96, abs=0.005)
        assert term["net_capex"] == pytest.approx(64.78, abs=0.005)
        assert term["change_in_working_capital"] == pytest.approx(130.94, abs=0.005)
        assert res.terminal_cash_flow == pytest.approx(156.25, abs=0.005)
        assert res.terminal_value == pytest.approx(2717.35, abs=0.005)
        assert res.value == pytest.approx(2110.41, abs=0.005)

    @pytest.mark.book
    def test_digital_first_year_cash_flow_footnote(self):
        # Footnote to illustration 25.1, p. 976 (Russian ed.):
        # FCFF1 = 391.38 (1 - 0.36)(1.06) - (475 - 461)(1.06)
        #         - 13 046 (0.06)(0.15) = 133.26.
        res = digital_status_quo()
        assert res.projection["cash_flow"].iloc[0] == pytest.approx(133.26, abs=0.005)

    @pytest.mark.book
    def test_digital_optimally_managed(self):
        # Illustration 25.2, pp. 977-978 (Russian ed.). Unlevered beta
        # 1.15 / [1 + 0.64 (0.1/0.9)] = 1.07, relevered at D/E = 25 %:
        # 1.2454, printed and used as 1.25.
        bu = unlever_beta(1.15, 0.10 / 0.90, 0.36)
        assert bu == pytest.approx(1.07, abs=0.005)
        assert lever_beta(bu, 0.25, 0.36) == pytest.approx(1.25, abs=0.005)
        res = digital_optimal()
        p = res.projection
        assert_allclose(
            p["ebit_after_tax"], [367.38, 404.11, 444.52, 488.98, 537.87], atol=0.005
        )
        assert_allclose(p["net_capex"], [15.40, 16.94, 18.63, 20.50, 22.55], atol=0.005)
        assert_allclose(
            p["change_in_working_capital"],
            [195.69, 215.26, 236.78, 260.46, 286.51],
            atol=0.005,
        )
        assert_allclose(
            p["cash_flow"], [156.29, 171.91, 189.11, 208.02, 228.82], atol=0.005
        )
        assert_allclose(
            p["present_value"][:4], [140.36, 138.65, 136.97, 135.31], atol=0.005
        )
        assert p["present_value"].iloc[-1] + res.pv_terminal_value == pytest.approx(
            3980.29, abs=0.005
        )
        term = res.terminal_year
        assert term["ebit_after_tax"] == pytest.approx(564.77, abs=0.005)
        assert term["net_capex"] == pytest.approx(77.96, abs=0.005)
        assert term["change_in_working_capital"] == pytest.approx(157.58, abs=0.005)
        assert res.terminal_cash_flow == pytest.approx(329.23, abs=0.005)
        assert res.terminal_value == pytest.approx(6584.62, abs=0.005)
        assert res.value == pytest.approx(4531.59, abs=0.005)

    @pytest.mark.book
    def test_compaq_stand_alone(self):
        # Illustration 25.3, pp. 980-981 (Russian ed.).
        res = compaq()
        p = res.projection
        assert_allclose(
            p["ebit_after_tax"],
            [2102.85, 2313.13, 2544.45, 2798.89, 3078.78],
            atol=0.005,
        )
        assert_allclose(
            p["net_capex"], [202.40, 222.64, 244.90, 269.39, 296.33], atol=0.005
        )
        assert_allclose(
            p["change_in_working_capital"],
            [382.26, 420.49, 462.53, 508.79, 559.67],
            atol=0.005,
        )
        assert_allclose(
            p["cash_flow"], [1518.19, 1670.01, 1837.01, 2020.71, 2222.78], atol=0.005
        )
        assert_allclose(
            p["present_value"][:4], [1354.47, 1329.24, 1304.49, 1280.19], atol=0.005
        )
        assert p["present_value"].iloc[-1] + res.pv_terminal_value == pytest.approx(
            33_278.53, abs=0.005
        )
        # The terminal-year row prints "92,16307,82": net capex 92.16 and
        # change in working capital 307.82 run together.
        term = res.terminal_year
        assert term["ebit_after_tax"] == pytest.approx(3232.72, abs=0.005)
        assert term["net_capex"] == pytest.approx(92.16, abs=0.005)
        assert term["change_in_working_capital"] == pytest.approx(307.82, abs=0.005)
        assert res.terminal_cash_flow == pytest.approx(2832.74, abs=0.005)
        assert res.terminal_value == pytest.approx(56_654.81, abs=0.005)
        assert res.value == pytest.approx(38_546.91, abs=0.005)

    @pytest.mark.book
    def test_combined_firm_with_synergy(self):
        # Illustration 25.3, pp. 981-982 (Russian ed.).
        res = combined_with_synergy()
        p = res.projection
        assert_allclose(
            p["ebit_after_tax"],
            [2552.28, 2820.27, 3116.40, 3443.63, 3805.21],
            atol=0.005,
        )
        assert_allclose(
            p["net_capex"], [218.79, 241.76, 267.15, 295.20, 326.19], atol=0.005
        )
        assert_allclose(
            p["change_in_working_capital"],
            [606.85, 670.57, 740.98, 818.78, 904.75],
            atol=0.005,
        )
        assert_allclose(
            p["cash_flow"], [1726.65, 1907.95, 2108.28, 2329.65, 2574.26], atol=0.005
        )
        assert_allclose(
            p["present_value"][:4], [1541.95, 1521.59, 1501.50, 1481.68], atol=0.005
        )
        assert p["present_value"].iloc[-1] + res.pv_terminal_value == pytest.approx(
            39_463.87, abs=0.005
        )
        term = res.terminal_year
        assert term["ebit_after_tax"] == pytest.approx(3995.47, abs=0.005)
        assert term["net_capex"] == pytest.approx(174.02, abs=0.005)
        assert term["change_in_working_capital"] == pytest.approx(476.07, abs=0.005)
        assert res.terminal_cash_flow == pytest.approx(3345.38, abs=0.005)
        assert res.terminal_value == pytest.approx(66_907.52, abs=0.005)
        assert res.value == pytest.approx(45_510.58, abs=0.005)

    def test_value_is_sum_of_present_values(self):
        res = compaq()
        assert res.value == pytest.approx(
            res.projection["present_value"].sum() + res.pv_terminal_value
        )
        assert res.pv_cash_flows == pytest.approx(res.projection["present_value"].sum())
        assert isinstance(res, iv.dcf.DCFResult)

    @given(
        st.floats(10.0, 1000.0),
        st.floats(0.0, 0.5),
        st.floats(100.0, 10_000.0),
        st.floats(1.0, 200.0),
        st.floats(1.0, 2.0),
        st.floats(0.0, 0.3),
        st.floats(0.0, 0.06),
        st.integers(1, 10),
        st.floats(0.01, 0.10),
    )
    def test_collapses_to_growing_perpetuity(
        self, ebit, t, rev, dep, ratio, wc, g, n, spread
    ):
        # When growth and the cost of capital never change and capital
        # spending is already at its stable multiple of depreciation, the
        # cash flow grows at g from year 1 and the value is FCFF1 / (k - g).
        k = g + spread
        res = acquisition_dcf(ebit, t, rev, ratio * dep, dep, wc, g, n, k, g, k, ratio)
        fcff1 = (ebit * (1 - t) - (ratio - 1) * dep - wc * rev * g / (1 + g)) * (1 + g)
        assert res.value == pytest.approx(fcff1 / (k - g), rel=1e-9, abs=1e-6)

    def test_stable_rate_not_above_growth_raises(self):
        with pytest.raises(ValueError, match="stable_cost_of_capital"):
            acquisition_dcf(
                100.0, 0.3, 1000.0, 50.0, 40.0, 0.1, 0.05, 5, 0.1, 0.05, 0.05, 1.1
            )

    def test_stable_rate_nan_policy(self):
        with iv.config_context(invalid="nan"):
            res = acquisition_dcf(
                100.0, 0.3, 1000.0, 50.0, 40.0, 0.1, 0.05, 5, 0.1, 0.06, 0.05, 1.1
            )
        assert np.isnan(res.value)
        assert np.isnan(res.terminal_value)
        assert np.isfinite(res.pv_cash_flows)

    def test_stable_rate_warn_policy(self):
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = acquisition_dcf(
                100.0, 0.3, 1000.0, 50.0, 40.0, 0.1, 0.05, 5, 0.1, 0.06, 0.05, 1.1
            )
        assert np.isnan(res.value)

    @pytest.mark.parametrize("n_years", [0, -1, 2.5])
    def test_bad_n_years(self, n_years):
        with pytest.raises(ValueError, match="n_years"):
            acquisition_dcf(
                100.0, 0.3, 1000.0, 50.0, 40.0, 0.1, 0.05, n_years, 0.1, 0.03, 0.09, 1.1
            )

    def test_array_input_rejected(self):
        with pytest.raises(TypeError, match="base_ebit"):
            acquisition_dcf(
                [100.0, 200.0],
                0.3,
                1000.0,
                50.0,
                40.0,
                0.1,
                0.05,
                5,
                0.1,
                0.03,
                0.09,
                1.1,
            )


class TestControl:
    @pytest.mark.book
    def test_digital_value_of_control(self):
        # Illustration 25.2, p. 978 (Russian ed.): 4,531.59 - 2,110.41.
        assert control_value(4531.59, 2110.41) == pytest.approx(2421.18, abs=0.005)
        # The same from the two valuations, unrounded: 2,421.17.
        diff = control_value(digital_optimal().value, digital_status_quo().value)
        assert diff == pytest.approx(2421.18, abs=0.011)

    def test_probability_of_management_change(self):
        assert control_value(
            4531.59, 2110.41, probability_of_management_change=0.5
        ) == (pytest.approx(1210.59, abs=0.005))
        assert control_value(100.0, 80.0, probability_of_management_change=0.0) == 0.0

    def test_series_keeps_index(self):
        optimal = pd.Series({"a": 120.0, "b": 90.0})
        out = control_value(optimal, 80.0, probability_of_management_change=[0.5, 1.0])
        assert list(out.index) == ["a", "b"]
        assert_allclose(out.to_numpy(), [20.0, 10.0])

    def test_probability_outside_unit_interval_raises(self):
        with pytest.raises(ValueError, match="probability_of_management_change"):
            control_value(120.0, 100.0, probability_of_management_change=1.5)

    def test_probability_nan_policy(self):
        with iv.config_context(invalid="nan"):
            out = control_value(
                120.0, 100.0, probability_of_management_change=np.array([0.5, -0.1])
            )
        assert out[0] == pytest.approx(10.0)
        assert np.isnan(out[1])

    def test_probability_warn_policy(self):
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = control_value(120.0, 100.0, probability_of_management_change=2.0)
        assert np.isnan(out)


class TestSynergy:
    @pytest.mark.book
    def test_compaq_digital_synergy(self):
        # Illustration 25.3, p. 982 (Russian ed.): 45,510.58 - 43,078.50.
        # The book prints 2,422.08, a misprint for 2,432.08: table 25.5 and
        # illustration 25.5 add the synergy to the status quo value and the
        # value of control and get $6,964 million = 2,110 + 2,421 + 2,432.
        assert synergy_value(45_510.58, 38_546.91, 4531.59) == pytest.approx(
            2432.08, abs=0.005
        )
        assert_allclose(38_546.91 + 4531.59, 43_078.50, atol=0.005)

    @pytest.mark.book
    def test_synergy_from_the_models(self):
        # From the unrounded values of the three valuations: 2,432.0855 (the
        # book subtracts values rounded to cents, 2,432.08 once corrected).
        syn = synergy_value(
            combined_with_synergy().value, compaq().value, digital_optimal().value
        )
        assert syn == pytest.approx(2432.09, abs=0.005)

    @pytest.mark.book
    def test_delayed_synergy(self):
        # Illustration 25.3, p. 982 (Russian ed.): synergy that takes three
        # years to appear, $2,422 million / 1.1198^3 = $1,724.86 million.
        # (With the corrected synergy of $2,432.08 million: $1,732.03.)
        assert delayed_synergy_value(2422.0, 0.1198, 3) == pytest.approx(
            1724.86, abs=0.005
        )
        assert delayed_synergy_value(2432.08, 0.1198, 3) == pytest.approx(
            1732.03, abs=0.005
        )

    @pytest.mark.book
    def test_combined_operating_margin(self):
        # Illustration 25.3, p. 981 (Russian ed.): (2,987 + 522) / (25,484 +
        # 13,046) = 9.11 %; with $100 million of savings 3,609 / 38,530 =
        # 9.367 %, printed as 9.36 % (truncated instead of rounded).
        assert combined_operating_margin([2987.0, 522.0], [25_484.0, 13_046.0]) == (
            pytest.approx(0.0911, abs=5e-5)
        )
        with_savings = combined_operating_margin(
            [2987.0, 522.0], [25_484.0, 13_046.0], cost_savings=100.0
        )
        assert with_savings == pytest.approx(0.09367, abs=5e-6)

    @pytest.mark.book
    def test_combined_beta(self):
        # Illustration 25.3, p. 981 (Russian ed.): unlevered betas 1.07
        # (Digital, $4.5 billion) and 1.17 (Compaq, $38.6 billion) average
        # 1.16; relevered at the combined D/E of 13.64 %: 1.26. (Reuses
        # investval.cost_of_capital.bottom_up_beta.)
        assert unlever_beta(1.25, 0.10 / 0.90, 0.36) == pytest.approx(1.17, abs=0.005)
        res = bottom_up_beta([1.07, 1.17], [4.5, 38.6], 0.1364, 0.36)
        assert res.unlevered_beta == pytest.approx(1.16, abs=0.005)
        assert res.levered_beta == pytest.approx(1.26, abs=0.005)
        assert capm_cost_of_equity(RF, 1.26, ERP) == pytest.approx(0.1293, abs=5e-5)
        assert wacc(0.1293, 0.05, 0.0, 0.12) == pytest.approx(0.1198, abs=5e-5)

    @pytest.mark.book
    def test_maximum_price_for_digital(self):
        # Table 25.5 and illustration 25.5, pp. 996-997 (Russian ed.): status
        # quo $2,110 million + control $2,421 million + synergy = $6,964
        # million (with the synergy of $2,432.08 million; see above).
        top = maximum_acquisition_price(2110.41, 2421.18, 2432.08)
        assert top == pytest.approx(6964.0, abs=0.5)
        # Synergy created by the acquirer alone is not paid for (table 25.2).
        assert maximum_acquisition_price(
            2110.41, 2421.18, 2432.08, synergy_needs_target=False
        ) == pytest.approx(4531.59)

    def test_market_implied_synergy(self):
        # Problem 5, p. 1008 (Russian ed.), Aetna and U.S. Healthcare: prices
        # $57 -> $52.50 (400 million shares) and $31 -> $37.50 (50 million).
        out = market_implied_synergy([57.0, 31.0], [52.5, 37.5], [400.0, 50.0])
        assert out == pytest.approx(-1475.0)

    def test_market_implied_synergy_dataframe(self):
        before = pd.DataFrame(
            {"A": [57.0, 57.0], "B": [31.0, 31.0]}, index=["day0", "day1"]
        )
        after = pd.DataFrame(
            {"A": [52.5, 58.0], "B": [37.5, 31.0]}, index=["day0", "day1"]
        )
        out = market_implied_synergy(before, after, [400.0, 50.0])
        assert list(out.index) == ["day0", "day1"]
        assert_allclose(out.to_numpy(), [-1475.0, 400.0])

    @given(
        st.floats(10.0, 1e4),
        st.floats(0.0, 1e4),
        st.floats(10.0, 1e4),
        st.floats(0.0, 1e4),
    )
    def test_ceiling_is_combined_value_less_acquirer(
        self, status_quo, gain, acquirer, extra
    ):
        # Paying status quo + control + synergy hands the target's holders
        # all of the combined value beyond the acquirer's stand-alone value.
        optimal = status_quo + gain
        combined = acquirer + optimal + extra
        top = maximum_acquisition_price(
            status_quo,
            control_value(optimal, status_quo),
            synergy_value(combined, acquirer, optimal),
        )
        assert top == pytest.approx(combined - acquirer, rel=1e-9, abs=1e-6)

    def test_kinds(self):
        out = synergy_value(np.array([110.0, 120.0]), 60.0, [40.0, 50.0])
        assert_allclose(out, [10.0, 10.0])
        s = delayed_synergy_value(pd.Series({"x": 100.0, "y": 50.0}), 0.10, [1, 2])
        assert list(s.index) == ["x", "y"]
        assert s["x"] == pytest.approx(100 / 1.1)

    def test_combined_margin_needs_positive_revenue(self):
        with pytest.raises(ValueError, match="revenue"):
            combined_operating_margin([10.0, 5.0], [0.0, 0.0])
        with iv.config_context(invalid="nan"):
            out = combined_operating_margin(
                [[10.0, 5.0], [1.0, 1.0]], [[0.0, 0.0], [5.0, 5.0]]
            )
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(0.2)

    def test_combined_margin_warn_policy(self):
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = combined_operating_margin([10.0], [-5.0])
        assert np.isnan(out)

    def test_delayed_synergy_rate_domain(self):
        with pytest.raises(ValueError, match="greater than -1"):
            delayed_synergy_value(100.0, -1.0, 2)


# ---------------------------------------------------------------------------
# Lube & Auto and Dalton Motors, tables 25.3 and 25.4, pp. 983-989
# (Russian ed.): Treasury rate 7 %, risk premium 5.5 %, after-tax costs of
# debt given.
# ---------------------------------------------------------------------------
YEARS = np.arange(1, 6)
LUBE_FCFF = 100.0 * 1.2**YEARS
DALTON_FCFF = 200.0 * 1.1**YEARS
LUBE_K = wacc(capm_cost_of_equity(0.07, 1.2, 0.055), 0.06, 0.0, 0.30)
LUBE_K_STABLE = wacc(capm_cost_of_equity(0.07, 1.0, 0.055), 0.06, 0.0, 0.30)
DALTON_K = wacc(capm_cost_of_equity(0.07, 1.0, 0.055), 0.054, 0.0, 0.30)
LUBE_TV = LUBE_FCFF[-1] * 1.06 / (LUBE_K_STABLE - 0.06)
DALTON_TV = DALTON_FCFF[-1] * 1.06 / (DALTON_K - 0.06)


def merger() -> CombinedFirmResult:
    return combined_firm_value(
        np.column_stack([LUBE_FCFF, DALTON_FCFF]),
        [LUBE_K, DALTON_K],
        [LUBE_TV, DALTON_TV],
        stable_discount_rates=[LUBE_K_STABLE, DALTON_K],
    )


class TestDiversification:
    @pytest.mark.book
    def test_stand_alone_inputs(self):
        # Table 25.3, p. 984 (Russian ed.).
        assert_allclose(
            [LUBE_K, LUBE_K_STABLE, DALTON_K], [0.1132, 0.1055, 0.1037], atol=5e-5
        )
        assert_allclose(LUBE_FCFF, [120.0, 144.0, 172.80, 207.36, 248.83], atol=0.005)
        assert_allclose(DALTON_FCFF, [220.0, 242.0, 266.20, 292.82, 322.10], atol=0.005)
        assert_allclose([LUBE_TV, DALTON_TV], [5796.97, 7813.00], atol=0.005)

    @pytest.mark.book
    def test_combined_firm_table_25_3(self):
        # Table 25.3, p. 984 (Russian ed.): the combined cost of capital is
        # the value-weighted average of the two, and it drifts as the
        # relative values change; the combined value is the sum.
        res = merger()
        assert_allclose(res.stand_alone_values, [4020.91, 5760.47], atol=0.005)
        assert_allclose(
            res.projection["discount_rate"],
            [0.1076, 0.1076, 0.1077, 0.1077, 0.1077],
            atol=5e-5,
        )
        assert res.stable_discount_rate == pytest.approx(0.1045, abs=5e-5)
        assert_allclose(
            res.projection["cash_flow"],
            [340.0, 386.0, 439.0, 500.18, 570.93],
            atol=0.005,
        )
        assert res.terminal_value == pytest.approx(13_609.97, abs=0.005)
        assert res.value == pytest.approx(9781.38, abs=0.005)
        assert res.value == pytest.approx(res.stand_alone_values.sum())

    @pytest.mark.book
    def test_combined_costs_of_equity_and_debt(self):
        # Table 25.3, p. 984 (Russian ed.): combined cost of equity 12.95 %,
        # cost of debt 5.65 %, cost of capital 10.76 % in year 1.
        values = merger().stand_alone_values
        res = combined_cost_of_capital(
            [
                capm_cost_of_equity(0.07, 1.2, 0.055),
                capm_cost_of_equity(0.07, 1.0, 0.055),
            ],
            [0.06, 0.054],
            0.0,
            0.7 * values,
            0.3 * values,
        )
        assert isinstance(res, CombinedCostOfCapitalResult)
        assert res.cost_of_equity == pytest.approx(0.1295, abs=5e-5)
        assert res.cost_of_debt == pytest.approx(0.0565, abs=5e-5)
        assert res.debt_to_capital == pytest.approx(0.30)
        assert res.cost_of_capital == pytest.approx(0.1076, abs=5e-5)
        assert_allclose(res.value_weights, values / values.sum())

    @pytest.mark.book
    def test_debt_capacity_table_25_4(self):
        # Table 25.4, pp. 988-989 (Russian ed.): the combined firm borrows
        # 40 % of capital; beta 1.21, the same cost of debt (5.65 %, the
        # value-weighted 5.6466 % unrounded); the stable beta stays 1.
        values = merger().stand_alone_values
        kd = combined_cost_of_capital(
            [0.136, 0.125], [0.06, 0.054], 0.0, 0.7 * values, 0.3 * values
        ).cost_of_debt
        k = wacc(capm_cost_of_equity(0.07, 1.21, 0.055), kd, 0.0, 0.40)
        k_stable = wacc(capm_cost_of_equity(0.07, 1.00, 0.055), kd, 0.0, 0.40)
        assert capm_cost_of_equity(0.07, 1.21, 0.055) == pytest.approx(0.1366, abs=1e-4)
        assert k == pytest.approx(0.1045, abs=5e-5)
        assert k_stable == pytest.approx(0.0976, abs=5e-5)
        flows = LUBE_FCFF + DALTON_FCFF
        tv = flows[-1] * 1.06 / (k_stable - 0.06)
        assert tv == pytest.approx(16_101.22, abs=0.005)
        # Printed 11,429.35. Discounting at the printed 10.45 % gives
        # 11,429.08; the unrounded 10.4517 % gives 11,428.27 (the book mixes
        # rounded and unrounded rates).
        value = discount_cash_flows(flows, k, terminal_value=tv).value
        assert value == pytest.approx(11_428.27, abs=0.005)
        assert value == pytest.approx(11_429.35, rel=1e-4)

    @given(
        st.lists(
            st.tuples(
                st.floats(0.0, 500.0), st.floats(0.0, 500.0), st.floats(0.0, 300.0)
            ),
            min_size=1,
            max_size=6,
        ),
        st.tuples(st.floats(0.02, 0.2), st.floats(0.02, 0.2), st.floats(0.02, 0.2)),
        st.tuples(
            st.floats(100.0, 5000.0), st.floats(100.0, 5000.0), st.floats(100.0, 5000.0)
        ),
    )
    def test_diversification_adds_no_value(self, flows, rates, tvs):
        # The value of the combined firm, discounted at the value-weighted
        # cost of capital of each year, is the sum of the stand-alone values.
        cf = np.array(flows)
        res = combined_firm_value(cf, list(rates), list(tvs))
        expected = sum(
            discount_cash_flows(cf[:, j], rates[j], terminal_value=tvs[j]).value
            for j in range(3)
        )
        assert res.value == pytest.approx(expected, rel=1e-9)

    def test_dataframe_keeps_labels(self):
        flows = pd.DataFrame(
            {"Lube & Auto": LUBE_FCFF, "Dalton": DALTON_FCFF},
            index=pd.Index(range(2026, 2031), name="year"),
        )
        rates = pd.Series({"Dalton": DALTON_K, "Lube & Auto": LUBE_K})
        tvs = pd.Series({"Lube & Auto": LUBE_TV, "Dalton": DALTON_TV})
        res = combined_firm_value(flows, rates, tvs)
        assert list(res.projection.index) == list(range(2026, 2031))
        assert list(res.stand_alone_values.index) == ["Lube & Auto", "Dalton"]
        assert res.stand_alone_values["Lube & Auto"] == pytest.approx(
            4020.91, abs=0.005
        )
        assert list(res.weights.columns) == ["Lube & Auto", "Dalton"]
        assert_allclose(res.weights.sum(axis=1), 1.0)
        assert np.isnan(res.stable_discount_rate)

    def test_combined_cost_of_capital_dataframe(self):
        equity = pd.DataFrame({"A": [70.0, 80.0], "B": [70.0, 60.0]}, index=[1, 2])
        debt = pd.DataFrame({"A": [30.0, 30.0], "B": [30.0, 30.0]}, index=[1, 2])
        res = combined_cost_of_capital([0.12, 0.10], [0.05, 0.05], 0.0, equity, debt)
        assert list(res.cost_of_equity.index) == [1, 2]
        assert res.cost_of_equity[1] == pytest.approx(0.11)
        assert res.cost_of_equity[2] == pytest.approx((80 * 0.12 + 60 * 0.10) / 140)
        assert res.debt_to_capital[2] == pytest.approx(60 / 200)

    def test_combined_cost_of_capital_broadcasts(self):
        res = combined_cost_of_capital(
            [0.12, 0.10], [0.06, 0.05], [[0.0], [0.4]], [70.0, 70.0], [30.0, 30.0]
        )
        assert np.shape(res.cost_of_capital) == (2,)
        assert res.cost_of_capital[1] == pytest.approx(0.7 * 0.11 + 0.3 * 0.055 * 0.6)

    def test_combined_cost_of_capital_needs_positive_capital(self):
        with pytest.raises(ValueError, match="equity"):
            combined_cost_of_capital(
                [0.1, 0.1], [0.05, 0.05], 0.0, [0.0, 0.0], [1.0, 1.0]
            )
        with iv.config_context(invalid="nan"):
            res = combined_cost_of_capital(
                [0.1, 0.1],
                [0.05, 0.05],
                0.0,
                [[0.0, 0.0], [5.0, 5.0]],
                [[1.0, 1.0], [5.0, 5.0]],
            )
        assert np.isnan(res.cost_of_capital[0])
        assert res.cost_of_capital[1] == pytest.approx(0.075)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            combined_cost_of_capital([0.1], [0.05], 0.0, [-1.0], [1.0])

    def test_combined_firm_shape_errors(self):
        with pytest.raises(ValueError, match="terminal_values"):
            combined_firm_value(np.ones((3, 2)), 0.1, [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="cash_flows"):
            combined_firm_value(np.ones(3), 0.1, [1.0])

    def test_combined_firm_rate_domain(self):
        with pytest.raises(ValueError, match="greater than -1"):
            combined_firm_value(np.ones((3, 2)), [-1.0, 0.1], [1.0, 1.0])


# ---------------------------------------------------------------------------
# Congoleum Inc., illustrations 25.4 and 25.6, pp. 986 and 1002-1004
# (Russian ed.).
# ---------------------------------------------------------------------------
DEPRECIATION_BEFORE = pd.Series(
    [8.00, 8.80, 9.68, 10.65, 11.71, 12.65, 13.66, 14.75, 15.94, 17.21],
    index=pd.Index(range(1980, 1990), name="year"),
)
DEPRECIATION_AFTER = pd.Series(
    [35.51, 36.26, 37.07, 37.95, 21.23, 17.50, 16.00, 14.75, 15.94, 17.21],
    index=pd.Index(range(1980, 1990), name="year"),
)


class TestTaxBenefits:
    @pytest.mark.book
    def test_congoleum_step_up(self):
        # Illustration 25.4, p. 986 (Russian ed.): tax rate 48 %, cost of
        # capital 14.5 %.
        res = step_up_tax_benefit(DEPRECIATION_BEFORE, DEPRECIATION_AFTER, 0.48, 0.145)
        assert isinstance(res, TaxBenefitResult)
        s = res.schedule
        assert list(s.index) == list(range(1980, 1990))
        assert_allclose(
            s["change_in_depreciation"][:7],
            [27.51, 27.46, 27.39, 27.30, 9.52, 4.85, 2.34],
            atol=0.005,
        )
        assert_allclose(
            s["tax_savings"][:7],
            [13.20, 13.18, 13.15, 13.10, 4.57, 2.33, 1.12],
            atol=0.005,
        )
        # 1986: 1.1232 / 1.145^7 = 0.4353; the book prints 0.43 after
        # discounting the rounded saving 1.12.
        assert_allclose(
            s["present_value"][:6], [11.53, 10.05, 8.76, 7.62, 2.32, 1.03], atol=0.005
        )
        assert s["present_value"].iloc[6] == pytest.approx(0.43, abs=0.006)
        assert s["change_in_depreciation"].sum() == pytest.approx(126.37, abs=0.005)
        assert res.total_tax_savings == pytest.approx(60.66, abs=0.005)
        assert res.value == pytest.approx(41.76, abs=0.005)
        # "10 % of the total price" of about $400 million.
        assert res.value / 400.0 == pytest.approx(0.10, abs=0.005)

    def test_step_up_arrays_and_scalar_rate(self):
        res = step_up_tax_benefit([0.0, 0.0], [10.0, 10.0], 0.4, 0.10)
        assert res.value == pytest.approx(4 / 1.1 + 4 / 1.21)
        assert list(res.schedule.index) == [1, 2]

    def test_step_up_lengths_must_match(self):
        with pytest.raises(ValueError, match="same length"):
            step_up_tax_benefit([1.0, 2.0], [1.0, 2.0, 3.0], 0.4, 0.1)

    def test_step_up_tax_rate_domain(self):
        with pytest.raises(ValueError, match="tax_rate"):
            step_up_tax_benefit([1.0], [2.0], 1.5, 0.1)
        with iv.config_context(invalid="nan"):
            res = step_up_tax_benefit([1.0], [2.0], -0.1, 0.1)
        assert np.isnan(res.value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            step_up_tax_benefit([1.0], [2.0], 2.0, 0.1)

    def test_nol_used_at_once(self):
        # Problem 6, p. 1008 (Russian ed.): a $2 billion NOL used against $3
        # billion of taxable income at 40 %, discounted at 12 %.
        res = nol_tax_benefit(2000.0, [3000.0], 0.40, 0.12)
        assert res.total_tax_savings == pytest.approx(800.0)
        assert res.value == pytest.approx(800.0 / 1.12)
        assert res.schedule["ending_nol"].iloc[-1] == pytest.approx(0.0)

    def test_nol_loss_years_shelter_nothing(self):
        res = nol_tax_benefit(100.0, [-50.0, 80.0], 0.3, 0.1)
        assert_allclose(res.schedule["nol_used"], [0.0, 80.0])
        assert res.schedule["ending_nol"].iloc[-1] == pytest.approx(20.0)

    def test_nol_with_annual_limit(self):
        # The same NOL when only $200 million a year may be deducted for four
        # years: 80 a year, the rest of the NOL is never used.
        res = nol_tax_benefit(2000.0, [3000.0] * 4, 0.40, 0.12, annual_limit=200.0)
        assert_allclose(res.schedule["nol_used"], [200.0] * 4)
        assert res.value == pytest.approx(80 * (1 - 1.12**-4) / 0.12)
        assert res.schedule["ending_nol"].iloc[-1] == pytest.approx(1200.0)

    @given(
        st.floats(0.0, 5000.0),
        st.lists(st.floats(0.0, 2000.0), min_size=1, max_size=8),
        st.floats(0.0, 0.5),
    )
    def test_nol_savings_match_tax_schedule(self, nol, income, t):
        # Without a limit and with taxable income every year, the savings are
        # those of the carryforward schedule of
        # investval.cashflows.taxes_with_nol.
        res = nol_tax_benefit(nol, income, t, 0.10)
        ref = taxes_with_nol(income, nol, t)
        assert_allclose(
            res.schedule["tax_savings"], ref.schedule["tax_savings"], atol=1e-9
        )

    def test_nol_series_income(self):
        income = pd.Series([100.0, 300.0], index=pd.Index([2027, 2028], name="year"))
        res = nol_tax_benefit(250.0, income, 0.25, 0.08)
        assert list(res.schedule.index) == [2027, 2028]
        assert_allclose(res.schedule["nol_used"], [100.0, 150.0])

    def test_nol_domain(self):
        with pytest.raises(ValueError, match="nol"):
            nol_tax_benefit(-1.0, [10.0], 0.3, 0.1)
        with pytest.raises(ValueError, match="annual_limit"):
            nol_tax_benefit(10.0, [10.0], 0.3, 0.1, annual_limit=-5.0)
        with iv.config_context(invalid="nan"):
            res = nol_tax_benefit(-1.0, [10.0], 0.3, 0.1)
        assert np.isnan(res.value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = nol_tax_benefit(10.0, [10.0], 1.3, 0.1)
        assert np.isnan(res.value)


class TestExchangeRatio:
    @pytest.mark.book
    def test_compaq_digital_exchange_ratio(self):
        # Illustration 25.5, pp. 996-997 (Russian ed.): Digital is worth
        # ($6,964 - $1,006) / 146.789 = $40.59 a share; Compaq ($38,546.91
        # - $3,200) / 1,305.76 = $27.07 (printed as $27 and $27.00, but the
        # valuation of the offer uses $27.07). 40.59 / 27.07 = 1.4994,
        # printed 1.50.
        digital = (6964.0 - 1006.0) / 146.789
        compaq_ = (38_546.91 - 3200.0) / 1305.76
        assert digital == pytest.approx(40.59, abs=0.005)
        assert compaq_ == pytest.approx(27.07, abs=0.005)
        assert exchange_ratio(digital, compaq_) == pytest.approx(1.50, abs=0.005)
        assert exchange_ratio(40.59, 27.00) == pytest.approx(1.50, abs=0.005)

    @pytest.mark.book
    def test_value_of_compaq_offer(self):
        # Illustration 25.5, p. 996 (Russian ed.): $30 in cash plus 0.945
        # Compaq shares at $27.07: $55.58, an overpayment of $14.99.
        offer = offer_value_per_share(0.945, 27.07, cash_per_share=30.0)
        assert offer == pytest.approx(55.58, abs=0.005)
        assert offer - 40.59 == pytest.approx(14.99, abs=0.005)

    @given(st.floats(0.1, 1000.0), st.floats(0.1, 1000.0))
    def test_fair_ratio_delivers_target_value(self, target, acquirer):
        ratio = exchange_ratio(target, acquirer)
        assert offer_value_per_share(ratio, acquirer) == pytest.approx(
            target, rel=1e-12
        )

    def test_kinds(self):
        out = exchange_ratio(pd.Series({"x": 40.0, "y": 20.0}), 20.0)
        assert list(out.index) == ["x", "y"]
        assert_allclose(
            offer_value_per_share([1.0, 2.0], np.array([[10.0], [20.0]])),
            [[10.0, 20.0], [20.0, 40.0]],
        )

    def test_domain(self):
        with pytest.raises(ValueError, match="acquirer_value_per_share"):
            exchange_ratio(10.0, 0.0)
        with pytest.raises(ValueError, match="exchange_ratio"):
            offer_value_per_share(-0.5, 10.0)
        with iv.config_context(invalid="nan"):
            out = exchange_ratio(10.0, np.array([5.0, -1.0]))
        assert out[0] == pytest.approx(2.0)
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(offer_value_per_share(-1.0, 10.0))


# Illustration 25.6, pp. 1003-1004 (Russian ed.).
LBO_YEARS = pd.Index(range(1980, 1986), name="year")
LBO_EBIT = np.array([71.69, 90.84, 115.73, 133.15, 137.27, 137.27 * 1.08])
LBO_CAPEX = np.array([15.0, 16.2, 17.5, 18.9, 20.4, 21.62])
LBO_DEPRECIATION = np.array([35.51, 36.26, 37.07, 37.95, 21.93, 21.62])
LBO_WC = np.array([2.0, 14.0, 23.3, 11.2, 12.8, 5.0])
LBO_DEBT = pd.Series([327.10, 309.96, 285.17, 260.62, 236.04, 211.45], index=LBO_YEARS)
LBO_EQUITY = pd.Series(
    [275.39, 319.40, 378.81, 441.91, 504.29, 578.48], index=LBO_YEARS
)
# Average pre-tax rate of the three tranches, 12.5625 % (6.53 % after a 48 %
# tax); 1985 prints an after-tax rate of 5 %.
LBO_KD = np.array([0.125625] * 5 + [0.05 / 0.52])
# The book does not state the unlevered beta. Its betas are consistent with
# one unlevered beta of 1.21496 levered at (debt + preferred) / equity with
# the (1 - t) factor; derive it from the printed 1980 beta.
LBO_BU = 2.02547 / (1 + 0.52 * (327.10 + 26.20) / 275.39)


def lbo_rates() -> LBOCostOfCapitalResult:
    return lbo_cost_of_capital(
        LBO_DEBT,
        LBO_EQUITY,
        LBO_BU,
        0.48,
        0.095,
        0.055,
        LBO_KD,
        preferred=26.20,
        cost_of_preferred=0.135,
    )


class TestLeveragedBuyout:
    @pytest.mark.book
    def test_congoleum_cash_flows(self):
        # Illustration 25.6, p. 1003 (Russian ed.); EBIT grows 8 % in 1985.
        flows = fcff(LBO_EBIT, 0.48, LBO_CAPEX - LBO_DEPRECIATION, LBO_WC)
        assert LBO_EBIT[-1] == pytest.approx(148.25, abs=0.005)
        assert_allclose(flows, [55.79, 53.30, 56.45, 77.09, 60.11, 72.09], atol=0.005)

    @pytest.mark.book
    def test_congoleum_debt_tranches(self):
        # Illustration 25.6, pp. 1002-1003 (Russian ed.): bank loan $125
        # million at 14 % repaid at $16.666 million a year from 1980, senior
        # notes $115 million at 11.25 % ($7.636 million a year from 1981),
        # subordinated notes $92 million at 12.25 % (from 1989). Year-1
        # interest rate 12.5625 %, 6.53 % after taxes. The printed debt path
        # (327.10, 309.96, ...) does not follow from these tranches.
        sched = debt_schedule(
            [125.0, 115.0, 92.0],
            [0.14, 0.1125, 0.1225],
            [16.666, 7.636, 7.636],
            10,
            first_repayment_year=[1, 2, 10],
        )
        assert sched.loc[1, "interest_rate"] == pytest.approx(0.125625)
        assert sched.loc[1, "interest_rate"] * 0.52 == pytest.approx(0.0653, abs=5e-5)
        assert sched.loc[1, "beginning_debt"] == pytest.approx(332.0)
        assert sched.loc[2, "beginning_debt"] == pytest.approx(332.0 - 16.666)
        assert sched.loc[3, "beginning_debt"] == pytest.approx(
            332.0 - 2 * 16.666 - 7.636
        )
        assert sched.loc[8, "repayment"] == pytest.approx(125.0 - 7 * 16.666 + 7.636)
        assert sched.loc[10, "ending_debt"] == pytest.approx(
            115.0 - 9 * 7.636 + 92.0 - 7.636
        )
        assert sched["interest_expense"].iloc[0] == pytest.approx(41.7075)

    @pytest.mark.book
    def test_congoleum_cost_of_capital(self):
        # Illustration 25.6, p. 1004 (Russian ed.).
        res = lbo_rates()
        s = res.schedule
        assert list(s.index) == list(range(1980, 1986))
        assert_allclose(
            s["debt_to_capital"],
            [0.5203, 0.4728, 0.4132, 0.3576, 0.3079, 0.2591],
            atol=5e-5,
        )
        assert_allclose(
            s["equity_to_capital"],
            [0.4380, 0.4872, 0.5489, 0.6064, 0.6579, 0.7088],
            atol=5e-5,
        )
        assert_allclose(
            s["preferred_to_capital"],
            [0.0417, 0.0400, 0.0380, 0.0360, 0.0342, 0.0321],
            atol=5e-5,
        )
        # The unlevered beta is backed out of the rounded 1980 beta, so the
        # 1981 beta differs from the printed 1.87988 in the sixth digit.
        assert_allclose(
            s["levered_beta"],
            [2.02547, 1.87988, 1.73426, 1.62501, 1.54349, 1.4745],
            atol=1e-5,
        )
        assert_allclose(
            s["cost_of_equity"],
            [0.2064, 0.1984, 0.1904, 0.1844, 0.1799, 0.1761],
            atol=5e-5,
        )
        assert_allclose(s["after_tax_cost_of_debt"], [0.0653] * 5 + [0.05], atol=5e-5)
        # The book prints 13.51 % for preferred stock issued at 13.5 %.
        assert_allclose(
            res.cost_of_capital,
            [0.1300, 0.1329, 0.1366, 0.1400, 0.1431, 0.1421],
            atol=5e-5,
        )

    @pytest.mark.book
    def test_congoleum_value_at_printed_rates(self):
        # Illustration 25.6, p. 1004 (Russian ed.): terminal value at the end
        # of 1984 = 72.09 / (0.1421 - 0.08) = $1,161 million (the formula
        # names it k_e; the rate used is the cost of capital); present value
        # $820.21 million against a cost of $470.6 million.
        flows = fcff(LBO_EBIT, 0.48, LBO_CAPEX - LBO_DEPRECIATION, LBO_WC)
        rates = [0.13, 0.1329, 0.1366, 0.14, 0.1431, 0.1421]
        res = lbo_valuation(flows, rates, 0.08, debt=327.10, preferred=26.20)
        assert isinstance(res, LBOResult)
        assert res.terminal_value == pytest.approx(1161.0, abs=0.5)
        assert res.value == pytest.approx(820.21, abs=0.005)
        assert res.value > 470.6
        assert res.equity_value == pytest.approx(820.21 - 327.10 - 26.20, abs=0.005)
        assert res.stable_cost_of_capital == pytest.approx(0.1421)
        # Footnote 3: year 3 is discounted at (1.13)(1.1329)(1.1366).
        assert res.projection["discount_factor"].iloc[2] == pytest.approx(
            1 / (1.13 * 1.1329 * 1.1366)
        )

    @pytest.mark.book
    def test_congoleum_value_end_to_end(self):
        # The same with the unrounded costs of capital: $820.08 million
        # (printed $820.21 million, from the rates rounded to 0.01 %).
        flows = fcff(LBO_EBIT, 0.48, LBO_CAPEX - LBO_DEPRECIATION, LBO_WC)
        res = lbo_valuation(flows, lbo_rates().cost_of_capital, 0.08)
        assert res.terminal_value == pytest.approx(1161.0, abs=0.5)
        assert res.value == pytest.approx(820.08, abs=0.005)
        assert res.value == pytest.approx(820.21, rel=2e-4)
        assert list(res.projection.index) == list(range(1980, 1985))

    @given(
        st.floats(0.0, 3.0),
        st.floats(0.3, 2.0),
        st.floats(0.0, 0.5),
        st.floats(0.0, 0.08),
        st.floats(0.02, 0.2),
    )
    def test_constant_leverage_matches_wacc(self, de, bu, t, rf, kd):
        res = lbo_cost_of_capital([de * 100.0] * 3, [100.0] * 3, bu, t, rf, 0.05, kd)
        ke = capm_cost_of_equity(rf, lever_beta(bu, de, t), 0.05)
        expected = wacc(ke, kd, t, de / (1 + de))
        assert_allclose(res.cost_of_capital, expected, rtol=1e-12, atol=1e-12)

    def test_preferred_without_tax_shield(self):
        res = lbo_cost_of_capital(
            [50.0],
            [100.0],
            1.0,
            0.4,
            0.05,
            0.05,
            0.08,
            preferred=[10.0],
            cost_of_preferred=0.09,
            preferred_as_debt=False,
        )
        assert res.schedule["levered_beta"].iloc[0] == pytest.approx(
            1 + 0.6 * 0.5 + 0.1
        )

    @given(
        st.lists(st.floats(-100.0, 500.0), min_size=2, max_size=8), st.floats(0.03, 0.2)
    )
    def test_valuation_with_constant_rate(self, flows, k):
        g = k - 0.02
        res = lbo_valuation(flows, k, g)
        ref = discount_cash_flows(flows[:-1], k, terminal_value=flows[-1] / (k - g))
        assert res.value == pytest.approx(ref.value, rel=1e-9, abs=1e-9)

    def test_lbo_cost_of_capital_arrays(self):
        res = lbo_cost_of_capital(
            [60.0, 40.0], [40.0, 60.0], 1.0, 0.4, 0.05, 0.05, 0.08
        )
        assert isinstance(res.cost_of_capital, np.ndarray)
        assert list(res.schedule.index) == [1, 2]

    def test_lbo_lengths_must_match(self):
        with pytest.raises(ValueError, match="length"):
            lbo_cost_of_capital(
                [60.0, 40.0], [40.0, 60.0, 70.0], 1.0, 0.4, 0.05, 0.05, 0.08
            )
        with pytest.raises(ValueError, match="length"):
            lbo_valuation([1.0, 2.0, 3.0], [0.1, 0.1], 0.02)
        with pytest.raises(ValueError, match="at least two"):
            lbo_valuation([1.0], 0.1, 0.02)

    def test_lbo_equity_domain(self):
        with pytest.raises(ValueError, match="equity"):
            lbo_cost_of_capital([60.0], [0.0], 1.0, 0.4, 0.05, 0.05, 0.08)
        with iv.config_context(invalid="nan"):
            res = lbo_cost_of_capital(
                [60.0, 60.0], [-1.0, 50.0], 1.0, 0.4, 0.05, 0.05, 0.08
            )
        assert np.isnan(res.cost_of_capital[0])
        assert np.isfinite(res.cost_of_capital[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            lbo_cost_of_capital([60.0], [-1.0], 1.0, 0.4, 0.05, 0.05, 0.08)

    def test_lbo_stable_rate_domain(self):
        with pytest.raises(ValueError, match="stable_growth"):
            lbo_valuation([1.0, 2.0], [0.1, 0.05], 0.05)
        with iv.config_context(invalid="nan"):
            res = lbo_valuation([1.0, 2.0], [0.1, 0.05], 0.06)
        assert np.isnan(res.value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            lbo_valuation([1.0, 2.0], [0.1, 0.05], 0.06)

    def test_debt_schedule_domain(self):
        with pytest.raises(ValueError, match="n_years"):
            debt_schedule(100.0, 0.1, 10.0, 0)
        with pytest.raises(ValueError, match="first_repayment_year"):
            debt_schedule(100.0, 0.1, 10.0, 5, first_repayment_year=0)
        with pytest.raises(ValueError, match="repayment"):
            debt_schedule(100.0, 0.1, -10.0, 5)
        with iv.config_context(invalid="nan"):
            sched = debt_schedule([100.0, -5.0], 0.1, 10.0, 3)
        assert sched["beginning_debt"].isna().all()

    def test_debt_schedule_single_bullet_loan(self):
        sched = debt_schedule(100.0, 0.06, 0.0, 3)
        assert_allclose(sched["ending_debt"], [100.0, 100.0, 100.0])
        assert_allclose(sched["interest_expense"], [6.0, 6.0, 6.0])


def test_public_names_are_documented():
    for name in acq.__all__:
        assert getattr(acq, name).__doc__


# ---------------------------------------------------------------------------
# Regression tests of the finishing round: labels, missing and invalid inputs
# ---------------------------------------------------------------------------
YEARS = pd.Index([1980, 1981], name="year")
REVERSED_YEARS = pd.Index([1981, 1980], name="year")


class TestPerYearInputsMatchedByLabel:
    """Per-year pandas inputs are paired by label, never by position."""

    def test_step_up_tax_rate_by_year(self):
        before = pd.Series([0.0, 0.0], index=YEARS)
        after = pd.Series([10.0, 10.0], index=YEARS)
        tax = pd.Series([0.0, 0.40], index=REVERSED_YEARS)  # 40 % in 1980 only
        res = step_up_tax_benefit(before, after, tax, 0.10)
        assert_allclose(res.schedule["tax_savings"], [4.0, 0.0])
        assert res.value == pytest.approx(4.0 / 1.10)

    def test_step_up_discount_rate_by_year(self):
        before = pd.Series([0.0, 0.0], index=YEARS)
        after = pd.Series([10.0, 10.0], index=YEARS)
        rates = pd.Series([0.50, 0.0], index=REVERSED_YEARS)  # 0 % in 1980
        res = step_up_tax_benefit(before, after, 0.40, rates)
        assert_allclose(res.schedule["discount_factor"], [1.0, 1.0 / 1.5])
        assert res.value == pytest.approx(4.0 + 4.0 / 1.5)

    def test_nol_tax_rate_by_year(self):
        income = pd.Series([50.0, 50.0], index=YEARS)
        tax = pd.Series([0.0, 0.40], index=REVERSED_YEARS)
        res = nol_tax_benefit(100.0, income, tax, 0.10)
        assert_allclose(res.schedule["tax_savings"], [20.0, 0.0])
        assert res.value == pytest.approx(20.0 / 1.10)

    def test_lbo_cost_of_debt_by_year(self):
        debt = pd.Series([50.0, 50.0], index=YEARS)
        equity = pd.Series([100.0, 100.0], index=YEARS)
        cost_of_debt = pd.Series([0.20, 0.05], index=REVERSED_YEARS)
        res = lbo_cost_of_capital(debt, equity, 1.0, 0.0, 0.05, 0.05, cost_of_debt)
        assert_allclose(res.schedule["after_tax_cost_of_debt"], [0.05, 0.20])
        assert list(res.cost_of_capital.index) == [1980, 1981]

    def test_debt_schedule_tranches_by_label(self):
        principal = pd.Series({"bank": 100.0, "notes": 50.0})
        rate = pd.Series({"notes": 0.20, "bank": 0.10})
        sched = debt_schedule(principal, rate, 0.0, 1)
        assert sched["interest_expense"].iloc[0] == pytest.approx(20.0)


class TestRepaidDebt:
    def test_cost_of_capital_is_cost_of_equity_once_debt_is_repaid(self):
        # Once the debt is repaid the schedule has no interest rate (0 / 0);
        # with no debt the cost of capital is the cost of equity.
        sched = debt_schedule(100.0, 0.10, 50.0, 4)
        assert sched["interest_rate"].iloc[2:].isna().all()
        res = lbo_cost_of_capital(
            sched["beginning_debt"],
            [100.0] * 4,
            1.0,
            0.4,
            0.05,
            0.05,
            sched["interest_rate"],
        )
        assert np.isfinite(res.cost_of_capital).all()
        assert_allclose(res.cost_of_capital.iloc[2:], 0.10)
        assert_allclose(res.schedule["cost_of_equity"].iloc[2:], 0.10)

    def test_preferred_with_no_cost_when_there_is_none(self):
        res = lbo_cost_of_capital(
            [50.0], [100.0], 1.0, 0.0, 0.05, 0.05, 0.08, cost_of_preferred=np.nan
        )
        k = (0.05 + 1.5 * 0.05) * 100.0 / 150.0 + 0.08 * 50.0 / 150.0
        assert res.cost_of_capital[0] == pytest.approx(k)

    def test_missing_cost_of_debt_with_debt_propagates(self):
        res = lbo_cost_of_capital([50.0], [100.0], 1.0, 0.4, 0.05, 0.05, np.nan)
        assert np.isnan(res.cost_of_capital[0])

    def test_zero_capital_nan_policy_is_silent(self):
        # No RuntimeWarning (warnings are errors here) for 0 / 0 weights.
        with iv.config_context(invalid="nan"):
            res = lbo_cost_of_capital([0.0], [0.0], 1.0, 0.4, 0.05, 0.05, 0.08)
        assert np.isnan(res.cost_of_capital[0])
        assert np.isnan(res.schedule["debt_to_capital"].iloc[0])


class TestMissingIsNotInvalid:
    def test_lbo_nan_stable_rate_propagates(self):
        res = lbo_valuation([1.0, 2.0], [0.1, np.nan], 0.03)
        assert np.isnan(res.terminal_value)
        assert np.isnan(res.value)

    def test_lbo_nan_stable_growth_propagates(self):
        assert np.isnan(lbo_valuation([1.0, 2.0], [0.1, 0.1], np.nan).value)


class TestFirmAndScenarioInputs:
    """Firm-level inputs are summed over firms before scenario inputs join."""

    def test_margin_firm_series_and_scenario_savings(self):
        ebit = pd.Series({"Compaq": 2987.0, "Digital": 522.0})
        revenue = pd.Series({"Digital": 13_046.0, "Compaq": 25_484.0})
        savings = pd.Series({"none": 0.0, "base": 100.0})
        margin = combined_operating_margin(ebit, revenue, cost_savings=savings)
        assert list(margin.index) == ["none", "base"]
        assert_allclose(margin, [3509.0 / 38_530.0, 3609.0 / 38_530.0])

    def test_margin_scenario_rows_and_scenario_savings(self):
        ebit = pd.DataFrame({"A": [10.0, 12.0], "B": [5.0, 6.0]}, index=["low", "high"])
        revenue = pd.Series({"B": 50.0, "A": 100.0})
        savings = pd.Series({"high": 3.0, "low": 0.0})
        margin = combined_operating_margin(ebit, revenue, cost_savings=savings)
        assert margin["low"] == pytest.approx(15.0 / 150.0)
        assert margin["high"] == pytest.approx(21.0 / 150.0)

    def test_margin_array_firms_and_scenario_savings(self):
        margin = combined_operating_margin(
            [2987.0, 522.0], [25_484.0, 13_046.0], cost_savings=[0.0, 100.0]
        )
        assert_allclose(margin, [3509.0 / 38_530.0, 3609.0 / 38_530.0])


def test_delayed_synergy_negative_delay_is_invalid():
    with pytest.raises(ValueError, match="n_years"):
        delayed_synergy_value(100.0, 0.10, -2)
    with iv.config_context(invalid="nan"):
        assert np.isnan(delayed_synergy_value(100.0, 0.10, -2))
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
        delayed_synergy_value(100.0, 0.10, -2)


@pytest.mark.parametrize("func", [maximum_acquisition_premium, exchange_ratio])
def test_one_invalid_price_blanks_only_its_column(func):
    value = pd.DataFrame({"A": [100.0, 120.0], "B": [50.0, 60.0]}, index=["s1", "s2"])
    price = pd.Series({"A": 75.0, "B": 0.0})
    with iv.config_context(invalid="nan"):
        out = func(value, price)
    assert out["A"].notna().all()
    assert out["B"].isna().all()
