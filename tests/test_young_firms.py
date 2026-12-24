from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.accounting import invested_capital
from investval.cashflows import reinvestment
from investval.cost_of_capital import (
    after_tax_cost_of_debt,
    capm_cost_of_equity,
    debt_to_capital_ratio,
    wacc,
)
from investval.dcf import (
    discount_cash_flows,
    terminal_value_from_earnings,
    terminal_value_multiple,
)
from investval.exceptions import InvalidInputWarning
from investval.growth import transition_path
from investval.options import dilution_adjusted_call
from investval.young_firms import (
    RevenueDrivenResult,
    VentureCapitalResult,
    _value_per_share,
    discounted_exit_value,
    failure_probability,
    fcff_revenue_driven,
    implied_value_driver,
    load_firm_survival_rates,
    load_life_cycle_stages,
    ownership_retention,
    rescale_growth_path,
    value_driver_grid,
    venture_capital_method,
)

# ---------------------------------------------------------------------------
# Tesla Motors, book illustrations 23.1-23.7, pp. 887-903 (Russian ed.)
# ---------------------------------------------------------------------------

TESLA_GROWTH = [1.50, 1.00, 0.80, 0.60, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05]
# Cost of capital of each year, illustration 23.4, p. 896.
TESLA_COST_OF_CAPITAL = [0.1089] * 5 + [0.1010, 0.0950, 0.0889, 0.0781, 0.0625]
# Printed tables of illustration 23.3, pp. 892-893.
PRINTED_ROC = [-40.64, -37.38, -26.39, -12.49, -1.12, 6.40, 10.97, 13.92, 10.89, 9.79]
PRINTED_FCFF = [
    -214.0,
    -295.0,
    -377.0,
    -412.0,
    -348.0,
    -262.0,
    -110.0,
    15.0,
    46.0,
    136.0,
]


def tesla(base_revenue=117.0, base_margin=-0.6928, target_margin=0.10, **kwargs):
    """Tesla valuation with the inputs printed in illustrations 23.1-23.6."""
    params = {
        "nol": 141.0,
        "base_invested_capital": 310.58,
        "stable_operating_margin": target_margin,
        "stable_roc": 0.10,
        "cash": 196.0,
        "debt": 110.0,
        "shares_outstanding": 95.63,
        "options_value": 328.0,
    }
    params.update(kwargs)
    growth = params.pop("revenue_growth", TESLA_GROWTH)
    return fcff_revenue_driven(
        base_revenue,
        growth,
        transition_path(base_margin, target_margin, 10, gap_closed=1 / 3),
        0.40,
        TESLA_COST_OF_CAPITAL,
        0.035,
        sales_to_capital=2.0,
        **params,
    )


def approx_book(printed, rel=5e-3, abs_=0.5):
    """Half a unit of the printed $ million, or the book's intermediate rounding."""
    return pytest.approx(printed, rel=rel, abs=abs_)


class TestTesla:
    @pytest.mark.book
    def test_revenue_growth(self):
        # Illustration 23.1, pp. 887-888 (Russian ed.). The printed revenues
        # follow from Tesla's unrounded 2010 revenue of $116.744 m; from the
        # printed $117 m every revenue is 0.22 % higher, hence rel=5e-3.
        res = tesla()
        printed = [292, 584, 1051, 1681, 2354, 3060, 3672, 4222, 4645, 4877]
        assert res.projection["revenue"].tolist() == approx_book(printed)
        assert res.terminal_revenue == approx_book(5047.0)
        exact = tesla(base_revenue=116.744)
        assert exact.projection["revenue"].tolist() == pytest.approx(printed, abs=0.5)
        assert exact.terminal_revenue == pytest.approx(5047.0, abs=0.5)

    @pytest.mark.book
    def test_margins_and_operating_income(self):
        # Illustration 23.2, p. 889 (Russian ed.): the margin closes a third of
        # its gap to the 10 % target every year (the rule is not stated; the
        # printed path follows it to the last digit). Year 1 prints -42.86 %
        # against -42.853 % from the rounded -69.28 %, hence abs=1e-4.
        res = tesla()
        printed = [-42.86, -25.24, -13.49, -5.66, -0.44, 3.04, 5.36, 6.91, 7.94, 8.63]
        margins = res.projection["operating_margin"].to_numpy()
        assert margins.tolist() == pytest.approx(np.array(printed) / 100, abs=1e-4)
        printed_ebit = [-125, -147, -142, -95, -10, 93, 197, 292, 369, 421]
        assert res.projection["ebit"].tolist() == approx_book(printed_ebit)

    @pytest.mark.book
    def test_taxes_with_nol(self):
        # Illustration 23.2, p. 890 (Russian ed.): NOL of $141 m, 40 % tax rate.
        # Rounding as in test_revenue_growth.
        res = tesla()
        p = res.projection
        printed_nol = [266, 413, 555, 650, 661, 568, 371, 79, 0, 0]
        assert p["nol"].tolist() == approx_book(printed_nol)
        assert p["taxes"].tolist() == approx_book([0] * 8 + [116, 168])
        printed_rate = [0.0] * 8 + [0.3140, 0.40]
        assert p["effective_tax_rate"].tolist() == approx_book(printed_rate, abs_=5e-5)
        printed_after_tax = [-125, -147, -142, -95, -10, 93, 197, 292, 253, 252]
        assert p["ebit_after_tax"].tolist() == approx_book(printed_after_tax)
        assert res.terminal_ebit_after_tax == approx_book(303.0)
        assert res.ending_nol == 0.0

    @pytest.mark.book
    def test_tesla_2010_reinvestment_and_capital(self):
        # Illustration 23.3, pp. 891-892 (Russian ed.).
        net_capex = 105.41 - 10.62
        assert reinvestment(net_capex, 22.94 - 11.62) == pytest.approx(106.11, abs=5e-3)
        capital = invested_capital(109.65, 207.05 + 167.04, 173.16)
        assert capital == pytest.approx(310.58, abs=5e-3)

    @pytest.mark.book
    def test_reinvestment(self):
        # Illustration 23.3, p. 892 (Russian ed.): sales-to-capital ratio 2.0.
        # Rounding as in test_revenue_growth.
        res = tesla()
        printed = [88, 146, 233, 315, 336, 353, 306, 275, 211, 116]
        assert res.projection["reinvestment"].tolist() == approx_book(printed)
        printed_capital = [311, 398, 544, 778, 1093, 1429, 1782, 2088, 2363, 2574]
        assert res.projection["invested_capital"].tolist() == approx_book(
            printed_capital
        )
        # Invested capital of year 2: $310.58 m + $87.56 m = $398.14 m.
        exact = tesla(base_revenue=116.744)
        assert exact.projection["reinvestment"].iloc[0] == pytest.approx(
            87.56, abs=5e-3
        )
        assert exact.projection["invested_capital"].iloc[1] == pytest.approx(
            398.14, abs=5e-3
        )

    @pytest.mark.book
    def test_roc_and_fcff_tables(self):
        # Illustration 23.3, pp. 892-893 (Russian ed.), computed from the
        # printed inputs. The book prints ROC -40.64, -37.38, -26.39, -12.49,
        # -1.12, 6.40, 10.97, 13.92, 10.89, 9.79 % and FCFF -214, -295, -377,
        # -412, -348, -262, -110, 15, 46, 136: these two tables (and all later
        # ones) were computed with a current margin of about -69.87 % instead
        # of the -69.28 % of illustration 23.2 (see test_later_tables_...).
        res = tesla()
        roc = [-0.40359, -0.37062, -0.26085, -0.12248, -0.00949]
        roc += [0.06512, 0.11047, 0.13971, 0.10698, 0.09806]
        assert res.projection["roc"].tolist() == pytest.approx(roc, abs=5e-5)
        fcff = [-213.096, -293.878, -376.054, -411.264, -347.342]
        fcff += [-260.595, -109.410, 16.286, 41.742, 136.562]
        assert res.projection["fcff"].tolist() == pytest.approx(fcff, abs=5e-4)

    @pytest.mark.book
    def test_discounting_printed_cash_flows(self):
        # Illustration 23.5, pp. 898-899 (Russian ed.), from the printed FCFF
        # and costs of capital. The cumulated cost of capital is printed from
        # the unrounded 10.886 % of years 1-5 (rel=5e-4); the terminal value
        # $7,158 m comes from EBIT of $504.74 m, printed as $505 m
        # ($505 m gives $7,162 m), hence rel=1e-3 for the values.
        tv = terminal_value_from_earnings(505.0 * (1 - 0.40), 0.0625, 0.035, 0.10)
        assert tv == pytest.approx(7158.0, rel=1e-3)
        res = discount_cash_flows(
            PRINTED_FCFF, TESLA_COST_OF_CAPITAL, terminal_value=tv
        )
        cumulative = 1.0 / res.projection["discount_factor"]
        printed_cumulative = [1.1089, 1.2296, 1.3634, 1.5118, 1.6764]
        printed_cumulative += [1.8457, 2.0211, 2.2008, 2.3727, 2.5210]
        assert cumulative.tolist() == pytest.approx(printed_cumulative, rel=5e-4)
        pv = res.projection["present_value"].to_numpy()
        printed_pv = [-193, -240, -277, -273, -208, -142, 7, 19, 54]
        assert np.delete(pv, 6).tolist() == approx_book(printed_pv)
        # Year 7 prints -$55 m: the book discounts the unrounded FCFF of
        # -$110.4 m; the printed -$110 m gives -$54.4 m.
        assert pv[6] == pytest.approx(-110.0 / 2.021451, abs=5e-4)
        assert res.pv_cash_flows == pytest.approx(-1306.0, abs=0.5)
        assert res.value == pytest.approx(1534.0, rel=1e-3)

    @pytest.mark.book
    def test_value_of_the_firm(self):
        # Illustrations 23.5-23.6, pp. 898-900 (Russian ed.), computed from the
        # printed inputs. The book prints a PV of the forecast of -$1,306 m,
        # operating assets of $1,534 m, a firm value of $1,730 m and equity of
        # $1,620 m: its valuation tables use a current margin of about -69.87 %
        # (see test_later_tables_use_a_current_margin_of_69_87).
        res = tesla()
        assert isinstance(res, RevenueDrivenResult)
        assert res.pv_cash_flows == pytest.approx(-1302.23, abs=5e-3)
        assert res.terminal_value == pytest.approx(7173.86, abs=5e-3)
        assert res.value == pytest.approx(1542.98, abs=5e-3)
        assert res.value_of_operating_assets == pytest.approx(res.value)
        assert res.firm_value == pytest.approx(1738.98, abs=5e-3)
        assert res.equity_value == pytest.approx(1628.98, abs=5e-3)
        assert res.stable_reinvestment_rate == pytest.approx(0.35)
        assert res.stable_cost_of_capital == pytest.approx(0.0625)

    @pytest.mark.book
    def test_later_tables_use_a_current_margin_of_69_87(self):
        # Illustrations 23.3-23.6, pp. 892-900 (Russian ed.): with Tesla's
        # unrounded revenue of $116.744 m and a current margin of -69.87 %
        # (inferred: the printed tables pin it to two decimals) the model
        # reproduces every printed ROC and FCFF to half a unit, the year-9 tax
        # rate of the cost of capital table (30.06 %) to about one unit
        # (30.07 %), and the
        # printed values; the book adds its rounded components, so the firm
        # value is checked with rel=5e-4 (1,729.5 against 1,730).
        res = tesla(base_revenue=116.744, base_margin=-0.6987)
        p = res.projection
        assert p["roc"].tolist() == pytest.approx(np.array(PRINTED_ROC) / 100, abs=5e-5)
        assert p["fcff"].tolist() == pytest.approx(PRINTED_FCFF, abs=0.5)
        assert p["effective_tax_rate"].iloc[8] == pytest.approx(0.3006, abs=1.5e-4)
        assert res.pv_cash_flows == pytest.approx(-1306.0, abs=0.5)
        assert res.terminal_value == pytest.approx(7158.0, abs=0.5)
        assert res.value == pytest.approx(1534.0, rel=5e-4)
        assert res.firm_value == pytest.approx(1730.0, rel=5e-4)
        assert res.equity_value == pytest.approx(1620.0, rel=5e-4)
        # "Tesla needs to raise about $2 billion over the next seven years"
        # (p. 893): the printed FCFF of years 1-7 add up to -$2,018 m.
        assert res.financing_need == pytest.approx(2018.0, abs=0.5)

    @pytest.mark.book
    def test_value_per_share(self):
        # Illustration 23.6, p. 900 (Russian ed.): equity $1,620 m, 95.63 m
        # shares, 13.805 m options with an average strike of $8.59 and 6.06
        # years to expiration, volatility 71 %, share price $29 (the 3.5 %
        # risk-free rate is that of illustration 23.4).
        per_option = dilution_adjusted_call(
            29.0, 8.59, 6.06, 0.71, 0.035, n_shares=95.63, n_options=13.805
        )
        assert 13.805 * per_option == pytest.approx(328.0, abs=0.5)
        common = {"n_options": 13.805, "strike": 8.59, "options_value": 328.0}
        fully_diluted = _value_per_share(
            1620.0, 95.63, approach="fully_diluted", **common
        )
        assert fully_diluted == pytest.approx(14.80, abs=5e-3)
        treasury = _value_per_share(1620.0, 95.63, approach="treasury_stock", **common)
        assert treasury == pytest.approx(15.89, abs=5e-3)
        # Printed $13.57 (also in illustration 23.7); (1620 - 328) / 95.63 is
        # $13.51: arithmetic slip.
        option_value = _value_per_share(
            1620.0, 95.63, approach="option_value", **common
        )
        assert option_value == pytest.approx(13.51, abs=5e-3)

    @pytest.mark.book
    def test_value_per_share_from_the_model(self):
        # Illustration 23.6 through the model, with the inputs of
        # test_later_tables_use_a_current_margin_of_69_87: equity of $1,619.5 m
        # instead of the printed $1,620 m, so rel=1e-3 (15.882 against 15.89).
        kwargs = {"base_revenue": 116.744, "base_margin": -0.6987}
        options = {"n_options": 13.805, "strike": 8.59}
        res = tesla(options_approach="fully_diluted", **kwargs, **options)
        assert res.value_per_share == pytest.approx(14.80, rel=1e-3)
        res = tesla(options_approach="treasury_stock", **kwargs, **options)
        assert res.value_per_share == pytest.approx(15.89, rel=1e-3)
        res = tesla(**kwargs)  # option value approach, $328 m of options
        assert res.value_per_share == pytest.approx((res.equity_value - 328.0) / 95.63)
        assert res.value_per_share == pytest.approx(13.50, abs=5e-3)
        assert res.options_value == 328.0


# ---------------------------------------------------------------------------
# Cost of capital path
# ---------------------------------------------------------------------------


class TestCostOfCapital:
    @pytest.mark.book
    def test_tesla_first_years(self):
        # Illustration 23.4, p. 895 (Russian ed.): beta 1.50 (average of 0.90
        # and 2.10), risk-free rate 3.5 %, ERP 5 %; debt $109.65 m, 95.63 m
        # shares at $29.
        bottom_up_beta = (0.90 + 2.10) / 2
        assert bottom_up_beta == pytest.approx(1.50)
        assert capm_cost_of_equity(0.035, 1.5, 0.05) == pytest.approx(0.11)
        market_value = 29.0 * 95.63
        assert market_value == pytest.approx(2773.0, abs=0.5)
        ratio = debt_to_capital_ratio(109.65, 2773.0)
        assert ratio == pytest.approx(0.0380, abs=5e-5)
        assert wacc(0.11, 0.08, 0.0, ratio) == pytest.approx(0.1089, abs=5e-5)

    @pytest.mark.book
    def test_tesla_path(self):
        # Illustration 23.4, p. 896 (Russian ed.), year by year with the core
        # formulas. Beta moves linearly from 1.50 to 0.90 in years 6-10. The
        # text says the debt ratio rises linearly to 35 %, which would give
        # 10.04, 16.28, 22.52, 28.76 and 35 %; the table prints 11.60, 14.20
        # and 19.40 % in years 7-9 and its cost of capital column follows the
        # printed ratios, so they are fed here. The pre-tax cost of debt path
        # is printed without explanation.
        beta = np.concatenate([np.full(5, 1.5), transition_path(1.5, 0.9, 5)])
        cost_of_debt = np.array([0.08] * 5 + [0.074, 0.0725, 0.07, 0.065, 0.05])
        tax_rate = np.array([0.0] * 8 + [0.3006, 0.40])
        debt_ratio = np.array([0.038] * 5 + [0.1004, 0.1160, 0.1420, 0.1940, 0.35])
        printed_beta = [1.50] * 5 + [1.38, 1.26, 1.14, 1.02, 0.90]
        assert beta.tolist() == pytest.approx(printed_beta, abs=5e-3)
        cost_of_equity = capm_cost_of_equity(0.035, beta, 0.05)
        printed_ke = [0.11] * 5 + [0.1040, 0.0980, 0.0920, 0.0860, 0.0800]
        assert cost_of_equity.tolist() == pytest.approx(printed_ke, abs=5e-5)
        printed_kd = [0.08] * 5 + [0.0740, 0.0725, 0.0700, 0.0455, 0.0300]
        after_tax = after_tax_cost_of_debt(cost_of_debt, tax_rate)
        assert after_tax.tolist() == pytest.approx(printed_kd, abs=5e-5)
        path = wacc(cost_of_equity, cost_of_debt, tax_rate, debt_ratio)
        assert path.tolist() == pytest.approx(TESLA_COST_OF_CAPITAL, abs=5e-5)
        linear = transition_path(0.038, 0.35, 5)
        assert linear[0] == pytest.approx(0.1004, abs=5e-5)
        assert linear[1] == pytest.approx(0.1628, abs=5e-5)

    def test_lumin_telecomm(self):
        # End-of-chapter questions 4-5, pp. 910-911 (Russian ed.), no printed
        # answer: revenue $1 bn growing 20 %, margins -6, -3, 0, 6, 10 %, NOL
        # $180 m, tax 40 %; beta 2.0 -> 1.2 and debt ratio 70 % -> 50 %
        # linearly by year 5, pre-tax cost of debt 9 %, risk-free rate 5.6 %,
        # ERP 4 %. Taxes are paid only in year 5, on $78.05 m, so the
        # after-tax cost of debt is 9 % until then.
        res = fcff_revenue_driven(
            1000.0,
            [0.20] * 5,
            [-0.06, -0.03, 0.0, 0.06, 0.10],
            0.40,
            0.10,
            0.03,
            sales_to_capital=2.0,
            nol=180.0,
            stable_roc=0.10,
        )
        tax_rate = res.projection["effective_tax_rate"].to_numpy()
        assert tax_rate.tolist() == pytest.approx([0.0] * 4 + [78.048 * 0.40 / 248.832])
        cost_of_equity = capm_cost_of_equity(0.056, transition_path(2.0, 1.2, 5), 0.04)
        path = wacc(cost_of_equity, 0.09, tax_rate, transition_path(0.70, 0.50, 5))
        expected = [0.103464, 0.102616, 0.101256, 0.099384]
        expected.append(0.104 * 0.5 + 0.09 * (1 - 0.40 * 78.048 / 248.832) * 0.5)
        assert path.tolist() == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# The revenue-driven FCFF model
# ---------------------------------------------------------------------------


class TestRevenueDrivenModel:
    @given(
        st.floats(10.0, 1e4),
        st.floats(0.0, 0.04),
        st.floats(0.05, 0.3),
        st.floats(0.0, 0.4),
        st.floats(0.8, 4.0),
        st.floats(0.07, 0.15),
        st.integers(1, 12),
    )
    def test_collapses_to_a_growing_perpetuity(self, r0, g, margin, t, s2c, r, n):
        # Revenue, margin, tax rate and reinvestment constant: FCFF grows at g
        # from year 1, and a stable reinvestment rate that keeps the terminal
        # cash flow on the same path makes the value FCFF_1 / (r - g).
        rr = g / (s2c * (1 + g) * margin * (1 - t))
        res = fcff_revenue_driven(
            r0,
            [g] * n,
            margin,
            t,
            r,
            g,
            sales_to_capital=s2c,
            stable_reinvestment_rate=rr,
        )
        fcff_1 = r0 * ((1 + g) * margin * (1 - t) - g / s2c)
        assert res.value == pytest.approx(fcff_1 / (r - g), rel=1e-9, abs=1e-6)

    @given(st.floats(0.0, 1.0), st.floats(0.0, 2000.0))
    def test_probability_of_failure(self, p, distress):
        base = tesla()
        res = tesla(probability_of_failure=p, distress_sale_value=distress)
        expected = base.value * (1 - p) + distress * p
        assert res.value_of_operating_assets == pytest.approx(expected)
        assert res.firm_value == pytest.approx(expected + 196.0)
        assert res.equity_value == pytest.approx(expected + 196.0 - 110.0)
        assert res.value == pytest.approx(base.value)

    def test_stable_reinvestment_rate_or_roc(self):
        by_roc = tesla()
        by_rate = tesla(stable_roc=None, stable_reinvestment_rate=0.35)
        assert by_rate.value == pytest.approx(by_roc.value)
        assert by_rate.terminal_value == pytest.approx(by_roc.terminal_value)
        with pytest.raises(ValueError, match="exactly one"):
            tesla(stable_reinvestment_rate=0.35)
        with pytest.raises(ValueError, match="exactly one"):
            tesla(stable_roc=None)

    def test_reinvestment_lag(self):
        # Box "Reinvestment and growth: lagged effects", p. 893 (Russian ed.):
        # with a one-year lag the reinvestment of year 1 is set by the revenue
        # growth of year 2.
        base = tesla()
        lagged = tesla(reinvestment_lag=1)
        revenue = base.projection["revenue"].to_numpy()
        change = np.diff(np.concatenate([revenue, [base.terminal_revenue]]))
        assert lagged.projection["reinvestment"].tolist() == pytest.approx(change / 2.0)
        assert lagged.terminal_value == pytest.approx(base.terminal_value)
        assert lagged.value == pytest.approx(1457.15, abs=5e-3)
        two = tesla(reinvestment_lag=2)
        last = base.terminal_revenue * 1.035 - base.terminal_revenue
        assert two.projection["reinvestment"].iloc[-1] == pytest.approx(last / 2.0)

    @pytest.mark.book
    def test_mgm_resorts_from_chapter_22(self):
        # Illustration 22.8, pp. 868-870 (Russian ed.): the model also runs
        # the revenue-driven valuation of a mature firm whose margins have
        # collapsed. Revenue $6,019 m, margin 6.23 % closing a third of the
        # gap to 19.84 % each year, reinvestment rates as printed, a 38 % tax
        # rate (EBIT(1 - t) / EBIT = 0.62 in the table), the printed cost of
        # capital path, stable growth 3 % with a 10 % return on capital; cash
        # $499 m, debt $10,952 m, 488.59 m shares. The book prints a terminal
        # value of $39,560 m and operating assets of $21,580 m; the tolerance
        # (rel=5e-4) covers its rounded cash flows and cumulated rates.
        growth = [0.06, 0.20, 0.15, 0.15, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]
        rates = [0.1096] * 5 + [0.1021, 0.0955, 0.0884, 0.0801, 0.0683]
        reinvestment_rate = [-0.0591, 0.0095, 0.0374, 0.0780, 0.1295]
        reinvestment_rate += [0.1697, 0.2080, 0.2382, 0.2552, 0.2599]
        res = fcff_revenue_driven(
            6019.0,
            growth,
            transition_path(0.0623, 0.1984, 10, gap_closed=1 / 3),
            0.38,
            rates,
            0.03,
            reinvestment_rate=reinvestment_rate,
            stable_operating_margin=0.1984,
            stable_roc=0.10,
            cash=499.0,
            debt=10_952.0,
            shares_outstanding=488.59,
        )
        printed_fcff = [451, 649, 831, 993, 1134, 1252, 1342, 1413, 1478, 1536]
        assert res.projection["fcff"].tolist() == approx_book(printed_fcff)
        assert res.terminal_value == pytest.approx(39_560.0, rel=5e-4)
        assert res.value == pytest.approx(21_580.0, rel=5e-4)
        assert res.equity_value == pytest.approx(11_127.0, rel=1e-3)
        assert res.value_per_share == pytest.approx(22.77, rel=1e-3)

    def test_options_approaches_agree_without_options(self):
        values = [
            tesla(options_value=0.0, options_approach=approach).value_per_share
            for approach in ("option_value", "treasury_stock", "fully_diluted")
        ]
        assert values == pytest.approx([1628.98 / 95.63] * 3, abs=5e-4)

    def test_value_per_share_needs_shares(self):
        res = tesla(shares_outstanding=None)
        assert math.isnan(res.value_per_share)
        assert res.equity_value == pytest.approx(1628.98, abs=5e-3)

    def test_projection_and_result(self):
        res = tesla()
        assert list(res.projection.columns) == [
            "revenue_growth",
            "revenue",
            "operating_margin",
            "ebit",
            "taxes",
            "effective_tax_rate",
            "ebit_after_tax",
            "nol",
            "reinvestment",
            "invested_capital",
            "roc",
            "fcff",
            "cash_flow",
            "discount_rate",
            "discount_factor",
            "present_value",
        ]
        assert res.projection.index.name == "period"
        assert res.compounded_revenue_growth == pytest.approx(0.4524, abs=5e-5)
        assert res.stable_operating_margin == pytest.approx(0.10)
        assert isinstance(res.to_series(), pd.Series)
        short = fcff_revenue_driven(
            100.0,
            [0.05, 0.05],
            0.2,
            0.3,
            0.1,
            0.03,
            sales_to_capital=2.0,
            stable_roc=0.12,
        )
        assert "invested_capital" not in short.projection.columns
        assert short.financing_need == 0.0

    def test_series_input_keeps_years(self):
        growth = pd.Series(TESLA_GROWTH, index=range(2011, 2021))
        res = tesla(revenue_growth=growth)
        assert list(res.projection.index) == list(range(2011, 2021))
        assert res.value == pytest.approx(tesla().value)
        margins = pd.Series(0.1, index=range(2011, 2021))
        out = fcff_revenue_driven(
            100.0, growth, margins, 0.3, 0.1, 0.03, sales_to_capital=2.0, stable_roc=0.1
        )
        assert list(out.projection.index) == list(range(2011, 2021))
        with pytest.raises(ValueError, match="must have the same labels"):
            fcff_revenue_driven(
                100.0,
                growth,
                margins.set_axis(range(10)),
                0.3,
                0.1,
                0.03,
                sales_to_capital=2.0,
                stable_roc=0.1,
            )

    def test_mid_year(self):
        end = tesla()
        mid = tesla(mid_year=True)
        assert mid.pv_terminal_value == pytest.approx(end.pv_terminal_value)
        assert mid.pv_cash_flows < end.pv_cash_flows  # earlier losses weigh more

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="operating_margin"):
            fcff_revenue_driven(
                100.0,
                [0.3, 0.2],
                [0.1] * 3,
                0.3,
                0.1,
                0.03,
                sales_to_capital=2.0,
                stable_roc=0.1,
            )
        with pytest.raises(ValueError, match="options_approach"):
            tesla(options_approach="black_scholes")
        with pytest.raises(ValueError, match="strike"):
            tesla(options_approach="treasury_stock", n_options=10.0)
        with pytest.raises(TypeError):
            fcff_revenue_driven(
                [100.0, 200.0],
                [0.3, 0.2],
                0.1,
                0.3,
                0.1,
                0.03,
                sales_to_capital=2.0,
                stable_roc=0.1,
            )
        with pytest.raises(ValueError, match="reinvestment_lag"):
            tesla(reinvestment_lag=-1)
        with pytest.raises(ValueError, match="revenue_growth"):
            fcff_revenue_driven(
                100.0, [], 0.1, 0.3, 0.1, 0.03, sales_to_capital=2.0, stable_roc=0.1
            )
        with pytest.raises(ValueError, match="exactly one of sales_to_capital"):
            tesla(reinvestment_rate=0.5)
        with pytest.raises(ValueError, match="exactly one of sales_to_capital"):
            fcff_revenue_driven(100.0, [0.3], 0.1, 0.3, 0.1, 0.03, stable_roc=0.1)
        with pytest.raises(ValueError, match="sales_to_capital"):
            fcff_revenue_driven(
                100.0,
                [0.3],
                0.1,
                0.3,
                0.1,
                0.03,
                reinvestment_rate=0.3,
                reinvestment_lag=1,
                stable_roc=0.1,
            )

    def test_policies(self):
        with pytest.raises(ValueError, match="stable_growth"):
            tesla(stable_cost_of_capital=0.03)
        with iv.config_context(invalid="nan"):
            res = tesla(stable_cost_of_capital=0.03)
        assert math.isnan(res.value) and math.isnan(res.value_per_share)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = tesla(probability_of_failure=1.5)
        assert math.isnan(res.firm_value)
        with pytest.raises(ValueError, match="probability_of_failure"):
            tesla(probability_of_failure=-0.1)
        with pytest.raises(ValueError, match="shares_outstanding"):
            tesla(shares_outstanding=0.0)
        with iv.config_context(invalid="nan"):
            assert math.isnan(tesla(shares_outstanding=-1.0).value_per_share)
        with pytest.raises(ValueError, match="sales_to_capital"):
            fcff_revenue_driven(
                100.0, [0.3], 0.1, 0.3, 0.1, 0.03, sales_to_capital=0.0, stable_roc=0.1
            )
        with pytest.raises(ValueError, match="roc"):
            tesla(stable_roc=0.0)


# ---------------------------------------------------------------------------
# Value drivers
# ---------------------------------------------------------------------------


def tesla_by_margin(target_margin):
    return tesla(target_margin=target_margin, options_value=327.62)


def tesla_by_growth(compounded_growth):
    path = rescale_growth_path(TESLA_GROWTH, compounded_growth)
    return tesla(revenue_growth=path, options_value=327.62)


class TestValueDrivers:
    @pytest.mark.book
    def test_compounded_revenue_growth(self):
        # Illustration 23.7, p. 902 (Russian ed.): 45.24 % a year.
        assert tesla().compounded_revenue_growth == pytest.approx(0.4524, abs=5e-5)

    @pytest.mark.book
    def test_target_margin(self):
        # Illustration 23.7 and figure 23.3, p. 903 (Russian ed.): value per
        # share rises "about $4" per percentage point of target margin, and a
        # margin of "about 14 %" justifies the $29 price. The bars of the
        # figure (about $15.3 at 10 %) do not match the book's own base case
        # ($13.57 printed, $13.61 from the printed inputs); the two
        # statements of the text are reproduced.
        margins = np.round(np.arange(0.07, 0.1401, 0.005), 3)
        values = value_driver_grid(tesla_by_margin, {"target_margin": margins})
        assert values.index.name == "target_margin"
        assert values.name == "value_per_share"
        assert values.index.tolist() == pytest.approx(margins.tolist())
        assert np.all(np.diff(values.to_numpy()) > 0)
        slope = (values.iloc[-1] - values.iloc[0]) / 7.0
        assert 3.5 < slope < 4.5
        breakeven = implied_value_driver(tesla_by_margin, 29.0, (0.10, 0.20))
        assert breakeven == pytest.approx(0.14, abs=0.005)
        assert tesla_by_margin(breakeven).value_per_share == pytest.approx(29.0)

    @pytest.mark.book
    def test_compounded_growth(self):
        # Illustration 23.7 and figure 23.2, p. 902 (Russian ed.): compounded
        # revenue growth of 50-55 % justifies the $29 price. The book does not
        # say how it varied the growth path; the whole path is scaled here
        # (rescale_growth_path). The bars of the figure (about $18 at 45 %)
        # do not match the base case, as for figure 23.3.
        grid = value_driver_grid(
            tesla_by_growth, {"compounded_growth": [0.3, 0.45, 0.6]}
        )
        assert np.all(np.diff(grid.to_numpy()) > 0)
        breakeven = implied_value_driver(tesla_by_growth, 29.0, (0.40, 0.60))
        assert 0.50 < breakeven < 0.55

    def test_two_drivers(self):
        def valuation(target_margin, compounded_growth):
            path = rescale_growth_path(TESLA_GROWTH, compounded_growth)
            return tesla(target_margin=target_margin, revenue_growth=path)

        grid = value_driver_grid(
            valuation,
            {"target_margin": [0.08, 0.10], "compounded_growth": [0.4, 0.45, 0.5]},
            output="firm_value",
        )
        assert grid.shape == (2, 3)
        assert grid.index.name == "target_margin"
        assert grid.columns.name == "compounded_growth"
        expected = valuation(0.10, 0.45).firm_value
        assert grid.loc[0.10, 0.45] == pytest.approx(expected)

    def test_outputs(self):
        def square(x):
            return x * x

        grid = value_driver_grid(square, {"x": [1.0, 2.0, 3.0]})
        assert grid.tolist() == [1.0, 4.0, 9.0]
        assert grid.name is None
        via_callable = value_driver_grid(
            tesla_by_margin, {"target_margin": [0.1]}, output=lambda r: r.equity_value
        )
        assert via_callable.iloc[0] == pytest.approx(tesla_by_margin(0.1).equity_value)
        with pytest.raises(ValueError, match="one or two"):
            value_driver_grid(square, {})
        with pytest.raises(ValueError, match="one or two"):
            value_driver_grid(square, {"a": [1], "b": [2], "c": [3]})

    def test_implied_value_driver(self):
        def double_in_ten_years(g):
            return 100.0 * (1.0 + g) ** 10

        out = implied_value_driver(double_in_ten_years, 200.0, (0.0, 0.5))
        assert out == pytest.approx(2.0**0.1 - 1.0)
        with pytest.raises(ValueError, match="bracket"):
            implied_value_driver(double_in_ten_years, 200.0, (0.0, 0.05))

    @given(st.floats(-0.5, 1.0))
    def test_rescaled_path_hits_the_target(self, target):
        path = rescale_growth_path(TESLA_GROWTH, target)
        compounded = np.prod(1.0 + path) ** (1 / len(path)) - 1.0
        assert compounded == pytest.approx(target, abs=1e-9)
        ratio = path / np.array(TESLA_GROWTH)
        assert_allclose(ratio, ratio[0])

    def test_rescale_kinds(self):
        path = rescale_growth_path(TESLA_GROWTH, 0.45241088508644367)
        assert isinstance(path, np.ndarray)
        assert_allclose(path, TESLA_GROWTH, rtol=1e-9)
        s = pd.Series([0.3, 0.2, 0.1], index=[2011, 2012, 2013], name="g")
        out = rescale_growth_path(s, 0.1)
        assert list(out.index) == [2011, 2012, 2013] and out.name == "g"
        with pytest.raises(TypeError):
            rescale_growth_path(TESLA_GROWTH, [0.1, 0.2])

    def test_rescale_policies(self):
        with pytest.raises(ValueError, match="compounded_growth"):
            rescale_growth_path(TESLA_GROWTH, -1.0)
        with pytest.raises(ValueError, match="non-negative"):
            rescale_growth_path([0.2, -0.1], 0.05)
        with iv.config_context(invalid="nan"):
            assert np.isnan(rescale_growth_path([0.0, 0.0], 0.05)).all()
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(rescale_growth_path(TESLA_GROWTH, -2.0)).all()


# ---------------------------------------------------------------------------
# Survival
# ---------------------------------------------------------------------------


class TestSurvival:
    @pytest.mark.book
    def test_table_23_1(self):
        # Table 23.1, p. 898 (Russian ed.), and the text on p. 897: 44 % of the
        # firms founded in 1998 survived four years, 31 % seven years; 25 % in
        # the information sector, almost 44 % in health services.
        table = load_firm_survival_rates()
        assert table.shape == (11, 7)
        assert list(table.columns) == list(range(1, 8))
        assert table.loc["All firms", 4] == pytest.approx(0.4436)
        assert table.loc["All firms", 7] == pytest.approx(0.3118)
        assert table.loc["Information", 7] == pytest.approx(0.2478)
        assert table.loc["Health services", 7] == pytest.approx(0.4371)
        assert table.loc["Natural resources", 1] == pytest.approx(0.8233)
        assert (np.diff(table.to_numpy(), axis=1) < 0).all()
        assert "Knaup" in table.attrs["source"]
        assert "1998" in table.attrs["as_of"]

    def test_failure_probability(self):
        assert failure_probability("Information", 7) == pytest.approx(1 - 0.2478)
        assert failure_probability("all firms", 4) == pytest.approx(1 - 0.4436)
        out = failure_probability("Construction", np.array([1, 7]))
        assert_allclose(out, [1 - 0.8069, 1 - 0.2996])
        s = pd.Series([2, 3], index=["seed", "growth"])
        out = failure_probability("Leisure", s)
        assert list(out.index) == ["seed", "growth"]
        custom = pd.DataFrame({1: [0.5]}, index=["Mine"])
        assert failure_probability("Mine", 1, survival_rates=custom) == 0.5

    def test_failure_probability_errors(self):
        with pytest.raises(ValueError, match="sector"):
            failure_probability("Biotech", 3)
        with pytest.raises(ValueError, match="n_years"):
            failure_probability("Information", 10)
        with pytest.raises(ValueError, match="n_years"):
            failure_probability("Information", 2.5)

    def test_life_cycle_stages(self):
        # Figure 23.1, p. 882 (Russian ed.).
        stages = load_life_cycle_stages()
        assert list(stages.index) == [
            "start-up",
            "rapid expansion",
            "high growth",
            "mature growth",
            "decline",
        ]
        assert list(stages.columns) == [
            "revenue_and_operations",
            "operating_history",
            "comparable_firms",
            "source_of_value",
        ]
        assert "future growth" in stages.loc["start-up", "source_of_value"]
        assert "chapter 23" in stages.attrs["source"]


# ---------------------------------------------------------------------------
# Venture capital method
# ---------------------------------------------------------------------------


class TestVentureCapital:
    @pytest.mark.book
    def test_infosoft(self):
        # Pp. 884-885 (Russian ed.): net income of $4 m in three years, a PE of
        # 25 for public firms, a 30 % target return.
        exit_value = terminal_value_multiple(4.0, 25.0)
        assert exit_value == pytest.approx(100.0)
        assert discounted_exit_value(exit_value, 0.30, 3) == pytest.approx(
            45.52, abs=5e-3
        )
        res = venture_capital_method(exit_value, 0.30, 3, 10.0)
        assert isinstance(res, VentureCapitalResult)
        assert res.discounted_exit_value == pytest.approx(45.52, abs=5e-3)
        assert res.post_money_value == pytest.approx(res.discounted_exit_value)

    def test_hand_computed_deal(self):
        # $10 m for InfoSoft, a 20 % stake given up in a later round, 1 million
        # shares before the investment (computed by hand).
        res = venture_capital_method(
            100.0, 0.30, 3, 10.0, ownership_retention=0.8, shares_outstanding=1.0
        )
        post = 0.8 * 100.0 / 1.3**3
        assert res.post_money_value == pytest.approx(post)
        assert res.pre_money_value == pytest.approx(post - 10.0)
        assert res.required_ownership == pytest.approx(10.0 / post)
        assert res.exit_ownership == pytest.approx(10.0 * 1.3**3 / 100.0)
        assert res.new_shares == pytest.approx(0.378597, abs=5e-7)
        assert res.price_per_share == pytest.approx(post - 10.0)

    @given(
        st.floats(1.0, 1e4),
        st.floats(0.0, 1.0),
        st.floats(0.0, 10.0),
        st.floats(0.01, 0.99),
        st.floats(0.2, 1.0),
        st.floats(0.1, 100.0),
    )
    def test_identities(self, exit_value, r, n, share, retention, shares):
        investment = share * retention * exit_value / (1 + r) ** n
        res = venture_capital_method(
            exit_value,
            r,
            n,
            investment,
            ownership_retention=retention,
            shares_outstanding=shares,
        )
        assert res.required_ownership * res.post_money_value == pytest.approx(
            investment
        )
        assert res.pre_money_value + investment == pytest.approx(res.post_money_value)
        assert res.exit_ownership == pytest.approx(
            investment * (1 + r) ** n / exit_value
        )
        assert res.required_ownership == pytest.approx(share)
        assert res.price_per_share * res.new_shares == pytest.approx(investment)
        assert res.price_per_share == pytest.approx(res.pre_money_value / shares)
        assert res.post_money_value == pytest.approx(
            retention * discounted_exit_value(exit_value, r, n)
        )

    @given(st.lists(st.floats(0.0, 0.9), min_size=1, max_size=5))
    def test_retention_is_the_product(self, rounds):
        assert ownership_retention(rounds) == pytest.approx(
            np.prod(1 - np.array(rounds))
        )
        assert ownership_retention(rounds) == pytest.approx(
            ownership_retention(rounds[::-1])
        )

    def test_kinds(self):
        rates = pd.Series([0.3, 0.5], index=["late", "seed"])
        out = discounted_exit_value(100.0, rates, 3)
        assert list(out.index) == ["late", "seed"]
        grid = discounted_exit_value(
            np.array([[50.0], [100.0]]), np.array([0.3, 0.5]), 3
        )
        assert grid.shape == (2, 2)
        assert type(discounted_exit_value(100.0, 0.3, 3)) is float
        res = venture_capital_method(100.0, rates, 3, 10.0)
        assert list(res.pre_money_value.index) == ["late", "seed"]
        arr = venture_capital_method(100.0, np.array([0.3, 0.4, 0.5]), 3, 10.0)
        assert arr.required_ownership.shape == (3,)
        assert ownership_retention(0.2) == pytest.approx(0.8)
        rounds = pd.DataFrame({"b": [0.2, 0.1], "c": [0.25, 0.0]}, index=["x", "y"])
        out = ownership_retention(rounds)
        assert list(out.index) == ["x", "y"]
        assert out.tolist() == pytest.approx([0.6, 0.9])
        assert ownership_retention(np.array([[0.2, 0.25], [0.1, 0.0]])).tolist() == (
            pytest.approx([0.6, 0.9])
        )
        assert ownership_retention(pd.Series([0.2, 0.25])) == pytest.approx(0.6)
        res = venture_capital_method(100.0, 0.3, 3, 10.0)
        assert math.isnan(res.new_shares) and math.isnan(res.price_per_share)

    def test_policies(self):
        with pytest.raises(ValueError, match="target_return"):
            discounted_exit_value(100.0, -1.0, 3)
        with pytest.raises(ValueError, match="n_years"):
            discounted_exit_value(100.0, 0.3, -1)
        with iv.config_context(invalid="nan"):
            out = discounted_exit_value(100.0, np.array([0.3, -1.5]), 3)
        assert not np.isnan(out[0]) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(discounted_exit_value(100.0, 0.3, -2))
        with pytest.raises(ValueError, match="dilution"):
            ownership_retention([0.2, 1.0])
        with iv.config_context(invalid="nan"):
            assert np.isnan(ownership_retention([0.2, -0.1]))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = ownership_retention(np.array([[0.2, 0.1], [0.3, 1.2]]))
        assert not np.isnan(out[0]) and np.isnan(out[1])
        with pytest.raises(ValueError, match="investment"):
            venture_capital_method(100.0, 0.3, 3, 50.0)
        with pytest.raises(ValueError, match="exit_value"):
            venture_capital_method(-100.0, 0.3, 3, 10.0)
        with pytest.raises(ValueError, match="ownership_retention"):
            venture_capital_method(100.0, 0.3, 3, 10.0, ownership_retention=1.5)
        with pytest.raises(ValueError, match="shares_outstanding"):
            venture_capital_method(100.0, 0.3, 3, 10.0, shares_outstanding=0.0)
        with iv.config_context(invalid="nan"):
            res = venture_capital_method(100.0, np.array([0.3, 0.3]), 3, [10.0, 0.0])
        assert not np.isnan(res.required_ownership[0])
        assert np.isnan(res.required_ownership[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = venture_capital_method(100.0, -1.2, 3, 10.0)
        assert math.isnan(res.pre_money_value)


# ---------------------------------------------------------------------------
# Regressions found by the independent review (R8)
# ---------------------------------------------------------------------------


class TestReviewRegressions:
    def test_per_year_series_matched_by_label(self):
        # With revenue growth a plain list, two per-year Series in different
        # orders were paired by position (value -59.37 instead of 1542.98).
        years = pd.Index(range(2011, 2021), name="year")
        margins = pd.Series(
            transition_path(-0.6928, 0.10, 10, gap_closed=1 / 3), index=years
        )
        rates = pd.Series(TESLA_COST_OF_CAPITAL, index=years)
        args = (117.0, TESLA_GROWTH)
        kwargs = {"sales_to_capital": 2.0, "nol": 141.0, "stable_roc": 0.10}
        in_order = fcff_revenue_driven(*args, margins, 0.40, rates, 0.035, **kwargs)
        reordered = fcff_revenue_driven(
            *args, margins[::-1], 0.40, rates, 0.035, **kwargs
        )
        assert reordered.value == pytest.approx(in_order.value, rel=1e-12)
        assert list(reordered.projection.index) == list(years)
        # A permutation of revenue_growth's own labels is matched as well.
        growth = pd.Series(TESLA_GROWTH, index=years)
        shuffled = fcff_revenue_driven(
            117.0, growth, margins, 0.40, rates[::-1], 0.035, **kwargs
        )
        assert shuffled.value == pytest.approx(in_order.value, rel=1e-12)

    def test_one_warning_naming_the_input(self):
        cases = [
            ({"stable_roc": 0.0}, "stable_roc must be positive"),
            (
                {"stable_cost_of_capital": 0.03},
                "stable_cost_of_capital must be greater than stable_growth",
            ),
            ({"stable_tax_rate": 1.5}, "stable_tax_rate must be between 0 and 1"),
        ]
        for overrides, message in cases:
            with (
                iv.config_context(invalid="warn"),
                pytest.warns(InvalidInputWarning) as record,
            ):
                res = tesla(**overrides)
            assert [str(w.message) for w in record] == [message]
            assert math.isnan(res.value)
        # A tax rate given for every year is reported once, not again as the
        # stable tax rate the user did not give.
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            fcff_revenue_driven(
                100.0,
                [0.3, 0.2],
                0.1,
                1.5,
                0.1,
                0.03,
                sales_to_capital=2.0,
                stable_roc=0.1,
            )
        assert len(record) == 1 and "tax_rate" in str(record[0].message)
        rates = [*TESLA_COST_OF_CAPITAL[:9], -1.5]
        with pytest.raises(ValueError, match="cost_of_capital must be greater than -1"):
            fcff_revenue_driven(
                117.0,
                TESLA_GROWTH,
                0.1,
                0.4,
                rates,
                0.035,
                sales_to_capital=2.0,
                stable_roc=0.1,
            )
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            fcff_revenue_driven(
                117.0,
                TESLA_GROWTH,
                0.1,
                0.4,
                rates,
                0.035,
                sales_to_capital=2.0,
                stable_roc=0.1,
            )
        assert len(record) == 1

    def test_missing_inputs_propagate_silently(self):
        res = tesla(probability_of_failure=float("nan"))
        assert math.isnan(res.value_of_operating_assets)
        assert math.isnan(tesla(shares_outstanding=float("nan")).value_per_share)
        out = failure_probability("All firms", [1, np.nan])
        assert out[0] == pytest.approx(0.1876) and np.isnan(out[1])
        na = pd.Series([4, None], dtype="Int64")
        assert np.isnan(failure_probability("All firms", na).iloc[1])

    def test_rescale_growth_path_missing_and_infinite_years(self):
        assert np.isnan(rescale_growth_path([0.5, np.nan, 0.2], 0.3)).all()
        assert np.isnan(rescale_growth_path([0.5, 0.3], float("nan"))).all()
        with pytest.raises(ValueError, match="finite"):
            rescale_growth_path([np.inf, 0.3], 0.1)
        # Close to -100 % the root touches k * max(growth) = -1: no warning.
        path = rescale_growth_path([0.5, 0.3, 0.2], -0.999999)
        assert path[0] == pytest.approx(-1.0, abs=1e-9)
