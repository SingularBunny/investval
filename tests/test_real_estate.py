from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import real_estate as rem
from investval.dcf import DCFResult
from investval.exceptions import InvalidInputWarning, NotFittedError
from investval.real_estate import (
    ComparablePropertyResult,
    HedonicPriceRegression,
    PropertyCostOfCapitalResult,
    PropertyDCFResult,
    asset_class_correlations,
    asset_class_returns,
    capitalization_rate,
    comparable_property_value,
    direct_capitalization_value,
    effective_gross_income,
    implied_capitalization_rate,
    land_breakeven_appreciation,
    land_holding_npv,
    property_cost_of_capital,
    property_dcf,
    property_fcfe,
    property_fcff,
    property_interest_coverage,
    real_estate_tax_rate,
)
from investval.tax import FlatTax
from investval.tax.russia import (
    PersonalIncomeTax,
    SimplifiedIncomeTax,
    SimplifiedProfitTax,
)
from investval.tvm import future_value, growing_perpetuity_present_value

# ---------------------------------------------------------------------------
# 711 Third Avenue, New York, illustrations 26.1 and 26.2, pp. 1032-1036
# (Russian ed.).
# ---------------------------------------------------------------------------
SQFT = 528_357.0
YEARS = np.arange(1, 6)
OCCUPANCY = np.array([0.95, 0.955, 0.96, 0.965, 0.97])
RENT = 28.07 * 1.03**YEARS
GARAGE = 800_000.0 * 1.03**YEARS
OTHER_COSTS = 6.50 * SQFT * 1.03**YEARS
PROPERTY_TAX = 5.24 * SQFT * 1.04**YEARS
GROUND_LEASE = np.full(5, 1_500_000.0)
MANAGEMENT = 300_000.0 * 1.03**YEARS
DEPRECIATION = np.full(5, 2_000_000.0)
MAINTENANCE = 1_500_000.0 * 1.03**YEARS

REVENUE = effective_gross_income(
    SQFT,
    OCCUPANCY,
    RENT,
    credit_loss_rate=0.025,
    other_income=GARAGE,
    reimbursements=0.10 * OTHER_COSTS,
)
COSTS = PROPERTY_TAX + GROUND_LEASE + OTHER_COSTS + MANAGEMENT
NOI = REVENUE - COSTS
# Year 6: every item grows 3 %, the ground lease starts to grow, and capital
# maintenance equals depreciation.
REVENUE_6 = effective_gross_income(
    SQFT,
    0.97,
    RENT[-1] * 1.03,
    credit_loss_rate=0.025,
    other_income=GARAGE[-1] * 1.03,
    reimbursements=0.10 * OTHER_COSTS[-1] * 1.03,
)
COSTS_6 = (PROPERTY_TAX[-1] + 1_500_000.0 + OTHER_COSTS[-1] + MANAGEMENT[-1]) * 1.03
NOI_6 = REVENUE_6 - COSTS_6
FCFF_6 = property_fcff(NOI_6, 2_060_000.0, 2_060_000.0, 0.38)
RATES = property_cost_of_capital(0.62, 0.60, 0.38, 0.054, 0.04, 0.065)


def building() -> PropertyDCFResult:
    fcff = property_fcff(NOI, DEPRECIATION, MAINTENANCE, 0.38)
    return property_dcf(
        fcff, RATES.cost_of_capital, stable_growth=0.03, terminal_cash_flow=FCFF_6
    )


class TestPropertyCostOfCapital:
    @pytest.mark.book
    def test_office_building_rates(self):
        # Illustration 26.1, pp. 1033-1034 (Russian ed.): office REITs'
        # unlevered beta 0.62, 60 % debt, 38 % tax: beta 0.62 [1 + 0.62 x
        # 1.5] = 1.1966 (printed 1.20), cost of equity 5.4 % + 1.1966 (4 %)
        # = 10.19 % (printed 10.20 % from the rounded beta), cost of capital
        # 6.49 %. The present values of the illustration use the unrounded
        # 6.4926 %.
        assert isinstance(RATES, PropertyCostOfCapitalResult)
        assert RATES.levered_beta == pytest.approx(1.20, abs=0.005)
        assert RATES.levered_beta == pytest.approx(1.1966)
        assert RATES.total_beta == pytest.approx(RATES.levered_beta)
        assert RATES.cost_of_equity == pytest.approx(0.101864)
        assert RATES.after_tax_cost_of_debt == pytest.approx(0.065 * 0.62)
        assert RATES.cost_of_capital == pytest.approx(0.0649, abs=5e-5)

    @pytest.mark.book
    def test_total_beta_of_undiversified_investor(self):
        # p. 1021 (Russian ed.): a class beta of 0.40 and an investor whose
        # portfolio has a correlation of 0.50 with the market: 0.40 / 0.5.
        res = property_cost_of_capital(
            0.40, 0.0, 0.0, 0.05, 0.05, 0.06, correlation_with_market=0.5
        )
        assert res.total_beta == pytest.approx(0.80)
        assert res.cost_of_equity == pytest.approx(0.05 + 0.80 * 0.05)

    def test_series_keeps_index(self):
        rho = pd.Series({"REIT": 1.0, "local": 0.5})
        res = property_cost_of_capital(
            0.62, 0.6, 0.38, 0.054, 0.04, 0.065, correlation_with_market=rho
        )
        assert list(res.total_beta.index) == ["REIT", "local"]
        assert res.total_beta["local"] == pytest.approx(2 * res.total_beta["REIT"])

    def test_broadcasting(self):
        res = property_cost_of_capital(
            0.62, np.array([[0.0], [0.6]]), 0.38, 0.054, 0.04, [0.05, 0.065]
        )
        assert res.cost_of_capital.shape == (2, 2)
        assert res.cost_of_capital[0, 0] == pytest.approx(0.054 + 0.62 * 0.04)

    def test_domain(self):
        with pytest.raises(ValueError, match="correlation_with_market"):
            property_cost_of_capital(
                0.62, 0.6, 0.38, 0.054, 0.04, 0.065, correlation_with_market=0.0
            )
        with pytest.raises(ValueError, match="debt_to_capital"):
            property_cost_of_capital(0.62, 1.0, 0.38, 0.054, 0.04, 0.065)
        with iv.config_context(invalid="nan"):
            res = property_cost_of_capital(
                0.62, np.array([0.5, 1.2]), 0.38, 0.054, 0.04, 0.065
            )
        assert np.isfinite(res.cost_of_capital[0])
        assert np.isnan(res.cost_of_capital[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = property_cost_of_capital(
                0.62, 0.5, 0.38, 0.054, 0.04, 0.065, correlation_with_market=1.5
            )
        assert np.isnan(res.cost_of_equity)


class TestIncomeAndCashFlows:
    @pytest.mark.book
    def test_office_building_revenue_and_costs(self):
        # Illustration 26.1, p. 1034 (Russian ed.).
        rental = SQFT * OCCUPANCY * RENT
        assert_allclose(RENT, [28.91, 29.78, 30.67, 31.59, 32.54], atol=0.005)
        assert_allclose(
            rental,
            [14_512_115, 15_026_149, 15_557_965, 16_108_166, 16_677_377],
            atol=0.5,
        )
        assert_allclose(
            0.025 * rental, [362_803, 375_654, 388_949, 402_704, 416_934], atol=0.5
        )
        assert_allclose(
            REVENUE,
            [15_327_047, 15_863_563, 16_418_475, 16_992_404, 17_585_993],
            atol=0.5,
        )
        # Year 3 prints total costs of 8,664,881; the items add up to
        # 8,694,881, and the printed operating income (7,723,594) uses that.
        assert_allclose(
            COSTS, [8_225_684, 8_456_248, 8_694_881, 8_941_870, 9_197_515], atol=0.5
        )
        assert_allclose(
            NOI, [7_101_363, 7_407_314, 7_723_594, 8_050_534, 8_388_478], atol=0.5
        )

    @pytest.mark.book
    def test_office_building_cash_flows(self):
        # Illustration 26.1, p. 1034 (Russian ed.).
        fcff = property_fcff(NOI, DEPRECIATION, MAINTENANCE, 0.38)
        assert_allclose(
            fcff, [3_617_845, 3_761_185, 3_909_538, 4_063_068, 4_221_946], atol=0.5
        )

    @pytest.mark.book
    def test_office_building_terminal_year(self):
        # Illustration 26.1, p. 1034 (Russian ed.), the "terminal year" column.
        assert_allclose(
            [REVENUE_6, COSTS_6, NOI_6, FCFF_6],
            [18_113_573, 9_473_440, 8_640_133, 4_079_682],
            atol=0.5,
        )

    @pytest.mark.book
    def test_equity_cash_flows(self):
        # Illustration 26.2, pp. 1035-1036 (Russian ed.): interest on 60 %
        # of the building's value at 6.5 %.
        debt = 0.60 * building().value
        interest = 0.065 * debt
        assert debt == pytest.approx(60.89e6, abs=5e3)
        assert interest == pytest.approx(3_957_737, abs=0.5)
        fcfe = property_fcfe(NOI, interest, DEPRECIATION, MAINTENANCE, 0.38)
        assert_allclose(
            fcfe, [1_164_048, 1_307_388, 1_455_741, 1_609_271, 1_768_148], atol=0.5
        )

    def test_fcfe_with_net_borrowing(self):
        out = property_fcfe(100.0, 20.0, 10.0, 15.0, 0.4, net_borrowing=5.0)
        assert out == pytest.approx((100 - 20 - 10) * 0.6 + 10 - 15 + 5)

    @given(
        st.floats(0.0, 1e7),
        st.floats(0.0, 1e6),
        st.floats(0.0, 1e6),
        st.floats(0.0, 1.0),
    )
    def test_fcfe_without_debt_is_fcff(self, noi, dep, capex, t):
        assert property_fcfe(noi, 0.0, dep, capex, t) == pytest.approx(
            property_fcff(noi, dep, capex, t), rel=1e-12, abs=1e-6
        )

    def test_effective_gross_income_series(self):
        occ = pd.Series([0.9, 0.95], index=pd.Index([2027, 2028], name="year"))
        out = effective_gross_income(1000.0, occ, 20.0, credit_loss_rate=0.05)
        assert list(out.index) == [2027, 2028]
        assert out[2028] == pytest.approx(1000 * 0.95 * 20 * 0.95)

    def test_fcff_broadcasting(self):
        out = property_fcff(np.array([[100.0], [200.0]]), 10.0, 5.0, [0.0, 0.5])
        assert out.shape == (2, 2)
        assert out[1, 1] == pytest.approx(200 - 0.5 * 190 - 5)

    def test_income_domain(self):
        with pytest.raises(ValueError, match="occupancy"):
            effective_gross_income(1000.0, 1.2, 20.0)
        with pytest.raises(ValueError, match="credit_loss_rate"):
            effective_gross_income(1000.0, 0.9, 20.0, credit_loss_rate=-0.1)
        with pytest.raises(ValueError, match="tax_rate"):
            property_fcff(100.0, 10.0, 5.0, 1.5)
        with pytest.raises(ValueError, match="tax_rate"):
            property_fcfe(100.0, 1.0, 10.0, 5.0, -0.5)
        with iv.config_context(invalid="nan"):
            out = effective_gross_income(1000.0, np.array([0.9, 1.1]), 20.0)
        assert out[0] == pytest.approx(18_000.0)
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(property_fcff(100.0, 10.0, 5.0, 2.0))


class TestPropertyCashFlowsWithTaxRegime:
    """The ``tax=`` argument: a regime from :mod:`investval.tax`."""

    @given(
        st.floats(-1e7, 1e7),
        st.floats(0.0, 1e6),
        st.floats(0.0, 1e6),
        st.floats(0.0, 1e6),
        st.floats(0.0, 1.0),
        st.floats(-1e6, 1e6),
    )
    def test_flat_tax_is_tax_rate(self, noi, interest, dep, capex, t, borrowing):
        assert property_fcfe(
            noi, interest, dep, capex, tax=FlatTax(t), net_borrowing=borrowing
        ) == property_fcfe(noi, interest, dep, capex, t, net_borrowing=borrowing)
        assert property_fcff(noi, dep, capex, tax=FlatTax(t)) == property_fcff(
            noi, dep, capex, t
        )

    def test_flat_tax_reproduces_the_book(self):
        # Illustration 26.2: the equity cash flow of year 1.
        out = property_fcfe(
            7_101_363.0, 3_957_737.0, 2_000_000.0, 1_545_000.0, tax=FlatTax(0.38)
        )
        assert out == pytest.approx(1_164_048, abs=0.5)

    def test_exactly_one_of_tax_rate_and_tax(self):
        with pytest.raises(ValueError, match="exactly one"):
            property_fcfe(100.0, 1.0, 10.0, 5.0, 0.3, tax=FlatTax(0.3))
        with pytest.raises(ValueError, match="exactly one"):
            property_fcff(100.0, 10.0, 5.0)
        with pytest.raises(TypeError, match="TaxRegime"):
            property_fcff(100.0, 10.0, 5.0, tax=0.3)

    def test_regime_on_revenue_needs_operating_expenses(self):
        """NOI alone cannot be taxed on revenue; guessing would be silent."""
        with pytest.raises(ValueError, match="operating_expenses"):
            property_fcfe(300_000.0, 0.0, 0.0, 0.0, tax=SimplifiedIncomeTax())

    def test_simplified_income_tax_charges_contributions(self):
        # Rent 480,000, expenses 180,000: NOI 300,000; the proprietor's
        # burden is 59,190 although 6 % of the rent is 28,800.
        out = property_fcfe(
            300_000.0,
            0.0,
            0.0,
            10_000.0,
            tax=SimplifiedIncomeTax(),
            operating_expenses=180_000.0,
        )
        assert out == pytest.approx(300_000 - 59_190 - 10_000)
        other = property_fcff(
            300_000.0,
            0.0,
            10_000.0,
            tax=SimplifiedIncomeTax(has_other_activity=True),
            operating_expenses=180_000.0,
        )
        assert other == pytest.approx(300_000 - 1_800 - 10_000)

    def test_interest_is_deducted_where_the_regime_deducts_it(self):
        regime = SimplifiedProfitTax()
        out = property_fcfe(
            1_500_000.0, 200_000.0, 0.0, 0.0, tax=regime, operating_expenses=500_000.0
        )
        res = regime.breakdown(
            2_000_000.0, operating_expenses=500_000.0, interest_expense=200_000.0
        )
        assert out == pytest.approx(1_500_000 - 200_000 - res.total)

    def test_series_and_arrays_with_a_regime(self):
        years = pd.Index([2027, 2028], name="year")
        noi = pd.Series([300_000.0, 400_000.0], index=years)
        out = property_fcfe(
            noi,
            0.0,
            0.0,
            0.0,
            tax=PersonalIncomeTax(),
            operating_expenses=pd.Series([100_000.0, 100_000.0], index=years),
        )
        assert list(out.index) == [2027, 2028]
        assert out[2028] == pytest.approx(400_000 - 0.13 * 500_000)
        arr = property_fcff(
            np.array([100.0, 200.0]), 0.0, 0.0, tax=FlatTax(np.array([[0.1], [0.2]]))
        )
        assert arr.shape == (2, 2)
        assert arr[1, 1] == pytest.approx(160.0)

    def test_invalid_regime_input_follows_the_policy(self):
        with pytest.raises(ValueError, match="revenue"):
            property_fcfe(
                -500.0,
                0.0,
                0.0,
                0.0,
                tax=SimplifiedIncomeTax(),
                operating_expenses=100.0,
            )
        with iv.config_context(invalid="nan"):
            out = property_fcff(100.0, 0.0, 0.0, tax=FlatTax(np.array([0.2, 1.5])))
        assert out[0] == pytest.approx(80.0)
        assert np.isnan(out[1])

    def test_interest_coverage(self):
        # p. 1026 (Russian ed.): coverage of a property with depreciation
        # added back to the numerator.
        assert property_interest_coverage(5.1e6, 2.0e6, 3.96e6) == pytest.approx(
            7.1 / 3.96
        )
        out = property_interest_coverage(pd.Series({"a": 10.0}), 2.0, 4.0)
        assert out["a"] == pytest.approx(3.0)
        with pytest.raises(ValueError, match="interest_expense"):
            property_interest_coverage(10.0, 2.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(property_interest_coverage(10.0, 2.0, -1.0))


class TestPropertyDCF:
    @pytest.mark.book
    def test_office_building_value(self):
        # Illustration 26.1, p. 1035 (Russian ed.): terminal value 4,079,682
        # / (0.0649 - 0.03) = 116,810,659 (the table prints 166,810,659); the
        # table's year-5 present value 90,928,871 is a misprint too: the five
        # present values sum to the stated $101.48 million only with
        # 88,370,242.
        res = building()
        assert isinstance(res, DCFResult)
        assert res.terminal_value == pytest.approx(116_810_659, abs=0.5)
        assert_allclose(
            res.projection["present_value"][:4],
            [3_397_275, 3_316_547, 3_237_186, 3_159_199],
            atol=0.5,
        )
        assert res.projection["present_value"].iloc[-1] + res.pv_terminal_value == (
            pytest.approx(88_370_242, abs=1.0)
        )
        assert res.value == pytest.approx(101.48e6, abs=5e3)
        assert res.terminal_capitalization_rate == pytest.approx(
            RATES.cost_of_capital - 0.03
        )

    @pytest.mark.book
    def test_equity_stake_value(self):
        # Illustration 26.2, pp. 1035-1036 (Russian ed.): terminal value of
        # equity $116.81 - $60.89 million = $55.92 million, discounted at the
        # cost of equity of 10.20 % (the text on p. 1035 calls it the cost of
        # borrowing, a translation slip): equity $39.83 million, building
        # $100.72 million.
        value = building()
        debt = 0.60 * value.value
        interest = 0.065 * debt
        fcfe = property_fcfe(NOI, interest, DEPRECIATION, MAINTENANCE, 0.38)
        res = property_dcf(
            fcfe, RATES.cost_of_equity, terminal_value=value.terminal_value - debt
        )
        assert res.terminal_value == pytest.approx(55_922_390, abs=0.5)
        assert_allclose(
            res.projection["present_value"][:4],
            [1_056_435, 1_076_833, 1_088_178, 1_091_735],
            atol=0.5,
        )
        assert res.projection["present_value"].iloc[-1] + res.pv_terminal_value == (
            pytest.approx(35_519_318, abs=0.5)
        )
        assert res.value == pytest.approx(39.83e6, abs=5e3)
        assert res.value + debt == pytest.approx(100.72e6, abs=5e3)
        assert np.isnan(res.terminal_capitalization_rate)

    def test_exit_capitalization_rate(self):
        # The appraiser's approach (box on p. 1037, Russian ed.): terminal
        # value = year-5 operating income / 9 % cap rate.
        res = property_dcf(
            [10.0, 10.0], 0.10, exit_capitalization_rate=0.09, terminal_income=12.0
        )
        assert res.terminal_value == pytest.approx(12.0 / 0.09)
        assert res.terminal_capitalization_rate == pytest.approx(0.09)

    def test_no_terminal_value(self):
        res = property_dcf([100.0, 100.0], 0.10)
        assert res.terminal_value == 0.0
        assert res.value == pytest.approx(100 / 1.1 + 100 / 1.21)

    def test_default_terminal_cash_flow_grows(self):
        res = property_dcf([100.0], 0.10, stable_growth=0.03)
        assert res.terminal_value == pytest.approx(103.0 / 0.07)

    @given(
        st.floats(1.0, 1e6),
        st.floats(0.03, 0.2),
        st.floats(-0.02, 0.02),
        st.integers(1, 10),
    )
    def test_growing_property_is_a_perpetuity(self, cf, r, g, n):
        flows = cf * (1 + g) ** np.arange(n)
        res = property_dcf(flows, r, stable_growth=g)
        assert res.value == pytest.approx(
            growing_perpetuity_present_value(cf, r, g), rel=1e-9
        )

    def test_series_index_and_rates(self):
        flows = pd.Series([100.0, 110.0], index=pd.Index([2027, 2028], name="year"))
        res = property_dcf(flows, [0.08, 0.09], stable_growth=0.02)
        assert list(res.projection.index) == [2027, 2028]
        assert res.terminal_value == pytest.approx(110 * 1.02 / 0.07)

    def test_terminal_options_conflict(self):
        with pytest.raises(ValueError, match="only one"):
            property_dcf([1.0], 0.1, stable_growth=0.02, terminal_value=10.0)
        with pytest.raises(ValueError, match="terminal_income"):
            property_dcf([1.0], 0.1, exit_capitalization_rate=0.09)
        with pytest.raises(ValueError, match="terminal_cash_flow"):
            property_dcf([1.0], 0.1, terminal_cash_flow=5.0)

    def test_growth_domain(self):
        with pytest.raises(ValueError, match="stable_growth"):
            property_dcf([1.0], 0.05, stable_growth=0.05)
        with pytest.raises(ValueError, match="exit_capitalization_rate"):
            property_dcf([1.0], 0.05, exit_capitalization_rate=0.0, terminal_income=1.0)
        with iv.config_context(invalid="nan"):
            res = property_dcf([1.0], 0.05, stable_growth=0.06)
        assert np.isnan(res.value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            property_dcf([1.0], 0.05, stable_growth=0.06)


class TestCapitalizationRates:
    @pytest.mark.book
    def test_implied_cap_rate(self):
        # p. 1031 (Russian ed.): (0.13 - 0.03) / 1.03 = 9.709 %, printed
        # 9.70 % (truncated); applied to next year's income the cap rate is
        # 10 %.
        assert implied_capitalization_rate(0.13, 0.03) == pytest.approx(
            0.0971, abs=5e-5
        )
        assert implied_capitalization_rate(0.13, 0.03, income="next") == pytest.approx(
            0.10
        )

    @pytest.mark.book
    def test_terminal_value_approaches(self):
        # pp. 1029-1030 (Russian ed.): a property worth $10 million grown at
        # 3 % inflation for 10 years is worth $13.44 million; $1.2 million of
        # cash flow growing 3 % at a 13 % cost of capital is worth $12.36
        # million, the same with the implied cap rate on current income.
        assert future_value(10.0, 0.03, 10) == pytest.approx(13.44, abs=0.005)
        assert direct_capitalization_value(1.2 * 1.03, 0.10) == pytest.approx(
            12.36, abs=0.005
        )
        assert direct_capitalization_value(
            1.2, implied_capitalization_rate(0.13, 0.03)
        ) == pytest.approx(12.36, abs=0.005)

    @given(st.floats(0.0, 1e7), st.floats(0.02, 0.25), st.floats(0.005, 0.25))
    def test_cap_rate_matches_growing_perpetuity(self, noi, r, spread):
        g = r - spread
        value = direct_capitalization_value(noi, implied_capitalization_rate(r, g))
        assert value == pytest.approx(
            growing_perpetuity_present_value(noi * (1 + g), r, g), rel=1e-9, abs=1e-6
        )

    @given(st.floats(1.0, 1e7), st.floats(1.0, 1e9))
    def test_cap_rate_inverts_value(self, noi, value):
        rate = capitalization_rate(noi, value)
        assert direct_capitalization_value(noi, rate) == pytest.approx(value, rel=1e-12)

    def test_kinds(self):
        grid = implied_capitalization_rate(np.array([[0.08], [0.10]]), [0.02, 0.03])
        assert grid.shape == (2, 2)
        s = capitalization_rate(pd.Series({"a": 9.0, "b": 8.0}), 100.0)
        assert list(s.index) == ["a", "b"]
        v = direct_capitalization_value(pd.Series({"x": 9.0, "y": 8.0}), [0.09, 0.08])
        assert list(v.index) == ["x", "y"]
        assert_allclose(v.to_numpy(), [100.0, 100.0])
        fcfe = property_fcfe(
            pd.Series({2027: 100.0, 2028: 110.0}), 20.0, 10.0, 5.0, np.array([0.0, 0.4])
        )
        assert list(fcfe.index) == [2027, 2028]
        assert fcfe[2028] == pytest.approx((110 - 20 - 10) * 0.6 + 10 - 5)

    def test_domain(self):
        with pytest.raises(ValueError, match="growth"):
            implied_capitalization_rate(0.05, 0.05)
        with pytest.raises(ValueError, match="income"):
            implied_capitalization_rate(0.10, 0.03, income="trailing")
        with pytest.raises(ValueError, match="capitalization_rate"):
            direct_capitalization_value(1.0, 0.0)
        with pytest.raises(ValueError, match="value"):
            capitalization_rate(1.0, -5.0)
        with iv.config_context(invalid="nan"):
            out = implied_capitalization_rate(0.08, np.array([0.02, 0.09]))
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(direct_capitalization_value(1.0, -0.1))


# Illustration 26.3, p. 1040 (Russian ed.): eight Manhattan office buildings.
COMPARABLES = pd.DataFrame(
    {
        "area": [
            560_000,
            456_007,
            310_000,
            838_680,
            874_434,
            507_178,
            580_000,
            646_000,
        ],
        "occupancy": [0.99, 0.95, 0.97, 0.96, 0.97, 0.95, 0.95, 0.95],
        "price": [182e6, 95e6, 70.06e6, 154.5e6, 172e6, 118e6, 59e6, 141e6],
        "noi_per_sqft": [26.98, np.nan, 17.6, np.nan, np.nan, 16.52, np.nan, 15.17],
    },
    index=[
        "900 Third Ave",
        "767 Third Ave",
        "350 Madison Ave",
        "888 Seventh Ave",
        "622 Third Ave",
        "150 E 58th St",
        "1065 Ave of the Americas",
        "810 Seventh Ave",
    ],
    dtype=float,
)
COMPARABLES["net_operating_income"] = COMPARABLES["noi_per_sqft"] * COMPARABLES["area"]


class TestComparables:
    @pytest.mark.book
    def test_third_avenue_from_comparables(self):
        # Illustration 26.3, p. 1040 (Russian ed.): averages $211.61 a
        # square foot, 96.13 % occupancy and 13.34 times NOI; the book uses
        # the unrounded averages for the first two values.
        res = comparable_property_value(
            COMPARABLES, SQFT, occupancy=0.95, net_operating_income=6.107e6
        )
        assert isinstance(res, ComparablePropertyResult)
        assert res.price_per_area == pytest.approx(211.61, abs=0.005)
        # The average occupancy is 96.125 % exactly, printed 96.13 %.
        assert res.mean_occupancy == pytest.approx(0.96125)
        assert res.price_to_income == pytest.approx(13.34, abs=0.005)
        assert_allclose(
            res.comparables["price_per_area"],
            [325.00, 208.33, 226.00, 184.22, 196.70, 232.66, 101.72, 218.27],
            atol=0.005,
        )
        assert_allclose(
            res.comparables["price_to_income"].dropna(),
            [12.05, 12.84, 14.08, 14.39],
            atol=0.005,
        )
        assert res.value_from_area == pytest.approx(111.807e6, abs=500)
        assert res.value_occupancy_adjusted == pytest.approx(110.498e6, abs=500)
        # Printed $81.470 million; 6.107 x 13.34 = 81.467 and with the
        # unrounded average multiple (13.3396) 81.465.
        assert res.value_from_income == pytest.approx(81.465e6, abs=500)
        assert res.value_from_income == pytest.approx(81.470e6, rel=1e-4)
        assert np.isnan(res.value_from_gross_income)

    def test_gross_income_multiplier(self):
        # Problem 7, pp. 1046-1047 (Russian ed.): six sales with gross rents.
        comps = pd.DataFrame(
            {
                "price": [20e6, 18e6, 22e6, 25e6, 15e6, 12e6],
                "area": [400_000, 425_000, 450_000, 400_000, 350_000, 300_000],
                "gross_income": [5e6, 4.75e6, 5.1e6, 5.5e6, 4e6, 3e6],
            }
        )
        res = comparable_property_value(comps, 300_000, gross_income=4.0e6)
        multiple = np.mean(comps["price"] / comps["gross_income"])
        assert res.price_to_gross_income == pytest.approx(multiple)
        assert res.value_from_gross_income == pytest.approx(4.0e6 * multiple)
        assert res.value_from_area == pytest.approx(
            300_000 * np.mean(comps["price"] / comps["area"])
        )
        assert np.isnan(res.value_occupancy_adjusted)
        assert np.isnan(res.value_from_income)

    def test_vectorised_subject(self):
        res = comparable_property_value(COMPARABLES, np.array([100_000.0, 200_000.0]))
        assert_allclose(
            res.value_from_area,
            [100_000 * res.price_per_area, 200_000 * res.price_per_area],
        )

    def test_missing_columns(self):
        with pytest.raises(ValueError, match="price"):
            comparable_property_value(pd.DataFrame({"area": [1.0]}), 10.0)
        with pytest.raises(TypeError, match="DataFrame"):
            comparable_property_value([[1.0, 2.0]], 10.0)

    def test_area_domain(self):
        with pytest.raises(ValueError, match="area"):
            comparable_property_value(COMPARABLES, -1.0)
        with iv.config_context(invalid="nan"):
            res = comparable_property_value(COMPARABLES, np.array([-1.0, 1.0]))
        assert np.isnan(res.value_from_area[0])
        bad = COMPARABLES.assign(
            area=COMPARABLES["area"].where(COMPARABLES.index != "900 Third Ave", 0.0)
        )
        with pytest.raises(ValueError, match="area"):
            comparable_property_value(bad, 10.0)


class TestHedonicRegression:
    @pytest.mark.book
    def test_price_per_square_foot_on_occupancy(self):
        # Illustration 26.4, p. 1041 (Russian ed.): price per square foot =
        # -2,535.50 + 2,857.86 occupancy, R^2 = 46 %, t-statistics [2.07] and
        # [2.25] (printed without the intercept's sign). The second equation
        # prints -2,535.70, a misprint: 179.46 needs -2,535.50. The text
        # also refers to "illustration 24.3" for the data (26.3).
        X = COMPARABLES[["occupancy"]]
        y = COMPARABLES["price"] / COMPARABLES["area"]
        est = HedonicPriceRegression().fit(X, y)
        assert est.intercept_ == pytest.approx(-2535.50, abs=0.005)
        assert est.coef_[0] == pytest.approx(2857.86, abs=0.005)
        assert est.r2_ == pytest.approx(0.46, abs=0.005)
        assert est.intercept_t_value_ == pytest.approx(-2.07, abs=0.005)
        assert est.t_values_[0] == pytest.approx(2.25, abs=0.005)
        price = est.predict(pd.DataFrame({"occupancy": [0.95]}))
        assert price.iloc[0] == pytest.approx(179.46, abs=0.005)
        assert SQFT * price.iloc[0] == pytest.approx(94.820e6, abs=500)
        assert list(est.feature_names_in_) == ["occupancy"]

    def test_estimator_api(self):
        est = HedonicPriceRegression()
        assert est.get_params() == {"fit_intercept": True}
        with pytest.raises(NotFittedError):
            est.predict([[0.9]])
        x = np.array([0.90, 0.92, 0.95, 0.97, 0.99])
        y = 100 + 50 * x
        est.fit(x, y)
        assert est.coef_[0] == pytest.approx(50.0)
        assert est.score(x, y) == pytest.approx(1.0)
        assert_allclose(est.predict(np.array([1.0])), [150.0])
        assert est.n_features_in_ == 1

    def test_without_intercept(self):
        x = np.array([[1.0], [2.0], [3.0]])
        est = HedonicPriceRegression(fit_intercept=False).fit(x, [2.0, 4.0, 6.1])
        assert est.intercept_ == 0.0
        assert np.isnan(est.intercept_t_value_)

    def test_bad_input(self):
        with pytest.raises(ValueError):
            HedonicPriceRegression().fit([[1.0], [2.0]], [1.0, 2.0, 3.0])


class TestLand:
    @pytest.mark.book
    def test_breakeven_appreciation(self):
        # Box on speculative land, p. 1032 (Russian ed.): a 10 % cost of
        # capital and a 2 % property tax need 12 % a year.
        assert land_breakeven_appreciation(0.10, 0.02) == pytest.approx(0.12)

    @given(
        st.floats(1.0, 1e6),
        st.floats(0.0, 0.2),
        st.floats(0.0, 0.05),
        st.integers(0, 30),
    )
    def test_npv_is_zero_at_breakeven(self, value, r, tau, n):
        g = land_breakeven_appreciation(r, tau)
        assert land_holding_npv(value, g, r, tau, n) == pytest.approx(
            0.0, abs=1e-6 * value
        )

    def test_npv_sign(self):
        assert land_holding_npv(100.0, 0.15, 0.10, 0.02, 5) > 0
        assert land_holding_npv(100.0, 0.11, 0.10, 0.02, 5) < 0
        explicit = -100 - sum(
            0.02 * 100 * 1.11 ** (t - 1) / 1.1**t for t in range(1, 6)
        )
        explicit += 100 * 1.11**5 / 1.1**5
        assert land_holding_npv(100.0, 0.11, 0.10, 0.02, 5) == pytest.approx(explicit)

    def test_kinds(self):
        out = land_holding_npv(
            100.0, pd.Series({"slow": 0.05, "fast": 0.20}), 0.10, 0.02, 5
        )
        assert list(out.index) == ["slow", "fast"]
        grid = land_breakeven_appreciation(np.array([[0.08], [0.10]]), [0.01, 0.02])
        assert grid.shape == (2, 2)

    def test_domain(self):
        with pytest.raises(ValueError, match="property_tax_rate"):
            land_holding_npv(100.0, 0.1, 0.1, -0.01, 5)
        with pytest.raises(ValueError, match="n_years"):
            land_holding_npv(100.0, 0.1, 0.1, 0.01, -1)
        with iv.config_context(invalid="nan"):
            out = land_holding_npv(100.0, 0.1, 0.1, np.array([0.01, -0.01]), 5)
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(land_breakeven_appreciation(0.1, -0.02))


class TestEntityTaxRate:
    @pytest.mark.book
    def test_pass_through_entities_pay_no_entity_tax(self):
        # p. 1043 (Russian ed.): REITs and MLPs are taxed at the investor's
        # level, so their valuations use a zero tax rate; real estate
        # corporations and business trusts use the corporate marginal rate.
        assert real_estate_tax_rate("reit", 0.38) == 0.0
        assert real_estate_tax_rate("mlp", 0.38) == 0.0
        assert real_estate_tax_rate("corporation", 0.38) == pytest.approx(0.38)
        assert real_estate_tax_rate("business_trust", 0.38) == pytest.approx(0.38)

    def test_kinds_and_options(self):
        rates = pd.Series({"a": 0.3, "b": 0.4})
        assert list(real_estate_tax_rate("reit", rates).index) == ["a", "b"]
        with pytest.raises(ValueError, match="entity"):
            real_estate_tax_rate("llc", 0.3)


class TestReferenceTables:
    @pytest.mark.book
    def test_asset_class_returns(self):
        # Table 26.1, pp. 1016-1017 (Russian ed.).
        table = asset_class_returns()
        assert table.shape == (10, 6)
        assert table.loc["Stocks", "arithmetic_mean"] == pytest.approx(0.1131)
        assert table.loc["Stocks", "standard_deviation"] == pytest.approx(0.2021)
        assert table.loc["Stocks", "geometric_mean"] == pytest.approx(0.0932)
        assert table.loc["Farmland", "geometric_mean"] == pytest.approx(0.1066)
        assert table.loc["Commercial real estate", "source"] == "NCREIF"
        assert "source" in table.attrs and "as_of" in table.attrs
        table.loc["Stocks", "arithmetic_mean"] = 0.0
        assert asset_class_returns().loc["Stocks", "arithmetic_mean"] == pytest.approx(
            0.1131
        )

    @pytest.mark.book
    def test_asset_class_correlations(self):
        # Table 26.2, p. 1018 (Russian ed.), 1947-1982.
        corr = asset_class_correlations()
        assert corr.shape == (9, 9)
        assert_allclose(corr.to_numpy(), corr.to_numpy().T)
        assert_allclose(np.diag(corr), 1.0)
        assert corr.loc["S&P 500", "Case-Shiller"] == pytest.approx(-0.20)
        assert corr.loc["Inflation", "Housing"] == pytest.approx(0.77)
        assert "source" in corr.attrs


def test_public_names_are_documented():
    for name in rem.__all__:
        assert getattr(rem, name).__doc__


# ---------------------------------------------------------------------------
# Regression tests of the finishing round: labels, missing and invalid inputs
# ---------------------------------------------------------------------------
class TestPropertyDCFInputs:
    def test_discount_rates_matched_by_year(self):
        flows = pd.Series([100.0, 100.0], index=pd.Index([2027, 2028]))
        rates = pd.Series([0.50, 0.0], index=pd.Index([2028, 2027]))
        res = property_dcf(flows, rates)
        assert_allclose(res.projection["discount_rate"], [0.0, 0.50])
        assert res.value == pytest.approx(100.0 + 100.0 / 1.5)

    def test_nan_rate_or_growth_is_missing_not_invalid(self):
        assert np.isnan(property_dcf([1.0], np.nan, stable_growth=0.03).value)
        assert np.isnan(property_dcf([1.0], 0.10, stable_growth=np.nan).value)
        res = property_dcf(
            [1.0], 0.10, exit_capitalization_rate=np.nan, terminal_income=1.0
        )
        assert np.isnan(res.value)

    def test_mid_year_terminal_value_from_end_of_year(self):
        # Mid-year flows; the terminal value (an end-of-year perpetuity) is
        # discounted from the end of year n, as in discount_cash_flows.
        res = property_dcf([100.0], 0.10, stable_growth=0.0, mid_year=True)
        assert res.pv_cash_flows == pytest.approx(100.0 / 1.1**0.5)
        assert res.terminal_value == pytest.approx(1000.0)
        assert res.pv_terminal_value == pytest.approx(1000.0 / 1.1)


SMALL_COMPS = pd.DataFrame(
    {
        "price": [100.0, 200.0, 300.0],
        "area": [10.0, 20.0, 30.0],
        "net_operating_income": [-5.0, 0.0, 15.0],
        "gross_income": [25.0, -1.0, np.nan],
    }
)


class TestComparableIncomeMultiples:
    def test_nonpositive_income_comparables_are_left_out(self):
        # A price-to-income multiple of a loss-making comparable is not
        # meaningful; the book drops such firms from multiple averages
        # (ch. 17, "Bias in estimating multiples", p. 638 Russian ed.).
        res = comparable_property_value(
            SMALL_COMPS, 5.0, net_operating_income=2.0, gross_income=3.0
        )
        assert res.price_to_income == pytest.approx(300.0 / 15.0)
        assert res.comparables["price_to_income"].isna().tolist() == [
            True,
            True,
            False,
        ]
        assert res.price_to_gross_income == pytest.approx(100.0 / 25.0)
        assert res.value_from_income == pytest.approx(2.0 * 20.0)
        assert res.value_from_gross_income == pytest.approx(3.0 * 4.0)

    def test_invalid_property_area_masks_only_area_values(self):
        with iv.config_context(invalid="nan"):
            res = comparable_property_value(
                SMALL_COMPS, np.array([-1.0, 5.0]), net_operating_income=2.0
            )
        assert np.isnan(res.value_from_area[0])
        assert res.value_from_area[1] == pytest.approx(50.0)
        assert isinstance(res.value_from_income, float)
        assert res.value_from_income == pytest.approx(40.0)

    def test_invalid_comparable_area_masks_area_values(self):
        bad = SMALL_COMPS.assign(area=[0.0, 20.0, 30.0], occupancy=0.9)
        with iv.config_context(invalid="nan"):
            res = comparable_property_value(
                bad, 5.0, occupancy=0.9, net_operating_income=2.0
            )
        assert np.isnan(res.comparables["price_per_area"].iloc[0])
        assert res.comparables["price_per_area"].iloc[1] == pytest.approx(10.0)
        assert np.isnan(res.price_per_area)
        assert np.isnan(res.value_from_area)
        assert np.isnan(res.value_occupancy_adjusted)
        assert res.value_from_income == pytest.approx(40.0)


def test_hedonic_refit_on_arrays_forgets_feature_names():
    X = pd.DataFrame({"occupancy": [0.90, 0.92, 0.95, 0.97, 0.99]})
    y = 100 + 50 * X["occupancy"] + np.array([0.1, -0.1, 0.2, -0.2, 0.0])
    est = HedonicPriceRegression().fit(X, y)
    assert list(est.feature_names_in_) == ["occupancy"]
    est.fit(np.column_stack([X["occupancy"], [10.0, 20.0, 15.0, 30.0, 25.0]]), y)
    assert est.n_features_in_ == 2
    assert not hasattr(est, "feature_names_in_")


def test_land_npv_one_warning_per_invalid_input():
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning) as caught:
        assert np.isnan(land_holding_npv(100.0, -1.5, 0.10, 0.02, 5))
    assert [str(w.message) for w in caught] == [
        "appreciation must be greater than -1 (-100 %)"
    ]
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning) as caught:
        assert np.isnan(land_holding_npv(100.0, 0.05, -1.5, 0.02, 5))
    assert len(caught) == 1


def test_one_invalid_value_blanks_only_its_column():
    noi = pd.DataFrame({"A": [100.0, 120.0], "B": [50.0, 60.0]}, index=["s1", "s2"])
    value = pd.Series({"A": 75.0, "B": 0.0})
    with iv.config_context(invalid="nan"):
        out = capitalization_rate(noi, value)
    assert out["A"].notna().all()
    assert out["B"].isna().all()


def test_correlation_table_is_not_positive_semidefinite():
    # As printed, table 26.2 has a negative eigenvalue (see the docstring).
    assert np.linalg.eigvalsh(asset_class_correlations().to_numpy()).min() < 0.0


# ---------------------------------------------------------------------------
# Reservation price and break-even appreciation (an addition to the book)
# ---------------------------------------------------------------------------
# Synthetic property: 10,000 a year of cash flow after expenses and taxes.
INCOME = 10_000.0


def _holding_flows(price, base_cash_flow, appreciation, n_years, income_growth):
    """Cash flows of buying at ``price``, holding ``n_years`` and reselling."""
    years = np.arange(1, n_years + 1)
    flows = base_cash_flow * (1.0 + income_growth) ** years
    flows[-1] += price * (1.0 + appreciation) ** n_years
    return np.concatenate([[-price], flows])


class TestReservationPrice:
    @given(
        r=st.floats(0.01, 0.30),
        spread=st.floats(0.005, 0.30),
        income_growth=st.floats(-0.05, 0.10),
        n=st.integers(1, 30),
        income=st.floats(1.0, 1e6),
    )
    def test_irr_at_reservation_price_equals_required_return(
        self, r, spread, income_growth, n, income
    ):
        g = r - spread
        price = rem.reservation_price(income, r, g, n, income_growth=income_growth)
        flows = _holding_flows(price, income, g, n, income_growth)
        assert iv.tvm.irr(flows) == pytest.approx(r, abs=1e-7)
        assert iv.tvm.npv(r, flows) == pytest.approx(0.0, abs=1e-6 * price)

    @given(
        r=st.floats(0.01, 0.30),
        spread=st.floats(0.005, 0.30),
        income_growth=st.floats(-0.05, 0.10),
        n=st.integers(1, 30),
    )
    def test_breakeven_appreciation_inverts_reservation_price(
        self, r, spread, income_growth, n
    ):
        g = r - spread
        price = rem.reservation_price(INCOME, r, g, n, income_growth=income_growth)
        res = rem.breakeven_appreciation(
            price, INCOME, r, n, income_growth=income_growth
        )
        assert res.appreciation == pytest.approx(g, abs=1e-9)
        assert res.income_covers is False

    @given(r=st.floats(0.01, 0.30), n=st.integers(1, 40))
    def test_flat_price_and_income_give_the_perpetuity(self, r, n):
        # Buy at P, earn A, resell at P: the yield is A / P whatever the
        # horizon.
        assert rem.reservation_price(INCOME, r, 0.0, n) == pytest.approx(INCOME / r)

    @given(r=st.floats(0.02, 0.30), spread=st.floats(0.01, 0.2), n=st.integers(1, 40))
    def test_price_and_income_growing_alike_give_the_gordon_value(self, r, spread, n):
        g = r - spread
        price = rem.reservation_price(INCOME, r, g, n, income_growth=g)
        assert price == pytest.approx(
            growing_perpetuity_present_value(INCOME * (1.0 + g), r, g), rel=1e-9
        )

    def test_known_value(self):
        # 10,000 a year, 10 % required, 3 % appreciation, 10 years:
        # P = 10,000 a(10 %, 10) / (1 - (1.03 / 1.10)^10).
        annuity = (1.0 - 1.10**-10) / 0.10
        expected = INCOME * annuity / (1.0 - (1.03 / 1.10) ** 10)
        assert rem.reservation_price(INCOME, 0.10, 0.03, 10) == pytest.approx(expected)
        assert isinstance(rem.reservation_price(INCOME, 0.10, 0.03, 10), float)

    def test_above_the_reservation_price_appreciation_must_be_faster(self):
        price = rem.reservation_price(INCOME, 0.12, 0.05, 5)
        at = rem.breakeven_appreciation(price, INCOME, 0.12, 5)
        dearer = rem.breakeven_appreciation(1.2 * price, INCOME, 0.12, 5)
        assert dearer.appreciation > at.appreciation

    def test_more_demanding_investor_pays_less(self):
        # Investment value depends on the investor's required return.
        assert rem.reservation_price(INCOME, 0.10, 0.05, 5) > rem.reservation_price(
            INCOME, 0.20, 0.05, 5
        )

    def test_faith_in_appreciation_raises_the_price(self):
        assert rem.reservation_price(INCOME, 0.12, 0.08, 5) > rem.reservation_price(
            INCOME, 0.12, 0.0, 5
        )

    def test_income_after_taxes_gives_a_lower_price(self):
        before = rem.reservation_price(INCOME, 0.12, 0.05, 5)
        after = rem.reservation_price(0.94 * INCOME, 0.12, 0.05, 5)
        assert after == pytest.approx(0.94 * before)

    def test_income_growth_raises_the_price(self):
        assert rem.reservation_price(
            INCOME, 0.12, 0.05, 5, income_growth=0.07
        ) > rem.reservation_price(INCOME, 0.12, 0.05, 5)

    def test_continuous_where_required_return_equals_income_growth(self):
        at = rem.reservation_price(INCOME, 0.12, 0.05, 5, income_growth=0.12)
        near = rem.reservation_price(INCOME, 0.12, 0.05, 5, income_growth=0.12 - 1e-9)
        assert at == pytest.approx(near, rel=1e-7)
        # Income growing at the required return is worth n A today.
        assert at == pytest.approx(5 * INCOME / (1.0 - (1.05 / 1.12) ** 5))

    def test_appreciation_close_to_required_return_keeps_precision(self):
        r, g, n = 0.10, 0.10 - 1e-12, 5
        price = rem.reservation_price(INCOME, r, g, n)
        # 1 - k^n is about n (r - g) / (1 + r) here; no cut-off applies.
        expected = INCOME * (1.0 - 1.1**-5) / 0.10 / (n * 1e-12 / 1.1)
        assert price == pytest.approx(expected, rel=1e-3)

    def test_series_keeps_labels(self):
        rates = pd.Series([0.08, 0.10, 0.12], index=["low", "mid", "high"])
        out = rem.reservation_price(INCOME, rates, 0.03, 10)
        assert isinstance(out, pd.Series)
        assert list(out.index) == ["low", "mid", "high"]
        assert out["mid"] == pytest.approx(
            rem.reservation_price(INCOME, 0.10, 0.03, 10)
        )

    def test_arrays_broadcast(self):
        rates = np.array([0.08, 0.10, 0.12])[:, None]
        growth = np.array([0.0, 0.02])
        out = rem.reservation_price(INCOME, rates, growth, 10)
        assert out.shape == (3, 2)
        assert out[1, 0] == pytest.approx(INCOME / 0.10)

    @pytest.mark.parametrize("growth", [0.10, 0.15])
    def test_appreciation_not_below_required_return_is_invalid(self, growth):
        # The model would say "buy at any price": a flag that the growth
        # assumption is unrealistic, not a number to act on.
        with pytest.raises(ValueError, match="appreciation must be below"):
            rem.reservation_price(INCOME, 0.10, growth, 5)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(rem.reservation_price(INCOME, 0.10, growth, 5))
        with iv.config_context(invalid="nan"):
            out = rem.reservation_price(INCOME, 0.10, np.array([0.05, growth]), 5)
        assert np.isfinite(out[0]) and np.isnan(out[1])

    @pytest.mark.parametrize(
        ("args", "match"),
        [
            ((-1.0, 0.12, 0.05, 5), "base_cash_flow"),
            ((INCOME, 0.12, 0.05, 0), "n_years"),
            ((INCOME, -1.5, 0.05, 5), "discount_rate"),
            ((INCOME, 0.12, -1.5, 5), "appreciation"),
        ],
    )
    def test_invalid_inputs(self, args, match):
        with pytest.raises(ValueError, match=match):
            rem.reservation_price(*args)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as caught,
        ):
            assert np.isnan(rem.reservation_price(*args))
        assert len(caught) == 1
        with iv.config_context(invalid="nan"):
            assert np.isnan(rem.reservation_price(*args))

    def test_invalid_income_growth(self):
        with pytest.raises(ValueError, match="income_growth"):
            rem.reservation_price(INCOME, 0.12, 0.05, 5, income_growth=-1.0)


class TestBreakevenAppreciation:
    def test_result_fields(self):
        price = 200_000.0
        res = rem.breakeven_appreciation(price, INCOME, 0.12, 5)
        assert isinstance(res, rem.BreakevenAppreciationResult)
        pv = INCOME * (1.0 - 1.12**-5) / 0.12
        assert res.pv_cash_flows == pytest.approx(pv)
        assert res.breakeven_resale_value == pytest.approx((price - pv) * 1.12**5)
        assert res.breakeven_resale_value == pytest.approx(
            price * (1.0 + res.appreciation) ** 5
        )
        assert 0.0 < res.appreciation < 0.12
        assert res.income_covers is False

    def test_dearer_purchase_needs_faster_appreciation(self):
        cheap = rem.breakeven_appreciation(150_000.0, INCOME, 0.12, 5)
        dear = rem.breakeven_appreciation(300_000.0, INCOME, 0.12, 5)
        assert cheap.appreciation < dear.appreciation

    def test_without_income_the_price_must_grow_at_the_required_return(self):
        res = rem.breakeven_appreciation(200_000.0, 0.0, 0.12, 5)
        assert res.appreciation == pytest.approx(0.12, abs=1e-12)

    def test_income_growth_lowers_the_breakeven(self):
        flat = rem.breakeven_appreciation(200_000.0, INCOME, 0.12, 5)
        growing = rem.breakeven_appreciation(
            200_000.0, INCOME, 0.12, 5, income_growth=0.07
        )
        assert growing.appreciation < flat.appreciation

    def test_equal_required_return_and_income_growth(self):
        res = rem.breakeven_appreciation(200_000.0, INCOME, 0.12, 5, income_growth=0.12)
        assert res.pv_cash_flows == pytest.approx(5 * INCOME)
        assert np.isfinite(res.appreciation)

    def test_income_covers_differs_from_no_answer(self):
        # Generous income earns the required return with no appreciation at
        # all: "no growth needed", not "cannot compute".
        covered = rem.breakeven_appreciation(1_000_000.0, 500_000.0, 0.10, 5)
        assert covered.income_covers is True
        assert np.isnan(covered.appreciation)
        assert covered.breakeven_resale_value < 0.0
        # An unusable price gives no answer at all under the nan policy.
        with iv.config_context(invalid="nan"):
            missing = rem.breakeven_appreciation(0.0, INCOME, 0.10, 5)
        assert missing.income_covers is False
        assert np.isnan(missing.appreciation)

    def test_series_keeps_labels(self):
        prices = pd.Series([150_000.0, 300_000.0, 1e6], index=["a", "b", "c"])
        # 100,000 a year is worth 360,478 over five years at 12 %.
        res = rem.breakeven_appreciation(prices, 100_000.0, 0.12, 5)
        assert isinstance(res.appreciation, pd.Series)
        assert list(res.appreciation.index) == ["a", "b", "c"]
        assert res.income_covers.dtype == bool
        assert res.income_covers.tolist() == [True, True, False]
        assert res.appreciation.isna().tolist() == [True, True, False]
        assert list(res.breakeven_resale_value.index) == ["a", "b", "c"]

    def test_arrays_broadcast(self):
        prices = np.array([150_000.0, 300_000.0])[:, None]
        rates = np.array([0.08, 0.10, 0.12])
        res = rem.breakeven_appreciation(prices, INCOME, rates, 5)
        assert res.appreciation.shape == (2, 3)
        assert res.income_covers.shape == (2, 3)
        assert np.all(np.diff(res.appreciation, axis=0) > 0)

    @pytest.mark.parametrize(
        ("args", "match"),
        [
            ((0.0, INCOME, 0.12, 5), "price"),
            ((-5.0, INCOME, 0.12, 5), "price"),
            ((200_000.0, -1.0, 0.12, 5), "base_cash_flow"),
            ((200_000.0, INCOME, 0.12, 0), "n_years"),
            ((200_000.0, INCOME, -1.0, 5), "discount_rate"),
        ],
    )
    def test_invalid_inputs(self, args, match):
        with pytest.raises(ValueError, match=match):
            rem.breakeven_appreciation(*args)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as caught,
        ):
            res = rem.breakeven_appreciation(*args)
        assert len(caught) == 1
        assert np.isnan(res.appreciation) and res.income_covers is False
        with iv.config_context(invalid="nan"):
            assert np.isnan(rem.breakeven_appreciation(*args).appreciation)


# ---------------------------------------------------------------------------
# Price-to-area elasticity (an addition to the book)
# ---------------------------------------------------------------------------
def _power_law_market(beta, areas=range(8, 30), copies=12, scale=1_000_000.0):
    area = np.repeat(np.asarray(list(areas), dtype=float), copies)
    return scale * (area / 10.0) ** beta, area


class TestPriceAreaElasticity:
    @given(beta=st.floats(0.0, 1.5), scale=st.floats(1.0, 1e7))
    def test_recovers_a_power_law(self, beta, scale):
        price, area = _power_law_market(beta, scale=scale)
        res = rem.price_area_elasticity(price, area)
        assert res.elasticity == pytest.approx(beta, abs=1e-9)
        assert res.r2 == pytest.approx(1.0) or beta == pytest.approx(0.0, abs=1e-9)

    def test_result_fields_match_an_ols_fit(self):
        rng = np.random.default_rng(0)
        area = rng.uniform(10.0, 30.0, 300)
        price = 50_000.0 * area**0.5 * np.exp(rng.normal(0.0, 0.1, 300))
        res = rem.price_area_elasticity(price, area)
        assert isinstance(res, rem.PriceAreaElasticityResult)
        slope, intercept = np.polyfit(np.log(area), np.log(price), 1)
        assert res.elasticity == pytest.approx(slope)
        assert res.intercept == pytest.approx(intercept)
        assert res.n_observations == 300
        assert 0.0 < res.standard_error < 0.1
        assert abs(res.elasticity - 0.5) < 3 * res.standard_error

    def test_listings_priced_per_unit_of_area_pull_the_slope_up(self):
        # Prices set at one rate per unit of area (elasticity 1) mixed into a
        # market where price grows more slowly than area (0.4): the mixture
        # overstates the elasticity, so such listings must be removed first.
        market_price, market_area = _power_law_market(0.4)
        listed_area = market_area.copy()
        listed_price = 50_000.0 * listed_area
        clean = rem.price_area_elasticity(market_price, market_area)
        mixed = rem.price_area_elasticity(
            np.concatenate([market_price, listed_price]),
            np.concatenate([market_area, listed_area]),
        )
        assert clean.elasticity == pytest.approx(0.4)
        assert mixed.elasticity > clean.elasticity

    def test_missing_values_are_dropped(self):
        price, area = _power_law_market(0.4)
        price[0], area[1] = np.nan, np.nan
        res = rem.price_area_elasticity(price, area)
        assert res.n_observations == price.size - 2
        assert res.elasticity == pytest.approx(0.4)

    def test_series_align_on_labels(self):
        price, area = _power_law_market(0.4)
        labels = [f"l{i}" for i in range(price.size)]
        p = pd.Series(price, index=labels)
        a = pd.Series(area, index=labels).iloc[::-1]
        assert rem.price_area_elasticity(p, a).elasticity == pytest.approx(0.4)

    def test_thin_sample_is_refused(self):
        with pytest.raises(ValueError, match="at least 3"):
            rem.price_area_elasticity([], [])
        with pytest.raises(ValueError, match="at least 3"):
            rem.price_area_elasticity([2.0e6, 2.5e6], [14.0, 21.0])
        with pytest.raises(ValueError, match="different areas"):
            rem.price_area_elasticity([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])
        with pytest.raises(ValueError, match="same length"):
            rem.price_area_elasticity([1.0, 2.0, 3.0], [5.0, 6.0])

    def test_non_positive_values_are_invalid(self):
        price, area = _power_law_market(0.4)
        price[0] = 0.0
        with pytest.raises(ValueError, match="price and area must be positive"):
            rem.price_area_elasticity(price, area)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = rem.price_area_elasticity(price, area)
        assert res.n_observations == price.size - 1
        with iv.config_context(invalid="nan"):
            assert rem.price_area_elasticity(price, area).elasticity == pytest.approx(
                0.4
            )


class TestSizeAdjustedComparables:
    def test_unit_elasticity_reproduces_the_price_per_area(self):
        res = comparable_property_value(COMPARABLES, SQFT, area_elasticity=1.0)
        assert res.value_size_adjusted == pytest.approx(res.value_from_area)
        assert res.price_per_scaled_area == pytest.approx(res.price_per_area)
        assert res.area_elasticity == 1.0

    def test_zero_elasticity_is_the_average_price(self):
        res = comparable_property_value(COMPARABLES, SQFT, area_elasticity=0.0)
        assert res.value_size_adjusted == pytest.approx(COMPARABLES["price"].mean())

    def test_each_comparable_is_scaled_to_the_subject(self):
        beta = 0.4
        res = comparable_property_value(COMPARABLES, SQFT, area_elasticity=beta)
        adjusted = COMPARABLES["price"] * (SQFT / COMPARABLES["area"]) ** beta
        assert res.value_size_adjusted == pytest.approx(adjusted.mean())
        assert_allclose(
            res.comparables["price_per_scaled_area"],
            COMPARABLES["price"] / COMPARABLES["area"] ** beta,
        )

    def test_no_size_bias_where_price_follows_the_power_law(self):
        # Comparables on a power law with elasticity 0.4: the size-adjusted
        # value hits the law for a subject of any size, the price per unit of
        # area overvalues large subjects and undervalues small ones.
        area = np.array([10.0, 14.0, 20.0, 28.0])
        comps = pd.DataFrame({"price": 1e6 * (area / 10.0) ** 0.4, "area": area})
        subject = np.array([8.0, 40.0])
        res = comparable_property_value(comps, subject, area_elasticity=0.4)
        assert_allclose(res.value_size_adjusted, 1e6 * (subject / 10.0) ** 0.4)
        truth = 1e6 * (subject / 10.0) ** 0.4
        assert res.value_from_area[0] < truth[0]
        assert res.value_from_area[1] > truth[1]

    def test_without_elasticity_the_fields_are_empty(self):
        res = comparable_property_value(COMPARABLES, SQFT)
        assert np.isnan(res.value_size_adjusted)
        assert np.isnan(res.price_per_scaled_area)
        assert res.area_elasticity is None
        assert "price_per_scaled_area" not in res.comparables.columns

    def test_series_subject_keeps_labels(self):
        subject = pd.Series([300_000.0, 600_000.0], index=["small", "large"])
        res = comparable_property_value(COMPARABLES, subject, area_elasticity=0.4)
        assert list(res.value_size_adjusted.index) == ["small", "large"]

    def test_missing_elasticity_propagates(self):
        res = comparable_property_value(COMPARABLES, SQFT, area_elasticity=np.nan)
        assert np.isnan(res.value_size_adjusted)
        assert np.isfinite(res.value_from_area)
        with pytest.raises(TypeError, match="area_elasticity"):
            comparable_property_value(COMPARABLES, SQFT, area_elasticity=[0.4, 0.5])

    def test_invalid_comparable_area_blanks_the_size_adjusted_value(self):
        bad = SMALL_COMPS.assign(area=[0.0, 20.0, 30.0])
        with iv.config_context(invalid="nan"):
            res = comparable_property_value(bad, 5.0, area_elasticity=0.5)
        assert np.isnan(res.value_size_adjusted)
        assert np.isnan(res.comparables["price_per_scaled_area"].iloc[0])


# ---------------------------------------------------------------------------
# Median of comparables and its jackknife stability (an addition to the book)
# ---------------------------------------------------------------------------
TWO_LEVELS = pd.DataFrame(
    {
        "price": [1.0e6, 1.05e6, 1.1e6, 2.0e6, 2.1e6, 2.2e6],
        "area": [14.0, 14.0, 14.0, 14.0, 14.0, 14.0],
    },
    index=list("abcdef"),
)


class TestComparableMedianValue:
    def test_median_comparable_scaled_to_the_subject(self):
        # 2,100,000 for a median comparable of 14 square metres, scaled to
        # 21 with an elasticity of 0.4: 2,100,000 (21 / 14)^0.4.
        comps = pd.DataFrame(
            {"price": [1.9e6, 2.1e6, 2.3e6], "area": [12.0, 14.0, 16.0]}
        )
        res = rem.comparable_median_value(comps, 21.0, area_elasticity=0.4)
        assert isinstance(res, rem.ComparableMedianResult)
        assert res.median_price == 2.1e6
        assert res.median_area == 14.0
        assert res.value == pytest.approx(2_100_000.0 * (21.0 / 14.0) ** 0.4)

    def test_zero_elasticity_is_the_median_price(self):
        res = rem.comparable_median_value(TWO_LEVELS, 30.0, area_elasticity=0.0)
        assert res.value == res.median_price

    def test_lower_median_is_an_observed_price(self):
        comps = pd.DataFrame({"price": [1.0, 2.0, 3.0, 4.0], "area": [1.0] * 4})
        res = rem.comparable_median_value(comps, 1.0)
        assert res.median_price == 2.0

    def test_weighted_median(self):
        comps = pd.DataFrame({"price": [1.0, 2.0, 3.0], "area": [1.0] * 3})
        res = rem.comparable_median_value(comps, 1.0, weights=[0.1, 0.1, 0.9])
        assert res.median_price == 3.0
        # Equal weights give the unweighted lower median.
        equal = rem.comparable_median_value(comps, 1.0, weights=[2.0, 2.0, 2.0])
        assert equal.median_price == 2.0

    def test_two_price_levels_make_the_median_unstable(self):
        # Three comparables at about 1 million and three at about 2: dropping
        # one moves the median from one group to the other.
        res = rem.comparable_median_value(TWO_LEVELS, 14.0)
        assert res.median_price == 1.1e6
        assert res.jackknife_shift == pytest.approx(2.0 / 1.1 - 1.0)
        assert res.stable is False
        assert res.shifts.idxmax() in {"a", "b", "c"}
        assert list(res.shifts.index) == list("abcdef")

    def test_one_price_level_is_stable(self):
        comps = pd.DataFrame(
            {"price": [1.0e6, 1.02e6, 1.04e6, 1.06e6, 1.08e6], "area": [14.0] * 5}
        )
        res = rem.comparable_median_value(comps, 14.0)
        # Dropping 1.04 million or a price above it leaves 1.02 million.
        assert res.jackknife_shift == pytest.approx(1.0 - 1.02 / 1.04)
        assert res.stable is True

    def test_threshold_is_a_parameter(self):
        res = rem.comparable_median_value(TWO_LEVELS, 14.0, max_shift=1.0)
        assert res.stable is True

    @given(
        prices=st.lists(st.floats(1.0, 1e6), min_size=2, max_size=12),
        beta=st.floats(0.0, 1.0),
        subject=st.floats(1.0, 100.0),
    )
    def test_shift_is_the_largest_leave_one_out_change(self, prices, beta, subject):
        rng = np.random.default_rng(len(prices))
        comps = pd.DataFrame(
            {"price": prices, "area": rng.uniform(5.0, 50.0, len(prices))}
        )
        res = rem.comparable_median_value(comps, subject, area_elasticity=beta)
        loo = [
            rem.comparable_median_value(
                comps.drop(index=j), subject, area_elasticity=beta
            ).value
            for j in comps.index
        ]
        expected = np.abs(np.asarray(loo) / res.value - 1.0)
        assert_allclose(res.shifts, expected, rtol=1e-12, atol=1e-15)
        assert res.jackknife_shift == pytest.approx(expected.max())
        # The shift does not depend on the size of the subject.
        other = rem.comparable_median_value(comps, 2 * subject, area_elasticity=beta)
        assert other.jackknife_shift == pytest.approx(res.jackknife_shift)

    def test_vectorised_subject(self):
        res = rem.comparable_median_value(TWO_LEVELS, np.array([7.0, 14.0, 28.0]))
        assert_allclose(res.value, [0.55e6, 1.1e6, 2.2e6])
        assert isinstance(res.jackknife_shift, float)

    def test_series_subject_keeps_labels(self):
        subject = pd.Series([7.0, 28.0], index=["s", "l"])
        res = rem.comparable_median_value(TWO_LEVELS, subject)
        assert list(res.value.index) == ["s", "l"]

    def test_single_comparable_has_no_shift(self):
        res = rem.comparable_median_value(TWO_LEVELS.iloc[:1], 14.0)
        assert res.value == 1.0e6
        assert np.isnan(res.jackknife_shift)
        assert res.stable is False

    def test_missing_rows_are_dropped(self):
        comps = TWO_LEVELS.assign(price=[np.nan, *TWO_LEVELS["price"].iloc[1:]])
        res = rem.comparable_median_value(comps, 14.0)
        assert list(res.shifts.index) == list("bcdef")

    def test_structural_errors(self):
        with pytest.raises(TypeError, match="DataFrame"):
            rem.comparable_median_value([[1.0, 2.0]], 14.0)
        with pytest.raises(ValueError, match="price"):
            rem.comparable_median_value(pd.DataFrame({"area": [1.0]}), 14.0)
        with pytest.raises(ValueError, match="weights"):
            rem.comparable_median_value(TWO_LEVELS, 14.0, weights=[1.0, 2.0])
        with pytest.raises(ValueError, match="no comparable"):
            rem.comparable_median_value(TWO_LEVELS.iloc[:0], 14.0)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"area": -1.0}, "area must be positive"),
            ({"max_shift": -0.1}, "max_shift must be non-negative"),
            ({"weights": [1.0, 1.0, -1.0, 1.0, 1.0, 1.0]}, "weights"),
        ],
    )
    def test_invalid_inputs(self, kwargs, match):
        args = {"area": 14.0, **kwargs}
        area = args.pop("area")
        with pytest.raises(ValueError, match=match):
            rem.comparable_median_value(TWO_LEVELS, area, **args)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            rem.comparable_median_value(TWO_LEVELS, area, **args)

    def test_non_positive_comparable_price_is_invalid(self):
        bad = TWO_LEVELS.assign(price=[0.0, *TWO_LEVELS["price"].iloc[1:]])
        with pytest.raises(ValueError, match="comparables' price and area"):
            rem.comparable_median_value(bad, 14.0)
        with iv.config_context(invalid="nan"):
            res = rem.comparable_median_value(bad, 14.0)
        assert list(res.shifts.index) == list("bcdef")

    def test_invalid_subject_area_blanks_only_its_value(self):
        with iv.config_context(invalid="nan"):
            res = rem.comparable_median_value(TWO_LEVELS, np.array([-1.0, 14.0]))
        assert np.isnan(res.value[0]) and res.value[1] == 1.1e6


# ---------------------------------------------------------------------------
# Comparable selection: own building first, then an expanding radius
# ---------------------------------------------------------------------------
def _candidates(distance, same=None, price=None, area=None):
    n = len(distance)
    return pd.DataFrame(
        {
            "distance": distance,
            "same_building": [False] * n if same is None else same,
            "price": [1.0e6 + 1.0e4 * i for i in range(n)] if price is None else price,
            "area": [14.0] * n if area is None else area,
        },
        index=[f"c{i}" for i in range(n)],
    )


class TestSelectComparables:
    def test_three_in_the_same_building_are_enough(self):
        cands = _candidates(
            [0.0, 0.0, 0.0, 100.0, 200.0, 300.0, 400.0, 500.0],
            same=[True, True, True] + [False] * 5,
        )
        res = rem.select_comparables(cands, initial_radius=500.0)
        assert isinstance(res, rem.ComparableSelectionResult)
        assert res.basis == "same_building"
        assert res.n_comparables == 3
        assert np.isnan(res.radius)
        assert list(res.comparables.index) == ["c0", "c1", "c2"]

    def test_two_in_the_same_building_are_not(self):
        cands = _candidates(
            [0.0, 0.0, 100.0, 200.0, 300.0, 900.0],
            same=[True, True, False, False, False, False],
        )
        res = rem.select_comparables(cands, initial_radius=500.0)
        assert res.basis == "radius"
        assert res.radius == 500.0
        # The two of the same building count among the five in the radius.
        assert list(res.comparables.index) == ["c0", "c1", "c2", "c3", "c4"]

    def test_threshold_of_the_same_building_is_a_parameter(self):
        cands = _candidates([0.0, 0.0, 100.0], same=[True, True, False])
        res = rem.select_comparables(cands, initial_radius=500.0, min_same_building=2)
        assert res.basis == "same_building" and res.n_comparables == 2

    def test_radius_is_the_initial_one_when_enough_at_once(self):
        cands = _candidates([100.0, 200.0, 300.0, 400.0, 500.0, 2000.0])
        res = rem.select_comparables(cands, initial_radius=500.0)
        assert res.basis == "radius"
        assert res.radius == 500.0
        assert res.n_comparables == 5

    def test_radius_widens_by_the_multiplier_until_enough(self):
        cands = _candidates([100.0, 200.0, 700.0, 900.0, 1200.0, 5000.0])
        res = rem.select_comparables(cands, initial_radius=500.0)
        # 500 holds 2, 750 holds 3, 1125 holds 4, 1687.5 holds 5.
        assert res.radius == pytest.approx(1687.5)
        assert res.n_comparables == 5
        wider = rem.select_comparables(
            cands, initial_radius=500.0, radius_multiplier=2.0
        )
        # 500, 1000 (4 inside), 2000 (5 inside).
        assert wider.radius == pytest.approx(2000.0)

    def test_insufficient_at_the_largest_radius(self):
        cands = _candidates([100.0, 200.0, 3000.0])
        res = rem.select_comparables(cands, initial_radius=500.0, max_radius=1000.0)
        assert res.basis == "insufficient"
        assert res.radius == 1000.0  # 500, 750, then capped at 1000
        assert list(res.comparables.index) == ["c0", "c1"]
        assert res.n_comparables == 2

    def test_without_a_largest_radius_the_search_stops_at_the_last_candidate(self):
        cands = _candidates([100.0, 5000.0])
        res = rem.select_comparables(cands, initial_radius=500.0, radius_multiplier=2.0)
        assert res.basis == "insufficient"
        assert res.radius == 8000.0  # the first rung that holds every candidate
        assert res.n_comparables == 2

    def test_min_comparables_is_a_parameter(self):
        cands = _candidates([100.0, 200.0, 3000.0])
        res = rem.select_comparables(cands, initial_radius=500.0, min_comparables=2)
        assert res.basis == "radius" and res.radius == 500.0

    def test_same_building_step_can_be_switched_off(self):
        cands = _candidates([0.0, 0.0, 0.0], same=[True, True, True])
        res = rem.select_comparables(
            cands.drop(columns="same_building"),
            initial_radius=500.0,
            same_building=None,
            min_comparables=3,
        )
        assert res.basis == "radius"

    def test_building_flag_column_is_named(self):
        cands = _candidates([0.0, 0.0, 0.0]).rename(columns={"distance": "metres"})
        cands["mine"] = True
        res = rem.select_comparables(
            cands, initial_radius=500.0, distance="metres", same_building="mine"
        )
        assert res.basis == "same_building"

    def test_unknown_distance_keeps_a_listing_out_of_the_radius_only(self):
        cands = _candidates(
            [np.nan, np.nan, np.nan, 100.0], same=[True, True, True, False]
        )
        assert rem.select_comparables(cands, initial_radius=500.0).n_comparables == 3
        cands["same_building"] = False
        res = rem.select_comparables(cands, initial_radius=500.0, min_comparables=2)
        assert res.basis == "insufficient"
        assert list(res.comparables.index) == ["c3"]

    def test_no_candidates(self):
        res = rem.select_comparables(_candidates([]), initial_radius=500.0)
        assert res.basis == "insufficient" and res.n_comparables == 0
        assert res.radius == 500.0
        assert res.comparables.empty

    @given(
        distance=st.lists(st.floats(0.0, 1.0e4), max_size=30),
        initial=st.floats(10.0, 1000.0),
        multiplier=st.floats(1.1, 3.0),
        minimum=st.integers(1, 6),
    )
    def test_the_radius_is_the_first_rung_that_holds_enough(
        self, distance, initial, multiplier, minimum
    ):
        d = np.asarray(distance, dtype=float)
        res = rem.select_comparables(
            _candidates(distance),
            initial_radius=initial,
            radius_multiplier=multiplier,
            min_comparables=minimum,
            max_radius=5.0e3,
        )
        rungs = [initial]
        while rungs[-1] < 5.0e3:
            rungs.append(min(rungs[-1] * multiplier, 5.0e3))
        assert res.radius in rungs
        k = rungs.index(res.radius)
        inside = int((d <= res.radius).sum())
        assert res.n_comparables == inside
        if res.basis == "radius":
            assert inside >= minimum
        else:
            assert res.basis == "insufficient"
            assert inside < minimum and res.radius == 5.0e3
        if k > 0:
            assert int((d <= rungs[k - 1]).sum()) < minimum

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"initial_radius": 0.0}, "initial_radius"),
            ({"initial_radius": 500.0, "radius_multiplier": 1.0}, "radius_multiplier"),
            ({"initial_radius": 500.0, "min_comparables": 0}, "min_comparables"),
            ({"initial_radius": 500.0, "min_same_building": 0}, "min_same_building"),
            ({"initial_radius": 500.0, "max_radius": 400.0}, "max_radius"),
            ({"initial_radius": 500.0, "distance": "metres"}, "metres"),
            ({"initial_radius": 500.0, "same_building": "mine"}, "same_building=None"),
        ],
    )
    def test_structural_errors(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            rem.select_comparables(_candidates([100.0]), **kwargs)

    def test_requires_a_dataframe_and_an_initial_radius(self):
        with pytest.raises(TypeError, match="DataFrame"):
            rem.select_comparables([100.0], initial_radius=500.0)
        with pytest.raises(TypeError):
            rem.select_comparables(_candidates([100.0]))  # type: ignore[call-arg]

    def test_negative_distance_is_invalid(self):
        cands = _candidates([-1.0, 100.0, 200.0])
        with pytest.raises(ValueError, match="distance must be non-negative"):
            rem.select_comparables(cands, initial_radius=500.0)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = rem.select_comparables(cands, initial_radius=500.0)
        assert list(res.comparables.index) == ["c1", "c2"]
        with iv.config_context(invalid="nan"):
            res = rem.select_comparables(cands, initial_radius=500.0)
        assert res.n_comparables == 2


class TestGaussianDistanceWeights:
    def test_kernel(self):
        assert rem.gaussian_distance_weights(0.0, 100.0) == 1.0
        w = rem.gaussian_distance_weights(100.0, 100.0)
        assert isinstance(w, float)
        assert w == pytest.approx(np.exp(-0.5))

    def test_nearer_weighs_more(self):
        w = rem.gaussian_distance_weights([0.0, 1100.0, 4400.0], 2200.0)
        assert w[0] == pytest.approx(1.0)
        assert w[0] > w[1] > w[2]

    def test_arrays_broadcast(self):
        w = rem.gaussian_distance_weights(
            np.array([0.0, 50.0, 100.0]), np.array([[50.0], [100.0]])
        )
        assert w.shape == (2, 3)
        assert_allclose(w[1], np.exp(-0.5 * np.array([0.0, 0.25, 1.0])))

    def test_series_keeps_labels(self):
        d = pd.Series([0.0, 200.0], index=["near", "far"])
        w = rem.gaussian_distance_weights(d, 200.0)
        assert isinstance(w, pd.Series)
        assert list(w.index) == ["near", "far"]
        assert w["far"] == pytest.approx(np.exp(-0.5))

    @given(
        d=st.floats(0.0, 1.0e5),
        h=st.floats(1.0, 1.0e4),
        scale=st.floats(0.01, 100.0),
    )
    def test_depends_on_distance_in_bandwidths_only(self, d, h, scale):
        w = rem.gaussian_distance_weights(d, h)
        assert 0.0 <= w <= 1.0
        assert rem.gaussian_distance_weights(d * scale, h * scale) == pytest.approx(
            w, rel=1e-9, abs=1e-300
        )
        assert rem.gaussian_distance_weights(d + h, h) <= w

    @pytest.mark.parametrize(
        ("distance", "bandwidth", "match"),
        [
            (-1.0, 100.0, "distance must be non-negative"),
            (10.0, 0.0, "bandwidth must be positive"),
        ],
    )
    def test_invalid_inputs(self, distance, bandwidth, match):
        with pytest.raises(ValueError, match=match):
            rem.gaussian_distance_weights(distance, bandwidth)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(rem.gaussian_distance_weights(distance, bandwidth))
        with iv.config_context(invalid="nan"):
            w = rem.gaussian_distance_weights([distance, 10.0], bandwidth)
        assert np.isnan(w[0])


def _near_and_far():
    """Two expensive comparables next to the subject, four cheap ones far away.

    The plain median is cheap (the far ones are more numerous); weighted by
    distance it is expensive (the near ones weigh more).
    """
    return _candidates(
        [111.0, 222.0, 3110.0, 3110.0, 3110.0, 3110.0],
        price=[2.0e6, 2.0e6, 1.0e6, 1.0e6, 1.0e6, 1.0e6],
        area=[15.0] * 6,
    )


class TestAdaptiveComparableValue:
    def test_same_building_median(self):
        cands = _candidates(
            [0.0, 0.0, 0.0, 50.0, 60.0, 70.0, 80.0, 90.0],
            same=[True, True, True] + [False] * 5,
            price=[1.2e6, 1.3e6, 1.4e6] + [3.0e6] * 5,
        )
        res = rem.adaptive_comparable_value(cands, 14.0, initial_radius=500.0)
        assert isinstance(res, rem.AdaptiveComparableResult)
        assert res.basis == "same_building"
        assert res.value == 1.3e6
        assert res.n_comparables == 3
        assert np.isnan(res.radius)
        assert list(res.comparables.index) == ["c0", "c1", "c2"]

    def test_is_the_median_value_of_the_selected_comparables(self):
        rng = np.random.default_rng(7)
        cands = _candidates(
            list(rng.uniform(0.0, 3000.0, 12)),
            price=list(rng.uniform(0.8e6, 2.5e6, 12)),
            area=list(rng.uniform(10.0, 20.0, 12)),
        )
        res = rem.adaptive_comparable_value(
            cands, 16.0, initial_radius=500.0, area_elasticity=0.4
        )
        chosen = rem.select_comparables(cands, initial_radius=500.0)
        direct = rem.comparable_median_value(
            chosen.comparables, 16.0, area_elasticity=0.4
        )
        assert res.basis == chosen.basis == "radius"
        assert res.radius == chosen.radius
        assert res.value == pytest.approx(direct.value)
        assert res.jackknife_shift == pytest.approx(direct.jackknife_shift)
        assert res.stable == direct.stable

    def test_distance_weighting_moves_the_value_to_the_near_comparables(self):
        kwargs = {"initial_radius": 3336.0, "max_radius": 5560.0}
        plain = rem.adaptive_comparable_value(_near_and_far(), 15.0, **kwargs)
        weighted = rem.adaptive_comparable_value(
            _near_and_far(), 15.0, distance_weighting=True, **kwargs
        )
        assert plain.basis == weighted.basis == "radius"
        assert plain.value == pytest.approx(1.0e6)
        assert weighted.value == pytest.approx(2.0e6)
        # h = radius / 2 by default.
        expected = rem.gaussian_distance_weights(
            _near_and_far()["distance"], 3336.0 / 2.0
        )
        assert_allclose(weighted.comparables["weight"], expected)
        assert (plain.comparables["weight"] == 1.0).all()

    def test_bandwidth_ratio_is_a_parameter(self):
        # A very wide kernel weighs everything alike: back to the plain median.
        res = rem.adaptive_comparable_value(
            _near_and_far(),
            15.0,
            initial_radius=3336.0,
            distance_weighting=True,
            bandwidth_ratio=1.0e3,
        )
        assert res.value == pytest.approx(1.0e6)

    def test_same_building_is_never_weighted(self):
        cands = _near_and_far()
        cands["same_building"] = True
        res = rem.adaptive_comparable_value(
            cands, 15.0, initial_radius=3336.0, distance_weighting=True
        )
        assert res.basis == "same_building"
        assert res.value == pytest.approx(1.0e6)

    def test_insufficient_values_what_was_found(self):
        cands = _candidates([100.0, 200.0, 9000.0], price=[1.0e6, 1.2e6, 5.0e6])
        res = rem.adaptive_comparable_value(
            cands, 14.0, initial_radius=500.0, max_radius=1000.0
        )
        assert res.basis == "insufficient"
        assert res.n_comparables == 2
        assert res.value == 1.0e6

    def test_nothing_found_gives_nan(self):
        res = rem.adaptive_comparable_value(
            _candidates([9000.0]), 14.0, initial_radius=500.0, max_radius=1000.0
        )
        assert res.basis == "insufficient" and res.n_comparables == 0
        assert np.isnan(res.value) and np.isnan(res.jackknife_shift)
        assert res.stable is False

    def test_zero_elasticity_needs_no_areas(self):
        # Whole-unit prices (a rent per space): the areas play no part.
        cands = _candidates(
            [10.0, 20.0, 30.0, 40.0, 50.0], area=[np.nan, 12.0, np.nan, 20.0, np.nan]
        )
        res = rem.adaptive_comparable_value(
            cands, np.nan, initial_radius=500.0, area_elasticity=0.0
        )
        assert res.n_comparables == 5
        assert res.value == 1.02e6
        with_areas = rem.adaptive_comparable_value(cands, 15.0, initial_radius=500.0)
        # With an elasticity the listings without an area cannot be compared.
        assert with_areas.n_comparables == 2

    def test_vectorised_and_labelled_area(self):
        cands = _candidates([10.0, 20.0, 30.0, 40.0, 50.0], price=[1.4e6] * 5)
        res = rem.adaptive_comparable_value(
            cands, np.array([7.0, 28.0]), initial_radius=500.0
        )
        assert_allclose(res.value, [0.7e6, 2.8e6])
        subject = pd.Series([7.0, 28.0], index=["small", "large"])
        res = rem.adaptive_comparable_value(cands, subject, initial_radius=500.0)
        assert list(res.value.index) == ["small", "large"]

    def test_non_positive_price_is_invalid(self):
        cands = _candidates([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        cands.loc["c0", "price"] = 0.0
        with pytest.raises(ValueError, match="price and area must be positive"):
            rem.adaptive_comparable_value(cands, 14.0, initial_radius=500.0)
        with iv.config_context(invalid="nan"):
            res = rem.adaptive_comparable_value(cands, 14.0, initial_radius=500.0)
        assert "c0" not in res.comparables.index
        assert res.n_comparables == 5

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="price"):
            rem.adaptive_comparable_value(
                _candidates([1.0]).drop(columns="price"), 14.0, initial_radius=500.0
            )
        with pytest.raises(ValueError, match="bandwidth_ratio"):
            rem.adaptive_comparable_value(
                _candidates([1.0]),
                14.0,
                initial_radius=500.0,
                distance_weighting=True,
                bandwidth_ratio=0.0,
            )


# ---------------------------------------------------------------------------
# Backtest: value each removed listing from the listings live at the time
# ---------------------------------------------------------------------------
def _listing(
    price,
    *,
    building="1 Main Street",
    x=0.0,
    y=0.0,
    area=15.0,
    start="2026-09-01",
    end="2026-09-20",
    removed=False,
):
    return {
        "price": price,
        "area": area,
        "building": building,
        "x": x,
        "y": y,
        "start": pd.Timestamp(start),
        "end": pd.Timestamp(end),
        "removed": removed,
    }


def _backtest(rows, **kwargs):
    kwargs.setdefault("initial_radius", 500.0)
    kwargs.setdefault("max_radius", 5000.0)
    kwargs.setdefault("area_elasticity", 0.0)
    return rem.comparable_backtest(pd.DataFrame(rows), **kwargs)


class TestComparableBacktest:
    def test_three_in_the_same_building(self):
        rows = [
            _listing(10_000, removed=True),
            _listing(12_000),
            _listing(12_001),
            _listing(12_002),
        ]
        res = _backtest(rows)
        assert isinstance(res, rem.ComparableBacktestResult)
        est = res.estimates
        assert list(est.index) == [0]
        assert est.loc[0, "basis"] == "same_building"
        assert est.loc[0, "actual"] == 10_000
        # The median of the others, without the listing itself.
        assert est.loc[0, "estimate"] == 12_001

    def test_the_future_is_not_seen(self):
        rows = [
            _listing(10_000, end="2026-09-10", removed=True),
            *[
                _listing(50_000 + i, start="2026-10-01", end="2026-10-20")
                for i in range(3)
            ],
            *[_listing(11_000 + i) for i in range(3)],
        ]
        est = _backtest(rows).estimates
        assert est.loc[0, "basis"] == "same_building"
        assert est.loc[0, "estimate"] == 11_001

    def test_a_listing_still_live_has_no_end(self):
        rows = [_listing(10_000, removed=True)] + [
            {**_listing(11_000 + i), "end": pd.NaT} for i in range(3)
        ]
        assert _backtest(rows).estimates.loc[0, "estimate"] == 11_001

    def test_a_relisting_of_the_same_unit_is_left_out(self):
        rows = [
            _listing(10_000, removed=True),
            _listing(10_000),
            *[_listing(20_000 + i) for i in range(3)],
        ]
        assert _backtest(rows).estimates.loc[0, "estimate"] == 20_001
        kept = _backtest(rows, exclude_relistings=False).estimates
        assert kept.loc[0, "estimate"] == 20_000

    def test_radius_when_the_building_has_too_few(self):
        rows = [_listing(10_000, building="1 High Street", removed=True)] + [
            _listing(15_000 + i, building=f"{i + 3} High Street", x=60.0 * i)
            for i in range(5)
        ]
        est = _backtest(rows).estimates
        assert est.loc[0, "basis"] == "radius"
        assert est.loc[0, "estimate"] == 15_002
        assert est.loc[0, "radius"] == 500.0
        assert est.loc[0, "n_comparables"] == 5

    @pytest.mark.parametrize(
        ("elasticity", "expected"),
        [
            # Whole-unit prices: the area does not matter.
            (0.0, 12_000.0),
            # Proportional to area: 100,000 per square metre times 15.
            (1.0, 1_500_000.0),
        ],
    )
    def test_the_elasticity_sets_the_basis_of_comparison(self, elasticity, expected):
        if elasticity == 0.0:
            rows = [_listing(9_000, removed=True)] + [
                _listing(12_000, area=s) for s in (12.0, 15.0, 18.0)
            ]
        else:
            rows = [_listing(1_400_000, removed=True)] + [
                _listing(100_000 * s, area=s) for s in (12.0, 15.0, 18.0)
            ]
        est = _backtest(rows, area_elasticity=elasticity).estimates
        assert est.loc[0, "estimate"] == pytest.approx(expected)

    def test_distance_weighting_moves_the_estimate_to_the_near_listings(self):
        rows = [_listing(2_000_000, building="b0", removed=True)]
        rows += [_listing(2_000_000, building=f"b{k}", y=111.0 * k) for k in (1, 2)]
        rows += [_listing(1_000_000, building=f"b{k}", y=3110.0) for k in range(3, 7)]
        kwargs = {"initial_radius": 3336.0, "max_radius": 5560.0}
        plain = _backtest(rows, **kwargs).estimates
        weighted = _backtest(rows, distance_weighting=True, **kwargs).estimates
        assert plain.loc[0, "basis"] == weighted.loc[0, "basis"] == "radius"
        assert plain.loc[0, "estimate"] == pytest.approx(1_000_000)
        assert weighted.loc[0, "estimate"] == pytest.approx(2_000_000)

    def test_hit_share_by_basis(self):
        same = [_listing(100.0 + i, building="A", removed=True) for i in range(4)]
        # Six removed listings in six buildings 10 m apart, priced 100 to 150.
        spread = [
            _listing(
                100.0 + 10.0 * i, building=f"B{i}", x=1000.0 + 10.0 * i, removed=True
            )
            for i in range(6)
        ]
        # Two far away find only each other; one finds nothing at all.
        pair = [
            _listing(p, building=f"C{i}", x=1.0e5 + 10.0 * i, removed=True)
            for i, p in enumerate([500.0, 600.0])
        ]
        lonely = [_listing(500.0, building="D", x=1.0e7, removed=True)]
        res = _backtest(same + spread + pair + lonely, tolerance=0.05, max_radius=600.0)
        est = res.estimates
        assert list(res.hit_share.index) == ["same_building", "radius", "insufficient"]
        within = (est["estimate"] / est["actual"] - 1.0).abs().le(0.05)
        expected = within.groupby(est["basis"]).mean()
        assert_allclose(res.hit_share[expected.index], expected)
        assert res.n_estimates.to_dict() == {
            "same_building": 4,
            "radius": 6,
            "insufficient": 2,
        }
        assert res.hit_share["insufficient"] == 0.0
        assert res.tolerance == 0.05
        assert est["within_tolerance"].dtype == bool
        # The lonely listing found nothing: no estimate, not a miss.
        assert 12 not in est.index
        assert res.n_unvalued == 1

    def test_a_basis_without_estimates_has_no_hit_share(self):
        rows = [_listing(10_000, removed=True)] + [
            _listing(11_000 + i) for i in range(3)
        ]
        res = _backtest(rows)
        assert res.n_estimates["radius"] == 0
        assert np.isnan(res.hit_share["radius"])

    def test_identity_with_the_valuation_of_one_listing(self):
        rng = np.random.default_rng(11)
        n = 15
        rows = [
            _listing(
                float(rng.uniform(1.0e6, 2.0e6)),
                building=f"b{rng.integers(0, 4)}",
                x=float(rng.uniform(0.0, 2000.0)),
                y=float(rng.uniform(0.0, 2000.0)),
                area=float(rng.uniform(10.0, 20.0)),
                removed=bool(i % 3 == 0),
            )
            for i in range(n)
        ]
        frame = pd.DataFrame(rows)
        kwargs = {"initial_radius": 300.0, "area_elasticity": 0.4}
        res = rem.comparable_backtest(frame, **kwargs)
        for i in res.estimates.index:
            others = frame.drop(index=i)
            cands = pd.DataFrame(
                {
                    "price": others["price"],
                    "area": others["area"],
                    "distance": np.hypot(
                        others["x"] - frame.loc[i, "x"], others["y"] - frame.loc[i, "y"]
                    ),
                    "same_building": others["building"] == frame.loc[i, "building"],
                }
            )
            one = rem.adaptive_comparable_value(cands, frame.loc[i, "area"], **kwargs)
            assert res.estimates.loc[i, "basis"] == one.basis
            assert res.estimates.loc[i, "estimate"] == pytest.approx(one.value)

    def test_geographic_coordinates(self):
        # 0.001 degree of latitude is about 111.2 metres.
        rows = [
            {**_listing(10_000, building="b0", removed=True), "lat": 55.7, "lon": 37.6}
        ] + [
            {**_listing(20_000, building=f"b{k}"), "lat": 55.701, "lon": 37.6}
            for k in range(1, 6)
        ]
        kwargs = {"coordinates": ("lat", "lon"), "geographic": True}
        near = _backtest(rows, initial_radius=112.0, max_radius=112.0, **kwargs)
        assert near.estimates.loc[0, "basis"] == "radius"
        far = _backtest(rows, initial_radius=110.0, max_radius=110.0, **kwargs)
        assert far.estimates.empty and far.n_unvalued == 1

    def test_area_tolerance(self):
        rows = [_listing(10_000, removed=True)] + [
            _listing(p, area=s)
            for p, s in [(11_000, 14.0), (12_000, 16.0), (13_000, 30.0), (14_000, 15.0)]
        ]
        assert _backtest(rows).estimates.loc[0, "n_comparables"] == 4
        narrow = _backtest(rows, area_tolerance=0.4).estimates
        assert narrow.loc[0, "n_comparables"] == 3
        assert narrow.loc[0, "estimate"] == 12_000

    def test_labels_and_buildings_are_optional(self):
        rows = [_listing(10_000, removed=True)] + [
            _listing(11_000 + i) for i in range(5)
        ]
        frame = pd.DataFrame(rows, index=[f"L{i}" for i in range(6)]).drop(
            columns="building"
        )
        est = rem.comparable_backtest(
            frame, initial_radius=500.0, building=None, area_elasticity=0.0
        ).estimates
        assert list(est.index) == ["L0"]
        assert est.loc["L0", "basis"] == "radius"

    def test_structural_errors(self):
        frame = pd.DataFrame([_listing(10_000, removed=True), _listing(11_000)])
        with pytest.raises(TypeError, match="DataFrame"):
            rem.comparable_backtest([1.0], initial_radius=500.0)
        with pytest.raises(ValueError, match="'start'"):
            rem.comparable_backtest(frame.drop(columns="start"), initial_radius=500.0)
        with pytest.raises(ValueError, match="end time"):
            rem.comparable_backtest(frame.assign(end=pd.NaT), initial_radius=500.0)
        with pytest.raises(ValueError, match="coordinates"):
            rem.comparable_backtest(frame, initial_radius=500.0, coordinates=("x",))
        with pytest.raises(ValueError, match="tolerance"):
            rem.comparable_backtest(frame, initial_radius=500.0, tolerance=-0.1)

    def test_non_positive_price_is_invalid(self):
        rows = [_listing(10_000, removed=True), _listing(0.0)] + [
            _listing(11_000 + i) for i in range(3)
        ]
        with pytest.raises(ValueError, match="price"):
            _backtest(rows)
        with iv.config_context(invalid="nan"):
            est = _backtest(rows).estimates
        assert est.loc[0, "estimate"] == 11_001


class TestUnitPrice:
    """``unit_price``: the median price scaled, or the median price per scaled area."""

    comps = pd.DataFrame(
        {
            "price": [1.0e6, 1.6e6, 1.5e6, 3.0e6, 2.0e6],
            "area": [10.0, 20.0, 12.0, 25.0, 16.0],
        }
    )

    def test_median_ratio_is_the_median_price_per_square_metre_times_area(self):
        res = rem.comparable_median_value(self.comps, 18.0, unit_price="median_ratio")
        per_m2 = np.sort(self.comps["price"] / self.comps["area"])[2]
        assert res.unit_price == "median_ratio"
        assert res.median_unit_price == pytest.approx(per_m2)
        assert res.value == pytest.approx(per_m2 * 18.0)

    def test_the_default_is_unchanged(self):
        default = rem.comparable_median_value(self.comps, 18.0)
        explicit = rem.comparable_median_value(
            self.comps, 18.0, unit_price="median_price"
        )
        assert default.unit_price == "median_price"
        assert default.value == explicit.value
        # median price 1.6e6 scaled from the median area 16 to 18
        assert default.value == pytest.approx(1.6e6 * 18.0 / 16.0)

    def test_the_two_rules_differ_when_price_and_area_vary(self):
        a = rem.comparable_median_value(self.comps, 18.0)
        b = rem.comparable_median_value(self.comps, 18.0, unit_price="median_ratio")
        assert a.value != pytest.approx(b.value)

    @pytest.mark.parametrize("beta", [0.0, 0.4, 1.0])
    def test_they_agree_on_equal_areas(self, beta):
        comps = self.comps.assign(area=14.0)
        a = rem.comparable_median_value(comps, 20.0, area_elasticity=beta)
        b = rem.comparable_median_value(
            comps, 20.0, area_elasticity=beta, unit_price="median_ratio"
        )
        assert a.value == pytest.approx(b.value)
        assert a.jackknife_shift == pytest.approx(b.jackknife_shift)

    def test_they_agree_without_elasticity(self):
        a = rem.comparable_median_value(self.comps, 18.0, area_elasticity=0.0)
        b = rem.comparable_median_value(
            self.comps, 18.0, area_elasticity=0.0, unit_price="median_ratio"
        )
        assert a.value == b.value == 1.6e6

    def test_elasticity_scales_each_comparable(self):
        beta = 0.5
        res = rem.comparable_median_value(
            self.comps, 18.0, area_elasticity=beta, unit_price="median_ratio"
        )
        scaled = np.sort(self.comps["price"] / self.comps["area"] ** beta)[2]
        assert res.value == pytest.approx(scaled * 18.0**beta)

    def test_jackknife_on_the_ratio(self):
        res = rem.comparable_median_value(self.comps, 18.0, unit_price="median_ratio")
        per_m2 = (self.comps["price"] / self.comps["area"]).to_numpy()
        expected = []
        for j in range(per_m2.size):
            rest = np.sort(np.delete(per_m2, j))
            expected.append(abs(rest[(rest.size - 1) // 2] / res.median_unit_price - 1))
        assert_allclose(res.shifts.to_numpy(), expected)
        assert res.jackknife_shift == pytest.approx(max(expected))

    def test_weights_apply_to_the_ratio(self):
        w = [0.0, 0.0, 0.0, 1.0, 0.0]
        res = rem.comparable_median_value(
            self.comps, 18.0, weights=w, unit_price="median_ratio"
        )
        assert res.value == pytest.approx(3.0e6 / 25.0 * 18.0)

    def test_area_kind_in_kind_out(self):
        area = pd.Series([10.0, 20.0], index=["a", "b"])
        res = rem.comparable_median_value(self.comps, area, unit_price="median_ratio")
        assert isinstance(res.value, pd.Series)
        assert list(res.value.index) == ["a", "b"]
        assert res.value["b"] == pytest.approx(2 * res.value["a"])

    @pytest.mark.parametrize(
        "call",
        [
            lambda: rem.comparable_median_value(
                TestUnitPrice.comps, 18.0, unit_price="mean"
            ),
            lambda: rem.adaptive_comparable_value(
                _candidates([10.0] * 5), 14.0, initial_radius=500.0, unit_price="mean"
            ),
            lambda: _backtest([_listing(1.0, removed=True)], unit_price="mean"),
        ],
    )
    def test_unknown_rule_is_rejected(self, call):
        with pytest.raises(ValueError, match="unit_price"):
            call()

    def test_adaptive_passes_it_through(self):
        cands = _candidates(
            [10.0, 20.0, 30.0, 40.0, 50.0],
            price=list(self.comps["price"]),
            area=list(self.comps["area"]),
        )
        res = rem.adaptive_comparable_value(
            cands, 18.0, initial_radius=500.0, unit_price="median_ratio"
        )
        direct = rem.comparable_median_value(
            self.comps, 18.0, unit_price="median_ratio"
        )
        assert res.value == pytest.approx(direct.value)

    def test_backtest_sale_per_square_metre(self):
        # Three comparables at 100,000, 120,000 and 90,000 a square metre of
        # different sizes: median 100,000 times the subject's 15 m2.
        rows = [_listing(1_400_000, area=15.0, removed=True)] + [
            _listing(p * s, area=s)
            for p, s in ((100_000, 12.0), (120_000, 20.0), (90_000, 25.0))
        ]
        est = _backtest(rows, area_elasticity=1.0, unit_price="median_ratio").estimates
        assert est.loc[0, "estimate"] == pytest.approx(1_500_000.0)
        old = _backtest(rows, area_elasticity=1.0).estimates
        # median price 2,250,000 scaled from the median area 20 to 15
        assert old.loc[0, "estimate"] == pytest.approx(1_687_500.0)


class TestMedianWithoutArea:
    """With no elasticity the comparables' and the subject's areas are not needed."""

    def test_no_area_column(self):
        comps = pd.DataFrame({"price": [9_000.0, 12_000.0, 10_000.0]})
        res = rem.comparable_median_value(comps, np.nan, area_elasticity=0.0)
        assert res.value == 10_000.0
        assert np.isnan(res.median_area)
        # Dropping 10,000 or 12,000 leaves the lower median at 9,000.
        assert res.jackknife_shift == pytest.approx(0.1)

    def test_missing_areas_keep_their_comparables(self):
        comps = pd.DataFrame(
            {"price": [9_000.0, 12_000.0, 10_000.0], "area": [np.nan, 14.0, np.nan]}
        )
        res = rem.comparable_median_value(comps, np.nan, area_elasticity=0.0)
        assert res.value == 10_000.0
        assert res.median_area == 14.0
        assert len(res.shifts) == 3

    def test_same_as_with_areas(self):
        comps = pd.DataFrame(
            {
                "price": [9_000.0, 12_000.0, 10_000.0, 11_000.0],
                "area": [12.0, 14.0, 15.0, 16.0],
            }
        )
        with_area = rem.comparable_median_value(comps, 14.0, area_elasticity=0.0)
        without = rem.comparable_median_value(
            comps.drop(columns="area"), np.nan, area_elasticity=0.0
        )
        assert with_area.value == without.value == 10_000.0
        assert with_area.jackknife_shift == without.jackknife_shift
        assert_allclose(with_area.shifts, without.shifts)

    def test_kind_of_area_is_kept(self):
        comps = pd.DataFrame({"price": [9_000.0, 12_000.0, 10_000.0]})
        area = pd.Series([np.nan, 20.0], index=["a", "b"])
        res = rem.comparable_median_value(comps, area, area_elasticity=0.0)
        assert isinstance(res.value, pd.Series)
        assert res.value.tolist() == [10_000.0, 10_000.0]

    def test_area_still_needed_with_an_elasticity(self):
        comps = pd.DataFrame({"price": [9_000.0, 12_000.0]})
        with pytest.raises(ValueError, match="'area' column"):
            rem.comparable_median_value(comps, 14.0)

    def test_weights_without_area(self):
        comps = pd.DataFrame({"price": [9_000.0, 12_000.0, 10_000.0]})
        res = rem.comparable_median_value(
            comps, np.nan, area_elasticity=0.0, weights=[0.0, 5.0, 1.0]
        )
        assert res.value == 12_000.0

    def test_no_price_left(self):
        comps = pd.DataFrame({"price": [np.nan, np.nan]})
        with pytest.raises(ValueError, match="price and a positive weight"):
            rem.comparable_median_value(comps, np.nan, area_elasticity=0.0)
