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
