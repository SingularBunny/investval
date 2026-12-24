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
