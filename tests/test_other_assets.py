from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import other_assets as oa
from investval.cashflows import fcff
from investval.cost_of_capital import capm_cost_of_equity, wacc
from investval.dcf import ddm_two_stage, discount_cash_flows
from investval.exceptions import InvalidInputWarning
from investval.other_assets import (
    SplitCashFlowResult,
    art_correlations,
    art_returns,
    asset_valuation_approach,
    comparable_sales_value,
    key_person_value,
    split_cash_flow_value,
)
from investval.tvm import (
    growing_annuity_present_value,
    growing_perpetuity_present_value,
)


class TestFranchise:
    @pytest.mark.book
    def test_new_york_taxi_medallion(self):
        # Illustration 27.1, pp. 1052-1054 (Russian ed.): 330 days at $250,
        # a driver at $100 a day for 365 days, fuel 25 % of revenue,
        # maintenance $1,500, depreciation $1,500, fees $1,000, a 40 % tax
        # rate; replacement capital spending equals depreciation.
        revenue = 330 * 250.0
        costs = 365 * 100.0 + 0.25 * revenue + 1500.0 + 1500.0 + 1000.0
        ebit = revenue - costs
        assert revenue == pytest.approx(82_500.0)
        assert ebit == pytest.approx(21_375.0)
        cash_flow = fcff(ebit, 0.40, net_capex=0.0, change_in_working_capital=0.0)
        assert cash_flow == pytest.approx(12_825.0)
        # Beta of New York financial service firms 1.25, Treasury rate 8 %,
        # premium 5.5 %: 14.875 % (printed 14.88 %); half debt at 10 %:
        # 10.4375 % (printed 10.44 %). The printed value $177,610 uses the
        # unrounded rate; at 10.44 % it would be $177,550.
        ke = capm_cost_of_equity(0.08, 1.25, 0.055)
        k = wacc(ke, 0.10, 0.40, 0.5)
        assert ke == pytest.approx(0.1488, abs=5e-5)
        assert k == pytest.approx(0.1044, abs=5e-5)
        value = growing_perpetuity_present_value(cash_flow * 1.03, k, 0.03)
        assert value == pytest.approx(177_610.0, abs=0.5)


class TestKeyPerson:
    @pytest.mark.book
    def test_dental_practice(self):
        # Illustration 27.2, pp. 1056-1057 (Russian ed.): revenue $500,000,
        # expenses $300,000 growing 3 %, 40 % tax, 10 % cost of capital, ten
        # years and no terminal value; a new dentist loses 20 % of revenue.
        # The text of the second cash flow lost a bracket ("(1-0,40)" sits
        # where "(1,03)" should): 61,800 needs the expenses grown by 3 %.
        with_dentist = (500_000.0 * 1.03 - 300_000.0 * 1.03) * 0.60
        without = (400_000.0 * 1.03 - 300_000.0 * 1.03) * 0.60
        assert with_dentist == pytest.approx(123_600.0)
        assert without == pytest.approx(61_800.0)
        v_with = growing_annuity_present_value(with_dentist, 0.10, 0.03, 10)
        v_without = growing_annuity_present_value(without, 0.10, 0.03, 10)
        assert v_with == pytest.approx(850_831.0, abs=0.5)
        assert v_without == pytest.approx(425_415.0, abs=0.5)
        assert key_person_value(v_with, v_without) == pytest.approx(
            425_415.36, abs=0.005
        )
        assert key_person_value(v_with, v_without, relative=True) == pytest.approx(0.5)

    @pytest.mark.book
    def test_lutece(self):
        # Illustration 27.3, pp. 1057-1059 (Russian ed.): 92 seats, two
        # dinner seatings per lunch seating, 70 % and 80 % full, $30 and $66,
        # 340 days; food 30 % of revenue, staff $1.25 million, rent $600,000;
        # 40 % tax; 6 % growth for three years, then 3 %. The buyer, Ark
        # Restaurants ("Art Restaurants" in the translation), has a beta of
        # 0.7 and 10 % debt at 9 %.
        lunch = 92 * 0.70 * 30.0 * 340
        dinner = 92 * 2 * 0.80 * 66.0 * 340
        revenue = lunch + dinner
        costs = 0.30 * revenue + 1_250_000.0 + 600_000.0
        ebit = revenue - costs
        assert_allclose(
            [lunch, dinner, revenue], [656_880, 3_303_168, 3_960_048], atol=0.5
        )
        assert costs == pytest.approx(3_038_014, abs=0.5)
        assert ebit == pytest.approx(922_034, abs=0.5)
        assert ebit * 0.6 == pytest.approx(553_220, abs=0.5)
        ke = capm_cost_of_equity(0.08, 0.70, 0.055)
        k = wacc(ke, 0.09, 0.40, 0.10)
        assert ke == pytest.approx(0.1185)
        assert k == pytest.approx(0.1120, abs=5e-5)
        # Two-stage growth of after-tax operating income, all of it paid out
        # (investval.dcf.ddm_two_stage with a payout ratio of one).
        res = ddm_two_stage(
            ebit * 0.6, 0.06, 3, k, 0.03, payout_ratio=1.0, stable_payout_ratio=1.0
        )
        assert_allclose(
            res.projection["cash_flow"], [586_413, 621_598, 658_894], atol=0.5
        )
        assert res.terminal_value == pytest.approx(8_271_309, abs=0.5)
        # Printed $7,524,559: the book discounts at the rounded 11.2 % while
        # its terminal value uses 11.205 %, and its formula shows year 3's
        # cash flow as 621,598 instead of 658,894.
        assert res.value == pytest.approx(7_523_614, abs=0.5)
        assert res.value == pytest.approx(7_524_559, rel=2e-4)

    def test_kinds(self):
        out = key_person_value(pd.Series({"a": 100.0, "b": 50.0}), [60.0, 50.0])
        assert list(out.index) == ["a", "b"]
        assert_allclose(out.to_numpy(), [40.0, 0.0])
        grid = key_person_value(
            np.array([[100.0], [200.0]]), [50.0, 80.0], relative=True
        )
        assert grid.shape == (2, 2)
        assert grid[1, 1] == pytest.approx(0.6)
        assert type(key_person_value(10.0, 4.0)) is float

    def test_relative_needs_positive_value(self):
        with pytest.raises(ValueError, match="value_with_key_person"):
            key_person_value(0.0, -1.0, relative=True)
        with iv.config_context(invalid="nan"):
            out = key_person_value(np.array([10.0, -5.0]), 1.0, relative=True)
        assert out[0] == pytest.approx(0.9)
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(key_person_value(-1.0, 1.0, relative=True))


class TestSplitCashFlow:
    @pytest.mark.book
    def test_investment_valuation_copyright(self):
        # Illustration 27.4, p. 1060 (Russian ed.): $150,000 a year for three
        # years and $100,000 for two; 40 % from institutions, discounted at
        # 7 %, 60 % from the public at 10 %.
        flows = [150_000.0] * 3 + [100_000.0] * 2
        res = split_cash_flow_value(flows, [0.40, 0.60], [0.07, 0.10])
        assert isinstance(res, SplitCashFlowResult)
        assert_allclose(res.cash_flows.iloc[:, 0], [60_000] * 3 + [40_000] * 2)
        assert_allclose(
            res.present_values.iloc[:, 0],
            [56_075, 52_406, 48_978, 30_516, 28_519],
            atol=0.5,
        )
        assert_allclose(
            res.present_values.iloc[:, 1],
            [81_818, 74_380, 67_618, 40_981, 37_255],
            atol=0.5,
        )
        assert_allclose(res.component_values, [216_494, 302_053], atol=0.5)
        assert res.value == pytest.approx(518_547, abs=0.5)

    @given(
        st.lists(st.floats(-1e5, 1e6), min_size=1, max_size=10),
        st.floats(0.0, 1.0),
        st.floats(0.0, 0.3),
    )
    def test_equal_rates_give_plain_present_value(self, flows, share, r):
        res = split_cash_flow_value(flows, [share, 1.0 - share], [r, r])
        assert res.value == pytest.approx(
            discount_cash_flows(flows, r).value, rel=1e-9, abs=1e-6
        )

    def test_labels(self):
        flows = pd.Series([10.0, 20.0], index=pd.Index([2027, 2028], name="year"))
        shares = pd.Series({"stable": 0.25, "volatile": 0.75})
        rates = pd.Series({"volatile": 0.12, "stable": 0.06})
        res = split_cash_flow_value(flows, shares, rates)
        assert list(res.component_values.index) == ["stable", "volatile"]
        assert list(res.present_values.index) == [2027, 2028]
        assert list(res.present_values.columns) == ["stable", "volatile"]
        assert res.component_values["stable"] == pytest.approx(
            2.5 / 1.06 + 5.0 / 1.06**2
        )

    def test_shapes(self):
        with pytest.raises(ValueError, match="discount_rates"):
            split_cash_flow_value([1.0, 2.0], [0.5, 0.5], [0.1, 0.1, 0.1])

    def test_domain(self):
        with pytest.raises(ValueError, match="add up to one"):
            split_cash_flow_value([1.0], [0.5, 0.4], [0.1, 0.1])
        with pytest.raises(ValueError, match="non-negative"):
            split_cash_flow_value([1.0], [1.5, -0.5], [0.1, 0.1])
        with pytest.raises(ValueError, match="greater than -1"):
            split_cash_flow_value([1.0], [0.5, 0.5], [-1.0, 0.1])
        with iv.config_context(invalid="nan"):
            res = split_cash_flow_value([1.0], [0.5, 0.5], [-1.5, 0.1])
        assert np.isnan(res.component_values[0])
        assert res.component_values[1] == pytest.approx(0.5 / 1.1)
        assert np.isnan(res.value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = split_cash_flow_value([1.0], [0.6, 0.6], [0.1, 0.1])
        assert np.isnan(res.value)


# Problem 5, p. 1068 (Russian ed.): eight sales of a Ken Griffey Jr. rookie
# card on eBay.
CARD_PRICES = [800.0, 200.0, 550.0, 500.0, 850.0, 400.0, 350.0, 650.0]
CARD_CONDITION = [
    "excellent",
    "poor",
    "good",
    "good",
    "excellent",
    "good",
    "poor",
    "excellent",
]


class TestComparableSales:
    def test_cards_in_good_condition(self):
        value = comparable_sales_value(CARD_PRICES, groups=CARD_CONDITION, group="good")
        assert value == pytest.approx(1450.0 / 3)
        median = comparable_sales_value(
            CARD_PRICES, groups=CARD_CONDITION, group="good", statistic="median"
        )
        assert median == pytest.approx(500.0)

    def test_all_sales(self):
        assert comparable_sales_value(CARD_PRICES) == pytest.approx(
            np.mean(CARD_PRICES)
        )
        assert comparable_sales_value([1.0, np.nan, 3.0]) == pytest.approx(2.0)

    def test_series_matched_by_label(self):
        prices = pd.Series({"a": 100.0, "b": 300.0, "c": 200.0})
        groups = pd.Series({"c": "x", "b": "y", "a": "x"})
        assert comparable_sales_value(
            prices, groups=groups, group="x"
        ) == pytest.approx(150.0)

    def test_errors(self):
        with pytest.raises(ValueError, match="statistic"):
            comparable_sales_value(CARD_PRICES, statistic="mode")
        with pytest.raises(ValueError, match="together"):
            comparable_sales_value(CARD_PRICES, groups=CARD_CONDITION)
        with pytest.raises(ValueError, match="mint"):
            comparable_sales_value(CARD_PRICES, groups=CARD_CONDITION, group="mint")
        with pytest.raises(ValueError, match="length"):
            comparable_sales_value(CARD_PRICES, groups=["good"], group="good")


class TestValuationApproach:
    @pytest.mark.book
    def test_three_categories(self):
        # Introduction to ch. 27, p. 1049 (Russian ed.): assets with cash
        # flows (DCF), without cash flows (relative valuation), with value
        # contingent on an event (option pricing).
        assert asset_valuation_approach(generates_cash_flows=True) == "dcf"
        assert asset_valuation_approach(generates_cash_flows=False) == "relative"
        assert (
            asset_valuation_approach(generates_cash_flows=True, contingent_value=True)
            == "option"
        )

    def test_flags_must_be_booleans(self):
        with pytest.raises(TypeError, match="generates_cash_flows"):
            asset_valuation_approach(generates_cash_flows="yes")


class TestArtTables:
    @pytest.mark.book
    def test_art_returns(self):
        # Table 27.1, p. 1062 (Russian ed.), Mei and Moses.
        table = art_returns()
        assert list(table.index) == ["1875-2010", "1910-2010", "1960-2010"]
        assert_allclose(table.loc["1875-2010"], [0.0463, 0.4430, 0.0802, 0.1779])
        assert_allclose(table.loc["1960-2010"], [0.0949, 0.1710, 0.1110, 0.1706])
        assert "source" in table.attrs

    @pytest.mark.book
    def test_art_correlations(self):
        # Table 27.2, p. 1063 (Russian ed.), 1961-2010.
        corr = art_correlations()
        assert_allclose(corr.to_numpy(), corr.to_numpy().T)
        assert corr.loc["Art", "S&P 500"] == pytest.approx(0.13)
        assert corr.loc["Art", "Treasury bonds"] == pytest.approx(-0.01)
        assert corr.loc["S&P 500", "Treasury bonds"] == pytest.approx(0.05)
        changed = art_correlations()
        changed.loc["Art", "Art"] = 0.0
        assert art_correlations().loc["Art", "Art"] == 1.0


def test_public_names_are_documented():
    for name in oa.__all__:
        assert getattr(oa, name).__doc__


# ---------------------------------------------------------------------------
# Regression tests of the finishing round: invalid inputs mask consistently
# ---------------------------------------------------------------------------
class TestSplitCashFlowMasks:
    def test_invalid_fractions_blank_every_output(self):
        with iv.config_context(invalid="nan"):
            res = split_cash_flow_value([100.0, 100.0], [0.7, 0.7], [0.1, 0.1])
        assert np.isnan(res.value)
        assert np.isnan(res.component_values).all()
        assert res.cash_flows.isna().all().all()
        assert res.present_values.isna().all().all()

    def test_negative_fraction_blanks_every_output(self):
        with iv.config_context(invalid="nan"):
            res = split_cash_flow_value(
                pd.Series([100.0], index=[2027]),
                pd.Series({"stable": 1.2, "volatile": -0.2}),
                0.1,
            )
        assert np.isnan(res.value)
        assert res.component_values.isna().all()
        assert res.present_values.isna().all().all()
        assert list(res.present_values.columns) == ["stable", "volatile"]

    def test_invalid_rate_blanks_its_component_only(self):
        with iv.config_context(invalid="nan"):
            res = split_cash_flow_value([100.0], [0.4, 0.6], [0.1, -1.5])
        assert np.isnan(res.value)
        assert res.component_values[0] == pytest.approx(40.0 / 1.1)
        assert np.isnan(res.component_values[1])
        assert res.present_values.iloc[0, 0] == pytest.approx(40.0 / 1.1)
        assert np.isnan(res.present_values.iloc[0, 1])
        # The cash flows do not depend on the rates.
        assert_allclose(res.cash_flows.iloc[0], [40.0, 60.0])


def test_one_invalid_value_blanks_only_its_column():
    value = pd.DataFrame({"A": [1.0], "B": [2.0]})
    with iv.config_context(invalid="nan"):
        out = key_person_value(pd.Series({"A": 1.0, "B": -2.0}), value, relative=True)
    assert out["A"].tolist() == [0.0]
    assert out["B"].isna().all()
