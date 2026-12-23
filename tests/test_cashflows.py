from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import accounting as acc
from investval import cashflows as cf
from investval import tvm
from investval.dcf import discount_cash_flows
from investval.exceptions import InvalidInputWarning

money = st.floats(min_value=0.0, max_value=1e5, allow_nan=False)
signed_money = st.floats(min_value=-1e5, max_value=1e5, allow_nan=False)
rates = st.floats(min_value=0.0, max_value=0.6, allow_nan=False)

# Tesla operating income, years 1-10, $ million. The book's table (p. 368)
# prints -125, -107, -147, -142, -95, -10, 197, 292, 369, 421, but its NOL
# column (141, 266, 413, 555, 650, 661, 568, 371, 79) implies -147, -142,
# -95, -11 and +93 for years 2-6 (the printed years 3-6 look shifted down a
# row), and the text says income turns positive in year 6. The values below
# are consistent with the NOL column and the text; with the printed column
# year 9 taxes would be 36.4, not the printed 116.
TESLA_EBIT = [-125.0, -147.0, -142.0, -95.0, -11.0, 93.0, 197.0, 292.0, 369.0, 421.0]


# ---------------------------------------------------------------------------
# Taxes
# ---------------------------------------------------------------------------
class TestEffectiveTaxRate:
    @pytest.mark.book
    def test_xerox(self):
        # Book, illustration 9.6 (p. 356): Xerox 1998, taxes 207 on taxable
        # income 763.
        assert cf.effective_tax_rate(207.0, 763.0) == pytest.approx(0.2713, abs=5e-5)

    def test_weighted_marginal_tax_rate(self):
        # Book, ch. 10 (p. 364): income-weighted average of country rates.
        out = cf.weighted_marginal_tax_rate([0.35, 0.20], [300.0, 100.0])
        assert out == pytest.approx((0.35 * 300 + 0.20 * 100) / 400)

    def test_weighted_rate_per_firm(self):
        rates_ = pd.DataFrame(
            {"US": [0.35, 0.35], "IE": [0.125, 0.125]}, index=["a", "b"]
        )
        income = pd.DataFrame(
            {"US": [100.0, 0.0], "IE": [100.0, 50.0]}, index=["a", "b"]
        )
        out = cf.weighted_marginal_tax_rate(rates_, income)
        assert list(out.index) == ["a", "b"]
        assert_allclose(out.to_numpy(), [0.2375, 0.125])
        arr = cf.weighted_marginal_tax_rate(rates_.to_numpy(), income.to_numpy())
        assert arr.shape == (2,)

    def test_weighted_rate_needs_positive_income(self):
        with pytest.raises(ValueError, match="income"):
            cf.weighted_marginal_tax_rate([0.3, 0.2], [0.0, 0.0])
        with iv.config_context(invalid="nan"):
            out = cf.weighted_marginal_tax_rate(
                [[0.3, 0.2], [0.3, 0.2]], [[1.0, 1.0], [-1.0, 0.0]]
            )
        assert out[0] == pytest.approx(0.25) and np.isnan(out[1])


class TestTaxesWithNOL:
    @pytest.mark.book
    def test_tesla(self):
        # Book, illustration 10.2 (pp. 368-369): Tesla Motors, NOL of $141
        # million at the end of 2010, 40 % marginal tax rate.
        res = cf.taxes_with_nol(TESLA_EBIT, 141.0, 0.40)
        sched = res.schedule
        assert_allclose(
            sched["ending_nol"],
            [266.0, 413.0, 555.0, 650.0, 661.0, 568.0, 371.0, 79.0, 0.0, 0.0],
            atol=0.5,
        )
        assert_allclose(sched["taxes"].iloc[:8], 0.0)
        assert sched["taxes"].iloc[8] == pytest.approx(116.0, abs=0.5)
        assert sched["taxes"].iloc[9] == pytest.approx(168.0, abs=0.5)
        assert sched["taxable_income"].iloc[9] == pytest.approx(421.0, abs=0.5)
        # Year 9: the book prints taxable income of $289 million and a 31.40 %
        # tax rate; from its rounded inputs (369 - 79) the figures are 290 and
        # 116 / 369 = 31.44 %, a difference from the rounding of operating
        # income to whole millions.
        assert sched["taxable_income"].iloc[8] == pytest.approx(289.0, rel=5e-3)
        assert sched["effective_tax_rate"].iloc[8] == pytest.approx(0.3140, rel=5e-3)
        assert sched["effective_tax_rate"].iloc[9] == pytest.approx(0.40, abs=5e-5)
        assert_allclose(sched["effective_tax_rate"].iloc[:8], 0.0)
        assert res.ending_nol == 0.0

    @pytest.mark.book
    def test_tesla_printed_years(self):
        # Book, illustration 10.2 (p. 368): from the NOL of $568 million at
        # the end of year 6, with the printed operating income of years 7-10.
        res = cf.taxes_with_nol([197.0, 292.0, 369.0, 421.0], 568.0, 0.40)
        assert_allclose(res.schedule["ending_nol"], [371.0, 79.0, 0.0, 0.0])
        assert_allclose(res.schedule["taxable_income"], [0.0, 0.0, 290.0, 421.0])
        assert_allclose(res.schedule["taxes"], [0.0, 0.0, 116.0, 168.4])
        assert res.total_taxes == pytest.approx(284.4)
        assert res.total_tax_savings == pytest.approx(0.40 * 568.0)

    def test_schedule_layout(self):
        ebit = pd.Series([-10.0, 50.0], index=[2026, 2027])
        res = cf.taxes_with_nol(ebit, 20.0, [0.3, 0.4])
        assert list(res.schedule.index) == [2026, 2027]
        assert list(res.schedule.columns) == [
            "ebit",
            "beginning_nol",
            "nol_used",
            "ending_nol",
            "taxable_income",
            "taxes",
            "effective_tax_rate",
            "after_tax_operating_income",
            "tax_savings",
        ]
        row = res.schedule.loc[2027]
        assert row["beginning_nol"] == pytest.approx(30.0)
        assert row["taxes"] == pytest.approx(0.4 * 20.0)
        assert row["after_tax_operating_income"] == pytest.approx(42.0)

    @given(st.lists(signed_money, min_size=1, max_size=12), money, rates)
    def test_conservation(self, ebit, nol, t):
        res = cf.taxes_with_nol(ebit, nol, t)
        sched = res.schedule
        positive = np.clip(ebit, 0.0, None).sum()
        losses = np.clip(-np.asarray(ebit), 0.0, None).sum()
        assert res.ending_nol == pytest.approx(
            nol + losses - sched["nol_used"].sum(), rel=1e-9, abs=1e-6
        )
        assert (sched["taxes"] >= 0.0).all()
        # Every dollar of positive income is either taxed or sheltered.
        assert res.total_taxes + res.total_tax_savings == pytest.approx(
            t * positive, rel=1e-9, abs=1e-6
        )
        # A larger starting NOL never raises taxes.
        assert cf.taxes_with_nol(ebit, nol + 100.0, t).total_taxes <= (
            res.total_taxes + 1e-9
        )

    def test_missing_ebit_propagates(self):
        res = cf.taxes_with_nol([10.0, np.nan, 10.0], 5.0, 0.3)
        assert np.isnan(res.schedule["taxes"].iloc[1])
        assert np.isnan(res.ending_nol)

    def test_invalid_inputs(self):
        with pytest.raises(ValueError, match="nol"):
            cf.taxes_with_nol([10.0], -1.0, 0.3)
        with pytest.raises(ValueError, match="tax_rate"):
            cf.taxes_with_nol([10.0, 20.0], 0.0, [0.3, 1.2])
        with iv.config_context(invalid="nan"):
            res = cf.taxes_with_nol([10.0], -1.0, 0.3)
        assert np.isnan(res.total_taxes) and res.schedule["taxes"].isna().all()
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = cf.taxes_with_nol([10.0], 0.0, -0.1)
        assert np.isnan(res.total_taxes) and res.ending_nol == 0.0

    def test_invalid_rate_blanks_only_its_year(self):
        # The NOL path does not depend on the tax rate; the taxes of the year
        # with the invalid rate are nan, the other years are unaffected.
        with iv.config_context(invalid="nan"):
            res = cf.taxes_with_nol([-10.0, 30.0, 40.0], 5.0, [0.3, 1.5, 0.4])
        sched = res.schedule
        assert_allclose(sched["ending_nol"], [15.0, 0.0, 0.0])
        assert np.isnan(sched["taxes"].iloc[1])
        assert sched["taxes"].iloc[0] == 0.0
        assert sched["taxes"].iloc[2] == pytest.approx(16.0)

    def test_tax_rate_series_matched_by_label(self):
        ebit = pd.Series([10.0, 20.0], index=[1, 2])
        rates = pd.Series([0.4, 0.2], index=[2, 1])
        res = cf.taxes_with_nol(ebit, 0.0, rates)
        assert_allclose(res.schedule["taxes"], [2.0, 8.0])

    def test_missing_nol_propagates_without_error(self):
        res = cf.taxes_with_nol([10.0], np.nan, 0.3)
        assert np.isnan(res.total_taxes)

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="at least one"):
            cf.taxes_with_nol([], 0.0, 0.3)
        with pytest.raises(TypeError, match="nol"):
            cf.taxes_with_nol([1.0, 2.0], [0.0, 1.0], 0.3)
        with pytest.raises(ValueError):
            cf.taxes_with_nol([1.0, 2.0], 0.0, [0.3, 0.3, 0.3])


class TestConvoy:
    """Book, illustration 10.1 (pp. 365-367): Convoy Inc."""

    YEARS = np.arange(1, 6)
    EBIT = 150.0 * 1.10**YEARS
    REINVESTMENT = 30.0 * 1.10**YEARS

    def _value(self, tax_rate, terminal_tax_rate):
        # Convoy reports total reinvestment, passed as net capex with no
        # separate change in working capital.
        flows = cf.fcff(self.EBIT, tax_rate, self.REINVESTMENT, 0.0)
        terminal_fcff = cf.fcff(
            self.EBIT[-1] * 1.05, terminal_tax_rate, self.REINVESTMENT[-1] * 1.05, 0.0
        )
        terminal = tvm.growing_perpetuity_present_value(terminal_fcff, 0.09, 0.05)
        return discount_cash_flows(flows, 0.09, terminal_value=terminal)

    @pytest.mark.book
    def test_effective_rate_forever(self):
        res = self._value(0.20, 0.20)
        assert res.terminal_value == pytest.approx(3804.83, abs=0.005)
        assert_allclose(
            res.projection["present_value"].iloc[:4],
            [90.83, 91.66, 92.50, 93.35],
            atol=0.005,
        )
        assert res.projection["present_value"].iloc[4] + res.pv_terminal_value == (
            pytest.approx(2567.08, abs=0.005)
        )
        assert res.value == pytest.approx(2935.42, abs=0.005)

    @pytest.mark.book
    def test_marginal_rate_forever(self):
        res = self._value(0.40, 0.40)
        assert res.terminal_value == pytest.approx(2536.55, abs=0.005)
        assert_allclose(
            res.projection["present_value"].iloc[:4],
            [60.55, 61.11, 61.67, 62.23],
            atol=0.005,
        )
        assert res.value == pytest.approx(1956.94, abs=0.005)
        # Deferred taxes of $200 million paid in four equal instalments.
        pv_deferred = cf.deferred_tax_present_value(200.0, 4, 0.09)
        assert pv_deferred == pytest.approx(161.99, abs=0.005)
        assert res.value - pv_deferred == pytest.approx(1794.96, abs=0.005)

    @pytest.mark.book
    def test_blended_rates(self):
        res = self._value(0.20, 0.40)
        assert res.projection["present_value"].iloc[4] + res.pv_terminal_value == (
            pytest.approx(1742.79, abs=0.005)
        )
        assert res.value == pytest.approx(2111.12, abs=0.005)
        liability = cf.deferred_tax_liability(
            self.EBIT, 0.40, 0.20, base_liability=200.0
        )
        assert liability[-1] == pytest.approx(401.47, abs=0.005)
        # Paid over ten years starting in year 6.
        pv_deferred = cf.deferred_tax_present_value(liability[-1], 10, 0.09, deferral=5)
        assert pv_deferred == pytest.approx(167.45, abs=0.005)
        assert res.value - pv_deferred == pytest.approx(1943.67, abs=0.005)


class TestDeferredTaxes:
    def test_liability_path(self):
        out = cf.deferred_tax_liability([100.0, 200.0], 0.35, 0.25, base_liability=10.0)
        assert_allclose(out, [20.0, 40.0])

    def test_scalar_and_series(self):
        assert cf.deferred_tax_liability(100.0, 0.35, 0.25) == pytest.approx(10.0)
        s = pd.Series([100.0, 200.0], index=[2026, 2027])
        out = cf.deferred_tax_liability(s, 0.35, 0.25)
        assert list(out.index) == [2026, 2027]
        assert_allclose(out.to_numpy(), [10.0, 30.0])

    def test_scenarios_along_last_axis(self):
        out = cf.deferred_tax_liability(
            np.ones((2, 3)) * 100.0, 0.4, np.array([[0.2], [0.3]])
        )
        assert_allclose(out, [[20.0, 40.0, 60.0], [10.0, 20.0, 30.0]])

    @given(money, st.integers(1, 30), st.floats(0.0, 0.3))
    def test_present_value_is_an_annuity(self, liability, n, rate):
        out = cf.deferred_tax_present_value(liability, n, rate)
        assert out == pytest.approx(tvm.annuity_present_value(liability / n, rate, n))

    def test_present_value_invalid(self):
        with pytest.raises(ValueError, match="n_years"):
            cf.deferred_tax_present_value(100.0, 0, 0.09)
        with iv.config_context(invalid="nan"):
            out = cf.deferred_tax_present_value(100.0, np.array([4.0, -1.0]), 0.09)
        assert np.isfinite(out[0]) and np.isnan(out[1])
        with pytest.raises(ValueError, match="discount_rate must be greater than -1"):
            cf.deferred_tax_present_value(100.0, 4, -1.0)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning, match="discount_rate") as record,
        ):
            out = cf.deferred_tax_present_value(100.0, 4, -1.5)
        assert len(record) == 1 and np.isnan(out)
        with iv.config_context(invalid="nan"):
            out = cf.deferred_tax_present_value(100.0, 4, np.array([0.09, -1.5]))
        assert np.isfinite(out[0]) and np.isnan(out[1])

    def test_present_value_negative_deferral(self):
        with pytest.raises(ValueError, match="deferral"):
            cf.deferred_tax_present_value(100.0, 4, 0.09, deferral=-3.0)
        with iv.config_context(invalid="nan"):
            out = cf.deferred_tax_present_value(100.0, 4, 0.09, deferral=-3.0)
        assert np.isnan(out)

    def test_liability_missing_year_same_for_all_kinds(self):
        ebit = [100.0, np.nan, 100.0]
        arr = cf.deferred_tax_liability(np.array(ebit), 0.4, 0.2)
        ser = cf.deferred_tax_liability(pd.Series(ebit), 0.4, 0.2)
        frame = cf.deferred_tax_liability(pd.DataFrame([ebit]), 0.4, 0.2)
        for out in (arr, ser.to_numpy(), frame.to_numpy()[0]):
            assert out[0] == pytest.approx(20.0)
            assert np.isnan(out[1]) and np.isnan(out[2])


class TestRDTaxBenefit:
    @pytest.mark.book
    def test_amgen(self):
        # Book, illustration 10.3 (p. 370): R&D of $3030 million, amortization
        # of $1694 million, 35 % tax rate. The book subtracts 1060.5 - 592.9
        # and prints $468.6 million; the difference is $467.6 million.
        assert cf.expensing_tax_benefit(3030.0, 1694.0, 0.35) == pytest.approx(
            467.6, abs=0.05
        )
        out = cf.after_tax_operating_income(
            5594.0, 0.35, capitalized_expense=3030.0, capitalized_amortization=1694.0
        )
        assert out == pytest.approx(4972.0, abs=0.5)
        # Same figure from the adjusted pre-tax operating income plus the tax
        # benefit.
        assert 6930.0 * 0.65 + cf.expensing_tax_benefit(3030.0, 1694.0, 0.35) == (
            pytest.approx(out)
        )

    def test_plain_after_tax_operating_income(self):
        assert cf.after_tax_operating_income(150.0, 0.2) == pytest.approx(120.0)


# ---------------------------------------------------------------------------
# Reinvestment
# ---------------------------------------------------------------------------
class TestNetCapitalExpenditure:
    @pytest.mark.book
    def test_asset_sales(self):
        # Book, ch. 9 (p. 352): capex 500, depreciation 300, asset sales 120.
        assert cf.net_capital_expenditure(500.0, 300.0, asset_sales=120.0) == (
            pytest.approx(80.0)
        )

    @pytest.mark.book
    def test_amgen(self):
        # Book, illustration 10.5 (pp. 375-376): capex 1646, depreciation 1073,
        # R&D 3030, amortization of the research asset 1694.
        out = cf.net_capital_expenditure(
            1646.0, 1073.0, capitalized_expense=3030.0, capitalized_amortization=1694.0
        )
        assert out == pytest.approx(1909.0, abs=0.5)

    @pytest.mark.book
    def test_cisco(self):
        # Book, illustration 10.6 (p. 377): the summary table prints the R&D
        # amortization as 484.99, a typo for the 484.60 of the R&D table; the
        # printed total 3723.40 uses 484.60.
        out = cf.net_capital_expenditure(
            584.0,
            486.0,
            acquisitions=2516.0,
            capitalized_expense=1594.0,
            capitalized_amortization=484.60,
        )
        assert out == pytest.approx(3723.40, abs=0.005)

    @pytest.mark.book
    def test_reliance_yearly(self):
        # Book, illustration 10.4 (p. 374): yearly net capex, 1997-2000.
        capex = np.array([24077.0, 23247.0, 18223.0, 21118.0])
        depreciation = np.array([4101.0, 6673.0, 8550.0, 12784.0])
        out = cf.net_capital_expenditure(capex, depreciation)
        assert_allclose(out, [19976.0, 16574.0, 9673.0, 8334.0])
        assert out.mean() == pytest.approx(13639.0, abs=0.5)

    @pytest.mark.book
    def test_reliance_normalized(self):
        # Book, illustration 10.4 (p. 374): average capex of 1997-2000 less the
        # current depreciation. The text prints "21 166 - 12 784 = 8382", but
        # the average in its own table is 21 666, so the normalized net capex
        # is 8882.
        capex = [24077.0, 23247.0, 18223.0, 21118.0]
        out = cf.normalized_net_capital_expenditure(capex, 12784.0)
        assert out == pytest.approx(8882.0, abs=0.5)

    def test_normalized_per_firm(self):
        capex = pd.DataFrame([[10.0, 20.0, 30.0], [5.0, 5.0, 5.0]], index=["a", "b"])
        out = cf.normalized_net_capital_expenditure(
            capex, pd.Series([12.0, 1.0], index=["a", "b"])
        )
        assert list(out.index) == ["a", "b"]
        assert_allclose(out.to_numpy(), [8.0, 4.0])
        arr = cf.normalized_net_capital_expenditure(
            capex.to_numpy(), np.array([12.0, 1.0])
        )
        assert_allclose(arr, [8.0, 4.0])
        assert (
            type(cf.normalized_net_capital_expenditure(pd.Series([1.0, 3.0]), 1.0))
            is float
        )

    def test_normalized_needs_history(self):
        with pytest.raises(ValueError, match="capex"):
            cf.normalized_net_capital_expenditure([], 1.0)

    @given(money, money, money, money, money, rates)
    def test_capitalizing_leaves_fcff_unchanged(self, capex, dep, dwc, rd, amort, t):
        # Book, illustration 10.5 (p. 376): the adjustments to after-tax
        # operating income and to net capex cancel in the free cash flow.
        ebit = 1000.0
        plain = cf.fcff(ebit, t, cf.net_capital_expenditure(capex, dep), dwc)
        adjusted = (
            cf.after_tax_operating_income(
                ebit, t, capitalized_expense=rd, capitalized_amortization=amort
            )
            - cf.net_capital_expenditure(
                capex, dep, capitalized_expense=rd, capitalized_amortization=amort
            )
            - dwc
        )
        assert adjusted == pytest.approx(plain, rel=1e-9, abs=1e-6)


class TestWorkingCapital:
    @pytest.mark.book
    def test_marks_and_spencer(self):
        # Book, illustration 10.7 (p. 380): 1999 and 2000; cash includes
        # marketable securities, short-term debt is removed from current
        # liabilities.
        current_assets = np.array([3252.0, 3629.0])
        cash = np.array([282.0 + 204.0, 301.0 + 386.0])
        current_liabilities = np.array([2031.0, 2162.0])
        short_term_debt = np.array([913.0, 1169.0])
        out = cf.non_cash_working_capital(
            current_assets, cash, current_liabilities, short_term_debt
        )
        assert_allclose(out, [1648.0, 1949.0])
        assert_allclose(
            acc.net_working_capital(current_assets, current_liabilities),
            [1221.0, 1467.0],
        )

    @pytest.mark.book
    def test_gap(self):
        # Book, illustration 10.8 (pp. 381-382). Inventory is $1904 million in
        # the text; the table prints 1902, a typo (its change, 442, and total,
        # 470, need 1904).
        wc_2000 = cf.non_cash_working_capital(1904.0 + 335.0, 0.0, 1067.0 + 702.0, 0.0)
        wc_1999 = cf.non_cash_working_capital(1462.0 + 285.0, 0.0, 806.0 + 778.0, 0.0)
        assert wc_2000 == pytest.approx(470.0)
        assert wc_1999 == pytest.approx(163.0)
        wc = pd.Series([wc_1999, wc_2000], index=[1999, 2000])
        revenue = pd.Series([11635.0, 13673.0], index=[1999, 2000])
        change = cf.change_in_working_capital(wc)
        assert list(change.index) == [2000]
        assert change[2000] == pytest.approx(307.0)
        ratio = cf.working_capital_ratio(wc, revenue)
        assert_allclose(ratio.to_numpy(), [0.0140, 0.0344], atol=5e-5)
        marginal = cf.marginal_working_capital_ratio(wc, revenue)
        assert marginal[2000] == pytest.approx(0.1506, abs=5e-5)

    @pytest.mark.book
    def test_gap_projection_from_last_change(self):
        # Book, illustration 10.8 (p. 383), approach 1: last year's change of
        # $307 million grown with earnings at 10 % a year. It needs only
        # growth arithmetic; the levels it implies give back the same changes.
        expected = [337.70, 371.47, 408.62, 449.48, 494.43]
        changes = 307.0 * 1.10 ** np.arange(1, 6)
        assert_allclose(changes, expected, atol=0.005)
        levels = 470.0 + np.concatenate([[0.0], np.cumsum(changes)])
        assert_allclose(cf.change_in_working_capital(levels), expected, atol=0.005)

    @pytest.mark.book
    @pytest.mark.parametrize(
        ("ratio", "expected"),
        [
            # The book prints 3.44 % but uses 470 / 13 673 = 3.4375 %.
            (470.0 / 13673.0, [47.00, 51.70, 56.87, 62.56, 68.81]),
            (307.0 / 2038.0, [205.97, 226.56, 249.22, 274.14, 301.56]),
            (0.045, [61.53, 67.68, 74.45, 81.89, 90.08]),
            (0.0754, [103.09, 113.40, 124.74, 137.22, 150.94]),
        ],
        ids=["current", "marginal", "historical", "industry"],
    )
    def test_gap_projections(self, ratio, expected):
        # Book, illustration 10.8 (pp. 382-383): revenue growing 10 % a year;
        # approaches 2-5 apply a working capital ratio to revenue.
        revenue = 13673.0 * 1.10 ** np.arange(6)
        out = cf.change_in_working_capital(ratio * revenue)
        assert_allclose(out, expected, atol=0.005)

    @pytest.mark.book
    def test_falling_working_capital_ratio(self):
        # Book, ch. 10 (pp. 383-384): non-cash working capital falls from 10 %
        # to 6 % of revenue over four years. The table prints year-2 revenue
        # as 1212.00 (a typo for 1210.00: its working capital, 96.80, is 8 %
        # of 1210) and the year-3 change as -0.63 (93.17 - 96.80 = -3.63).
        revenue = 1000.0 * 1.10 ** np.arange(6)
        wc = np.array([0.10, 0.09, 0.08, 0.07, 0.06, 0.06]) * revenue
        assert_allclose(wc, [100.0, 99.0, 96.80, 93.17, 87.85, 96.63], atol=0.005)
        out = cf.change_in_working_capital(wc)
        assert_allclose(out, [-1.00, -2.20, -3.63, -5.32, 8.78], atol=0.005)

    @given(st.lists(signed_money, min_size=2, max_size=10))
    def test_changes_add_up_to_levels(self, levels):
        changes = cf.change_in_working_capital(levels)
        assert_allclose(levels[0] + np.cumsum(changes), levels[1:], atol=1e-6)

    def test_change_kinds(self):
        frame = pd.DataFrame(
            [[1.0, 3.0, 6.0], [2.0, 2.0, 1.0]], columns=[2025, 2026, 2027]
        )
        out = cf.change_in_working_capital(frame)
        assert list(out.columns) == [2026, 2027]
        assert_allclose(out.to_numpy(), [[2.0, 3.0], [0.0, -1.0]])
        assert cf.change_in_working_capital(np.ones((2, 4))).shape == (2, 3)
        with pytest.raises(ValueError, match="two periods"):
            cf.change_in_working_capital([5.0])

    def test_marginal_ratio_invalid(self):
        with pytest.raises(ValueError, match="revenue"):
            cf.marginal_working_capital_ratio([1.0, 2.0], [10.0, 10.0])
        with iv.config_context(invalid="nan"):
            out = cf.marginal_working_capital_ratio([1.0, 2.0, 4.0], [10.0, 10.0, 20.0])
        assert np.isnan(out[0]) and out[1] == pytest.approx(0.2)


class TestReinvestmentAndFCFF:
    def test_values(self):
        assert cf.reinvestment(30.0, 10.0) == pytest.approx(40.0)
        # Convoy, book illustration 10.1, year 1: 165 x 0.8 - 33.
        assert cf.fcff(165.0, 0.20, 33.0, 0.0) == pytest.approx(99.0)

    def test_newell_stores_review_question(self):
        # Book, ch. 10 review question 6a (p. 388), no printed answer: revenue
        # of $1 billion growing 10 %, working capital 5 % of revenue, after-tax
        # operating income $80 million growing with revenue, no net capex.
        dwc = cf.change_in_working_capital(0.05 * np.array([1000.0, 1100.0]))[0]
        assert dwc == pytest.approx(5.0)
        assert cf.after_tax_operating_income(88.0 / 0.7, 0.3) - cf.reinvestment(
            0.0, dwc
        ) == pytest.approx(83.0)

    @given(money, rates, money, signed_money)
    def test_fcff_is_income_less_reinvestment(self, ebit, t, net_capex, dwc):
        assert cf.fcff(ebit, t, net_capex, dwc) == pytest.approx(
            cf.after_tax_operating_income(ebit, t) - cf.reinvestment(net_capex, dwc),
            rel=1e-12,
            abs=1e-6,
        )


# ---------------------------------------------------------------------------
# Kinds and invalid inputs of the element-wise formulas
# ---------------------------------------------------------------------------
FORMULAS = [
    (cf.effective_tax_rate, (207.0, 763.0)),
    (cf.expensing_tax_benefit, (3030.0, 1694.0, 0.35)),
    (cf.after_tax_operating_income, (5594.0, 0.35)),
    (cf.net_capital_expenditure, (584.0, 486.0)),
    (cf.non_cash_working_capital, (3252.0, 486.0, 2031.0, 913.0)),
    (cf.working_capital_ratio, (470.0, 13673.0)),
    (cf.reinvestment, (30.0, 10.0)),
    (cf.fcff, (150.0, 0.2, 20.0, 10.0)),
    (cf.deferred_tax_present_value, (200.0, 4.0, 0.09)),
]
FORMULA_IDS = [f.__name__ for f, _ in FORMULAS]


@pytest.mark.parametrize(("func", "args"), FORMULAS, ids=FORMULA_IDS)
def test_float_in_float_out(func, args):
    assert type(func(*args)) is float


@pytest.mark.parametrize(("func", "args"), FORMULAS, ids=FORMULA_IDS)
def test_series_keeps_index(func, args):
    first = pd.Series([args[0], args[0] * 1.1], index=["x", "y"])
    out = func(first, *args[1:])
    assert isinstance(out, pd.Series)
    assert list(out.index) == ["x", "y"]
    assert out["y"] == pytest.approx(func(args[0] * 1.1, *args[1:]))


@pytest.mark.parametrize(("func", "args"), FORMULAS, ids=FORMULA_IDS)
def test_arrays_broadcast(func, args):
    first = np.array([[args[0]], [args[0] * 1.1]])
    second = np.array([args[1], args[1] * 1.1, args[1] * 1.2])
    out = func(first, second, *args[2:])
    assert out.shape == (2, 3)
    assert out[1, 2] == pytest.approx(func(args[0] * 1.1, args[1] * 1.2, *args[2:]))


DOMAIN_CHECKS = [
    (cf.effective_tax_rate, (207.0, 763.0), 1, 0.0, "taxable_income"),
    (cf.working_capital_ratio, (470.0, 13673.0), 1, 0.0, "revenue"),
    (cf.deferred_tax_present_value, (200.0, 4.0, 0.09), 1, 0.0, "n_years"),
]
CHECK_IDS = [f"{f.__name__}-{bad}" for f, _, _, bad, _ in DOMAIN_CHECKS]


def _with(args, position, value):
    out = list(args)
    out[position] = value
    return out


@pytest.mark.parametrize(
    ("func", "args", "position", "bad", "name"), DOMAIN_CHECKS, ids=CHECK_IDS
)
def test_invalid_raises(func, args, position, bad, name):
    with pytest.raises(ValueError, match=name):
        func(*_with(args, position, bad))


@pytest.mark.parametrize(
    ("func", "args", "position", "bad", "name"), DOMAIN_CHECKS, ids=CHECK_IDS
)
def test_invalid_nan_policy(func, args, position, bad, name):
    values = np.array([args[position], bad])
    with iv.config_context(invalid="nan"):
        out = func(*_with(args, position, values))
    assert out[0] == pytest.approx(func(*args))
    assert np.isnan(out[1])


@pytest.mark.parametrize(
    ("func", "args", "position", "bad", "name"), DOMAIN_CHECKS, ids=CHECK_IDS
)
def test_invalid_warn_policy(func, args, position, bad, name):
    with (
        iv.config_context(invalid="warn"),
        pytest.warns(InvalidInputWarning, match=name),
    ):
        out = func(*_with(args, position, bad))
    assert np.isnan(out)


# ---------------------------------------------------------------------------
# Labels, missing values and policies of the non-elementwise functions
# ---------------------------------------------------------------------------
class TestLabelsAndPolicies:
    def test_weighted_rate_matches_columns_by_label(self):
        rates_ = pd.DataFrame({"US": [0.35], "IE": [0.125]})
        income = pd.DataFrame({"IE": [100.0], "US": [300.0]})
        out = cf.weighted_marginal_tax_rate(rates_, income)
        assert out.iloc[0] == pytest.approx((0.35 * 300 + 0.125 * 100) / 400)
        s_rates = pd.Series({"US": 0.35, "IE": 0.125})
        s_income = pd.Series({"IE": 100.0, "US": 300.0})
        assert cf.weighted_marginal_tax_rate(s_rates, s_income) == pytest.approx(
            0.29375
        )

    def test_weighted_rate_missing_income_is_nan_not_error(self):
        assert np.isnan(cf.weighted_marginal_tax_rate([0.3, 0.2], [100.0, np.nan]))

    def test_weighted_rate_warn_policy(self):
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning, match="income"),
        ):
            assert np.isnan(cf.weighted_marginal_tax_rate([0.3, 0.2], [0.0, 0.0]))

    def test_marginal_ratio_warn_policy_and_broadcasting(self):
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning, match="revenue"),
        ):
            out = cf.marginal_working_capital_ratio([1.0, 2.0], [10.0, 10.0])
        assert np.isnan(out[0])
        wc = np.array([[10.0, 12.0, 15.0], [5.0, 6.0, 8.0]])
        out = cf.marginal_working_capital_ratio(wc, np.array([100.0, 120.0, 150.0]))
        assert out.shape == (2, 2)
        assert_allclose(out, [[0.1, 0.1], [0.05, 2.0 / 30.0]])

    def test_non_numeric_working_capital(self):
        with pytest.raises(TypeError, match="working_capital"):
            cf.change_in_working_capital(["a", "b"])

    def test_infinite_inputs_do_not_warn(self):
        # Warnings are errors in the test suite.
        res = cf.taxes_with_nol([np.inf], 0.0, 0.3)
        assert np.isinf(res.total_taxes) or np.isnan(res.total_taxes)
        assert np.isnan(cf.fcff(np.inf, 1.0, 0.0, 0.0))
        assert np.isnan(cf.change_in_working_capital([np.inf, np.inf])[0])
        assert np.isnan(cf.net_capital_expenditure(np.inf, np.inf))
