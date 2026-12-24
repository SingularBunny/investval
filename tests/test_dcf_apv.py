"""Tests for the adjusted present value approach (book chapter 15)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.cost_of_capital import capm_cost_of_equity, lever_beta, wacc
from investval.dcf import (
    APVResult,
    DCFResult,
    apv,
    debt_tax_benefits,
    expected_bankruptcy_cost,
    fcff_stable,
    rating_default_probability,
    unlevered_firm_value,
)
from investval.exceptions import InvalidInputWarning

# J. Crew debt schedule, illustration 15.5, p. 558 (Russian ed.): $1850
# million at the start of year 1, repaid in equal parts to $500 million in
# year 10 and kept there.
JCREW_DEBT = np.linspace(1850.0, 500.0, 10)


class TestRatingDefaultProbability:
    @pytest.mark.book
    def test_table_15_2(self):
        # Table 15.2, p. 557 (Russian ed.), Altman (2009).
        assert rating_default_probability("A") == pytest.approx(0.0066)
        assert rating_default_probability("BB+") == pytest.approx(0.10)
        assert rating_default_probability("D") == pytest.approx(1.0)
        out = rating_default_probability(["AAA", "A-", "CCC"])
        assert_allclose(out, [0.0007, 0.025, 0.5901])

    def test_series_and_missing(self):
        s = pd.Series(["AA", None, "B"], index=["x", "y", "z"])
        out = rating_default_probability(s)
        assert list(out.index) == ["x", "y", "z"]
        assert out["x"] == pytest.approx(0.0051)
        assert np.isnan(out["y"])
        assert out["z"] == pytest.approx(0.368)

    def test_custom_table(self):
        table = {"good": 0.01, "bad": 0.4}
        assert rating_default_probability("bad", table=table) == pytest.approx(0.4)
        assert_allclose(
            rating_default_probability(
                np.array(["good", "bad"]), table=pd.Series(table)
            ),
            [0.01, 0.4],
        )

    def test_unknown_rating(self):
        with pytest.raises(ValueError, match="unknown rating"):
            rating_default_probability("ZZZ")


class TestExpectedBankruptcyCost:
    @pytest.mark.book
    def test_jcrew(self):
        # Illustration 15.5, p. 558 (Russian ed.): (2321 + 305) x 0.30 x 0.20.
        assert expected_bankruptcy_cost(0.20, 0.30, 2321.0 + 305.0) == pytest.approx(
            158.0, abs=0.5
        )

    @pytest.mark.book
    def test_disney_current(self):
        # Illustration 15.8, p. 577 (Russian ed.): 0.66 % x (0.25 x 61 875).
        assert expected_bankruptcy_cost(0.0066, 0.25, 61_875.0) == pytest.approx(
            102.0, abs=0.5
        )

    def test_series_and_broadcast(self):
        p = pd.Series([0.01, 0.1], index=["a", "b"])
        out = expected_bankruptcy_cost(p, 0.25, 1000.0)
        assert list(out.index) == ["a", "b"]
        assert_allclose(out, [2.5, 25.0])
        grid = expected_bankruptcy_cost([0.01, 0.1], np.array([[0.1], [0.3]]), 100.0)
        assert grid.shape == (2, 2)

    def test_invalid(self):
        with pytest.raises(ValueError, match="probability_of_default"):
            expected_bankruptcy_cost(1.2, 0.25, 100.0)
        with pytest.raises(ValueError, match="bankruptcy_cost"):
            expected_bankruptcy_cost(0.1, -0.25, 100.0)
        with iv.config_context(invalid="nan"):
            out = expected_bankruptcy_cost([0.1, -0.1], 0.25, 100.0)
        assert out[0] == pytest.approx(2.5)
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(expected_bankruptcy_cost(0.1, 1.5, 100.0))


class TestDebtTaxBenefits:
    @pytest.mark.book
    def test_jcrew_schedule(self):
        # Illustration 15.5, p. 558 (Russian ed.). Benefits like 45.325 are
        # printed rounded up (45.33), hence slightly more than half a cent.
        res = debt_tax_benefits(JCREW_DEBT, 0.07, 0.35)
        assert isinstance(res, DCFResult)
        p = res.projection
        assert_allclose(
            p["interest_expense"],
            [129.5, 119.0, 108.5, 98.0, 87.5, 77.0, 66.5, 56.0, 45.5, 35.0],
            atol=0.005,
        )
        assert_allclose(
            p["tax_benefit"],
            [45.33, 41.65, 37.98, 34.30, 30.63, 26.95, 23.28, 19.60, 15.93, 12.25],
            atol=0.006,
        )
        assert_allclose(
            p["present_value"],
            [42.36, 36.38, 31.00, 26.17, 21.84, 17.96, 14.49, 11.41, 8.66, 6.23],
            atol=0.005,
        )
        # Perpetuity on the $500 million kept after year 10: 12.25 / 0.07 =
        # 175, worth 88.96 today; total 305.45.
        assert res.terminal_value == pytest.approx(175.0)
        assert res.pv_terminal_value == pytest.approx(88.96, abs=0.005)
        assert res.value == pytest.approx(305.45, abs=0.01)  # sum of rounded rows

    def test_permanent_debt_is_tc_d(self):
        # p. 556 (Russian ed.): t x kd x D / kd = t D.
        res = debt_tax_benefits(16_682.0, 0.06, 0.38)
        assert res.value == pytest.approx(16_682.0 * 0.38)
        assert res.projection.empty

    def test_no_perpetuity(self):
        res = debt_tax_benefits(JCREW_DEBT, 0.07, 0.35, perpetual=False)
        assert res.terminal_value == 0.0
        assert res.value == pytest.approx(res.pv_cash_flows)

    def test_other_discount_rate(self):
        # Variants discount the benefits at the unlevered cost of equity.
        res = debt_tax_benefits(1000.0, 0.06, 0.40, discount_rate=0.10)
        assert res.value == pytest.approx(0.40 * 0.06 * 1000.0 / 0.10)

    def test_per_year_rates_and_index(self):
        debt = pd.Series([100.0, 50.0], index=pd.Index([2021, 2022], name="year"))
        res = debt_tax_benefits(debt, [0.05, 0.06], [0.3, 0.2], perpetual=False)
        assert list(res.projection.index) == [2021, 2022]
        assert_allclose(res.projection["tax_benefit"], [1.5, 0.6])

    def test_invalid(self):
        with pytest.raises(ValueError, match="discount_rate"):
            debt_tax_benefits(100.0, 0.0, 0.3)
        with pytest.raises(ValueError, match="cost_of_debt"):
            debt_tax_benefits(JCREW_DEBT, [0.07, 0.07], 0.35)
        with pytest.raises(TypeError, match="perpetual"):
            debt_tax_benefits(100.0, 0.05, 0.3, perpetual="yes")
        with iv.config_context(invalid="nan"):
            res = debt_tax_benefits(100.0, 0.05, 0.3, discount_rate=-0.01)
        assert np.isnan(res.value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            debt_tax_benefits(100.0, 0.05, 0.3, discount_rate=0.0)


class TestUnleveredFirmValue:
    @pytest.mark.book
    def test_disney(self):
        # Illustration 15.8, p. 577 (Russian ed.): 61 875 - 16 682 x 0.38 +
        # 0.66 % x 0.25 x 61 875 = 55 638.
        out = unlevered_firm_value(
            61_875.0,
            16_682.0,
            0.38,
            probability_of_default=0.0066,
            bankruptcy_cost=0.25,
        )
        assert out == pytest.approx(55_638.0, abs=0.5)

    def test_series_and_broadcast(self):
        v = pd.Series([1000.0, 2000.0], index=["a", "b"])
        out = unlevered_firm_value(v, 100.0, 0.3)
        assert list(out.index) == ["a", "b"]
        assert_allclose(out, [970.0, 1970.0])
        assert unlevered_firm_value([1000.0, 2000.0], [[0.0], [100.0]], 0.3).shape == (
            2,
            2,
        )

    def test_invalid(self):
        with pytest.raises(ValueError, match="probability_of_default"):
            unlevered_firm_value(1000.0, 100.0, 0.3, probability_of_default=2.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(
                unlevered_firm_value(1000.0, 100.0, 0.3, bankruptcy_cost=-1.0)
            )


class TestApv:
    @pytest.mark.book
    def test_jcrew(self):
        # Illustration 15.5, pp. 557-558 (Russian ed.): unlevered cost of
        # equity 3.5 % + 1.00 x 5 % = 8.5 %; FCFF 230 (1 - 0.35)(1 - 3.5 % /
        # 14 %) = 112.125 growing 3.5 % -> $2321 million (the text misprints
        # the denominator as 0.085 - 0.0355 and adds a stray "- 1"); tax
        # benefits $305 million; bankruptcy costs 30 % of value with a 20 %
        # probability: $158 million; value $2469 million.
        ku = capm_cost_of_equity(0.035, 1.00, 0.05)
        assert ku == pytest.approx(0.085)
        fcff = 230.0 * (1.0 - 0.35) * (1.0 - 0.035 / 0.14)
        assert fcff == pytest.approx(112.125)
        unlevered = fcff_stable(fcff * 1.035, ku, 0.035)
        assert unlevered == pytest.approx(2321.0, abs=0.5)
        res = apv(
            unlevered,
            JCREW_DEBT,
            0.35,
            cost_of_debt=0.07,
            probability_of_default=0.20,
            bankruptcy_cost=0.30,
        )
        assert isinstance(res, APVResult)
        assert res.pv_tax_benefits == pytest.approx(305.45, abs=0.01)
        assert res.expected_bankruptcy_cost == pytest.approx(158.0, abs=0.5)
        assert res.value == pytest.approx(2469.0, abs=0.5)
        assert res.value == pytest.approx(
            res.unlevered_firm_value
            + res.pv_tax_benefits
            - res.expected_bankruptcy_cost
        )
        assert len(res.tax_benefits) == 10

    @pytest.mark.book
    def test_disney_at_40_percent(self):
        # Illustration 15.8, pp. 578-579 (Russian ed.): $24 750 million of
        # debt, tax benefits 9405, rating A (0.66 %), expected bankruptcy cost
        # (55 638 + 9405) x 0.25 x 0.0066 = 107, value 64 936.
        res = apv(
            55_638.0,
            24_750.0,
            0.38,
            probability_of_default=0.0066,
            bankruptcy_cost=0.25,
        )
        assert res.pv_tax_benefits == pytest.approx(9405.0, abs=0.5)
        assert res.expected_bankruptcy_cost == pytest.approx(107.0, abs=0.5)
        assert res.value == pytest.approx(64_936.0, abs=0.5)
        assert res.tax_benefits.empty

    def test_unlevered_base(self):
        # Step 5 of the book's procedure (p. 577) and question 7 take the
        # bankruptcy cost as a share of the unlevered firm value.
        res = apv(
            1000.0,
            200.0,
            0.4,
            probability_of_default=0.1,
            bankruptcy_cost=0.25,
            bankruptcy_cost_base="unlevered",
        )
        assert res.expected_bankruptcy_cost == pytest.approx(25.0)
        assert res.value == pytest.approx(1000.0 + 80.0 - 25.0)

    def test_no_bankruptcy_costs_makes_debt_free_lunch(self):
        # Box "APV without bankruptcy costs" (p. 560): value rises with debt.
        values = [apv(1000.0, d, 0.4).value for d in (0.0, 500.0, 1000.0)]
        assert values == sorted(values)
        assert values[0] == pytest.approx(1000.0)

    def test_bad_option(self):
        with pytest.raises(ValueError, match="bankruptcy_cost_base"):
            apv(1000.0, 100.0, 0.4, bankruptcy_cost_base="firm")

    def test_schedule_needs_cost_of_debt(self):
        with pytest.raises(ValueError, match="cost_of_debt"):
            apv(1000.0, [100.0, 50.0], 0.4)

    def test_scalar_unlevered_value(self):
        with pytest.raises(TypeError, match="unlevered_firm_value"):
            apv([1000.0, 2000.0], 100.0, 0.4)

    def test_invalid_probability(self):
        with pytest.raises(ValueError, match="probability_of_default"):
            apv(1000.0, 100.0, 0.4, probability_of_default=1.5)
        with iv.config_context(invalid="nan"):
            res = apv(1000.0, 100.0, 0.4, probability_of_default=1.5)
        assert np.isnan(res.value)

    def test_summary(self):
        res = apv(1000.0, 100.0, 0.4, probability_of_default=0.1, bankruptcy_cost=0.2)
        assert "pv_tax_benefits" in res.summary()

    @given(
        st.floats(min_value=1.0, max_value=1e4),
        st.floats(min_value=0.06, max_value=0.15),
        st.floats(min_value=0.01, max_value=0.05),
        st.floats(min_value=0.0, max_value=0.5),
        st.floats(min_value=0.0, max_value=0.8),
    )
    def test_equals_cost_of_capital_value(self, fcff, ku, rf, tax, leverage):
        # Under the book's assumptions - riskless permanent debt, no growth,
        # no bankruptcy costs, the Hamada levered beta - the APV value equals
        # the value from the cost of capital (Modigliani-Miller with taxes).
        if ku - rf < 0.005:
            return
        erp = 0.05
        unlevered = fcff / ku
        debt = leverage * unlevered
        res = apv(unlevered, debt, tax)
        equity = res.value - debt
        beta_u = (ku - rf) / erp
        ke = capm_cost_of_equity(rf, lever_beta(beta_u, debt / equity, tax), erp)
        kc = wacc(ke, rf, tax, debt / res.value)
        assert fcff_stable(fcff, kc, 0.0) == pytest.approx(res.value, rel=1e-9)


class TestReviewRegressions:
    """Defects found by an independent review of the area (R6)."""

    def test_schedule_series_aligned_on_labels(self):
        # A Series of rates is matched to the debt schedule by year, not by
        # position.
        debt = pd.Series([1000.0, 900.0, 800.0], index=[2011, 2012, 2013])
        rates = pd.Series([0.07, 0.06, 0.05], index=[2013, 2012, 2011])
        res = debt_tax_benefits(debt, rates, 0.35, perpetual=False)
        assert_allclose(res.projection["interest_expense"], [50.0, 54.0, 56.0])
        aligned = debt_tax_benefits(debt, rates.sort_index(), 0.35, perpetual=False)
        assert res.value == pytest.approx(aligned.value)
        # A year missing from the rates gives a missing benefit, as in pandas.
        partial = pd.Series([0.05, 0.06], index=[2011, 2012])
        res = debt_tax_benefits(debt, partial, 0.35, perpetual=False)
        assert list(res.projection.index) == [2011, 2012, 2013]
        assert np.isnan(res.projection["tax_benefit"].iloc[-1])
        assert np.isnan(res.value)

    def test_empty_schedule_is_worth_nothing(self):
        # No years of debt: no tax benefits (it raised a bare IndexError).
        res = debt_tax_benefits([], 0.07, 0.35)
        assert res.value == 0.0
        assert res.terminal_value == 0.0
        assert res.projection.empty
        assert apv(1000.0, np.array([]), 0.35, cost_of_debt=0.07).value == 1000.0

    def test_default_discount_rate_message(self):
        # The discount rate defaults to the cost of debt; say so in the error.
        with pytest.raises(ValueError, match="cost of debt"):
            debt_tax_benefits(100.0, 0.0, 0.3)

    def test_discount_rate_needs_cost_of_debt(self):
        # A permanent debt discounted at another rate needs the interest rate;
        # the discount rate was silently ignored (t D).
        with pytest.raises(ValueError, match="cost_of_debt"):
            apv(1000.0, 300.0, 0.4, discount_rate=0.10)
        res = apv(1000.0, 300.0, 0.4, cost_of_debt=0.07, discount_rate=0.10)
        assert res.pv_tax_benefits == pytest.approx(0.4 * 0.07 * 300.0 / 0.10)

    def test_permanent_debt_ignores_perpetual(self):
        # ``perpetual`` applies to a schedule; a permanent debt is permanent
        # with or without a cost of debt (it zeroed the benefits with one).
        plain = apv(1000.0, 300.0, 0.4, perpetual=False)
        with_rate = apv(1000.0, 300.0, 0.4, cost_of_debt=0.07, perpetual=False)
        assert plain.value == pytest.approx(1120.0)
        assert with_rate.value == pytest.approx(1120.0)
        with pytest.raises(TypeError, match="perpetual"):
            apv(1000.0, 300.0, 0.4, perpetual="no")

    def test_rating_dataframe_keeps_labels(self):
        ratings = pd.DataFrame({"x": ["A", "BB"], "y": ["D", None]}, index=["p", "q"])
        out = rating_default_probability(ratings)
        assert isinstance(out, pd.DataFrame)
        assert list(out.index) == ["p", "q"]
        assert list(out.columns) == ["x", "y"]
        assert out.loc["q", "x"] == pytest.approx(0.1663)
        assert np.isnan(out.loc["q", "y"])
        assert out.dtypes.eq(np.float64).all()
