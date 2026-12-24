from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import investval as iv
from investval.exceptions import InvalidInputWarning
from investval.tax import FlatTax, TaxBreakdownResult, TaxRegime
from investval.tax.russia import (
    CONTRIBUTIONS_BY_YEAR,
    EntrepreneurContributions,
    PersonalIncomeTax,
    PropertyTax,
    SimplifiedIncomeTax,
    SimplifiedProfitTax,
)

# Rent of a small portfolio: two parking spaces let at 20,000 a month each.
RENT = 480_000.0
FIXED_2026 = 57_390.0

money = st.floats(0.0, 1e8, allow_nan=False)


# ---------------------------------------------------------------------------
# The generic interface
# ---------------------------------------------------------------------------


class TestFlatTax:
    def test_taxes_income_after_expenses_interest_and_depreciation(self):
        res = FlatTax(0.4).breakdown(
            100.0, operating_expenses=20.0, interest_expense=10.0, depreciation=5.0
        )
        assert isinstance(res, TaxBreakdownResult)
        assert res.taxable_income == pytest.approx(65.0)
        assert res.tax == pytest.approx(26.0)
        assert res.total == pytest.approx(26.0)
        assert res.total_paid == pytest.approx(26.0)
        assert res.contributions == 0.0
        assert res.property_tax == 0.0
        assert res.effective_rate == pytest.approx(0.26)
        assert isinstance(res.total, float)

    def test_a_loss_saves_taxes_elsewhere(self):
        res = FlatTax(0.3).breakdown(100.0, operating_expenses=150.0)
        assert res.tax == pytest.approx(-15.0)

    def test_zero_rate_gives_zeros(self):
        res = FlatTax(0.0).breakdown(RENT)
        assert res.total == 0.0
        assert res.effective_rate == 0.0

    def test_is_a_regime_and_does_not_need_revenue(self):
        assert isinstance(FlatTax(0.2), TaxRegime)
        assert FlatTax(0.2).needs_revenue is False
        assert SimplifiedIncomeTax().needs_revenue is True

    def test_regimes_are_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            FlatTax(0.2).rate = 0.3  # type: ignore[misc]
        res = FlatTax(0.2).breakdown(10.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            res.total = 0.0  # type: ignore[misc]

    def test_result_views(self):
        res = SimplifiedIncomeTax().breakdown(RENT)
        series = res.to_series()
        assert series["regime"] == "simplified_income"
        assert series["tax_year"] == 2026
        assert "effective_rate" in res.summary()
        assert res.to_dict()["components"]["fixed_contributions"] == FIXED_2026

    def test_series_keeps_index(self):
        years = pd.Index([2026, 2027], name="year")
        rate = pd.Series([0.2, 0.3], index=years)
        res = FlatTax(rate).breakdown(pd.Series([100.0, 200.0], index=years))
        assert list(res.total.index) == [2026, 2027]
        assert res.total[2027] == pytest.approx(60.0)

    def test_broadcasting(self):
        res = FlatTax(np.array([0.1, 0.2])).breakdown(np.array([[100.0], [200.0]]))
        assert res.total.shape == (2, 2)
        assert res.total[1, 1] == pytest.approx(40.0)

    def test_rate_outside_unit_interval(self):
        with pytest.raises(ValueError, match="rate must lie in"):
            FlatTax(1.5).breakdown(100.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(FlatTax(-0.1).breakdown(100.0).total)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning, match="rate"),
        ):
            res = FlatTax(np.array([0.1, 2.0])).breakdown(100.0)
        assert res.total[0] == pytest.approx(10.0)
        assert np.isnan(res.total[1])


# ---------------------------------------------------------------------------
# Insurance contributions of a sole proprietor (art. 430)
# ---------------------------------------------------------------------------


class TestContributions:
    def test_fixed_part_does_not_depend_on_income(self):
        """Paid even when the property stood empty all year."""
        c = EntrepreneurContributions()
        assert c.tax_year == 2026
        assert c.fixed_part(0.0) == FIXED_2026
        assert c.extra_part(0.0) == 0.0

    def test_one_percent_above_the_threshold(self):
        c = EntrepreneurContributions()
        assert c.extra_part(RENT) == pytest.approx((480_000 - 300_000) * 0.01)
        assert c.total(RENT) == pytest.approx(57_390 + 1_800)

    def test_nothing_extra_below_the_threshold(self):
        assert EntrepreneurContributions().extra_part(250_000.0) == 0.0

    def test_extra_part_is_capped(self):
        assert EntrepreneurContributions().extra_part(40e6) == pytest.approx(321_818)

    def test_year_is_a_parameter(self):
        c = EntrepreneurContributions.for_year(2027)
        assert c.tax_year == 2027
        assert c.fixed == 61_154
        assert c.extra_cap == 342_923
        assert set(CONTRIBUTIONS_BY_YEAR) >= {2024, 2025, 2026, 2027}

    def test_unknown_year_raises_instead_of_using_old_rates(self):
        """Silently using last year's rates gives plausible, wrong numbers."""
        with pytest.raises(ValueError, match="2031"):
            EntrepreneurContributions.for_year(2031)

    def test_vectorised(self):
        out = EntrepreneurContributions().total(np.array([0.0, RENT]))
        np.testing.assert_allclose(out, [57_390, 59_190])


# ---------------------------------------------------------------------------
# Simplified tax system on income, 6 %
# ---------------------------------------------------------------------------


class TestSimplifiedIncome:
    def test_small_income_tax_wiped_out_by_contributions_but_they_are_paid(self):
        """The main case: 28,800 of tax is less than 59,190 of contributions.

        Nothing is due as tax, yet 59,190 leaves the owner. Revenue times rate
        would show 28,800 and overstate the return.
        """
        res = SimplifiedIncomeTax().breakdown(RENT)
        assert res.components["tax_before_offset"] == pytest.approx(28_800)
        assert res.components["contribution_offset"] == pytest.approx(28_800)
        assert res.tax == 0.0
        assert res.contributions == pytest.approx(59_190)
        assert res.total == pytest.approx(59_190)
        assert res.total_paid == pytest.approx(59_190)
        assert res.effective_rate == pytest.approx(59_190 / RENT)

    def test_large_income_full_offset_and_burden_equals_tax(self):
        res = SimplifiedIncomeTax().breakdown(3_000_000.0)
        tax = 3_000_000 * 0.06
        assert res.tax == pytest.approx(tax - res.contributions)
        assert res.total == pytest.approx(tax)

    def test_other_activity_changes_the_attributable_burden(self):
        """Fixed contributions would be paid without the property.

        Charging all of them or only the 1 % differs by 57,390 a year - more
        than the whole tax on this income.
        """
        alone = SimplifiedIncomeTax().breakdown(RENT)
        other = SimplifiedIncomeTax(has_other_activity=True).breakdown(RENT)
        assert alone.total == pytest.approx(59_190)
        assert other.total == pytest.approx(1_800)
        assert other.contributions == pytest.approx(1_800)
        assert alone.total - other.total == pytest.approx(57_390)
        assert other.total_paid == pytest.approx(59_190)

    def test_effective_rate_is_on_the_attributable_burden(self):
        """59,190 on 480,000 reads as a 12 % rate; the property costs 0.375 %."""
        res = SimplifiedIncomeTax(has_other_activity=True).breakdown(RENT)
        assert res.effective_rate == pytest.approx(1_800 / RENT)

    def test_effective_rate_without_revenue_is_nan(self):
        res = SimplifiedIncomeTax().breakdown(0.0)
        assert np.isnan(res.effective_rate)
        assert res.total == pytest.approx(FIXED_2026)

    def test_income_of_the_other_activity_is_used_incrementally(self):
        # Burden of the whole business: max(6 % of revenue, contributions).
        res = SimplifiedIncomeTax(has_other_activity=True, other_income=1e6).breakdown(
            RENT
        )
        with_property = max(0.06 * 1.48e6, 57_390 + 11_800)
        without = max(0.06 * 1e6, 57_390 + 7_000)
        assert res.total == pytest.approx(with_property - without)
        assert res.total_paid == pytest.approx(with_property)

    def test_other_income_needs_other_activity(self):
        with pytest.raises(ValueError, match="has_other_activity"):
            SimplifiedIncomeTax(other_income=1e6).breakdown(RENT)

    def test_employer_offsets_at_most_half(self):
        res = SimplifiedIncomeTax(offset_limit=0.5).breakdown(RENT)
        assert res.tax == pytest.approx(14_400)

    def test_expenses_do_not_reduce_the_base(self):
        a = SimplifiedIncomeTax().breakdown(2e6, operating_expenses=1e6)
        b = SimplifiedIncomeTax().breakdown(2e6)
        assert a.total == pytest.approx(b.total)

    @given(money)
    def test_burden_alone_is_max_of_tax_and_contributions(self, revenue):
        res = SimplifiedIncomeTax().breakdown(revenue)
        expected = max(0.06 * revenue, EntrepreneurContributions().total(revenue))
        assert res.total == pytest.approx(expected, rel=1e-12, abs=1e-6)

    @given(money)
    def test_other_activity_never_raises_the_burden(self, revenue):
        alone = SimplifiedIncomeTax().breakdown(revenue)
        other = SimplifiedIncomeTax(has_other_activity=True).breakdown(revenue)
        assert other.total <= alone.total + 1e-6

    def test_series_and_arrays(self):
        rent = pd.Series([RENT, 3e6], index=["a", "b"])
        res = SimplifiedIncomeTax().breakdown(rent)
        assert list(res.total.index) == ["a", "b"]
        assert res.total["b"] == pytest.approx(180_000)
        out = SimplifiedIncomeTax().breakdown(np.array([0.0, RENT, 3e6]))
        np.testing.assert_allclose(out.total, [57_390, 59_190, 180_000])

    def test_negative_revenue(self):
        with pytest.raises(ValueError, match="revenue must be non-negative"):
            SimplifiedIncomeTax().breakdown(-1.0)
        with iv.config_context(invalid="nan"):
            res = SimplifiedIncomeTax().breakdown(np.array([-1.0, RENT]))
        assert np.isnan(res.total[0])
        assert res.total[1] == pytest.approx(59_190)

    def test_rate_outside_unit_interval(self):
        with pytest.raises(ValueError, match="rate must lie in"):
            SimplifiedIncomeTax(rate=6.0).breakdown(RENT)


# ---------------------------------------------------------------------------
# Simplified tax system on income less expenses, 15 %
# ---------------------------------------------------------------------------


class TestSimplifiedProfit:
    def test_taxes_income_less_expenses_and_contributions(self):
        """Contributions are an expense here, not an offset against the tax."""
        res = SimplifiedProfitTax().breakdown(RENT, operating_expenses=180_000.0)
        # The 1 % base is income less expenses: 300,000, nothing above it.
        assert res.contributions == pytest.approx(57_390)
        assert res.taxable_income == pytest.approx(480_000 - 180_000 - 57_390)
        assert res.components["tax_at_rate"] == pytest.approx(
            (480_000 - 180_000 - 57_390) * 0.15
        )
        assert res.components["minimum_tax_topup"] == 0.0
        assert res.tax == pytest.approx(res.components["tax_at_rate"])
        assert res.total == pytest.approx(res.tax + 57_390)

    def test_interest_and_capex_are_expenses(self):
        a = SimplifiedProfitTax().breakdown(
            2e6, operating_expenses=1e5, interest_expense=2e5, capex=3e5
        )
        b = SimplifiedProfitTax().breakdown(2e6, operating_expenses=6e5)
        assert a.tax == pytest.approx(b.tax)

    def test_expenses_above_revenue_leave_the_minimum_tax(self):
        res = SimplifiedProfitTax().breakdown(RENT, operating_expenses=900_000.0)
        assert res.taxable_income == 0.0
        assert res.components["tax_at_rate"] == 0.0
        assert res.tax == pytest.approx(0.01 * RENT)
        assert res.components["minimum_tax_topup"] == pytest.approx(0.01 * RENT)

    def test_other_activity(self):
        alone = SimplifiedProfitTax().breakdown(RENT, operating_expenses=180_000.0)
        other = SimplifiedProfitTax(has_other_activity=True).breakdown(
            RENT, operating_expenses=180_000.0
        )
        assert other.contributions == 0.0  # 1 % base 300,000: nothing extra
        assert alone.total - other.total == pytest.approx(57_390)

    @given(money, money)
    def test_tax_is_at_least_the_minimum(self, revenue, expenses):
        res = SimplifiedProfitTax().breakdown(revenue, operating_expenses=expenses)
        assert res.tax >= 0.01 * revenue - 1e-6
        assert res.taxable_income >= 0.0

    def test_negative_expenses(self):
        with pytest.raises(ValueError, match="operating_expenses"):
            SimplifiedProfitTax().breakdown(RENT, operating_expenses=-1.0)


# ---------------------------------------------------------------------------
# Personal income tax
# ---------------------------------------------------------------------------


class TestPersonalIncomeTax:
    def test_no_contributions_and_flat_on_small_income(self):
        res = PersonalIncomeTax().breakdown(RENT)
        assert res.contributions == 0.0
        assert res.tax == pytest.approx(RENT * 0.13)
        assert res.effective_rate == pytest.approx(0.13)

    def test_expenses_are_not_deductible(self):
        res = PersonalIncomeTax().breakdown(RENT, operating_expenses=200_000.0)
        assert res.tax == pytest.approx(RENT * 0.13)

    def test_rent_on_top_of_a_salary_crosses_the_threshold(self):
        res = PersonalIncomeTax(other_income=2_300_000.0).breakdown(200_000.0)
        assert res.tax == pytest.approx(100_000 * 0.13 + 100_000 * 0.15)
        assert res.components["marginal_rate"] == pytest.approx(0.15)

    def test_scale_of_2026(self):
        tax = PersonalIncomeTax().breakdown(60e6).tax
        expected = 2.4e6 * 0.13 + 2.6e6 * 0.15 + 15e6 * 0.18 + 30e6 * 0.20 + 10e6 * 0.22
        assert tax == pytest.approx(expected)

    def test_scale_of_2024(self):
        res = PersonalIncomeTax.for_year(2024).breakdown(6e6)
        assert res.tax_year == 2024
        assert res.tax == pytest.approx(5e6 * 0.13 + 1e6 * 0.15)

    def test_unknown_year(self):
        with pytest.raises(ValueError, match="2019"):
            PersonalIncomeTax.for_year(2019)

    def test_brackets_must_start_at_zero_and_increase(self):
        with pytest.raises(ValueError, match="brackets"):
            PersonalIncomeTax(brackets=((100.0, 0.1),)).breakdown(RENT)
        with pytest.raises(ValueError, match="brackets"):
            PersonalIncomeTax(brackets=((0.0, 0.1), (0.0, 0.2))).breakdown(RENT)

    @given(money, money)
    def test_tax_is_the_increment_of_the_scale(self, other, rent):
        scale = PersonalIncomeTax()
        res = PersonalIncomeTax(other_income=other).breakdown(rent)
        expected = scale.breakdown(other + rent).tax - scale.breakdown(other).tax
        assert res.tax == pytest.approx(expected, rel=1e-9, abs=1e-4)

    def test_series(self):
        rent = pd.Series([1e6, 3e6], index=pd.Index([2026, 2027], name="year"))
        res = PersonalIncomeTax().breakdown(rent)
        assert list(res.tax.index) == [2026, 2027]
        assert res.tax[2027] == pytest.approx(2.4e6 * 0.13 + 0.6e6 * 0.15)


# ---------------------------------------------------------------------------
# Property tax on the cadastral value
# ---------------------------------------------------------------------------


class TestPropertyTax:
    def test_amount(self):
        assert PropertyTax(2e6, 0.001).amount() == pytest.approx(2_000)
        assert PropertyTax(
            2e6, 0.001, ownership_share=0.5, months_owned=6
        ).amount() == (pytest.approx(500))

    def test_added_to_personal_income_tax_without_deduction(self):
        res = PersonalIncomeTax(property_tax=PropertyTax(2e6, 0.001)).breakdown(RENT)
        assert res.property_tax == pytest.approx(2_000)
        assert res.tax == pytest.approx(RENT * 0.13)
        assert res.total == pytest.approx(RENT * 0.13 + 2_000)

    def test_deductible_under_income_less_expenses(self):
        with_tax = SimplifiedProfitTax(property_tax=PropertyTax(2e6, 0.001)).breakdown(
            2e6
        )
        without = SimplifiedProfitTax().breakdown(2e6)
        # 2,000 less base, but 20 more of the 1 % contribution comes off it too.
        assert with_tax.taxable_income == pytest.approx(
            without.taxable_income - 2_000 * (1 - 0.01)
        )

    def test_invalid(self):
        with pytest.raises(ValueError, match="cadastral_value"):
            PropertyTax(-1.0, 0.001).amount()
        with pytest.raises(ValueError, match="months_owned"):
            PropertyTax(1e6, 0.001, months_owned=13).amount()
        with pytest.raises(ValueError, match="ownership_share"):
            PropertyTax(1e6, 0.001, ownership_share=1.5).amount()
