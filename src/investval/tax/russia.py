r"""Taxes of a property owner in the Russian Federation (an addition to the book).

*Investment Valuation* taxes a property at one marginal rate. A private
owner of rented property in Russia pays under one of these regimes, each a
:class:`~investval.tax.TaxRegime` for the cash flow models of
:mod:`investval.real_estate`:

* :class:`SimplifiedIncomeTax` - the simplified tax system
  (*uproshchyonnaya sistema nalogooblozheniya*, USN) of a sole proprietor
  on revenue, 6 %, reduced by the proprietor's insurance contributions down
  to zero (Tax Code chapter 26.2, art. 346.20, 346.21).
* :class:`SimplifiedProfitTax` - the same system on revenue less expenses,
  15 %, with contributions as an expense and a minimum tax of 1 % of
  revenue (art. 346.16, 346.18).
* :class:`PersonalIncomeTax` - personal income tax (*nalog na dokhody
  fizicheskikh lits*, NDFL) of an individual who is not a proprietor:
  13 % up to 2.4 million roubles of the year's income, then 15 %, 18 %,
  20 % and 22 % (chapter 23, art. 224), on the rent with no deduction of
  expenses.
* :class:`PropertyTax` - the tax on the property of individuals (*nalog na
  imushchestvo fizicheskikh lits*) on the cadastral value, at the rate of
  the municipality (chapter 32, art. 406, 408); an optional part of any of
  the three regimes.
* :class:`EntrepreneurContributions` - the sole proprietor's insurance
  contributions for himself (*strakhovye vznosy*): a fixed amount a year
  plus 1 % of income above 300,000 roubles, capped (chapter 34, art. 430).

Two rules decide most of the result and are what a single rate gets wrong.

**Contributions are paid even when the tax is offset to zero.** On revenue
of 480,000 roubles in 2026 the 6 % tax is 28,800; the contributions,
57,390 fixed plus 1,800, exceed it, so no tax is due, but 59,190 leaves the
owner. Revenue times rate shows 28,800 and overstates the return.

**Fixed contributions belong to the proprietor, not to the property.** A
proprietor with another business pays them anyway; the property adds only
its 1 % above the threshold and its share of the tax. The regimes compute
the burden of the owner's year with and without the property
(``has_other_activity``, ``other_income``) and charge the difference,
:attr:`~investval.tax.TaxBreakdownResult.total`; the whole year's payments
are in :attr:`~investval.tax.TaxBreakdownResult.total_paid`. The two
readings differ by 57,390 roubles a year, more than the tax on such a
property, so the choice is the user's, not a default's.

Rates and amounts are parameters. The defaults are those of the **2026 tax
year** as the Tax Code stands on 24 December 2026; ``for_year`` gives the
amounts of other years printed in the Code and refuses a year it does not
know rather than reuse an old one: last year's figures give plausible and
wrong results. Regions may lower the simplified-system rates (to 1 % and
5 %, art. 346.20) and set the property tax rate within the federal ceiling;
pass the local rates.

This is arithmetic, not tax advice: whether a regime applies to a given
owner and object (the professional income tax of the self-employed, for
example, does not apply to non-residential property) is for the user and
an accountant to decide.

References
----------
.. [1] Tax Code of the Russian Federation, part two (Federal Law
   No. 117-FZ of 05.08.2000), as amended; text at ConsultantPlus,
   https://www.consultant.ru/document/cons_doc_LAW_28165/.
.. [2] Chapter 26.2, "Simplified tax system",
   https://www.consultant.ru/document/cons_doc_LAW_28165/d29da7b903e5cc351ee08a2f10414ccee3c12bad/.
.. [3] Chapter 23, "Personal income tax",
   https://www.consultant.ru/document/cons_doc_LAW_28165/6e508f67e051bccbe249e6f0aebb2fa31f61a111/.
.. [4] Chapter 32, "Tax on the property of individuals",
   https://www.consultant.ru/document/cons_doc_LAW_28165/a26c4b9a881ea8c0abbbfa594a552fc5b15ac93b/.
.. [5] Article 430, "Insurance contributions of payers who make no payments
   to individuals",
   https://www.consultant.ru/document/cons_doc_LAW_28165/c03008a92ccba28226abe4034e9aa43e3a2ffeb4/.
.. [6] Federal Tax Service, "Simplified tax system",
   https://www.nalog.gov.ru/rn77/taxation/taxes/usn/.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from .._typing import FloatLike
from .._validation import apply_mask, combine_masks, domain_check, finalize, prepare
from . import TaxBreakdownResult, TaxRegime, _breakdown_result

__all__ = [
    "CONTRIBUTIONS_BY_YEAR",
    "INCOME_TAX_BRACKETS_BY_YEAR",
    "EntrepreneurContributions",
    "PersonalIncomeTax",
    "PropertyTax",
    "SimplifiedIncomeTax",
    "SimplifiedProfitTax",
]

#: Insurance contributions of a sole proprietor for himself by tax year:
#: ``(fixed amount, cap on the 1 % part)`` in roubles. Tax Code art. 430,
#: p. 1.2 (as amended by Federal Laws No. 389-FZ of 31.07.2023 and
#: No. 259-FZ of 08.08.2024). A new year is added here, not edited in place:
#: recomputing a past year needs that year's figures.
CONTRIBUTIONS_BY_YEAR: dict[int, tuple[float, float]] = {
    2024: (49_500.0, 277_571.0),
    2025: (53_658.0, 300_888.0),
    2026: (57_390.0, 321_818.0),
    2027: (61_154.0, 342_923.0),
}

_FLAT_TWO_BRACKETS = ((0.0, 0.13), (5_000_000.0, 0.15))
_FIVE_BRACKETS = (
    (0.0, 0.13),
    (2_400_000.0, 0.15),
    (5_000_000.0, 0.18),
    (20_000_000.0, 0.20),
    (50_000_000.0, 0.22),
)

#: Personal income tax scale of a tax resident on the main tax base (which
#: includes rent) by tax year: ``(lower bound of the bracket, rate)``. Tax
#: Code art. 224, p. 1: 13 % / 15 % above 5 million roubles for 2021-2024
#: (Federal Law No. 372-FZ of 23.11.2020), five brackets from 2025 (Federal
#: Law No. 176-FZ of 12.07.2024). 2027 is the scale in force on 24.12.2026.
INCOME_TAX_BRACKETS_BY_YEAR: dict[int, tuple[tuple[float, float], ...]] = {
    2021: _FLAT_TWO_BRACKETS,
    2022: _FLAT_TWO_BRACKETS,
    2023: _FLAT_TWO_BRACKETS,
    2024: _FLAT_TWO_BRACKETS,
    2025: _FIVE_BRACKETS,
    2026: _FIVE_BRACKETS,
    2027: _FIVE_BRACKETS,
}


def _known_year(year: int, table: dict[int, Any], what: str) -> Any:
    if year not in table:
        raise ValueError(
            f"no {what} for the tax year {year}; known years are "
            f"{sorted(table)}. Pass the amounts of {year} explicitly."
        )
    return table[year]


def _rate_mask(rate: Any, name: str) -> Any:
    return domain_check((rate < 0.0) | (rate > 1.0), f"{name} must lie in [0, 1]")


def _non_negative(x: Any, name: str) -> Any:
    return domain_check(x < 0.0, f"{name} must be non-negative")


def _check_other_activity(has_other_activity: bool, other: Any) -> None:
    if not has_other_activity and bool(np.any(np.asarray(other) != 0.0)):
        raise ValueError(
            "other_income or other_expenses describe another business; "
            "set has_other_activity=True"
        )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntrepreneurContributions:
    r"""Insurance contributions of a sole proprietor for himself (art. 430).

    A proprietor (*individualny predprinimatel*) who pays no wages pays a
    fixed amount for the year whatever the income, even zero, and 1 % of
    the income above a threshold, up to a cap (Tax Code art. 430, p. 1.2)
    [1]_. The income for the 1 % is revenue under the simplified system on
    revenue, and revenue less expenses (other than these contributions)
    under the system on revenue less expenses (art. 430, p. 9, subp. 3 and
    3.1).

    Parameters
    ----------
    fixed : float, default 57,390
        Fixed amount for the year, in roubles (2026).
    extra_rate : float, default 0.01
        Rate on the income above ``threshold``.
    threshold : float, default 300,000
        Income above which ``extra_rate`` applies, in roubles.
    extra_cap : float, default 321,818
        Most the proportional part can reach in the year, in roubles
        (2026).
    tax_year : int, default 2026
        Year these amounts belong to, reported in the breakdown.

    See Also
    --------
    SimplifiedIncomeTax, SimplifiedProfitTax : Regimes that charge them.

    References
    ----------
    .. [1] Tax Code of the Russian Federation, art. 430,
       https://www.consultant.ru/document/cons_doc_LAW_28165/c03008a92ccba28226abe4034e9aa43e3a2ffeb4/.

    Examples
    --------
    >>> from investval.tax.russia import EntrepreneurContributions
    >>> c = EntrepreneurContributions()
    >>> c.total(0.0), c.total(480_000.0)
    (57390.0, 59190.0)
    >>> EntrepreneurContributions.for_year(2027).fixed
    61154.0
    """

    fixed: float = 57_390.0
    extra_rate: float = 0.01
    threshold: float = 300_000.0
    extra_cap: float = 321_818.0
    tax_year: int = 2026

    @classmethod
    def for_year(cls, year: int) -> EntrepreneurContributions:
        """Contributions of a tax year printed in the Tax Code.

        Parameters
        ----------
        year : int
            Tax year, a key of :data:`CONTRIBUTIONS_BY_YEAR`.

        Returns
        -------
        EntrepreneurContributions
            The fixed amount and the cap of that year; 1 % above 300,000.

        Raises
        ------
        ValueError
            If the year is not in :data:`CONTRIBUTIONS_BY_YEAR`.

        Examples
        --------
        >>> from investval.tax.russia import EntrepreneurContributions
        >>> EntrepreneurContributions.for_year(2025).extra_cap
        300888.0
        """
        fixed, cap = _known_year(year, CONTRIBUTIONS_BY_YEAR, "contributions")
        return cls(fixed=fixed, extra_cap=cap, tax_year=year)

    def fixed_part(self, income: FloatLike) -> Any:
        """Fixed amount, of the kind of ``income``.

        Parameters
        ----------
        income : float, array_like or pandas object
            Income of the year (not used; it gives the shape).

        Returns
        -------
        float, ndarray or pandas object
            ``fixed`` everywhere.

        Examples
        --------
        >>> from investval.tax.russia import EntrepreneurContributions
        >>> EntrepreneurContributions().fixed_part(0.0)
        57390.0
        """
        (x,) = prepare(income)
        return finalize(self.fixed + 0.0 * x)

    def extra_part(self, income: FloatLike) -> Any:
        r"""Proportional part: ``extra_rate`` of the income above the threshold.

        Parameters
        ----------
        income : float, array_like or pandas object
            Income of the year in the sense of art. 430, p. 9.

        Returns
        -------
        float, ndarray or pandas object
            :math:`\min(cap, rate \max(0, income - threshold))`.

        Examples
        --------
        >>> from investval.tax.russia import EntrepreneurContributions
        >>> EntrepreneurContributions().extra_part(480_000.0)
        1800.0
        """
        (x,) = prepare(income)
        above = np.maximum(x - self.threshold, 0.0)
        return finalize(np.minimum(self.extra_rate * above, self.extra_cap))

    def total(self, income: FloatLike) -> Any:
        """Fixed and proportional parts together.

        Parameters
        ----------
        income : float, array_like or pandas object
            Income of the year in the sense of art. 430, p. 9.

        Returns
        -------
        float, ndarray or pandas object
            ``fixed_part(income) + extra_part(income)``.

        Examples
        --------
        >>> from investval.tax.russia import EntrepreneurContributions
        >>> EntrepreneurContributions().total(1_000_000.0)
        64390.0
        """
        (x,) = prepare(income)
        above = np.maximum(x - self.threshold, 0.0)
        return finalize(
            self.fixed + np.minimum(self.extra_rate * above, self.extra_cap)
        )


@dataclass(frozen=True)
class PropertyTax:
    r"""Tax on the property of individuals, on the cadastral value (chapter 32).

    :math:`V \times rate \times share \times months / 12` (Tax Code art.
    408, p. 2, 3 and 5) [1]_. The rate is set by the municipality (in
    Moscow, by the city) within the federal ceiling of art. 406, p. 2: 0.1 %
    for dwellings, garages and parking spaces, 2 % for offices and shops in
    the regional list of art. 378.2 (2.5 % above 300 million roubles), 0.5 %
    for other property. It has no default: pass the local rate.

    Parameters
    ----------
    cadastral_value : float, array_like or pandas object
        Cadastral value on 1 January of the tax year, from the state
        register; non-negative.
    rate : float, array_like or pandas object
        Rate of the municipality, in [0, 1].
    ownership_share : float, array_like or pandas object, default 1.0
        Share of the owner in common ownership, in [0, 1].
    months_owned : float, array_like or pandas object, default 12.0
        Full months of ownership in the year, in [0, 12].

    Notes
    -----
    Not modelled: the deduction of a number of square metres for dwellings
    (art. 403), the cap of the yearly growth of the tax at 10 % (art. 408,
    p. 8.1) and the exemption of a sole proprietor on the simplified system
    for property used in the business unless it is taxed at the cadastral
    value under the list of art. 378.2 (art. 346.11, p. 3). When an
    exemption applies, leave the property tax out of the regime.

    References
    ----------
    .. [1] Tax Code of the Russian Federation, chapter 32,
       https://www.consultant.ru/document/cons_doc_LAW_28165/a26c4b9a881ea8c0abbbfa594a552fc5b15ac93b/.

    Examples
    --------
    A parking space with a cadastral value of 2 million roubles at 0.1 %:

    >>> from investval.tax.russia import PropertyTax
    >>> PropertyTax(2_000_000.0, 0.001).amount()
    2000.0
    """

    cadastral_value: FloatLike
    rate: FloatLike
    ownership_share: FloatLike = 1.0
    months_owned: FloatLike = 12.0

    def amount(self) -> Any:
        """Tax for the year.

        Returns
        -------
        float, ndarray or pandas object
            Cadastral value times rate, share and months owned over 12.

        Raises
        ------
        ValueError
            Under the default ``invalid`` option, if the cadastral value is
            negative or the rate, share or months lie outside their ranges.

        Examples
        --------
        >>> from investval.tax.russia import PropertyTax
        >>> PropertyTax(2_000_000.0, 0.001, ownership_share=0.5).amount()
        1000.0
        """
        return finalize(self._amount_and_mask()[0])

    def _amount_and_mask(self) -> tuple[Any, Any]:
        value, rate, share, months = prepare(
            self.cadastral_value, self.rate, self.ownership_share, self.months_owned
        )
        mask = combine_masks(
            _non_negative(value, "cadastral_value"),
            _rate_mask(rate, "property tax rate"),
            _rate_mask(share, "ownership_share"),
            domain_check(
                (months < 0.0) | (months > 12.0), "months_owned must lie in [0, 12]"
            ),
        )
        return apply_mask(value * rate * share * months / 12.0, mask), mask


def _property_tax(property_tax: PropertyTax | None) -> tuple[Any, Any]:
    if property_tax is None:
        return 0.0, None
    return property_tax._amount_and_mask()


# ---------------------------------------------------------------------------
# Simplified tax system
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimplifiedIncomeTax(TaxRegime):
    r"""Simplified tax system on revenue, 6 %, of a sole proprietor.

    The simplified tax system (*uproshchyonnaya sistema nalogooblozheniya*,
    USN) with the object "income" taxes revenue at 6 % (Tax Code art.
    346.20, p. 1; regions may set 1 % to 6 %) [1]_; expenses, interest and
    depreciation are not deducted. The proprietor's own insurance
    contributions (:class:`EntrepreneurContributions`) reduce the tax, down
    to zero for a proprietor without employees and by at most half for an
    employer (art. 346.21, p. 3.1) [2]_, and are paid on top. The burden of
    a proprietor whose only business is the property is therefore
    :math:`\max(0.06 R, C(R))`, not :math:`0.06 R`.

    Parameters
    ----------
    rate : float, default 0.06
        Rate on revenue, in [0, 1].
    contributions : EntrepreneurContributions, optional
        Contribution amounts; the 2026 ones by default.
    offset_limit : float, default 1.0
        Largest share of the tax the contributions may offset: 1.0 for a
        proprietor without employees, 0.5 for an employer (whose own
        contributions for employees are not modelled).
    has_other_activity : bool, default False
        The proprietor has a business besides the property and would pay
        the fixed contributions without it. Then only the increment the
        property causes is charged to it.
    other_income : float, default 0.0
        Revenue of the other business, on the same regime, to compute that
        increment; zero charges the property its 1 % above the threshold
        and its tax after the whole offset.
    property_tax : PropertyTax, optional
        Tax on the property; then pass operating expenses without it.

    See Also
    --------
    SimplifiedProfitTax : The system on revenue less expenses.
    investval.real_estate.property_fcfe : Uses the regime in a cash flow.

    Notes
    -----
    The property's charge is the owner's burden with the property minus
    the burden without it,

    .. math::

        B(x) = 0.06\,x - \min\big(C(x), \lambda\, 0.06\,x\big) + C(x),

    :math:`B(O + R) - B(O)` with :math:`O` = ``other_income``, and
    :math:`B(R)` when the owner has no other business (:math:`\lambda` is
    ``offset_limit``). The amounts are for the calendar tax year; advance
    payments and their timing are not modelled.

    References
    ----------
    .. [1] Tax Code of the Russian Federation, art. 346.20,
       https://www.consultant.ru/document/cons_doc_LAW_28165/3908f157150b10882cccfbb7f359866338098767/.
    .. [2] Tax Code of the Russian Federation, art. 346.21,
       https://www.consultant.ru/document/cons_doc_LAW_28165/22c21f60902851e312e9a7ebc582ba92ecea94a6/.

    Examples
    --------
    Rent of 480,000 roubles in 2026. The 6 % tax of 28,800 is offset to
    zero by 59,190 of contributions, which are paid:

    >>> from investval.tax.russia import SimplifiedIncomeTax
    >>> res = SimplifiedIncomeTax().breakdown(480_000.0)
    >>> res.tax, res.contributions, res.total, round(res.effective_rate, 4)
    (0.0, 59190.0, 59190.0, 0.1233)

    A proprietor with another business would pay the fixed 57,390 anyway;
    the property costs 1,800, 0.4 % of its rent:

    >>> res = SimplifiedIncomeTax(has_other_activity=True).breakdown(480_000.0)
    >>> res.total, res.total_paid, round(res.effective_rate, 5)
    (1800.0, 59190.0, 0.00375)
    """

    rate: float = 0.06
    contributions: EntrepreneurContributions = EntrepreneurContributions()
    offset_limit: float = 1.0
    has_other_activity: bool = False
    other_income: float = 0.0
    property_tax: PropertyTax | None = None

    needs_revenue: ClassVar[bool] = True

    def _year(self, revenue: Any) -> dict[str, Any]:
        """Lines of the owner's year at a given total revenue."""
        before = self.rate * revenue
        fixed = self.contributions.fixed + 0.0 * revenue
        extra = self.contributions.extra_part(revenue)
        offset = np.minimum(fixed + extra, self.offset_limit * before)
        return {
            "tax_before_offset": before,
            "contribution_offset": offset,
            "tax_payable": before - offset,
            "fixed_contributions": fixed,
            "extra_contributions": extra,
        }

    def breakdown(
        self,
        revenue: FloatLike,
        *,
        operating_expenses: FloatLike = 0.0,
        interest_expense: FloatLike = 0.0,
        depreciation: FloatLike = 0.0,
        capex: FloatLike = 0.0,
    ) -> TaxBreakdownResult:
        """Tax and contributions of the year on the property's revenue.

        Parameters
        ----------
        revenue : float, array_like or pandas object
            Revenue of the property in the year; non-negative.
        operating_expenses : float, array_like or pandas object, default 0.0
            Not deductible on this regime; accepted for the interface.
        interest_expense : float, array_like or pandas object, default 0.0
            Not deductible; accepted for the interface.
        depreciation : float, array_like or pandas object, default 0.0
            Not deductible; accepted for the interface.
        capex : float, array_like or pandas object, default 0.0
            Not deductible; accepted for the interface.

        Returns
        -------
        TaxBreakdownResult
            ``components`` holds the owner's year with the property: the
            tax before the offset, the offset, the tax payable, the fixed
            and the proportional contributions.

        Raises
        ------
        ValueError
            If ``other_income`` is given without ``has_other_activity``, or
            (under the default ``invalid`` option) if revenue or
            ``other_income`` is negative or a rate lies outside [0, 1].

        Examples
        --------
        >>> from investval.tax.russia import SimplifiedIncomeTax
        >>> SimplifiedIncomeTax().breakdown(3_000_000.0).total
        180000.0
        """
        _check_other_activity(self.has_other_activity, self.other_income)
        rev, other, rate, limit = prepare(
            revenue, self.other_income, self.rate, self.offset_limit
        )
        ptax, ptax_mask = _property_tax(self.property_tax)
        mask = combine_masks(
            _non_negative(rev, "revenue"),
            _non_negative(other, "other_income"),
            _rate_mask(rate, "rate"),
            _rate_mask(limit, "offset_limit"),
            ptax_mask,
        )
        with_property = self._year(other + rev)
        without = self._year(other)
        if not self.has_other_activity:
            without = {k: 0.0 * v for k, v in without.items()}

        def contributions_of(year: dict[str, Any]) -> Any:
            return year["fixed_contributions"] + year["extra_contributions"]

        tax = with_property["tax_payable"] - without["tax_payable"]
        contributions = contributions_of(with_property) - contributions_of(without)
        return _breakdown_result(
            regime="simplified_income",
            tax_year=self.contributions.tax_year,
            revenue=rev,
            taxable_income=rev,
            tax=tax,
            contributions=contributions,
            property_tax=ptax,
            total_paid=with_property["tax_payable"]
            + contributions_of(with_property)
            + ptax,
            components=with_property,
            mask=mask,
        )


@dataclass(frozen=True)
class SimplifiedProfitTax(TaxRegime):
    r"""Simplified tax system on revenue less expenses, 15 %, with a minimum tax.

    The simplified tax system (USN) with the object "income less expenses"
    taxes revenue less the expenses of art. 346.16 at 15 % (art. 346.20,
    p. 2; regions may set 5 % to 15 %) [1]_. Operating expenses, interest
    (p. 1, subp. 9), capital spending on the property (subp. 1 and 3,
    expensed in the year) and taxes other than this one, the property tax
    included (subp. 22), are deductible; so are the proprietor's own
    insurance contributions (subp. 7) - an expense here, not an offset
    against the tax as on revenue. If the tax is below 1 % of revenue, the
    minimum tax of 1 % of revenue is paid instead (art. 346.18, p. 6), loss
    or not.

    Parameters
    ----------
    rate : float, default 0.15
        Rate on revenue less expenses, in [0, 1].
    minimum_rate : float, default 0.01
        Rate of the minimum tax on revenue, in [0, 1].
    contributions : EntrepreneurContributions, optional
        Contribution amounts; the 2026 ones by default. Their 1 % applies
        to revenue less expenses (art. 430, p. 9, subp. 3.1, from 2026).
    has_other_activity : bool, default False
        The proprietor has a business besides the property; only the
        increment the property causes is charged to it.
    other_income : float, default 0.0
        Revenue of the other business, on the same regime.
    other_expenses : float, default 0.0
        Deductible expenses of the other business (without contributions).
    property_tax : PropertyTax, optional
        Tax on the property, deducted from the base; then pass operating
        expenses without it.

    See Also
    --------
    SimplifiedIncomeTax : The system on revenue.

    Notes
    -----
    For revenue :math:`R` and deductible expenses :math:`E` (without the
    contributions), the contributions are :math:`C(R - E)`, the base
    :math:`\max(0, R - E - C)` and the tax
    :math:`\max(0.15 \max(0, R - E - C),\ 0.01 R)`. The property is charged
    the owner's burden with it minus the burden without it, as in
    :class:`SimplifiedIncomeTax`. Not modelled: carrying a loss or the
    excess of the minimum tax forward to later years (art. 346.18, p. 6
    and 7), the purchase price of the property (deductible after its
    registration, art. 346.16, p. 3), advance payments.

    References
    ----------
    .. [1] Tax Code of the Russian Federation, chapter 26.2, art. 346.16,
       346.18 and 346.20,
       https://www.consultant.ru/document/cons_doc_LAW_28165/2428f19fbea7040de2388dd179c39e787cc0d07d/,
       https://www.consultant.ru/document/cons_doc_LAW_28165/9d874d8c8dd9d1013df3c191849a0aab5f480ab8/.

    Examples
    --------
    Rent of 480,000 roubles, 180,000 of expenses. Contributions of 57,390
    are deducted; the base is 242,610:

    >>> from investval.tax.russia import SimplifiedProfitTax
    >>> res = SimplifiedProfitTax().breakdown(480_000.0, operating_expenses=180_000.0)
    >>> res.taxable_income, res.tax, res.total
    (242610.0, 36391.5, 93781.5)

    Expenses above revenue still leave the minimum tax:

    >>> SimplifiedProfitTax().breakdown(480_000.0, operating_expenses=900_000.0).tax
    4800.0
    """

    rate: float = 0.15
    minimum_rate: float = 0.01
    contributions: EntrepreneurContributions = EntrepreneurContributions()
    has_other_activity: bool = False
    other_income: float = 0.0
    other_expenses: float = 0.0
    property_tax: PropertyTax | None = None

    needs_revenue: ClassVar[bool] = True

    def _year(self, revenue: Any, expenses: Any) -> dict[str, Any]:
        """Lines of the owner's year at given revenue and expenses."""
        profit = np.maximum(revenue - expenses, 0.0)
        fixed = self.contributions.fixed + 0.0 * revenue
        extra = self.contributions.extra_part(profit)
        base = np.maximum(revenue - expenses - fixed - extra, 0.0)
        at_rate = self.rate * base
        minimum = self.minimum_rate * revenue
        tax = np.maximum(at_rate, minimum)
        return {
            "taxable_income": base,
            "tax_at_rate": at_rate,
            "minimum_tax": minimum,
            "minimum_tax_topup": tax - at_rate,
            "tax_payable": tax,
            "fixed_contributions": fixed,
            "extra_contributions": extra,
        }

    def breakdown(
        self,
        revenue: FloatLike,
        *,
        operating_expenses: FloatLike = 0.0,
        interest_expense: FloatLike = 0.0,
        depreciation: FloatLike = 0.0,
        capex: FloatLike = 0.0,
    ) -> TaxBreakdownResult:
        """Tax and contributions of the year on revenue less expenses.

        Parameters
        ----------
        revenue : float, array_like or pandas object
            Revenue of the property in the year; non-negative.
        operating_expenses : float, array_like or pandas object, default 0.0
            Operating expenses paid in the year, deductible; non-negative.
        interest_expense : float, array_like or pandas object, default 0.0
            Interest paid, deductible; non-negative.
        depreciation : float, array_like or pandas object, default 0.0
            Not deductible (capital spending is expensed instead); accepted
            for the interface.
        capex : float, array_like or pandas object, default 0.0
            Capital spending on the property, deductible in the year;
            non-negative.

        Returns
        -------
        TaxBreakdownResult
            ``components`` holds the owner's year with the property: the
            base, the tax at the rate, the minimum tax and the top-up to
            it, the tax payable and the contributions.

        Raises
        ------
        ValueError
            If other figures are given without ``has_other_activity``, or
            (under the default ``invalid`` option) if an amount is negative
            or a rate lies outside [0, 1].

        Examples
        --------
        >>> from investval.tax.russia import SimplifiedProfitTax
        >>> SimplifiedProfitTax().breakdown(1_000_000.0).components["minimum_tax"]
        10000.0
        """
        _check_other_activity(
            self.has_other_activity, [self.other_income, self.other_expenses]
        )
        rev, opex, interest, cap, other, other_exp, rate, min_rate = prepare(
            revenue,
            operating_expenses,
            interest_expense,
            capex,
            self.other_income,
            self.other_expenses,
            self.rate,
            self.minimum_rate,
        )
        ptax, ptax_mask = _property_tax(self.property_tax)
        mask = combine_masks(
            _non_negative(rev, "revenue"),
            _non_negative(opex, "operating_expenses"),
            _non_negative(interest, "interest_expense"),
            _non_negative(cap, "capex"),
            _non_negative(other, "other_income"),
            _non_negative(other_exp, "other_expenses"),
            _rate_mask(rate, "rate"),
            _rate_mask(min_rate, "minimum_rate"),
            ptax_mask,
        )
        expenses = opex + interest + cap + ptax
        with_property = self._year(other + rev, other_exp + expenses)
        without = self._year(other, other_exp)
        if not self.has_other_activity:
            without = {k: 0.0 * v for k, v in without.items()}

        def contributions_of(year: dict[str, Any]) -> Any:
            return year["fixed_contributions"] + year["extra_contributions"]

        return _breakdown_result(
            regime="simplified_profit",
            tax_year=self.contributions.tax_year,
            revenue=rev,
            taxable_income=with_property["taxable_income"] - without["taxable_income"],
            tax=with_property["tax_payable"] - without["tax_payable"],
            contributions=contributions_of(with_property) - contributions_of(without),
            property_tax=ptax,
            total_paid=with_property["tax_payable"]
            + contributions_of(with_property)
            + ptax,
            components=with_property,
            mask=mask,
        )


# ---------------------------------------------------------------------------
# Personal income tax
# ---------------------------------------------------------------------------


def _check_brackets(brackets: Any) -> tuple[tuple[float, float], ...]:
    try:
        rows = tuple((float(lower), float(rate)) for lower, rate in brackets)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "brackets must be a sequence of (lower bound, rate) pairs"
        ) from exc
    if not rows or rows[0][0] != 0.0:
        raise ValueError("brackets must start at a lower bound of 0")
    lowers = [lower for lower, _ in rows]
    if any(b <= a for a, b in itertools.pairwise(lowers)):
        raise ValueError("brackets must have strictly increasing lower bounds")
    if any(not 0.0 <= rate <= 1.0 for _, rate in rows):
        raise ValueError("brackets must have rates in [0, 1]")
    return rows


def _scale(income: Any, brackets: tuple[tuple[float, float], ...]) -> Any:
    """Tax on ``income`` under a progressive scale."""
    tax = 0.0 * income
    uppers = [lower for lower, _ in brackets[1:]] + [np.inf]
    for (lower, rate), upper in zip(brackets, uppers, strict=True):
        tax = tax + rate * np.clip(income - lower, 0.0, upper - lower)
    return tax


def _marginal(income: Any, brackets: tuple[tuple[float, float], ...]) -> Any:
    """Rate of the bracket that holds the last rouble of ``income``."""
    rate = brackets[0][1] + 0.0 * income
    for (_, below), (lower, above) in itertools.pairwise(brackets):
        rate = rate + (above - below) * (income > lower)
    return rate


@dataclass(frozen=True)
class PersonalIncomeTax(TaxRegime):
    r"""Personal income tax of an individual on rent, on the progressive scale.

    Personal income tax (*nalog na dokhody fizicheskikh lits*, NDFL) of a
    tax resident who lets property as a private person, not as a
    proprietor. Rent belongs to the main tax base and is taxed together
    with wages on one scale: 13 % on the year's income up to 2.4 million
    roubles, then 15 % up to 5 million, 18 % up to 20 million, 20 % up to
    50 million and 22 % above (Tax Code art. 224, p. 1, from 2025) [1]_.
    No expenses are deducted and no insurance contributions are due. The
    rent is taxed at the brackets it reaches on top of the other income.

    Parameters
    ----------
    brackets : sequence of (float, float), optional
        ``(lower bound, rate)`` of each bracket, the first at 0, lower
        bounds increasing; the 2026 scale by default.
    other_income : float, default 0.0
        Other income of the year in the same base (wages), which the rent
        is stacked on.
    property_tax : PropertyTax, optional
        Tax on the property, added to the total (not deductible); then pass
        operating expenses without it.
    tax_year : int, default 2026
        Year of ``brackets``, reported in the breakdown.

    See Also
    --------
    SimplifiedIncomeTax : The same rent let by a proprietor.

    Notes
    -----
    The tax charged to the rent is :math:`T(O + R) - T(O)` for the scale
    :math:`T` and other income :math:`O`; ``components["marginal_rate"]``
    is the rate on the last rouble. A non-resident pays 30 %: pass
    ``brackets=((0.0, 0.30),)``.

    References
    ----------
    .. [1] Tax Code of the Russian Federation, art. 224,
       https://www.consultant.ru/document/cons_doc_LAW_28165/3e4bbd6dd9fb5dd4e9394f447653506e1d6fa3a9/.

    Examples
    --------
    Rent of 200,000 roubles on top of a salary of 2.3 million: half is
    taxed at 13 %, half at 15 %:

    >>> from investval.tax.russia import PersonalIncomeTax
    >>> res = PersonalIncomeTax(other_income=2_300_000.0).breakdown(200_000.0)
    >>> res.tax, res.effective_rate, res.components["marginal_rate"]
    (28000.0, 0.14, 0.15)
    """

    brackets: tuple[tuple[float, float], ...] = _FIVE_BRACKETS
    other_income: float = 0.0
    property_tax: PropertyTax | None = None
    tax_year: int = 2026

    needs_revenue: ClassVar[bool] = True

    @classmethod
    def for_year(
        cls,
        year: int,
        *,
        other_income: float = 0.0,
        property_tax: PropertyTax | None = None,
    ) -> PersonalIncomeTax:
        """The scale of a tax year printed in the Tax Code.

        Parameters
        ----------
        year : int
            Tax year, a key of :data:`INCOME_TAX_BRACKETS_BY_YEAR`.
        other_income : float, default 0.0
            Other income of the year in the same base.
        property_tax : PropertyTax, optional
            Tax on the property.

        Returns
        -------
        PersonalIncomeTax
            The regime with that year's brackets.

        Raises
        ------
        ValueError
            If the year is not in :data:`INCOME_TAX_BRACKETS_BY_YEAR`.

        Examples
        --------
        >>> from investval.tax.russia import PersonalIncomeTax
        >>> PersonalIncomeTax.for_year(2024).brackets
        ((0.0, 0.13), (5000000.0, 0.15))
        """
        brackets = _known_year(year, INCOME_TAX_BRACKETS_BY_YEAR, "income tax scale")
        return cls(
            brackets=brackets,
            other_income=other_income,
            property_tax=property_tax,
            tax_year=year,
        )

    def breakdown(
        self,
        revenue: FloatLike,
        *,
        operating_expenses: FloatLike = 0.0,
        interest_expense: FloatLike = 0.0,
        depreciation: FloatLike = 0.0,
        capex: FloatLike = 0.0,
    ) -> TaxBreakdownResult:
        """Income tax of the year on the property's revenue.

        Parameters
        ----------
        revenue : float, array_like or pandas object
            Rent received in the year; non-negative.
        operating_expenses : float, array_like or pandas object, default 0.0
            Not deductible; accepted for the interface.
        interest_expense : float, array_like or pandas object, default 0.0
            Not deductible; accepted for the interface.
        depreciation : float, array_like or pandas object, default 0.0
            Not deductible; accepted for the interface.
        capex : float, array_like or pandas object, default 0.0
            Not deductible; accepted for the interface.

        Returns
        -------
        TaxBreakdownResult
            ``components`` holds the tax on the whole year's income, the
            tax on the other income alone and the marginal rate.

        Raises
        ------
        ValueError
            If ``brackets`` is malformed, or (under the default ``invalid``
            option) if revenue or ``other_income`` is negative.

        Examples
        --------
        >>> from investval.tax.russia import PersonalIncomeTax
        >>> PersonalIncomeTax().breakdown(480_000.0).tax
        62400.0
        """
        brackets = _check_brackets(self.brackets)
        rev, other = prepare(revenue, self.other_income)
        ptax, ptax_mask = _property_tax(self.property_tax)
        mask = combine_masks(
            _non_negative(rev, "revenue"),
            _non_negative(other, "other_income"),
            ptax_mask,
        )
        whole = _scale(other + rev, brackets)
        alone = _scale(other + 0.0 * rev, brackets)
        tax = whole - alone
        return _breakdown_result(
            regime="personal_income",
            tax_year=self.tax_year,
            revenue=rev,
            taxable_income=rev,
            tax=tax,
            contributions=0.0 * tax,
            property_tax=ptax,
            total_paid=whole + ptax,
            components={
                "tax_on_all_income": whole,
                "tax_on_other_income": alone,
                "marginal_rate": _marginal(other + rev, brackets),
            },
            mask=mask,
        )
