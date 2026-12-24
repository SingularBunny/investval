r"""Taxes of a property owner as a pluggable calculation.

The cash flow models of the book take one marginal tax rate: tax is
:math:`t \times` taxable income, and a loss saves taxes elsewhere (ch. 26)
[1]_. That is right for a corporation, but the owner of a property is often
a person or a sole proprietor on a special regime, whose tax depends on
revenue rather than profit, comes with fixed payments, minimum taxes and
progressive brackets, and cannot be written as one rate without being
wrong in one direction or the other.

This package separates the tax from the cash flow model:

* :class:`TaxRegime` - the interface. A regime takes the year's income
  figures of a property (revenue, operating expenses, interest,
  depreciation, capital spending) and returns a :class:`TaxBreakdownResult`.
* :class:`TaxBreakdownResult` - the tax by component (tax proper,
  contributions, property tax), the total charged to the property, the
  total the owner pays and the *effective rate*, the total over revenue.
* :class:`FlatTax` - one marginal rate on income after expenses, interest
  and depreciation: the behaviour of the book and of the ``tax_rate``
  argument of :func:`investval.real_estate.property_fcfe`.
* :mod:`investval.tax.russia` - the owner regimes of the Russian Federation
  (an addition to the book).

:func:`investval.real_estate.property_fcff` and
:func:`~investval.real_estate.property_fcfe` accept a regime as ``tax=``.

Why a breakdown and not a number: a sole proprietor's tax of "59,190" on
revenue of 480,000 reads as a 12 % rate. It may be 57,390 of fixed
contributions the owner pays with or without the property and 1,800
caused by it, a 0.4 % rate. The breakdown keeps the components, what is
attributable to the property and the effective rate side by side.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 26,
   "Estimating cash flows".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .._results import Result
from .._typing import FloatLike
from .._validation import apply_mask, domain_check, finalize, prepare

__all__ = ["FlatTax", "TaxBreakdownResult", "TaxRegime"]


@dataclass(frozen=True, repr=False)
class TaxBreakdownResult(Result):
    """Taxes of one year of a property, by component.

    Every money field may be a float, an array or a pandas object, of the
    kind of the income figures given to :meth:`TaxRegime.breakdown`.

    Attributes
    ----------
    regime : str
        Name of the regime, for example ``"flat"`` or ``"simplified_income"``.
    tax_year : int or None
        Year whose rates and thresholds were used; ``None`` for a regime
        without dated parameters (:class:`FlatTax`).
    revenue : float, ndarray or pandas object
        Revenue of the property in the year: the denominator of
        ``effective_rate``.
    taxable_income : float, ndarray or pandas object
        Base of the income tax attributable to the property (revenue for a
        tax on revenue, income after deductions otherwise).
    tax : float, ndarray or pandas object
        Income tax attributable to the property, after offsets and minimum
        taxes. Negative under :class:`FlatTax` when the property loses
        money: the loss saves taxes on other income.
    contributions : float, ndarray or pandas object
        Social insurance contributions attributable to the property: those
        the owner would not pay without it.
    property_tax : float, ndarray or pandas object
        Tax on the property itself (zero where the regime has none).
    total : float, ndarray or pandas object
        ``tax + contributions + property_tax``: what the property costs its
        owner in taxes. This is the amount the cash flow models subtract.
    total_paid : float, ndarray or pandas object
        Everything the owner pays under the regime in the year, including
        payments that do not depend on this property (fixed contributions
        of a proprietor with other business, taxes on the other business).
        Equal to ``total`` when the property is the owner's only taxed
        activity.
    effective_rate : float, ndarray or pandas object
        ``total / revenue``, a decimal; ``nan`` where revenue is zero. Read
        it instead of a statutory rate: a regime with fixed payments has an
        effective rate far from its headline rate.
    components : dict
        Regime-specific lines, in order, for example the tax before the
        offset of contributions and the offset itself. They describe the
        owner's whole year (with the property), not the increment.
    """

    regime: str
    tax_year: int | None
    revenue: Any
    taxable_income: Any
    tax: Any
    contributions: Any
    property_tax: Any
    total: Any
    total_paid: Any
    effective_rate: Any
    components: dict[str, Any]


class TaxRegime(ABC):
    """Interface of a tax regime: income figures in, a breakdown out.

    A regime is a frozen dataclass whose fields are its rates, thresholds
    and the owner's circumstances. Subclasses implement :meth:`breakdown`
    and set ``needs_revenue`` to False if the tax depends only on income
    after operating expenses, so that a caller who knows only the net
    operating income can use it.

    See Also
    --------
    FlatTax : One marginal rate.
    investval.tax.russia : Regimes of a Russian property owner.

    Examples
    --------
    >>> from investval.tax import FlatTax, TaxRegime
    >>> isinstance(FlatTax(0.2), TaxRegime)
    True
    """

    #: Whether :meth:`breakdown` needs revenue and operating expenses
    #: separately, rather than their difference.
    needs_revenue: ClassVar[bool] = True

    @abstractmethod
    def breakdown(
        self,
        revenue: FloatLike,
        *,
        operating_expenses: FloatLike = 0.0,
        interest_expense: FloatLike = 0.0,
        depreciation: FloatLike = 0.0,
        capex: FloatLike = 0.0,
    ) -> TaxBreakdownResult:
        """Taxes of one year on the given income figures.

        Parameters
        ----------
        revenue : float, array_like or pandas object
            Revenue of the property in the year (rent and other income).
        operating_expenses : float, array_like or pandas object, default 0.0
            Operating expenses paid in the year; ``revenue -
            operating_expenses`` is the net operating income.
        interest_expense : float, array_like or pandas object, default 0.0
            Interest on the property's debt.
        depreciation : float, array_like or pandas object, default 0.0
            Depreciation, for regimes that deduct it.
        capex : float, array_like or pandas object, default 0.0
            Capital spending, for regimes that expense it.

        Returns
        -------
        TaxBreakdownResult
            The tax by component, the totals and the effective rate.
        """


def _per_revenue(total: Any, revenue: Any) -> Any:
    """``total / revenue`` with ``nan`` where revenue is zero."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = total / revenue
    zero = revenue == 0.0
    if isinstance(ratio, (pd.Series, pd.DataFrame)):
        return ratio.mask(zero)
    return np.where(zero, np.nan, ratio)


def _like(value: Any, reference: Any) -> Any:
    """``value`` broadcast to the kind and shape of ``reference``."""
    return value + 0.0 * reference


def _breakdown_result(
    *,
    regime: str,
    tax_year: int | None,
    revenue: Any,
    taxable_income: Any,
    tax: Any,
    contributions: Any,
    property_tax: Any,
    total_paid: Any,
    components: dict[str, Any],
    mask: Any,
) -> TaxBreakdownResult:
    """Assemble a :class:`TaxBreakdownResult`, masking invalid elements."""
    total = tax + contributions + property_tax
    rate = _per_revenue(total, revenue)

    def done(x: Any) -> Any:
        return finalize(apply_mask(_like(x, total), mask))

    return TaxBreakdownResult(
        regime=regime,
        tax_year=tax_year,
        revenue=done(revenue),
        taxable_income=done(taxable_income),
        tax=done(tax),
        contributions=done(contributions),
        property_tax=done(property_tax),
        total=done(total),
        total_paid=done(total_paid),
        effective_rate=done(rate),
        components={k: done(v) for k, v in components.items()},
    )


@dataclass(frozen=True)
class FlatTax(TaxRegime):
    r"""One marginal tax rate on income after expenses, interest and depreciation.

    The tax of the book's cash flow models (ch. 26) [1]_:
    :math:`t \, (R - E - I - D)`, negative for a loss on the assumption
    that the loss saves taxes on the owner's other income. Capital spending
    is not deductible; depreciation is.

    Parameters
    ----------
    rate : float, array_like or pandas object
        Marginal tax rate, in [0, 1].

    See Also
    --------
    investval.real_estate.property_fcfe : Uses it for ``tax_rate``.
    investval.real_estate.real_estate_tax_rate : The rate by legal form.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Estimating cash flows".

    Examples
    --------
    711 Third Avenue in year 1 (book illustration 26.2): net operating
    income $7,101,363, interest $3,957,737, depreciation $2 million, a 38 %
    tax rate:

    >>> from investval.tax import FlatTax
    >>> res = FlatTax(0.38).breakdown(
    ...     7_101_363.0, interest_expense=3_957_737.0, depreciation=2_000_000.0
    ... )
    >>> round(res.tax), round(res.effective_rate, 4)
    (434578, 0.0612)
    """

    rate: FloatLike

    needs_revenue: ClassVar[bool] = False

    def breakdown(
        self,
        revenue: FloatLike,
        *,
        operating_expenses: FloatLike = 0.0,
        interest_expense: FloatLike = 0.0,
        depreciation: FloatLike = 0.0,
        capex: FloatLike = 0.0,
    ) -> TaxBreakdownResult:
        """Tax at the flat rate on the given income figures.

        Parameters
        ----------
        revenue : float, array_like or pandas object
            Revenue of the year; the net operating income when
            ``operating_expenses`` is zero.
        operating_expenses : float, array_like or pandas object, default 0.0
            Operating expenses, deductible.
        interest_expense : float, array_like or pandas object, default 0.0
            Interest, deductible.
        depreciation : float, array_like or pandas object, default 0.0
            Depreciation, deductible.
        capex : float, array_like or pandas object, default 0.0
            Capital spending; not deductible, accepted for the interface.

        Returns
        -------
        TaxBreakdownResult
            ``tax`` and ``total`` equal ``rate`` times the taxable income;
            no contributions, no property tax.

        Raises
        ------
        ValueError
            If ``rate`` lies outside [0, 1] and the ``invalid`` option is
            ``"raise"``.

        Examples
        --------
        >>> from investval.tax import FlatTax
        >>> FlatTax(0.2).breakdown(100.0, operating_expenses=40.0).total
        12.0
        """
        rev, opex, interest, dep, _, t = prepare(
            revenue,
            operating_expenses,
            interest_expense,
            depreciation,
            capex,
            self.rate,
        )
        mask = domain_check((t < 0.0) | (t > 1.0), "rate must lie in [0, 1]")
        taxable = rev - opex - interest - dep
        tax = t * taxable
        return _breakdown_result(
            regime="flat",
            tax_year=None,
            revenue=rev,
            taxable_income=taxable,
            tax=tax,
            contributions=0.0 * tax,
            property_tax=0.0 * tax,
            total_paid=tax,
            components={},
            mask=mask,
        )


from . import russia as russia  # noqa: E402  (the regimes use the helpers above)
