r"""From earnings to free cash flows: taxes and reinvestment.

Book chapter 10 ("From earnings to cash flows"). The cash flow to the firm
is measured after taxes, before debt payments and after reinvestment:

.. math::

    FCFF = EBIT (1 - t) - (\text{capex} - \text{depreciation})
           - \Delta \text{non-cash working capital}.

Each piece has its pitfalls, and this module follows the book through them:

* **Taxes**: effective versus marginal tax rates (:func:`effective_tax_rate`,
  :func:`weighted_marginal_tax_rate`), deferred taxes that eventually come
  due (:func:`deferred_tax_liability`, :func:`deferred_tax_present_value`),
  net operating losses that shelter future income (:func:`taxes_with_nol`)
  and the tax benefit of expensing R&D (:func:`expensing_tax_benefit`,
  :func:`after_tax_operating_income`).
* **Net capital expenditure** including acquisitions and capitalized
  operating expenses, and normalized when capital spending is lumpy
  (:func:`net_capital_expenditure`,
  :func:`normalized_net_capital_expenditure`).
* **Non-cash working capital**: current assets without cash, minus current
  liabilities without interest-bearing debt, and its projected changes
  (:func:`non_cash_working_capital`, :func:`change_in_working_capital`,
  :func:`working_capital_ratio`, :func:`marginal_working_capital_ratio`).
* **Reinvestment and free cash flow** (:func:`reinvestment`, :func:`fcff`).

Free cash flow to equity is in the chapter on equity valuation models
(ch. 14) and the reinvestment rate with the fundamentals of growth
(ch. 11). Formulas follow the "same kind in, same kind out" rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import tvm
from ._results import Result
from ._typing import FloatLike
from ._validation import (
    apply_mask,
    as_1d,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from .accounting import _align

__all__ = [
    "TaxScheduleResult",
    "after_tax_operating_income",
    "change_in_working_capital",
    "deferred_tax_liability",
    "deferred_tax_present_value",
    "effective_tax_rate",
    "expensing_tax_benefit",
    "fcff",
    "marginal_working_capital_ratio",
    "net_capital_expenditure",
    "non_cash_working_capital",
    "normalized_net_capital_expenditure",
    "reinvestment",
    "taxes_with_nol",
    "weighted_marginal_tax_rate",
    "working_capital_ratio",
]


def _as_float_array(x: Any, name: str) -> np.ndarray:
    try:
        return np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric") from exc


def _along_last_axis(x: Any, name: str) -> tuple[np.ndarray, Any]:
    """Values of a per-period input with periods along the last axis.

    Returns the float array and the pandas object whose labels the reduced
    result should carry (the index of a DataFrame), or None.
    """
    values = _as_float_array(x, name)
    if values.ndim == 0:
        values = values.reshape(1)
    labels = x if isinstance(x, pd.DataFrame) else None
    return values, labels


def _reduced(result: np.ndarray, *inputs: Any, name: str | None = None) -> Any:
    """Wrap a result reduced over the last axis: DataFrame rows become a Series."""
    for x in inputs:
        if isinstance(x, pd.DataFrame) and result.shape == (len(x.index),):
            return pd.Series(result, index=x.index, name=name)
    return finalize(result)


# ---------------------------------------------------------------------------
# Taxes
# ---------------------------------------------------------------------------
def effective_tax_rate(taxes: FloatLike, taxable_income: FloatLike) -> Any:
    r"""Effective tax rate: taxes due over taxable income.

    The rate reported in financial statements. It often differs from the
    marginal rate, the rate on the last dollar of income, because firms
    keep different books for tax and reporting, use tax credits, defer
    taxes and earn income in low-tax countries (ch. 10).

    Parameters
    ----------
    taxes : float, array_like or pandas object
        Taxes due (the income tax expense) for the period.
    taxable_income : float, array_like or pandas object
        Taxable income, usually pre-tax income in the income statement;
        must be non-zero.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{taxes} / \text{taxable income}`.

    Raises
    ------
    ValueError
        If ``taxable_income`` is zero and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    weighted_marginal_tax_rate : Marginal rate of a multinational.

    Notes
    -----
    Use the marginal rate in perpetuity (for the terminal value); the
    effective rate can be used for the first years and moved towards the
    marginal rate over time (illustration 10.1). A negative effective rate
    is possible, for a firm that pays taxes on its tax books while
    reporting a loss (ch. 10, footnote on p. 362 of the Russian edition),
    and is returned as such.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Effective versus marginal tax rate".

    Examples
    --------
    Xerox in 1998 (book illustration 9.6): taxes of $207 million on
    pre-tax income of $763 million:

    >>> from investval import cashflows
    >>> round(cashflows.effective_tax_rate(207.0, 763.0), 4)
    0.2713
    """
    tx, ti = prepare(taxes, taxable_income)
    mask = domain_check(ti == 0.0, "taxable_income must be non-zero")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = tx / ti
    return finalize(apply_mask(result, mask))


def weighted_marginal_tax_rate(tax_rates: Any, income: Any) -> Any:
    r"""Marginal tax rate of a multinational: income-weighted country rates.

    The first of three ways the book gives to handle income taxed in
    several countries; the others are the rate of the country of
    incorporation and a separate rate on each country's income stream.
    The weights shift over time when income grows at different rates in
    different countries (ch. 10).

    Parameters
    ----------
    tax_rates : array_like, pandas.Series or pandas.DataFrame
        Marginal tax rate of each country, countries along the last axis
        (the columns of a DataFrame; each row a firm).
    income : array_like, pandas.Series or pandas.DataFrame
        Income earned in each country, with the shape of ``tax_rates``; the
        total must be positive. Two pandas inputs are matched by label
        (countries, and firms for DataFrames), not by position.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\sum_i t_i I_i / \sum_i I_i`, one value per row (a Series
        indexed like a DataFrame input).

    Raises
    ------
    ValueError
        If the income of a row does not sum to a positive amount and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    effective_tax_rate : Rate from the income statement.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Effective versus marginal tax rate" (marginal tax rates for
       multinationals).

    Examples
    --------
    >>> from investval import cashflows
    >>> cashflows.weighted_marginal_tax_rate([0.35, 0.20], income=[300.0, 100.0])
    0.3125
    """
    tax_rates, income = _align(tax_rates, income)
    t, t_labels = _along_last_axis(tax_rates, "tax_rates")
    w, w_labels = _along_last_axis(income, "income")
    t, w = np.broadcast_arrays(t, w)
    total = w.sum(axis=-1)
    mask = domain_check(total <= 0.0, "income must sum to a positive amount")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = (t * w).sum(axis=-1) / total
    result = apply_mask(result, mask)
    return _reduced(np.asarray(result), t_labels, w_labels)


@dataclass(frozen=True, repr=False)
class TaxScheduleResult(Result):
    r"""Year-by-year taxes of a firm carrying net operating losses forward.

    Attributes
    ----------
    total_taxes : float
        Taxes over all the years of the schedule.
    total_tax_savings : float
        Taxes saved by using the net operating loss, the sum of
        ``tax_savings``.
    ending_nol : float
        Net operating loss left at the end of the last year.
    schedule : pandas.DataFrame
        One row per year with the columns ``ebit``, ``beginning_nol``,
        ``nol_used``, ``ending_nol``, ``taxable_income``, ``taxes``,
        ``effective_tax_rate`` (taxes over EBIT, zero in loss years),
        ``after_tax_operating_income`` (EBIT minus taxes) and
        ``tax_savings`` (NOL used times the tax rate).
    """

    total_taxes: float
    total_tax_savings: float
    ending_nol: float
    schedule: pd.DataFrame


def taxes_with_nol(ebit: Any, nol: float, tax_rate: Any) -> TaxScheduleResult:
    r"""Taxes year by year when net operating losses are carried forward.

    Losses add to the net operating loss (NOL); positive operating income
    is first offset by the NOL, so the firm pays no taxes until the NOL is
    used up, and its tax rate climbs towards the marginal rate (ch. 10).
    The after-tax operating income of the schedule feeds a valuation
    directly, which avoids the shortcut of adding NOL times the tax rate to
    value: that shortcut assumes the savings are certain and immediate, and
    overstates them.

    Parameters
    ----------
    ebit : array_like or pandas.Series of shape (n,)
        Forecast operating income of years 1, ..., n; losses negative. A
        Series keeps its index in the schedule.
    nol : float
        Net operating loss carried forward at the start of year 1; must be
        non-negative.
    tax_rate : float, array_like or pandas.Series of shape (n,)
        Marginal tax rate, constant or one per year; must lie in [0, 1]. A
        Series is matched to a Series ``ebit`` by label.

    Returns
    -------
    TaxScheduleResult
        Totals and the year-by-year schedule.

    Raises
    ------
    TypeError
        If ``nol`` is not a scalar.
    ValueError
        If ``ebit`` is empty or not one-dimensional, ``tax_rate`` does not
        broadcast to its length, or (under the default ``invalid`` option)
        ``nol`` is negative or a tax rate lies outside [0, 1]. Under the
        other policies a negative NOL makes the schedule ``nan`` and an
        invalid rate the taxes of its year.

    See Also
    --------
    effective_tax_rate : Tax rate from reported figures.

    Notes
    -----
    For each year, with :math:`N` the NOL at the start of the year:

    .. math::

        \text{used} = \min(N, \max(EBIT, 0)),\quad
        \text{taxes} = t \, (\max(EBIT, 0) - \text{used}),\quad
        N' = N - \text{used} + \max(-EBIT, 0).

    The NOL never expires here; where the law limits carryforwards, or a
    buyer could use the losses better than the firm (ch. 26), their value
    differs. Changing tax rates also change the after-tax cost of debt in
    the cost of capital (zero while the losses shelter income).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "The effect of net operating losses".

    Examples
    --------
    Tesla Motors from year 6 of the book's forecast (illustration 10.2): an
    NOL of $568 million, operating income of $197, 292, 369 and 421
    million, a 40 % tax rate:

    >>> from investval import cashflows
    >>> res = cashflows.taxes_with_nol([197.0, 292.0, 369.0, 421.0], 568.0, 0.40)
    >>> res.schedule[["ending_nol", "taxable_income", "taxes"]]
          ending_nol  taxable_income  taxes
    year
    1          371.0             0.0    0.0
    2           79.0             0.0    0.0
    3            0.0           290.0  116.0
    4            0.0           421.0  168.4
    >>> round(float(res.schedule["effective_tax_rate"].iloc[2]), 4)
    0.3144
    """
    flows, index = as_1d(ebit, "ebit")
    n = flows.size
    if n == 0:
        raise ValueError("ebit must hold at least one year")
    if np.ndim(nol) != 0:
        raise TypeError(f"nol must be a scalar; got {nol!r}")
    start = float(nol)
    if isinstance(tax_rate, pd.Series) and isinstance(ebit, pd.Series):
        tax_rate = tax_rate.reindex(ebit.index)  # match years by label
    rates = np.array(
        np.broadcast_to(_as_float_array(tax_rate, "tax_rate"), (n,)), dtype=np.float64
    )
    nol_mask = domain_check(start < 0.0, "nol must be non-negative")
    rate_mask = domain_check(
        (rates < 0.0) | (rates > 1.0), "tax_rate must lie in [0, 1]"
    )
    if nol_mask is not None:
        start = np.nan  # every NOL-dependent figure becomes nan
    if rate_mask is not None:
        rates[np.asarray(rate_mask, dtype=bool)] = np.nan  # only those years' taxes
    columns = {
        key: np.empty(n)
        for key in (
            "beginning_nol",
            "nol_used",
            "ending_nol",
            "taxable_income",
            "taxes",
            "effective_tax_rate",
        )
    }
    remaining = start
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i, (e, t) in enumerate(zip(flows, rates, strict=True)):
            columns["beginning_nol"][i] = remaining
            if np.isnan(e):
                used = taxable = taxes = rate = np.nan
                remaining = np.nan
            elif e > 0.0:
                used = float(np.minimum(remaining, e))
                taxable = e - used
                taxes = taxable * t
                rate = taxes / e
                remaining = remaining - used
            else:
                used = taxable = 0.0
                taxes = rate = 0.0 * t  # zero, or nan for an invalid rate
                remaining = remaining - e
            columns["nol_used"][i] = used
            columns["ending_nol"][i] = remaining
            columns["taxable_income"][i] = taxable
            columns["taxes"][i] = taxes
            columns["effective_tax_rate"][i] = rate
        table = pd.DataFrame(
            {
                "ebit": flows,
                **columns,
                "after_tax_operating_income": flows - columns["taxes"],
                "tax_savings": columns["nol_used"] * rates,
            },
            index=pd.RangeIndex(1, n + 1, name="year") if index is None else index,
        )
    return TaxScheduleResult(
        total_taxes=float(table["taxes"].sum(skipna=False)),
        total_tax_savings=float(table["tax_savings"].sum(skipna=False)),
        ending_nol=float(table["ending_nol"].iloc[-1]),
        schedule=table,
    )


def deferred_tax_liability(
    ebit: FloatLike,
    tax_rate: FloatLike,
    effective_tax_rate: FloatLike,
    *,
    base_liability: FloatLike = 0.0,
) -> Any:
    r"""Deferred tax liability accumulated by paying the effective tax rate.

    A firm that pays taxes at an effective rate below its marginal rate
    defers the difference; the deferred taxes come due eventually and
    reduce firm value (ch. 10).

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Operating income of each year, years along the last axis.
    tax_rate : float, array_like or pandas object
        Marginal tax rate.
    effective_tax_rate : float, array_like or pandas object
        Tax rate actually paid.
    base_liability : float, array_like or pandas object, default 0.0
        Deferred tax liability at the start of the first year.

    Returns
    -------
    float, ndarray or pandas object
        Liability at the end of each year,
        :math:`DTL_T = DTL_0 + \sum_{s \le T} EBIT_s (t - t_{eff})`; the
        last element is the liability at the end of the forecast.

    See Also
    --------
    deferred_tax_present_value : Present value of paying it off.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Effective versus marginal tax rate" (illustration 10.1).

    Examples
    --------
    Convoy (book illustration 10.1): $200 million of deferred taxes today,
    operating income growing 10 % a year from $150 million, taxed at 20 %
    instead of 40 % for five years:

    >>> import numpy as np
    >>> from investval import cashflows
    >>> ebit = 150.0 * 1.10 ** np.arange(1, 6)
    >>> liability = cashflows.deferred_tax_liability(
    ...     ebit, 0.40, 0.20, base_liability=200.0
    ... )
    >>> round(float(liability[-1]), 2)
    401.47
    """
    e, t, te, b = prepare(ebit, tax_rate, effective_tax_rate, base_liability)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        increments = e * (t - te)
        # A missing year leaves every later liability missing, as with NumPy.
        if isinstance(increments, pd.Series):
            return increments.cumsum(skipna=False) + b
        if isinstance(increments, pd.DataFrame):
            return increments.cumsum(axis=1, skipna=False) + b
        if np.ndim(increments):
            return finalize(np.cumsum(increments, axis=-1) + b)
        return finalize(b + increments)


def deferred_tax_present_value(
    liability: FloatLike,
    n_years: FloatLike,
    discount_rate: FloatLike,
    *,
    deferral: FloatLike = 0.0,
) -> Any:
    r"""Present value of a deferred tax liability paid in equal instalments.

    Parameters
    ----------
    liability : float, array_like or pandas object
        Deferred tax liability to be paid.
    n_years : float, array_like or pandas object
        Number of equal annual payments; must be positive.
    discount_rate : float, array_like or pandas object
        Discount rate (the cost of capital in the book's example).
    deferral : float, array_like or pandas object, default 0.0
        Years before the payments start: the first payment falls at the end
        of year ``deferral + 1``; must be non-negative.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\frac{L}{n} \, \frac{1 - (1 + r)^{-n}}{r} \,
        \frac{1}{(1 + r)^{d}}`, to be subtracted from firm value.

    Raises
    ------
    ValueError
        If ``n_years`` is not positive, ``discount_rate`` is not above -1
        or ``deferral`` is negative, and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    deferred_tax_liability : The liability built up by low effective rates.
    investval.tvm.annuity_present_value : The annuity factor.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Effective versus marginal tax rate" (illustration 10.1).

    Examples
    --------
    Convoy (book illustration 10.1): $200 million paid over four years at
    9 %, and $401.47 million paid over ten years starting in year six:

    >>> from investval import cashflows
    >>> round(cashflows.deferred_tax_present_value(200.0, 4, 0.09), 2)
    161.99
    >>> round(cashflows.deferred_tax_present_value(401.47, 10, 0.09, deferral=5), 2)
    167.45
    """
    liab, n, r, d = prepare(liability, n_years, discount_rate, deferral)
    mask = combine_masks(
        domain_check(n <= 0.0, "n_years must be positive"),
        domain_check(r <= -1.0, "discount_rate must be greater than -1 (-100 %)"),
        domain_check(d < 0.0, "deferral must be non-negative"),
    )
    # Invalid rates become nan before reaching tvm, whose own check would
    # otherwise raise or warn a second time; the mask restores nan at the end.
    safe_rate = apply_mask(r, r <= -1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        payment = liab / n
    annuity = tvm.annuity_present_value(payment, safe_rate, n)
    result = tvm.present_value(annuity, safe_rate, d)
    return finalize(apply_mask(result, mask))


def expensing_tax_benefit(
    expense: FloatLike, amortization: FloatLike, tax_rate: FloatLike
) -> Any:
    r"""Extra tax benefit from expensing a capital expense such as R&D.

    The tax code lets firms deduct all of their R&D, while a capital
    expenditure would only be deductible through its amortization. When R&D
    is capitalized for valuation (ch. 9) this benefit must be added to
    after-tax operating income (ch. 10).

    Parameters
    ----------
    expense : float, array_like or pandas object
        Expense of the current year (R&D).
    amortization : float, array_like or pandas object
        Amortization of the capitalized asset in the current year.
    tax_rate : float, array_like or pandas object
        Marginal tax rate.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(\text{expense} - \text{amortization}) \times t`.

    See Also
    --------
    after_tax_operating_income : Adds the benefit to operating income.
    investval.accounting.capitalize_rd : Expense and amortization.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "The tax benefits of R&D expensing".

    Examples
    --------
    Amgen (book illustration 10.3): R&D of $3030 million, amortization of
    $1694 million, a 35 % tax rate (the book prints $468.6 million for
    1060.5 - 592.9):

    >>> from investval import cashflows
    >>> round(cashflows.expensing_tax_benefit(3030.0, 1694.0, 0.35), 1)
    467.6
    """
    x, a, t = prepare(expense, amortization, tax_rate)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = (x - a) * t
    return finalize(result)


def after_tax_operating_income(
    ebit: FloatLike,
    tax_rate: FloatLike,
    *,
    capitalized_expense: FloatLike = 0.0,
    capitalized_amortization: FloatLike = 0.0,
) -> Any:
    r"""After-tax operating income, adjusted for capitalized expenses.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Reported operating income (after the expense).
    tax_rate : float, array_like or pandas object
        Marginal tax rate.
    capitalized_expense : float, array_like or pandas object, default 0.0
        Current-year expense reclassified as a capital expenditure (R&D).
    capitalized_amortization : float, array_like or pandas object, default 0.0
        Amortization of the asset the reclassified expenses created.

    Returns
    -------
    float, ndarray or pandas object
        :math:`EBIT (1 - t) + \text{expense} - \text{amortization}`.

    See Also
    --------
    expensing_tax_benefit : The tax benefit behind the formula.
    investval.accounting.capitalize_rd : Expense and amortization.

    Notes
    -----
    The adjusted pre-tax operating income :math:`EBIT + X - A` taxed at
    :math:`t`, plus the tax benefit of expensing :math:`(X - A) t`, gives
    :math:`EBIT (1 - t) + X - A`: the difference between the expense and
    its amortization passes to after-tax income untaxed (ch. 10).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "The tax benefits of R&D expensing".

    Examples
    --------
    Amgen (book illustration 10.3): operating income of $5594 million, a
    35 % tax rate, R&D of $3030 million and amortization of $1694 million:

    >>> from investval import cashflows
    >>> round(
    ...     cashflows.after_tax_operating_income(
    ...         5594.0,
    ...         0.35,
    ...         capitalized_expense=3030.0,
    ...         capitalized_amortization=1694.0,
    ...     ),
    ...     1,
    ... )
    4972.1
    """
    e, t, x, a = prepare(ebit, tax_rate, capitalized_expense, capitalized_amortization)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = e * (1.0 - t) + x - a
    return finalize(result)


# ---------------------------------------------------------------------------
# Net capital expenditure
# ---------------------------------------------------------------------------
def net_capital_expenditure(
    capex: FloatLike,
    depreciation: FloatLike,
    *,
    acquisitions: FloatLike = 0.0,
    capitalized_expense: FloatLike = 0.0,
    capitalized_amortization: FloatLike = 0.0,
    asset_sales: FloatLike = 0.0,
) -> Any:
    r"""Net capital expenditure, including acquisitions and capitalized expenses.

    Depreciation pays for part of the capital expenditures; only the excess
    drains cash. The book widens capital expenditures to acquisitions
    (internal and external investments alike, whether paid in cash or
    stock) and to operating expenses reclassified as capital expenses,
    whose amortization joins depreciation (ch. 9-10).

    Parameters
    ----------
    capex : float, array_like or pandas object
        Capital expenditures from the cash flow statement.
    depreciation : float, array_like or pandas object
        Depreciation and amortization (tax-deductible amortization only).
    acquisitions : float, array_like or pandas object, default 0.0
        Price paid for acquisitions, normalized when they are lumpy.
    capitalized_expense : float, array_like or pandas object, default 0.0
        Current-year operating expense reclassified as a capital
        expenditure (R&D).
    capitalized_amortization : float, array_like or pandas object, default 0.0
        Amortization of the asset created by the reclassified expenses.
    asset_sales : float, array_like or pandas object, default 0.0
        Proceeds, after capital gains taxes, from asset sales that occur
        regularly; the gains are then left out of earnings (ch. 9).

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{capex} - \text{depreciation} + \text{acquisitions} +
        \text{expense} - \text{amortization} - \text{asset sales}`.

    See Also
    --------
    normalized_net_capital_expenditure : For lumpy capital spending.
    investval.accounting.capitalize_rd : Expense and amortization.
    fcff : Free cash flow to the firm.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Net capital expenditures"; ch. 9, "Accounting earnings and
       real profits" (divestitures).

    Examples
    --------
    Cisco in 1999 (book illustration 10.6): capital expenditures of $584
    million, depreciation of $486 million, acquisitions of $2516 million,
    R&D of $1594 million and $484.60 million of amortization of the
    research asset:

    >>> from investval import cashflows
    >>> cashflows.net_capital_expenditure(
    ...     584.0,
    ...     486.0,
    ...     acquisitions=2516.0,
    ...     capitalized_expense=1594.0,
    ...     capitalized_amortization=484.60,
    ... )
    3723.4
    """
    c, d, acq, x, a, s = prepare(
        capex,
        depreciation,
        acquisitions,
        capitalized_expense,
        capitalized_amortization,
        asset_sales,
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = c - d + acq + x - a - s
    return finalize(result)


def normalized_net_capital_expenditure(capex: Any, depreciation: FloatLike) -> Any:
    r"""Net capital expenditure with capital spending averaged over several years.

    Capital spending is lumpy: a new plant every few years. Averaging
    capital expenditures over enough years and subtracting the current
    depreciation smooths the lumps without understating depreciation, which
    the tax benefit reflects as it stands (ch. 10). For firms without a
    usable history, an industry average of capital expenditures as a
    multiple of depreciation is the alternative.

    Parameters
    ----------
    capex : array_like, pandas.Series or pandas.DataFrame
        Capital expenditures of past years, years along the last axis (the
        columns of a DataFrame; each row a firm).
    depreciation : float, array_like or pandas.Series
        Depreciation of the current year, one per row.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\overline{\text{capex}} - \text{depreciation}_{current}`.

    Raises
    ------
    ValueError
        If ``capex`` holds no years.

    See Also
    --------
    net_capital_expenditure : One year's net capital expenditure.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Net capital expenditures" (lumpy capital expenditures and
       the need for smoothing).

    Examples
    --------
    Reliance Industries (book illustration 10.4): capital expenditures of
    1997-2000 and depreciation of Rs 12 784 million in 2000. (The book's
    text subtracts a mistyped average of 21 166 and prints 8382; its own
    table gives an average of 21 666.)

    >>> from investval import cashflows
    >>> cashflows.normalized_net_capital_expenditure(
    ...     [24077.0, 23247.0, 18223.0, 21118.0], depreciation=12784.0
    ... )
    8882.25
    """
    values, labels = _along_last_axis(capex, "capex")
    if values.shape[-1] == 0:
        raise ValueError("capex must hold at least one year")
    average = _reduced(np.asarray(values.mean(axis=-1)), labels)
    (d,) = prepare(depreciation)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = average - d
    return finalize(result)


# ---------------------------------------------------------------------------
# Working capital
# ---------------------------------------------------------------------------
def non_cash_working_capital(
    current_assets: FloatLike,
    cash: FloatLike,
    current_liabilities: FloatLike,
    short_term_debt: FloatLike,
) -> Any:
    r"""Non-cash working capital: working capital without cash and debt.

    Cash and marketable securities earn a fair return and are valued
    separately, so they leave current assets; interest-bearing debt is
    part of the capital in the cost of capital, so it leaves current
    liabilities (ch. 10).

    Parameters
    ----------
    current_assets : float, array_like or pandas object
        Current assets.
    cash : float, array_like or pandas object
        Cash and marketable securities included in ``current_assets``. A
        firm that must hold operating cash earning less than a fair return
        (in an economy with a poor banking system) may leave that part in.
    current_liabilities : float, array_like or pandas object
        Current liabilities.
    short_term_debt : float, array_like or pandas object
        Interest-bearing debt in ``current_liabilities``: short-term debt
        and the current portion of long-term debt.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(\text{current assets} - \text{cash}) -
        (\text{current liabilities} - \text{short-term debt})`.

    See Also
    --------
    investval.accounting.net_working_capital : The accounting definition.
    change_in_working_capital : Year-to-year investment in it.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Investment in working capital".

    Examples
    --------
    Marks and Spencer in 1999 (book illustration 10.7): current assets of
    $3252 million including $282 million of cash and $204 million of
    marketable securities, current liabilities of $2031 million including
    $913 million of short-term debt:

    >>> from investval import cashflows
    >>> cashflows.non_cash_working_capital(3252.0, 282.0 + 204.0, 2031.0, 913.0)
    1648.0
    """
    ca, c, cl, d = prepare(current_assets, cash, current_liabilities, short_term_debt)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = (ca - c) - (cl - d)
    return finalize(result)


def change_in_working_capital(working_capital: Any) -> Any:
    r"""Change in non-cash working capital from one period to the next.

    An increase ties up cash and reduces the cash flow; a decrease releases
    cash. Projected from working capital as a share of revenue (current,
    marginal, historical average or industry average share), the changes
    are smoother than year-to-year history (ch. 10).

    Parameters
    ----------
    working_capital : array_like, pandas.Series or pandas.DataFrame
        Non-cash working capital of consecutive periods, the base period
        first, periods along the last axis (the columns of a DataFrame).
        For projections pass ``ratio * revenue`` including the base year.

    Returns
    -------
    ndarray, pandas.Series or pandas.DataFrame
        :math:`WC_t - WC_{t-1}` for every period after the first; a Series
        or DataFrame keeps the labels of those periods.

    Raises
    ------
    ValueError
        If there are fewer than two periods.

    See Also
    --------
    working_capital_ratio : Working capital as a share of revenue.
    marginal_working_capital_ratio : Change in working capital over change
        in revenue.

    Notes
    -----
    With a constant ratio :math:`w` of revenue, the change is
    :math:`w \, (R_t - R_{t-1})`. Negative changes are plausible for a few
    years when a firm manages working capital better, but not forever.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Investment in working capital" (estimating expected changes
       in non-cash working capital).

    Examples
    --------
    The Gap (book illustration 10.8): revenue of $13 673 million growing
    10 % a year and the marginal ratio of 15.06 % (307 / 2038):

    >>> import numpy as np
    >>> from investval import cashflows
    >>> revenue = 13673.0 * 1.10 ** np.arange(6)
    >>> cashflows.change_in_working_capital(307.0 / 2038.0 * revenue).round(2)
    array([205.97, 226.56, 249.22, 274.14, 301.56])
    """
    values = _as_float_array(working_capital, "working_capital")
    if values.ndim == 0 or values.shape[-1] < 2:
        raise ValueError("working capital needs at least two periods")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        changes = np.diff(values, axis=-1)
    if isinstance(working_capital, pd.Series):
        return pd.Series(
            changes, index=working_capital.index[1:], name=working_capital.name
        )
    if isinstance(working_capital, pd.DataFrame):
        return pd.DataFrame(
            changes,
            index=working_capital.index,
            columns=working_capital.columns[1:],
        )
    return changes


def working_capital_ratio(working_capital: FloatLike, revenue: FloatLike) -> Any:
    r"""Non-cash working capital as a share of revenue.

    Parameters
    ----------
    working_capital : float, array_like or pandas object
        Non-cash working capital.
    revenue : float, array_like or pandas object
        Revenue of the same period; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`WC / \text{revenue}`.

    Raises
    ------
    ValueError
        If ``revenue`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    marginal_working_capital_ratio : The ratio on the last change.
    change_in_working_capital : Projected changes from the ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Investment in working capital".

    Examples
    --------
    The Gap in 2000 (book illustration 10.8):

    >>> from investval import cashflows
    >>> round(cashflows.working_capital_ratio(470.0, 13673.0), 4)
    0.0344
    """
    wc, rev = prepare(working_capital, revenue)
    mask = domain_check(rev <= 0.0, "revenue must be positive")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = wc / rev
    return finalize(apply_mask(result, mask))


def marginal_working_capital_ratio(working_capital: Any, revenue: Any) -> Any:
    r"""Change in non-cash working capital over the change in revenue.

    The marginal ratio suits firms whose growth comes from a business with
    different working capital needs from the rest, such as a retailer
    growing online (ch. 10).

    Parameters
    ----------
    working_capital : array_like, pandas.Series or pandas.DataFrame
        Non-cash working capital of consecutive periods, periods along the
        last axis.
    revenue : array_like, pandas.Series or pandas.DataFrame
        Revenue of the same periods.

    Returns
    -------
    ndarray, pandas.Series or pandas.DataFrame
        :math:`\Delta WC_t / \Delta \text{revenue}_t` for every period after
        the first.

    Raises
    ------
    ValueError
        If there are fewer than two periods, or a change in revenue is zero
        and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    working_capital_ratio : The average ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Investment in working capital".

    Examples
    --------
    The Gap, 1999-2000 (book illustration 10.8):

    >>> from investval import cashflows
    >>> cashflows.marginal_working_capital_ratio(
    ...     [163.0, 470.0], [11635.0, 13673.0]
    ... ).round(4)
    array([0.1506])
    """
    d_wc = change_in_working_capital(working_capital)
    d_rev = change_in_working_capital(revenue)
    mask = domain_check(d_rev == 0.0, "the change in revenue must be non-zero")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = d_wc / d_rev
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Reinvestment and free cash flow
# ---------------------------------------------------------------------------
def reinvestment(net_capex: FloatLike, change_in_working_capital: FloatLike) -> Any:
    r"""Reinvestment: net capital expenditure plus investment in working capital.

    Parameters
    ----------
    net_capex : float, array_like or pandas object
        Net capital expenditure (see :func:`net_capital_expenditure`).
    change_in_working_capital : float, array_like or pandas object
        Change in non-cash working capital.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(\text{capex} - \text{depreciation}) + \Delta WC`.

    See Also
    --------
    fcff : Free cash flow after reinvestment.

    Notes
    -----
    The reinvestment rate, reinvestment over after-tax operating income,
    is defined with the fundamentals of growth (ch. 11). When R&D is
    capitalized, divide by the adjusted
    :func:`after_tax_operating_income`, which includes the tax benefit of
    expensing.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "Reinvestment needs".

    Examples
    --------
    >>> from investval import cashflows
    >>> cashflows.reinvestment(30.0, 10.0)
    40.0
    """
    c, w = prepare(net_capex, change_in_working_capital)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = c + w
    return finalize(result)


def fcff(
    ebit: FloatLike,
    tax_rate: FloatLike,
    net_capex: FloatLike,
    change_in_working_capital: FloatLike,
) -> Any:
    r"""Free cash flow to the firm.

    The cash flow left after taxes and reinvestment and before any payment
    to lenders or stockholders, discounted at the cost of capital to value
    the firm (ch. 10, ch. 15).

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Operating income.
    tax_rate : float, array_like or pandas object
        Tax rate on operating income: marginal in perpetuity, possibly the
        effective rate in early years.
    net_capex : float, array_like or pandas object
        Capital expenditures minus depreciation, acquisitions included (see
        :func:`net_capital_expenditure`).
    change_in_working_capital : float, array_like or pandas object
        Change in non-cash working capital.

    Returns
    -------
    float, ndarray or pandas object
        :math:`EBIT (1 - t) - (\text{capex} - \text{depreciation}) -
        \Delta WC`.

    See Also
    --------
    after_tax_operating_income, reinvestment : The two parts.
    investval.dcf.discount_cash_flows : Discounting a forecast of FCFF.

    Notes
    -----
    Capitalizing R&D does not change the free cash flow: the additions to
    after-tax operating income and to net capital expenditure cancel
    (illustration 10.5). Use reported operating income with unadjusted
    capital expenditures here, or the adjusted pair of
    :func:`after_tax_operating_income` and :func:`net_capital_expenditure`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 10, "From earnings to cash flows".

    Examples
    --------
    Convoy in year 1 (book illustration 10.1): operating income of $165
    million taxed at 20 % and reinvestment of $33 million:

    >>> from investval import cashflows
    >>> cashflows.fcff(165.0, 0.20, net_capex=33.0, change_in_working_capital=0.0)
    99.0
    """
    e, t, c, w = prepare(ebit, tax_rate, net_capex, change_in_working_capital)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = e * (1.0 - t) - c - w
    return finalize(result)
