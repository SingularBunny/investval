r"""Financial statements: profitability, risk ratios and adjusted earnings.

Book chapters 3 ("Understanding financial statements") and 9 ("Measuring
earnings"). Valuation starts from the accounting statements, but accounting
answers its questions differently from a valuation:

* **Profitability** (ch. 3): return on assets, return on capital and return
  on equity, and their decompositions,

  .. math::

      ROC = \frac{EBIT (1 - t)}{\text{sales}}
            \times \frac{\text{sales}}{BV_{capital}},
      \qquad
      ROE = ROC + \frac{D}{E} \left[ROC - i (1 - t)\right].

* **Risk** (ch. 3): liquidity, turnover, coverage and debt ratios. The
  interest coverage ratio (with ``lease_expense``, the fixed charges
  coverage ratio) and the debt ratios live in
  :mod:`investval.cost_of_capital`
  (:func:`~investval.cost_of_capital.interest_coverage_ratio`,
  :func:`~investval.cost_of_capital.debt_to_capital_ratio`,
  :func:`~investval.cost_of_capital.debt_to_equity_ratio`); pass them book
  values for the book-value ratios of the chapter.
* **Adjusted earnings** (ch. 9): trailing twelve-month figures, R&D and
  other capital expenses reclassified from operating expenses
  (:func:`capitalize_rd`, :func:`capitalize_expenses`), operating leases
  converted to debt (:func:`capitalize_operating_leases`) and earnings
  cleaned of one-time and volatile items (:func:`normalized_earnings`).

All formulas follow the "same kind in, same kind out" rule: floats give
floats, arrays broadcast, pandas objects keep their labels. Money amounts can
be in any currency unit, consistently.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import tvm
from ._results import Result
from ._typing import FloatLike
from ._validation import align_pandas as _align
from ._validation import (
    apply_mask,
    as_1d,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)

__all__ = [
    "CapitalizedExpenseResult",
    "OperatingLeaseResult",
    "ROEDecompositionResult",
    "after_tax_operating_margin",
    "capital_turnover",
    "capitalize_expenses",
    "capitalize_operating_leases",
    "capitalize_rd",
    "cash_fixed_charge_coverage_ratio",
    "cash_flow_to_capex_ratio",
    "cross_holding_category",
    "current_ratio",
    "debt_to_capital_from_debt_to_equity",
    "debt_to_equity_from_debt_to_capital",
    "decompose_roe",
    "ending_book_equity",
    "fifo_cost_of_goods_sold",
    "fifo_inventory",
    "inventory_turnover",
    "invested_capital",
    "is_capital_lease",
    "net_working_capital",
    "normalized_earnings",
    "payables_turnover",
    "quick_ratio",
    "receivables_turnover",
    "required_financing_period",
    "return_on_assets",
    "return_on_capital",
    "return_on_equity",
    "roe_from_roc",
    "trailing_twelve_months",
    "turnover_days",
]


# Arithmetic on infinite or missing inputs gives inf/nan without warnings.
def _positive(x: Any, name: str) -> Any:
    return domain_check(x <= 0.0, f"{name} must be positive")


def _sum_last_axis(x: Any) -> Any:
    """Sum over periods: the last axis of an array, the index of a Series."""
    if isinstance(x, pd.Series):
        return np.float64(x.sum())
    if isinstance(x, pd.DataFrame):
        return x.sum(axis=1)
    arr = np.asarray(x, dtype=np.float64)
    return arr.sum(axis=-1) if arr.ndim else arr


def _ratio(numerator: Any, denominator: Any, name: str) -> Any:
    """Divide, sending non-positive denominators through the invalid policy."""
    mask = _positive(denominator, name)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = numerator / denominator
    return finalize(apply_mask(result, mask))


def _check_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1; got {value}")
    return int(value)


def _optional_sum(*terms: Any) -> Any:
    """Sum the terms, or return None if any of them is None."""
    if any(term is None for term in terms):
        return None
    total = prepare(terms[0])[0]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for term in terms[1:]:
            total = total + prepare(term)[0]
    return finalize(total)


# ---------------------------------------------------------------------------
# Profitability
# ---------------------------------------------------------------------------
def return_on_assets(
    ebit: FloatLike, tax_rate: FloatLike, total_assets: FloatLike
) -> Any:
    r"""Return on assets: after-tax operating income over total assets.

    The return on assets measures how efficiently a firm generates profits
    from its assets before the effect of financing (ch. 3).

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Earnings before interest and taxes (operating income).
    tax_rate : float, array_like or pandas object
        Tax rate on operating income. Pass ``0.0`` for the pre-tax return on
        assets, useful when a buyer with a different tax rate values the firm.
    total_assets : float, array_like or pandas object
        Book value of total assets; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`ROA = EBIT (1 - t) / \text{total assets}`.

    Raises
    ------
    ValueError
        If ``total_assets`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    return_on_capital : Operating return on the capital invested in the firm.

    Notes
    -----
    Equivalently, :math:`ROA = [\text{net income} + \text{interest} (1 - t)]
    / \text{total assets}` when net income has no non-operating items.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Measuring earnings and profitability".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.return_on_assets(100.0, tax_rate=0.30, total_assets=1000.0)
    0.07
    """
    e, t, a = prepare(ebit, tax_rate, total_assets)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        income = e * (1.0 - t)
    return _ratio(income, a, "total_assets")


def invested_capital(debt: FloatLike, equity: FloatLike, cash: FloatLike) -> Any:
    r"""Invested capital: book value of debt plus equity, net of cash.

    The denominator of the return on capital: the book value of the
    operating assets of the firm (ch. 3).

    Parameters
    ----------
    debt : float, array_like or pandas object
        Book value of interest-bearing debt (add the debt value of operating
        leases when they are capitalised, ch. 9).
    equity : float, array_like or pandas object
        Book value of equity (add the value of a research asset when R&D is
        capitalised, ch. 9).
    cash : float, array_like or pandas object
        Cash and marketable securities.

    Returns
    -------
    float, ndarray or pandas object
        :math:`BV_{debt} + BV_{equity} - \text{cash}`.

    See Also
    --------
    return_on_capital : Return on this capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Measuring earnings and profitability".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.invested_capital(300.0, 600.0, cash=100.0)
    800.0
    """
    d, e, c = prepare(debt, equity, cash)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = d + e - c
    return finalize(result)


def return_on_capital(
    ebit: FloatLike,
    tax_rate: FloatLike,
    invested_capital: FloatLike,
    *,
    aggregate: bool = False,
) -> Any:
    r"""After-tax return on invested capital (ROC or ROIC).

    The return on capital relates operating income to the capital invested
    in the firm; unlike the return on assets it can be compared with the
    cost of capital to judge the quality of the firm's investments (ch. 3).

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Earnings before interest and taxes (operating income).
    tax_rate : float, array_like or pandas object
        Tax rate on operating income. Pass ``0.0`` for the pre-tax return
        on capital.
    invested_capital : float, array_like or pandas object
        Book value of invested capital (see the function
        :func:`invested_capital`) at the beginning of the period, or the
        average of the beginning and ending values; must be positive.
        Capitalise research and development and operating leases
        consistently in operating income and capital (ch. 9).
    aggregate : bool, default False
        Pool the periods: sum the after-tax operating income and the
        capital over the last axis (the index of a Series, the columns of a
        DataFrame) before dividing. The book pools years this way to smooth
        a volatile return on capital (ch. 11).

    Returns
    -------
    float, ndarray or pandas object
        :math:`ROC = EBIT (1 - t) / (BV_{debt} + BV_{equity} - \text{cash})`.

    Raises
    ------
    ValueError
        If ``invested_capital`` is not positive and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    invested_capital : The denominator.
    after_tax_operating_margin, capital_turnover : The two factors of
        the return on capital.
    return_on_equity : Return to equity investors.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Measuring earnings and profitability", and ch. 11, "Return
       on capital".

    Examples
    --------
    Boeing in 1998 (book illustration 3.4): EBIT of $1720 million at a 35 %
    tax rate on capital of $19 807 million at the start of the year and an
    average capital of $19 548 million:

    >>> from investval import accounting
    >>> accounting.return_on_capital(1720.0, tax_rate=0.35, invested_capital=19807.0)
    0.0564
    >>> accounting.return_on_capital(1720.0, tax_rate=0.35, invested_capital=19548.0)
    0.0572

    Pooled over two years, the ratio is total income over total capital:

    >>> accounting.return_on_capital(
    ...     [100.0, 300.0], 0.0, [1000.0, 1000.0], aggregate=True
    ... )
    0.2
    """
    e, t, c = prepare(ebit, tax_rate, invested_capital)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        income = e * (1.0 - t)
        if aggregate:
            # Broadcast both terms to a common shape before summing (a scalar
            # capital counts once per period).
            income, c = income + 0.0 * c, c + 0.0 * income
            income, c = _sum_last_axis(income), _sum_last_axis(c)
    return _ratio(income, c, "invested_capital")


def return_on_equity(net_income: FloatLike, equity: FloatLike) -> Any:
    r"""Return on equity: net income over the book value of equity.

    Parameters
    ----------
    net_income : float, array_like or pandas object
        Net income, after preferred dividends when the firm has preferred
        stock.
    equity : float, array_like or pandas object
        Book value of common equity (without preferred stock) at the
        beginning of the period, or the average of the beginning and ending
        values; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`ROE = \text{net income} / BV_{equity}`.

    Raises
    ------
    ValueError
        If ``equity`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    roe_from_roc : Return on equity as a function of the return on capital
        and leverage.
    decompose_roe : The full decomposition from statement items.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Measuring earnings and profitability".

    Examples
    --------
    Home Depot in 1998 (book illustration 3.5): net income of $1614 million
    on beginning equity of $7214 million and average equity of $7977
    million:

    >>> from investval import accounting
    >>> accounting.return_on_equity(1614.0, 7214.0)
    0.2237
    >>> accounting.return_on_equity(1614.0, 7977.0)
    0.2023
    """
    ni, e = prepare(net_income, equity)
    return _ratio(ni, e, "equity")


def after_tax_operating_margin(
    ebit: FloatLike, tax_rate: FloatLike, revenue: FloatLike
) -> Any:
    r"""After-tax operating margin: after-tax operating income over sales.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Earnings before interest and taxes.
    tax_rate : float, array_like or pandas object
        Tax rate on operating income.
    revenue : float, array_like or pandas object
        Sales; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`EBIT (1 - t) / \text{sales}`.

    Raises
    ------
    ValueError
        If ``revenue`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    capital_turnover : The other factor of the return on capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Decomposing return on capital".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.after_tax_operating_margin(100.0, tax_rate=0.30, revenue=1000.0)
    0.07
    """
    e, t, s = prepare(ebit, tax_rate, revenue)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        income = e * (1.0 - t)
    return _ratio(income, s, "revenue")


def capital_turnover(revenue: FloatLike, invested_capital: FloatLike) -> Any:
    r"""Capital turnover: sales per unit of invested capital.

    Parameters
    ----------
    revenue : float, array_like or pandas object
        Sales.
    invested_capital : float, array_like or pandas object
        Book value of invested capital; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{sales} / BV_{capital}`.

    Raises
    ------
    ValueError
        If ``invested_capital`` is not positive and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    after_tax_operating_margin : The other factor of the return on capital.

    Notes
    -----
    A firm can raise its return on capital through a higher margin or a
    higher turnover (ch. 3):

    .. math::

        ROC = \frac{EBIT (1 - t)}{\text{sales}}
              \times \frac{\text{sales}}{BV_{capital}}.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Decomposing return on capital".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.capital_turnover(1000.0, 800.0)
    1.25
    """
    s, c = prepare(revenue, invested_capital)
    return _ratio(s, c, "invested_capital")


def roe_from_roc(
    roc: FloatLike,
    debt_to_equity: FloatLike,
    interest_rate: FloatLike,
    tax_rate: FloatLike,
) -> Any:
    r"""Return on equity from the return on capital and financial leverage.

    Borrowing raises the return on equity when the return on capital exceeds
    the after-tax interest rate on debt, and lowers it otherwise (ch. 3).

    Parameters
    ----------
    roc : float, array_like or pandas object
        After-tax return on capital.
    debt_to_equity : float, array_like or pandas object
        Book value of debt over book value of equity.
    interest_rate : float, array_like or pandas object
        Book interest rate: interest expense over the book value of debt,
        before taxes.
    tax_rate : float, array_like or pandas object
        Tax rate on ordinary income.

    Returns
    -------
    float, ndarray or pandas object
        :math:`ROE = ROC + \frac{D}{E} [ROC - i (1 - t)]`.

    See Also
    --------
    decompose_roe : All the pieces from statement items.
    return_on_equity : Net income over book equity.

    Notes
    -----
    The identity is exact when the return on capital is measured on debt
    plus equity, :math:`ROC = [NI + \text{interest} (1 - t)] / (D + E)`,
    and net income is :math:`(EBIT - \text{interest})(1 - t)` (book
    footnote, ch. 3). Reported net income also reflects the effective tax
    rate and non-operating income, so the book's decomposition, which
    applies one 35 % rate to the return on capital and to the interest
    rate, differs from net income over book equity (illustration 3.5).
    Netting cash out of capital, as :func:`return_on_capital` does, also
    breaks the identity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Determinants of return on equity".

    Examples
    --------
    Boeing in 1998 (book illustration 3.5): a return on capital of 5.82 %, a
    book debt-to-equity ratio of 35.18 % and an after-tax book interest rate
    of 4.22 % at a 35 % tax rate:

    >>> from investval import accounting
    >>> round(accounting.roe_from_roc(0.0582, 0.3518, 0.0422 / 0.65, 0.35), 4)
    0.0638
    """
    r, de, i, t = prepare(roc, debt_to_equity, interest_rate, tax_rate)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = r + de * (r - i * (1.0 - t))
    return finalize(result)


@dataclass(frozen=True, repr=False)
class ROEDecompositionResult(Result):
    r"""Return on equity split into operating and financing components.

    All fields share the broadcast shape of the inputs: floats for scalar
    inputs, arrays, or pandas objects with the labels of a pandas input.

    Attributes
    ----------
    after_tax_operating_margin : float, ndarray or pandas.Series
        :math:`EBIT (1 - t) / \text{sales}`.
    capital_turnover : float, ndarray or pandas.Series
        Sales over invested capital (debt plus equity minus cash).
    roc : float, ndarray or pandas.Series
        After-tax return on capital, the product of the margin and the
        turnover.
    debt_to_equity : float, ndarray or pandas.Series
        Book debt over book equity.
    after_tax_interest_rate : float, ndarray or pandas.Series
        Interest expense over book debt, times :math:`1 - t` (``nan`` for a
        firm without debt).
    leverage_effect : float, ndarray or pandas.Series
        :math:`D/E [ROC - i (1 - t)]`, the part of the return on equity due
        to financial leverage.
    roe : float, ndarray or pandas.Series
        Return on equity, ``roc + leverage_effect``.
    """

    after_tax_operating_margin: Any
    capital_turnover: Any
    roc: Any
    debt_to_equity: Any
    after_tax_interest_rate: Any
    leverage_effect: Any
    roe: Any


def decompose_roe(
    ebit: FloatLike,
    tax_rate: FloatLike,
    revenue: FloatLike,
    debt: FloatLike,
    equity: FloatLike,
    interest_expense: FloatLike,
    *,
    cash: FloatLike = 0.0,
) -> ROEDecompositionResult:
    r"""Decompose the return on equity, DuPont style.

    Chains the two decompositions of ch. 3: the return on capital as the
    product of the after-tax operating margin and the capital turnover, and
    the return on equity as the return on capital plus the effect of
    financial leverage.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Earnings before interest and taxes.
    tax_rate : float, array_like or pandas object
        Tax rate on ordinary income.
    revenue : float, array_like or pandas object
        Sales; must be positive.
    debt : float, array_like or pandas object
        Book value of interest-bearing debt.
    equity : float, array_like or pandas object
        Book value of equity; must be positive.
    interest_expense : float, array_like or pandas object
        Interest expense on the debt.
    cash : float, array_like or pandas object, default 0.0
        Cash netted from invested capital. With the default the return on
        equity equals :math:`(EBIT - \text{interest})(1 - t) / E` exactly;
        netting cash breaks that identity.

    Returns
    -------
    ROEDecompositionResult
        Margin, turnover, return on capital, leverage, after-tax interest
        rate, leverage effect and return on equity.

    Raises
    ------
    ValueError
        If ``equity``, ``revenue`` or ``debt + equity - cash`` is not
        positive and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    roe_from_roc : The leverage formula alone.
    return_on_capital, return_on_equity : The two returns.

    Notes
    -----
    .. math::

        ROE = \underbrace{\frac{EBIT (1 - t)}{\text{sales}}
              \times \frac{\text{sales}}{D + E - \text{cash}}}_{ROC}
              + \frac{D}{E} \left[ROC - \frac{\text{interest}}{D} (1 - t)\right].

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Decomposing return on capital" and "Determinants of return
       on equity".

    Examples
    --------
    >>> from investval import accounting
    >>> res = accounting.decompose_roe(
    ...     200.0,
    ...     tax_rate=0.25,
    ...     revenue=1000.0,
    ...     debt=400.0,
    ...     equity=600.0,
    ...     interest_expense=24.0,
    ... )
    >>> res.roc, round(res.leverage_effect, 4), round(res.roe, 4)
    (0.15, 0.07, 0.22)
    """
    inputs = _align(
        *prepare(ebit, tax_rate, revenue, debt, equity, interest_expense, cash)
    )
    e, t, s, d, eq, i, c = inputs
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        capital = d + eq - c
    mask = combine_masks(
        _positive(eq, "equity"),
        _positive(s, "revenue"),
        _positive(capital, "debt + equity - cash"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        after_tax_income = e * (1.0 - t)
        fields = {
            "after_tax_operating_margin": after_tax_income / s,
            "capital_turnover": s / capital,
            "roc": after_tax_income / capital,
            "debt_to_equity": d / eq,
            "after_tax_interest_rate": i * (1.0 - t) / d,
        }
        fields["leverage_effect"] = (d * fields["roc"] - i * (1.0 - t)) / eq
        fields["roe"] = fields["roc"] + fields["leverage_effect"]
    shape = np.broadcast_shapes(*(np.shape(x) for x in inputs))
    invalid = np.zeros(shape, dtype=bool)
    if mask is not None:
        invalid = invalid | np.broadcast_to(np.asarray(mask, dtype=bool), shape)
    no_debt = np.broadcast_to(np.asarray(d, dtype=np.float64) == 0.0, shape)
    values = {}
    for name, value in fields.items():
        arr = np.array(np.broadcast_to(np.asarray(value, dtype=np.float64), shape))
        arr[invalid | (no_debt if name == "after_tax_interest_rate" else False)] = (
            np.nan
        )
        values[name] = _labelled(arr, inputs)
    return ROEDecompositionResult(**values)


# ---------------------------------------------------------------------------
# Liquidity and turnover
# ---------------------------------------------------------------------------
def net_working_capital(
    current_assets: FloatLike, current_liabilities: FloatLike
) -> Any:
    r"""Net working capital: current assets minus current liabilities.

    Parameters
    ----------
    current_assets : float, array_like or pandas object
        Current assets, cash included.
    current_liabilities : float, array_like or pandas object
        Current liabilities, short-term debt included.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{current assets} - \text{current liabilities}`.

    See Also
    --------
    investval.cashflows.non_cash_working_capital : The measure used in
        valuation, without cash and debt.
    current_ratio : The same two items as a ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Short-term liquidity risk".

    Examples
    --------
    Marks and Spencer in 1999 (book illustration 10.7):

    >>> from investval import accounting
    >>> accounting.net_working_capital(3252.0, 2031.0)
    1221.0
    """
    ca, cl = prepare(current_assets, current_liabilities)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = ca - cl
    return finalize(result)


def current_ratio(current_assets: FloatLike, current_liabilities: FloatLike) -> Any:
    r"""Current ratio: current assets over current liabilities.

    A ratio below one means that the obligations due within a year exceed
    the assets expected to turn into cash within a year. Traditional
    analysis asks for 2 or more, but a very high ratio can also signal
    inventory the firm cannot sell (ch. 3).

    Parameters
    ----------
    current_assets : float, array_like or pandas object
        Current assets: cash, inventory and receivables.
    current_liabilities : float, array_like or pandas object
        Obligations due in the next period; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{current assets} / \text{current liabilities}`.

    Raises
    ------
    ValueError
        If ``current_liabilities`` is not positive and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    quick_ratio : Only the assets that turn into cash quickly.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Short-term liquidity risk".

    Examples
    --------
    >>> from investval import accounting
    >>> round(accounting.current_ratio(6380.0, 8640.0), 4)
    0.7384
    """
    ca, cl = prepare(current_assets, current_liabilities)
    return _ratio(ca, cl, "current_liabilities")


def quick_ratio(quick_assets: FloatLike, current_liabilities: FloatLike) -> Any:
    r"""Quick (acid test) ratio: liquid current assets over current liabilities.

    Parameters
    ----------
    quick_assets : float, array_like or pandas object
        Cash and marketable securities, plus any other current asset that
        can be turned into cash quickly (receivables, for some firms).
    current_liabilities : float, array_like or pandas object
        Obligations due in the next period; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(\text{cash} + \text{marketable securities}) /
        \text{current liabilities}`.

    Raises
    ------
    ValueError
        If ``current_liabilities`` is not positive and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    current_ratio : All current assets.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Short-term liquidity risk".

    Examples
    --------
    >>> from investval import accounting
    >>> round(accounting.quick_ratio(1648.0 + 1049.0, 8640.0), 4)
    0.3122
    """
    qa, cl = prepare(quick_assets, current_liabilities)
    return _ratio(qa, cl, "current_liabilities")


def receivables_turnover(revenue: FloatLike, receivables: FloatLike) -> Any:
    r"""Accounts receivable turnover: sales over average receivables.

    Parameters
    ----------
    revenue : float, array_like or pandas object
        Sales of the period.
    receivables : float, array_like or pandas object
        Average accounts receivable over the period; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{sales} / \text{average receivables}`.

    Raises
    ------
    ValueError
        If ``receivables`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    turnover_days : Days of sales outstanding from the turnover.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Turnover ratios".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.receivables_turnover(1000.0, 125.0)
    8.0
    """
    s, r = prepare(revenue, receivables)
    return _ratio(s, r, "receivables")


def inventory_turnover(cost_of_goods_sold: FloatLike, inventory: FloatLike) -> Any:
    r"""Inventory turnover: cost of goods sold over average inventory.

    Parameters
    ----------
    cost_of_goods_sold : float, array_like or pandas object
        Cost of goods sold in the period.
    inventory : float, array_like or pandas object
        Average inventory over the period; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{COGS} / \text{average inventory}`.

    Raises
    ------
    ValueError
        If ``inventory`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    turnover_days : Days of inventory from the turnover.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Turnover ratios".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.inventory_turnover(600.0, 150.0)
    4.0
    """
    cogs, inv = prepare(cost_of_goods_sold, inventory)
    return _ratio(cogs, inv, "inventory")


def payables_turnover(purchases: FloatLike, payables: FloatLike) -> Any:
    r"""Accounts payable turnover: purchases over average payables.

    Parameters
    ----------
    purchases : float, array_like or pandas object
        Purchases of the period.
    payables : float, array_like or pandas object
        Average accounts payable over the period; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{purchases} / \text{average payables}`.

    Raises
    ------
    ValueError
        If ``payables`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    turnover_days : Days of payables from the turnover.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Turnover ratios".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.payables_turnover(650.0, 100.0)
    6.5
    """
    p, ap = prepare(purchases, payables)
    return _ratio(p, ap, "payables")


def turnover_days(turnover: FloatLike, *, days_in_year: float = 365.0) -> Any:
    r"""Days outstanding implied by a turnover ratio.

    Turns the receivables, inventory or payables turnover into the number
    of days the item is held: days receivable, days inventory, days payable.

    Parameters
    ----------
    turnover : float, array_like or pandas object
        A turnover ratio per year; must be positive.
    days_in_year : float, default 365.0
        Days in the year; the book uses 365.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{days in year} / \text{turnover}`.

    Raises
    ------
    ValueError
        If ``days_in_year`` is not positive, or if ``turnover`` is not
        positive and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    required_financing_period : Combines the three day counts.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Turnover ratios".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.turnover_days(8.0)
    45.625
    """
    if np.ndim(days_in_year) != 0 or not float(days_in_year) > 0.0:
        raise ValueError(
            f"days_in_year must be a positive number; got {days_in_year!r}"
        )
    (x,) = prepare(turnover)
    return _ratio(float(days_in_year), x, "turnover")


def required_financing_period(
    days_receivables: FloatLike, days_inventory: FloatLike, days_payables: FloatLike
) -> Any:
    r"""Required financing period (cash conversion cycle) in days.

    The time between paying suppliers and collecting from customers that
    the firm must finance; the longer it is, the higher the short-term
    liquidity risk (ch. 3).

    Parameters
    ----------
    days_receivables : float, array_like or pandas object
        Days of receivables outstanding.
    days_inventory : float, array_like or pandas object
        Days of inventory held.
    days_payables : float, array_like or pandas object
        Days of payables outstanding.

    Returns
    -------
    float, ndarray or pandas object
        Days receivable + days inventory - days payable.

    See Also
    --------
    turnover_days : Day counts from turnover ratios.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Turnover ratios".

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.required_financing_period(45.0, 90.0, 30.0)
    105.0
    """
    r, i, p = prepare(days_receivables, days_inventory, days_payables)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = r + i - p
    return finalize(result)


# ---------------------------------------------------------------------------
# Coverage and leverage
# ---------------------------------------------------------------------------
# The interest coverage ratio and the fixed charges coverage ratio of ch. 3,
# (EBIT + lease) / (interest + lease), are
# investval.cost_of_capital.interest_coverage_ratio (with lease_expense).


def cash_fixed_charge_coverage_ratio(
    ebitda: FloatLike, cash_fixed_charges: FloatLike
) -> Any:
    r"""Cash fixed charges coverage ratio: EBITDA over cash fixed charges.

    Parameters
    ----------
    ebitda : float, array_like or pandas object
        Earnings before interest, taxes, depreciation and amortization.
    cash_fixed_charges : float, array_like or pandas object
        Fixed charges paid in cash: interest, lease payments.

    Returns
    -------
    float, ndarray or pandas object
        :math:`EBITDA / \text{cash fixed charges}`; infinite when there are
        no fixed charges.

    See Also
    --------
    investval.cost_of_capital.interest_coverage_ratio : The earnings
        version; with ``lease_expense`` it is the fixed charges coverage
        ratio, :math:`(EBIT + \text{lease}) / (\text{interest} +
        \text{lease})`.

    Notes
    -----
    The book's formula and illustration 3.6 use EBITDA as reported, without
    adding back the lease expense.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Long-term solvency and default risk".

    Examples
    --------
    Home Depot in 1998 (book illustration 3.6):

    >>> from investval import accounting
    >>> round(accounting.cash_fixed_charge_coverage_ratio(3034.0, 327.0), 2)
    9.28
    """
    e, c = prepare(ebitda, cash_fixed_charges)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = e / c
    return finalize(result)


def cash_flow_to_capex_ratio(operating_cash_flow: FloatLike, capex: FloatLike) -> Any:
    r"""Operating cash flow over capital expenditures.

    Coverage ratios ignore capital expenditures, which a growing firm can
    defer only in the short term; this ratio measures how much of them the
    operations pay for (ch. 3).

    Parameters
    ----------
    operating_cash_flow : float, array_like or pandas object
        Cash flow from operations before interest payments, after taxes and
        the investment in working capital. The book suggests
        :math:`EBIT (1 - t) - \Delta \text{working capital}`.
    capex : float, array_like or pandas object
        Capital expenditures.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{operating cash flow} / \text{capex}`; infinite without
        capital expenditures.

    See Also
    --------
    cash_fixed_charge_coverage_ratio : Coverage of fixed charges in cash.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Long-term solvency and default risk".

    Examples
    --------
    Boeing in 1998 (book illustration 3.6):

    >>> from investval import accounting
    >>> round(accounting.cash_flow_to_capex_ratio(2161.0, 1584.0), 2)
    1.36
    """
    cf, c = prepare(operating_cash_flow, capex)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = cf / c
    return finalize(result)


def debt_to_equity_from_debt_to_capital(debt_to_capital: FloatLike) -> Any:
    r"""Convert a debt-to-capital ratio into a debt-to-equity ratio.

    Parameters
    ----------
    debt_to_capital : float, array_like or pandas object
        Debt over debt plus equity; must lie in [0, 1).

    Returns
    -------
    float, ndarray or pandas object
        :math:`\frac{D/C}{1 - D/C}`.

    Raises
    ------
    ValueError
        If ``debt_to_capital`` is outside [0, 1) and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    debt_to_capital_from_debt_to_equity : The inverse conversion.
    investval.cost_of_capital.debt_to_capital_ratio : The ratio from debt
        and equity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Debt ratios".

    Examples
    --------
    >>> from investval import accounting
    >>> round(accounting.debt_to_equity_from_debt_to_capital(0.3), 6)
    0.428571
    """
    (dc,) = prepare(debt_to_capital)
    mask = domain_check((dc < 0.0) | (dc >= 1.0), "debt_to_capital must lie in [0, 1)")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = dc / (1.0 - dc)
    return finalize(apply_mask(result, mask))


def debt_to_capital_from_debt_to_equity(debt_to_equity: FloatLike) -> Any:
    r"""Convert a debt-to-equity ratio into a debt-to-capital ratio.

    Parameters
    ----------
    debt_to_equity : float, array_like or pandas object
        Debt over equity; must be non-negative.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\frac{D/E}{1 + D/E}`.

    Raises
    ------
    ValueError
        If ``debt_to_equity`` is negative and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    debt_to_equity_from_debt_to_capital : The inverse conversion.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Debt ratios".

    Examples
    --------
    >>> from investval import accounting
    >>> round(accounting.debt_to_capital_from_debt_to_equity(0.5), 6)
    0.333333
    """
    (de,) = prepare(debt_to_equity)
    mask = domain_check(de < 0.0, "debt_to_equity must be non-negative")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = de / (1.0 + de)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Equity, inventory and other accounting conventions
# ---------------------------------------------------------------------------
def ending_book_equity(
    book_equity: FloatLike,
    net_income: FloatLike,
    dividends: FloatLike,
    *,
    stock_buybacks: FloatLike = 0.0,
    stock_issued: FloatLike = 0.0,
) -> Any:
    r"""Book value of equity at the end of a period.

    Accounting measures equity at original cost: the proceeds of stock
    issues, increased by earnings (or reduced by losses) and reduced by
    dividends; buybacks at the market price reduce it, which can leave a
    firm with negative book equity (ch. 3).

    Parameters
    ----------
    book_equity : float, array_like or pandas object
        Book value of equity at the beginning of the period.
    net_income : float, array_like or pandas object
        Net income of the period (negative for a loss).
    dividends : float, array_like or pandas object
        Dividends paid in the period.
    stock_buybacks : float, array_like or pandas object, default 0.0
        Amount spent on buying back stock.
    stock_issued : float, array_like or pandas object, default 0.0
        Proceeds from new stock issues.

    Returns
    -------
    float, ndarray or pandas object
        Beginning equity + net income - dividends - buybacks + new issues.

    See Also
    --------
    return_on_equity : Uses beginning or average book equity.

    Notes
    -----
    Unrealized gains and losses on securities available for sale also
    change book equity without passing through net income; add them to
    ``net_income`` if needed.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Measuring financing mix".

    Examples
    --------
    SeaSaw Toys (book, ch. 3 review question 10): equity of $1500 million,
    net income $150 million, dividends $50 million and 10 million shares
    bought back at $40:

    >>> from investval import accounting
    >>> accounting.ending_book_equity(1500.0, 150.0, 50.0, stock_buybacks=400.0)
    1200.0
    """
    e, ni, d, b, s = prepare(
        book_equity, net_income, dividends, stock_buybacks, stock_issued
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = e + ni - d - b + s
    return finalize(result)


def fifo_inventory(lifo_inventory: FloatLike, lifo_reserve: FloatLike) -> Any:
    r"""Inventory restated from LIFO to FIFO with the LIFO reserve.

    Firms on LIFO disclose the difference between FIFO and LIFO inventory,
    the LIFO reserve, which puts them on the same footing as FIFO firms
    (ch. 3).

    Parameters
    ----------
    lifo_inventory : float, array_like or pandas object
        Inventory valued at LIFO.
    lifo_reserve : float, array_like or pandas object
        LIFO reserve at the same date.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{inventory}_{FIFO} = \text{inventory}_{LIFO} +
        \text{LIFO reserve}`.

    See Also
    --------
    fifo_cost_of_goods_sold : The matching restatement of earnings.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Asset measurement and valuation" (inventory).

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.fifo_inventory(100.0, 20.0)
    120.0
    """
    inv, r = prepare(lifo_inventory, lifo_reserve)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = inv + r
    return finalize(result)


def fifo_cost_of_goods_sold(
    lifo_cost_of_goods_sold: FloatLike,
    beginning_lifo_reserve: FloatLike,
    ending_lifo_reserve: FloatLike,
) -> Any:
    r"""Cost of goods sold restated from LIFO to FIFO.

    Parameters
    ----------
    lifo_cost_of_goods_sold : float, array_like or pandas object
        Cost of goods sold under LIFO.
    beginning_lifo_reserve : float, array_like or pandas object
        LIFO reserve at the beginning of the period.
    ending_lifo_reserve : float, array_like or pandas object
        LIFO reserve at the end of the period.

    Returns
    -------
    float, ndarray or pandas object
        :math:`COGS_{FIFO} = COGS_{LIFO} - (\text{reserve}_{end} -
        \text{reserve}_{begin})`; pre-tax FIFO earnings exceed LIFO earnings
        by the increase in the reserve.

    See Also
    --------
    fifo_inventory : The balance sheet restatement.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Asset measurement and valuation" (inventory).

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.fifo_cost_of_goods_sold(500.0, 15.0, 20.0)
    495.0
    """
    c, r0, r1 = prepare(
        lifo_cost_of_goods_sold, beginning_lifo_reserve, ending_lifo_reserve
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = c - (r1 - r0)
    return finalize(result)


def is_capital_lease(
    lease_term: FloatLike,
    asset_life: FloatLike,
    present_value_of_payments: FloatLike,
    fair_value: FloatLike,
    *,
    transfers_ownership: Any = False,
    bargain_purchase_option: Any = False,
    term_threshold: float = 0.75,
    value_threshold: float = 0.90,
) -> Any:
    r"""Classify a lease as a capital lease under the FASB criteria.

    A lease is a capital (finance) lease, carried on the balance sheet as an
    asset and a liability, if it meets any one of four conditions; otherwise
    it is an operating lease whose payments are operating expenses (ch. 3).

    Parameters
    ----------
    lease_term : float, array_like or pandas object
        Length of the lease, in years.
    asset_life : float, array_like or pandas object
        Economic life of the leased asset, in years; must be positive.
    present_value_of_payments : float, array_like or pandas object
        Present value of the lease payments at the appropriate discount
        rate.
    fair_value : float, array_like or pandas object
        Fair market value of the asset; must be positive.
    transfers_ownership : bool, array_like of bool or pandas.Series, default False
        Ownership passes to the lessee at the end of the lease.
    bargain_purchase_option : bool, array_like of bool or pandas.Series, default False
        The lessee may buy the asset at a bargain price at the end of the
        lease.
    term_threshold : float, default 0.75
        Share of the asset's life above which the lease is a capital lease
        (FASB rule as given in ch. 3, p. 71 of the Russian edition).
    value_threshold : float, default 0.90
        Share of the fair value above which the present value of the
        payments makes the lease a capital lease (same source).

    Returns
    -------
    bool, ndarray or pandas.Series
        True for a capital lease. Missing (``nan``) inputs, and invalid ones
        under the ``"warn"`` and ``"nan"`` policies, give ``None`` in an
        object array or Series.

    Raises
    ------
    ValueError
        If ``asset_life`` or ``fair_value`` is not positive and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    capitalize_operating_leases : Treat operating leases as debt anyway.

    Notes
    -----
    These are the US GAAP criteria the book describes (SFAS 13). Since 2019
    ASC 842 and IFRS 16 put most operating leases on the balance sheet too,
    which is what ch. 9 recommends for valuation in any case.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Measuring financing mix" (leases).

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.is_capital_lease(
    ...     8.0, asset_life=10.0, present_value_of_payments=50.0, fair_value=100.0
    ... )
    True
    >>> accounting.is_capital_lease([5.0, 9.0], 10.0, 10.0, 100.0)
    array([False,  True])
    """
    inputs = _align(
        *prepare(lease_term, asset_life, present_value_of_payments, fair_value),
        transfers_ownership,
        bargain_purchase_option,
    )
    mask = combine_masks(
        _positive(inputs[1], "asset_life"), _positive(inputs[3], "fair_value")
    )
    numbers_ = [np.asarray(x, dtype=np.float64) for x in inputs[:4]]
    flags = [_as_flags(x) for x in inputs[4:]]
    t_arr, l_arr, p_arr, f_arr, own, bargain = np.broadcast_arrays(*numbers_, *flags)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        capital = (
            (t_arr > term_threshold * l_arr)
            | (p_arr > value_threshold * f_arr)
            | own
            | bargain
        )
    undefined = np.isnan(t_arr) | np.isnan(l_arr) | np.isnan(p_arr) | np.isnan(f_arr)
    if mask is not None:
        undefined = undefined | np.broadcast_to(
            np.asarray(mask, dtype=bool), capital.shape
        )
    result: np.ndarray = capital
    if undefined.any():
        result = np.array(capital, dtype=object)
        result[np.broadcast_to(undefined, result.shape)] = None
    return _labelled(result, inputs)


def _as_flags(x: Any) -> np.ndarray:
    """Boolean array from flags, with missing values (after alignment) False."""
    arr = np.asarray(x, dtype=object)
    return np.where(pd.isna(arr), False, arr).astype(bool)


def _labelled(result: np.ndarray, inputs: tuple[Any, ...]) -> Any:
    """Re-attach the labels of the first pandas input of matching shape."""
    for x in inputs:
        if isinstance(x, pd.Series) and result.shape == x.shape:
            return pd.Series(result, index=x.index, name=x.name, dtype=result.dtype)
        if isinstance(x, pd.DataFrame) and result.shape == x.shape:
            return pd.DataFrame(
                result, index=x.index, columns=x.columns, dtype=result.dtype
            )
    return result.item() if result.ndim == 0 else result


_CROSS_HOLDING_LABELS = ("minority passive", "minority active", "majority active")


def cross_holding_category(
    ownership: FloatLike,
    *,
    active_threshold: float = 0.20,
    majority_threshold: float = 0.50,
) -> Any:
    r"""Accounting category of a holding in another firm.

    The share owned decides how the holding is accounted for (ch. 3) and so
    how its income shows up in the statements (ch. 9):

    * below 20 %, a *minority passive* investment: carried at cost or market
      value, only dividends reach the income statement;
    * from 20 % to 50 %, a *minority active* investment: equity method, the
      proportional share of net income adjusts net income;
    * above 50 %, a *majority active* investment: the statements are
      consolidated and the outside share shows up as minority interest.

    Parameters
    ----------
    ownership : float, array_like or pandas object
        Share of the other firm owned, as a decimal in [0, 1].
    active_threshold : float, default 0.20
        Lowest share of a minority active investment (ch. 3, p. 63 of the
        Russian edition; US GAAP).
    majority_threshold : float, default 0.50
        Share above which the holding is consolidated (same source).

    Returns
    -------
    str, ndarray or pandas object
        ``"minority passive"``, ``"minority active"`` or
        ``"majority active"`` (object dtype); missing or invalid shares give
        ``None``.

    Raises
    ------
    TypeError
        If ``ownership`` is not numeric.
    ValueError
        If a share lies outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 3, "Asset measurement and valuation" (financial investments and
       marketable securities).

    Examples
    --------
    >>> from investval import accounting
    >>> accounting.cross_holding_category(0.60)
    'majority active'
    >>> accounting.cross_holding_category([0.10, 0.35])
    array(['minority passive', 'minority active'], dtype=object)
    """
    try:
        share = np.asarray(ownership, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("ownership must be numeric") from exc
    mask = domain_check((share < 0.0) | (share > 1.0), "ownership must lie in [0, 1]")
    passive, active, majority = _CROSS_HOLDING_LABELS
    labels = np.where(
        share > majority_threshold,
        majority,
        np.where(share >= active_threshold, active, passive),
    ).astype(object)
    missing = np.isnan(share)
    if mask is not None:
        missing = missing | np.asarray(mask, dtype=bool)
    labels = np.array(labels, dtype=object)
    labels[np.broadcast_to(missing, labels.shape)] = None
    return _labelled(labels, (ownership,))


# ---------------------------------------------------------------------------
# Adjusting earnings (ch. 9)
# ---------------------------------------------------------------------------
def trailing_twelve_months(
    annual: FloatLike,
    prior_year_to_date: FloatLike,
    current_year_to_date: FloatLike,
) -> Any:
    r"""Trailing twelve-month value of an income statement item.

    The last annual report can be months old; adding the latest
    year-to-date figures of the quarterly reports and removing those of the
    same period a year earlier updates revenue, earnings or R&D to the most
    recent twelve months (ch. 9).

    Parameters
    ----------
    annual : float, array_like or pandas object
        Value in the last annual report (10-K).
    prior_year_to_date : float, array_like or pandas object
        Year-to-date value for the same months of the previous fiscal year.
    current_year_to_date : float, array_like or pandas object
        Year-to-date value in the latest quarterly report (10-Q).

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{annual} - \text{prior year to date} +
        \text{current year to date}`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 9, "The importance of updating earnings".

    Examples
    --------
    Apple in April 2011 (book illustration 9.1): revenue of $65 225 million
    in the September 2010 annual report, $29 182 million in the six months
    to March 2010 and $51 408 million in the six months to March 2011:

    >>> from investval import accounting
    >>> accounting.trailing_twelve_months(65225.0, 29182.0, 51408.0)
    87451.0
    """
    a, p, c = prepare(annual, prior_year_to_date, current_year_to_date)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = a - p + c
    return finalize(result)


@dataclass(frozen=True, repr=False)
class CapitalizedExpenseResult(Result):
    r"""Outcome of capitalizing an operating expense.

    Attributes
    ----------
    asset_value : float
        Unamortized value at the end of the current year of the asset the
        expenses created (the research asset for R&D), to be added to the
        book values of equity and capital.
    prior_asset_value : float
        Value of the same asset a year earlier, for returns measured on
        beginning-of-year book values.
    current_expense : float
        Expense of the current year, reclassified as a capital expenditure.
    amortization : float
        Amortization of the asset in the current year.
    adjustment : float
        ``current_expense - amortization``, added to operating income and
        to net income.
    adjusted_ebit : float or None
        Operating income after the reclassification, if ``ebit`` was given.
    adjusted_net_income : float or None
        Net income after the reclassification, if ``net_income`` was given.
    schedule : pandas.DataFrame
        One row per year, oldest first, with the columns ``expense``,
        ``unamortized_fraction``, ``unamortized_value`` and
        ``amortization`` (this year's amortization of that year's expense).
    """

    asset_value: float
    prior_asset_value: float
    current_expense: float
    amortization: float
    adjustment: float
    adjusted_ebit: Any
    adjusted_net_income: Any
    schedule: pd.DataFrame


def capitalize_expenses(
    expenses: Any,
    amortizable_life: int,
    *,
    ebit: FloatLike | None = None,
    net_income: FloatLike | None = None,
) -> CapitalizedExpenseResult:
    r"""Reclassify an operating expense as a capital expenditure.

    Accounting expenses some outlays whose benefits last for years: R&D,
    and for some firms advertising, or recruiting and training. Treating
    them as capital expenditures creates an asset, amortized straight-line
    over its life, and changes operating income, net income and the book
    value of capital (ch. 9).

    Parameters
    ----------
    expenses : array_like or pandas.Series of shape (n,)
        Expense of each year, **oldest first**, the current year last. At
        least ``amortizable_life + 1`` values are needed (the current year
        and ``amortizable_life`` prior years); older values are ignored. A
        Series keeps its index (for example years) in the schedule.
    amortizable_life : int
        Years over which the expense creates benefits: long for
        pharmaceutical R&D, short for software, the average customer or
        employee tenure for advertising or training costs.
    ebit : float, optional
        Reported operating income of the current year, after the expense.
    net_income : float, optional
        Reported net income of the current year.

    Returns
    -------
    CapitalizedExpenseResult
        Asset value, amortization, adjusted earnings and the schedule.

    Raises
    ------
    TypeError
        If ``amortizable_life`` is not an integer.
    ValueError
        If ``amortizable_life`` is below 1, ``expenses`` is not
        one-dimensional or holds fewer than ``amortizable_life + 1``
        values, or (under the default ``invalid`` option) an expense is
        negative; the other policies give ``nan`` results.

    See Also
    --------
    capitalize_rd : The same procedure for R&D.
    investval.cashflows.net_capital_expenditure : Matching adjustment of
        capital expenditures.
    investval.cashflows.after_tax_operating_income : After-tax operating
        income with the tax benefit of expensing.

    Notes
    -----
    With amortizable life :math:`n` and :math:`X_t` the expense of year
    :math:`t` (:math:`t = 0` the current year),

    .. math::

        \text{asset} = \sum_{t=-(n-1)}^{0} X_t \frac{n + t}{n},
        \qquad
        \text{amortization} = \sum_{t=-n}^{-1} \frac{X_t}{n},

    and adjusted operating income and net income both add
    :math:`X_0 - \text{amortization}`. The expense is fully tax-deductible,
    so no tax adjustment is needed (the book's footnote, ch. 9).

    Capitalize only when the benefits truly last: the book argues against
    capitalizing Amazon's selling, general and administrative expenses
    because online customers are hard to keep (illustration 9.3).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 9, "Correcting earnings misclassification" (capitalizing other
       operating expenses).

    Examples
    --------
    Cyber Health Consulting (book illustration 9.4): recruiting and training
    costs over the last five years, consultants staying four years on
    average, EBIT of $51.5 million and net income of $23 million:

    >>> from investval import accounting
    >>> res = accounting.capitalize_expenses(
    ...     [8.30, 9.10, 10.40, 12.00, 14.00], 4, ebit=51.5, net_income=23.0
    ... )
    >>> round(res.asset_value, 3), round(res.amortization, 2)
    (30.475, 9.95)
    >>> round(res.adjusted_ebit, 2), round(res.adjusted_net_income, 2)
    (55.55, 27.05)
    """
    life = _check_count(amortizable_life, "amortizable_life")
    values, index = as_1d(expenses, "expenses")
    needed = life + 1
    if values.size < needed:
        raise ValueError(
            f"expenses must hold at least {needed} values (the current year and "
            f"{life} prior years); got {values.size}"
        )
    values = values[-needed:]
    index = pd.RangeIndex(-life, 1, name="year") if index is None else index[-needed:]
    invalid = domain_check(values < 0.0, "expenses must be non-negative") is not None
    # Under the "warn" and "nan" policies, invalid expenses give nan results.
    calc = np.full_like(values, np.nan) if invalid else values
    age = np.arange(life, -1, -1, dtype=np.float64)  # oldest first, current year 0
    unamortized_fraction = (life - age) / life
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        unamortized_value = calc * unamortized_fraction
        yearly_amortization = np.where(age >= 1.0, calc / life, 0.0)
        asset_value = float(unamortized_value.sum())
        prior_asset_value = float(np.sum(calc[:-1] * (life - age[:-1] + 1.0) / life))
        current_expense = float(values[-1])
        amortization = float(yearly_amortization.sum())
        adjustment = float(calc[-1]) - amortization
    schedule = pd.DataFrame(
        {
            "expense": values,
            "unamortized_fraction": unamortized_fraction,
            "unamortized_value": unamortized_value,
            "amortization": yearly_amortization,
        },
        index=index,
    )
    return CapitalizedExpenseResult(
        asset_value=asset_value,
        prior_asset_value=prior_asset_value,
        current_expense=current_expense,
        amortization=amortization,
        adjustment=adjustment,
        adjusted_ebit=_optional_sum(ebit, adjustment),
        adjusted_net_income=_optional_sum(net_income, adjustment),
        schedule=schedule,
    )


def capitalize_rd(
    rd_expenses: Any,
    amortizable_life: int,
    *,
    ebit: FloatLike | None = None,
    net_income: FloatLike | None = None,
) -> CapitalizedExpenseResult:
    r"""Capitalize research and development expenses.

    Accounting standards expense R&D, so the research asset it creates is
    missing from the balance sheet. Firms with high returns and heavy R&D
    look more profitable than they are; for a firm earning well below its
    cost of capital the adjustment can raise the returns instead (ch. 9,
    footnote to illustration 9.2). Capitalizing R&D over an
    amortizable life gives the value of the research asset and adjusted
    operating income and net income (ch. 9). This is
    :func:`capitalize_expenses` applied to R&D.

    Parameters
    ----------
    rd_expenses : array_like or pandas.Series of shape (n,)
        R&D expense of each year, **oldest first**, the current year last;
        at least ``amortizable_life + 1`` values.
    amortizable_life : int
        Average time it takes research to turn into commercial products:
        about ten years for a pharmaceutical firm (drug approval is slow),
        much shorter for software.
    ebit : float, optional
        Reported operating income, after R&D.
    net_income : float, optional
        Reported net income.

    Returns
    -------
    CapitalizedExpenseResult
        ``asset_value`` is the value of the research asset; see
        :class:`CapitalizedExpenseResult`.

    Raises
    ------
    TypeError
        If ``amortizable_life`` is not an integer.
    ValueError
        If ``amortizable_life`` is below 1 or there are too few years of
        R&D.

    See Also
    --------
    capitalize_expenses : The general procedure and its formulas.
    investval.cashflows.expensing_tax_benefit : The tax benefit of
        expensing R&D.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 9, "Correcting earnings misclassification" (capitalizing R&D
       expenses).

    Examples
    --------
    Amgen, March 2009 (book illustration 9.2): ten years of R&D history, a
    ten-year amortizable life, 2008 operating income of $5594 million and
    net income of $4196 million:

    >>> from investval import accounting
    >>> rd = [
    ...     663.0,
    ...     823.0,
    ...     845.0,
    ...     864.0,
    ...     1117.0,
    ...     1655.0,
    ...     2028.0,
    ...     2314.0,
    ...     3366.0,
    ...     3266.0,
    ...     3030.0,
    ... ]
    >>> res = accounting.capitalize_rd(rd, 10, ebit=5594.0, net_income=4196.0)
    >>> round(res.asset_value, 2), round(res.amortization, 2)
    (13283.6, 1694.1)
    >>> round(res.adjusted_ebit, 1), round(res.adjusted_net_income, 1)
    (6929.9, 5531.9)

    The research asset at the end of 2007 raises the book value of equity
    that the return on equity is measured on:

    >>> round(res.prior_asset_value, 1)
    11947.7
    >>> round(
    ...     accounting.return_on_equity(
    ...         res.adjusted_net_income, 17869.0 + res.prior_asset_value
    ...     ),
    ...     4,
    ... )
    0.1855
    """
    return capitalize_expenses(
        rd_expenses, amortizable_life, ebit=ebit, net_income=net_income
    )


@dataclass(frozen=True, repr=False)
class OperatingLeaseResult(Result):
    r"""Outcome of converting operating lease commitments into debt.

    Attributes
    ----------
    debt_value : float
        Present value of the lease commitments at the pre-tax cost of debt,
        to be added to the firm's debt.
    thereafter_years : int
        Years over which the lump-sum commitment beyond the disclosed years
        is spread (0 without a lump sum).
    thereafter_payment : float
        Annual payment in each of those years.
    lease_life : int
        Disclosed years plus ``thereafter_years``.
    depreciation : float
        Straight-line depreciation of the leased asset, valued at
        ``debt_value``, over ``lease_life``.
    imputed_interest : float
        ``debt_value`` times the pre-tax cost of debt.
    adjusted_ebit : float, ndarray, pandas object or None
        Operating income + current lease expense - depreciation, if
        ``ebit`` and ``lease_expense`` were given (same kind as ``ebit``).
    adjusted_ebit_approximate : float, ndarray, pandas object or None
        Operating income + imputed interest, if ``ebit`` was given.
    schedule : pandas.DataFrame
        One row per year with the columns ``commitment``,
        ``discount_factor`` and ``present_value``.
    """

    debt_value: float
    thereafter_years: int
    thereafter_payment: float
    lease_life: int
    depreciation: float
    imputed_interest: float
    adjusted_ebit: Any
    adjusted_ebit_approximate: Any
    schedule: pd.DataFrame


def _lease_index(index: pd.Index | None, n: int, extra: int) -> pd.Index:
    """Schedule labels: the input labels, extended by ``extra`` years if possible."""
    default = pd.RangeIndex(1, n + extra + 1, name="year")
    if index is None:
        return default
    if extra == 0:
        return index
    if isinstance(index, pd.PeriodIndex):
        tail = pd.period_range(index[-1] + 1, periods=extra, freq=index.freq)
        return index.append(tail.rename(index.name))
    if isinstance(index, pd.DatetimeIndex):
        freq = index.freq or (pd.infer_freq(index) if len(index) >= 3 else None)
        if freq is None:
            return default
        dates = pd.date_range(index[-1], periods=extra + 1, freq=freq)[1:]
        return index.append(dates.rename(index.name))
    if (
        pd.api.types.is_integer_dtype(index)
        and index.is_monotonic_increasing
        and index.is_unique
    ):
        last = int(index[-1])
        return index.append(
            pd.Index(range(last + 1, last + 1 + extra), name=index.name)
        )
    return default


def capitalize_operating_leases(
    commitments: Any,
    cost_of_debt: float,
    *,
    thereafter: float = 0.0,
    thereafter_years: int | None = None,
    lease_expense: float | None = None,
    ebit: float | None = None,
) -> OperatingLeaseResult:
    r"""Convert operating lease commitments into debt and adjust operating income.

    Operating lease payments are financing expenses that accounting treats
    as operating expenses. Discounting the commitments at the pre-tax cost
    of debt gives their debt value; operating income then adds back the
    lease expense and subtracts the depreciation of the leased asset
    (ch. 9; ch. 8 introduces the debt value).

    Parameters
    ----------
    commitments : array_like or pandas.Series of shape (n,)
        Lease commitments for years 1, ..., n as disclosed in the notes
        (usually five years); must be non-negative. A Series keeps its
        index in the schedule; the years of the spread lump sum extend it
        when the labels are increasing integers (such as calendar years) or
        dates or periods with a frequency, and otherwise the schedule is
        indexed 1, 2, ....
    cost_of_debt : float
        Pre-tax cost of debt of the firm, the discount rate.
    thereafter : float, default 0.0
        Lump-sum commitment for all years after year n ("thereafter" in the
        10-K); must be finite and non-negative.
    thereafter_years : int, optional
        Years over which ``thereafter`` is spread as an annuity. By default
        the lump sum divided by the average annual commitment of the
        disclosed years, rounded to the nearest integer and at least 1, as
        in the book. Ignored when ``thereafter`` is zero.
    lease_expense : float, array_like or pandas object, optional
        Operating lease expense of the current year, for the full
        adjustment of operating income.
    ebit : float, array_like or pandas object, optional
        Reported operating income, after the lease expense.

    Returns
    -------
    OperatingLeaseResult
        Debt value, depreciation, adjusted operating income and the
        schedule. Missing (``nan``) commitments, lump sum or cost of debt
        give ``nan`` values.

    Raises
    ------
    TypeError
        If ``thereafter_years`` is not an integer, or ``cost_of_debt`` or
        ``thereafter`` is not a scalar.
    ValueError
        If ``commitments`` is empty or not one-dimensional,
        ``thereafter_years`` is below 1 or cannot be inferred, or (under the
        default ``invalid`` option) a commitment or ``thereafter`` is
        negative, ``thereafter`` is infinite or ``cost_of_debt`` is not
        above -1; the other policies give ``nan`` values.

    See Also
    --------
    investval.tvm.annuity_present_value : Present value of the spread lump
        sum.
    investval.cost_of_capital.debt_to_capital_ratio : Leverage including the
        lease debt.

    Notes
    -----
    With commitments :math:`L_1, \ldots, L_n`, a lump sum :math:`L^*` spread
    over :math:`k` years and pre-tax cost of debt :math:`k_d`,

    .. math::

        D_{lease} = \sum_{t=1}^{n} \frac{L_t}{(1 + k_d)^t}
                    + \frac{L^*}{k} \,
                      \frac{1 - (1 + k_d)^{-k}}{k_d} \,
                      \frac{1}{(1 + k_d)^n},

    and

    .. math::

        EBIT_{adj} = EBIT + \text{lease expense}
                     - \frac{D_{lease}}{n + k}
        \approx EBIT + D_{lease} \, k_d.

    The approximation assumes that depreciation roughly equals the
    principal part of the payments.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 9, "Correcting earnings misclassification" (converting operating
       leases into debt).

    Examples
    --------
    The Gap in 2011 (book illustration 9.5): commitments of $997 ... $483
    million for the next five years and $1483 million thereafter, a pre-tax
    cost of debt of 5.5 %, a lease expense of $1129 million and operating
    income of $1968 million:

    >>> from investval import accounting
    >>> res = accounting.capitalize_operating_leases(
    ...     [997.0, 841.0, 710.0, 602.0, 483.0],
    ...     0.055,
    ...     thereafter=1483.0,
    ...     lease_expense=1129.0,
    ...     ebit=1968.0,
    ... )
    >>> res.thereafter_years, round(res.debt_value, 2)
    (2, 4208.28)
    >>> (
    ...     round(res.depreciation),
    ...     round(res.adjusted_ebit),
    ...     round(res.adjusted_ebit_approximate),
    ... )
    (601, 2496, 2199)
    """
    flows, index = as_1d(commitments, "commitments")
    if flows.size == 0:
        raise ValueError("commitments must hold at least one year")
    for name, value in (("cost_of_debt", cost_of_debt), ("thereafter", thereafter)):
        if np.ndim(value) != 0:
            raise TypeError(f"{name} must be a scalar; got {value!r}")
    rate = float(cost_of_debt)
    lump = float(thereafter)
    mask = combine_masks(
        domain_check(rate <= -1.0, "cost_of_debt must be greater than -1 (-100 %)"),
        domain_check(np.any(flows < 0.0), "commitments must be non-negative"),
        domain_check(
            lump < 0.0 or np.isinf(lump),
            "thereafter must be a finite non-negative amount",
        ),
    )
    # Invalid inputs (under the "warn" and "nan" policies) and missing ones
    # give nan values; the schedule then has no spread years.
    undefined = (
        mask is not None
        or np.isnan(rate)
        or np.isnan(lump)
        or bool(np.isnan(flows).any())
    )
    spread = 0.0 if undefined else lump
    if spread == 0.0:
        extra = 0
    elif thereafter_years is not None:
        extra = _check_count(thereafter_years, "thereafter_years")
    else:
        average = float(flows.mean())
        if not average > 0.0:
            raise ValueError(
                "cannot infer thereafter_years: the average disclosed commitment "
                "is not positive; pass thereafter_years"
            )
        extra = max(1, int(np.floor(spread / average + 0.5)))
    payment = spread / extra if extra else 0.0
    all_flows = np.concatenate([flows, np.full(extra, payment)])
    years = np.arange(1, all_flows.size + 1, dtype=np.float64)
    safe_rate = rate if rate > -1.0 else np.nan
    factors = np.asarray(tvm.discount_factor(safe_rate, years), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        present_values = all_flows * factors
        if undefined:
            payment = float("nan")
            present_values = np.full_like(present_values, np.nan)
        debt_value = float(present_values.sum())
        lease_life = int(all_flows.size)
        depreciation = debt_value / lease_life
        imputed_interest = debt_value * rate
    schedule = pd.DataFrame(
        {
            "commitment": all_flows,
            "discount_factor": factors,
            "present_value": present_values,
        },
        index=_lease_index(index, flows.size, extra),
    )
    adjusted = (
        None
        if lease_expense is None
        else _optional_sum(ebit, lease_expense, -depreciation)
    )
    approximate = _optional_sum(ebit, imputed_interest)
    return OperatingLeaseResult(
        debt_value=debt_value,
        thereafter_years=extra,
        thereafter_payment=payment,
        lease_life=lease_life,
        depreciation=depreciation,
        imputed_interest=imputed_interest,
        adjusted_ebit=adjusted,
        adjusted_ebit_approximate=approximate,
        schedule=schedule,
    )


def normalized_earnings(
    earnings: FloatLike,
    tax_rate: FloatLike,
    *,
    one_time_charges: FloatLike = 0.0,
    volatile_charges: FloatLike = 0.0,
    normalized_charges: FloatLike = 0.0,
    equity_income: FloatLike = 0.0,
    minority_interest: FloatLike = 0.0,
) -> Any:
    r"""Earnings cleaned of one-time items, with volatile items normalized.

    Earnings used as the base of a forecast should reflect continuing
    operations (ch. 9). The book sorts extraordinary items into four kinds:

    1. one-time charges or gains: remove them (``one_time_charges``);
    2. charges recurring at regular intervals, say every three years:
       charge their annual equivalent every year (``normalized_charges`` =
       charge / interval);
    3. annual but volatile charges: replace this year's charge
       (``volatile_charges``) with its average over several years
       (``normalized_charges``);
    4. annual items that change sign, like currency gains and losses:
       ignore them, that is take this year's amount out of the base, since
       they average out to zero (pass a loss in ``one_time_charges``, a
       gain as a negative value).

    Income from minority holdings (equity income) is removed and the
    minority interest in consolidated subsidiaries added back, because those
    holdings are valued separately.

    Parameters
    ----------
    earnings : float, array_like or pandas object
        Reported earnings: net income from continuing operations, or
        operating income (with ``tax_rate=0``).
    tax_rate : float, array_like or pandas object
        Tax rate at which the charges were deductible; ``0.0`` when
        adjusting pre-tax operating income.
    one_time_charges : float, array_like or pandas object, default 0.0
        Pre-tax one-time charges included in ``earnings`` (restructuring,
        inventory write-downs); pass one-time gains as negative values.
    volatile_charges : float, array_like or pandas object, default 0.0
        Pre-tax recurring but volatile charges included in ``earnings``.
    normalized_charges : float, array_like or pandas object, default 0.0
        Normal annual level of the recurring charges, pre-tax: their
        average over several years, or the periodic charge divided by its
        interval.
    equity_income : float, array_like or pandas object, default 0.0
        Equity in the net income of unconsolidated affiliates included in
        ``earnings``.
    minority_interest : float, array_like or pandas object, default 0.0
        Minority interest in the income of consolidated subsidiaries
        deducted in arriving at ``earnings``.

    Returns
    -------
    float, ndarray or pandas object
        :math:`E + (\text{one-time} + \text{volatile} - \text{normal})(1 - t)
        - \text{equity income} + \text{minority interest}`.

    See Also
    --------
    investval.cashflows.effective_tax_rate : The tax rate the book uses.

    Notes
    -----
    Telling the four kinds apart needs the firm's history; for young firms
    it may be impossible (ch. 9). Amortization of goodwill and write-offs of
    in-process R&D are non-cash and usually not tax-deductible; measure
    earnings before them.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 9, "Accounting earnings and real profits" (adjustments to
       income).

    Examples
    --------
    Xerox in 1998 (book illustration 9.6): net income from continuing
    operations of $585 million after $1644 million of restructuring and
    inventory charges, $242 million of other expenses against a three-year
    average of $212.33 million, a tax rate of 207 / 763, equity income of
    $74 million and minority interest of $45 million:

    >>> from investval import accounting
    >>> round(
    ...     accounting.normalized_earnings(
    ...         585.0,
    ...         207.0 / 763.0,
    ...         one_time_charges=1644.0,
    ...         volatile_charges=242.0,
    ...         normalized_charges=(297.0 + 242.0 + 98.0) / 3,
    ...         equity_income=74.0,
    ...         minority_interest=45.0,
    ...     )
    ... )
    1776
    """
    e, t, o, v, n, eq, mi = prepare(
        earnings,
        tax_rate,
        one_time_charges,
        volatile_charges,
        normalized_charges,
        equity_income,
        minority_interest,
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = e + (o + v - n) * (1.0 - t) - eq + mi
    return finalize(result)
