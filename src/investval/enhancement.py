r"""Value enhancement: the DCF view, economic value added and CFROI (ch. 31-32).

A firm's value is the present value of the cash flows of its assets in place
and of its future growth, discounted at the cost of capital. An action
creates value only if it changes one of four inputs (ch. 31) [1]_:

* the cash flows from assets in place (operating efficiency, taxes,
  maintenance capital expenditure, working capital, divesting or
  liquidating assets worth more to others: :func:`restructuring_choice`,
  :func:`working_capital_effect`);
* the expected growth, the reinvestment rate times the return on capital,
  which adds value only while the return exceeds the cost of capital;
* the length of the period of high growth and excess returns;
* the cost of capital.

:func:`firm_value_from_drivers` values a firm from exactly these drivers,
and :func:`value_driver_sensitivity` and :func:`sensitivity_table` show how
much each lever moves the value.

Economic value added restates the same valuation in terms of excess returns
(ch. 32):

.. math::

    EVA = (ROC - k_c)\,C = EBIT(1 - t) - k_c\,C,

and the value of a firm is the capital invested in assets in place plus the
present value of the EVA of those assets and of future projects
(:func:`firm_value_from_eva`; :func:`eva_valuation` for a growing firm,
equal to the FCFF value). The cash flow return on investment (CFROI) is the
internal rate of return of the gross cash flows of the existing assets
(:func:`cfroi`), to be compared with the real cost of capital.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 31,
   "Value enhancement: a discounted cash flow valuation framework", and
   ch. 32, "Value enhancement: economic value added, cash flow return on
   investment, and other tools".
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from ._results import Result
from ._typing import FloatLike
from ._validation import (
    align_pandas,
    apply_elementwise,
    apply_mask,
    as_1d,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
    wrap_like,
)
from .dcf import DCFResult, discount_cash_flows
from .exceptions import ConvergenceError
from .growth import transition_path
from .tvm import annuity_present_value, cumulative_discount_factors

__all__ = [
    "CFROIValueResult",
    "EVAValuationResult",
    "EVAValueResult",
    "RestructuringResult",
    "ValueDriversResult",
    "WorkingCapitalResult",
    "cfroi",
    "cfroi_value_components",
    "economic_depreciation",
    "equity_eva",
    "eva",
    "eva_valuation",
    "firm_value_from_cfroi",
    "firm_value_from_drivers",
    "firm_value_from_eva",
    "gross_cash_flow",
    "gross_investment",
    "market_value_added",
    "restructuring_choice",
    "sensitivity_table",
    "value_driver_sensitivity",
    "working_capital_effect",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _scalar(value: Any, name: str) -> float:
    """Convert a scalar input of a model; arrays are a structural error."""
    if isinstance(value, (pd.Series, pd.DataFrame)) or np.ndim(value) != 0:
        raise TypeError(f"{name} must be a scalar in this model")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number; got {value!r}") from exc


def _count(value: Any, name: str) -> int:
    """Validate a number of years (zero allowed)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative; got {value!r}")
    return int(value)


def _per_year(value: Any, n: int, name: str) -> np.ndarray:
    """A scalar repeated ``n`` times, or a sequence of length ``n``."""
    if np.ndim(value) == 0 and not isinstance(value, (pd.Series, pd.DataFrame)):
        return np.full(n, float(value))
    arr, _ = as_1d(value, name)
    if arr.size != n:
        raise ValueError(f"{name} must be a scalar or have length {n}; got {arr.size}")
    return arr


def _value_of(outcome: Any) -> float:
    """The value of a valuation outcome: a number or a result with ``value``."""
    return float(outcome.value if hasattr(outcome, "value") else outcome)


# ---------------------------------------------------------------------------
# Economic value added (ch. 32)
# ---------------------------------------------------------------------------


def eva(roc: FloatLike, cost_of_capital: FloatLike, invested_capital: FloatLike) -> Any:
    r"""Economic value added: the dollar excess return on invested capital.

    Parameters
    ----------
    roc : float, array_like or pandas object
        After-tax return on capital invested, with operating income adjusted
        as for a DCF valuation (operating leases, R&D, one-time charges).
    cost_of_capital : float, array_like or pandas object
        Cost of capital, from market values of debt and equity.
    invested_capital : float, array_like or pandas object
        Capital invested in the assets, usually the adjusted book value.

    Returns
    -------
    float, ndarray or pandas object
        :math:`EVA = (ROC - k_c)\,C`, equal to :math:`EBIT(1 - t) - k_c C`.

    See Also
    --------
    equity_eva : The equity version for financial service firms.
    firm_value_from_eva : Firm value as capital plus the present value of EVA.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Economic value added".

    Examples
    --------
    Assets in place of $100 million earning 15 % with a 10 % cost of capital
    (book illustration 32.1):

    >>> from investval.enhancement import eva
    >>> eva(0.15, 0.10, 100.0)
    5.0
    """
    r, k, c = prepare(roc, cost_of_capital, invested_capital)
    return finalize((r - k) * c)


def equity_eva(roe: FloatLike, cost_of_equity: FloatLike, equity: FloatLike) -> Any:
    r"""Equity economic value added: the excess return earned for shareholders.

    Better suited than :func:`eva` to banks and insurance companies, whose
    debt (and therefore capital) is hard to define.

    Parameters
    ----------
    roe : float, array_like or pandas object
        Return on equity.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    equity : float, array_like or pandas object
        Equity invested in the project or firm.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(ROE - k_e)\,E`, equal to net income minus :math:`k_e E`.

    See Also
    --------
    eva : The version based on total capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Equity economic value added".

    Examples
    --------
    >>> from investval.enhancement import equity_eva
    >>> round(equity_eva(0.12, 0.10, 1000.0), 2)
    20.0
    """
    r, k, e = prepare(roe, cost_of_equity, equity)
    return finalize((r - k) * e)


def market_value_added(firm_value: FloatLike, invested_capital: FloatLike) -> Any:
    """Market value added: firm value in excess of the capital invested.

    Positive only when the firm earns, or is expected to earn, more than its
    cost of capital; it grows with the spread between the two.

    Parameters
    ----------
    firm_value : float, array_like or pandas object
        Value of the firm (market value of debt and equity, or an estimate).
    invested_capital : float, array_like or pandas object
        Capital invested in the firm.

    Returns
    -------
    float, ndarray or pandas object
        ``firm_value - invested_capital``.

    See Also
    --------
    firm_value_from_eva : Splits the value into capital and present value of EVA.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, illustration 32.1.

    Examples
    --------
    >>> from investval.enhancement import market_value_added
    >>> round(market_value_added(170.85, 100.0), 2)
    70.85
    """
    v, c = prepare(firm_value, invested_capital)
    return finalize(v - c)


@dataclass(frozen=True, repr=False)
class EVAValueResult(Result):
    """Firm value as capital invested plus the present value of EVA.

    Attributes
    ----------
    value : float
        Firm value: ``invested_capital + pv_eva_assets_in_place +
        pv_eva_future_projects``.
    invested_capital : float
        Capital invested in assets in place.
    pv_eva_assets_in_place : float
        Present value of the (perpetual, level) EVA of assets in place.
    pv_eva_future_projects : float
        Present value today of the EVA of the future investments.
    value_of_assets_in_place : float
        ``invested_capital + pv_eva_assets_in_place``; the rest of the value
        is the value of future growth.
    market_value_added : float
        ``value - invested_capital``.
    annual_eva : pandas.Series
        EVA of each year: assets in place plus the projects made so far.
    projects : pandas.DataFrame
        One row per new investment: ``investment``, ``roc``, ``eva`` (its
        annual EVA), ``pv_at_investment`` (EVA / cost of capital, valued when
        the investment is made), ``discount_factor`` and ``present_value``.
    """

    value: float
    invested_capital: float
    pv_eva_assets_in_place: float
    pv_eva_future_projects: float
    value_of_assets_in_place: float
    market_value_added: float
    annual_eva: pd.Series
    projects: pd.DataFrame


def firm_value_from_eva(
    invested_capital: float,
    roc: float,
    cost_of_capital: float,
    *,
    new_investments: Any = None,
    new_investment_roc: Any = None,
) -> EVAValueResult:
    r"""Firm value as capital invested plus the present value of EVA.

    The value of a firm is the capital invested in its assets in place, plus
    the present value of the EVA those assets earn, plus the present value
    of the EVA of future projects:

    .. math::

        V = C_{aip} + \sum_{t=1}^{\infty} \frac{EVA_{t,aip}}{(1 + k_c)^t}
        + \sum_{t=1}^{\infty} \frac{EVA_{t,\text{future}}}{(1 + k_c)^t}.

    As in the book's illustration, assets and projects have infinite lives
    and earn a constant return, so each EVA stream is a level perpetuity. A
    new investment listed for year *t* is made at the start of that year;
    its EVA perpetuity, :math:`(ROC_t - k_c) I_t / k_c`, is valued at that
    date and discounted :math:`t - 1` years. Investments that earn the cost
    of capital add nothing, however fast they make earnings grow.

    Parameters
    ----------
    invested_capital : float
        Capital invested in assets in place.
    roc : float
        Return on capital of the assets in place.
    cost_of_capital : float
        Cost of capital; must be positive.
    new_investments : array_like or pandas.Series, optional
        Investment at the start of each future year 1, 2, ...; a Series index
        labels the projects.
    new_investment_roc : float or array_like, optional
        Return on capital of each new investment; required with
        ``new_investments``.

    Returns
    -------
    EVAValueResult
        Value, its components, the annual EVA and the project table.

    Raises
    ------
    ValueError
        If ``new_investment_roc`` is missing or has the wrong length, or
        (``invalid`` option ``"raise"``) the cost of capital is not positive.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    eva_valuation : EVA valuation of a firm with growth and a terminal value.
    market_value_added : Value minus capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Economic value added, net present value and discounted cash
       flow valuation".

    Examples
    --------
    Book illustration 32.1: $100 million in assets earning 15 %, $10 million
    invested at the start of each of the next five years at 15 %, cost of
    capital 10 %:

    >>> from investval.enhancement import firm_value_from_eva
    >>> res = firm_value_from_eva(
    ...     100.0, 0.15, 0.10, new_investments=[10.0] * 5, new_investment_roc=0.15
    ... )
    >>> round(res.value, 2), round(res.pv_eva_future_projects, 2)
    (170.85, 20.85)
    >>> res.projects["present_value"].round(2).tolist()
    [5.0, 4.55, 4.13, 3.76, 3.42]
    """
    capital = _scalar(invested_capital, "invested_capital")
    r = _scalar(roc, "roc")
    k = _scalar(cost_of_capital, "cost_of_capital")
    if new_investments is None:
        investments: np.ndarray = np.empty(0)
        index: Any = None
    else:
        new_investments, new_investment_roc = align_pandas(
            new_investments, new_investment_roc
        )
        investments, index = as_1d(new_investments, "new_investments")
    n = investments.size
    if n and new_investment_roc is None:
        raise ValueError("new_investment_roc is required with new_investments")
    roc_new = (
        _per_year(new_investment_roc, n, "new_investment_roc") if n else np.empty(0)
    )
    if index is None:
        index = pd.RangeIndex(1, n + 1, name="period")
    mask = domain_check(
        k <= 0.0, "cost_of_capital must be positive: EVA is valued as a perpetuity"
    )
    if mask is not None:
        k = float("nan")
    eva_aip = (r - k) * capital
    project_eva = (roc_new - k) * investments
    with np.errstate(divide="ignore", invalid="ignore"):
        pv_aip = eva_aip / k
        pv_at_investment = project_eva / k
        factors = (1.0 + k) ** -np.arange(n, dtype=np.float64)
    present = pv_at_investment * factors
    projects = pd.DataFrame(
        {
            "investment": investments,
            "roc": roc_new,
            "eva": project_eva,
            "pv_at_investment": pv_at_investment,
            "discount_factor": factors,
            "present_value": present,
        },
        index=index,
    )
    horizon = max(n, 1)
    annual = eva_aip + np.r_[np.cumsum(project_eva), np.zeros(horizon - n)][:horizon]
    annual_index = index if n else pd.RangeIndex(1, 2, name="period")
    pv_future = float(present.sum()) if mask is None else float("nan")
    value = capital + pv_aip + pv_future
    return EVAValueResult(
        value=float(value),
        invested_capital=capital,
        pv_eva_assets_in_place=float(pv_aip),
        pv_eva_future_projects=pv_future,
        value_of_assets_in_place=float(capital + pv_aip),
        market_value_added=float(value - capital),
        annual_eva=pd.Series(annual, index=annual_index, name="eva"),
        projects=projects,
    )


@dataclass(frozen=True, repr=False)
class EVAValuationResult(Result):
    r"""EVA valuation of a growing firm, with the matching DCF value.

    Attributes
    ----------
    value : float
        ``invested_capital + pv_eva + pv_terminal_eva +
        pv_capital_adjustment``.
    invested_capital : float
        Capital invested at the start of the first forecast year.
    pv_eva : float
        Present value of the EVA of the forecast years.
    terminal_eva_value : float
        Value at the end of the forecast of the EVA earned afterwards,
        :math:`(EBIT_{n+1}(1-t) - k_{c,st} C^*_n) / (k_{c,st} - g_n)`.
    pv_terminal_eva : float
        ``terminal_eva_value`` discounted to today.
    imputed_capital : float
        Capital consistent with the stable return on capital,
        :math:`C^*_n = EBIT_{n+1}(1-t) / ROC_{st}`.
    ending_capital : float
        Capital at the end of the forecast: initial capital plus all
        reinvestment.
    capital_adjustment : float
        ``imputed_capital - ending_capital``.
    pv_capital_adjustment : float
        ``capital_adjustment`` discounted to today.
    dcf_value : float
        Value of the same firm by discounting free cash flows to the firm;
        equal to ``value``.
    projection : pandas.DataFrame
        One row per forecast year: ``invested_capital`` (start of year),
        ``ebit_after_tax``, ``reinvestment``, ``roc``, ``cost_of_capital``,
        ``eva``, ``discount_factor`` and ``present_value``.
    """

    value: float
    invested_capital: float
    pv_eva: float
    terminal_eva_value: float
    pv_terminal_eva: float
    imputed_capital: float
    ending_capital: float
    capital_adjustment: float
    pv_capital_adjustment: float
    dcf_value: float
    projection: pd.DataFrame


def eva_valuation(
    invested_capital: float,
    ebit_after_tax: Any,
    reinvestment: Any,
    cost_of_capital: Any,
    *,
    stable_growth: float,
    stable_roc: float,
    stable_cost_of_capital: float | None = None,
    terminal_ebit_after_tax: float | None = None,
) -> EVAValuationResult:
    r"""EVA valuation of a firm with growth, equal to its FCFF valuation.

    Capital is rolled forward with the reinvestment of each year,
    :math:`C_t = C_{t-1} + R_t`, and the EVA of year *t* is charged on the
    capital at its start, :math:`EVA_t = EBIT_t(1 - t) - k_{c,t} C_{t-1}`.
    After the forecast, new investments earn the stable return on capital,
    so the capital must be consistent with it: the value adds the present
    value of the EVA after year *n* computed on the imputed capital
    :math:`C^*_n = EBIT_{n+1}(1-t)/ROC_{st}`, and the present value of the
    gap between imputed and actual capital:

    .. math::

        V = C_0 + \sum_{t=1}^{n} EVA_t\,DF_t + DF_n \left[
        \frac{EBIT_{n+1}(1-t) - k_{c,st} C^*_n}{k_{c,st} - g_n}
        + (C^*_n - C_n) \right],

    where :math:`DF_t` compounds the year-by-year costs of capital. Under
    these conditions the value is identical to discounting free cash flows
    :math:`EBIT_t(1-t) - R_t` with a stable-growth terminal value.

    Parameters
    ----------
    invested_capital : float
        Capital invested at the start of year 1.
    ebit_after_tax : array_like or pandas.Series
        After-tax operating income of each forecast year; a Series index
        labels the projection.
    reinvestment : float or array_like
        Reinvestment (net capital expenditure plus change in working
        capital) of each year.
    cost_of_capital : float or array_like
        Cost of capital of each year (compounded year by year).
    stable_growth : float
        Growth rate after the forecast.
    stable_roc : float
        Return on capital after the forecast; sets the imputed capital and
        the stable reinvestment :math:`g_n / ROC_{st}`.
    stable_cost_of_capital : float, optional
        Cost of capital after the forecast; defaults to that of the last
        forecast year.
    terminal_ebit_after_tax : float, optional
        After-tax operating income of the first stable year; defaults to the
        last forecast year's grown at ``stable_growth``.

    Returns
    -------
    EVAValuationResult
        EVA value, its components, the equivalent DCF value and the
        projection.

    Raises
    ------
    ValueError
        If the per-year inputs differ in length, or (``invalid`` option
        ``"raise"``) the stable cost of capital is not above the stable
        growth rate or the stable return on capital is not positive.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    firm_value_from_eva : Perpetual assets and projects without a forecast.
    firm_value_from_drivers : The FCFF valuation built from value drivers.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, illustration 32.2 and "Comparing EVA and DCF valuations: when
       they diverge".

    Examples
    --------
    The firm of book illustration 32.1 valued year by year: $110 million of
    capital in year 1 (including the $10 million invested at time 0), a 10 %
    cost of capital and 5 % growth at a 10 % return after year 5:

    >>> from investval.enhancement import eva_valuation
    >>> res = eva_valuation(
    ...     110.0,
    ...     [16.5, 18.0, 19.5, 21.0, 22.5],
    ...     [10.0, 10.0, 10.0, 10.0, 11.25],
    ...     0.10,
    ...     stable_growth=0.05,
    ...     stable_roc=0.10,
    ... )
    >>> res.projection["eva"].tolist()
    [5.5, 6.0, 6.5, 7.0, 7.5]
    >>> round(res.value - 10.0, 2), round(res.dcf_value - 10.0, 2)
    (170.85, 170.85)
    """
    capital = _scalar(invested_capital, "invested_capital")
    ebit_after_tax, reinvestment, cost_of_capital = align_pandas(
        ebit_after_tax, reinvestment, cost_of_capital
    )
    nopat, index = as_1d(ebit_after_tax, "ebit_after_tax")
    n = nopat.size
    if n == 0:
        raise ValueError("ebit_after_tax needs at least one forecast year")
    reinv = _per_year(reinvestment, n, "reinvestment")
    rates = _per_year(cost_of_capital, n, "cost_of_capital")
    if index is None:
        index = pd.RangeIndex(1, n + 1, name="period")
    gn = _scalar(stable_growth, "stable_growth")
    roc_st = _scalar(stable_roc, "stable_roc")
    k_st = (
        float(rates[-1])
        if stable_cost_of_capital is None
        else _scalar(stable_cost_of_capital, "stable_cost_of_capital")
    )
    nopat_next = (
        float(nopat[-1]) * (1.0 + gn)
        if terminal_ebit_after_tax is None
        else _scalar(terminal_ebit_after_tax, "terminal_ebit_after_tax")
    )
    mask = combine_masks(
        domain_check(
            k_st <= gn, "stable_cost_of_capital must be greater than stable_growth"
        ),
        domain_check(roc_st <= 0.0, "stable_roc must be positive"),
    )
    capital_begin = capital + np.r_[0.0, np.cumsum(reinv)[:-1]]
    ending = capital + float(reinv.sum())
    eva_t = nopat - rates * capital_begin
    factors = np.asarray(cumulative_discount_factors(rates), dtype=np.float64)
    present = eva_t * factors
    with np.errstate(divide="ignore", invalid="ignore"):
        roc_t = nopat / capital_begin
    table = pd.DataFrame(
        {
            "invested_capital": capital_begin,
            "ebit_after_tax": nopat,
            "reinvestment": reinv,
            "roc": roc_t,
            "cost_of_capital": rates,
            "eva": eva_t,
            "discount_factor": factors,
            "present_value": present,
        },
        index=index,
    )
    pv_eva = float(present.sum())
    last = float(factors[-1])
    if mask is not None:
        nan = float("nan")
        imputed = terminal = terminal_cash = nan
    else:
        imputed = nopat_next / roc_st
        terminal = (nopat_next - k_st * imputed) / (k_st - gn)
        terminal_cash = (nopat_next - gn * imputed) / (k_st - gn)
    adjustment = imputed - ending
    dcf_value = float(((nopat - reinv) * factors).sum()) + terminal_cash * last
    value = capital + pv_eva + terminal * last + adjustment * last
    return EVAValuationResult(
        value=float(value),
        invested_capital=capital,
        pv_eva=pv_eva,
        terminal_eva_value=float(terminal),
        pv_terminal_eva=float(terminal * last),
        imputed_capital=float(imputed),
        ending_capital=ending,
        capital_adjustment=float(adjustment),
        pv_capital_adjustment=float(adjustment * last),
        dcf_value=dcf_value,
        projection=table,
    )


# ---------------------------------------------------------------------------
# Cash flow return on investment (ch. 32)
# ---------------------------------------------------------------------------


def gross_investment(
    book_value: FloatLike,
    accumulated_depreciation: FloatLike,
    *,
    inflation: FloatLike = 0.0,
    asset_age: FloatLike = 0.0,
) -> Any:
    r"""Gross investment in existing assets, in current dollars.

    The first input of CFROI: the book value of the assets plus their
    accumulated depreciation, restated for the inflation since they were
    bought.

    Parameters
    ----------
    book_value : float, array_like or pandas object
        Net book value of the assets.
    accumulated_depreciation : float, array_like or pandas object
        Depreciation accumulated on them.
    inflation : float, array_like or pandas object, default 0.0
        Average annual inflation since the assets were bought.
    asset_age : float, array_like or pandas object, default 0.0
        Years since the assets were bought (their average age).

    Returns
    -------
    float, ndarray or pandas object
        :math:`GI = (BV + AD)(1 + \pi)^{age}`.

    Raises
    ------
    ValueError
        If ``asset_age`` is negative or ``inflation`` is at or below -100 %
        and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    cfroi : Uses the gross investment.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Measuring cash flow return on investment".

    Examples
    --------
    Assets with a book value of $100 million and $50 million of accumulated
    depreciation, bought five years ago, 2 % inflation (book, ch. 32,
    problem 6):

    >>> from investval.enhancement import gross_investment
    >>> round(gross_investment(100.0, 50.0, inflation=0.02, asset_age=5), 2)
    165.61
    """
    b, d, i, a = prepare(book_value, accumulated_depreciation, inflation, asset_age)
    mask = combine_masks(
        domain_check(a < 0.0, "asset_age must be non-negative"),
        domain_check(i <= -1.0, "inflation must be greater than -1 (-100 %)"),
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        result = (b + d) * (1.0 + i) ** a
    return finalize(apply_mask(result, mask))


def gross_cash_flow(ebit_after_tax: FloatLike, depreciation: FloatLike) -> Any:
    """Gross cash flow of existing assets: after-tax operating income plus non-cash charges.

    Parameters
    ----------
    ebit_after_tax : float, array_like or pandas object
        After-tax operating income of the current year.
    depreciation : float, array_like or pandas object
        Depreciation, amortisation and other non-cash charges.

    Returns
    -------
    float, ndarray or pandas object
        ``ebit_after_tax + depreciation``.

    See Also
    --------
    cfroi : Uses the gross cash flow.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Measuring cash flow return on investment".

    Examples
    --------
    >>> from investval.enhancement import gross_cash_flow
    >>> gross_cash_flow(15.0, 5.0)
    20.0
    """
    e, d = prepare(ebit_after_tax, depreciation)
    return finalize(e + d)


def _economic_depreciation(cost: Any, rate: Any, n: Any) -> Any:
    """Sinking-fund payment without domain checks; keeps pandas labels."""
    rr = np.asarray(rate, dtype=np.float64)
    nn = np.asarray(n, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        factor = np.where(rr == 0.0, 1.0 / nn, rr / np.expm1(nn * np.log1p(rr)))
        return cost * wrap_like(factor, rate, n)


def economic_depreciation(
    replacement_cost: FloatLike, cost_of_capital: FloatLike, n_years: FloatLike
) -> Any:
    r"""Annual payment that funds the replacement of an asset at the end of its life.

    The alternative CFROI subtracts this "economic depreciation" from the
    gross cash flow: the level payment which, invested at the cost of
    capital, accumulates to the replacement cost after *n* years.

    Parameters
    ----------
    replacement_cost : float, array_like or pandas object
        Replacement cost in current dollars: gross investment minus salvage
        value.
    cost_of_capital : float, array_like or pandas object
        Real cost of capital.
    n_years : float, array_like or pandas object
        Expected life of the asset; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`RC\,k_c / ((1 + k_c)^n - 1)`, or :math:`RC / n` when
        :math:`k_c = 0`.

    Raises
    ------
    ValueError
        If ``n_years`` is not positive or the cost of capital is at or below
        -100 %, and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    cfroi : CFROI with ``method="economic_depreciation"``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Measuring cash flow return on investment".

    Examples
    --------
    Gross investment $2,431 million, salvage $607.8 million, ten years, real
    cost of capital 8 % (book, ch. 32):

    >>> from investval.enhancement import economic_depreciation
    >>> round(economic_depreciation(2431.0 - 607.8, 0.08, 10), 2)
    125.85
    """
    rc, k, n = prepare(replacement_cost, cost_of_capital, n_years)
    mask = combine_masks(
        domain_check(n <= 0.0, "n_years must be positive"),
        domain_check(k <= -1.0, "cost_of_capital must be greater than -1 (-100 %)"),
    )
    return finalize(apply_mask(_economic_depreciation(rc, k, n), mask))


def _level_irr(gi: float, gcf: float, n: float, sv: float) -> float:
    r"""IRR of -gi now, gcf a year for n years and sv at the end.

    With ``gi > 0``, ``n > 0`` and ``gcf + sv > 0`` (the domain of
    :func:`cfroi`) the IRR exists, above -100 %. The NPV is evaluated in a
    form that cannot overflow: below a zero rate it is multiplied by
    :math:`(1 + r)^n` (its value at the end of the life), which is finite at
    -100 % and equals ``gcf + sv > 0`` there; above zero it is the present
    value, which tends to ``-gi`` as the rate grows. The amounts are scaled
    by an exact power of two that brings the largest to about ``2**960``, so
    that small amounts stay normal floats, and the products with
    :math:`(1 + r)^{\pm n}` are taken in logarithms, so that they cannot
    underflow. The root is bracketed between -100 % and the first power of 4
    with a negative NPV; ``inf`` means the IRR exceeds the float range.
    """
    if not (gi > 0.0 and n > 0.0 and gcf + sv > 0.0) or not math.isfinite(
        gi + gcf + n + sv
    ):
        return float("nan")
    exponent = 960 - math.frexp(max(gi, abs(gcf), abs(sv)))[1]
    g, a, s = (math.ldexp(x, exponent) for x in (gi, gcf, sv))
    at_minus_one = math.ldexp(gcf + sv, exponent)
    log_g = math.log(g)
    log_s = math.log(abs(s)) if s else -math.inf

    def gap(r: float) -> float:
        if r <= -1.0:
            return at_minus_one
        if r == 0.0:
            return a * n + s - g
        x = n * math.log1p(r)
        # g (1 + r)**n and s (1 + r)**-n as exponentials of sums of logarithms:
        # never as 1 + expm1(x), which cancels when the power is tiny and would
        # create a spurious root.
        if r < 0.0:
            return a * (math.expm1(x) / r) + s - math.exp(log_g + x)
        return a * (-math.expm1(-x) / r) + math.copysign(math.exp(log_s - x), s) - g

    lo, hi = -1.0, 1.0
    while gap(hi) >= 0.0:
        lo, hi = hi, 4.0 * hi
        if math.isinf(hi):
            return math.inf
    try:
        return float(optimize.brentq(gap, lo, hi, xtol=1e-15, maxiter=500))
    except RuntimeError as exc:  # pragma: no cover - Brent converges on a bracket
        raise ConvergenceError(f"the CFROI did not converge: {exc}") from exc


def cfroi(
    gross_investment: FloatLike,
    gross_cash_flow: FloatLike,
    n_years: FloatLike,
    salvage_value: FloatLike,
    *,
    method: str = "irr",
    cost_of_capital: FloatLike | None = None,
    inflation: FloatLike | None = None,
) -> Any:
    r"""Cash flow return on investment of existing assets.

    The CFROI is the internal rate of return of the gross investment in the
    assets, the gross cash flow they earn each year over their life and
    their salvage value, all in current dollars, so it is a real rate to be
    compared with the real cost of capital:

    .. math::

        GI = \sum_{t=1}^{n} \frac{GCF}{(1 + CFROI)^t}
        + \frac{SV}{(1 + CFROI)^n}.

    The alternative definition (``method="economic_depreciation"``)
    subtracts the annual payment that funds the replacement of the assets,
    :math:`CFROI = (GCF - ED)/GI` with
    :math:`ED = (GI - SV)\,k_c / ((1 + k_c)^n - 1)`; the two coincide when
    the economic depreciation is computed at the CFROI itself.

    Fed with the current market value of an asset and its remaining life
    instead, the same calculation gives the asset's internal rate of return
    on what it could be sold for (book, ch. 32).

    Parameters
    ----------
    gross_investment : float, array_like or pandas object
        Gross investment in current dollars (:func:`gross_investment`).
    gross_cash_flow : float, array_like or pandas object
        Gross cash flow of a year (:func:`gross_cash_flow`), constant in
        current dollars.
    n_years : float, array_like or pandas object
        Life of the assets at the time of the original investment.
    salvage_value : float, array_like or pandas object
        Salvage value at the end of that life, in current dollars.
    method : {"irr", "economic_depreciation"}, default "irr"
        Traditional (internal rate of return) or alternative definition.
    cost_of_capital : float, array_like or pandas object, optional
        Real cost of capital; required with ``method="economic_depreciation"``.
    inflation : float, array_like or pandas object, optional
        Expected inflation. When given, the real CFROI is converted to a
        nominal rate, :math:`(1 + CFROI)(1 + \pi) - 1`, for comparison with a
        nominal cost of capital.

    Returns
    -------
    float, ndarray or pandas object
        CFROI as a decimal. The internal rate of return is found for any
        valid inputs, however extreme: it lies above -100 % (a value within
        rounding of -1 means almost all of the investment is lost) and is
        ``inf`` only when it exceeds the largest floating-point number.

    Raises
    ------
    ValueError
        If ``method`` is unknown or ``cost_of_capital`` is missing; or, under
        the ``invalid`` option ``"raise"``, if the gross investment or the
        life is not positive, the assets never return cash (``"irr"``), or
        the cost of capital (``"economic_depreciation"``) or the inflation
        rate is at or below -100 %.
    ConvergenceError
        If the root finder fails to converge (not expected: the root is
        always bracketed).

    See Also
    --------
    economic_depreciation : The replacement payment of the alternative method.
    investval.tvm.irr : Internal rate of return of arbitrary cash flows.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Cash flow return on investment".

    Examples
    --------
    Gross investment $2,431 million, gross cash flow $390 million for ten
    years, salvage value $607.8 million, real cost of capital 8 % (book,
    ch. 32):

    >>> from investval.enhancement import cfroi
    >>> round(cfroi(2431.0, 390.0, 10, 607.8), 4)
    0.1171
    >>> round(
    ...     cfroi(
    ...         2431.0,
    ...         390.0,
    ...         10,
    ...         607.8,
    ...         method="economic_depreciation",
    ...         cost_of_capital=0.08,
    ...     ),
    ...     4,
    ... )
    0.1087

    The same asset three years later, worth $2.5 billion with seven years
    left, earns an internal rate of return of only 6.80 %:

    >>> round(cfroi(2500.0, 390.0, 7, 607.8), 4)
    0.068
    """
    check_option(method, "method", ("irr", "economic_depreciation"))
    if method == "economic_depreciation" and cost_of_capital is None:
        raise ValueError("method='economic_depreciation' needs cost_of_capital")
    gi, gcf, n, sv, k, pi = prepare(
        gross_investment,
        gross_cash_flow,
        n_years,
        salvage_value,
        cost_of_capital,
        inflation,
    )
    mask = combine_masks(
        domain_check(gi <= 0.0, "gross_investment must be positive"),
        domain_check(n <= 0.0, "n_years must be positive"),
        None
        if pi is None
        else domain_check(pi <= -1.0, "inflation must be greater than -1 (-100 %)"),
    )
    if method == "irr":
        mask = combine_masks(
            mask,
            domain_check(
                gcf + sv <= 0.0,
                "the assets never return cash (gross_cash_flow + salvage_value "
                "must be positive): CFROI is undefined",
            ),
        )
        result = apply_elementwise(_level_irr, gi, gcf, n, sv)
    else:
        mask = combine_masks(
            mask,
            domain_check(k <= -1.0, "cost_of_capital must be greater than -1 (-100 %)"),
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            result = (gcf - _economic_depreciation(gi - sv, k, n)) / gi
    if pi is not None:
        result = (1.0 + result) * (1.0 + pi) - 1.0
    return finalize(apply_mask(result, mask))


def firm_value_from_cfroi(
    cfroi: FloatLike,
    gross_investment: FloatLike,
    depreciation: FloatLike,
    tax_rate: FloatLike,
    capex: FloatLike,
    change_in_working_capital: FloatLike,
    cost_of_capital: FloatLike,
    stable_growth: FloatLike,
) -> Any:
    r"""Value of a stable firm written in terms of its CFROI.

    The stable-growth FCFF model :math:`V = FCFF_1/(k_c - g_n)` with the
    operating income approximated by :math:`CFROI \times GI - DA`:

    .. math::

        V = \frac{(CFROI \cdot GI - DA)(1 - t) - (CX - DA) - \Delta WC}
        {k_c - g_n}.

    The value depends on the CFROI but just as much on the gross
    investment, the tax rate, growth, the cost of capital and reinvestment.

    Parameters
    ----------
    cfroi : float, array_like or pandas object
        Cash flow return on investment.
    gross_investment : float, array_like or pandas object
        Gross investment.
    depreciation : float, array_like or pandas object
        Depreciation and amortisation, :math:`DA`.
    tax_rate : float, array_like or pandas object
        Tax rate.
    capex : float, array_like or pandas object
        Capital expenditure, :math:`CX`.
    change_in_working_capital : float, array_like or pandas object
        Change in non-cash working capital.
    cost_of_capital : float, array_like or pandas object
        Cost of capital; must exceed ``stable_growth``.
    stable_growth : float, array_like or pandas object
        Stable growth rate.

    Returns
    -------
    float, ndarray or pandas object
        Value of the firm. The inputs are those of the coming year, as in
        :math:`FCFF_1`.

    Raises
    ------
    ValueError
        If ``cost_of_capital <= stable_growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    cfroi : The cash flow return on investment.
    cfroi_value_components : Assets in place plus excess returns on new
        investment.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Cash flow return on investment, internal rate of return and
       discounted cash flow value".

    Examples
    --------
    CFROI 30 %, gross investment $100 million, capital expenditure $15
    million, depreciation $10 million, tax rate 40 %, cost of capital 10 %,
    growth 5 % (book, ch. 32):

    >>> from investval.enhancement import firm_value_from_cfroi
    >>> round(firm_value_from_cfroi(0.30, 100.0, 10.0, 0.40, 15.0, 0.0, 0.10, 0.05), 2)
    140.0
    """
    c, gi, da, t, cx, dwc, k, g = prepare(
        cfroi,
        gross_investment,
        depreciation,
        tax_rate,
        capex,
        change_in_working_capital,
        cost_of_capital,
        stable_growth,
    )
    mask = domain_check(k <= g, "cost_of_capital must be greater than stable_growth")
    with np.errstate(invalid="ignore", divide="ignore"):
        result = ((c * gi - da) * (1.0 - t) - (cx - da) - dwc) / (k - g)
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class CFROIValueResult(Result):
    r"""Firm value from the CFROI of assets in place and of new investments.

    Attributes
    ----------
    value : float
        ``pv_assets_in_place + pv_future_investments``.
    pv_assets_in_place : float
        Present value of :math:`CFROI_{aip} \times GI_{aip}` over the
        remaining life of the assets.
    pv_future_investments : float
        Present value today of the excess cash flows of future investments.
    investments : pandas.DataFrame
        One row per new investment: ``investment``, ``cfroi``, ``npv``
        (valued when it is made), ``discount_factor`` and
        ``present_value``.
    """

    value: float
    pv_assets_in_place: float
    pv_future_investments: float
    investments: pd.DataFrame


def cfroi_value_components(
    cfroi: float,
    gross_investment: float,
    cost_of_capital: float,
    n_years: float,
    *,
    new_investments: Any = None,
    new_investment_cfroi: Any = None,
) -> CFROIValueResult:
    r"""Firm value as the CFROI of assets in place plus excess returns on new investment.

    The CFROI counterpart of :func:`firm_value_from_eva`, in real terms:

    .. math::

        V = \sum_{t=1}^{n} \frac{CFROI_{aip}\,GI_{aip}}{(1 + k_c)^t}
        + \sum_t \left[\sum_{\tau=1}^{\infty}
        \frac{CFROI_{t,NI}\,\Delta GI_t}{(1 + k_c)^\tau} - \Delta GI_t\right]
        \frac{1}{(1 + k_c)^{t-1}}.

    Each new investment :math:`\Delta GI_t` is made at the start of year *t*
    and earns its CFROI forever, so its net present value when made is
    :math:`CFROI_{t,NI}\,\Delta GI_t / k_c - \Delta GI_t`; it is zero when
    the investment earns the real cost of capital. A firm adds value by
    raising the CFROI of its assets in place or slowing the fade of the
    CFROI of new investment towards the cost of capital.

    Parameters
    ----------
    cfroi : float
        CFROI of the assets in place.
    gross_investment : float
        Gross investment in the assets in place.
    cost_of_capital : float
        Real cost of capital; must be positive.
    n_years : float
        Remaining life of the assets in place; must be non-negative.
    new_investments : array_like or pandas.Series, optional
        Gross investment at the start of each future year.
    new_investment_cfroi : float or array_like, optional
        CFROI of each new investment; required with ``new_investments``.

    Returns
    -------
    CFROIValueResult
        Value, its two components and the investment table.

    Raises
    ------
    ValueError
        If ``new_investment_cfroi`` is missing or has the wrong length, or
        (``invalid`` option ``"raise"``) the cost of capital is not positive
        or the remaining life is negative.

    See Also
    --------
    firm_value_from_eva : The same decomposition with EVA.
    firm_value_from_cfroi : Stable-growth value from the CFROI.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 32, "Cash flow return on investment and firm value".

    Examples
    --------
    >>> from investval.enhancement import cfroi_value_components
    >>> res = cfroi_value_components(
    ...     0.12,
    ...     100.0,
    ...     0.08,
    ...     10,
    ...     new_investments=[10.0, 10.0],
    ...     new_investment_cfroi=0.10,
    ... )
    >>> round(res.pv_assets_in_place, 2), round(res.pv_future_investments, 2)
    (80.52, 4.81)
    """
    c = _scalar(cfroi, "cfroi")
    gi = _scalar(gross_investment, "gross_investment")
    k = _scalar(cost_of_capital, "cost_of_capital")
    life = _scalar(n_years, "n_years")
    if new_investments is None:
        investments: np.ndarray = np.empty(0)
        index: Any = None
    else:
        new_investments, new_investment_cfroi = align_pandas(
            new_investments, new_investment_cfroi
        )
        investments, index = as_1d(new_investments, "new_investments")
    n = investments.size
    if n and new_investment_cfroi is None:
        raise ValueError("new_investment_cfroi is required with new_investments")
    c_new = (
        _per_year(new_investment_cfroi, n, "new_investment_cfroi") if n else np.empty(0)
    )
    if index is None:
        index = pd.RangeIndex(1, n + 1, name="period")
    mask = domain_check(k <= 0.0, "cost_of_capital must be positive")
    if mask is not None:
        k = float("nan")
    life_mask = domain_check(life < 0.0, "n_years must be non-negative")
    pv_aip = (
        float(annuity_present_value(c * gi, k, life))
        if mask is None and life_mask is None
        else float("nan")
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        npv = c_new * investments / k - investments
        factors = (1.0 + k) ** -np.arange(n, dtype=np.float64)
    present = npv * factors
    table = pd.DataFrame(
        {
            "investment": investments,
            "cfroi": c_new,
            "npv": npv,
            "discount_factor": factors,
            "present_value": present,
        },
        index=index,
    )
    pv_new = float(present.sum()) if mask is None else float("nan")
    return CFROIValueResult(
        value=pv_aip + pv_new,
        pv_assets_in_place=pv_aip,
        pv_future_investments=pv_new,
        investments=table,
    )


# ---------------------------------------------------------------------------
# Value enhancement levers (ch. 31)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class RestructuringResult(Result):
    """Best use of an existing investment and the value it adds.

    Every field is a scalar for scalar inputs and an array or pandas object
    otherwise.

    Attributes
    ----------
    action : str, None, ndarray of object or pandas.Series
        ``"continue"``, ``"liquidate"`` or ``"divest"``, whichever value is
        highest (ties resolved in that order); ``None`` (in a Series,
        pandas' missing value, tested with ``isna``) where a value that was
        given is missing (``nan``), since the best use is then unknown.
    value : float, ndarray or pandas object
        The highest of the three values (``nan`` where one is missing).
    value_increase : float, ndarray or pandas object
        ``value`` minus the continuing value; zero when continuing is best.
    """

    action: Any
    value: Any
    value_increase: Any


def restructuring_choice(
    continuing_value: FloatLike,
    liquidation_value: FloatLike | None = None,
    divestiture_value: FloatLike | None = None,
) -> RestructuringResult:
    r"""Continue, liquidate or sell an existing investment: whichever is worth most.

    A poor investment should not be abandoned just because it earns less
    than its cost of capital: what matters is the highest of three values,

    * the continuing value: the present value of the cash flows of keeping
      the investment for the rest of its life;
    * the liquidation value: the net cash from closing it down today;
    * the divestiture value: the highest price a buyer would pay.

    The expected value increase is the liquidation or divestiture value
    minus the continuing value, when one of them is higher.

    Parameters
    ----------
    continuing_value : float, array_like or pandas object
        Present value of continuing the investment.
    liquidation_value : float, array_like or pandas object, optional
        Net proceeds of liquidating it.
    divestiture_value : float, array_like or pandas object, optional
        Price offered by the best buyer.

    Returns
    -------
    RestructuringResult
        The best action, its value and the value increase.

    Raises
    ------
    ValueError
        If neither ``liquidation_value`` nor ``divestiture_value`` is given.

    See Also
    --------
    investval.tvm.growing_perpetuity_present_value : A continuing value in
        stable growth.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 31, "Increase cash flows from existing investments".

    Examples
    --------
    Boeing's information, space and defense division in 1998 (book
    illustration 31.1): $393 million of cash flow growing 5 % a year, cost of
    capital 9 %, and a buyer offering $11 billion:

    >>> from investval import tvm
    >>> from investval.enhancement import restructuring_choice
    >>> continuing = tvm.growing_perpetuity_present_value(393.0 * 1.05, 0.09, 0.05)
    >>> res = restructuring_choice(continuing, divestiture_value=11_000.0)
    >>> res.action, round(res.value_increase, 2)
    ('divest', 683.75)
    """
    if liquidation_value is None and divestiture_value is None:
        raise ValueError("give liquidation_value or divestiture_value (or both)")
    c, liq, div = prepare(continuing_value, liquidation_value, divestiture_value)
    cc = np.asarray(c, dtype=np.float64)
    ll = np.full_like(cc, -np.inf) if liq is None else np.asarray(liq, dtype=float)
    dd = np.full_like(cc, -np.inf) if div is None else np.asarray(div, dtype=float)
    cc, ll, dd = np.broadcast_arrays(cc, ll, dd)
    best = np.maximum(cc, np.maximum(ll, dd))
    chosen = np.select(
        [cc >= np.maximum(ll, dd), ll >= dd], ["continue", "liquidate"], "divest"
    )
    missing = np.isnan(cc) | np.isnan(ll) | np.isnan(dd)
    action = np.where(missing, np.array(None, dtype=object), chosen.astype(object))
    inputs = tuple(x for x in (c, liq, div) if x is not None)
    return RestructuringResult(
        action=wrap_like(action, *inputs, name="action"),
        value=wrap_like(best, *inputs),
        value_increase=wrap_like(best - cc, *inputs),
    )


@dataclass(frozen=True, repr=False)
class WorkingCapitalResult(Result):
    """Value of a stable firm before and after a change in working capital policy.

    Every field is a scalar for scalar inputs and an array or pandas object
    otherwise.

    Attributes
    ----------
    status_quo_fcff : float, ndarray or pandas object
        Next year's FCFF with the current working capital.
    status_quo_value : float, ndarray or pandas object
        Value of the operating assets with the current working capital.
    fcff : float, ndarray or pandas object
        Next year's FCFF with the target working capital.
    asset_value : float, ndarray or pandas object
        Value of the operating assets with the target working capital.
    one_time_cash_flow : float, ndarray or pandas object
        Cash released today (negative: invested) by moving to the target.
    total_value : float, ndarray or pandas object
        ``asset_value + one_time_cash_flow``.
    value_change : float, ndarray or pandas object
        ``total_value - status_quo_value``.
    """

    status_quo_fcff: Any
    status_quo_value: Any
    fcff: Any
    asset_value: Any
    one_time_cash_flow: Any
    total_value: Any
    value_change: Any


def working_capital_effect(
    ebit_after_tax: FloatLike,
    capex: FloatLike,
    depreciation: FloatLike,
    revenue: FloatLike,
    working_capital: FloatLike,
    target_working_capital_ratio: FloatLike,
    growth: FloatLike,
    cost_of_capital: FloatLike,
) -> WorkingCapitalResult:
    r"""Effect on firm value of running with less (or more) non-cash working capital.

    In stable growth with every item growing at *g*, next year's FCFF is

    .. math::

        FCFF_1 = (EBIT(1 - t) - (CX - DA))(1 + g) - WC \cdot g,

    since working capital must grow with revenue. Cutting working capital
    to a smaller share of revenue releases cash once,
    :math:`WC - w^* \cdot \text{revenue}`, and raises every later FCFF. The
    calculation assumes revenue and growth do not suffer, which the book
    calls unrealistic: firms carry inventory and grant credit to sell more.

    Parameters
    ----------
    ebit_after_tax : float, array_like or pandas object
        Current after-tax operating income.
    capex : float, array_like or pandas object
        Current capital expenditure.
    depreciation : float, array_like or pandas object
        Current depreciation.
    revenue : float, array_like or pandas object
        Current revenue.
    working_capital : float, array_like or pandas object
        Current non-cash working capital.
    target_working_capital_ratio : float, array_like or pandas object
        Non-cash working capital as a share of revenue under the new policy;
        an array traces the curve of the book's figure 31.4.
    growth : float, array_like or pandas object
        Stable growth rate of all items.
    cost_of_capital : float, array_like or pandas object
        Cost of capital; must exceed ``growth``.

    Returns
    -------
    WorkingCapitalResult
        Values and cash flows before and after the change.

    Raises
    ------
    ValueError
        If ``cost_of_capital <= growth`` or the target ratio is negative and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.cashflows.working_capital_ratio : Working capital as a share of
        revenue.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 31, "Reduce non-cash working capital".

    Examples
    --------
    Angelos Stores (book illustration 31.4): EBIT(1 - t) $10 million,
    revenue $200 million, capital expenditure $5 million, depreciation $3
    million, working capital $40 million, 3 % growth, 10 % cost of capital;
    working capital cut from 20 % to 10 % of revenue:

    >>> from investval.enhancement import working_capital_effect
    >>> res = working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, 0.10, 0.03, 0.10)
    >>> round(res.status_quo_value, 2), round(res.total_value, 2)
    (100.57, 129.14)
    """
    e, cx, da, rev, wc, ratio, g, k = prepare(
        ebit_after_tax,
        capex,
        depreciation,
        revenue,
        working_capital,
        target_working_capital_ratio,
        growth,
        cost_of_capital,
    )
    rate_mask = domain_check(k <= g, "cost_of_capital must be greater than growth")
    ratio_mask = domain_check(
        ratio < 0.0, "target_working_capital_ratio must be non-negative"
    )
    mask = combine_masks(rate_mask, ratio_mask)
    with np.errstate(invalid="ignore", divide="ignore"):
        operating = (e - (cx - da)) * (1.0 + g)
        sq_fcff = operating - wc * g
        sq_value = sq_fcff / (k - g)
        target = ratio * rev
        fcff = operating - target * g
        asset_value = fcff / (k - g)
        released = wc - target
        total = asset_value + released
        change = total - sq_value
    # Each output is blanked only by the checks of the inputs it uses.
    return WorkingCapitalResult(
        status_quo_fcff=finalize(sq_fcff),
        status_quo_value=finalize(apply_mask(sq_value, rate_mask)),
        fcff=finalize(apply_mask(fcff, ratio_mask)),
        asset_value=finalize(apply_mask(asset_value, mask)),
        one_time_cash_flow=finalize(apply_mask(released, ratio_mask)),
        total_value=finalize(apply_mask(total, mask)),
        value_change=finalize(apply_mask(change, mask)),
    )


@dataclass(frozen=True, repr=False)
class ValueDriversResult(DCFResult):
    r"""Firm value from the four value drivers of the book's chapter 31.

    Attributes
    ----------
    value : float
        Value of the operating assets: present value of the forecast FCFF
        plus present value of the terminal value.
    pv_cash_flows : float
        Present value of the FCFF of the forecast years.
    terminal_value : float
        Value at the end of the forecast, :math:`FCFF_{n+1}/(k_{c,st} -
        g_n)`.
    pv_terminal_value : float
        ``terminal_value`` discounted with the cumulative cost of capital.
    projection : pandas.DataFrame
        One row per forecast year: ``growth``, ``ebit``,
        ``ebit_after_tax``, ``reinvestment_rate``, ``reinvestment``,
        ``fcff``, then ``cash_flow``, ``discount_rate``, ``discount_factor``
        and ``present_value``.
    high_growth : float
        Growth of the high-growth period, reinvestment rate times ROC.
    stable_growth : float
        Growth after the forecast.
    stable_reinvestment_rate : float
        Reinvestment rate after the forecast.
    stable_cost_of_capital : float
        Cost of capital after the forecast.
    terminal_fcff : float
        FCFF of the first stable year.
    """

    high_growth: float
    stable_growth: float
    stable_reinvestment_rate: float
    stable_cost_of_capital: float
    terminal_fcff: float


def firm_value_from_drivers(
    ebit: float,
    tax_rate: float,
    reinvestment_rate: float,
    roc: float,
    n_years: int,
    cost_of_capital: Any,
    *,
    stable_growth: float,
    stable_roc: float | None = None,
    stable_reinvestment_rate: float | None = None,
    stable_cost_of_capital: float | None = None,
    stable_tax_rate: float | None = None,
    n_transition_years: int = 0,
) -> ValueDriversResult:
    r"""Firm value from the four value drivers: the DCF view of value enhancement.

    The model is written in the inputs a manager can change (ch. 31):

    1. cash flows from assets in place: operating income ``ebit`` and the
       ``tax_rate`` (operating efficiency, tax planning);
    2. expected growth, :math:`g = RR \times ROC`, from the reinvestment rate
       and the return on capital: reinvesting more adds value only when the
       return on capital exceeds the cost of capital;
    3. the length ``n_years`` of the high-growth (excess return) period;
    4. the cost of capital.

    Operating income grows at :math:`g` for ``n_years``, then, over
    ``n_transition_years``, growth, the reinvestment rate and the cost of
    capital move linearly to their stable values; the FCFF of each year is
    :math:`EBIT_t (1 - t)(1 - RR_t)`. The terminal value is
    :math:`EBIT_{n}(1 + g_n)(1 - t_{st})(1 - RR_{st})/(k_{c,st} - g_n)` with
    the stable reinvestment rate :math:`RR_{st} = g_n / ROC_{st}`.

    Parameters
    ----------
    ebit : float
        Current operating income (pass after-tax income with
        ``tax_rate=0``).
    tax_rate : float
        Tax rate on operating income during the forecast.
    reinvestment_rate : float
        Share of after-tax operating income reinvested in high growth.
    roc : float
        Return on capital on new investment in high growth.
    n_years : int
        Length of the high-growth period; 0 values the firm in stable growth.
    cost_of_capital : float or array_like
        Cost of capital in high growth (then moving linearly to the stable
        value during the transition), or the explicit year-by-year path of
        length ``n_years + n_transition_years``; a Series index labels the
        projection.
    stable_growth : float
        Growth rate after the forecast.
    stable_roc : float, optional
        Return on capital in stable growth; sets the stable reinvestment rate
        to :math:`g_n / ROC_{st}`. Give this or ``stable_reinvestment_rate``.
    stable_reinvestment_rate : float, optional
        Reinvestment rate in stable growth.
    stable_cost_of_capital : float, optional
        Cost of capital after the forecast; defaults to the scalar
        ``cost_of_capital`` or the last element of the path.
    stable_tax_rate : float, optional
        Tax rate in stable growth; defaults to ``tax_rate``.
    n_transition_years : int, default 0
        Years over which growth, the reinvestment rate and the cost of
        capital move linearly to their stable values.

    Returns
    -------
    ValueDriversResult
        Value of the operating assets, its components and the projection.

    Raises
    ------
    ValueError
        If not exactly one stable reinvestment input is given, the cost of
        capital path has the wrong length, a count of years is negative, or
        (``invalid`` option ``"raise"``) the stable cost of capital is not
        above the stable growth rate.
    TypeError
        If a scalar input is an array or a count of years is not an integer.

    See Also
    --------
    value_driver_sensitivity : Value change for a change in each driver.
    sensitivity_table : Two-way table of values.
    eva_valuation : The same valuation in terms of EVA.
    investval.dcf.fcff_two_stage : The same two-stage convention.

    Notes
    -----
    In theory growth at a return on capital equal to the cost of capital
    adds no value (ch. 31). In this model it adds a little, because the
    model follows the book's two-stage convention, the one of
    :func:`investval.dcf.fcff_two_stage` and of the spreadsheets behind the
    book's illustrations 31.6 and 32.2: the last forecast year still
    reinvests at the forecast rate :math:`RR_n`, while the first stable
    year grows only at :math:`g_n`. By the fundamental growth relation
    :math:`g_{t+1} = RR_t \times ROC`, that last reinvestment earns
    :math:`g_n / RR_n` instead of the return on capital. With
    :math:`ROC = ROC_{st} = k_c` (no transition) the value is exactly
    :math:`NOPAT_1 / k_c - (RR - RR_{st})\,NOPAT_n / (1 + k_c)^n`: the
    loss shrinks as the forecast lengthens, so the value rises slowly with
    ``n_years`` towards :math:`NOPAT_1 / k_c`. For EBIT 100, a 30 % tax
    rate, a 50 % reinvestment rate, ROC = cost of capital = 10 % and 3 %
    stable growth it is 721.6 for one year of high growth, 729.5 for twenty
    and tends to 735.0; with ``n_years=0`` it is 721.0, because year 1 then
    grows at the stable rate. A transition period that fades growth and
    reinvestment linearly keeps a drift of the same size.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 31, "Ways of increasing value" and "The value enhancement chain".

    Examples
    --------
    The box "less is more" of chapter 31: $10 million of after-tax operating
    income, half of it reinvested at a 6 % return (3 % growth), cost of
    capital 10 %; and the same firm when it stops investing:

    >>> from investval.enhancement import firm_value_from_drivers
    >>> as_is = firm_value_from_drivers(
    ...     10.0,
    ...     0.0,
    ...     0.5,
    ...     0.06,
    ...     0,
    ...     0.10,
    ...     stable_growth=0.03,
    ...     stable_reinvestment_rate=0.5,
    ... )
    >>> round(as_is.value, 2)
    73.57
    >>> stopped = firm_value_from_drivers(
    ...     10.0,
    ...     0.0,
    ...     0.0,
    ...     0.06,
    ...     0,
    ...     0.10,
    ...     stable_growth=0.0,
    ...     stable_reinvestment_rate=0.0,
    ... )
    >>> round(stopped.value, 2)
    100.0
    """
    e0 = _scalar(ebit, "ebit")
    t = _scalar(tax_rate, "tax_rate")
    rr = _scalar(reinvestment_rate, "reinvestment_rate")
    r = _scalar(roc, "roc")
    n = _count(n_years, "n_years")
    n_tr = _count(n_transition_years, "n_transition_years")
    gn = _scalar(stable_growth, "stable_growth")
    t_st = t if stable_tax_rate is None else _scalar(stable_tax_rate, "stable_tax_rate")
    total = n + n_tr
    index: Any = None
    if np.ndim(cost_of_capital) == 0 and not isinstance(cost_of_capital, pd.Series):
        k_high = _scalar(cost_of_capital, "cost_of_capital")
        k_st = (
            k_high
            if stable_cost_of_capital is None
            else _scalar(stable_cost_of_capital, "stable_cost_of_capital")
        )
        k_path = transition_path(k_high, k_st, n_tr) if n_tr else np.empty(0)
        rates = np.r_[np.full(n, k_high), k_path]
    else:
        rates, index = as_1d(cost_of_capital, "cost_of_capital")
        if rates.size != total:
            raise ValueError(
                "cost_of_capital must be a scalar or have length n_years + "
                f"n_transition_years = {total}; got {rates.size}"
            )
        if stable_cost_of_capital is not None:
            k_st = _scalar(stable_cost_of_capital, "stable_cost_of_capital")
        elif total:
            k_st = float(rates[-1])
        else:
            raise ValueError(
                "stable_cost_of_capital is required without forecast years"
            )
    if (stable_roc is None) == (stable_reinvestment_rate is None):
        raise ValueError("give exactly one of stable_roc and stable_reinvestment_rate")
    if stable_reinvestment_rate is not None:
        rr_st = _scalar(stable_reinvestment_rate, "stable_reinvestment_rate")
    else:
        roc_st = _scalar(stable_roc, "stable_roc")
        roc_mask = domain_check(roc_st <= 0.0, "stable_roc must be positive")
        rr_st = float("nan") if roc_mask is not None else gn / roc_st
    g_high = rr * r
    growth = np.r_[
        np.full(n, g_high), transition_path(g_high, gn, n_tr) if n_tr else []
    ]
    rr_path = np.r_[np.full(n, rr), transition_path(rr, rr_st, n_tr) if n_tr else []]
    ebit_path = e0 * np.cumprod(1.0 + growth)
    nopat = ebit_path * (1.0 - t)
    reinvestment = nopat * rr_path
    fcff = nopat - reinvestment
    last_ebit = float(ebit_path[-1]) if total else e0
    terminal_fcff = last_ebit * (1.0 + gn) * (1.0 - t_st) * (1.0 - rr_st)
    mask = domain_check(
        k_st <= gn, "stable_cost_of_capital must be greater than stable_growth"
    )
    terminal = float("nan") if mask is not None else terminal_fcff / (k_st - gn)
    columns = {
        "growth": growth,
        "ebit": ebit_path,
        "ebit_after_tax": nopat,
        "reinvestment_rate": rr_path,
        "reinvestment": reinvestment,
        "fcff": fcff,
    }
    flows = fcff if index is None else pd.Series(fcff, index=index)
    finite = math.isfinite(terminal)
    base = discount_cash_flows(
        flows, rates, terminal_value=terminal if finite else 0.0, columns=columns
    )
    value, pv_terminal = base.value, base.pv_terminal_value
    if not finite:
        value = pv_terminal = float("nan")
    return ValueDriversResult(
        value=value,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=terminal,
        pv_terminal_value=pv_terminal,
        projection=base.projection,
        high_growth=g_high,
        stable_growth=gn,
        stable_reinvestment_rate=rr_st,
        stable_cost_of_capital=k_st,
        terminal_fcff=terminal_fcff,
    )


# ---------------------------------------------------------------------------
# Sensitivity helpers (ch. 31)
# ---------------------------------------------------------------------------


def value_driver_sensitivity(
    valuation: Callable[..., Any],
    inputs: Mapping[str, Any],
    changes: Mapping[str, Sequence[Any]],
    *,
    mode: str = "add",
) -> pd.DataFrame:
    """Change in value when each driver changes and the others stay put.

    The one-at-a-time sensitivity analysis behind the book's figures 31.2,
    31.3 and 31.5: the valuation is rerun with one input changed at a time,
    and the table shows how far each lever moves the value.

    Parameters
    ----------
    valuation : callable
        Function called as ``valuation(**inputs)`` that returns a number or a
        result with a ``value`` attribute, for example
        :func:`firm_value_from_drivers`.
    inputs : mapping
        Base-case keyword arguments of ``valuation``.
    changes : mapping
        Input name to the sequence of changes to try.
    mode : {"add", "multiply", "replace"}, default "add"
        How a change applies: added to the base value (``0.10`` adds ten
        percentage points to a rate), as a relative change (``base * (1 +
        change)``) or as the new value itself. An integer input stays an
        integer when the changed value is whole, so a count such as
        ``n_years=5`` can be changed by ``0.2`` with ``mode="multiply"``
        (6 years); a fractional result is passed on as a float, which a
        model expecting a count rejects.

    Returns
    -------
    pandas.DataFrame
        Indexed by (``driver``, ``change``), with columns ``input_value``,
        ``value``, ``value_change`` and ``percent_change`` (relative to the
        base value, stored in ``attrs["base_value"]``).

    Raises
    ------
    ValueError
        If ``mode`` is unknown or a changed name is not among ``inputs``.

    See Also
    --------
    sensitivity_table : Two drivers at a time.
    firm_value_from_drivers : A valuation written in value drivers.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 31, "Ways of increasing value".

    Examples
    --------
    A firm earning 6 % on new investment with a 10 % cost of capital loses
    value when it reinvests more (box "less is more", ch. 31):

    >>> from investval.enhancement import (
    ...     firm_value_from_drivers,
    ...     value_driver_sensitivity,
    ... )
    >>> base = dict(
    ...     ebit=10.0,
    ...     tax_rate=0.0,
    ...     reinvestment_rate=0.5,
    ...     roc=0.06,
    ...     n_years=5,
    ...     cost_of_capital=0.10,
    ...     stable_growth=0.03,
    ...     stable_roc=0.06,
    ... )
    >>> table = value_driver_sensitivity(
    ...     firm_value_from_drivers, base, {"reinvestment_rate": [-0.2, 0.2]}
    ... )
    >>> table["percent_change"].round(4).tolist()
    [0.0582, -0.0635]
    """
    check_option(mode, "mode", ("add", "multiply", "replace"))
    unknown = sorted(set(changes) - set(inputs))
    if unknown:
        raise ValueError(f"unknown driver(s) {unknown}: not among the inputs")
    base_value = _value_of(valuation(**inputs))
    rows = []
    for name, deltas in changes.items():
        base = inputs[name]
        for delta in deltas:
            if mode == "add":
                new = base + delta
            elif mode == "multiply":
                new = base * (1.0 + delta)
            else:
                new = delta
            if (
                mode != "replace"
                and isinstance(base, numbers.Integral)
                and not isinstance(base, bool)
                and np.ndim(new) == 0
                and math.isclose(float(new), round(float(new)), rel_tol=1e-9)
            ):
                new = round(float(new))  # a count (n_years) stays a count
            value = _value_of(valuation(**{**inputs, name: new}))
            percent = value / base_value - 1.0 if base_value != 0.0 else float("nan")
            rows.append((name, delta, new, value, value - base_value, percent))
    table = pd.DataFrame(
        rows,
        columns=[
            "driver",
            "change",
            "input_value",
            "value",
            "value_change",
            "percent_change",
        ],
    ).set_index(["driver", "change"])
    table.attrs["base_value"] = base_value
    return table


def sensitivity_table(
    valuation: Callable[..., Any],
    inputs: Mapping[str, Any],
    rows: tuple[str, Sequence[Any]],
    columns: tuple[str, Sequence[Any]],
) -> pd.DataFrame:
    """Two-way table of values for two drivers at a time.

    Parameters
    ----------
    valuation : callable
        Function called as ``valuation(**inputs)`` that returns a number or a
        result with a ``value`` attribute.
    inputs : mapping
        Base-case keyword arguments of ``valuation``.
    rows : tuple of (str, sequence)
        Name of the driver along the rows and its values.
    columns : tuple of (str, sequence)
        Name of the driver along the columns and its values.

    Returns
    -------
    pandas.DataFrame
        Values, indexed by the row driver's values and with the column
        driver's values as columns (both axes named after the drivers).

    Raises
    ------
    ValueError
        If a driver is not among ``inputs``, or ``rows`` and ``columns`` name
        the same driver.

    See Also
    --------
    value_driver_sensitivity : One driver at a time.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 31, "Ways of increasing value".

    Examples
    --------
    >>> from investval.enhancement import firm_value_from_drivers, sensitivity_table
    >>> base = dict(
    ...     ebit=100.0,
    ...     tax_rate=0.3,
    ...     reinvestment_rate=0.5,
    ...     roc=0.15,
    ...     n_years=5,
    ...     cost_of_capital=0.10,
    ...     stable_growth=0.03,
    ...     stable_roc=0.10,
    ... )
    >>> sensitivity_table(
    ...     firm_value_from_drivers,
    ...     base,
    ...     ("cost_of_capital", [0.09, 0.11]),
    ...     ("n_years", [5, 10]),
    ... ).round(1)
    n_years             5       10
    cost_of_capital
    0.09             952.8  1056.9
    0.11             696.6   752.6
    """
    row_name, row_values = rows
    column_name, column_values = columns
    for name in (row_name, column_name):
        if name not in inputs:
            raise ValueError(f"unknown driver {name!r}: not among the inputs")
    if row_name == column_name:
        raise ValueError(
            f"rows and columns must vary different drivers; got {row_name!r} twice"
        )
    data = [
        [
            _value_of(valuation(**{**inputs, row_name: rv, column_name: cv}))
            for cv in column_values
        ]
        for rv in row_values
    ]
    return pd.DataFrame(
        data,
        index=pd.Index(list(row_values), name=row_name),
        columns=pd.Index(list(column_values), name=column_name),
    )
