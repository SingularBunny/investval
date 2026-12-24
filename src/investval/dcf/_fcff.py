r"""Free cash flow to the firm models (book chapter 15).

The firm, rather than its equity, can be valued by discounting the cash
flows to all claimholders at the weighted average cost of capital (the
*cost of capital approach*). The cash flow to the firm is measured after
taxes and reinvestment and before any payment to lenders:

.. math::

    FCFF = EBIT (1 - t) - (\text{capex} - \text{depreciation})
    - \Delta WC = EBIT (1 - t)(1 - \text{reinvestment rate}),

or, adding up what the claimholders get,
:math:`FCFF = FCFE + \text{interest}(1 - t) + \text{principal repaid} -
\text{new debt} + \text{preferred dividends}` (:func:`fcff_from_fcfe`). The
tax benefit of interest is in the after-tax cost of debt, not in the cash
flow; adding it to both would count it twice.

The models mirror the equity models of chapters 13 and 14:

* :func:`fcff_stable` - a firm growing at a stable rate forever,
  :math:`V = FCFF_1 / (WACC - g_n)`;
* :func:`fcff_two_stage` and :func:`fcff_three_stage` - high growth, an
  optional transition, then stable growth, with the reinvestment rate tied
  to growth through the return on capital;
* :func:`fcff_n_stage` - year-by-year growth, tax rates, reinvestment rates
  and costs of capital; changing costs of capital are compounded year by
  year.

Each returns the value of the operating assets and, with cash, debt and the
number of shares, the bridge to the value of equity per share
(:class:`FCFFResult`). :func:`fcff_stable_fixed_point` solves the
circularity between market value weights and estimated values, and
:func:`net_debt_cost_of_debt` gives the cost of debt consistent with a
valuation on net debt.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 15,
   "Firm valuation: cost of capital and adjusted present value approaches".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._typing import FloatLike
from .._validation import (
    align_pandas,
    apply_mask,
    as_1d,
    domain_check,
    finalize,
    prepare,
)
from ..growth import _per_period, transition_path
from ._ddm import _count, _scalar, _stable_rate_from_return
from ._engine import DCFResult, discount_cash_flows

__all__ = [
    "FCFFFixedPointResult",
    "FCFFResult",
    "fcff_from_fcfe",
    "fcff_n_stage",
    "fcff_stable",
    "fcff_stable_fixed_point",
    "fcff_three_stage",
    "fcff_two_stage",
    "net_debt_cost_of_debt",
]


@dataclass(frozen=True, repr=False)
class FCFFResult(DCFResult):
    r"""Outcome of a multi-stage FCFF model.

    Attributes
    ----------
    value : float
        Value of the operating assets: present value of the forecast FCFF
        plus present value of the terminal value, both at the cost of
        capital. Cash and other non-operating assets are not included (see
        ``firm_value``).
    pv_cash_flows : float
        Present value of the FCFF of the forecast years.
    terminal_value : float
        Value of the operating assets at the end of the forecast,
        :math:`FCFF_{n+1} / (WACC_{st} - g_n)`.
    pv_terminal_value : float
        ``terminal_value`` discounted with the cumulative cost of capital.
    projection : pandas.DataFrame
        One row per forecast year: ``growth``, ``ebit``, ``tax_rate``,
        ``ebit_after_tax``, ``reinvestment_rate``, ``reinvestment``,
        ``fcff``, then ``cash_flow``, ``discount_rate`` (the cost of
        capital), ``discount_factor`` and ``present_value``.
    stable_growth : float
        Growth rate after the forecast.
    stable_reinvestment_rate : float
        Share of after-tax operating income reinvested in stable growth.
    stable_cost_of_capital : float
        Cost of capital after the forecast.
    stable_tax_rate : float
        Tax rate on operating income after the forecast.
    terminal_fcff : float
        FCFF of the first stable year, :math:`FCFF_{n+1}`.
    cash : float
        Cash, marketable securities and other non-operating assets added
        to the operating assets.
    debt : float
        Debt subtracted to get the value of equity (the debt used in the
        cost of capital, including the debt value of operating leases).
    firm_value : float
        ``value + cash``.
    equity_value : float
        ``firm_value - debt``.
    shares_outstanding : float
        Number of shares; ``nan`` when not given.
    value_per_share : float
        ``equity_value / shares_outstanding``; ``nan`` without shares.
    """

    stable_growth: float
    stable_reinvestment_rate: float
    stable_cost_of_capital: float
    stable_tax_rate: float
    terminal_fcff: float
    cash: float
    debt: float
    firm_value: float
    equity_value: float
    shares_outstanding: float
    value_per_share: float


@dataclass(frozen=True, repr=False)
class FCFFFixedPointResult(Result):
    """Outcome of :func:`fcff_stable_fixed_point`.

    Attributes
    ----------
    equity_value : float
        Value of equity at which the market value weights of the cost of
        capital and the estimated value agree.
    operating_asset_value : float
        Value of the operating assets at that cost of capital.
    firm_value : float
        ``operating_asset_value + cash``.
    cost_of_capital : float
        Cost of capital with the weights of the estimated equity and the
        debt.
    debt_to_capital : float
        ``debt / (debt + equity_value)``.
    """

    equity_value: float
    operating_asset_value: float
    firm_value: float
    cost_of_capital: float
    debt_to_capital: float


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def fcff_stable(
    next_fcff: FloatLike, cost_of_capital: FloatLike, stable_growth: FloatLike
) -> Any:
    r"""Value of the operating assets of a firm in stable growth.

    .. math::

        V_0 = \frac{FCFF_1}{WACC - g_n}.

    The growth rate must not exceed the growth rate of the economy (in the
    currency and the nominal or real terms of the cost of capital), and the
    firm must look like a stable firm: reinvestment consistent with growth,
    :math:`g_n / ROC` (so :math:`FCFF_1 = EBIT_1 (1 - t)(1 - g_n / ROC)`),
    a beta between 0.8 and 1.2. Because the cost of capital is lower than
    the cost of equity, the value is even more sensitive to growth than in
    an equity model: keep stable growth below the risk-free rate.

    Parameters
    ----------
    next_fcff : float, array_like or pandas object
        Free cash flow to the firm expected next year.
    cost_of_capital : float, array_like or pandas object
        Weighted average cost of capital of the stable firm.
    stable_growth : float, array_like or pandas object
        Perpetual growth rate of FCFF; must be below the cost of capital.

    Returns
    -------
    float, ndarray or pandas object
        Value of the operating assets. Add cash and non-operating assets
        for the value of the firm and subtract debt for the value of equity.

    Raises
    ------
    ValueError
        If ``cost_of_capital <= stable_growth`` and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    fcff_two_stage : High growth first.
    investval.dcf.terminal_value_from_earnings : The same value from
        after-tax operating income and the return on capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Stable growth firm".

    Examples
    --------
    Telesp (book illustration 15.1), BR millions: 2010 FCFF of 1617 growing
    5.46 %, cost of capital 12.05 %. The book prints BR25 901 million (from
    unrounded inputs):

    >>> from investval.dcf import fcff_stable
    >>> round(fcff_stable(1617.0 * 1.0546, 0.1205, 0.0546))
    25877
    """
    f1, kc, g = prepare(next_fcff, cost_of_capital, stable_growth)
    mask = domain_check(kc <= g, "cost_of_capital must be greater than stable_growth")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = f1 / (kc - g)
    return finalize(apply_mask(result, mask))


def fcff_from_fcfe(
    fcfe: FloatLike,
    interest_expense: FloatLike,
    tax_rate: FloatLike,
    net_borrowing: FloatLike,
    *,
    preferred_dividends: FloatLike = 0.0,
) -> Any:
    r"""Free cash flow to the firm as the sum of the claimholders' cash flows.

    .. math::

        FCFF = FCFE + \text{interest}(1 - t) - (\text{new debt} -
        \text{principal repaid}) + \text{preferred dividends}.

    The direct route, :math:`EBIT (1 - t) - (\text{capex} -
    \text{depreciation}) - \Delta WC`, is
    :func:`investval.cashflows.fcff`; both give the same number when the
    inputs are consistent.

    Parameters
    ----------
    fcfe : float, array_like or pandas object
        Free cash flow to equity (or dividends, for the cash actually paid
        to stockholders).
    interest_expense : float, array_like or pandas object
        Interest expense.
    tax_rate : float, array_like or pandas object
        Marginal tax rate on the interest.
    net_borrowing : float, array_like or pandas object
        New debt issued minus principal repaid.
    preferred_dividends : float, array_like or pandas object, default 0.0
        Dividends on preferred stock.

    Returns
    -------
    float, ndarray or pandas object
        Free cash flow to the firm.

    See Also
    --------
    investval.cashflows.fcff : FCFF from operating income.
    investval.dcf.fcfe : The reverse direction.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Free cash flow to the firm".

    Examples
    --------
    The zero-growth firm of the book (ch. 15, box on firm and equity
    valuation): net income (= FCFE) $83.202 million, interest $28 million
    at a 40 % tax rate, no new debt. FCFF equals EBIT (1 - t) =
    166.67 x 0.6:

    >>> from investval.dcf import fcff_from_fcfe
    >>> round(fcff_from_fcfe(83.202, 28.0, 0.40, 0.0), 3)
    100.002
    """
    f, i, t, b, p = prepare(
        fcfe, interest_expense, tax_rate, net_borrowing, preferred_dividends
    )
    return finalize(f + i * (1.0 - t) - b + p)


def net_debt_cost_of_debt(
    cost_of_debt: FloatLike,
    debt: FloatLike,
    cash: FloatLike,
    riskfree_rate: FloatLike,
) -> Any:
    r"""Pre-tax cost of debt for a valuation on net debt.

    A firm's lenders set its cost of debt knowing how much cash it holds.
    Valuing the firm on net debt splits it into a cash business financed
    entirely with riskless debt and an operating business financed with the
    rest, which must therefore cost more than the firm's observed cost of
    debt:

    .. math::

        k_{d, net} = \frac{k_d D - r_f \, C}{D - C}.

    Parameters
    ----------
    cost_of_debt : float, array_like or pandas object
        Pre-tax cost of the gross debt.
    debt : float, array_like or pandas object
        Gross debt.
    cash : float, array_like or pandas object
        Cash netted against the debt; must be below ``debt`` (with more
        cash than debt, set net debt to zero and treat the excess cash as
        in a gross-debt valuation).
    riskfree_rate : float, array_like or pandas object
        Rate earned on the cash.

    Returns
    -------
    float, ndarray or pandas object
        Cost of the net debt.

    Raises
    ------
    ValueError
        If ``cash >= debt`` and the ``invalid`` option is ``"raise"``.

    Notes
    -----
    The book recommends gross debt: net debt can be negative, and keeping a
    net debt ratio stable in a growing firm requires growing cash balances.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, box "Net debt versus gross debt".

    Examples
    --------
    $400 million of debt at 7 % (5 % risk-free rate plus a 2 % spread) and
    $200 million of cash (book, ch. 15):

    >>> from investval.dcf import net_debt_cost_of_debt
    >>> round(net_debt_cost_of_debt(0.07, 400.0, 200.0, 0.05), 4)
    0.09
    """
    kd, d, c, rf = prepare(cost_of_debt, debt, cash, riskfree_rate)
    mask = domain_check(c >= d, "cash must be less than debt for a net debt valuation")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (kd * d - rf * c) / (d - c)
    return finalize(apply_mask(result, mask))


def fcff_stable_fixed_point(
    next_fcff: float,
    cost_of_equity: float,
    cost_of_debt: float,
    tax_rate: float,
    debt: float,
    stable_growth: float,
    *,
    cash: float = 0.0,
) -> FCFFFixedPointResult:
    r"""Stable FCFF value with cost of capital weights equal to the estimated values.

    The cost of capital is computed with market value weights and then
    used to estimate values that may differ from them. The book removes the
    inconsistency by recomputing the weights with the estimated equity
    value until the two agree. This function solves for that fixed point
    directly: the equity value :math:`E` such that

    .. math::

        E = \frac{FCFF_1}{WACC(E) - g_n} + C - D, \quad
        WACC(E) = k_e \frac{E}{D + E} + k_d (1 - t) \frac{D}{D + E},

    with the cost of equity held fixed, as in the book's iteration. The
    condition is a quadratic in :math:`D + E`; the answer is its larger root
    at which the equity value is positive and the cost of capital exceeds
    the growth rate (multiplying out the denominator adds a spurious root
    where :math:`WACC(E) = g_n`, which is discarded). A ``nan`` input is
    missing: the result is ``nan`` without an error or a warning.

    Parameters
    ----------
    next_fcff : float
        FCFF expected next year.
    cost_of_equity : float
        Cost of equity (held fixed).
    cost_of_debt : float
        Pre-tax cost of debt.
    tax_rate : float
        Marginal tax rate.
    debt : float
        Market value of debt (held fixed).
    stable_growth : float
        Perpetual growth rate.
    cash : float, default 0.0
        Cash and non-operating assets added to the operating assets.

    Returns
    -------
    FCFFFixedPointResult
        Equity value, operating assets, firm value, cost of capital and the
        debt-to-capital ratio at the fixed point.

    Raises
    ------
    ValueError
        If no positive equity value satisfies the condition (or the cost of
        capital at it is not above growth) and the ``invalid`` option is
        ``"raise"``.
    TypeError
        If an input is not a scalar.

    See Also
    --------
    fcff_stable : The value at given weights.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, box "Market value weights, cost of capital and circular
       reasoning".

    Examples
    --------
    Telesp (book illustration 15.1): next year's FCFF BR1705.1 million,
    cost of equity 13.4 %, debt BR5519 million at 9.5 % before a 30 % tax,
    growth 5.46 %, cash BR1557 million. The book's iteration converges to
    BR21 946 million (from slightly different unrounded inputs):

    >>> from investval.dcf import fcff_stable_fixed_point
    >>> res = fcff_stable_fixed_point(
    ...     1705.09, 0.134, 0.095, 0.30, 5519.0, 0.054608, cash=1557.0
    ... )
    >>> round(res.equity_value), round(res.debt_to_capital, 4)
    (21941, 0.201)
    """
    f = _scalar(next_fcff, "next_fcff")
    ke = _scalar(cost_of_equity, "cost_of_equity")
    kd = _scalar(cost_of_debt, "cost_of_debt") * (1.0 - _scalar(tax_rate, "tax_rate"))
    d = _scalar(debt, "debt")
    g = _scalar(stable_growth, "stable_growth")
    c = _scalar(cash, "cash")
    nan = float("nan")
    missing = FCFFFixedPointResult(nan, nan, nan, nan, nan)
    if any(math.isnan(x) for x in (f, ke, kd, d, g, c)):
        return missing
    # Solve in units of the largest amount, so that huge inputs do not
    # overflow the quadratic: (X - C)((ke - g) X - (ke - kd') D) = F X with
    # X = (D + E) / scale.
    scale = max(abs(f), abs(d), abs(c))
    if not (math.isfinite(scale) and scale > 0.0):
        scale = 1.0
    fs, ds, cs = f / scale, d / scale, c / scale
    a = ke - g
    b = -((ke - kd) * ds + a * cs + fs)
    q = (ke - kd) * ds * cs
    disc = b * b - 4.0 * a * q
    roots: list[float] = []
    if a > 0.0 and disc >= 0.0:
        root = math.sqrt(disc)
        roots = sorted({(-b + root) / (2.0 * a), (-b - root) / (2.0 * a)}, reverse=True)
    for x in roots:
        if not (math.isfinite(x) and x > ds and x > 0.0):
            continue
        weight = ds / x
        kc = ke * (1.0 - weight) + kd * weight
        if kc <= g:
            continue
        operating = fs / (kc - g)
        # Discard the spurious root of the multiplied-out condition (a loose
        # tolerance: near a double root the roots lose half their digits).
        if not math.isclose(operating, x - cs, rel_tol=1e-6, abs_tol=1e-12):
            continue
        return FCFFFixedPointResult(
            equity_value=(operating + cs - ds) * scale,
            operating_asset_value=operating * scale,
            firm_value=(operating + cs) * scale,
            cost_of_capital=kc,
            debt_to_capital=weight,
        )
    domain_check(
        True,
        "no positive equity value is consistent with the cost of capital weights",
    )
    return missing


# ---------------------------------------------------------------------------
# Multi-stage models
# ---------------------------------------------------------------------------


def _shares(shares_outstanding: Any) -> float:
    if shares_outstanding is None:
        return float("nan")
    n = _scalar(shares_outstanding, "shares_outstanding")
    if domain_check(n <= 0.0, "shares_outstanding must be positive") is not None:
        return float("nan")
    return n


def _fcff_result(
    ebit: np.ndarray,
    tax: np.ndarray,
    reinvestment_rate: np.ndarray,
    growth: np.ndarray,
    rates: np.ndarray,
    index: Any,
    terminal_fcff: float,
    stable: dict[str, float],
    cash: float,
    debt: float,
    shares: float,
) -> FCFFResult:
    """Discount a projected FCFF path and assemble the result."""
    after_tax = ebit * (1.0 - tax)
    reinvestment = after_tax * reinvestment_rate
    flows = after_tax - reinvestment
    kc_st, gn = stable["cost_of_capital"], stable["growth"]
    mask = domain_check(
        kc_st <= gn, "stable_cost_of_capital must be greater than stable_growth"
    )
    terminal = float("nan") if mask is not None else terminal_fcff / (kc_st - gn)
    columns = {
        "growth": growth,
        "ebit": ebit,
        "tax_rate": tax,
        "ebit_after_tax": after_tax,
        "reinvestment_rate": reinvestment_rate,
        "reinvestment": reinvestment,
        "fcff": flows,
    }
    cash_flows = flows if index is None else pd.Series(flows, index=index)
    finite = bool(np.isfinite(terminal))
    base = discount_cash_flows(
        cash_flows, rates, terminal_value=terminal if finite else 0.0, columns=columns
    )
    value, pv_tv = base.value, base.pv_terminal_value
    if not finite:
        value = pv_tv = terminal = float("nan")
    firm = value + cash
    equity = firm - debt
    return FCFFResult(
        value=value,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=terminal,
        pv_terminal_value=pv_tv,
        projection=base.projection,
        stable_growth=gn,
        stable_reinvestment_rate=stable["reinvestment_rate"],
        stable_cost_of_capital=kc_st,
        stable_tax_rate=stable["tax_rate"],
        terminal_fcff=terminal_fcff,
        cash=cash,
        debt=debt,
        firm_value=firm,
        equity_value=equity,
        shares_outstanding=shares,
        value_per_share=equity / shares,
    )


def _last(values: np.ndarray, given: Any, fallback: Any, name: str) -> float:
    """Stable input: given, else the last forecast year's, else the scalar."""
    if given is not None:
        return _scalar(given, name)
    if values.size:
        return float(values[-1])
    if np.ndim(fallback) == 0 and not isinstance(fallback, pd.Series):
        return float(fallback)
    raise ValueError(f"{name} is required without forecast years")


def fcff_n_stage(
    base_ebit: float,
    tax_rate: Any,
    growth: Any,
    reinvestment_rate: Any,
    cost_of_capital: Any,
    stable_growth: float,
    *,
    stable_reinvestment_rate: float | None = None,
    stable_roc: float | None = None,
    stable_cost_of_capital: float | None = None,
    stable_tax_rate: float | None = None,
    cash: float = 0.0,
    debt: float = 0.0,
    shares_outstanding: float | None = None,
) -> FCFFResult:
    r"""FCFF model with year-by-year growth, taxes, reinvestment and cost of capital.

    Operating income grows along the given path; the FCFF of each year is
    :math:`EBIT_t (1 - t_t)(1 - RR_t)`; after the last year it grows at the
    stable rate forever. Changing costs of capital are compounded:

    .. math::

        V_0 = \sum_{t=1}^{n} \frac{FCFF_t}{\prod_{i=1}^{t} (1 + WACC_i)}
        + \frac{FCFF_{n+1} / (WACC_{st} - g_n)}{\prod_{i=1}^{n}
        (1 + WACC_i)},

    with :math:`FCFF_{n+1} = EBIT_n (1 + g_n)(1 - t_{st})(1 - RR_{st})`.
    Reinvestment rates above one give negative FCFF (the firm raises
    capital); the dilution is already in the value.

    Per-year inputs given as Series are matched by label, as pandas
    arithmetic does (an outer join): a year missing from one of them gives
    ``nan`` for that year and for the value. Lists and arrays are matched
    by position.

    Parameters
    ----------
    base_ebit : float
        Operating income of the current year (adjusted for leases and R&D
        if they are treated as capital).
    tax_rate : float, array_like or pandas.Series
        Tax rate on operating income in each forecast year (effective
        rates are acceptable early on; use the marginal rate in stable
        growth).
    growth : array_like or pandas.Series
        Growth rate of operating income in each forecast year; a Series
        index labels the projection.
    reinvestment_rate : float, array_like or pandas.Series
        Share of after-tax operating income reinvested in each year, net
        capital expenditure plus the change in working capital over
        :math:`EBIT (1 - t)`.
    cost_of_capital : float, array_like or pandas.Series
        Cost of capital of each forecast year.
    stable_growth : float
        Growth rate after the forecast.
    stable_reinvestment_rate : float, optional
        Reinvestment rate in stable growth. Give this or ``stable_roc``.
    stable_roc : float, optional
        Return on capital on new investments in stable growth; sets the
        reinvestment rate to :math:`g_n / ROC` (the book often sets it to the
        stable cost of capital: growth then adds no value).
    stable_cost_of_capital : float, optional
        Cost of capital after the forecast; defaults to the last year's.
    stable_tax_rate : float, optional
        Tax rate in stable growth (the marginal rate); defaults to the last
        year's.
    cash : float, default 0.0
        Cash, marketable securities and other non-operating assets added to
        the operating assets.
    debt : float, default 0.0
        Debt subtracted for the value of equity (the debt of the cost of
        capital, including lease debt).
    shares_outstanding : float, optional
        Number of shares, for the value per share.

    Returns
    -------
    FCFFResult
        Value of the operating assets, the bridge to equity value per share
        and the year-by-year projection.

    Raises
    ------
    ValueError
        If not exactly one stable reinvestment input is given, a per-year
        input has the wrong length, or (``invalid`` option ``"raise"``) the
        stable cost of capital is not above the stable growth rate, the
        stable ROC is not positive or the number of shares is not positive.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    fcff_two_stage, fcff_three_stage : Common growth patterns.
    investval.dcf.fcfe_n_stage : The equity counterpart.

    Notes
    -----
    The timing follows the book's illustrations: the income of year 1 is
    the base year's grown at :math:`g_1`, and each year reinvests the
    share its own growth needs, :math:`RR_t = g_t / ROC_t`. With a return
    on capital equal to the cost of capital :math:`k` in every year, a
    two-stage model is worth

    .. math::

        V_0 = \frac{EBIT_0 (1 - t)}{k}
        \left[(1 + g) + (g_n - g) \left(\frac{1 + g}{1 + k}\right)^n\right],

    which is next year's after-tax operating income capitalised at the cost
    of capital, :math:`EBIT_1 (1 - t) / k`, when :math:`g = g_n`: growth
    after the first year adds no value. The first year's growth was paid
    for by the base year's reinvestment, and when :math:`g \ne g_n` the
    last high-growth year reinvests for :math:`g` while income grows at
    :math:`g_n` the year after, which leaves the small second term.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "General version of the FCFF model".

    Examples
    --------
    >>> from investval.dcf import fcff_n_stage
    >>> res = fcff_n_stage(
    ...     100.0,
    ...     0.25,
    ...     [0.10, 0.08],
    ...     0.4,
    ...     0.09,
    ...     0.03,
    ...     stable_reinvestment_rate=0.2,
    ... )
    >>> res.projection["fcff"].round(2).tolist()
    [49.5, 53.46]
    >>> round(res.value, 2)
    1120.32
    """
    ebit0 = _scalar(base_ebit, "base_ebit")
    # Per-year Series are paired by label, never by position.
    growth, tax_rate, reinvestment_rate, cost_of_capital = align_pandas(
        growth, tax_rate, reinvestment_rate, cost_of_capital
    )
    g, index = as_1d(growth, "growth")
    n = g.size
    tax = _per_period(tax_rate, n, "tax_rate")
    rr = _per_period(reinvestment_rate, n, "reinvestment_rate")
    kc = _per_period(cost_of_capital, n, "cost_of_capital")
    gn = _scalar(stable_growth, "stable_growth")
    rr_st = _stable_rate_from_return(
        gn,
        stable_reinvestment_rate,
        stable_roc,
        ("stable_reinvestment_rate", "stable_roc"),
        payout=False,
    )
    kc_st = _last(kc, stable_cost_of_capital, cost_of_capital, "stable_cost_of_capital")
    t_st = _last(tax, stable_tax_rate, tax_rate, "stable_tax_rate")
    ebit = ebit0 * np.cumprod(1.0 + g)
    ebit_next = (float(ebit[-1]) if n else ebit0) * (1.0 + gn)
    terminal_fcff = ebit_next * (1.0 - t_st) * (1.0 - rr_st)
    return _fcff_result(
        ebit,
        tax,
        rr,
        g,
        kc,
        index,
        terminal_fcff,
        {
            "growth": gn,
            "reinvestment_rate": rr_st,
            "cost_of_capital": kc_st,
            "tax_rate": t_st,
        },
        _scalar(cash, "cash"),
        _scalar(debt, "debt"),
        _shares(shares_outstanding),
    )


def _high_growth_reinvestment(growth: float, rate: Any, roc: Any) -> float:
    """Reinvestment rate of the high-growth period: given, or g / ROC."""
    if (rate is None) == (roc is None):
        raise ValueError("give exactly one of reinvestment_rate and roc")
    if rate is not None:
        return _scalar(rate, "reinvestment_rate")
    r = _scalar(roc, "roc")
    if domain_check(r <= 0.0, "roc must be positive") is not None:
        return float("nan")
    return growth / r


def fcff_two_stage(
    base_ebit: float,
    tax_rate: float,
    high_growth: float,
    n_years: int,
    cost_of_capital: float,
    stable_growth: float,
    *,
    reinvestment_rate: float | None = None,
    roc: float | None = None,
    stable_reinvestment_rate: float | None = None,
    stable_roc: float | None = None,
    stable_cost_of_capital: float | None = None,
    stable_tax_rate: float | None = None,
    cash: float = 0.0,
    debt: float = 0.0,
    shares_outstanding: float | None = None,
) -> FCFFResult:
    r"""Two-stage FCFF model.

    Operating income grows at a high rate for *n* years with a constant
    reinvestment rate and cost of capital, then at a stable rate forever.
    Growth and reinvestment are tied through the return on capital,
    :math:`g = RR \times ROC`: give the reinvestment rate or the return on
    capital of the high-growth period. The terminal value rests on the
    reinvestment stable growth requires, :math:`g_n / ROC_{st}`, not on the
    high-growth reinvestment.

    Parameters
    ----------
    base_ebit : float
        Operating income of the current year.
    tax_rate : float
        Tax rate on operating income in the high-growth period.
    high_growth : float
        Growth rate of operating income in the high-growth period.
    n_years : int
        Length of the high-growth period; 0 gives the stable model.
    cost_of_capital : float
        Cost of capital in the high-growth period.
    stable_growth : float
        Growth rate after year *n*.
    reinvestment_rate : float, optional
        Reinvestment rate in the high-growth period. Give this or ``roc``.
    roc : float, optional
        Return on capital in the high-growth period; sets the reinvestment
        rate to :math:`g / ROC`.
    stable_reinvestment_rate : float, optional
        Reinvestment rate in stable growth. Give this or ``stable_roc``.
    stable_roc : float, optional
        Return on capital in stable growth; reinvestment :math:`g_n / ROC`.
    stable_cost_of_capital : float, optional
        Cost of capital in stable growth; defaults to ``cost_of_capital``.
    stable_tax_rate : float, optional
        Tax rate in stable growth; defaults to ``tax_rate``.
    cash : float, default 0.0
        Cash and non-operating assets added to the operating assets.
    debt : float, default 0.0
        Debt subtracted for the value of equity.
    shares_outstanding : float, optional
        Number of shares, for the value per share.

    Returns
    -------
    FCFFResult
        Value of the operating assets, the bridge to equity value per share
        and the year-by-year projection.

    Raises
    ------
    ValueError
        If the reinvestment inputs are missing or inconsistent, or
        (``invalid`` option ``"raise"``) the stable cost of capital is not
        above the stable growth rate.
    TypeError
        If ``n_years`` is not an integer or another input is an array.

    See Also
    --------
    fcff_three_stage : Gradual transition to stable growth.
    fcff_n_stage : Year-by-year inputs.
    investval.dcf.fcfe_two_stage : The equity counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "General version of the FCFF model" (illustration 15.2).

    Examples
    --------
    Target (book illustration 15.2), $ millions: lease-adjusted EBIT of
    $5346 million taxed at 35 %; for five years 40 % reinvested at a
    10.7535 % return on capital (4.30 % growth) and a 6.7352 % cost of
    capital (both printed rounded); then 3 % growth with a return on capital
    equal to the cost of capital; cash $1712 million, debt with leases
    $18 162 million, 689.13 million shares. The book prints a terminal value
    of $65 597 million, equity of $40 636 million and $58.97 per share:

    >>> from investval.dcf import fcff_two_stage
    >>> res = fcff_two_stage(
    ...     5346.0,
    ...     0.35,
    ...     0.40 * 0.10753543,
    ...     5,
    ...     0.0673519,
    ...     0.03,
    ...     reinvestment_rate=0.40,
    ...     stable_roc=0.0673519,
    ...     cash=1712.0,
    ...     debt=18_162.0,
    ...     shares_outstanding=689.13,
    ... )
    >>> (
    ...     round(res.terminal_value),
    ...     round(res.equity_value),
    ...     round(res.value_per_share, 2),
    ... )
    (65597, 40635, 58.97)
    """
    n = _count(n_years, "n_years")
    g = _scalar(high_growth, "high_growth")
    rr = _high_growth_reinvestment(g, reinvestment_rate, roc)
    kc = _scalar(cost_of_capital, "cost_of_capital")
    t = _scalar(tax_rate, "tax_rate")
    return fcff_n_stage(
        base_ebit,
        np.full(n, t),
        np.full(n, g),
        np.full(n, rr),
        np.full(n, kc),
        stable_growth,
        stable_reinvestment_rate=stable_reinvestment_rate,
        stable_roc=stable_roc,
        stable_cost_of_capital=kc
        if stable_cost_of_capital is None
        else stable_cost_of_capital,
        stable_tax_rate=t if stable_tax_rate is None else stable_tax_rate,
        cash=cash,
        debt=debt,
        shares_outstanding=shares_outstanding,
    )


def fcff_three_stage(
    base_ebit: float,
    tax_rate: float,
    high_growth: float,
    n_years: int,
    n_transition_years: int,
    cost_of_capital: float,
    stable_growth: float,
    *,
    reinvestment_rate: float | None = None,
    roc: float | None = None,
    stable_reinvestment_rate: float | None = None,
    stable_roc: float | None = None,
    stable_cost_of_capital: float | None = None,
    stable_tax_rate: float | None = None,
    cash: float = 0.0,
    debt: float = 0.0,
    shares_outstanding: float | None = None,
) -> FCFFResult:
    r"""Three-stage FCFF model.

    High growth for ``n_years`` with a constant reinvestment rate and cost
    of capital; a transition of ``n_transition_years`` in which growth, the
    reinvestment rate and the cost of capital move in equal steps to their
    stable values (reached in the last transition year); then stable growth
    forever. The changing cost of capital is compounded year by year. The
    tax rate stays at ``tax_rate`` until the stable period, where
    ``stable_tax_rate`` applies, as in the book's Amgen valuation; pass a
    tax path to :func:`fcff_n_stage` for anything else.

    Parameters
    ----------
    base_ebit : float
        Operating income of the current year.
    tax_rate : float
        Tax rate on operating income in the high-growth and transition
        periods.
    high_growth : float
        Growth rate of operating income in the high-growth period.
    n_years : int
        Length of the high-growth period.
    n_transition_years : int
        Length of the transition; 0 gives the two-stage model.
    cost_of_capital : float
        Cost of capital in the high-growth period.
    stable_growth : float
        Growth rate reached at the end of the transition.
    reinvestment_rate : float, optional
        Reinvestment rate in the high-growth period. Give this or ``roc``.
    roc : float, optional
        Return on capital in the high-growth period; reinvestment
        :math:`g / ROC`.
    stable_reinvestment_rate : float, optional
        Reinvestment rate in stable growth. Give this or ``stable_roc``.
    stable_roc : float, optional
        Return on capital in stable growth; reinvestment :math:`g_n / ROC`.
    stable_cost_of_capital : float, optional
        Cost of capital in stable growth; defaults to ``cost_of_capital``.
    stable_tax_rate : float, optional
        Tax rate in stable growth; defaults to ``tax_rate``.
    cash : float, default 0.0
        Cash and non-operating assets added to the operating assets.
    debt : float, default 0.0
        Debt subtracted for the value of equity.
    shares_outstanding : float, optional
        Number of shares, for the value per share.

    Returns
    -------
    FCFFResult
        Value of the operating assets, the bridge to equity value per share
        and the projection over the high-growth and transition years.

    Raises
    ------
    ValueError
        If the reinvestment inputs are missing or inconsistent, a length is
        negative, or (``invalid`` option ``"raise"``) the stable cost of
        capital is not above the stable growth rate.
    TypeError
        If a length is not an integer or another input is an array.

    See Also
    --------
    fcff_two_stage : Abrupt drop to stable growth.
    investval.dcf.fcfe_three_stage : The equity counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "General version of the FCFF model" (illustration 15.3).

    Examples
    --------
    Amgen in March 2009 (book illustration 15.3), $ millions: R&D-adjusted
    EBIT (1 - t) of $5811 million at a 20 % tax rate, 5.86 % growth for five
    years with 34.13 % reinvested at an 11.23 % cost of capital, a five-year
    transition to 3 % growth, a 10 % return on capital and an 8.23 % cost of
    capital, a 35 % tax rate in stable growth; cash $9552 million and debt
    $9714 million. The book prints $69 598 million of operating assets and
    $69 436 million of equity:

    >>> from investval.dcf import fcff_three_stage
    >>> res = fcff_three_stage(
    ...     5811.0 / 0.80,
    ...     0.20,
    ...     0.0586,
    ...     5,
    ...     5,
    ...     0.1123,
    ...     0.03,
    ...     reinvestment_rate=0.3413,
    ...     stable_roc=0.10,
    ...     stable_cost_of_capital=0.0823,
    ...     stable_tax_rate=0.35,
    ...     cash=9552.0,
    ...     debt=9714.0,
    ... )
    >>> round(res.value), round(res.equity_value)
    (69599, 69437)
    """
    n1 = _count(n_years, "n_years")
    n2 = _count(n_transition_years, "n_transition_years")
    g = _scalar(high_growth, "high_growth")
    gn = _scalar(stable_growth, "stable_growth")
    rr = _high_growth_reinvestment(g, reinvestment_rate, roc)
    rr_st = _stable_rate_from_return(
        gn,
        stable_reinvestment_rate,
        stable_roc,
        ("stable_reinvestment_rate", "stable_roc"),
        payout=False,
    )
    kc = _scalar(cost_of_capital, "cost_of_capital")
    kc_st = (
        kc
        if stable_cost_of_capital is None
        else _scalar(stable_cost_of_capital, "stable_cost_of_capital")
    )
    t = _scalar(tax_rate, "tax_rate")

    def path(high: float, stable: float) -> np.ndarray:
        transition = transition_path(high, stable, n2) if n2 else np.empty(0)
        return np.concatenate((np.full(n1, high), transition))

    return fcff_n_stage(
        base_ebit,
        np.full(n1 + n2, t),
        path(g, gn),
        path(rr, rr_st),
        path(kc, kc_st),
        gn,
        stable_reinvestment_rate=rr_st,
        stable_cost_of_capital=kc_st,
        stable_tax_rate=t if stable_tax_rate is None else stable_tax_rate,
        cash=cash,
        debt=debt,
        shares_outstanding=shares_outstanding,
    )
