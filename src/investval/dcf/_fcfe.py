r"""Free cash flow to equity discount models (book chapter 14).

Free cash flow to equity (FCFE) is what is left for equity investors after
reinvestment and debt flows:

.. math::

    FCFE = \text{net income} - (\text{capex} - \text{depreciation})
    - \Delta \text{working capital} + (\text{new debt} - \text{debt repaid}),

or, when a fixed share :math:`\delta` of reinvestment is financed with debt,
:math:`FCFE = NI - (1 - \delta)(\text{capex} - \text{depreciation}) -
(1 - \delta) \Delta WC` (:func:`fcfe`). Discounting FCFE instead of
dividends values what a firm *could* pay out, which matters for firms that
hoard cash or pay out more than they can afford.

The models mirror the dividend discount models: :func:`fcfe_stable`,
:func:`fcfe_two_stage`, :func:`fcfe_three_stage` (the book's "E model") and
the general :func:`fcfe_n_stage`. Growth comes from the equity reinvestment
rate and the non-cash return on equity (:func:`noncash_roe`); cash is valued
separately and added to the value of the operating assets.
:func:`cash_to_fcfe_ratio` compares what a firm returns with what it could
return.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 14,
   "Free cash flow to equity discount models".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .._typing import FloatLike
from .._validation import (
    align_periods,
    apply_mask,
    as_1d,
    domain_check,
    finalize,
    prepare,
)
from ..growth import _per_period, _ratio, transition_path
from ._ddm import (
    _count,
    _discount_equity_flows,
    _scalar,
    _stable_cost,
    _stable_rate_from_return,
)
from ._engine import DCFResult

__all__ = [
    "FCFEResult",
    "cash_to_fcfe_ratio",
    "fcfe",
    "fcfe_n_stage",
    "fcfe_stable",
    "fcfe_three_stage",
    "fcfe_two_stage",
    "noncash_roe",
]


@dataclass(frozen=True, repr=False)
class FCFEResult(DCFResult):
    r"""Outcome of a multi-stage FCFE model.

    Attributes
    ----------
    value : float
        Value of the equity in the operating assets: present value of the
        forecast FCFE plus present value of the terminal value. Cash is not
        included (see ``equity_value``).
    pv_cash_flows : float
        Present value of the FCFE of the forecast years.
    terminal_value : float
        Value of equity at the end of the forecast,
        :math:`FCFE_{n+1} / (k_{e,st} - g_n)`.
    pv_terminal_value : float
        ``terminal_value`` discounted with the cumulative cost of equity.
    projection : pandas.DataFrame
        One row per forecast year: ``growth``, ``net_income`` (then
        ``capex``, ``depreciation`` and ``change_in_working_capital`` when
        they are modelled), ``equity_reinvestment_rate``,
        ``equity_reinvestment``, ``fcfe``, then ``cash_flow``,
        ``discount_rate`` (the cost of equity), ``discount_factor`` and
        ``present_value``.
    stable_growth : float
        Growth rate after the forecast.
    stable_equity_reinvestment_rate : float
        Share of net income reinvested in stable growth.
    stable_cost_of_equity : float
        Cost of equity after the forecast.
    terminal_fcfe : float
        FCFE of the first stable year, :math:`FCFE_{n+1}`.
    cash : float
        Cash and marketable securities added to the value.
    equity_value : float
        ``value + cash``.
    """

    stable_growth: float
    stable_equity_reinvestment_rate: float
    stable_cost_of_equity: float
    terminal_fcfe: float
    cash: float
    equity_value: float


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def fcfe(
    net_income: FloatLike,
    capex: FloatLike,
    depreciation: FloatLike,
    change_in_working_capital: FloatLike,
    net_borrowing: FloatLike | None = None,
    *,
    debt_ratio: FloatLike | None = None,
    preferred_dividends: FloatLike = 0.0,
) -> Any:
    r"""Free cash flow to equity.

    With the actual debt flows:

    .. math::

        FCFE = NI - (\text{capex} - \text{depreciation}) - \Delta WC
        + (\text{new debt} - \text{debt repaid}).

    With a target debt ratio :math:`\delta`, the share of net capital
    expenditure and working capital financed with debt (debt repayments
    being refinanced to keep the ratio):

    .. math::

        FCFE = NI - (1 - \delta)(\text{capex} - \text{depreciation})
        - (1 - \delta) \Delta WC.

    The second form uses a stable ratio and gives smoother cash flows; it is
    the natural choice for forecasts.

    Parameters
    ----------
    net_income : float, array_like or pandas object
        Net income.
    capex : float, array_like or pandas object
        Capital expenditure, including acquisitions.
    depreciation : float, array_like or pandas object
        Depreciation and amortisation.
    change_in_working_capital : float, array_like or pandas object
        Change in non-cash working capital.
    net_borrowing : float, array_like or pandas object, optional
        New debt issued minus debt repaid. Give this or ``debt_ratio``. Net
        new preferred stock, if any, belongs here as well.
    debt_ratio : float, array_like or pandas object, optional
        Share :math:`\delta` of reinvestment financed with debt (book
        value), including preferred stock; between 0 and 1.
    preferred_dividends : float, array_like or pandas object, default 0.0
        Preferred dividends, subtracted to get the cash flow to common
        equity.

    Returns
    -------
    float, ndarray or pandas object
        Free cash flow to equity.

    Raises
    ------
    ValueError
        If not exactly one of ``net_borrowing`` and ``debt_ratio`` is given,
        or ``debt_ratio`` is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    investval.growth.equity_reinvestment_rate : Reinvestment as a share of
        net income, :math:`1 - FCFE / NI`.
    fcfe_two_stage : Valuation with FCFE.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 14, "Free cash flows to equity".

    Examples
    --------
    Nestle in 2000 (book illustration 14.4), millions of Swiss francs:

    >>> from investval.dcf import fcfe
    >>> fcfe(5763.0, 5058.0, 3330.0, 368.0, 272.0)
    3939.0

    Disney in 2002 with 15.96 % of reinvestment financed by debt
    (illustration 14.1):

    >>> round(fcfe(1236.0, 3176.0, 1042.0, -59.0, debt_ratio=0.1596))
    -508
    """
    if (net_borrowing is None) == (debt_ratio is None):
        raise ValueError("give exactly one of net_borrowing and debt_ratio")
    ni, cx, dep, dwc, pref = prepare(
        net_income, capex, depreciation, change_in_working_capital, preferred_dividends
    )
    if net_borrowing is not None:
        (nb,) = prepare(net_borrowing)
        return finalize(ni - pref - (cx - dep) - dwc + nb)
    (d,) = prepare(debt_ratio)
    mask = domain_check((d < 0.0) | (d > 1.0), "debt_ratio must be between 0 and 1")
    result = ni - pref - (1.0 - d) * (cx - dep) - (1.0 - d) * dwc
    return finalize(apply_mask(result, mask))


def noncash_roe(
    net_income: FloatLike,
    interest_income: FloatLike,
    book_equity: FloatLike,
    cash: FloatLike,
) -> Any:
    r"""Return on equity of the non-cash (operating) assets.

    An FCFE valuation assumes that all FCFE is paid out, so no cash builds
    up; cash already on hand is valued separately and added at the end.
    Growth must then come from the operating assets only, and the return on
    equity that drives it excludes cash and the income from it:

    .. math::

        ROE_{non-cash} = \frac{NI - \text{after-tax interest income on cash}}
        {\text{book equity} - \text{cash}}.

    Parameters
    ----------
    net_income : float, array_like or pandas object
        Net income, including the interest income on cash.
    interest_income : float, array_like or pandas object
        After-tax income from cash and marketable securities.
    book_equity : float, array_like or pandas object
        Book value of equity (start of the year).
    cash : float, array_like or pandas object
        Cash and marketable securities; must be smaller than book equity.

    Returns
    -------
    float, ndarray or pandas object
        Non-cash return on equity.

    Raises
    ------
    ValueError
        If book equity does not exceed cash and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    investval.growth.fundamental_growth_net_income : Growth from this ROE.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 14, "Estimating growth in FCFE".

    Examples
    --------
    Coca-Cola in 2010 (book illustration 14.6), $ millions:

    >>> from investval.dcf import noncash_roe
    >>> round(noncash_roe(11809.0, 105.0, 25346.0, 7021.0), 4)
    0.6387
    """
    ni, ii, bv, c = prepare(net_income, interest_income, book_equity, cash)
    mask = domain_check(bv - c <= 0.0, "book_equity must be greater than cash")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (ni - ii) / (bv - c)
    return finalize(apply_mask(result, mask))


def cash_to_fcfe_ratio(
    dividends: FloatLike,
    buybacks: FloatLike,
    fcfe: FloatLike,
    *,
    aggregate: bool = False,
) -> Any:
    r"""Cash returned to stockholders as a share of free cash flow to equity.

    .. math::

        \frac{\text{dividends} + \text{buybacks}}{FCFE}.

    A ratio near one over time means the firm pays out what it can; well
    below one, it accumulates cash; well above one, it pays out more than it
    generates and draws on cash or issues securities. Dividend discount
    models undervalue firms in the first group and overvalue those in the
    last.

    Parameters
    ----------
    dividends : float, array_like or pandas object
        Dividends paid.
    buybacks : float, array_like or pandas object
        Stock bought back.
    fcfe : float, array_like or pandas object
        Free cash flow to equity; must be positive.
    aggregate : bool, default False
        Pool the periods (the last axis, the index of a Series) before
        dividing, the way the book compares the two over several years.

    Returns
    -------
    float, ndarray or pandas object
        Cash returned over FCFE.

    Raises
    ------
    ValueError
        If FCFE is not positive and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    fcfe : Free cash flow to equity.
    investval.dcf.modified_payout_ratio : Cash returned over net income.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 14, "Comparing payout ratios to FCFE".

    Examples
    --------
    >>> from investval.dcf import cash_to_fcfe_ratio
    >>> cash_to_fcfe_ratio(40.0, 20.0, 100.0)
    0.6
    """
    d, b, f = prepare(dividends, buybacks, fcfe)
    return _ratio(d + b, f, aggregate, "fcfe must be positive")


def fcfe_stable(
    next_fcfe: FloatLike, cost_of_equity: FloatLike, stable_growth: FloatLike
) -> Any:
    r"""Value of equity in a firm whose FCFE grows at a stable rate forever.

    .. math::

        P_0 = \frac{FCFE_1}{k_e - g_n}.

    The stable firm should reinvest consistently with its growth, an equity
    reinvestment rate of :math:`g_n / ROE` (so
    :math:`FCFE_1 = NI_0 (1 + g_n)(1 - g_n / ROE)`), and have a beta near
    one. For a firm that pays out its FCFE as dividends the value equals the
    Gordon model's.

    Parameters
    ----------
    next_fcfe : float, array_like or pandas object
        FCFE expected next year.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    stable_growth : float, array_like or pandas object
        Perpetual growth rate of FCFE; must be below the cost of equity.

    Returns
    -------
    float, ndarray or pandas object
        Value of equity in the operating assets (add cash separately if the
        FCFE excludes the income from it).

    Raises
    ------
    ValueError
        If ``cost_of_equity <= stable_growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    fcfe_two_stage : High growth first.
    investval.dcf.stable_reinvestment_rate : The reinvestment :math:`g / ROE`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 14, "Constant growth FCFE model".

    Examples
    --------
    Volkswagen (book illustration 14.2): non-cash net income of
    EUR 5,279 million growing 3 % with a 10 % ROE (reinvestment 30 %), cost
    of equity 9.2 %. The book prints EUR 61,392 million:

    >>> from investval.dcf import fcfe_stable
    >>> round(fcfe_stable(5279.0 * 1.03 * (1 - 0.30), 0.092, 0.03))
    61390
    """
    f1, ke, g = prepare(next_fcfe, cost_of_equity, stable_growth)
    mask = domain_check(ke <= g, "cost_of_equity must be greater than stable_growth")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = f1 / (ke - g)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Multi-stage models
# ---------------------------------------------------------------------------


def _fcfe_result(
    net_income: np.ndarray,
    reinvestment: np.ndarray,
    rates: np.ndarray,
    index: Any,
    terminal_fcfe: float,
    stable_reinvestment: float,
    stable_cost_of_equity: float,
    stable_growth: float,
    columns: dict[str, np.ndarray],
    cash: float,
) -> FCFEResult:
    """Discount a projected FCFE path and assemble the result."""
    flows = net_income - reinvestment
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(net_income != 0.0, reinvestment / net_income, np.nan)
    table = dict(columns)
    table.update(
        equity_reinvestment_rate=rate, equity_reinvestment=reinvestment, fcfe=flows
    )
    base = _discount_equity_flows(
        flows,
        rates,
        index,
        terminal_fcfe,
        stable_cost_of_equity,
        stable_growth,
        table,
    )
    return FCFEResult(
        value=base.value,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=base.terminal_value,
        pv_terminal_value=base.pv_terminal_value,
        projection=base.projection,
        stable_growth=stable_growth,
        stable_equity_reinvestment_rate=stable_reinvestment,
        stable_cost_of_equity=stable_cost_of_equity,
        terminal_fcfe=terminal_fcfe,
        cash=cash,
        equity_value=base.value + cash,
    )


def fcfe_n_stage(
    base_net_income: float,
    growth: Any,
    equity_reinvestment_rate: Any,
    cost_of_equity: Any,
    stable_growth: float,
    *,
    stable_equity_reinvestment_rate: float | None = None,
    stable_roe: float | None = None,
    stable_cost_of_equity: float | None = None,
    cash: float = 0.0,
) -> FCFEResult:
    r"""FCFE model with year-by-year growth, reinvestment and cost of equity.

    Net income grows along the given path and the FCFE of each year is net
    income times one minus the equity reinvestment rate; after the last year
    FCFE grows at the stable rate forever:

    .. math::

        P_0 = \sum_{t=1}^{n} \frac{NI_t (1 - RR_t)}{\prod_{i=1}^{t}
        (1 + k_{e,i})} + \frac{NI_n (1 + g_n)(1 - RR_{st})}{(k_{e,st} - g_n)
        \prod_{i=1}^{n} (1 + k_{e,i})}.

    Reinvestment rates above one give negative FCFE: the firm must raise
    equity, and the expected dilution is already in the value.

    Parameters
    ----------
    base_net_income : float
        Net income (or EPS) of the current year, excluding income from cash
        when cash is added separately.
    growth : array_like or pandas.Series
        Growth rate of net income in each forecast year; a Series index
        labels the projection.
    equity_reinvestment_rate : float or array_like
        Equity reinvestment rate of each forecast year.
    cost_of_equity : float or array_like
        Cost of equity of each forecast year (compounded year by year).
    stable_growth : float
        Growth rate after the forecast.
    stable_equity_reinvestment_rate : float, optional
        Equity reinvestment rate in stable growth. Give this or
        ``stable_roe``.
    stable_roe : float, optional
        Non-cash return on equity in stable growth; sets the stable
        reinvestment rate to :math:`g_n / ROE`.
    stable_cost_of_equity : float, optional
        Cost of equity after the forecast; defaults to that of the last
        forecast year.
    cash : float, default 0.0
        Cash and marketable securities added to get ``equity_value``.

    Returns
    -------
    FCFEResult
        Value of operating equity, equity value with cash, components and
        the year-by-year projection.

    Raises
    ------
    ValueError
        If not exactly one stable reinvestment input is given, a per-year
        input has the wrong length, or (``invalid`` option ``"raise"``) the
        stable cost of equity is not above the stable growth rate.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    fcfe_two_stage, fcfe_three_stage : Common growth patterns.
    investval.dcf.ddm_n_stage : The dividend counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 14, "FCFE valuation models", and ch. 12, "Transition to stable
       growth".

    Examples
    --------
    >>> from investval.dcf import fcfe_n_stage
    >>> res = fcfe_n_stage(
    ...     10.0,
    ...     [0.5, 0.3, 0.1],
    ...     [1.5, 1.0, 0.4],
    ...     0.12,
    ...     0.03,
    ...     stable_equity_reinvestment_rate=0.2,
    ... )
    >>> res.projection["fcfe"].round(2).tolist()
    [-7.5, 0.0, 12.87]
    >>> round(res.value, 2)
    142.25
    """
    ni0 = _scalar(base_net_income, "base_net_income")
    equity_reinvestment_rate = align_periods(
        growth, equity_reinvestment_rate, ("growth", "equity_reinvestment_rate")
    )
    cost_of_equity = align_periods(growth, cost_of_equity, ("growth", "cost_of_equity"))
    g, index = as_1d(growth, "growth")
    n = g.size
    rr = _per_period(equity_reinvestment_rate, n, "equity_reinvestment_rate")
    ke = _per_period(cost_of_equity, n, "cost_of_equity")
    gn = _scalar(stable_growth, "stable_growth")
    rr_st = _stable_rate_from_return(
        gn,
        stable_equity_reinvestment_rate,
        stable_roe,
        ("stable_equity_reinvestment_rate", "stable_roe"),
        payout=False,
    )
    ke_st = _stable_cost(cost_of_equity, ke, stable_cost_of_equity)
    ni = ni0 * np.cumprod(1.0 + g)
    ni_last = float(ni[-1]) if n else ni0
    terminal = ni_last * (1.0 + gn) * (1.0 - rr_st)
    return _fcfe_result(
        ni,
        ni * rr,
        ke,
        index,
        terminal,
        rr_st,
        ke_st,
        gn,
        {"growth": g, "net_income": ni},
        _scalar(cash, "cash"),
    )


def fcfe_two_stage(
    base_net_income: float,
    high_growth: float,
    n_years: int,
    cost_of_equity: float,
    stable_growth: float,
    *,
    equity_reinvestment_rate: float | None = None,
    base_capex: float | None = None,
    base_depreciation: float | None = None,
    base_working_capital: float | None = None,
    debt_ratio: float | None = None,
    stable_equity_reinvestment_rate: float | None = None,
    stable_roe: float | None = None,
    stable_capex_to_depreciation: float | None = None,
    stable_cost_of_equity: float | None = None,
    cash: float = 0.0,
) -> FCFEResult:
    r"""Two-stage FCFE model.

    Net income grows at a high rate for *n* years, then at a stable rate
    forever. Reinvestment in the high-growth period is given in one of two
    ways:

    * an ``equity_reinvestment_rate`` (share of net income reinvested), as
      in the book's later examples; or
    * the components, as in the Nestle example: capital expenditure,
      depreciation and non-cash working capital growing at the same rate as
      earnings, with the change in working capital
      :math:`\Delta WC_t = g \, WC_{t-1}`, and a share ``debt_ratio`` of
      reinvestment financed with debt:
      :math:`FCFE_t = NI_t - (1 - \delta)(\text{capex}_t -
      \text{depreciation}_t + \Delta WC_t)`.

    The terminal value must rest on stable-growth reinvestment, not on the
    high-growth gap between capital expenditure and depreciation; give one
    of ``stable_equity_reinvestment_rate``, ``stable_roe`` (reinvestment
    :math:`g_n / ROE`) or, with components, ``stable_capex_to_depreciation``
    (industry capital expenditure as a multiple of depreciation).

    Parameters
    ----------
    base_net_income : float
        Net income (or EPS) of the current year.
    high_growth : float
        Growth rate of net income in the high-growth period, for example
        equity reinvestment rate times non-cash ROE.
    n_years : int
        Length of the high-growth period; 0 gives the stable model.
    cost_of_equity : float
        Cost of equity in the high-growth period.
    stable_growth : float
        Growth rate after year *n*.
    equity_reinvestment_rate : float, optional
        Equity reinvestment rate in the high-growth period.
    base_capex : float, optional
        Current capital expenditure (components mode).
    base_depreciation : float, optional
        Current depreciation (components mode, required with
        ``base_capex``).
    base_working_capital : float, optional
        Current non-cash working capital (components mode); omitted, there
        is no working capital investment.
    debt_ratio : float, optional
        Share of reinvestment financed with debt (components mode); default
        zero.
    stable_equity_reinvestment_rate : float, optional
        Equity reinvestment rate in stable growth.
    stable_roe : float, optional
        Non-cash ROE in stable growth; reinvestment :math:`g_n / ROE`.
    stable_capex_to_depreciation : float, optional
        Capital expenditure as a multiple of depreciation in stable growth
        (components mode).
    stable_cost_of_equity : float, optional
        Cost of equity in stable growth; defaults to ``cost_of_equity``.
    cash : float, default 0.0
        Cash and marketable securities added to get ``equity_value``.

    Returns
    -------
    FCFEResult
        Value of operating equity, equity value with cash, components and
        the year-by-year projection.

    Raises
    ------
    ValueError
        If the reinvestment inputs are missing or inconsistent, or
        (``invalid`` option ``"raise"``) the stable cost of equity is not
        above the stable growth rate.
    TypeError
        If ``n_years`` is not an integer or another input is an array.

    See Also
    --------
    fcfe_three_stage : Gradual transition to stable growth.
    investval.dcf.ddm_two_stage : The dividend counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 14, "Two-stage FCFE model".

    Examples
    --------
    Nestle (book illustration 14.4), per share in Swiss francs: EPS 148.33,
    capital expenditure 130.18, depreciation 85.71 and working capital
    149.74, all growing 7.27 % for ten years, 33.92 % of reinvestment
    financed with debt, cost of equity 8.47 %; then 4 % growth and a 15 %
    ROE:

    >>> from investval.dcf import fcfe_two_stage
    >>> res = fcfe_two_stage(
    ...     148.33,
    ...     0.0727,
    ...     10,
    ...     0.0847,
    ...     0.04,
    ...     base_capex=130.18,
    ...     base_depreciation=85.71,
    ...     base_working_capital=149.74,
    ...     debt_ratio=0.3392,
    ...     stable_roe=0.15,
    ... )
    >>> round(res.pv_cash_flows, 2), round(res.value, 2)
    (1056.31, 3320.65)
    """
    n = _count(n_years, "n_years")
    g = _scalar(high_growth, "high_growth")
    ke = _scalar(cost_of_equity, "cost_of_equity")
    gn = _scalar(stable_growth, "stable_growth")
    ke_st = (
        ke
        if stable_cost_of_equity is None
        else _scalar(stable_cost_of_equity, "stable_cost_of_equity")
    )
    components = base_capex is not None or base_depreciation is not None
    if components and equity_reinvestment_rate is not None:
        raise ValueError(
            "give either equity_reinvestment_rate or base_capex and "
            "base_depreciation, not both"
        )
    if not components:
        if equity_reinvestment_rate is None:
            raise ValueError(
                "give equity_reinvestment_rate or base_capex and base_depreciation"
            )
        for name, value in (
            ("base_working_capital", base_working_capital),
            ("debt_ratio", debt_ratio),
            ("stable_capex_to_depreciation", stable_capex_to_depreciation),
        ):
            if value is not None:
                raise ValueError(f"{name} requires base_capex and base_depreciation")
        return fcfe_n_stage(
            base_net_income,
            np.full(n, g),
            _scalar(equity_reinvestment_rate, "equity_reinvestment_rate"),
            ke,
            gn,
            stable_equity_reinvestment_rate=stable_equity_reinvestment_rate,
            stable_roe=stable_roe,
            stable_cost_of_equity=ke_st,
            cash=cash,
        )
    if base_capex is None or base_depreciation is None:
        raise ValueError("base_capex and base_depreciation must be given together")
    given = [
        x is not None
        for x in (
            stable_equity_reinvestment_rate,
            stable_roe,
            stable_capex_to_depreciation,
        )
    ]
    if sum(given) != 1:
        raise ValueError(
            "give exactly one of stable_equity_reinvestment_rate, stable_roe and "
            "stable_capex_to_depreciation"
        )
    ni0 = _scalar(base_net_income, "base_net_income")
    delta = 0.0 if debt_ratio is None else _scalar(debt_ratio, "debt_ratio")
    mask = domain_check(not (0.0 <= delta <= 1.0), "debt_ratio must be between 0 and 1")
    if mask is not None:
        delta = float("nan")
    wc0 = (
        0.0
        if base_working_capital is None
        else _scalar(base_working_capital, "base_working_capital")
    )
    factors = (1.0 + g) ** np.arange(1, n + 1)
    ni = ni0 * factors
    capex = _scalar(base_capex, "base_capex") * factors
    dep = _scalar(base_depreciation, "base_depreciation") * factors
    wc = wc0 * factors
    dwc = np.diff(np.concatenate(([wc0], wc)))
    reinvestment = (1.0 - delta) * (capex - dep + dwc)
    ni_last = float(ni[-1]) if n else ni0
    ni_next = ni_last * (1.0 + gn)
    if stable_capex_to_depreciation is not None:
        dep_last = float(dep[-1]) if n else float(base_depreciation)
        wc_last = float(wc[-1]) if n else wc0
        dep_next = dep_last * (1.0 + gn)
        capex_next = (
            _scalar(stable_capex_to_depreciation, "stable_capex_to_depreciation")
            * dep_next
        )
        stable_reinvestment = (1.0 - delta) * (capex_next - dep_next + gn * wc_last)
        terminal = ni_next - stable_reinvestment
        rr_st = stable_reinvestment / ni_next if ni_next != 0.0 else float("nan")
    else:
        rr_st = _stable_rate_from_return(
            gn,
            stable_equity_reinvestment_rate,
            stable_roe,
            ("stable_equity_reinvestment_rate", "stable_roe"),
            payout=False,
        )
        terminal = ni_next * (1.0 - rr_st)
    return _fcfe_result(
        ni,
        reinvestment,
        np.full(n, ke),
        None,
        terminal,
        rr_st,
        ke_st,
        gn,
        {
            "growth": np.full(n, g),
            "net_income": ni,
            "capex": capex,
            "depreciation": dep,
            "change_in_working_capital": dwc,
        },
        _scalar(cash, "cash"),
    )


def fcfe_three_stage(
    base_net_income: float,
    high_growth: float,
    n_years: int,
    n_transition_years: int,
    cost_of_equity: float,
    stable_growth: float,
    *,
    equity_reinvestment_rate: float,
    stable_equity_reinvestment_rate: float | None = None,
    stable_roe: float | None = None,
    stable_cost_of_equity: float | None = None,
    cash: float = 0.0,
) -> FCFEResult:
    r"""Three-stage FCFE model (the book's "E model").

    High growth for ``n_years`` with a constant equity reinvestment rate and
    cost of equity; a transition of ``n_transition_years`` in which growth,
    the reinvestment rate and the cost of equity move in equal steps to
    their stable values (reached in the last transition year); then stable
    growth forever. The changing cost of equity is compounded year by year.

    Parameters
    ----------
    base_net_income : float
        Net income (or EPS) of the current year, excluding income from cash
        when cash is added separately.
    high_growth : float
        Growth rate of net income in the high-growth period.
    n_years : int
        Length of the high-growth period.
    n_transition_years : int
        Length of the transition; 0 gives the two-stage model.
    cost_of_equity : float
        Cost of equity in the high-growth period.
    stable_growth : float
        Growth rate reached at the end of the transition.
    equity_reinvestment_rate : float
        Equity reinvestment rate in the high-growth period.
    stable_equity_reinvestment_rate : float, optional
        Equity reinvestment rate in stable growth. Give this or
        ``stable_roe``.
    stable_roe : float, optional
        Non-cash ROE in stable growth; reinvestment :math:`g_n / ROE`.
    stable_cost_of_equity : float, optional
        Cost of equity in stable growth; defaults to ``cost_of_equity``.
    cash : float, default 0.0
        Cash and marketable securities added to get ``equity_value``.

    Returns
    -------
    FCFEResult
        Value of operating equity, equity value with cash, components and
        the projection over the high-growth and transition years.

    Raises
    ------
    ValueError
        If not exactly one stable reinvestment input is given, a length is
        negative, or (``invalid`` option ``"raise"``) the stable cost of
        equity is not above the stable growth rate.
    TypeError
        If a length is not an integer or another input is an array.

    See Also
    --------
    fcfe_two_stage : Abrupt drop to stable growth.
    investval.dcf.ddm_three_stage : The dividend counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 14, "Three-stage FCFE model (E model)".

    Examples
    --------
    Coca-Cola (book illustration 14.6), $ millions: non-cash net income of
    $11,703.68 million growing 7.5 % for five years with 25 % reinvested and
    an 8.45 % cost of equity, a five-year transition to 3 % growth, a 15 %
    ROE and a 9 % cost of equity, plus $8,517 million of cash:

    >>> from investval.dcf import fcfe_three_stage
    >>> res = fcfe_three_stage(
    ...     11703.68,
    ...     0.075,
    ...     5,
    ...     5,
    ...     0.0845,
    ...     0.03,
    ...     equity_reinvestment_rate=0.25,
    ...     stable_roe=0.15,
    ...     stable_cost_of_equity=0.09,
    ...     cash=8517.0,
    ... )
    >>> round(res.terminal_value), round(res.equity_value)
    (291600, 218715)
    """
    n1 = _count(n_years, "n_years")
    n2 = _count(n_transition_years, "n_transition_years")
    g = _scalar(high_growth, "high_growth")
    gn = _scalar(stable_growth, "stable_growth")
    rr = _scalar(equity_reinvestment_rate, "equity_reinvestment_rate")
    ke = _scalar(cost_of_equity, "cost_of_equity")
    ke_st = (
        ke
        if stable_cost_of_equity is None
        else _scalar(stable_cost_of_equity, "stable_cost_of_equity")
    )
    rr_st = _stable_rate_from_return(
        gn,
        stable_equity_reinvestment_rate,
        stable_roe,
        ("stable_equity_reinvestment_rate", "stable_roe"),
        payout=False,
    )

    def path(high: float, stable: float) -> np.ndarray:
        transition = transition_path(high, stable, n2) if n2 else np.empty(0)
        return np.concatenate((np.full(n1, high), transition))

    return fcfe_n_stage(
        base_net_income,
        path(g, gn),
        path(rr, rr_st),
        path(ke, ke_st),
        gn,
        stable_equity_reinvestment_rate=rr_st,
        stable_cost_of_equity=ke_st,
        cash=cash,
    )
