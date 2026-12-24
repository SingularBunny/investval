r"""Dividend discount models (book chapter 13).

The value of a share is the present value of the dividends it is expected
to pay:

.. math::

    P_0 = \sum_{t=1}^{\infty} \frac{DPS_t}{(1 + k_e)^t}.

The variants differ in the growth they assume:

* :func:`ddm_gordon` - dividends growing at a stable rate forever;
* :func:`ddm_two_stage` - a period of extraordinary growth followed by
  stable growth;
* :func:`ddm_h_model` - growth that declines linearly to the stable rate
  (Fuller and Hsia), with a constant payout ratio;
* :func:`ddm_three_stage` - high growth, a transition in which growth,
  payout and the cost of equity move linearly to their stable values, and
  stable growth;
* :func:`ddm_n_stage` - any year-by-year path, on which the two- and
  three-stage models are built.

Supporting formulas: :func:`stable_payout_ratio` (the payout consistent with
stable growth, :math:`1 - g / ROE`), :func:`modified_payout_ratio` (dividends
plus buybacks), :func:`ddm_implied_growth` and :func:`ddm_implied_roe` (the
growth and return the market price implies) and :func:`ddm_value_of_growth`
(the split of value into assets in place, stable growth and extraordinary
growth).

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 13,
   "Dividend discount models".
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._typing import FloatLike
from .._validation import (
    align_periods,
    apply_mask,
    as_1d,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from ..growth import _per_period, _ratio, transition_path
from ._engine import DCFResult, discount_cash_flows

__all__ = [
    "DDMResult",
    "HModelResult",
    "ValueOfGrowthResult",
    "ddm_gordon",
    "ddm_h_model",
    "ddm_implied_growth",
    "ddm_implied_roe",
    "ddm_n_stage",
    "ddm_three_stage",
    "ddm_two_stage",
    "ddm_value_of_growth",
    "modified_payout_ratio",
    "stable_payout_ratio",
]


# ---------------------------------------------------------------------------
# Result classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class DDMResult(DCFResult):
    r"""Outcome of a multi-stage dividend discount model.

    Attributes
    ----------
    value : float
        Value per share (or of all equity, if the inputs are totals): present
        value of the forecast dividends plus present value of the terminal
        price.
    pv_cash_flows : float
        Present value of the dividends of the forecast years.
    terminal_value : float
        Price at the end of the forecast,
        :math:`DPS_{n+1} / (k_{e,st} - g_n)`.
    pv_terminal_value : float
        ``terminal_value`` discounted to today with the cumulative cost of
        equity of the forecast years.
    projection : pandas.DataFrame
        One row per forecast year: ``growth``, ``eps``, ``payout_ratio``,
        ``dps``, then ``cash_flow`` (the dividend), ``discount_rate`` (the
        cost of equity), ``discount_factor`` and ``present_value``.
    stable_growth : float
        Growth rate after the forecast.
    stable_payout_ratio : float
        Payout ratio after the forecast.
    stable_cost_of_equity : float
        Cost of equity after the forecast.
    terminal_dividend : float
        Dividend of the first stable year,
        :math:`EPS_n (1 + g_n) \times \text{stable payout}`.
    value_of_assets_in_place : float
        Value with no growth and all earnings paid out,
        :math:`EPS_0 / k_{e,st}`.
    value_of_stable_growth : float
        Value of the firm as a stable-growth firm,
        :math:`EPS_0 \times \text{stable payout} (1 + g_n) / (k_{e,st} - g_n)`,
        minus the value of assets in place.
    value_of_extraordinary_growth : float
        ``value`` minus the value as a stable-growth firm.
    """

    stable_growth: float
    stable_payout_ratio: float
    stable_cost_of_equity: float
    terminal_dividend: float
    value_of_assets_in_place: float
    value_of_stable_growth: float
    value_of_extraordinary_growth: float


@dataclass(frozen=True, repr=False)
class HModelResult(Result):
    """Outcome of the H model (vectorised: fields follow the input kind).

    Attributes
    ----------
    value : float, ndarray or pandas object
        Value per share, the sum of the two components.
    value_of_stable_growth : float, ndarray or pandas object
        :math:`DPS_0 (1 + g_n) / (k_e - g_n)`.
    value_of_extraordinary_growth : float, ndarray or pandas object
        :math:`DPS_0 H (g_a - g_n) / (k_e - g_n)`.
    """

    value: Any
    value_of_stable_growth: Any
    value_of_extraordinary_growth: Any


@dataclass(frozen=True, repr=False)
class ValueOfGrowthResult(Result):
    """Split of a share value into assets in place and growth.

    Attributes
    ----------
    value : float, ndarray or pandas object
        The value that is split (model value or market price).
    value_of_assets_in_place : float, ndarray or pandas object
        Value with no growth, all earnings paid out.
    value_of_stable_growth : float, ndarray or pandas object
        Value as a stable-growth firm minus the value of assets in place.
    value_of_extraordinary_growth : float, ndarray or pandas object
        ``value`` minus the value as a stable-growth firm.
    """

    value: Any
    value_of_assets_in_place: Any
    value_of_stable_growth: Any
    value_of_extraordinary_growth: Any


# ---------------------------------------------------------------------------
# Helpers shared with the FCFE models
# ---------------------------------------------------------------------------


def _scalar(value: Any, name: str) -> float:
    """Convert a scalar input of a model; arrays are a structural error."""
    if isinstance(value, (pd.Series, pd.DataFrame)) or np.ndim(value) != 0:
        raise TypeError(f"{name} must be a scalar in a multi-stage model")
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


def _stable_rate_from_return(
    stable_growth: float,
    rate: Any,
    roe: Any,
    names: tuple[str, str],
    payout: bool,
) -> float:
    """Stable payout (``payout=True``) or reinvestment rate from g and ROE."""
    rate_name, roe_name = names
    if (rate is None) == (roe is None):
        raise ValueError(f"give exactly one of {rate_name} and {roe_name}")
    if rate is not None:
        return _scalar(rate, rate_name)
    r = _scalar(roe, roe_name)
    if domain_check(r <= 0.0, f"{roe_name} must be positive") is not None:
        return float("nan")
    reinvestment = stable_growth / r
    return 1.0 - reinvestment if payout else reinvestment


def _discount_equity_flows(
    cash_flows: np.ndarray,
    rates: np.ndarray,
    index: Any,
    terminal_cash_flow: float,
    stable_cost_of_equity: float,
    stable_growth: float,
    columns: dict[str, np.ndarray],
) -> DCFResult:
    """Discount the forecast and the stable-growth terminal value."""
    mask = domain_check(
        stable_cost_of_equity <= stable_growth,
        "stable_cost_of_equity must be greater than stable_growth",
    )
    terminal = (
        float("nan")
        if mask is not None
        else terminal_cash_flow / (stable_cost_of_equity - stable_growth)
    )
    flows = cash_flows if index is None else pd.Series(cash_flows, index=index)
    finite = bool(np.isfinite(terminal))
    base = discount_cash_flows(
        flows, rates, terminal_value=terminal if finite else 0.0, columns=columns
    )
    if not finite:
        nan = float("nan")
        base = DCFResult(
            value=nan,
            pv_cash_flows=base.pv_cash_flows,
            terminal_value=nan,
            pv_terminal_value=nan,
            projection=base.projection,
        )
    return base


def _stable_cost(cost_of_equity: Any, rates: np.ndarray, stable: Any) -> float:
    """Stable cost of equity: given, else the last forecast year's."""
    if stable is not None:
        return _scalar(stable, "stable_cost_of_equity")
    if rates.size:
        return float(rates[-1])
    if np.ndim(cost_of_equity) == 0:
        return float(cost_of_equity)
    raise ValueError("stable_cost_of_equity is required without forecast years")


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def ddm_gordon(
    next_dividend: FloatLike, cost_of_equity: FloatLike, growth: FloatLike
) -> Any:
    r"""Gordon growth model: dividends growing at a stable rate forever.

    .. math::

        P_0 = \frac{DPS_1}{k_e - g}.

    The model suits firms growing at or below the nominal growth rate of the
    economy, with an established policy of paying out what they can afford
    and a beta near one. Growth is constrained by the risk-free rate and the
    payout ratio must be consistent with it (:func:`stable_payout_ratio`);
    the value explodes as growth approaches the cost of equity.

    Parameters
    ----------
    next_dividend : float, array_like or pandas object
        Dividend expected next year, :math:`DPS_1 = DPS_0 (1 + g)`.
    cost_of_equity : float, array_like or pandas object
        Cost of equity of a mature firm.
    growth : float, array_like or pandas object
        Perpetual growth rate of dividends (and earnings); must be below the
        cost of equity.

    Returns
    -------
    float, ndarray or pandas object
        Value per share.

    Raises
    ------
    ValueError
        If ``cost_of_equity <= growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    ddm_two_stage : Extraordinary growth first.
    ddm_implied_growth : Growth rate that justifies a price.
    investval.tvm.growing_perpetuity_present_value : The same formula.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "Gordon growth model".

    Examples
    --------
    Consolidated Edison (book illustration 13.1): dividend of $2.22, growth
    of 3.5 %, cost of equity 7.5 %. The book prints $57.46 from an unrounded
    dividend:

    >>> from investval.dcf import ddm_gordon
    >>> round(ddm_gordon(2.22 * 1.035, 0.075, 0.035), 2)
    57.44

    A sensitivity of the value to growth (figure 13.1):

    >>> import numpy as np
    >>> ddm_gordon(2.50, 0.15, np.array([0.0, 0.05, 0.10])).round(2)
    array([16.67, 25.  , 50.  ])
    """
    d1, ke, g = prepare(next_dividend, cost_of_equity, growth)
    mask = domain_check(ke <= g, "cost_of_equity must be greater than growth")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = d1 / (ke - g)
    return finalize(apply_mask(result, mask))


def stable_payout_ratio(stable_growth: FloatLike, roe: FloatLike) -> Any:
    r"""Payout ratio consistent with stable growth.

    A firm growing at :math:`g` with a return on equity :math:`ROE` must
    retain :math:`g / ROE` of its earnings, so it can pay out

    .. math::

        \text{payout ratio} = 1 - \frac{g}{ROE}.

    Parameters
    ----------
    stable_growth : float, array_like or pandas object
        Perpetual growth rate.
    roe : float, array_like or pandas object
        Return on equity of the stable period (industry average or the
        firm's cost of equity are good guides); must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Stable payout ratio.

    Raises
    ------
    ValueError
        If ``roe`` is not positive and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.dcf.stable_reinvestment_rate : The retention ratio
        :math:`g / ROE`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "Two-stage dividend discount model: calculating the terminal
       price".

    Examples
    --------
    5 % growth and a 15 % return on equity:

    >>> from investval.dcf import stable_payout_ratio
    >>> round(stable_payout_ratio(0.05, 0.15), 4)
    0.6667
    """
    g, r = prepare(stable_growth, roe)
    mask = domain_check(r <= 0.0, "roe must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 1.0 - g / r
    return finalize(apply_mask(result, mask))


def modified_payout_ratio(
    dividends: FloatLike,
    buybacks: FloatLike,
    net_income: FloatLike,
    *,
    net_borrowing: FloatLike = 0.0,
    aggregate: bool = False,
) -> Any:
    r"""Payout ratio that counts stock buybacks as dividends.

    .. math::

        \text{modified payout} = \frac{\text{dividends} + \text{buybacks}
        - \text{net debt issued}}{\text{net income}}.

    Buybacks are lumpy, so the book averages them over four or five years
    (``aggregate=True`` pools the years). Subtracting the debt raised removes
    buybacks that only increase leverage.

    Parameters
    ----------
    dividends : float, array_like or pandas object
        Dividends paid.
    buybacks : float, array_like or pandas object
        Stock bought back.
    net_income : float, array_like or pandas object
        Net income; must be positive.
    net_borrowing : float, array_like or pandas object, default 0.0
        Long-term debt issued minus debt repaid over the same period.
    aggregate : bool, default False
        Sum each term over the periods (the last axis, the index of a
        Series) and return the pooled ratio.

    Returns
    -------
    float, ndarray or pandas object
        Modified payout ratio; the expected growth rate becomes
        :math:`(1 - \text{modified payout}) \times ROE`.

    Raises
    ------
    ValueError
        If net income is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    investval.growth.fundamental_growth_eps : Growth from retention and ROE.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "A modified model with stock buybacks".

    Examples
    --------
    Coca-Cola, 2006-2010 (book illustration 13.4):

    >>> from investval.dcf import modified_payout_ratio
    >>> dividends = [2911.0, 3149.0, 3521.0, 3800.0, 4068.0]
    >>> buybacks = [2268.0, 219.0, 493.0, 856.0, 1295.0]
    >>> net_income = [5080.0, 5981.0, 5807.0, 6824.0, 11809.0]
    >>> round(modified_payout_ratio(dividends, buybacks, net_income, aggregate=True), 4)
    0.636
    """
    d, b, ni, nb = prepare(dividends, buybacks, net_income, net_borrowing)
    return _ratio(d + b - nb, ni, aggregate, "net_income must be positive")


def ddm_implied_growth(
    price: FloatLike, base_dividend: FloatLike, cost_of_equity: FloatLike
) -> Any:
    r"""Stable growth rate implied by the market price (Gordon model).

    Solving :math:`P = DPS_0 (1 + g) / (k_e - g)` for *g*:

    .. math::

        g = \frac{P k_e - DPS_0}{P + DPS_0}.

    Comparing the implied growth with the fundamental growth rate tells
    whether the market or the analyst is out of line.

    Parameters
    ----------
    price : float, array_like or pandas object
        Market price per share; must be positive.
    base_dividend : float, array_like or pandas object
        Current dividend per share, :math:`DPS_0`; must be positive.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.

    Returns
    -------
    float, ndarray or pandas object
        Implied perpetual growth rate.

    Raises
    ------
    ValueError
        If the price or the dividend is not positive and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    ddm_implied_roe : The return on equity behind the implied growth.
    ddm_gordon : The model inverted here.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, box "Implied growth rate".

    Examples
    --------
    Consolidated Edison at $53.47 with a $2.22 dividend and a 7.5 % cost of
    equity (book, ch. 13):

    >>> from investval.dcf import ddm_implied_growth
    >>> round(ddm_implied_growth(53.47, 2.22, 0.075), 4)
    0.0321
    """
    p, d0, ke = prepare(price, base_dividend, cost_of_equity)
    mask = combine_masks(
        domain_check(p <= 0.0, "price must be positive"),
        domain_check(d0 <= 0.0, "base_dividend must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (p * ke - d0) / (p + d0)
    return finalize(apply_mask(result, mask))


def ddm_implied_roe(
    price: FloatLike,
    base_dividend: FloatLike,
    cost_of_equity: FloatLike,
    retention_ratio: FloatLike,
) -> Any:
    r"""Return on equity implied by the market price (Gordon model).

    The implied growth rate divided by the retention ratio,
    :math:`ROE = g_{implied} / b`.

    Parameters
    ----------
    price : float, array_like or pandas object
        Market price per share; must be positive.
    base_dividend : float, array_like or pandas object
        Current dividend per share; must be positive.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    retention_ratio : float, array_like or pandas object
        Share of earnings retained; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Implied return on equity.

    Raises
    ------
    ValueError
        If an input is not positive where required and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    ddm_implied_growth : The implied growth rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, box "Implied growth rate".

    Examples
    --------
    Consolidated Edison retains 36 % of its earnings:

    >>> from investval.dcf import ddm_implied_roe
    >>> round(ddm_implied_roe(53.47, 2.22, 0.075, 0.36), 4)
    0.0893
    """
    p, d0, ke, b = prepare(price, base_dividend, cost_of_equity, retention_ratio)
    mask = domain_check(b <= 0.0, "retention_ratio must be positive")
    growth = ddm_implied_growth(p, d0, ke)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = growth / b
    return finalize(apply_mask(result, mask))


def ddm_h_model(
    base_dividend: FloatLike,
    initial_growth: FloatLike,
    n_years: FloatLike,
    cost_of_equity: FloatLike,
    stable_growth: FloatLike,
) -> HModelResult:
    r"""H model: growth declining linearly to the stable rate (Fuller and Hsia).

    Growth starts at :math:`g_a` and falls in a straight line to :math:`g_n`
    over :math:`2H` years; the payout ratio and the cost of equity stay
    constant. The value is approximately

    .. math::

        P_0 = \frac{DPS_0 (1 + g_n)}{k_e - g_n}
        + \frac{DPS_0 \, H \, (g_a - g_n)}{k_e - g_n},

    the value of stable growth plus the value of extraordinary growth. The
    constant payout ratio makes the model a poor fit for firms that pay
    little or no dividends today.

    Parameters
    ----------
    base_dividend : float, array_like or pandas object
        Current dividend per share, :math:`DPS_0`.
    initial_growth : float, array_like or pandas object
        Growth rate today, :math:`g_a`.
    n_years : float, array_like or pandas object
        Length of the period of declining growth, :math:`2H`; must not be
        negative.
    cost_of_equity : float, array_like or pandas object
        Cost of equity, constant over time.
    stable_growth : float, array_like or pandas object
        Growth rate reached after ``n_years``; must be below the cost of
        equity.

    Returns
    -------
    HModelResult
        ``value``, ``value_of_stable_growth`` and
        ``value_of_extraordinary_growth``, each of the kind of the inputs.

    Raises
    ------
    ValueError
        If ``cost_of_equity <= stable_growth`` or ``n_years < 0`` and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    ddm_three_stage : Lets the payout ratio change as growth falls.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "H model for valuing growth".
    .. [2] R. J. Fuller and C.-C. Hsia, "A simplified common stock valuation
       model", *Financial Analysts Journal* 40(5), 1984.

    Examples
    --------
    Vodafone (book illustration 13.7): dividend of 9.8 pence, growth falling
    from 6 % to 3 % over five years, cost of equity 9 %:

    >>> from investval.dcf import ddm_h_model
    >>> res = ddm_h_model(9.8, 0.06, 5, 0.09, 0.03)
    >>> round(res.value_of_stable_growth), round(res.value_of_extraordinary_growth)
    (168, 12)
    >>> round(res.value, 1)
    180.5
    """
    d0, ga, n, ke, gn = prepare(
        base_dividend, initial_growth, n_years, cost_of_equity, stable_growth
    )
    mask = combine_masks(
        domain_check(ke <= gn, "cost_of_equity must be greater than stable_growth"),
        domain_check(n < 0.0, "n_years must be non-negative"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        stable = d0 * (1.0 + gn) / (ke - gn)
        extraordinary = d0 * (n / 2.0) * (ga - gn) / (ke - gn)
        total = stable + extraordinary
    return HModelResult(
        value=finalize(apply_mask(total, mask)),
        value_of_stable_growth=finalize(apply_mask(stable, mask)),
        value_of_extraordinary_growth=finalize(apply_mask(extraordinary, mask)),
    )


def ddm_value_of_growth(
    value: FloatLike,
    base_eps: FloatLike,
    cost_of_equity: FloatLike,
    stable_growth: FloatLike,
    stable_payout_ratio: FloatLike,
) -> ValueOfGrowthResult:
    r"""Split a share value into assets in place, stable and extraordinary growth.

    .. math::

        \text{assets in place} = \frac{EPS_0}{k_{e}}, \qquad
        \text{stable growth} = \frac{EPS_0 \, \Pi_n (1 + g_n)}{k_e - g_n}
        - \text{assets in place},

    and extraordinary growth is the rest of ``value``. Assets in place
    assume no growth and all earnings paid out; stable growth uses the
    stable payout ratio :math:`\Pi_n`. Applied to a market price, the split
    shows how much investors pay for growth.

    Parameters
    ----------
    value : float, array_like or pandas object
        Value per share to split: a model value or the market price.
    base_eps : float, array_like or pandas object
        Current earnings per share.
    cost_of_equity : float, array_like or pandas object
        Cost of equity of the stable period; must be positive.
    stable_growth : float, array_like or pandas object
        Stable growth rate; must be below the cost of equity.
    stable_payout_ratio : float, array_like or pandas object
        Payout ratio of the stable period.

    Returns
    -------
    ValueOfGrowthResult
        ``value``, ``value_of_assets_in_place``, ``value_of_stable_growth``
        and ``value_of_extraordinary_growth``.

    Raises
    ------
    ValueError
        If ``cost_of_equity`` is not positive or not above ``stable_growth``
        and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    ddm_two_stage : Reports the same split for its own value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "Value of growth".

    Examples
    --------
    Procter & Gamble valued at $68.90 (book illustration 13.6):

    >>> from investval.dcf import ddm_value_of_growth
    >>> res = ddm_value_of_growth(68.90, 3.82, 0.085, 0.03, 0.75)
    >>> round(res.value_of_assets_in_place, 2), round(res.value_of_stable_growth, 2)
    (44.94, 8.71)
    >>> round(res.value_of_extraordinary_growth, 2)
    15.25
    """
    v, eps0, ke, gn, payout = prepare(
        value, base_eps, cost_of_equity, stable_growth, stable_payout_ratio
    )
    mask = combine_masks(
        domain_check(ke <= gn, "cost_of_equity must be greater than stable_growth"),
        domain_check(ke <= 0.0, "cost_of_equity must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        assets = eps0 / ke
        stable_firm = eps0 * payout * (1.0 + gn) / (ke - gn)
        stable = stable_firm - assets
        extraordinary = v - stable_firm
    return ValueOfGrowthResult(
        value=finalize(v),
        value_of_assets_in_place=finalize(apply_mask(assets, mask)),
        value_of_stable_growth=finalize(apply_mask(stable, mask)),
        value_of_extraordinary_growth=finalize(apply_mask(extraordinary, mask)),
    )


# ---------------------------------------------------------------------------
# Multi-stage models
# ---------------------------------------------------------------------------


def ddm_n_stage(
    base_eps: float,
    growth: Any,
    payout_ratio: Any,
    cost_of_equity: Any,
    stable_growth: float,
    *,
    stable_payout_ratio: float | None = None,
    stable_roe: float | None = None,
    stable_cost_of_equity: float | None = None,
) -> DDMResult:
    r"""Dividend discount model with year-by-year growth, payout and cost of equity.

    Earnings per share grow along the given path, dividends are earnings
    times the payout ratio of each year, and after the last year dividends
    grow at the stable rate forever:

    .. math::

        P_0 = \sum_{t=1}^{n} \frac{EPS_t \, \Pi_t}{\prod_{i=1}^{t} (1 + k_{e,i})}
        + \frac{EPS_n (1 + g_n) \, \Pi_n}{(k_{e,st} - g_n)
        \prod_{i=1}^{n} (1 + k_{e,i})}.

    A changing cost of equity is compounded year by year, as the book does.
    This is the general (n-stage) model behind :func:`ddm_two_stage` and
    :func:`ddm_three_stage`.

    Parameters
    ----------
    base_eps : float
        Earnings per share of the current year, :math:`EPS_0` (or total net
        income to value all the equity).
    growth : array_like or pandas.Series
        Growth rate of earnings in each forecast year; a Series index (for
        example calendar years) labels the projection.
    payout_ratio : float or array_like
        Payout ratio of each forecast year.
    cost_of_equity : float or array_like
        Cost of equity of each forecast year.
    stable_growth : float
        Growth rate after the forecast; must be below the stable cost of
        equity.
    stable_payout_ratio : float, optional
        Payout ratio after the forecast. Give this or ``stable_roe``.
    stable_roe : float, optional
        Return on equity after the forecast; sets the stable payout ratio to
        :math:`1 - g_n / ROE` (:func:`stable_payout_ratio`).
    stable_cost_of_equity : float, optional
        Cost of equity after the forecast; defaults to the cost of equity of
        the last forecast year.

    Returns
    -------
    DDMResult
        Value, its components, the value-of-growth split and the
        year-by-year projection.

    Raises
    ------
    ValueError
        If not exactly one of ``stable_payout_ratio`` and ``stable_roe`` is
        given, a per-year input has the wrong length, or (``invalid`` option
        ``"raise"``) the stable cost of equity is not above the stable growth
        rate or ``stable_roe`` is not positive.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    ddm_two_stage, ddm_three_stage : Common growth patterns.
    investval.dcf.discount_cash_flows : The discounting engine.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "Variations on the dividend discount model", and ch. 12,
       "Transition to stable growth" (n-stage models).

    Examples
    --------
    >>> from investval.dcf import ddm_n_stage
    >>> res = ddm_n_stage(
    ...     2.0,
    ...     [0.20, 0.15, 0.10],
    ...     [0.2, 0.3, 0.4],
    ...     0.10,
    ...     0.03,
    ...     stable_payout_ratio=0.6,
    ... )
    >>> res.projection[["eps", "dps"]].round(3)
            eps    dps
    period
    1       2.400  0.480
    2       2.760  0.828
    3       3.036  1.214
    >>> round(res.value, 2)
    22.17
    """
    eps0 = _scalar(base_eps, "base_eps")
    payout_ratio = align_periods(growth, payout_ratio, ("growth", "payout_ratio"))
    cost_of_equity = align_periods(growth, cost_of_equity, ("growth", "cost_of_equity"))
    g, index = as_1d(growth, "growth")
    n = g.size
    payout = _per_period(payout_ratio, n, "payout_ratio")
    ke = _per_period(cost_of_equity, n, "cost_of_equity")
    gn = _scalar(stable_growth, "stable_growth")
    payout_st = _stable_rate_from_return(
        gn,
        stable_payout_ratio,
        stable_roe,
        ("stable_payout_ratio", "stable_roe"),
        payout=True,
    )
    ke_st = _stable_cost(cost_of_equity, ke, stable_cost_of_equity)
    eps = eps0 * np.cumprod(1.0 + g)
    dps = eps * payout
    eps_last = float(eps[-1]) if n else eps0
    terminal_dividend = eps_last * (1.0 + gn) * payout_st
    base = _discount_equity_flows(
        dps,
        ke,
        index,
        terminal_dividend,
        ke_st,
        gn,
        {"growth": g, "eps": eps, "payout_ratio": payout, "dps": dps},
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        assets = eps0 / ke_st if ke_st > 0.0 else float("nan")
        stable_firm = (
            eps0 * payout_st * (1.0 + gn) / (ke_st - gn) if ke_st > gn else float("nan")
        )
    return DDMResult(
        value=base.value,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=base.terminal_value,
        pv_terminal_value=base.pv_terminal_value,
        projection=base.projection,
        stable_growth=gn,
        stable_payout_ratio=payout_st,
        stable_cost_of_equity=ke_st,
        terminal_dividend=terminal_dividend,
        value_of_assets_in_place=assets,
        value_of_stable_growth=stable_firm - assets,
        value_of_extraordinary_growth=base.value - stable_firm,
    )


def ddm_two_stage(
    base_eps: float,
    high_growth: float,
    n_years: int,
    cost_of_equity: float,
    stable_growth: float,
    *,
    payout_ratio: float,
    stable_payout_ratio: float | None = None,
    stable_roe: float | None = None,
    stable_cost_of_equity: float | None = None,
) -> DDMResult:
    r"""Two-stage dividend discount model.

    Earnings grow at an extraordinary rate for *n* years with a constant
    payout ratio, then at a stable rate forever with a higher payout ratio:

    .. math::

        P_0 = \frac{DPS_0 (1 + g) \left[1 - \frac{(1 + g)^n}{(1 + k_{e,hg})^n}
        \right]}{k_{e,hg} - g}
        + \frac{DPS_{n+1}}{(k_{e,st} - g_n)(1 + k_{e,hg})^n},

    with :math:`DPS_{n+1} = EPS_n (1 + g_n) \Pi_n`. The model suits firms
    with moderate high growth that will drop to stable growth abruptly (a
    patent that expires), and firms that pay out their residual cash flows;
    it undervalues firms that pay out less than they can afford.

    Parameters
    ----------
    base_eps : float
        Earnings per share of the current year.
    high_growth : float
        Growth rate of earnings in the high-growth period, for example
        retention ratio times ROE.
    n_years : int
        Length of the high-growth period; 0 gives the Gordon model.
    cost_of_equity : float
        Cost of equity in the high-growth period.
    stable_growth : float
        Growth rate after year *n*; must be below the stable cost of equity
        (and, by the book's rule, not above the risk-free rate).
    payout_ratio : float
        Payout ratio in the high-growth period.
    stable_payout_ratio : float, optional
        Payout ratio in stable growth. Give this or ``stable_roe``.
    stable_roe : float, optional
        Return on equity in stable growth; sets the stable payout ratio to
        :math:`1 - g_n / ROE`.
    stable_cost_of_equity : float, optional
        Cost of equity in stable growth (a beta closer to one); defaults to
        ``cost_of_equity``.

    Returns
    -------
    DDMResult
        Value, present values, terminal price, value-of-growth split and the
        year-by-year projection of EPS, payout, DPS and discount factors.

    Raises
    ------
    ValueError
        If not exactly one of ``stable_payout_ratio`` and ``stable_roe`` is
        given, ``n_years`` is negative, or (``invalid`` option ``"raise"``)
        the stable cost of equity is not above the stable growth rate.
    TypeError
        If ``n_years`` is not an integer or another input is an array.

    See Also
    --------
    ddm_three_stage : Gradual transition to stable growth.
    ddm_h_model : Linearly declining growth, constant payout.
    ddm_n_stage : Any year-by-year path.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "Two-stage dividend discount model".

    Examples
    --------
    Procter & Gamble (book illustration 13.3): EPS of $3.82 growing 10 % for
    five years with a 50 % payout and an 8 % cost of equity; then 3 %
    growth, a 12 % ROE and an 8.5 % cost of equity:

    >>> from investval.dcf import ddm_two_stage
    >>> res = ddm_two_stage(
    ...     3.82,
    ...     0.10,
    ...     5,
    ...     0.08,
    ...     0.03,
    ...     payout_ratio=0.50,
    ...     stable_roe=0.12,
    ...     stable_cost_of_equity=0.085,
    ... )
    >>> round(res.pv_cash_flows, 2), round(res.terminal_value, 2), round(res.value, 2)
    (10.09, 86.41, 68.9)
    >>> res.projection[["eps", "dps", "present_value"]].round(2)
             eps   dps  present_value
    period
    1       4.20  2.10           1.95
    2       4.62  2.31           1.98
    3       5.08  2.54           2.02
    4       5.59  2.80           2.06
    5       6.15  3.08           2.09
    """
    n = _count(n_years, "n_years")
    g = _scalar(high_growth, "high_growth")
    return ddm_n_stage(
        base_eps,
        np.full(n, g),
        _scalar(payout_ratio, "payout_ratio"),
        _scalar(cost_of_equity, "cost_of_equity"),
        stable_growth,
        stable_payout_ratio=stable_payout_ratio,
        stable_roe=stable_roe,
        stable_cost_of_equity=(
            cost_of_equity if stable_cost_of_equity is None else stable_cost_of_equity
        ),
    )


def ddm_three_stage(
    base_eps: float,
    high_growth: float,
    n_years: int,
    n_transition_years: int,
    cost_of_equity: float,
    stable_growth: float,
    *,
    payout_ratio: float,
    stable_payout_ratio: float | None = None,
    stable_roe: float | None = None,
    stable_cost_of_equity: float | None = None,
) -> DDMResult:
    r"""Three-stage dividend discount model.

    A high-growth period of ``n_years`` with constant growth, payout and
    cost of equity; a transition of ``n_transition_years`` in which growth,
    the payout ratio and the cost of equity move in equal steps to their
    stable values (reached in the last transition year); then stable growth
    forever:

    .. math::

        P_0 = \sum_{t=1}^{n_1} \frac{EPS_0 (1 + g_a)^t \Pi_a}{(1 + k_{e,hg})^t}
        + \sum_{t=n_1+1}^{n_2} \frac{DPS_t}{\prod_{i=1}^{t} (1 + k_{e,i})}
        + \frac{EPS_{n_2} (1 + g_n) \Pi_n}{(k_{e,st} - g_n)
        \prod_{i=1}^{n_2} (1 + k_{e,i})}.

    The most general of the book's dividend models: it suits firms growing
    very fast today whose growth, payout and risk will change gradually.

    Parameters
    ----------
    base_eps : float
        Earnings per share of the current year.
    high_growth : float
        Growth rate in the high-growth period.
    n_years : int
        Length of the high-growth period.
    n_transition_years : int
        Length of the transition period; 0 gives the two-stage model.
    cost_of_equity : float
        Cost of equity in the high-growth period.
    stable_growth : float
        Growth rate reached at the end of the transition and kept forever.
    payout_ratio : float
        Payout ratio in the high-growth period.
    stable_payout_ratio : float, optional
        Payout ratio in stable growth. Give this or ``stable_roe``.
    stable_roe : float, optional
        Return on equity in stable growth; sets the stable payout ratio to
        :math:`1 - g_n / ROE`.
    stable_cost_of_equity : float, optional
        Cost of equity in stable growth; defaults to ``cost_of_equity``.

    Returns
    -------
    DDMResult
        Value, its components, the value-of-growth split and the projection
        over the high-growth and transition years.

    Raises
    ------
    ValueError
        If not exactly one of ``stable_payout_ratio`` and ``stable_roe`` is
        given, a length is negative, or (``invalid`` option ``"raise"``) the
        stable cost of equity is not above the stable growth rate.
    TypeError
        If a length is not an integer or another input is an array.

    See Also
    --------
    ddm_two_stage : Abrupt drop to stable growth.
    investval.growth.transition_path : The linear transition.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "Three-stage dividend discount model".

    Examples
    --------
    Coca-Cola (book illustration 13.8): EPS of $3.56 growing 9.10 % for five
    years with a 63.60 % payout and an 8.45 % cost of equity, a five-year
    transition, then 3 % growth, a 15 % ROE and a 9 % cost of equity:

    >>> from investval.dcf import ddm_three_stage
    >>> res = ddm_three_stage(
    ...     3.56,
    ...     0.091,
    ...     5,
    ...     5,
    ...     0.0845,
    ...     0.03,
    ...     payout_ratio=0.636,
    ...     stable_roe=0.15,
    ...     stable_cost_of_equity=0.09,
    ... )
    >>> round(res.terminal_value, 2), round(res.value, 2)
    (98.42, 67.15)
    """
    n1 = _count(n_years, "n_years")
    n2 = _count(n_transition_years, "n_transition_years")
    g = _scalar(high_growth, "high_growth")
    gn = _scalar(stable_growth, "stable_growth")
    payout = _scalar(payout_ratio, "payout_ratio")
    ke = _scalar(cost_of_equity, "cost_of_equity")
    ke_st = (
        ke
        if stable_cost_of_equity is None
        else _scalar(stable_cost_of_equity, "stable_cost_of_equity")
    )
    payout_st = _stable_rate_from_return(
        gn,
        stable_payout_ratio,
        stable_roe,
        ("stable_payout_ratio", "stable_roe"),
        payout=True,
    )

    def path(high: float, stable: float) -> np.ndarray:
        transition = transition_path(high, stable, n2) if n2 else np.empty(0)
        return np.concatenate((np.full(n1, high), transition))

    return ddm_n_stage(
        base_eps,
        path(g, gn),
        path(payout, payout_st),
        path(ke, ke_st),
        gn,
        stable_payout_ratio=payout_st,
        stable_cost_of_equity=ke_st,
    )
