r"""Terminal value (book chapter 12).

A discounted cash flow valuation forecasts cash flows for a finite number of
years and closes with a terminal value: what the firm (or its equity) is
worth at the end of the forecast. The book allows three ways to estimate it.

* **Liquidation value**: what buyers would pay for the accumulated assets,
  from their inflation-adjusted book value
  (:func:`liquidation_value_book`) or their earning power
  (:func:`liquidation_value_cash_flows`).
* **Multiple** of earnings, revenue or book value
  (:func:`terminal_value_multiple`); the book warns that a multiple taken
  from comparable firms turns the valuation into a relative one.
* **Stable growth**: cash flows growing at a constant rate forever,

  .. math::

      TV_n = \frac{CF_{n+1}}{r - g},

  (:func:`terminal_value_stable_growth`), with the reinvestment the growth
  requires tied to the return on new investments,
  :math:`\text{reinvestment rate} = g / ROC`
  (:func:`stable_reinvestment_rate`, :func:`terminal_value_from_earnings`).

Stable growth cannot exceed the growth rate of the economy, for which the
risk-free rate is a proxy; :func:`stable_growth_checks` tests this and the
other characteristics of a stable firm. :func:`distress_adjusted_value` and
:func:`cash_burn_ratio` handle the possibility that the firm does not
survive to reach its terminal value.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 12,
   "Closure in valuation: estimating terminal value".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._typing import FloatLike
from .._validation import apply_mask, combine_masks, domain_check, finalize, prepare
from ..tvm import annuity_present_value

__all__ = [
    "cash_burn_ratio",
    "distress_adjusted_value",
    "liquidation_value_book",
    "liquidation_value_cash_flows",
    "stable_growth_checks",
    "stable_reinvestment_rate",
    "terminal_value_from_earnings",
    "terminal_value_multiple",
    "terminal_value_stable_growth",
]

#: Range of betas the book recommends for the stable period: two thirds of
#: US firms have betas between 0.8 and 1.2 (ch. 12, footnote on p. 443 of the
#: Russian edition, data of 2011).
STABLE_BETA_RANGE = (0.8, 1.2)

#: Payout ratio below which a stable firm is suspect (ch. 13, troubleshooting
#: guides of the two- and three-stage dividend discount models).
MIN_STABLE_PAYOUT_RATIO = 0.40


def terminal_value_stable_growth(
    next_cash_flow: FloatLike, discount_rate: FloatLike, stable_growth: FloatLike
) -> Any:
    r"""Terminal value of cash flows growing at a constant rate forever.

    .. math::

        TV_n = \frac{CF_{n+1}}{r - g_n}.

    The same formula serves every model: dividends and the cost of equity
    (dividend discount model), free cash flows to equity and the cost of
    equity, free cash flows to the firm and the cost of capital, in each case
    with the discount rate of the stable period. The growth rate can be
    negative (a firm that shrinks a little every year).

    Parameters
    ----------
    next_cash_flow : float, array_like or pandas object
        Cash flow of the first year after the forecast, :math:`CF_{n+1}`.
    discount_rate : float, array_like or pandas object
        Discount rate of the stable period.
    stable_growth : float, array_like or pandas object
        Perpetual growth rate; must be below the discount rate and, by the
        book's rule of thumb, not above the risk-free rate.

    Returns
    -------
    float, ndarray or pandas object
        Value at the end of year *n* of all later cash flows.

    Raises
    ------
    ValueError
        If ``discount_rate <= stable_growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    terminal_value_from_earnings : Derives the cash flow from earnings and
        the reinvestment the growth requires.
    investval.tvm.growing_perpetuity_present_value : The underlying formula.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Stable growth model".

    Examples
    --------
    A firm with $100 million of cash flow shrinking 5 % a year forever at a
    10 % cost of capital (book, ch. 12, box on negative stable growth):

    >>> from investval.dcf import terminal_value_stable_growth
    >>> round(terminal_value_stable_growth(100.0 * 0.95, 0.10, -0.05), 1)
    633.3
    """
    cf, r, g = prepare(next_cash_flow, discount_rate, stable_growth)
    mask = domain_check(r <= g, "discount_rate must be greater than stable_growth")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = cf / (r - g)
    return finalize(apply_mask(result, mask))


def stable_reinvestment_rate(stable_growth: FloatLike, roc: FloatLike) -> Any:
    r"""Reinvestment rate consistent with stable growth.

    Growth equals reinvestment times the return on it, so a firm that grows
    at :math:`g` forever and earns :math:`ROC` on new investments must
    reinvest

    .. math::

        \text{reinvestment rate} = \frac{g}{ROC}

    of its earnings. The same relation gives the retention ratio of a
    dividend discount model (:math:`g / ROE`, so the payout ratio is
    :math:`1 - g / ROE`) and the equity reinvestment rate of an FCFE model.

    Parameters
    ----------
    stable_growth : float, array_like or pandas object
        Perpetual growth rate.
    roc : float, array_like or pandas object
        Return on new investments in the stable period: the return on
        capital for operating income, the return on equity for net income
        and EPS; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Share of earnings reinvested.

    Raises
    ------
    ValueError
        If ``roc`` is not positive and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    terminal_value_from_earnings : Terminal value using this rate.
    investval.dcf.stable_payout_ratio : The dividend counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Reinvestment and retention ratios".

    Examples
    --------
    Procter & Gamble growing 3 % a year with a 12 % stable ROE must retain a
    quarter of its earnings (book, ch. 12):

    >>> from investval.dcf import stable_reinvestment_rate
    >>> stable_reinvestment_rate(0.03, 0.12)
    0.25
    """
    g, roc_ = prepare(stable_growth, roc)
    mask = domain_check(roc_ <= 0.0, "roc must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = g / roc_
    return finalize(apply_mask(result, mask))


def terminal_value_from_earnings(
    next_earnings: FloatLike,
    discount_rate: FloatLike,
    stable_growth: FloatLike,
    roc: FloatLike,
) -> Any:
    r"""Terminal value with the reinvestment implied by stable growth.

    .. math::

        TV_n = \frac{E_{n+1} \, (1 - g / ROC)}{r - g}.

    Tying the reinvestment to the growth makes the terminal value depend on
    the excess return rather than on the growth rate: when the return on
    capital equals the cost of capital the terminal value is
    :math:`E_{n+1} / r` whatever the growth rate, because growth then adds
    no value.

    Parameters
    ----------
    next_earnings : float, array_like or pandas object
        Earnings of the first stable year: after-tax operating income
        :math:`EBIT_{n+1}(1 - t)` for the firm, net income or EPS for equity.
    discount_rate : float, array_like or pandas object
        Cost of capital (firm) or cost of equity (equity) of the stable
        period.
    stable_growth : float, array_like or pandas object
        Perpetual growth rate; must be below the discount rate.
    roc : float, array_like or pandas object
        Return on new investments in the stable period (return on capital,
        or return on equity for equity earnings); must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Value at the end of year *n*.

    Raises
    ------
    ValueError
        If ``discount_rate <= stable_growth`` or ``roc`` is not positive and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    stable_reinvestment_rate : The reinvestment rate :math:`g / ROC`.
    terminal_value_stable_growth : When the cash flow is known.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Stable growth and excess returns".

    Examples
    --------
    Alloy Mills (book illustration 12.2): after-tax operating income of
    $169.10 million in year 6, stable growth 5 %, return on capital 20 %,
    cost of capital 10 %:

    >>> from investval.dcf import terminal_value_from_earnings
    >>> round(terminal_value_from_earnings(169.10, 0.10, 0.05, 0.20), 1)
    2536.5
    """
    e, r, g, roc_ = prepare(next_earnings, discount_rate, stable_growth, roc)
    mask = combine_masks(
        domain_check(r <= g, "discount_rate must be greater than stable_growth"),
        domain_check(roc_ <= 0.0, "roc must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = e * (1.0 - g / roc_) / (r - g)
    return finalize(apply_mask(result, mask))


def terminal_value_multiple(metric: FloatLike, multiple: FloatLike) -> Any:
    """Terminal value as a multiple of earnings, revenue or book value.

    Simple, but the multiple drives the value; if it comes from comparable
    firms the valuation becomes a relative valuation, and if it comes from
    fundamentals it converges on the stable growth model. The book considers
    liquidation value and stable growth the only consistent closures of a
    discounted cash flow valuation.

    Parameters
    ----------
    metric : float, array_like or pandas object
        Revenue, earnings, EBITDA or book value in the terminal year (equity
        measures such as net income for an equity valuation).
    multiple : float, array_like or pandas object
        Multiple applied to it (value-to-sales, price-earnings, ...).

    Returns
    -------
    float, ndarray or pandas object
        ``metric * multiple``.

    See Also
    --------
    terminal_value_stable_growth : The consistent alternative.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Multiple approach".

    Examples
    --------
    Revenue of $6 billion in year 10 and a value-to-sales multiple of 2:

    >>> from investval.dcf import terminal_value_multiple
    >>> terminal_value_multiple(6.0, 2.0)
    12.0
    """
    m, x = prepare(metric, multiple)
    return finalize(m * x)


def liquidation_value_book(
    book_value: FloatLike,
    inflation: FloatLike,
    asset_age: FloatLike,
    *,
    debt: FloatLike = 0.0,
) -> Any:
    r"""Liquidation value from the book value of assets adjusted for inflation.

    .. math::

        LV = BV_n \, (1 + \pi)^{\text{average age of assets}} - D_n.

    The approach is simple but rests on accounting values and ignores the
    earning power of the assets.

    Parameters
    ----------
    book_value : float, array_like or pandas object
        Book value of the assets in the terminal year.
    inflation : float, array_like or pandas object
        Expected inflation rate per year over the life of the assets.
    asset_age : float, array_like or pandas object
        Average age of the assets in years.
    debt : float, array_like or pandas object, default 0.0
        Debt outstanding in the terminal year; subtract it to get the
        proceeds to equity investors.

    Returns
    -------
    float, ndarray or pandas object
        Expected liquidation value.

    Raises
    ------
    ValueError
        If ``inflation <= -1`` and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    liquidation_value_cash_flows : Value based on earning power.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Liquidation value".

    Examples
    --------
    Assets with a book value of $2 billion and an average age of five years,
    3 % inflation:

    >>> from investval.dcf import liquidation_value_book
    >>> round(liquidation_value_book(2.0, 0.03, 5), 3)
    2.319
    """
    bv, pi, age, d = prepare(book_value, inflation, asset_age, debt)
    mask = domain_check(pi <= -1.0, "inflation must be greater than -1")
    with np.errstate(invalid="ignore", divide="ignore"):
        result = bv * (1.0 + pi) ** age - d
    return finalize(apply_mask(result, mask))


def liquidation_value_cash_flows(
    cash_flow: FloatLike,
    discount_rate: FloatLike,
    n_years: FloatLike,
    *,
    debt: FloatLike = 0.0,
) -> Any:
    """Liquidation value from the cash flows the assets can still generate.

    A buyer of the assets pays the present value of the after-tax cash flows
    they generate over their remaining life: an annuity.

    Parameters
    ----------
    cash_flow : float, array_like or pandas object
        After-tax cash flow per year after the terminal year.
    discount_rate : float, array_like or pandas object
        Cost of capital of the buyer.
    n_years : float, array_like or pandas object
        Remaining life of the assets in years.
    debt : float, array_like or pandas object, default 0.0
        Debt outstanding in the terminal year, subtracted for an equity
        valuation.

    Returns
    -------
    float, ndarray or pandas object
        Present value of the cash flows at the end of the forecast period,
        less debt.

    Raises
    ------
    ValueError
        If ``discount_rate <= -1`` and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    liquidation_value_book : Value based on inflation-adjusted book value.
    investval.tvm.annuity_present_value : The annuity formula.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Liquidation value".

    Examples
    --------
    $400 million a year for 15 years at a 10 % cost of capital:

    >>> from investval.dcf import liquidation_value_cash_flows
    >>> round(liquidation_value_cash_flows(400.0, 0.10, 15), 1)
    3042.4
    """
    cf, r, n, d = prepare(cash_flow, discount_rate, n_years, debt)
    return finalize(annuity_present_value(cf, r, n) - d)


def distress_adjusted_value(
    going_concern_value: FloatLike,
    distress_sale_value: FloatLike,
    probability_of_distress: FloatLike,
) -> Any:
    r"""Value adjusted for the probability that the firm does not survive.

    A discounted cash flow value assumes a going concern. If the expected
    cash flows do not already reflect the chance of failure, the book
    weights the going-concern value and the proceeds of a distress sale:

    .. math::

        V = V_{DCF} (1 - p) + V_{distress} \, p.

    The loss comes from the discount of a distress sale to fair value, not
    from failure as such. Applying the adjustment to a firm whose cash flows
    and discount rate already reflect the risk counts the risk twice.

    Parameters
    ----------
    going_concern_value : float, array_like or pandas object
        Discounted cash flow value of the operating assets.
    distress_sale_value : float, array_like or pandas object
        Proceeds from selling the assets in distress.
    probability_of_distress : float, array_like or pandas object
        Probability that the firm fails, for example from its bond rating
        or a probit model; between 0 and 1.

    Returns
    -------
    float, ndarray or pandas object
        Adjusted value of the operating assets.

    Raises
    ------
    ValueError
        If the probability is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    cash_burn_ratio : A first indicator of distress risk.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Should you discount value for survival?".

    Examples
    --------
    DCF value $1,000 million, distress sale value $500 million, probability
    of distress 20 %:

    >>> from investval.dcf import distress_adjusted_value
    >>> distress_adjusted_value(1000.0, 500.0, 0.2)
    900.0
    """
    v, dv, p = prepare(
        going_concern_value, distress_sale_value, probability_of_distress
    )
    mask = domain_check(
        (p < 0.0) | (p > 1.0), "probability_of_distress must be between 0 and 1"
    )
    result = v * (1.0 - p) + dv * p
    return finalize(apply_mask(result, mask))


def cash_burn_ratio(cash: FloatLike, ebitda: FloatLike) -> Any:
    r"""Years until a money-losing firm runs out of cash.

    .. math::

        \text{cash burn ratio} = \frac{\text{cash}}{|EBITDA|}
        \quad (EBITDA < 0).

    A firm with positive EBITDA does not burn cash from operations; the
    ratio is then infinite.

    Parameters
    ----------
    cash : float, array_like or pandas object
        Cash balance; must be non-negative.
    ebitda : float, array_like or pandas object
        Annual earnings before interest, taxes, depreciation and
        amortisation.

    Returns
    -------
    float, ndarray or pandas object
        Years of cash at the current rate of losses (multiply by 12 for
        months), ``inf`` when EBITDA is not negative.

    Raises
    ------
    ValueError
        If ``cash`` is negative and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    distress_adjusted_value : Value adjusted for the risk of failure.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Life cycle and firm survival".

    Examples
    --------
    $1 billion of cash and EBITDA of -$1.5 billion last eight months:

    >>> from investval.dcf import cash_burn_ratio
    >>> round(cash_burn_ratio(1000.0, -1500.0) * 12, 1)
    8.0
    """
    c, e = prepare(cash, ebitda)
    mask = domain_check(c < 0.0, "cash must be non-negative")
    with np.errstate(divide="ignore", invalid="ignore"):
        burn = np.where(np.asarray(e) < 0.0, np.asarray(c) / -np.asarray(e), np.inf)
    if isinstance(c, (pd.Series, pd.DataFrame)) or isinstance(
        e, (pd.Series, pd.DataFrame)
    ):
        burn = (c * 0.0 + e * 0.0) + burn
    return finalize(apply_mask(burn, mask))


def stable_growth_checks(
    stable_growth: float,
    riskfree_rate: float,
    *,
    beta: float | None = None,
    payout_ratio: float | None = None,
    roc: float | None = None,
    cost_of_capital: float | None = None,
    reinvestment_rate: float | None = None,
    beta_range: tuple[float, float] = STABLE_BETA_RANGE,
    min_payout_ratio: float = MIN_STABLE_PAYOUT_RATIO,
) -> pd.DataFrame:
    """Check the inputs of a stable growth period against the book's rules.

    A firm in stable growth should look like one: growth no higher than the
    economy's (proxied by the risk-free rate), average risk, a payout ratio
    or reinvestment rate consistent with its growth, and small excess
    returns. Each rule is tested for the inputs given.

    Parameters
    ----------
    stable_growth : float
        Perpetual growth rate.
    riskfree_rate : float
        Risk-free rate of the currency of the valuation; stable growth must
        not exceed it.
    beta : float, optional
        Beta of the stable period; should lie in ``beta_range``.
    payout_ratio : float, optional
        Stable payout ratio; should be at least ``min_payout_ratio``.
    roc : float, optional
        Return on capital (or on equity) of the stable period.
    cost_of_capital : float, optional
        Cost of capital (or of equity); with ``roc`` checks that growth does
        not destroy value (``roc >= cost_of_capital``).
    reinvestment_rate : float, optional
        Reinvestment rate (or equity reinvestment or retention ratio) of the
        stable period; with ``roc`` checks that it is at least
        ``stable_growth / roc``, the reinvestment the growth requires.
    beta_range : tuple of float, default (0.8, 1.2)
        Acceptable betas for a stable firm. The default is the book's rule
        of thumb (ch. 12, footnote on p. 443 of the Russian edition: two
        thirds of US firms had betas between 0.8 and 1.2 in 2011).
    min_payout_ratio : float, default 0.40
        Lowest plausible payout ratio of a stable firm, from the
        troubleshooting guides of chapter 13.

    Returns
    -------
    pandas.DataFrame
        One row per rule tested (``growth``, ``beta``, ``payout_ratio``,
        ``excess_return``, ``reinvestment_rate``) with the columns
        ``value``, ``lower`` and ``upper`` (bounds, ``nan`` when open),
        ``passed`` and a readable ``rule``.

    See Also
    --------
    stable_reinvestment_rate : The reinvestment stable growth requires.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12, "Constraints on stable growth" and "Characteristics of stable
       growth firms"; ch. 13 and 14, troubleshooting guides.

    Examples
    --------
    Procter & Gamble's stable period (book illustration 12.3):

    >>> from investval.dcf import stable_growth_checks
    >>> report = stable_growth_checks(0.03, 0.035, beta=1.0, payout_ratio=0.75)
    >>> report["passed"].tolist()
    [True, True, True]
    """
    nan = float("nan")
    rows: dict[str, tuple[float, float, float, bool, str]] = {}
    g = float(stable_growth)
    rf = float(riskfree_rate)
    rows["growth"] = (g, nan, rf, g <= rf, "stable growth <= risk-free rate")
    if beta is not None:
        lo, hi = (float(b) for b in beta_range)
        b = float(beta)
        rows["beta"] = (b, lo, hi, lo <= b <= hi, "beta close to 1 (average risk)")
    if payout_ratio is not None:
        p = float(payout_ratio)
        rows["payout_ratio"] = (
            p,
            float(min_payout_ratio),
            nan,
            p >= min_payout_ratio,
            "payout ratio of a stable firm",
        )
    if roc is not None and cost_of_capital is not None:
        excess = float(roc) - float(cost_of_capital)
        rows["excess_return"] = (
            excess,
            0.0,
            nan,
            excess >= 0.0,
            "return on capital >= cost of capital",
        )
    if roc is not None and reinvestment_rate is not None:
        required = g / float(roc)
        rate = float(reinvestment_rate)
        rows["reinvestment_rate"] = (
            rate,
            required,
            nan,
            rate >= required - 1e-12,
            "reinvestment >= stable growth / return on capital",
        )
    return pd.DataFrame.from_dict(
        rows, orient="index", columns=["value", "lower", "upper", "passed", "rule"]
    )
