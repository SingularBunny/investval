r"""Valuing firms with negative or abnormal earnings (book chapter 22).

A firm that loses money, or earns far less than usual, breaks the standard
valuation: growth rates cannot be applied to negative earnings, the
fundamentals of growth (return on capital, reinvestment rate) are computed
from those earnings, taxes depend on accumulated losses and the firm may not
survive as a going concern. The chapter's remedy depends on *why* earnings
are negative [1]_:

==========================================  ==========================================
Cause                                       Remedy and functions
==========================================  ==========================================
One-time event (strike, lawsuit, recall)    Add back the charge, net of its tax
                                            benefit
                                            (:func:`investval.accounting.normalized_earnings`)
Cyclical firm at the bottom of the cycle    Higher near-term growth, or normalized
                                            earnings: average earnings
                                            (:func:`normalized_earnings_average`),
                                            or an average margin or return applied
                                            to today's revenue or capital
                                            (:func:`normalized_earnings_scaled`)
Commodity firm                              Earnings at a normal commodity price
                                            (:func:`normalized_earnings_commodity_price`),
                                            or from a regression of operating
                                            income on the price
                                            (:func:`normalized_earnings_regression`)
Long-term operating problems                Margins moving to the industry average
                                            (:func:`investval.growth.transition_path`)
Too much debt, no imminent default          Debt ratio, beta and cost of debt moving
                                            to targets (:func:`delayed_transition_path`,
                                            :func:`cost_of_capital_path`)
Too much debt, default likely               Weight the going concern and a distress
                                            sale by the probability of distress
                                            (:func:`probability_of_distress_from_bond_price`,
                                            :func:`probability_of_distress_from_rating`,
                                            :func:`distress_sale_proceeds`,
                                            :func:`fcff_distress_adjusted`)
Life cycle (infrastructure, young firms)    Forecast the cash flows through the life
                                            cycle (chapter 23; patents: real
                                            options, chapter 28)
==========================================  ==========================================

The distress-adjusted value of equity is

.. math::

    E = E_{\text{going concern}} (1 - p) + E_{\text{distress}} \, p,

where the annual probability of distress :math:`\pi` solves the bond
pricing equation with expected coupons and principal discounted at the
risk-free rate,

.. math::

    P = \sum_{t=1}^{N} \frac{C (1 - \pi)^t}{(1 + r_f)^t}
      + \frac{F (1 - \pi)^N}{(1 + r_f)^N},

and :math:`p = 1 - (1 - \pi)^n` cumulates it over the forecast
(:func:`cumulative_probability_of_distress`); :func:`load_default_probabilities`
gives the cumulative probabilities by rating of table 22.1.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 22,
   "Valuing firms with negative or abnormal earnings".
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ._typing import FloatLike
from ._validation import (
    align_pandas,
    apply_mask,
    as_1d,
    combine_masks,
    domain_check,
    finalize,
    prepare,
    wrap_like,
)
from .cost_of_capital import after_tax_cost_of_debt, capm_cost_of_equity, wacc
from .dcf import DCFResult, distress_adjusted_value
from .growth import transition_path
from .young_firms import fcff_revenue_driven

__all__ = [
    "DistressAdjustedResult",
    "cost_of_capital_path",
    "cumulative_probability_of_distress",
    "delayed_transition_path",
    "distress_equity_value",
    "distress_sale_proceeds",
    "fcff_distress_adjusted",
    "load_default_probabilities",
    "normalized_earnings_average",
    "normalized_earnings_commodity_price",
    "normalized_earnings_regression",
    "normalized_earnings_scaled",
    "probability_of_distress_from_bond_price",
    "probability_of_distress_from_rating",
]

_BOOK = "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012)"

#: Table 22.1 (p. 867 of the Russian edition): cumulative probability of
#: default over 5 and 10 years by bond rating, from E. I. Altman (2010).
_DEFAULT_PROBABILITIES = (
    ("AAA", 0.0003, 0.0006),
    ("AA", 0.0039, 0.0047),
    ("A", 0.0061, 0.0119),
    ("BBB", 0.0641, 0.0772),
    ("BB", 0.1163, 0.1948),
    ("B", 0.2938, 0.3868),
    ("CCC", 0.4853, 0.6167),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _periods(x: Any, name: str) -> Any:
    """Coerce a history (periods on the last axis) and check it is not empty."""
    (values,) = prepare(x, names=(name,))
    n = values.shape[-1] if np.ndim(values) else 1
    if n == 0:
        raise ValueError(f"{name} must contain at least one period")
    return values


def _reduce(x: Any, how: str) -> Any:
    """Mean, sum or any over periods.

    Periods are the index of a Series, the columns of a DataFrame and the
    last axis of an array. Missing values propagate.
    """
    if isinstance(x, pd.Series):
        if how == "any":
            return np.bool_(x.any())
        return np.float64(getattr(x, how)(skipna=False))
    if isinstance(x, pd.DataFrame):
        if how == "any":
            return x.any(axis=1)
        return getattr(x, how)(axis=1, skipna=False)
    arr = np.asarray(x)
    if arr.ndim == 0:
        return arr
    return getattr(arr, how)(axis=-1)


def _count(value: Any, name: str, minimum: int) -> int:
    """Validate a number of years (structural check)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    if value < minimum:
        raise ValueError(
            f"{name} must be an integer of at least {minimum}; got {value}"
        )
    return int(value)


def _scalar(value: Any, name: str) -> float:
    """Validate a scalar input of a model."""
    if isinstance(value, (pd.Series, pd.DataFrame)) or np.ndim(value) != 0:
        raise TypeError(f"{name} must be a scalar; got {type(value).__name__}")
    return float(value)


def _per_year(x: Any, n: int, name: str) -> np.ndarray:
    """Broadcast a scalar or check a per-year sequence of length ``n``."""
    if np.ndim(x) == 0 and not isinstance(x, pd.Series):
        return np.full(n, float(x))
    values, _ = as_1d(x, name)
    if values.size != n:
        raise ValueError(
            f"{name} must be a scalar or have one value per year ({n}); "
            f"got {values.size}"
        )
    return values


def _align_years(**inputs: Any) -> dict[str, Any]:
    """Align the per-year Series among ``inputs`` on their labels.

    Series are aligned with :func:`investval._validation.align_pandas`, as
    pandas arithmetic does (the same labels in another order are matched,
    never paired by position). Series whose labels differ, not only in
    order, describe different years: a structural error.
    """
    aligned = dict(zip(inputs, align_pandas(*inputs.values()), strict=True))
    series = [name for name, value in inputs.items() if isinstance(value, pd.Series)]
    if any(len(aligned[name]) != len(inputs[name]) for name in series):
        labels = "; ".join(f"{name} {list(inputs[name].index)}" for name in series)
        raise ValueError(f"the per-year Series must have the same labels; got {labels}")
    return aligned


def _normalize_rating(rating: str) -> str:
    """Upper case without blanks; en dash and minus sign read as a hyphen."""
    return rating.strip().upper().replace("–", "-").replace("−", "-")


# ---------------------------------------------------------------------------
# Normalizing earnings
# ---------------------------------------------------------------------------


def normalized_earnings_average(earnings: Any) -> Any:
    r"""Normalized earnings as the average of past earnings.

    The simplest answer to "what would the firm earn in a normal year?": the
    average of its earnings in money over enough years to cover a whole
    business cycle, five to ten for a cyclical firm. It suits a firm whose
    size has not changed over the period; for a firm that has grown or
    shrunk, average a margin or a return instead
    (:func:`normalized_earnings_scaled`).

    Parameters
    ----------
    earnings : array_like or pandas object
        Past earnings (operating income, net income or EPS), periods along
        the last axis: the index of a Series, the columns of a DataFrame
        (one row per firm), the last axis of an array. Losses enter with
        their sign; missing values make the result missing.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\bar{E} = \frac{1}{n} \sum_{t=1}^{n} E_t`: a float for a
        single history, one value per row of a DataFrame or 2-D array.

    Raises
    ------
    ValueError
        If ``earnings`` has no period.

    See Also
    --------
    normalized_earnings_scaled : Average margin or return applied to the
        current size of the firm.
    investval.accounting.normalized_earnings : Remove one-time items from a
        single year.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Firms with temporary problems: normalizing earnings".

    Examples
    --------
    Toyota's operating income, in yen millions, fiscal years 1998-2008 and
    the 2009 estimate (book illustration 22.3):

    >>> from investval.negative_earnings import normalized_earnings_average
    >>> ebit = [
    ...     779_800,
    ...     774_947,
    ...     775_982,
    ...     870_131,
    ...     1_123_475,
    ...     1_363_680,
    ...     1_666_894,
    ...     1_672_187,
    ...     1_878_342,
    ...     2_238_683,
    ...     2_270_375,
    ...     267_904,
    ... ]
    >>> round(normalized_earnings_average(ebit))
    1306867

    Revenue more than doubled over the period, so the book judges this
    average too low and prefers the average margin.
    """
    values = _periods(earnings, "earnings")
    return finalize(_reduce(values, "mean"))


def normalized_earnings_scaled(
    earnings: Any,
    scale: Any,
    current_scale: FloatLike,
    *,
    aggregate: bool = False,
) -> Any:
    r"""Normalized earnings from an average margin or return and today's size.

    Averaging earnings relative to the size of the firm, rather than in
    money, lets the normalized earnings reflect what the firm is today:

    * operating income over revenue (the operating margin) applied to
      current revenue gives normalized operating income; the book prefers
      revenue because it is harder to manipulate than earnings;
    * after-tax operating income over invested capital (the return on
      capital) applied to current invested capital gives normalized
      after-tax operating income;
    * net income over book equity (the return on equity) applied to current
      book equity gives normalized net income.

    Parameters
    ----------
    earnings : array_like or pandas object
        Past earnings, periods along the last axis (the index of a Series,
        the columns of a DataFrame with one row per firm).
    scale : array_like or pandas object
        The measure of size of the same periods: revenue, invested capital
        or book equity; must be positive.
    current_scale : float, array_like or pandas object
        Today's revenue, invested capital or book equity (one per firm).
    aggregate : bool, default False
        ``False`` averages the yearly ratios, as the book does for Toyota;
        ``True`` pools the periods, total earnings over total scale, which
        weights the large years more.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\overline{E / S} \times S_0` (or
        :math:`\sum E_t / \sum S_t \times S_0` when pooled).

    Raises
    ------
    ValueError
        If the history is empty, or (``invalid`` option ``"raise"``) if
        ``scale`` is not positive in some period.

    See Also
    --------
    normalized_earnings_average : Average earnings in money.
    investval.accounting.return_on_capital : The return on capital of each
        year.

    Notes
    -----
    An industry-average margin applied to current revenue is the same idea
    with the ratio taken from comparable firms; the book warns that it
    understates the earnings of a firm that is more profitable than its
    peers.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Firms with temporary problems: normalizing earnings".

    Examples
    --------
    Toyota (book illustration 22.3): the average operating margin of
    1998-2009, 7.33 %, applied to revenue of 22,661 billion yen in 2009:

    >>> from investval.negative_earnings import normalized_earnings_scaled
    >>> ebit = [
    ...     779_800,
    ...     774_947,
    ...     775_982,
    ...     870_131,
    ...     1_123_475,
    ...     1_363_680,
    ...     1_666_894,
    ...     1_672_187,
    ...     1_878_342,
    ...     2_238_683,
    ...     2_270_375,
    ...     267_904,
    ... ]
    >>> revenue = [
    ...     11_678_400,
    ...     12_749_010,
    ...     12_879_560,
    ...     13_424_420,
    ...     15_106_300,
    ...     16_054_290,
    ...     17_294_760,
    ...     18_551_530,
    ...     21_036_910,
    ...     23_948_090,
    ...     26_289_240,
    ...     22_661_325,
    ... ]
    >>> round(normalized_earnings_scaled(ebit, revenue, 22_661_325) / 1000, 1)
    1660.7

    An average return on capital of 12 % and $1,000 million of capital
    today give $120 million (ch. 22):

    >>> normalized_earnings_scaled([90.0, 150.0], [1000.0, 1000.0], 1000.0)
    120.0
    """
    e = _periods(earnings, "earnings")
    s = _periods(scale, "scale")
    e, s, c = prepare(e, s, current_scale, names=("earnings", "scale", "current_scale"))
    mask = domain_check(
        _reduce(s <= 0.0, "any"), "scale must be positive in every period"
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if aggregate:
            # Broadcast both terms before summing (a scalar scale counts once
            # per period).
            total_e = _reduce(e + 0.0 * s, "sum")
            total_s = _reduce(s + 0.0 * e, "sum")
            ratio = total_e / total_s
        else:
            ratio = _reduce(e / s, "mean")
        result = ratio * c
    return finalize(apply_mask(result, mask))


def normalized_earnings_commodity_price(
    ebit: FloatLike,
    revenue: FloatLike,
    commodity_price: FloatLike,
    normal_commodity_price: FloatLike,
) -> Any:
    r"""Operating income restated at a normal commodity price.

    A commodity firm valued at the top or the bottom of the price cycle
    inherits the price of that year. The book restates revenue at the
    average price over the cycle and keeps operating expenses unchanged, so
    the whole revenue difference flows to operating income:

    .. math::

        R^* = R \, \frac{P_{normal}}{P}, \qquad
        EBIT^* = R^* - (R - EBIT) = EBIT + R \left(\frac{P_{normal}}{P} - 1
        \right).

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Operating income of the year.
    revenue : float, array_like or pandas object
        Revenue of the year.
    commodity_price : float, array_like or pandas object
        Price (or price index) of the commodity in that year; must be
        positive.
    normal_commodity_price : float, array_like or pandas object
        Normal price, for example the average over the last cycle (ten years
        in the book); must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Restated operating income :math:`EBIT^*`. The restated revenue is
        :math:`R \, P_{normal} / P`.

    Raises
    ------
    ValueError
        If a price is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    normalized_earnings_regression : Operating income from a regression on
        the commodity price.
    investval.accounting.return_on_capital : Normalized return on capital
        from the restated income.

    Notes
    -----
    The danger the book points out: the price may stay far above or below
    its historical average for a long time. Prices from futures markets are
    the alternative forecast; the option to produce more when prices rise
    is valued with real options (ch. 28).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Valuing commodity and natural resource firms".

    Examples
    --------
    Aracruz Celulose in 2000 (book illustration 22.4): revenue of 1342 and
    operating income of 666 million reais at a paper price index of 109.39,
    against a 1991-2000 average of 102.58:

    >>> from investval.negative_earnings import normalized_earnings_commodity_price
    >>> round(normalized_earnings_commodity_price(666.0, 1342.0, 109.39, 102.58))
    582
    """
    e, r, p, pn = prepare(
        ebit,
        revenue,
        commodity_price,
        normal_commodity_price,
        names=("ebit", "revenue", "commodity_price", "normal_commodity_price"),
    )
    mask = combine_masks(
        domain_check(p <= 0.0, "commodity_price must be positive"),
        domain_check(pn <= 0.0, "normal_commodity_price must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = e + r * (pn / p - 1.0)
    return finalize(apply_mask(result, mask))


def normalized_earnings_regression(
    commodity_price: FloatLike, intercept: FloatLike, slope: FloatLike
) -> Any:
    r"""Operating income predicted by a regression on the commodity price.

    Regressing a commodity firm's operating income on the price of its
    commodity over a long period measures how much of the income is price:

    .. math::

        EBIT = a + b \, P_{commodity}.

    The fitted line gives the income to expect at today's price, or at a
    normal price, instead of the income of a year with an unusual price.
    Fit the regression with :class:`investval.risk.FactorRegression` (the
    price is a single factor) and pass ``intercept_`` and ``coef_[0]``.

    Parameters
    ----------
    commodity_price : float, array_like or pandas object
        Price at which to normalize the income (today's or a normal price).
    intercept : float, array_like or pandas object
        Intercept *a* of the regression.
    slope : float, array_like or pandas object
        Slope *b*: change in operating income per unit of the price.

    Returns
    -------
    float, ndarray or pandas object
        :math:`a + b \, P`.

    See Also
    --------
    investval.risk.FactorRegression : Least-squares fit of the regression.
    normalized_earnings_commodity_price : Restate revenue at a normal price.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Valuing commodity and natural resource firms".

    Examples
    --------
    Exxon Mobil (book illustration 22.5): operating income regressed on the
    average oil price over 1985-2008 gives -6395 + 911.32 x price
    ($ millions, R-squared 90.2 %). With oil at $45 a barrel in March 2009:

    >>> from investval.negative_earnings import normalized_earnings_regression
    >>> round(normalized_earnings_regression(45.0, -6395.0, 911.32), 1)
    34614.4

    The same regression fitted on prices and incomes:

    >>> import numpy as np
    >>> from investval.risk import FactorRegression
    >>> prices = np.array([20.0, 40.0, 60.0, 80.0])
    >>> est = FactorRegression().fit(prices, -6395.0 + 911.32 * prices)
    >>> round(normalized_earnings_regression(45.0, est.intercept_, est.coef_[0]), 1)
    34614.4
    """
    p, a, b = prepare(
        commodity_price,
        intercept,
        slope,
        names=("commodity_price", "intercept", "slope"),
    )
    return finalize(a + b * p)


# ---------------------------------------------------------------------------
# Probability of distress
# ---------------------------------------------------------------------------


def probability_of_distress_from_bond_price(
    price: FloatLike,
    face_value: FloatLike,
    coupon_rate: FloatLike,
    riskfree_rate: FloatLike,
    n_years: FloatLike,
) -> Any:
    r"""Annual probability of distress implied by the price of a bond.

    If the firm's bonds trade, their price says how likely investors think
    a default is. The book solves for the annual probability of distress
    :math:`\pi` that makes the expected coupons and principal, discounted at
    the risk-free rate, equal to the price:

    .. math::

        P = \sum_{t=1}^{N} \frac{C (1 - \pi)^t}{(1 + r_f)^t}
          + \frac{F (1 - \pi)^N}{(1 + r_f)^N}.

    Each term is a promised payment discounted at
    :math:`(1 + r_f) / (1 - \pi) - 1`, which is therefore the bond's yield
    to maturity *y*; so :math:`\pi = 1 - (1 + r_f) / (1 + y)` exactly.

    Parameters
    ----------
    price : float, array_like or pandas object
        Market price of the bond; must be positive.
    face_value : float, array_like or pandas object
        Principal repaid at maturity, in the units of ``price`` (1000 for a
        price of 974, or 100 for a price quoted as 97.4 % of par).
    coupon_rate : float, array_like or pandas object
        Annual coupon rate as a decimal of face value (coupons paid once a
        year).
    riskfree_rate : float, array_like or pandas object
        Risk-free rate for the bond's maturity, in its currency.
    n_years : float, array_like or pandas object
        Years to maturity; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Annual probability of distress, assumed constant over the life of
        the bond.

    Raises
    ------
    ValueError
        If ``price``, ``face_value`` or ``n_years`` is not positive,
        ``riskfree_rate`` is not above -1, or the price exceeds the value of
        the bond at the risk-free rate (which would mean a negative
        probability), and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    cumulative_probability_of_distress : Probability over several years.
    probability_of_distress_from_rating : Historical default rates by
        rating.
    investval.tvm.bond_yield : The bond's yield *y*; the probability equals
        :math:`1 - (1 + r_f) / (1 + y)`.

    Notes
    -----
    The book's caveats: the probability is assumed constant, whereas default
    risk is usually higher in the early years; and the price also reflects
    what bondholders recover in default and the liquidity of the bond, so
    the estimate overstates the probability of default proper.

    The equation is solved for :math:`\pi` directly with Brent's method on
    [0, 1]: the bond's value falls from its risk-free value at
    :math:`\pi = 0` to zero at :math:`\pi = 1`, so every positive price up
    to the risk-free value has a solution, including the price of a bond
    trading at a fraction of a percent of par.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Distress-adjusted discounted cash flows".

    Examples
    --------
    MGM Resorts in May 2011 (book illustration 22.8): a seven-year bond with
    a 7.625 % coupon at 97.4 % of par, risk-free rate 3.5 %:

    >>> from investval.negative_earnings import (
    ...     cumulative_probability_of_distress,
    ...     probability_of_distress_from_bond_price,
    ... )
    >>> annual = probability_of_distress_from_bond_price(
    ...     974.0, 1000.0, 0.07625, 0.035, 7
    ... )
    >>> round(annual, 4)
    0.0428
    >>> round(cumulative_probability_of_distress(annual, 10), 4)
    0.3542
    """
    p, f, c, rf, n = prepare(
        price,
        face_value,
        coupon_rate,
        riskfree_rate,
        n_years,
        names=("price", "face_value", "coupon_rate", "riskfree_rate", "n_years"),
    )
    inputs = (p, f, c, rf, n)
    mask = combine_masks(
        domain_check((p <= 0.0) | (f <= 0.0), "price and face_value must be positive"),
        domain_check(n <= 0.0, "n_years must be positive"),
        domain_check(rf <= -1.0, "riskfree_rate must be greater than -1"),
    )
    arrays = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in inputs))
    shape = arrays[0].shape
    bad = np.broadcast_to(
        np.asarray(False if mask is None else mask, dtype=bool), shape
    )
    result = np.full(shape, np.nan)
    above = np.zeros(shape, dtype=bool)
    for idx in np.ndindex(shape):
        if not bad[idx]:
            result[idx], above[idx] = _distress_probability(
                *(float(a[idx]) for a in arrays)
            )
    domain_check(
        above,
        "price must not exceed the value of the bond at the risk-free rate "
        "(the probability of distress would be negative)",
    )
    return wrap_like(np.where(above, np.nan, result), *inputs)


def _bond_value_at(
    probability: float, face: float, coupon: float, riskfree: float, n: float
) -> float:
    r"""Expected coupons and principal discounted at the risk-free rate.

    With :math:`q = (1 - \pi) / (1 + r_f)` the bond pays
    :math:`C q (1 - q^N) / (1 - q) + F q^N`; ``1 - q`` is computed as
    :math:`(r_f + \pi) / (1 + r_f)`, without cancellation near ``q = 1``.
    """
    if probability >= 1.0:
        return 0.0
    log_q = math.log1p(-probability) - math.log1p(riskfree)
    exponent = n * log_q
    if exponent > 700.0:  # q > 1 (negative rate) over a very long life
        return math.inf
    q_n = math.exp(exponent)
    one_minus_q = (riskfree + probability) / (1.0 + riskfree)
    if one_minus_q == 0.0:
        annuity = n
    else:
        annuity = math.exp(log_q) * -math.expm1(exponent) / one_minus_q
    return coupon * face * annuity + face * q_n


def _distress_probability(
    price: float, face: float, coupon: float, riskfree: float, n: float
) -> tuple[float, bool]:
    r"""Annual probability of distress solving the bond equation, scalar inputs.

    Returns the probability and whether the price exceeds the bond's value
    at the risk-free rate (no probability in [0, 1] then solves it). The
    bond's value falls from its risk-free value at :math:`\pi = 0` to zero
    at :math:`\pi = 1`, so Brent's method on [0, 1] always brackets the
    root of a valid price.
    """
    if not all(map(math.isfinite, (price, face, coupon, riskfree, n))):
        return math.nan, False

    def gap(probability: float) -> float:
        return _bond_value_at(probability, face, coupon, riskfree, n) - price

    risk_free_gap = gap(0.0)
    if risk_free_gap < -1e-12 * price:
        return math.nan, True
    if risk_free_gap <= 0.0:
        return 0.0, False
    lo, hi = 0.0, 1.0
    for _ in range(200):  # bisect past an infinite value (negative rate, long life)
        if math.isfinite(gap(lo)):
            break
        mid = (lo + hi) / 2.0
        if gap(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    if gap(hi) == 0.0:
        return hi, False
    return float(brentq(gap, lo, hi, xtol=1e-15, maxiter=500)), False


def cumulative_probability_of_distress(
    probability_of_distress: FloatLike, n_years: FloatLike
) -> Any:
    r"""Probability of distress over several years from an annual probability.

    .. math::

        p_n = 1 - (1 - \pi)^n.

    The book cumulates the annual probability implied by a bond price over
    the ten years of its forecast, to compare it with the ten-year default
    rates by rating of table 22.1.

    Parameters
    ----------
    probability_of_distress : float, array_like or pandas object
        Annual probability :math:`\pi`; between 0 and 1.
    n_years : float, array_like or pandas object
        Number of years; must be non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Probability of distress at some time within ``n_years``.

    Raises
    ------
    ValueError
        If the probability is outside [0, 1] or ``n_years`` is negative and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    probability_of_distress_from_bond_price : The annual probability.
    investval.dcf.distress_adjusted_value : Weight the going-concern and
        distress values.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Distress-adjusted discounted cash flows".

    Examples
    --------
    MGM Resorts (book illustration 22.8): 4.28 % a year over ten years.

    >>> from investval.negative_earnings import cumulative_probability_of_distress
    >>> round(cumulative_probability_of_distress(0.0428, 10), 4)
    0.3543
    """
    p, n = prepare(
        probability_of_distress, n_years, names=("probability_of_distress", "n_years")
    )
    mask = combine_masks(
        domain_check(
            (p < 0.0) | (p > 1.0), "probability_of_distress must be between 0 and 1"
        ),
        domain_check(n < 0.0, "n_years must be non-negative"),
    )
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        result = 1.0 - (1.0 - p) ** n
    return finalize(apply_mask(result, mask))


def load_default_probabilities() -> pd.DataFrame:
    """Cumulative probability of default by bond rating (table 22.1).

    Returns
    -------
    pandas.DataFrame
        One row per rating from AAA to CCC (index ``rating``) and one column
        per horizon in years, 5 and 10 (columns ``n_years``): the share of
        bonds with that rating that defaulted within the horizon, as a
        decimal. ``attrs["source"]`` and ``attrs["as_of"]`` document the
        origin of the data. Each call returns a fresh copy.

    See Also
    --------
    probability_of_distress_from_rating : Look up a rating.

    Notes
    -----
    The rates are historical (Altman's study of 2010); a current study, or
    the probability implied by the firm's own bonds
    (:func:`probability_of_distress_from_bond_price`), can replace them.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, table 22.1; E. I. Altman, 2010.

    Examples
    --------
    >>> from investval.negative_earnings import load_default_probabilities
    >>> table = load_default_probabilities()
    >>> float(table.loc["CCC", 10])
    0.6167
    >>> table.attrs["as_of"]
    '2010'
    """
    frame = pd.DataFrame(
        [row[1:] for row in _DEFAULT_PROBABILITIES],
        index=pd.Index([row[0] for row in _DEFAULT_PROBABILITIES], name="rating"),
        columns=pd.Index([5, 10], name="n_years"),
    )
    frame.attrs["source"] = (
        f"{_BOOK}, ch. 22, table 22.1; underlying data: E. I. Altman (2010), "
        "cumulative default rates of corporate bonds by original rating"
    )
    frame.attrs["as_of"] = "2010"
    return frame


def probability_of_distress_from_rating(
    rating: Any, *, n_years: int = 10, table: pd.DataFrame | None = None
) -> Any:
    """Cumulative probability of default for a bond rating.

    A firm with a bond rating but no traded bonds can borrow the historical
    default experience of bonds with the same rating (table 22.1).

    Parameters
    ----------
    rating : str, array_like of str or pandas object
        Rating on the S&P scale, such as ``"BBB"`` or ``"CCC"``. Notched
        ratings fall into their letter grade (``"BB+"`` reads as ``"BB"``),
        as in the table; case, blanks and the en dash of printed ratings are
        ignored. ``None`` or ``NaN`` give a missing probability.
    n_years : int, default 10
        Horizon in years; must be a column of the table (5 or 10 in table
        22.1). The book takes the ten-year rate to match a ten-year
        forecast (illustration 22.8).
    table : pandas.DataFrame, optional
        Ratings as the index and horizons as the columns, like
        :func:`load_default_probabilities`, which is the default.

    Returns
    -------
    float, ndarray or pandas object
        Probability that the firm defaults within ``n_years``.

    Raises
    ------
    ValueError
        If a rating is not in the table or ``n_years`` is not one of its
        horizons.

    See Also
    --------
    load_default_probabilities : The table.
    probability_of_distress_from_bond_price : Probability from the price of
        the firm's bonds.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Distress-adjusted discounted cash flows", table 22.1.

    Examples
    --------
    MGM Resorts was rated CCC in May 2011 (book illustration 22.8):

    >>> from investval.negative_earnings import probability_of_distress_from_rating
    >>> probability_of_distress_from_rating("CCC")
    0.6167
    >>> probability_of_distress_from_rating(["BBB", "BB+"], n_years=5)
    array([0.0641, 0.1163])
    """
    frame = load_default_probabilities() if table is None else table
    if n_years not in frame.columns:
        raise ValueError(
            f"n_years must be one of the table's horizons {list(frame.columns)}; "
            f"got {n_years!r}"
        )
    lookup = {_normalize_rating(str(r)): float(v) for r, v in frame[n_years].items()}

    def one(r: Any) -> float:
        if r is None or (not isinstance(r, str) and pd.isna(r)):
            return float("nan")
        key = _normalize_rating(str(r))
        if key not in lookup:
            key = key.rstrip("+-")
        if key not in lookup:
            raise ValueError(f"unknown rating {r!r}; the table has {list(lookup)}")
        return lookup[key]

    if isinstance(rating, str):
        return one(rating)
    if isinstance(rating, pd.Series):
        return pd.Series(
            [one(r) for r in rating],
            index=rating.index,
            name="probability_of_distress",
            dtype=np.float64,
        )
    arr = np.asarray(rating, dtype=object)
    out = np.array([one(r) for r in arr.ravel()], dtype=np.float64).reshape(arr.shape)
    if isinstance(rating, pd.DataFrame):
        return pd.DataFrame(out, index=rating.index, columns=rating.columns)
    return finalize(out)


# ---------------------------------------------------------------------------
# Value in distress
# ---------------------------------------------------------------------------


def distress_sale_proceeds(
    book_value: FloatLike, proceeds_to_book: FloatLike, liquidation_cost_rate: FloatLike
) -> Any:
    r"""Cash raised by selling the assets in distress.

    A firm forced to sell its assets quickly accepts a discount on their
    fair value and pays legal and transaction costs. The book estimates the
    proceeds from the book value of the assets:

    .. math::

        V_{distress} = BV \times \frac{\text{proceeds}}{BV}
        \times (1 - \text{liquidation costs}).

    Parameters
    ----------
    book_value : float, array_like or pandas object
        Book value of the assets sold; must be non-negative.
    proceeds_to_book : float, array_like or pandas object
        Sale price as a share of book value (0.80 for 80 %); must be
        non-negative. The book warns that book value is almost never a
        liquidation value: distressed assets earn less than they cost.
    liquidation_cost_rate : float, array_like or pandas object
        Costs of the sale as a share of the proceeds; between 0 and 1.

    Returns
    -------
    float, ndarray or pandas object
        Net proceeds of the distress sale, before repaying debt.

    Raises
    ------
    ValueError
        If an input is outside its domain and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    distress_equity_value : What is left for equity after the debt.
    investval.dcf.liquidation_value_cash_flows : Liquidation value from the
        cash flows the assets generate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Liquidation value" and "Distress-adjusted discounted cash
       flows".

    Examples
    --------
    MGM Resorts (book illustration 22.8): assets with a book value of
    $14,548 million sold at 80 % of book, with liquidation costs of 5 % of
    the proceeds:

    >>> from investval.negative_earnings import distress_sale_proceeds
    >>> round(distress_sale_proceeds(14_548.0, 0.80, 0.05), 2)
    11056.48
    """
    bv, r, c = prepare(
        book_value,
        proceeds_to_book,
        liquidation_cost_rate,
        names=("book_value", "proceeds_to_book", "liquidation_cost_rate"),
    )
    mask = combine_masks(
        domain_check(bv < 0.0, "book_value must be non-negative"),
        domain_check(r < 0.0, "proceeds_to_book must be non-negative"),
        domain_check(
            (c < 0.0) | (c > 1.0), "liquidation_cost_rate must be between 0 and 1"
        ),
    )
    result = bv * r * (1.0 - c)
    return finalize(apply_mask(result, mask))


def distress_equity_value(distress_sale_value: FloatLike, debt: FloatLike) -> Any:
    r"""Value of equity when the firm fails: what is left after the debt.

    .. math::

        E_{distress} = \max(V_{distress} - D, 0).

    Equity investors have limited liability: when the proceeds of a
    distress sale fall short of the debt, as in most cases, they receive
    nothing.

    Parameters
    ----------
    distress_sale_value : float, array_like or pandas object
        Net proceeds of the distress sale (:func:`distress_sale_proceeds`).
    debt : float, array_like or pandas object
        Debt to repay in distress, usually its face or book value; must be
        non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Equity value in distress, never negative.

    Raises
    ------
    ValueError
        If ``debt`` is negative and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    distress_sale_proceeds : The proceeds.
    investval.dcf.distress_adjusted_value : Weight the going-concern and
        distress values.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Liquidation value" and "Distress-adjusted discounted cash
       flows".

    Examples
    --------
    MGM Resorts (book illustration 22.8): $11,056 million of proceeds
    against $12,048 million of debt at book value leave equity nothing.

    >>> from investval.negative_earnings import distress_equity_value
    >>> distress_equity_value(11_056.48, 12_048.0)
    0.0
    """
    v, d = prepare(distress_sale_value, debt, names=("distress_sale_value", "debt"))
    mask = domain_check(d < 0.0, "debt must be non-negative")
    result = np.maximum(v - d, 0.0)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Changing cost of capital
# ---------------------------------------------------------------------------


def delayed_transition_path(
    start: FloatLike,
    end: FloatLike,
    n_years: int,
    n_transition_years: int,
    *,
    gap_closed: float | None = None,
) -> Any:
    """Path of an input that stays put, then moves to its target.

    A firm that is reducing its debt keeps today's debt ratio, beta and cost
    of debt for a while and then moves them to their targets. The path holds
    ``start`` for ``n_years`` years and then follows
    :func:`investval.growth.transition_path` for ``n_transition_years``
    years, reaching ``end`` in the last year (or approaching it, when
    ``gap_closed`` is given). With ``n_years=1`` the first year shows the
    current value and the target is reached ``n_transition_years`` later,
    as in the book's Hyundai example; with ``n_years=0`` it is
    :func:`~investval.growth.transition_path`.

    Parameters
    ----------
    start : float, array_like or pandas.Series
        Current value, held for ``n_years`` years.
    end : float, array_like or pandas.Series
        Target value.
    n_years : int
        Years at the current value (the high-growth period of a three-stage
        model); may be 0.
    n_transition_years : int
        Years over which the value moves to the target; at least 1.
    gap_closed : float, optional
        Fraction of the remaining gap closed each transition year, in
        (0, 1]; ``None`` moves in equal steps.

    Returns
    -------
    ndarray or pandas.DataFrame
        Values of years 1 to ``n_years + n_transition_years`` along the last
        axis, or a DataFrame with one row per label of a Series input.

    Raises
    ------
    TypeError
        If a number of years is not an integer.
    ValueError
        If ``n_years`` is negative or ``n_transition_years`` below 1, or
        (``invalid`` option ``"raise"``) ``gap_closed`` is outside (0, 1].

    See Also
    --------
    investval.growth.transition_path : The transition itself.
    cost_of_capital_path : Year-by-year cost of capital from such paths.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Financial leverage: too much debt, no imminent default".

    Examples
    --------
    Hyundai's beta falling from 2.6 to 1 over six years (book illustration
    22.7), and MGM's debt ratio held at 59.7 % for five years and then
    reduced to 46.21 % by year 10 (illustration 22.8):

    >>> from investval.negative_earnings import delayed_transition_path
    >>> delayed_transition_path(2.6, 1.0, 1, 5).round(2)
    array([2.6 , 2.28, 1.96, 1.64, 1.32, 1.  ])
    >>> delayed_transition_path(0.597, 0.4621, 5, 5).round(4)
    array([0.597 , 0.597 , 0.597 , 0.597 , 0.597 , 0.57  , 0.543 , 0.5161,
           0.4891, 0.4621])
    """
    hold = _count(n_years, "n_years", 0)
    moving = _count(n_transition_years, "n_transition_years", 1)
    if isinstance(start, pd.DataFrame) or isinstance(end, pd.DataFrame):
        raise TypeError("start and end must be scalars, arrays or Series")
    if isinstance(start, pd.Series) and isinstance(end, pd.Series):
        start, end = start.align(end)
    labels = None
    for x in (start, end):
        if isinstance(x, pd.Series):
            labels = x.index
    s = np.asarray(start, dtype=np.float64)
    e = np.asarray(end, dtype=np.float64)
    shape = np.broadcast_shapes(s.shape, e.shape)
    s = np.broadcast_to(s, shape)
    e = np.broadcast_to(e, shape)
    total = hold + moving
    invalid = gap_closed is not None and not (0.0 < float(gap_closed) <= 1.0)
    if domain_check(invalid, "gap_closed must be in (0, 1]") is not None:
        path = np.full((*shape, total), np.nan)
    else:
        held = np.repeat(s[..., np.newaxis], hold, axis=-1)
        path = np.concatenate(
            [held, transition_path(s, e, moving, gap_closed=gap_closed)], axis=-1
        )
    if labels is not None:
        return pd.DataFrame(path, index=labels, columns=pd.RangeIndex(1, total + 1))
    return path


def cost_of_capital_path(
    riskfree_rate: Any,
    beta: Any,
    equity_risk_premium: Any,
    cost_of_debt: Any,
    tax_rate: Any,
    debt_to_capital: Any,
) -> pd.DataFrame:
    r"""Year-by-year cost of capital as leverage and risk change.

    When a firm reduces its debt over time, its beta and its cost of debt
    fall with the debt ratio, and its cost of capital changes every year:

    .. math::

        k_t = \left[r_f + \beta_t \, ERP\right] \left(1 - \frac{D}{V}_t\right)
        + k_{d,t} (1 - t) \frac{D}{V}_t.

    Cash flows are then discounted at the cumulated cost of capital,
    :math:`\prod_{i=1}^{t} (1 + k_i)`, rather than at a single rate
    (:func:`investval.dcf.discount_cash_flows` does this when given the
    ``cost_of_capital`` column).

    Parameters
    ----------
    riskfree_rate : float or array_like
        Risk-free rate, constant or one value per year.
    beta : float, array_like or pandas.Series
        Levered beta of each year, for example from
        :func:`delayed_transition_path`. To relever an unlevered beta to
        each year's debt ratio use :func:`investval.cost_of_capital.lever_beta`
        with :func:`investval.accounting.debt_to_equity_from_debt_to_capital`.
    equity_risk_premium : float or array_like
        Equity risk premium (mature market premium plus any country
        premium).
    cost_of_debt : float, array_like or pandas.Series
        Pre-tax cost of debt of each year.
    tax_rate : float or array_like
        Marginal tax rate, between 0 and 1.
    debt_to_capital : float, array_like or pandas.Series
        Debt over capital at market value, each year; between 0 and 1.

    Returns
    -------
    pandas.DataFrame
        One row per year (the index of a Series input, else periods 1 to
        *n*) with the columns ``debt_to_capital``, ``beta``,
        ``cost_of_equity``, ``cost_of_debt``, ``after_tax_cost_of_debt``,
        ``cost_of_capital`` and ``cumulative_cost_of_capital``
        (:math:`\prod (1 + k_i)`). Under the ``"warn"`` and ``"nan"``
        options the costs computed from an invalid tax rate or debt ratio
        are ``nan`` (and the cumulative cost from that year on).

    Raises
    ------
    ValueError
        If the per-year inputs have different lengths or more than one
        dimension, or (``invalid`` option ``"raise"``) a tax rate or a debt
        ratio is outside [0, 1].

    See Also
    --------
    delayed_transition_path : Paths of beta, cost of debt and debt ratio.
    investval.cost_of_capital.wacc : The cost of capital of one year.
    fcff_distress_adjusted : Valuation that discounts at this path.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Financial leverage: too much debt, no imminent default".

    Examples
    --------
    Hyundai (book illustration 22.7): over six years the debt ratio falls
    from 83.85 % to 50 %, beta from 2.6 to 1 and the pre-tax cost of debt
    from 12.5 % to 10.5 %; risk-free rate 9 %, risk premium 7 %, tax rate
    30 %:

    >>> from investval.negative_earnings import (
    ...     cost_of_capital_path,
    ...     delayed_transition_path,
    ... )
    >>> path = cost_of_capital_path(
    ...     0.09,
    ...     delayed_transition_path(2.6, 1.0, 1, 5),
    ...     0.07,
    ...     delayed_transition_path(0.125, 0.105, 1, 5),
    ...     0.30,
    ...     delayed_transition_path(0.8385, 0.50, 1, 5),
    ... )
    >>> path[["cost_of_equity", "after_tax_cost_of_debt", "cost_of_capital"]].round(4)
            cost_of_equity  after_tax_cost_of_debt  cost_of_capital
    period
    1               0.2720                  0.0875           0.1173
    2               0.2496                  0.0847           0.1225
    3               0.2272                  0.0819           0.1250
    4               0.2048                  0.0791           0.1249
    5               0.1824                  0.0763           0.1222
    6               0.1600                  0.0735           0.1168
    """
    names = (
        "riskfree_rate",
        "beta",
        "equity_risk_premium",
        "cost_of_debt",
        "tax_rate",
        "debt_to_capital",
    )
    inputs = align_pandas(
        riskfree_rate,
        beta,
        equity_risk_premium,
        cost_of_debt,
        tax_rate,
        debt_to_capital,
    )
    index = None
    arrays = []
    for x, name in zip(inputs, names, strict=True):
        if isinstance(x, pd.Series) and index is None:
            index = x.index
        try:
            arr = np.asarray(x, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{name} must be a number or a sequence of numbers"
            ) from exc
        if arr.ndim > 1:
            raise ValueError(
                f"{name} must be a scalar or one-dimensional (one value per year); "
                f"got shape {arr.shape}"
            )
        arrays.append(arr)
    lengths = sorted({a.size for a in arrays if a.ndim == 1})
    if len(lengths) > 1:
        raise ValueError(f"per-year inputs must have the same length; got {lengths}")
    n = lengths[0] if lengths else 1
    rf, b, erp, kd, t, dc = (
        np.broadcast_to(a, (n,)).astype(np.float64) for a in arrays
    )
    bad_tax = (t < 0.0) | (t > 1.0)
    bad_debt = (dc < 0.0) | (dc > 1.0)
    # Report each invalid input once, by its name, and pass it on as missing
    # so that the cost of capital functions do not report it again.
    if domain_check(bad_tax, "tax_rate must be between 0 and 1") is not None:
        t = np.where(bad_tax, np.nan, t)
    if domain_check(bad_debt, "debt_to_capital must be between 0 and 1") is not None:
        dc = np.where(bad_debt, np.nan, dc)
    ke = capm_cost_of_equity(rf, b, erp)
    k = np.asarray(wacc(ke, kd, t, dc), dtype=np.float64)
    if index is None:
        index = pd.RangeIndex(1, n + 1, name="period")
    return pd.DataFrame(
        {
            "debt_to_capital": dc,
            "beta": b,
            "cost_of_equity": ke,
            "cost_of_debt": kd,
            "after_tax_cost_of_debt": after_tax_cost_of_debt(kd, t),
            "cost_of_capital": k,
            "cumulative_cost_of_capital": np.cumprod(1.0 + k),
        },
        index=index,
    )


# ---------------------------------------------------------------------------
# Model: operating and leverage problems with a chance of distress
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class DistressAdjustedResult(DCFResult):
    r"""Outcome of :func:`fcff_distress_adjusted`.

    Attributes
    ----------
    value : float
        Value of the operating assets as a going concern: present value of
        the forecast FCFF plus present value of the terminal value.
    pv_cash_flows : float
        Present value of the FCFF of the forecast years.
    terminal_value : float
        Value of the operating assets at the end of the forecast,
        :math:`FCFF_{n+1} / (k_{st} - g_n)`.
    pv_terminal_value : float
        ``terminal_value`` discounted with the cumulated cost of capital.
    projection : pandas.DataFrame
        One row per forecast year: ``revenue_growth``, ``revenue``,
        ``operating_margin``, ``ebit``, ``taxes``, ``effective_tax_rate``,
        ``ebit_after_tax``, ``nol`` (loss carried forward at the end of the
        year), ``reinvestment_rate``, ``reinvestment``, ``fcff``, then
        ``cash_flow``, ``discount_rate`` (the cost of capital),
        ``discount_factor`` and ``present_value``.
    stable_growth : float
        Growth rate after the forecast.
    stable_reinvestment_rate : float
        Share of after-tax operating income reinvested in stable growth.
    stable_cost_of_capital : float
        Cost of capital after the forecast.
    terminal_fcff : float
        FCFF of the first stable year, :math:`FCFF_{n+1}`.
    cash : float
        Cash and marketable securities.
    debt : float
        Debt of the going concern (market value).
    firm_value : float
        ``value + cash``.
    equity_value : float
        Going-concern value of equity, ``firm_value - debt``.
    value_per_share : float
        ``equity_value`` per share; ``nan`` without a share count.
    probability_of_distress : float
        Probability that the firm fails before reaching stable growth.
    distress_sale_value : float
        Net proceeds of a distress sale of the assets.
    distress_debt : float
        Debt repaid from the proceeds in distress.
    distress_equity_value : float
        Equity value in distress, ``max(distress_sale_value - distress_debt,
        0)``.
    distress_adjusted_equity_value : float
        :math:`E_{gc} (1 - p) + E_{distress} \, p`.
    distress_adjusted_value_per_share : float
        ``distress_adjusted_equity_value`` per share; ``nan`` without a
        share count.
    """

    stable_growth: float
    stable_reinvestment_rate: float
    stable_cost_of_capital: float
    terminal_fcff: float
    cash: float
    debt: float
    firm_value: float
    equity_value: float
    value_per_share: float
    probability_of_distress: float
    distress_sale_value: float
    distress_debt: float
    distress_equity_value: float
    distress_adjusted_equity_value: float
    distress_adjusted_value_per_share: float


def fcff_distress_adjusted(
    base_revenue: float,
    revenue_growth: Any,
    operating_margin: Any,
    tax_rate: float,
    cost_of_capital: Any,
    stable_growth: float,
    *,
    reinvestment_rate: Any = None,
    sales_to_capital: Any = None,
    nol: float = 0.0,
    stable_operating_margin: float | None = None,
    stable_reinvestment_rate: float | None = None,
    stable_roc: float | None = None,
    stable_cost_of_capital: float | None = None,
    cash: float = 0.0,
    debt: float,
    shares_outstanding: float | None = None,
    probability_of_distress: float,
    distress_sale_value: float,
    distress_debt: float | None = None,
) -> DistressAdjustedResult:
    r"""FCFF valuation of a troubled firm, adjusted for the chance of distress.

    The book's approach for a firm whose operating income has collapsed and
    whose debt is too high (illustration 22.8): value the firm as a going
    concern that recovers, then weight that value with what equity would get
    if the firm failed.

    1. *Going concern.* Revenue grows along ``revenue_growth``; the operating
       margin moves towards its target (build the path with
       :func:`investval.growth.transition_path`); taxes are paid at
       ``tax_rate`` once past losses (``nol``) are used up; reinvestment is a
       share of after-tax operating income (``reinvestment_rate``) or the
       revenue increase over a sales-to-capital ratio; the cost of capital
       changes every year as the debt ratio falls
       (:func:`cost_of_capital_path`); the terminal value assumes stable
       growth with the reinvestment :math:`g / ROC` that growth requires.
       Cash added and debt subtracted give the equity value. This step is
       the revenue-driven valuation of chapter 23,
       :func:`investval.young_firms.fcff_revenue_driven`, without its
       failure adjustment.
    2. *Distress.* With probability *p* the firm fails and its assets are
       sold (:func:`distress_sale_proceeds`); equity keeps what is left
       after the debt, usually nothing:

       .. math::

           E = (V_{DCF} + \text{cash} - D) (1 - p)
           + \max(V_{distress} - D_{distress}, 0) \, p.

    Parameters
    ----------
    base_revenue : float
        Revenue of the current year.
    revenue_growth : array_like or pandas.Series
        Revenue growth of each forecast year; its length sets the horizon
        and a Series index labels the projection. Per-year Series among the
        inputs are aligned on their labels as in pandas arithmetic (never
        paired by position); Series with different labels raise
        ``ValueError``.
    operating_margin : float or array_like
        Pre-tax operating margin of each forecast year.
    tax_rate : float
        Marginal tax rate.
    cost_of_capital : float or array_like
        Cost of capital of each forecast year, compounded year by year (the
        ``cost_of_capital`` column of :func:`cost_of_capital_path`).
    stable_growth : float
        Growth rate after the forecast.
    reinvestment_rate : float or array_like, optional
        Share of after-tax operating income reinvested each year; may be
        negative. Give this or ``sales_to_capital``.
    sales_to_capital : float or array_like, optional
        Revenue per unit of new capital; reinvestment is the change in
        revenue divided by it. Prefer it when operating income is negative.
    nol : float, default 0.0
        Net operating loss carried forward from past years.
    stable_operating_margin : float, optional
        Operating margin of the terminal year; defaults to that of the last
        forecast year (the book uses the 19.84 % industry average for MGM,
        whose margin is 19.60 % in year 10).
    stable_reinvestment_rate : float, optional
        Reinvestment rate in stable growth. Give this or ``stable_roc``.
    stable_roc : float, optional
        Return on capital in stable growth; sets the stable reinvestment
        rate to :math:`g_n / ROC`.
    stable_cost_of_capital : float, optional
        Cost of capital after the forecast; defaults to that of the last
        forecast year.
    cash : float, default 0.0
        Cash and marketable securities added to the value of the operating
        assets.
    debt : float
        Debt of the going concern, at market value.
    shares_outstanding : float, optional
        Number of shares for the per-share values.
    probability_of_distress : float
        Probability that the firm fails, between 0 and 1: from the bond
        price (:func:`probability_of_distress_from_bond_price` and
        :func:`cumulative_probability_of_distress`) or the rating
        (:func:`probability_of_distress_from_rating`).
    distress_sale_value : float
        Net proceeds of selling the assets in distress
        (:func:`distress_sale_proceeds`).
    distress_debt : float, optional
        Debt repaid from the proceeds in distress, usually its face or book
        value; defaults to ``debt``.

    Returns
    -------
    DistressAdjustedResult
        Going-concern and distress-adjusted values, components and the
        year-by-year projection.

    Raises
    ------
    ValueError
        If not exactly one reinvestment input or one stable reinvestment
        input is given, a per-year input has the wrong length, or
        (``invalid`` option ``"raise"``) the probability is outside [0, 1],
        the stable cost of capital is not above the stable growth rate, or
        another input is outside its domain.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    cost_of_capital_path : The changing cost of capital.
    investval.young_firms.fcff_revenue_driven : The going-concern valuation,
        with the failure adjustment applied to the operating assets instead.
    investval.dcf.distress_adjusted_value : The probability weighting.

    Notes
    -----
    Applying the distress adjustment to cash flows that already include the
    bad scenarios, or to a cost of capital that prices them, counts the risk
    twice. The terminal year pays the full tax rate: any loss carryforward
    left at the end of the forecast is ignored.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 22, "Financial leverage" and "Distress-adjusted discounted cash
       flows".

    Examples
    --------
    MGM Resorts in May 2011 (book illustration 22.8). The cost of capital
    comes from the book's table: costs of equity at 3.5 % plus beta times
    5 %, pre-tax costs of debt and debt ratios by year, tax rate 38 %:

    >>> import numpy as np
    >>> from investval.negative_earnings import cost_of_capital_path
    >>> cost_of_equity = (
    ...     np.array([16.63] * 5 + [15.20, 13.78, 12.35, 10.93, 9.50]) / 100
    ... )
    >>> path = cost_of_capital_path(
    ...     0.035,
    ...     (cost_of_equity - 0.035) / 0.05,  # the betas behind those costs
    ...     0.05,
    ...     np.array([11.50] * 5 + [10.40, 10.13, 9.67, 8.75, 6.00]) / 100,
    ...     0.38,
    ...     np.array([59.70] * 5 + [57.00, 56.33, 55.20, 52.96, 46.21]) / 100,
    ... )
    >>> path["cost_of_capital"].round(4).tolist()
    [0.1096, 0.1096, 0.1096, 0.1096, 0.1096, 0.1021, 0.0956, 0.0884, 0.0801, 0.0683]

    Revenue of $6019 million grows back, the margin closes a third of the gap
    from 6.23 % to the 19.84 % industry average each year, reinvestment
    follows the book's rates, stable growth is 3 % with a 10 % return on
    capital; cash $499 million, debt $10,952 million, 488.59 million shares;
    a 35.42 % probability of distress, in which equity gets nothing:

    >>> from investval.growth import transition_path
    >>> from investval.negative_earnings import fcff_distress_adjusted
    >>> res = fcff_distress_adjusted(
    ...     6019.0,
    ...     [0.06, 0.20, 0.15, 0.15, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04],
    ...     transition_path(0.0623, 0.1984, 10, gap_closed=1 / 3),
    ...     0.38,
    ...     path["cost_of_capital"],
    ...     0.03,
    ...     reinvestment_rate=[
    ...         -0.0591,
    ...         0.0095,
    ...         0.0374,
    ...         0.078,
    ...         0.1295,
    ...         0.1697,
    ...         0.208,
    ...         0.2382,
    ...         0.2552,
    ...         0.2599,
    ...     ],
    ...     stable_operating_margin=0.1984,
    ...     stable_roc=0.10,
    ...     cash=499.0,
    ...     debt=10_952.0,
    ...     shares_outstanding=488.59,
    ...     probability_of_distress=0.3542,
    ...     distress_sale_value=11_056.48,
    ...     distress_debt=12_048.0,
    ... )
    >>> round(res.value), round(res.value_per_share, 2)
    (21577, 22.77)
    >>> round(res.distress_adjusted_value_per_share, 2)
    14.7
    """
    # Per-year Series are matched on their labels (as the going-concern
    # model does), so the reinvestment rates below line up with its years.
    years = _align_years(
        revenue_growth=revenue_growth,
        operating_margin=operating_margin,
        cost_of_capital=cost_of_capital,
        reinvestment_rate=reinvestment_rate,
        sales_to_capital=sales_to_capital,
    )
    growth, _ = as_1d(years["revenue_growth"], "revenue_growth")
    n = growth.size
    if n == 0:
        raise ValueError("revenue_growth must have at least one forecast year")
    if (reinvestment_rate is None) == (sales_to_capital is None):
        raise ValueError("give exactly one of reinvestment_rate or sales_to_capital")
    if (stable_reinvestment_rate is None) == (stable_roc is None):
        raise ValueError("give exactly one of stable_reinvestment_rate or stable_roc")
    # The going concern is the revenue-driven valuation of chapter 23.
    going = fcff_revenue_driven(
        base_revenue,
        years["revenue_growth"],
        years["operating_margin"],
        _scalar(tax_rate, "tax_rate"),
        years["cost_of_capital"],
        stable_growth,
        sales_to_capital=years["sales_to_capital"],
        reinvestment_rate=years["reinvestment_rate"],
        nol=nol,
        stable_operating_margin=stable_operating_margin,
        stable_roc=stable_roc,
        stable_reinvestment_rate=stable_reinvestment_rate,
        stable_cost_of_capital=stable_cost_of_capital,
        cash=cash,
        debt=debt,
    )
    table = going.projection.copy()
    if reinvestment_rate is not None:
        rate = _per_year(years["reinvestment_rate"], n, "reinvestment_rate")
    else:
        after_tax = table["ebit_after_tax"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(
                after_tax != 0.0, table["reinvestment"].to_numpy() / after_tax, np.nan
            )
    table.insert(list(table.columns).index("reinvestment"), "reinvestment_rate", rate)
    terminal_fcff = going.terminal_ebit_after_tax * (
        1.0 - going.stable_reinvestment_rate
    )

    debt_ = going.debt
    firm = going.firm_value
    equity = going.equity_value
    if shares_outstanding is None:
        shares = float("nan")
    else:
        shares = _scalar(shares_outstanding, "shares_outstanding")
        if domain_check(shares <= 0.0, "shares_outstanding must be positive"):
            shares = float("nan")
    if distress_debt is None:
        debt_d = debt_
    else:
        debt_d = _scalar(distress_debt, "distress_debt")
        if domain_check(debt_d < 0.0, "distress_debt must be non-negative"):
            debt_d = float("nan")
    sale = _scalar(distress_sale_value, "distress_sale_value")
    equity_d = float(distress_equity_value(sale, debt_d))
    p = _scalar(probability_of_distress, "probability_of_distress")
    adjusted = float(distress_adjusted_value(equity, equity_d, p))
    with np.errstate(divide="ignore", invalid="ignore"):
        per_share = equity / shares
        adjusted_per_share = adjusted / shares
    return DistressAdjustedResult(
        value=going.value,
        pv_cash_flows=going.pv_cash_flows,
        terminal_value=going.terminal_value,
        pv_terminal_value=going.pv_terminal_value,
        projection=table,
        stable_growth=going.stable_growth,
        stable_reinvestment_rate=going.stable_reinvestment_rate,
        stable_cost_of_capital=going.stable_cost_of_capital,
        terminal_fcff=terminal_fcff,
        cash=going.cash,
        debt=debt_,
        firm_value=firm,
        equity_value=equity,
        value_per_share=per_share,
        probability_of_distress=p,
        distress_sale_value=sale,
        distress_debt=debt_d,
        distress_equity_value=equity_d,
        distress_adjusted_equity_value=adjusted,
        distress_adjusted_value_per_share=adjusted_per_share,
    )
