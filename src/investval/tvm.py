r"""Time value of money: discounting, annuities, perpetuities, NPV and IRR.

Every valuation in the book rests on one rule (ch. 2): the value of an asset
is the present value of the cash flows it is expected to generate,

.. math::

    V = \sum_{t=1}^{n} \frac{CF_t}{(1 + r)^t}.

This module implements that rule and its closed-form special cases. All
functions are vectorised: they accept floats, NumPy arrays and pandas
objects, broadcast them against each other and return the same kind of
object ("same kind in, same kind out").

Sign convention. Unlike ``numpy_financial`` (which follows the spreadsheet
convention where a present value has the opposite sign of the payments),
investval keeps signs: positive payments have a positive present value.

Rates are decimals per period: ``0.08`` means 8 %.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from ._typing import FloatLike
from ._validation import (
    apply_elementwise,
    apply_mask,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from .exceptions import ConvergenceError

__all__ = [
    "annuity_future_value",
    "annuity_payment",
    "annuity_present_value",
    "bond_price",
    "bond_yield",
    "cumulative_discount_factors",
    "discount_factor",
    "effective_annual_rate",
    "future_value",
    "growing_annuity_present_value",
    "growing_perpetuity_present_value",
    "irr",
    "nominal_to_real",
    "npv",
    "perpetuity_present_value",
    "present_value",
    "real_to_nominal",
]


def _rate_mask(rate: Any, name: str = "rate") -> Any:
    return domain_check(rate <= -1.0, f"{name} must be greater than -1 (-100 %)")


def future_value(amount: FloatLike, rate: FloatLike, n_periods: FloatLike) -> Any:
    """Compound a present amount forward.

    Parameters
    ----------
    amount : float, array_like or pandas object
        Amount today.
    rate : float, array_like or pandas object
        Interest rate per period, as a decimal.
    n_periods : float, array_like or pandas object
        Number of periods; fractional values are allowed.

    Returns
    -------
    float, ndarray or pandas object
        :math:`FV = A (1 + r)^n`.

    See Also
    --------
    present_value : The inverse operation.

    Examples
    --------
    >>> from investval import tvm
    >>> tvm.future_value(100.0, rate=0.10, n_periods=2)
    121.0
    """
    a, r, n = prepare(amount, rate, n_periods)
    mask = _rate_mask(r)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = a * (1.0 + r) ** n
    return finalize(apply_mask(result, mask))


def present_value(amount: FloatLike, rate: FloatLike, n_periods: FloatLike) -> Any:
    """Discount a single future amount to today.

    Parameters
    ----------
    amount : float, array_like or pandas object
        Amount received after ``n_periods``.
    rate : float, array_like or pandas object
        Discount rate per period, as a decimal.
    n_periods : float, array_like or pandas object
        Number of periods; fractional values are allowed.

    Returns
    -------
    float, ndarray or pandas object
        :math:`PV = A / (1 + r)^n`.

    See Also
    --------
    discount_factor : The present value of one unit.
    future_value : The inverse operation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 2, "Discounted cash flow valuation".

    Examples
    --------
    >>> from investval import tvm
    >>> tvm.present_value(121.0, rate=0.10, n_periods=2)
    100.0

    A Series of amounts keeps its index:

    >>> import pandas as pd
    >>> tvm.present_value(pd.Series([110.0, 121.0], index=[2025, 2026]), 0.10, [1, 2])
    2025    100.0
    2026    100.0
    dtype: float64
    """
    a, r, n = prepare(amount, rate, n_periods)
    mask = _rate_mask(r)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = a / (1.0 + r) ** n
    return finalize(apply_mask(result, mask))


def discount_factor(rate: FloatLike, n_periods: FloatLike) -> Any:
    """Present value of one unit received after ``n_periods``.

    Parameters
    ----------
    rate : float, array_like or pandas object
        Discount rate per period, as a decimal.
    n_periods : float, array_like or pandas object
        Number of periods.

    Returns
    -------
    float, ndarray or pandas object
        :math:`1 / (1 + r)^n`.

    See Also
    --------
    cumulative_discount_factors : Discount factors when the rate changes
        from period to period.

    Examples
    --------
    >>> from investval import tvm
    >>> tvm.discount_factor(0.10, [1, 2, 3])
    array([0.90909091, 0.82644628, 0.7513148 ])
    """
    return present_value(1.0, rate, n_periods)


def cumulative_discount_factors(rates: Any, *, mid_year: bool = False) -> Any:
    r"""Discount factors for period-specific discount rates.

    When the discount rate changes over time (for example, a cost of
    capital that falls as a firm matures), the cash flow of year *t* is
    discounted with the product of the one-period factors of all earlier
    years, not with :math:`(1 + r_t)^{-t}` (ch. 15):

    .. math::

        DF_t = \prod_{i=1}^{t} \frac{1}{1 + r_i}.

    Parameters
    ----------
    rates : array_like or pandas.Series
        Discount rate of each period, periods along the last axis.
    mid_year : bool, default False
        Discount each period's cash flow from the middle of the period,
        :math:`DF_t^{mid} = DF_{t-1} (1 + r_t)^{-1/2}`, the usual convention
        when cash flows arrive evenly through the year.

    Returns
    -------
    ndarray or pandas.Series
        Factors with the shape of ``rates``.

    See Also
    --------
    discount_factor : Factor for a constant rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 15, "Firm valuation: cost of capital and adjusted
       present value approaches".

    Examples
    --------
    >>> from investval import tvm
    >>> tvm.cumulative_discount_factors([0.10, 0.10, 0.08])
    array([0.90909091, 0.82644628, 0.76522804])
    """
    is_series = isinstance(rates, pd.Series)
    r = np.asarray(rates, dtype=np.float64)
    mask = _rate_mask(r, "rates")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        one_period = 1.0 / (1.0 + r)
        factors = np.cumprod(one_period, axis=-1)
        if mid_year:
            previous = factors / one_period
            factors = previous * np.sqrt(one_period)
    if mask is not None:
        # A factor compounds every earlier period, so an invalid rate also
        # invalidates the factors of all later periods.
        flags = np.asarray(mask, dtype=bool)
        if flags.ndim:
            mask = np.logical_or.accumulate(flags, axis=-1)
    factors = apply_mask(factors, mask)
    if is_series:
        return pd.Series(factors, index=rates.index, name="discount_factor")
    return finalize(factors)


def annuity_present_value(
    payment: FloatLike, rate: FloatLike, n_periods: FloatLike, *, due: bool = False
) -> Any:
    r"""Present value of a level annuity.

    Parameters
    ----------
    payment : float, array_like or pandas object
        Payment per period.
    rate : float, array_like or pandas object
        Discount rate per period, as a decimal.
    n_periods : float, array_like or pandas object
        Number of payments.
    due : bool, default False
        If True, payments are made at the beginning of each period (annuity
        due); otherwise at the end.

    Returns
    -------
    float, ndarray or pandas object
        :math:`PV = A \, \frac{1 - (1 + r)^{-n}}{r}`, times :math:`(1 + r)`
        for an annuity due, and :math:`A n` when :math:`r = 0`.

    See Also
    --------
    annuity_payment : Payment that amortises a given present value.
    growing_annuity_present_value : Payments growing at a constant rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 10 (present value of annuities in the treatment of
       operating leases and capitalised expenses).

    Examples
    --------
    The present value of $50 million a year for four years at 9 % (book,
    ch. 10):

    >>> from investval import tvm
    >>> tvm.annuity_present_value(50.0, rate=0.09, n_periods=4)
    161.99
    """
    p, r, n = prepare(payment, rate, n_periods)
    mask = _rate_mask(r)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        factor = np.where(
            np.asarray(r) == 0.0,
            np.asarray(n, dtype=np.float64),
            # -expm1(-n log1p(r)) / r keeps full precision as r -> 0.
            -np.expm1(-np.asarray(n) * np.log1p(np.asarray(r))) / np.asarray(r),
        )
        if due:
            factor = factor * (1.0 + np.asarray(r))
        result = p * _like(factor, r, n)
    return finalize(apply_mask(result, mask))


def annuity_future_value(
    payment: FloatLike, rate: FloatLike, n_periods: FloatLike, *, due: bool = False
) -> Any:
    r"""Future value of a level annuity at the end of the last period.

    Parameters
    ----------
    payment : float, array_like or pandas object
        Payment per period.
    rate : float, array_like or pandas object
        Interest rate per period, as a decimal.
    n_periods : float, array_like or pandas object
        Number of payments.
    due : bool, default False
        If True, payments are made at the beginning of each period.

    Returns
    -------
    float, ndarray or pandas object
        :math:`FV = A \, \frac{(1 + r)^n - 1}{r}`, times :math:`(1 + r)`
        for an annuity due.

    See Also
    --------
    annuity_present_value : Present value of the same annuity.

    Examples
    --------
    >>> from investval import tvm
    >>> tvm.annuity_future_value(100.0, rate=0.10, n_periods=2)
    210.0
    """
    p, r, n = prepare(payment, rate, n_periods)
    mask = _rate_mask(r)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        factor = np.where(
            np.asarray(r) == 0.0,
            np.asarray(n, dtype=np.float64),
            np.expm1(np.asarray(n) * np.log1p(np.asarray(r))) / np.asarray(r),
        )
        if due:
            factor = factor * (1.0 + np.asarray(r))
        result = p * _like(factor, r, n)
    return finalize(apply_mask(result, mask))


def annuity_payment(
    amount: FloatLike, rate: FloatLike, n_periods: FloatLike, *, due: bool = False
) -> Any:
    """Level payment whose present value equals ``amount``.

    Parameters
    ----------
    amount : float, array_like or pandas object
        Present value to amortise, for example a loan principal.
    rate : float, array_like or pandas object
        Interest rate per period, as a decimal.
    n_periods : float, array_like or pandas object
        Number of payments.
    due : bool, default False
        If True, payments are made at the beginning of each period.

    Returns
    -------
    float, ndarray or pandas object
        Payment per period.

    See Also
    --------
    annuity_present_value : The inverse operation.

    Examples
    --------
    >>> from investval import tvm
    >>> round(tvm.annuity_payment(1000.0, rate=0.08, n_periods=5), 2)
    250.46
    """
    a, r, n = prepare(amount, rate, n_periods)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        factor = annuity_present_value(1.0, r, n, due=due)
        result = a / factor
    return finalize(result)


def growing_annuity_present_value(
    next_payment: FloatLike, rate: FloatLike, growth: FloatLike, n_periods: FloatLike
) -> Any:
    r"""Present value of a payment growing at a constant rate for ``n`` periods.

    Parameters
    ----------
    next_payment : float, array_like or pandas object
        Payment at the end of the first period. If you know the current
        payment :math:`A_0`, pass :math:`A_0 (1 + g)`.
    rate : float, array_like or pandas object
        Discount rate per period, as a decimal.
    growth : float, array_like or pandas object
        Growth rate of the payment per period.
    n_periods : float, array_like or pandas object
        Number of payments.

    Returns
    -------
    float, ndarray or pandas object
        :math:`PV = A_1 \, \frac{1 - ((1 + g)/(1 + r))^n}{r - g}`, and
        :math:`n A_1 / (1 + r)` when :math:`r = g`.

    See Also
    --------
    growing_perpetuity_present_value : The limit as ``n`` goes to infinity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 13, two-stage dividend discount model, where the
       high-growth phase is a growing annuity.

    Examples
    --------
    >>> from investval import tvm
    >>> round(
    ...     tvm.growing_annuity_present_value(1.0, rate=0.10, growth=0.05, n_periods=5),
    ...     4,
    ... )
    4.1506
    """
    p, r, g, n = prepare(next_payment, rate, growth, n_periods)
    mask = combine_masks(_rate_mask(r), _rate_mask(g, "growth"))
    rr, gg, nn = (np.asarray(x, dtype=np.float64) for x in (r, g, n))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        factor = np.where(
            rr == gg,
            nn / (1.0 + rr),
            # (1 + g)/(1 + r) = 1 + (g - r)/(1 + r); g - r is exact, so this
            # keeps full precision when r is close to g.
            -np.expm1(nn * np.log1p((gg - rr) / (1.0 + rr))) / (rr - gg),
        )
        result = p * _like(factor, r, g, n)
    return finalize(apply_mask(result, mask))


def perpetuity_present_value(payment: FloatLike, rate: FloatLike) -> Any:
    """Present value of a level payment received forever.

    Parameters
    ----------
    payment : float, array_like or pandas object
        Payment at the end of every period.
    rate : float, array_like or pandas object
        Discount rate per period; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`PV = A / r`.

    See Also
    --------
    growing_perpetuity_present_value : Payments growing at a constant rate.

    Examples
    --------
    >>> from investval import tvm
    >>> tvm.perpetuity_present_value(5.0, rate=0.10)
    50.0
    """
    p, r = prepare(payment, rate)
    mask = domain_check(r <= 0.0, "rate must be positive for a perpetuity")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = p / r
    return finalize(apply_mask(result, mask))


def growing_perpetuity_present_value(
    next_payment: FloatLike, rate: FloatLike, growth: FloatLike
) -> Any:
    """Present value of a payment growing at a constant rate forever.

    This is the formula behind the Gordon growth model (ch. 13) and the
    stable-growth terminal value (ch. 12).

    Parameters
    ----------
    next_payment : float, array_like or pandas object
        Payment at the end of the first period. If you know the current
        payment :math:`A_0`, pass :math:`A_0 (1 + g)`.
    rate : float, array_like or pandas object
        Discount rate per period, as a decimal.
    growth : float, array_like or pandas object
        Perpetual growth rate; must be below ``rate``.

    Returns
    -------
    float, ndarray or pandas object
        :math:`PV = A_1 / (r - g)`.

    Raises
    ------
    ValueError
        If ``growth >= rate`` and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.dcf.ddm_gordon : The same formula phrased for dividends.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 12, "Closure in valuation: estimating terminal value".

    Examples
    --------
    >>> from investval import tvm
    >>> round(
    ...     tvm.growing_perpetuity_present_value(
    ...         2.22 * 1.035, rate=0.075, growth=0.035
    ...     ),
    ...     2,
    ... )
    57.44
    """
    p, r, g = prepare(next_payment, rate, growth)
    mask = domain_check(
        r <= g, "rate must be greater than growth for a growing perpetuity"
    )
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = p / (r - g)
    return finalize(apply_mask(result, mask))


def npv(rate: FloatLike, cash_flows: Any) -> Any:
    r"""Net present value of a series of cash flows starting today.

    The first cash flow occurs at time 0 and is not discounted; this is the
    ``numpy_financial.npv`` convention (and not the spreadsheet ``NPV``
    function, which discounts the first value by one period).

    Parameters
    ----------
    rate : float or array_like
        Discount rate per period. An array computes one NPV per rate.
    cash_flows : array_like, pandas.Series or pandas.DataFrame
        Cash flows at times 0, 1, ..., n-1 along the last axis. For a
        DataFrame, each row is a scenario and columns are periods.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\sum_{t=0}^{n-1} CF_t / (1 + r)^t`.

    See Also
    --------
    irr : Rate at which the NPV is zero.

    Examples
    --------
    >>> from investval import tvm
    >>> round(tvm.npv(0.10, [-100.0, 60.0, 60.0]), 4)
    4.1322
    """
    values = np.asarray(cash_flows, dtype=np.float64)
    r = np.asarray(rate, dtype=np.float64)
    mask = _rate_mask(r)
    t = np.arange(values.shape[-1])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        factors = (1.0 + r[..., np.newaxis]) ** -t
        result = np.sum(values * factors, axis=-1)
    result = apply_mask(result, mask)
    if isinstance(cash_flows, pd.DataFrame) and np.ndim(result) == 1:
        return pd.Series(result, index=cash_flows.index, name="npv")
    return finalize(result)


def irr(cash_flows: Any) -> float:
    """Internal rate of return: the rate at which the NPV is zero.

    Parameters
    ----------
    cash_flows : array_like or pandas.Series of shape (n,)
        Cash flows at times 0, 1, ..., n-1 (``numpy_financial`` convention).

    Returns
    -------
    float
        The real IRR closest to zero, or ``nan`` if the cash flows have no
        real IRR (for example, when they never change sign).

    See Also
    --------
    npv : Net present value at a given rate.

    Notes
    -----
    The NPV is a polynomial in :math:`x = 1/(1 + r)`; its real positive roots
    give the candidate rates. Cash flows that change sign more than once can
    have several IRRs; the one closest to zero is returned, as in
    ``numpy_financial.irr``.

    Examples
    --------
    >>> from investval import tvm
    >>> round(tvm.irr([-100.0, 60.0, 60.0]), 4)
    0.1307
    """
    values = np.asarray(cash_flows, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("cash_flows must be one-dimensional")
    if values.size < 2 or not (np.any(values > 0) and np.any(values < 0)):
        return float("nan")
    roots = np.roots(values[::-1])
    real = roots[(np.abs(roots.imag) < 1e-10) & (roots.real > 0)].real
    if real.size == 0:
        return float("nan")
    rates = 1.0 / real - 1.0
    return float(rates[np.argmin(np.abs(rates))])


def effective_annual_rate(nominal_rate: FloatLike, periods_per_year: FloatLike) -> Any:
    """Convert a nominal annual rate compounded ``m`` times a year to an effective rate.

    Parameters
    ----------
    nominal_rate : float, array_like or pandas object
        Stated annual rate, as a decimal.
    periods_per_year : float, array_like or pandas object
        Compounding frequency; ``numpy.inf`` gives continuous compounding.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(1 + r/m)^m - 1`, or :math:`e^r - 1` for continuous
        compounding.

    Examples
    --------
    >>> import numpy as np
    >>> from investval import tvm
    >>> round(tvm.effective_annual_rate(0.12, 12), 6)
    0.126825
    >>> round(tvm.effective_annual_rate(0.12, np.inf), 6)
    0.127497
    """
    r, m = prepare(nominal_rate, periods_per_year)
    rr = np.asarray(r, dtype=np.float64)
    mm = np.asarray(m, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = np.where(np.isinf(mm), np.expm1(rr), (1.0 + rr / mm) ** mm - 1.0)
    return finalize(_like(result, r, m))


def real_to_nominal(real_rate: FloatLike, inflation: FloatLike) -> Any:
    r"""Nominal rate implied by a real rate and expected inflation (Fisher).

    Parameters
    ----------
    real_rate : float, array_like or pandas object
        Real rate, as a decimal.
    inflation : float, array_like or pandas object
        Expected inflation rate, as a decimal.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(1 + r_{real})(1 + \pi) - 1`.

    See Also
    --------
    nominal_to_real : The inverse conversion.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 7, "Riskless rates and risk premiums" (real versus
       nominal risk-free rates).

    Examples
    --------
    >>> from investval import tvm
    >>> round(tvm.real_to_nominal(0.02, inflation=0.03), 4)
    0.0506
    """
    r, i = prepare(real_rate, inflation)
    return finalize((1.0 + r) * (1.0 + i) - 1.0)


def nominal_to_real(nominal_rate: FloatLike, inflation: FloatLike) -> Any:
    r"""Real rate implied by a nominal rate and expected inflation (Fisher).

    Parameters
    ----------
    nominal_rate : float, array_like or pandas object
        Nominal rate, as a decimal.
    inflation : float, array_like or pandas object
        Expected inflation rate, as a decimal; must be above -1.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(1 + r_{nominal}) / (1 + \pi) - 1`.

    See Also
    --------
    real_to_nominal : The inverse conversion.

    Examples
    --------
    >>> from investval import tvm
    >>> round(tvm.nominal_to_real(0.0506, inflation=0.03), 4)
    0.02
    """
    r, i = prepare(nominal_rate, inflation)
    mask = _rate_mask(i, "inflation")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = (1.0 + r) / (1.0 + i) - 1.0
    return finalize(apply_mask(result, mask))


def bond_price(
    face_value: FloatLike,
    coupon_rate: FloatLike,
    yield_rate: FloatLike,
    n_periods: FloatLike,
    *,
    frequency: int = 1,
) -> Any:
    """Price of a straight (option-free) bond.

    Parameters
    ----------
    face_value : float, array_like or pandas object
        Principal repaid at maturity.
    coupon_rate : float, array_like or pandas object
        Annual coupon rate as a decimal of face value.
    yield_rate : float, array_like or pandas object
        Annual yield to maturity (the discount rate), as a decimal.
    n_periods : float, array_like or pandas object
        Years to maturity.
    frequency : int, default 1
        Coupon payments per year (2 for semi-annual bonds).

    Returns
    -------
    float, ndarray or pandas object
        Present value of the coupons and the principal.

    See Also
    --------
    bond_yield : Yield to maturity given a price.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 2 (valuing a bond with discounted cash flows) and
       ch. 8 (market value of debt as a coupon bond).

    Examples
    --------
    >>> from investval import tvm
    >>> round(
    ...     tvm.bond_price(1000.0, coupon_rate=0.05, yield_rate=0.06, n_periods=10), 2
    ... )
    926.4
    """
    f, c, y, n = prepare(face_value, coupon_rate, yield_rate, n_periods)
    periods = n * frequency
    rate = y / frequency
    coupons = annuity_present_value(f * c / frequency, rate, periods)
    principal = present_value(f, rate, periods)
    return finalize(coupons + principal)


def bond_yield(
    price: FloatLike,
    face_value: FloatLike,
    coupon_rate: FloatLike,
    n_periods: FloatLike,
    *,
    frequency: int = 1,
) -> Any:
    """Yield to maturity of a straight bond.

    Parameters
    ----------
    price : float, array_like or pandas object
        Current price of the bond.
    face_value : float, array_like or pandas object
        Principal repaid at maturity.
    coupon_rate : float, array_like or pandas object
        Annual coupon rate as a decimal of face value.
    n_periods : float, array_like or pandas object
        Years to maturity.
    frequency : int, default 1
        Coupon payments per year.

    Returns
    -------
    float, ndarray or pandas object
        Annual yield (periodic yield times ``frequency``) that equates the
        bond's present value to its price; ``nan`` for a non-positive price,
        face value or maturity, and for a price no yield can produce.

    See Also
    --------
    bond_price : The inverse operation.

    Examples
    --------
    >>> from investval import tvm
    >>> round(tvm.bond_yield(926.40, 1000.0, coupon_rate=0.05, n_periods=10), 4)
    0.06
    """

    def _solve(p: float, f: float, c: float, n: float) -> float:
        if not (p > 0 and f > 0 and n > 0):
            return float("nan")

        def gap(y: float) -> float:
            return float(bond_price(f, c, y, n, frequency=frequency)) - p

        # The price falls monotonically from (almost) infinity at a yield of
        # -99 % per period to zero as the yield grows, so widen the upper
        # end of the bracket until it holds the root.
        lower, upper = -0.99 * frequency, 10.0
        if not gap(lower) > 0.0:
            return float("nan")  # a price no yield above -99 % can reach
        while gap(upper) > 0.0:
            if upper > 1e12:
                return float("nan")
            upper *= 10.0
        try:
            return float(optimize.brentq(gap, lower, upper, xtol=1e-12))
        except (RuntimeError, ValueError) as exc:  # pragma: no cover - defensive
            raise ConvergenceError(f"bond_yield did not converge: {exc}") from exc

    return apply_elementwise(_solve, price, face_value, coupon_rate, n_periods)


def _like(arr: Any, *inputs: Any) -> Any:
    """Re-attach the labels of the first pandas input to ``arr`` if shapes match."""
    for x in inputs:
        if isinstance(x, (pd.Series, pd.DataFrame)) and np.shape(arr) == x.shape:
            if isinstance(x, pd.Series):
                return pd.Series(np.asarray(arr), index=x.index)
            return pd.DataFrame(np.asarray(arr), index=x.index, columns=x.columns)
    return arr
