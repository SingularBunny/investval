"""Option pricing models (book chapter 5).

Black-Scholes prices for European options on an asset with a continuous
dividend yield and the details of the model (:math:`d_1`, :math:`d_2`, the
replicating portfolio, the sensitivities of table 5.1); implied volatility;
put-call parity; discrete dividends and the pseudo-American adjustment for
early exercise; capped calls; the estimation of the inputs (continuous
riskless rate, annualised volatility); and the dilution adjustment for
options issued by the firm itself (warrants, management options).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special

from .._config import config_context
from .._results import Result
from .._typing import FloatLike
from .._validation import align_pandas as _align_pandas
from .._validation import (
    apply_elementwise,
    apply_mask,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    is_pandas,
    prepare,
    wrap_like,
)
from ..exceptions import ConvergenceError

__all__ = [
    "BlackScholesResult",
    "GreeksResult",
    "PseudoAmericanResult",
    "annualize_volatility",
    "black_scholes",
    "black_scholes_call",
    "black_scholes_greeks",
    "black_scholes_put",
    "call_from_put",
    "capped_call",
    "continuous_rate",
    "dilution_adjusted_call",
    "dividend_adjusted_underlying",
    "implied_volatility",
    "pseudo_american_call",
    "put_from_call",
]

_KINDS = ("call", "put")
_COMPOUNDING = ("continuous", "discrete")


def _inputs(underlying, strike, maturity, volatility, riskfree_rate, dividend_yield):
    s, k, t, sigma, r, y = prepare(
        *_align_pandas(
            underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
        )
    )
    mask = combine_masks(
        domain_check(s < 0.0, "underlying must be non-negative"),
        domain_check(k < 0.0, "strike must be non-negative"),
        domain_check(t < 0.0, "maturity must be non-negative"),
        domain_check(sigma < 0.0, "volatility must be non-negative"),
    )
    return s, k, t, sigma, r, y, mask


def _d1_d2(s, k, t, sigma, r, y):
    vol_sqrt_t = sigma * np.sqrt(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(s / k) + (r - y + 0.5 * sigma**2) * t) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def black_scholes_call(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
) -> Any:
    r"""Black-Scholes value of a European call.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset, :math:`S`. For real options
        this is the present value of the expected cash flows of the project
        or asset (ch. 28-30).
    strike : float, array_like or pandas object
        Exercise price, :math:`K`.
    maturity : float, array_like or pandas object
        Time to expiration in years, :math:`t`.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the underlying,
        :math:`\sigma`. The book often quotes the variance :math:`\sigma^2`;
        pass its square root.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate for the option's life. The
        book uses annual rates directly; convert with :math:`\ln(1 + r)`
        for exactness.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous yield paid by the underlying, :math:`y`; for real options,
        the annual cost of delay (ch. 28).

    Returns
    -------
    float, ndarray or pandas object
        :math:`C = S e^{-yt} N(d_1) - K e^{-rt} N(d_2)` with
        :math:`d_1 = [\ln(S/K) + (r - y + \sigma^2/2) t] / (\sigma \sqrt{t})`
        and :math:`d_2 = d_1 - \sigma \sqrt{t}`. At expiry or with zero
        volatility the value is the discounted intrinsic value.

    See Also
    --------
    black_scholes_put : Value of the matching put.
    dilution_adjusted_call : Calls issued by the firm itself.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "The Black-Scholes model".
    .. [2] F. Black and M. Scholes, "The pricing of options and corporate
       liabilities", *Journal of Political Economy* 81(3), 1973.

    Examples
    --------
    >>> from investval.options import black_scholes_call
    >>> round(black_scholes_call(100.0, 100.0, 1.0, 0.20, 0.05), 4)
    10.4506
    """
    s, k, t, sigma, r, y, mask = _inputs(
        underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
    )
    arrays = [np.asarray(x, dtype=np.float64) for x in (s, k, t, sigma, r, y)]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        forward_s = arrays[0] * np.exp(-arrays[5] * arrays[2])
        pv_k = arrays[1] * np.exp(-arrays[4] * arrays[2])
        d1, d2 = _d1_d2(*arrays)
        value = forward_s * special.ndtr(d1) - pv_k * special.ndtr(d2)
        degenerate = arrays[3] * np.sqrt(arrays[2]) == 0.0
        value = np.where(degenerate, np.maximum(forward_s - pv_k, 0.0), value)
        # A worthless underlying or an unreachable strike: the call is worthless.
        value = np.where((arrays[0] == 0.0) | np.isposinf(arrays[1]), 0.0, value)
    value = wrap_like(value, s, k, t, sigma, r, y)
    return finalize(apply_mask(value, mask))


def black_scholes_put(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
) -> Any:
    """Black-Scholes value of a European put.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset.
    strike : float, array_like or pandas object
        Exercise price.
    maturity : float, array_like or pandas object
        Time to expiration in years.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the underlying.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous yield paid by the underlying.

    Returns
    -------
    float, ndarray or pandas object
        :math:`P = K e^{-rt} [1 - N(d_2)] - S e^{-yt} [1 - N(d_1)]`, which
        satisfies put-call parity with :func:`black_scholes_call`.

    See Also
    --------
    black_scholes_call : Value of the matching call.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Put-call parity" and "Valuing puts".

    Examples
    --------
    >>> from investval.options import black_scholes_put
    >>> round(black_scholes_put(100.0, 100.0, 1.0, 0.20, 0.05), 4)
    5.5735
    """
    s, k, t, sigma, r, y, mask = _inputs(
        underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
    )
    # The inputs are checked above; checking them again in the call would
    # report one invalid input twice under the "warn" policy.
    with config_context(invalid="nan"):
        call = black_scholes_call(s, k, t, sigma, r, y)
    with np.errstate(over="ignore", invalid="ignore"):
        put = call - s * np.exp(-y * t) + k * np.exp(-r * t)
        put = np.maximum(put, 0.0)  # parity can leave -1e-15 for worthless puts
    return finalize(apply_mask(put, mask))


def dilution_adjusted_call(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    n_shares: FloatLike,
    n_options: FloatLike,
    option_price: FloatLike | None = None,
) -> Any:
    r"""Value of a call issued by the firm, adjusted for dilution.

    When warrants or management options are exercised the firm issues new
    shares, which lowers the value per share. The book adjusts the stock
    price for the expected dilution before applying Black-Scholes (ch. 5):

    .. math::

        S^{adj} = \frac{S n_s + W n_w}{n_s + n_w},

    where :math:`W` is the value of one option. Because :math:`W` depends on
    :math:`S^{adj}`, the value is a fixed point; if the options trade, their
    market price can be used for :math:`W` instead (one pass, as in the
    book's Avatek illustration).

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current price per share, :math:`S`.
    strike : float, array_like or pandas object
        Exercise price.
    maturity : float, array_like or pandas object
        Time to expiration in years.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log stock price.
    riskfree_rate : float, array_like or pandas object
        Risk-free rate for the option's life.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous dividend yield.
    n_shares : float, array_like or pandas object
        Shares outstanding, :math:`n_s`.
    n_options : float, array_like or pandas object
        Options (warrants) outstanding, :math:`n_w`.
    option_price : float, array_like or pandas object, optional
        Market price of one option, used as :math:`W` in the adjustment. If
        omitted, :math:`W` is solved for as a fixed point.

    Returns
    -------
    float, ndarray or pandas object
        Value of one option.

    Raises
    ------
    ConvergenceError
        If the fixed point cannot be bracketed (does not happen for
        non-negative inputs).

    See Also
    --------
    black_scholes_call : Value without dilution.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "The effect of exercise on underlying asset value", and
       ch. 16, "Management and employee options".

    Examples
    --------
    Avatek warrants (book, illustration 5.6): 19.637 million shares at
    $0.38, 1.8 million warrants trading at $0.12, strike $2.25, four years,
    a standard deviation of 93 % and a risk-free rate of 4.9 %:

    >>> from investval.options import dilution_adjusted_call
    >>> round(
    ...     dilution_adjusted_call(
    ...         0.38,
    ...         2.25,
    ...         4.0,
    ...         0.93,
    ...         0.049,
    ...         n_shares=19.637,
    ...         n_options=1.8,
    ...         option_price=0.12,
    ...     ),
    ...     2,
    ... )
    0.12
    """
    (
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        n_shares,
        n_options,
        option_price,
    ) = _align_pandas(
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        n_shares,
        n_options,
        option_price,
    )
    ns_, nw_ = prepare(n_shares, n_options)
    count_mask = combine_masks(
        domain_check(
            (ns_ < 0.0) | (nw_ < 0.0), "n_shares and n_options must be non-negative"
        ),
        domain_check(ns_ + nw_ <= 0.0, "n_shares + n_options must be positive"),
    )
    if option_price is not None:
        s, ns, nw, w = prepare(underlying, n_shares, n_options, option_price)
        with np.errstate(divide="ignore", invalid="ignore"):
            adjusted = (s * ns + w * nw) / (ns + nw)
        adjusted = apply_mask(adjusted, count_mask)
        return black_scholes_call(
            adjusted, strike, maturity, volatility, riskfree_rate, dividend_yield
        )
    domain_mask = combine_masks(
        count_mask,
        _inputs(
            underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
        )[-1],
    )

    def _solve(
        s: float,
        k: float,
        t: float,
        sigma: float,
        r: float,
        y: float,
        ns: float,
        nw: float,
    ) -> float:
        if not all(np.isfinite([s, k, t, sigma, r, y, ns, nw])):
            return float("nan")
        if min(s, k, t, sigma, ns, nw) < 0.0 or ns + nw <= 0.0:
            return float("nan")  # flagged by the domain checks above

        def gap(w: float) -> float:
            adjusted = (s * ns + w * nw) / (ns + nw)
            return float(black_scholes_call(adjusted, k, t, sigma, r, y)) - w

        upper = max(s, 1e-12)
        if gap(0.0) <= 0.0:
            return 0.0
        if gap(upper) > 0.0:  # pragma: no cover - impossible for s >= 0
            raise ConvergenceError("could not bracket the dilution fixed point")
        return float(optimize.brentq(gap, 0.0, upper, xtol=1e-12))

    value = apply_elementwise(
        _solve,
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        n_shares,
        n_options,
    )
    return finalize(apply_mask(value, domain_mask))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def continuous_rate(rate: FloatLike) -> Any:
    r"""Continuously compounded equivalent of an annual rate.

    The Black-Scholes model works in continuous time, so its riskless rate
    is the continuously compounded one (ch. 5, "Estimating the inputs").

    Parameters
    ----------
    rate : float, array_like or pandas object
        Annual (discretely compounded) rate, as a decimal.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\ln(1 + r)`.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if a rate is not above
        -100 %.

    See Also
    --------
    investval.tvm.effective_annual_rate : The inverse conversion, with
        ``periods_per_year=numpy.inf``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, box "Estimating the inputs to the Black-Scholes model".

    Examples
    --------
    A one-year Treasury rate of 6.2 % (the book's box):

    >>> from investval.options import continuous_rate
    >>> round(continuous_rate(0.062), 5)
    0.06015
    """
    (r,) = prepare(rate)
    mask = domain_check(r <= -1.0, "rate must be greater than -1 (-100 %)")
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.log1p(r)
    return finalize(apply_mask(result, mask))


def annualize_volatility(volatility: FloatLike, periods_per_year: FloatLike) -> Any:
    r"""Scale a per-period standard deviation to an annual one.

    With no serial correlation the variance of log returns grows linearly
    with time, so a weekly standard deviation is annualised with
    :math:`\sqrt{52}` and a monthly one with :math:`\sqrt{12}` (ch. 5).

    Parameters
    ----------
    volatility : float, array_like or pandas object
        Standard deviation of log returns over one period.
    periods_per_year : float, array_like or pandas object
        Number of periods in a year: 52 for weekly, 12 for monthly data.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\sigma \sqrt{m}`.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, for a negative
        volatility or a non-positive number of periods.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, box "Estimating the inputs to the Black-Scholes model".

    Examples
    --------
    Cisco's weekly standard deviation of 11.23 % (book illustration 5.2):

    >>> from investval.options import annualize_volatility
    >>> round(annualize_volatility(0.1123, 52), 2)
    0.81
    """
    sigma, m = prepare(volatility, periods_per_year)
    mask = combine_masks(
        domain_check(sigma < 0.0, "volatility must be non-negative"),
        domain_check(m <= 0.0, "periods_per_year must be positive"),
    )
    with np.errstate(invalid="ignore"):
        result = sigma * np.sqrt(m)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Details of the Black-Scholes model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class BlackScholesResult(Result):
    r"""Black-Scholes value with the intermediate results the book prints.

    Every field is a float for scalar inputs and an array or pandas object
    otherwise.

    Attributes
    ----------
    value : float, ndarray or pandas object
        Value of the option.
    d1, d2 : float, ndarray or pandas object
        :math:`d_1` and :math:`d_2`; :math:`\pm\infty` at expiry or with zero
        volatility.
    n_d1, n_d2 : float, ndarray or pandas object
        :math:`N(d_1)` and :math:`N(d_2)`, the cumulative standard normal
        probabilities printed in the book's illustrations (for calls and
        puts alike).
    delta : float, ndarray or pandas object
        Units of the underlying in the replicating portfolio,
        :math:`e^{-yt} N(d_1)` for a call and :math:`-e^{-yt} N(-d_1)` for a
        put. The book calls :math:`N(d_1)` the delta; with a dividend yield
        the two differ by :math:`e^{-yt}`.
    borrowing : float, ndarray or pandas object
        Amount borrowed in the replicating portfolio,
        :math:`K e^{-rt} N(d_2)` for a call; negative for a put (lending
        :math:`K e^{-rt} N(-d_2)`). ``value = delta * underlying -
        borrowing``.
    probability_of_exercise : float, ndarray or pandas object
        Risk-neutral probability that the option ends in the money,
        :math:`N(d_2)` for a call and :math:`N(-d_2)` for a put.
    """

    value: Any
    d1: Any
    d2: Any
    n_d1: Any
    n_d2: Any
    delta: Any
    borrowing: Any
    probability_of_exercise: Any


def _arrays(*xs: Any) -> list[np.ndarray]:
    return [np.asarray(x, dtype=np.float64) for x in xs]


def _d_limits(s, k, t, sigma, r, y):
    """d1, d2 with expiry and zero volatility resolved to +-inf."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d1, d2 = _d1_d2(s, k, t, sigma, r, y)
        forward_s = s * np.exp(-y * t)
        pv_k = k * np.exp(-r * t)
        degenerate = sigma * np.sqrt(t) == 0.0
        limit = np.where(forward_s > pv_k, np.inf, -np.inf)
        d1 = np.where(degenerate, limit, d1)
        d2 = np.where(degenerate, limit, d2)
    return d1, d2, forward_s, pv_k


def black_scholes(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    kind: str = "call",
) -> BlackScholesResult:
    r"""Black-Scholes value with :math:`d_1`, :math:`d_2` and the replicating portfolio.

    The book's illustrations print :math:`d_1`, :math:`d_2`, :math:`N(d_1)`
    and :math:`N(d_2)` along with the value; this function returns them all,
    together with the replicating portfolio of the model: a call is
    replicated by buying :math:`e^{-yt}N(d_1)` units of the underlying and
    borrowing :math:`K e^{-rt} N(d_2)` (ch. 5).

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset, :math:`S`.
    strike : float, array_like or pandas object
        Exercise price, :math:`K`.
    maturity : float, array_like or pandas object
        Time to expiration in years, :math:`t`.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the underlying.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate (the book uses annual rates
        directly).
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous dividend yield; for real options, the cost of delay.
    kind : {"call", "put"}, default "call"
        Option type.

    Returns
    -------
    BlackScholesResult
        Value, :math:`d_1, d_2, N(d_1), N(d_2)`, the replicating portfolio
        and the risk-neutral probability of exercise.

    Raises
    ------
    ValueError
        For an unknown ``kind`` and, under the default ``invalid="raise"``
        policy, for negative inputs.

    See Also
    --------
    black_scholes_call, black_scholes_put : The values only.
    black_scholes_greeks : Sensitivities to every input.

    Notes
    -----
    .. math::

        C = S e^{-yt} N(d_1) - K e^{-rt} N(d_2), \qquad
        P = K e^{-rt} N(-d_2) - S e^{-yt} N(-d_1),

    with :math:`d_1 = [\ln(S/K) + (r - y + \sigma^2/2)t]/(\sigma\sqrt t)` and
    :math:`d_2 = d_1 - \sigma\sqrt t`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "The Black-Scholes model" and "Put-call parity".

    Examples
    --------
    The Cisco July 2001 call (book illustration 5.2): stock $13.62, strike
    $15, 103 days, standard deviation 81 %, Treasury bill rate 4.63 %:

    >>> from investval.options import black_scholes
    >>> res = black_scholes(13.62, 15.0, 103 / 365, 0.81, 0.0463)
    >>> round(res.n_d1, 4), round(res.n_d2, 4), round(res.value, 2)
    (0.5085, 0.3413, 1.87)

    The replicating portfolio: buy ``delta`` shares, borrow ``borrowing``:

    >>> round(res.delta * 13.62 - res.borrowing, 2)
    1.87
    """
    check_option(kind, "kind", _KINDS)
    s, k, t, sigma, r, y, mask = _inputs(
        underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
    )
    inputs = (s, k, t, sigma, r, y)
    sa, ka, ta, siga, ra, ya = _arrays(*inputs)
    with np.errstate(invalid="ignore", over="ignore"):
        d1, d2, forward_s, pv_k = _d_limits(sa, ka, ta, siga, ra, ya)
        n_d1, n_d2 = special.ndtr(d1), special.ndtr(d2)
        dy = np.exp(-ya * ta)
        if kind == "call":
            value = forward_s * n_d1 - pv_k * n_d2
            delta = dy * n_d1
            borrowing = pv_k * n_d2
            probability = n_d2
        else:
            value = pv_k * special.ndtr(-d2) - forward_s * special.ndtr(-d1)
            delta = -dy * special.ndtr(-d1)
            borrowing = -pv_k * special.ndtr(-d2)
            probability = special.ndtr(-d2)

    def out(x: Any) -> Any:
        return finalize(apply_mask(wrap_like(x, *inputs), mask))

    return BlackScholesResult(
        value=out(value),
        d1=out(d1),
        d2=out(d2),
        n_d1=out(n_d1),
        n_d2=out(n_d2),
        delta=out(delta),
        borrowing=out(borrowing),
        probability_of_exercise=out(probability),
    )


@dataclass(frozen=True, repr=False)
class GreeksResult(Result):
    r"""Sensitivities of a Black-Scholes value to its inputs.

    Each field is the partial derivative of the option value, per unit of
    the input (per 1.00 of volatility or rate, not per percentage point).
    Together they quantify the directions of the book's table 5.1.

    Attributes
    ----------
    delta : float, ndarray or pandas object
        With respect to the value of the underlying (table 5.1: calls up,
        puts down).
    gamma : float, ndarray or pandas object
        Second derivative with respect to the value of the underlying.
    vega : float, ndarray or pandas object
        With respect to the volatility (table 5.1: up for both).
    theta : float, ndarray or pandas object
        With respect to the passage of time, :math:`-\partial V/\partial t`,
        per year. Table 5.1's "longer time to expiration raises the value"
        is :math:`-\theta > 0`; deep in-the-money European puts can be the
        exception.
    rho : float, ndarray or pandas object
        With respect to the riskless rate (table 5.1: calls up, puts down).
    psi : float, ndarray or pandas object
        With respect to the dividend yield (table 5.1: calls down, puts up).
    dual_delta : float, ndarray or pandas object
        With respect to the strike (table 5.1: calls down, puts up).
    """

    delta: Any
    gamma: Any
    vega: Any
    theta: Any
    rho: Any
    psi: Any
    dual_delta: Any


def black_scholes_greeks(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    kind: str = "call",
) -> GreeksResult:
    r"""Sensitivities of a Black-Scholes value to each of its six inputs.

    Table 5.1 of the book lists how the value of calls and puts responds to
    an increase in each determinant; these partial derivatives measure it.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset.
    strike : float, array_like or pandas object
        Exercise price.
    maturity : float, array_like or pandas object
        Time to expiration in years; must be positive.
    volatility : float, array_like or pandas object
        Annualised standard deviation; must be positive.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous dividend yield.
    kind : {"call", "put"}, default "call"
        Option type.

    Returns
    -------
    GreeksResult
        ``delta``, ``gamma``, ``vega``, ``theta``, ``rho``, ``psi`` and
        ``dual_delta``.

    Raises
    ------
    ValueError
        For an unknown ``kind`` and, under the default ``invalid="raise"``
        policy, for a non-positive maturity or volatility or negative
        values.

    See Also
    --------
    black_scholes : Value and replicating portfolio.

    Notes
    -----
    For a call, with :math:`\varphi` the standard normal density:
    :math:`\Delta = e^{-yt}N(d_1)`,
    :math:`\Gamma = e^{-yt}\varphi(d_1)/(S\sigma\sqrt t)`,
    vega :math:`= S e^{-yt}\varphi(d_1)\sqrt t`,
    :math:`\rho = K t e^{-rt} N(d_2)`,
    :math:`\psi = -S t e^{-yt} N(d_1)`,
    :math:`\partial C/\partial K = -e^{-rt}N(d_2)` and
    :math:`\Theta = -S e^{-yt}\varphi(d_1)\sigma/(2\sqrt t)
    - rKe^{-rt}N(d_2) + ySe^{-yt}N(d_1)`; puts follow from put-call parity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Determinants of option value", table 5.1.
    .. [2] J. Hull, *Options, Futures, and Other Derivatives*, ch. "The Greek
       letters".

    Examples
    --------
    >>> from investval.options import black_scholes_greeks
    >>> g = black_scholes_greeks(100.0, 100.0, 1.0, 0.20, 0.05)
    >>> round(g.delta, 4), round(g.vega, 2), round(g.rho, 2)
    (0.6368, 37.52, 53.23)
    """
    check_option(kind, "kind", _KINDS)
    s, k, t, sigma, r, y, mask = _inputs(
        underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
    )
    mask = combine_masks(
        mask,
        domain_check(t <= 0.0, "maturity must be positive"),
        domain_check(sigma <= 0.0, "volatility must be positive"),
    )
    inputs = (s, k, t, sigma, r, y)
    sa, ka, ta, siga, ra, ya = _arrays(*inputs)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d1, d2 = _d1_d2(sa, ka, ta, siga, ra, ya)
        root_t = np.sqrt(ta)
        dy, dr = np.exp(-ya * ta), np.exp(-ra * ta)
        density = np.exp(-0.5 * d1**2) / math.sqrt(2.0 * math.pi)
        gamma = np.where(sa == 0.0, 0.0, dy * density / (sa * siga * root_t))
        vega = sa * dy * density * root_t
        decay = -sa * dy * density * siga / (2.0 * root_t)
        if kind == "call":
            n1, n2 = special.ndtr(d1), special.ndtr(d2)
            delta = dy * n1
            theta = decay - ra * ka * dr * n2 + ya * sa * dy * n1
            rho = ka * ta * dr * n2
            psi = -sa * ta * dy * n1
            dual_delta = -dr * n2
        else:
            m1, m2 = special.ndtr(-d1), special.ndtr(-d2)
            delta = -dy * m1
            theta = decay + ra * ka * dr * m2 - ya * sa * dy * m1
            rho = -ka * ta * dr * m2
            psi = sa * ta * dy * m1
            dual_delta = dr * m2

    def out(x: Any) -> Any:
        return finalize(apply_mask(wrap_like(x, *inputs), mask))

    return GreeksResult(
        delta=out(delta),
        gamma=out(gamma),
        vega=out(vega),
        theta=out(theta),
        rho=out(rho),
        psi=out(psi),
        dual_delta=out(dual_delta),
    )


def implied_volatility(
    option_price: FloatLike,
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    kind: str = "call",
) -> Any:
    r"""Volatility at which the Black-Scholes value equals a market price.

    Of the inputs to the model only the variance is open to real dispute;
    the variance that makes the model value equal the market price is the
    implied variance, and its square root the implied volatility (ch. 5).

    Parameters
    ----------
    option_price : float, array_like or pandas object
        Market price of the option.
    underlying : float, array_like or pandas object
        Current value of the underlying asset; must be positive.
    strike : float, array_like or pandas object
        Exercise price; must be positive.
    maturity : float, array_like or pandas object
        Time to expiration in years; must be positive.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous dividend yield.
    kind : {"call", "put"}, default "call"
        Option type.

    Returns
    -------
    float, ndarray or pandas object
        Annualised implied standard deviation.

    Raises
    ------
    ValueError
        For an unknown ``kind`` and, under the default ``invalid="raise"``
        policy, when the price is not strictly between the no-arbitrage
        bounds (the intrinsic value of the forward and the discounted
        underlying for calls, the discounted strike for puts), or for a
        non-positive maturity, underlying or strike.
    ConvergenceError
        If the root cannot be bracketed (does not happen for prices inside
        the bounds).

    See Also
    --------
    black_scholes_call : The model being inverted.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, box "Implied volatility".

    Examples
    --------
    The Cisco call traded at $2 (book box "Implied volatility"):

    >>> from investval.options import implied_volatility
    >>> round(implied_volatility(2.0, 13.62, 15.0, 0.2822, 0.0463), 4)
    0.854
    """
    check_option(kind, "kind", _KINDS)
    p, s, k, t, r, y = prepare(
        *_align_pandas(
            option_price, underlying, strike, maturity, riskfree_rate, dividend_yield
        )
    )
    with np.errstate(over="ignore", invalid="ignore"):
        forward_s = s * np.exp(-y * t)
        pv_k = k * np.exp(-r * t)
        if kind == "call":
            lower, upper = np.maximum(forward_s - pv_k, 0.0), forward_s
        else:
            lower, upper = np.maximum(pv_k - forward_s, 0.0), pv_k
    mask = combine_masks(
        domain_check(s <= 0.0, "underlying must be positive"),
        domain_check(k <= 0.0, "strike must be positive"),
        domain_check(t <= 0.0, "maturity must be positive"),
        domain_check(
            (p <= lower) | (p >= upper),
            "option_price must lie strictly between the no-arbitrage bounds "
            "(intrinsic value of the forward and the discounted underlying "
            "for a call or the discounted strike for a put)",
        ),
    )
    value_of = black_scholes_call if kind == "call" else black_scholes_put

    def solve(price: float, s: float, k: float, t: float, r: float, y: float) -> float:
        if not all(np.isfinite([price, s, k, t, r, y])) or min(s, k, t) <= 0.0:
            return float("nan")
        fs, pk = s * math.exp(-y * t), k * math.exp(-r * t)
        lo, hi = (max(fs - pk, 0.0), fs) if kind == "call" else (max(pk - fs, 0.0), pk)
        if not lo < price < hi:
            return float("nan")

        def gap(vol: float) -> float:
            return float(value_of(s, k, t, vol, r, y)) - price

        floor = 1e-9
        if gap(floor) >= 0.0:
            return floor
        cap = 1.0
        while gap(cap) < 0.0:
            cap *= 2.0
            if cap > 1e6:  # pragma: no cover - the call tends to fs
                raise ConvergenceError("could not bracket the implied volatility")
        return float(optimize.brentq(gap, floor, cap, xtol=1e-14, rtol=1e-12))

    result = apply_elementwise(solve, p, s, k, t, r, y)
    return finalize(apply_mask(result, mask))


def put_from_call(
    call_value: FloatLike,
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
) -> Any:
    r"""Value of a European put from the matching call by put-call parity.

    Selling a call, buying a put with the same strike and expiration and
    buying the underlying pays the strike for certain, so (ch. 5)

    .. math::

        P = C - S e^{-yt} + K e^{-rt}.

    Parameters
    ----------
    call_value : float, array_like or pandas object
        Value of the call.
    underlying : float, array_like or pandas object
        Current value of the underlying asset.
    strike : float, array_like or pandas object
        Common exercise price.
    maturity : float, array_like or pandas object
        Common time to expiration in years.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous dividend yield.

    Returns
    -------
    float, ndarray or pandas object
        Value of the put.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, for a negative
        maturity.

    See Also
    --------
    call_from_put : The reverse relation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Put-call parity".

    Examples
    --------
    The Cisco put (book illustration 5.7), from the $1.87 call:

    >>> from investval.options import put_from_call
    >>> round(put_from_call(1.87, 13.62, 15.0, 0.2822, 0.0463), 2)
    3.06
    """
    c, s, k, t, r, y = prepare(
        call_value, underlying, strike, maturity, riskfree_rate, dividend_yield
    )
    mask = domain_check(t < 0.0, "maturity must be non-negative")
    with np.errstate(over="ignore", invalid="ignore"):
        result = c - s * np.exp(-y * t) + k * np.exp(-r * t)
    return finalize(apply_mask(result, mask))


def call_from_put(
    put_value: FloatLike,
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
) -> Any:
    r"""Value of a European call from the matching put by put-call parity.

    Parameters
    ----------
    put_value : float, array_like or pandas object
        Value of the put.
    underlying : float, array_like or pandas object
        Current value of the underlying asset.
    strike : float, array_like or pandas object
        Common exercise price.
    maturity : float, array_like or pandas object
        Common time to expiration in years.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous dividend yield.

    Returns
    -------
    float, ndarray or pandas object
        :math:`C = P + S e^{-yt} - K e^{-rt}`.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, for a negative
        maturity.

    See Also
    --------
    put_from_call : The reverse relation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Put-call parity".

    Examples
    --------
    >>> from investval.options import call_from_put
    >>> round(call_from_put(3.0559, 13.62, 15.0, 0.2822, 0.0463), 2)
    1.87
    """
    p, s, k, t, r, y = prepare(
        put_value, underlying, strike, maturity, riskfree_rate, dividend_yield
    )
    mask = domain_check(t < 0.0, "maturity must be non-negative")
    with np.errstate(over="ignore", invalid="ignore"):
        result = p + s * np.exp(-y * t) - k * np.exp(-r * t)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Dividends and early exercise
# ---------------------------------------------------------------------------


def _dividend_schedule(
    dividends: Any, dividend_times: Any
) -> tuple[np.ndarray, np.ndarray]:
    if dividends is None and dividend_times is None:
        return np.empty(0), np.empty(0)
    if dividends is None or dividend_times is None:
        raise ValueError("dividends and dividend_times must be given together")
    amounts = np.atleast_1d(np.asarray(dividends, dtype=np.float64))
    times = np.atleast_1d(np.asarray(dividend_times, dtype=np.float64))
    if amounts.ndim != 1 or times.ndim != 1 or amounts.shape != times.shape:
        raise ValueError(
            "dividends and dividend_times must be one-dimensional sequences of "
            f"the same length; got shapes {amounts.shape} and {times.shape}"
        )
    if not (np.all(np.isfinite(times)) and np.all(np.isfinite(amounts))):
        raise ValueError("dividends and dividend_times must be finite")
    if np.any(times <= 0.0):
        raise ValueError(
            "dividend_times must be positive (a dividend paid today is already "
            "out of the price)"
        )
    if np.any(amounts < 0.0):
        raise ValueError("dividends must be non-negative")
    return amounts, times


def _discount(rate: Any, time: Any, compounding: str) -> Any:
    if compounding == "continuous":
        return np.exp(-rate * time)
    return (1.0 + rate) ** -time


def dividend_adjusted_underlying(
    underlying: FloatLike,
    dividends: Sequence[float],
    dividend_times: Sequence[float],
    riskfree_rate: FloatLike,
    *,
    maturity: float | None = None,
    compounding: str = "discrete",
) -> Any:
    r"""Value of the underlying net of the dividends paid during an option's life.

    For short-term options the book subtracts the present value of the
    expected dividends from the current price and uses the result as
    :math:`S` in the Black-Scholes model (ch. 5):

    .. math::

        S^{adj} = S - \sum_{\tau_i \le t} \frac{D_i}{(1 + r)^{\tau_i}}.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset.
    dividends : sequence of float
        Expected dividends per unit of the underlying.
    dividend_times : sequence of float
        Ex-dividend times in years, one per dividend.
    riskfree_rate : float, array_like or pandas object
        Annual risk-free rate used to discount the dividends.
    maturity : float, optional
        Expiration of the option; dividends after it are ignored. ``None``
        counts every dividend.
    compounding : {"discrete", "continuous"}, default "discrete"
        Discount with :math:`(1 + r)^{-\tau}` (the book's illustrations) or
        :math:`e^{-r\tau}`.

    Returns
    -------
    float, ndarray or pandas object
        Adjusted value of the underlying.

    Raises
    ------
    ValueError
        For an unknown ``compounding``, dividend sequences of different
        lengths or negative entries, and, under the default
        ``invalid="raise"`` policy, when the dividends are worth more than
        the underlying.

    See Also
    --------
    pseudo_american_call : Uses the adjustment at every ex-dividend date.
    black_scholes_call : The ``dividend_yield`` argument handles a
        continuous yield instead (long-term options).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Dividends".

    Examples
    --------
    AT&T (book illustration 5.3): $20.50 stock, a $0.15 dividend in 23
    days, a 4.63 % riskless rate:

    >>> from investval.options import dividend_adjusted_underlying
    >>> round(dividend_adjusted_underlying(20.50, [0.15], [23 / 365], 0.0463), 2)
    20.35
    """
    check_option(compounding, "compounding", _COMPOUNDING)
    amounts, times = _dividend_schedule(dividends, dividend_times)
    s, r = prepare(underlying, riskfree_rate)
    pv: Any = 0.0 * r  # keeps the labels of the rate when nothing is paid
    with np.errstate(over="ignore", invalid="ignore"):
        for amount, tau in zip(amounts, times, strict=True):
            if maturity is not None and tau > maturity:
                continue
            pv = pv + amount * _discount(r, tau, compounding)
        result = s - pv
    mask = domain_check(
        result < 0.0, "dividends: their present value exceeds the underlying"
    )
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class PseudoAmericanResult(Result):
    """Pseudo-American value of a call on a dividend-paying asset.

    Attributes
    ----------
    value : float
        Largest of the candidate values: the pseudo-American value.
    exercise_time : float
        Time in years of the candidate with the largest value: just before
        that ex-dividend date, or the expiration.
    candidates : pandas.DataFrame
        One row per candidate exercise time (index ``exercise_time``) with
        the columns ``adjusted_underlying`` (price net of the dividends
        paid before that time) and ``value`` (Black-Scholes value of a
        European call expiring then).
    """

    value: float
    exercise_time: float
    candidates: pd.DataFrame


def pseudo_american_call(
    underlying: float,
    strike: float,
    maturity: float,
    volatility: float,
    riskfree_rate: float,
    *,
    dividends: Sequence[float],
    dividend_times: Sequence[float],
    compounding: str = "discrete",
) -> PseudoAmericanResult:
    r"""Pseudo-American value of a call: the best of exercising before each ex-date.

    A call on a dividend-paying stock may be exercised just before an
    ex-dividend date. The book's approach 1 (ch. 5): value the call as a
    European option expiring just before each ex-dividend date, with the
    price reduced by the present value of the dividends paid before that
    date, and as one expiring at maturity with all dividends removed; take
    the largest value.

    Parameters
    ----------
    underlying : float
        Current price of the underlying.
    strike : float
        Exercise price.
    maturity : float
        Time to expiration in years.
    volatility : float
        Annualised standard deviation of the log price.
    riskfree_rate : float
        Risk-free rate, used both in the Black-Scholes model and to
        discount the dividends.
    dividends : sequence of float
        Expected dividends per share.
    dividend_times : sequence of float
        Ex-dividend times in years.
    compounding : {"discrete", "continuous"}, default "discrete"
        How the dividends are discounted (the book uses
        :math:`(1 + r)^{-\tau}`).

    Returns
    -------
    PseudoAmericanResult
        Value, best exercise time and the table of candidates.

    Raises
    ------
    ValueError
        If an input is not a scalar, for unknown option strings or
        inconsistent dividend sequences, and, under the default
        ``invalid="raise"`` policy, for negative inputs, a non-positive
        maturity or dividends worth more than the price.

    See Also
    --------
    dividend_adjusted_underlying : The price adjustment.
    binomial_option_value : Approach 2, the binomial tree with early
        exercise at every node.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Early exercise", approach 1.

    Examples
    --------
    Book illustration 5.5: $40 stock, $35 strike, eight months, variance
    0.05, 4 % riskless rate, $0.80 dividends in 1, 4 and 7 months:

    >>> import math
    >>> from investval.options import pseudo_american_call
    >>> res = pseudo_american_call(
    ...     40.0,
    ...     35.0,
    ...     8 / 12,
    ...     math.sqrt(0.05),
    ...     0.04,
    ...     dividends=[0.8, 0.8, 0.8],
    ...     dividend_times=[1 / 12, 4 / 12, 7 / 12],
    ... )
    >>> round(res.value, 3), round(res.exercise_time * 12)
    (5.131, 1)
    """
    for name, x in (
        ("underlying", underlying),
        ("strike", strike),
        ("maturity", maturity),
        ("volatility", volatility),
        ("riskfree_rate", riskfree_rate),
    ):
        if is_pandas(x) or np.ndim(x) != 0:
            raise ValueError(f"pseudo_american_call takes scalar inputs; {name} is not")
    check_option(compounding, "compounding", _COMPOUNDING)
    amounts, times = _dividend_schedule(dividends, dividend_times)
    s, k, t, sigma, r = (
        float(x) for x in (underlying, strike, maturity, volatility, riskfree_rate)
    )
    exercise_times = sorted({float(tau) for tau in times if 0.0 < tau < t} | {t})
    adjusted = []
    for when in exercise_times:
        # Before an ex-dividend date the dividends paid strictly earlier are
        # out of the price; at maturity, every dividend paid up to it.
        pv = sum(
            a * _discount(r, tau, compounding)
            for a, tau in zip(amounts, times, strict=True)
            if tau < when or (when == t and tau <= t)
        )
        adjusted.append(s - pv)
    mask = combine_masks(
        domain_check(s < 0.0, "underlying must be non-negative"),
        domain_check(k < 0.0, "strike must be non-negative"),
        domain_check(t <= 0.0, "maturity must be positive"),
        domain_check(sigma < 0.0, "volatility must be non-negative"),
        domain_check(
            min(adjusted) < 0.0,
            "dividends: their present value exceeds the underlying",
        ),
    )
    if mask is None:
        values = [
            float(black_scholes_call(sa, k, when, sigma, r))
            for sa, when in zip(adjusted, exercise_times, strict=True)
        ]
    else:
        values = [float("nan")] * len(exercise_times)
    candidates = pd.DataFrame(
        {"adjusted_underlying": adjusted, "value": values},
        index=pd.Index(exercise_times, name="exercise_time"),
    )
    if mask is not None:
        return PseudoAmericanResult(
            value=float("nan"), exercise_time=float("nan"), candidates=candidates
        )
    best = int(np.argmax(values))
    return PseudoAmericanResult(
        value=values[best], exercise_time=exercise_times[best], candidates=candidates
    )


def capped_call(
    underlying: FloatLike,
    strike: FloatLike,
    cap: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
) -> Any:
    r"""Value of a call whose payoff is capped, as a call spread.

    A capped call pays :math:`\min(S, K_2) - K_1` when exercised. The book
    approximates its value by valuing the call twice, at the strike and at
    the cap, and taking the difference (ch. 5, "Capped and barrier
    options"; ch. 29 caps an expansion option the same way):

    .. math::

        C^{cap} = C(K = K_1) - C(K = K_2).

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset.
    strike : float, array_like or pandas object
        Exercise price, :math:`K_1`.
    cap : float, array_like or pandas object
        Value of the underlying above which the payoff stops growing,
        :math:`K_2 \ge K_1`.
    maturity : float, array_like or pandas object
        Time to expiration in years.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the underlying.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous dividend yield (cost of delay).

    Returns
    -------
    float, ndarray or pandas object
        Value of the capped call; never above :math:`K_2 - K_1`.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if the cap is below the
        strike, or for the cases of :func:`black_scholes_call`.

    See Also
    --------
    black_scholes_call : The uncapped call.
    barrier_option : Knock-out options, where the option dies at the
        barrier instead.

    Notes
    -----
    The call spread is the exact value of a European capped call. An
    American capped call is exercised as soon as the price reaches the cap
    and is worth somewhat more; value it with a binomial tree.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Capped and barrier options"; ch. 29, "When are options to
       expand valuable?".

    Examples
    --------
    Ambev's expansion option capped at a present value of $2 billion (book,
    footnote to ch. 29): $218 million less $76 million:

    >>> from investval.options import capped_call
    >>> round(capped_call(750.0, 1000.0, 2000.0, 5.0, 0.35, 0.05))
    142
    """
    underlying, strike, cap, maturity, volatility, riskfree_rate, dividend_yield = (
        _align_pandas(
            underlying, strike, cap, maturity, volatility, riskfree_rate, dividend_yield
        )
    )
    k, c = prepare(strike, cap)
    mask = domain_check(c < k, "cap must not be below the strike")
    with np.errstate(invalid="ignore"):
        value = black_scholes_call(
            underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
        ) - black_scholes_call(
            underlying, cap, maturity, volatility, riskfree_rate, dividend_yield
        )
    return finalize(apply_mask(value, mask))
