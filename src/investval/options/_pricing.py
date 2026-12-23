"""Option pricing models (book chapter 5).

Black-Scholes prices for European options on an asset with a continuous
dividend yield, and the dilution adjustment for options issued by the firm
itself (warrants, management options).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import optimize, special

from .._typing import FloatLike
from .._validation import (
    apply_elementwise,
    apply_mask,
    combine_masks,
    domain_check,
    finalize,
    prepare,
    wrap_like,
)
from ..exceptions import ConvergenceError

__all__ = [
    "black_scholes_call",
    "black_scholes_put",
    "dilution_adjusted_call",
]


def _inputs(underlying, strike, maturity, volatility, riskfree_rate, dividend_yield):
    s, k, t, sigma, r, y = prepare(
        underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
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
    call = black_scholes_call(s, k, t, sigma, r, y)
    with np.errstate(over="ignore", invalid="ignore"):
        put = call - s * np.exp(-y * t) + k * np.exp(-r * t)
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
    if option_price is not None:
        s, ns, nw, w = prepare(underlying, n_shares, n_options, option_price)
        adjusted = (s * ns + w * nw) / (ns + nw)
        return black_scholes_call(
            adjusted, strike, maturity, volatility, riskfree_rate, dividend_yield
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

        def gap(w: float) -> float:
            adjusted = (s * ns + w * nw) / (ns + nw)
            return float(black_scholes_call(adjusted, k, t, sigma, r, y)) - w

        upper = max(s, 1e-12)
        if gap(0.0) <= 0.0:
            return 0.0
        if gap(upper) > 0.0:  # pragma: no cover - impossible for s >= 0
            raise ConvergenceError("could not bracket the dilution fixed point")
        return float(optimize.brentq(gap, 0.0, upper, xtol=1e-12))

    return apply_elementwise(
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
