r"""Option models beyond plain calls and puts (book chapter 5, "Extensions").

Chapter 5 ends with options whose payoffs the Black-Scholes model does not
capture directly; all of them turn up when real assets are valued as options
(ch. 28-30):

* **Barrier options**, whose payoff or life depends on the underlying asset
  reaching a level during the option's life. A knock-out option dies when
  the asset crosses the barrier; the capped call of the book is a relative.
  Ignoring a cap or a knock-out condition overstates the value of an option.
* **Compound options**, options on options: each stage of a sequential
  expansion is an option on the next one. Valued as simple options they are
  undervalued.
* **Rainbow options**, exposed to more than one source of uncertainty. The
  option to exchange one asset for another (Margrabe) is the simplest one;
  it values, for example, the right to invest when both the value of the
  project and its cost are uncertain.
* **Jump processes**: Merton's jump-diffusion model adds sudden price jumps
  to the continuous price process of Black and Scholes.

All functions are vectorised like :func:`investval.options.black_scholes_call`:
continuous compounding, continuous dividend yields, time in years, and the
"same kind in, same kind out" rule.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np
from scipy import optimize, special, stats

from .._typing import FloatLike
from .._validation import (
    apply_elementwise,
    apply_mask,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
    wrap_like,
)
from ..exceptions import ConvergenceError
from ._pricing import _align_pandas, _d1_d2

__all__ = [
    "barrier_option",
    "compound_option",
    "exchange_option",
    "jump_diffusion_option",
]

_KINDS = ("call", "put")
_BARRIER_TYPES = ("down-and-out", "down-and-in", "up-and-out", "up-and-in")
_TWO_PI = 2.0 * math.pi
# Gauss-Legendre nodes and weights on [-1, 1] used by the bivariate normal
# integral (Genz 2004 uses 6, 12 and 20 points depending on |rho|).
_GAUSS_LEGENDRE = {n: np.polynomial.legendre.leggauss(n) for n in (6, 12, 20)}
# Poisson tail mass left out of the jump-diffusion series.
_POISSON_TAIL = 1e-15


# ---------------------------------------------------------------------------
# Private numerical helpers
# ---------------------------------------------------------------------------


def _ncdf(x: float) -> float:
    """Standard normal CDF of a Python float, accurate in both tails."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _bvn_upper(h: float, k: float, r: float) -> float:
    """``P(X > h, Y > k)`` for standard normals with correlation ``r``.

    Drezner and Wesolowsky (1990) with the refinements of Genz (2004): Gauss-
    Legendre quadrature of the Plackett integral for ``|r| < 0.925`` and of
    an asymptotic expansion around ``|r| = 1`` otherwise. Accurate to about
    1e-15 in absolute terms.
    """
    if math.isnan(h) or math.isnan(k) or math.isnan(r):
        return math.nan
    r = min(max(r, -1.0), 1.0)
    if h == math.inf or k == math.inf:
        return 0.0
    if h == -math.inf:
        return 1.0 if k == -math.inf else _ncdf(-k)
    if k == -math.inf:
        return _ncdf(-h)
    if r == 0.0:
        return _ncdf(-h) * _ncdf(-k)
    abs_r = abs(r)
    n_points = 6 if abs_r < 0.3 else (12 if abs_r < 0.75 else 20)
    x, w = _GAUSS_LEGENDRE[n_points]
    hk = h * k
    if abs_r < 0.925:
        hs = (h * h + k * k) / 2.0
        asr = math.asin(r)
        sn = np.sin(asr * (x + 1.0) / 2.0)
        bvn = float(np.sum(w * np.exp((sn * hk - hs) / (1.0 - sn * sn))))
        return bvn * asr / (2.0 * _TWO_PI) + _ncdf(-h) * _ncdf(-k)
    if r < 0.0:
        k = -k
        hk = -hk
    bvn = 0.0
    if abs_r < 1.0:
        as_ = (1.0 - r) * (1.0 + r)
        a = math.sqrt(as_)
        bs = (h - k) ** 2
        c = (4.0 - hk) / 8.0
        d = (12.0 - hk) / 16.0
        asr = -(bs / as_ + hk) / 2.0
        if asr > -100.0:
            bvn = (
                a
                * math.exp(asr)
                * (
                    1.0
                    - c * (bs - as_) * (1.0 - d * bs / 5.0) / 3.0
                    + c * d * as_ * as_ / 5.0
                )
            )
        if hk > -160.0:
            b = math.sqrt(bs)
            bvn -= (
                math.exp(-hk / 2.0)
                * math.sqrt(_TWO_PI)
                * _ncdf(-b / a)
                * b
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0)
            )
        a /= 2.0
        xs = (a * (x + 1.0)) ** 2
        rs = np.sqrt(1.0 - xs)
        with np.errstate(divide="ignore", over="ignore"):
            asr_nodes = -(bs / xs + hk) / 2.0
        keep = asr_nodes > -100.0
        terms = np.exp(asr_nodes[keep]) * (
            np.exp(-hk * (1.0 - rs[keep]) / (2.0 * (1.0 + rs[keep]))) / rs[keep]
            - (1.0 + c * xs[keep] * (1.0 + d * xs[keep]))
        )
        bvn += a * float(np.sum(w[keep] * terms))
        bvn = -bvn / _TWO_PI
    if r > 0.0:
        bvn += _ncdf(-max(h, k))
    else:
        bvn = -bvn + max(0.0, _ncdf(-h) - _ncdf(-k))
    return min(max(bvn, 0.0), 1.0)


def _bvn_lower(a: float, b: float, rho: float) -> float:
    """``P(X <= a, Y <= b)`` for standard normals with correlation ``rho``."""
    return _bvn_upper(-a, -b, rho)


def _bivariate_normal_cdf(a: Any, b: Any, rho: Any) -> Any:
    """Bivariate standard normal CDF ``M(a, b; rho)``, broadcasting arrays.

    Parameters
    ----------
    a, b : float or array_like
        Upper integration limits.
    rho : float or array_like
        Correlation coefficient, in [-1, 1].

    Returns
    -------
    float or ndarray
        ``P(X <= a, Y <= b)``.
    """
    arrays = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(rho, dtype=np.float64),
    )
    out = np.empty(arrays[0].shape)
    for idx in np.ndindex(out.shape):
        out[idx] = _bvn_lower(*(float(x[idx]) for x in arrays))
    return finalize(out)


def _bs_core(s: Any, k: Any, t: Any, sigma: Any, r: Any, y: Any, phi: float) -> Any:
    """Black-Scholes value on arrays without domain checks (``phi = +-1``)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        forward_s = s * np.exp(-y * t)
        pv_k = k * np.exp(-r * t)
        d1, d2 = _d1_d2(s, k, t, sigma, r, y)
        value = phi * (
            forward_s * special.ndtr(phi * d1) - pv_k * special.ndtr(phi * d2)
        )
        degenerate = (sigma * np.sqrt(t) == 0.0) | (s == 0.0) | (k == 0.0)
        return np.where(degenerate, np.maximum(phi * (forward_s - pv_k), 0.0), value)


def _bs_scalar(
    s: float, k: float, t: float, sigma: float, r: float, y: float, phi: float
) -> float:
    """Black-Scholes value of Python floats without domain checks."""
    forward_s = s * math.exp(-y * t)
    pv_k = k * math.exp(-r * t)
    vol = sigma * math.sqrt(t)
    if vol == 0.0 or s == 0.0 or k == 0.0:
        return max(phi * (forward_s - pv_k), 0.0)
    d1 = (math.log(s / k) + (r - y + 0.5 * sigma * sigma) * t) / vol
    d2 = d1 - vol
    return phi * (forward_s * _ncdf(phi * d1) - pv_k * _ncdf(phi * d2))


def _broadcast(*args: Any, mask: Any = None, safe: tuple[float, ...] = ()) -> list:
    """Broadcast inputs to writable float arrays; neutralise masked elements.

    Elements flagged by ``mask`` (invalid inputs that will be replaced by
    ``nan``) get the harmless values ``safe`` so that the computation emits
    no warnings and no nested domain errors.
    """
    arrays = [
        np.array(a, dtype=np.float64)
        for a in np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in args))
    ]
    if mask is not None:
        bad = np.broadcast_to(np.asarray(mask, dtype=bool), arrays[0].shape)
        if bad.any():
            for arr, value in zip(arrays, safe, strict=True):
                arr[bad] = value
    return arrays


# ---------------------------------------------------------------------------
# Compound options (Geske 1979)
# ---------------------------------------------------------------------------


def _critical_value(
    k1: float, k2: float, tau: float, sigma: float, r: float, y: float, phi: float
) -> float:
    """Asset value at which the inner option is worth ``k1`` at time T1.

    Returns 0 when the inner option is worth less than ``k1`` at every
    positive asset value and ``inf`` when it is worth more at every value
    (the formulas then reduce to their limits).
    """

    def gap(x: float) -> float:
        return _bs_scalar(x, k2, tau, sigma, r, y, phi) - k1

    if phi > 0.0:  # an inner call rises from 0 to infinity
        if k1 == 0.0:
            return 0.0
        # A call is worth at least x e^{-y tau} - k2 e^{-r tau}, so it is
        # worth at least k1 at this value of x.
        upper = (k1 + k2 * math.exp(-r * tau)) * math.exp(y * tau)
        if gap(upper) <= 0.0:
            return upper
        return float(optimize.brentq(gap, 0.0, upper, xtol=1e-14 * upper))
    # An inner put falls from k2 e^{-r tau} towards 0.
    if gap(0.0) <= 0.0:
        return 0.0
    if k1 == 0.0 and sigma * math.sqrt(tau) > 0.0:
        return math.inf
    lower, upper = 0.0, max(k2, 1.0)
    while gap(upper) > 0.0:
        lower, upper = upper, 2.0 * upper
        if not math.isfinite(upper):  # pragma: no cover - k1 below 1e-300
            return math.inf
    return float(optimize.brentq(gap, lower, upper, xtol=1e-14 * upper))


def _compound_scalar(
    s: float,
    k1: float,
    t1: float,
    k2: float,
    t2: float,
    sigma: float,
    r: float,
    y: float,
    phi_outer: float,
    phi_inner: float,
) -> float:
    """Geske value of one compound option (floats in, float out)."""
    inputs = (s, k1, t1, k2, t2, sigma, r, y)
    if not all(math.isfinite(v) for v in inputs):
        return math.nan
    if min(s, k1, t1, k2, sigma) < 0.0 or t2 < t1:
        return math.nan
    tau = t2 - t1
    vol1 = sigma * math.sqrt(t1)
    if vol1 == 0.0 or s == 0.0:
        # The asset value at T1 is known: S e^{(r - y) T1} (and 0 stays 0).
        forward = s * math.exp((r - y) * t1)
        inner = _bs_scalar(forward, k2, tau, sigma, r, y, phi_inner)
        return math.exp(-r * t1) * max(phi_outer * (inner - k1), 0.0)
    critical = _critical_value(k1, k2, tau, sigma, r, y, phi_inner)
    vol2 = sigma * math.sqrt(t2)
    drift = r - y + 0.5 * sigma * sigma
    if critical == 0.0:
        y1 = math.inf
    elif critical == math.inf:
        y1 = -math.inf
    else:
        y1 = (math.log(s / critical) + drift * t1) / vol1
    y2 = y1 - vol1
    z1 = math.inf if k2 == 0.0 else (math.log(s / k2) + drift * t2) / vol2
    z2 = z1 - vol2
    rho = math.sqrt(t1 / t2)
    forward_s = s * math.exp(-y * t2)
    pv_k2 = k2 * math.exp(-r * t2)
    pv_k1 = k1 * math.exp(-r * t1)
    m = _bvn_lower
    if phi_inner > 0.0:
        if phi_outer > 0.0:  # call on a call
            value = (
                forward_s * m(z1, y1, rho) - pv_k2 * m(z2, y2, rho) - pv_k1 * _ncdf(y2)
            )
        else:  # put on a call
            value = (
                pv_k2 * m(z2, -y2, -rho)
                - forward_s * m(z1, -y1, -rho)
                + pv_k1 * _ncdf(-y2)
            )
    elif phi_outer > 0.0:  # call on a put
        value = (
            pv_k2 * m(-z2, -y2, rho) - forward_s * m(-z1, -y1, rho) - pv_k1 * _ncdf(-y2)
        )
    else:  # put on a put
        value = (
            forward_s * m(-z1, y1, -rho) - pv_k2 * m(-z2, y2, -rho) + pv_k1 * _ncdf(y2)
        )
    return max(value, 0.0)


def compound_option(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    inner_strike: FloatLike,
    inner_maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    kind: str = "call",
    inner_kind: str = "call",
) -> Any:
    r"""Value of an option on an option (Geske's compound option model).

    A compound option gives the right to buy (``kind="call"``) or sell
    (``kind="put"``) another option, the *inner* option, for ``strike`` at
    ``maturity``. The inner option is a European call or put on the asset
    with strike ``inner_strike`` expiring at ``inner_maturity``. The book's
    example is a sequential expansion: investing in the first stage of a
    project buys the option to invest in the second, which is itself an
    option on the project; valuing such a chain as a simple option
    understates its value.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset, :math:`S`.
    strike : float, array_like or pandas object
        Price paid for the inner option if the compound option is exercised,
        :math:`K_1`.
    maturity : float, array_like or pandas object
        Expiration of the compound option in years, :math:`T_1`.
    inner_strike : float, array_like or pandas object
        Strike of the inner option on the asset, :math:`K_2`.
    inner_maturity : float, array_like or pandas object
        Expiration of the inner option in years, :math:`T_2 \ge T_1`.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the asset,
        :math:`\sigma`.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate, :math:`r`.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous yield paid by the asset, :math:`y` (for real options, the
        cost of delay).
    kind : {"call", "put"}, default "call"
        Right to buy or to sell the inner option.
    inner_kind : {"call", "put"}, default "call"
        Type of the inner option.

    Returns
    -------
    float, ndarray or pandas object
        Value of the compound option.

    See Also
    --------
    investval.options.black_scholes_call : Value of the inner option.

    Notes
    -----
    Let :math:`S^*` be the asset value at which the inner option, with
    :math:`T_2 - T_1` years to run, is worth :math:`K_1`, and

    .. math::

        y_1 = \frac{\ln(S/S^*) + (r - y + \sigma^2/2) T_1}{\sigma\sqrt{T_1}},
        \quad
        z_1 = \frac{\ln(S/K_2) + (r - y + \sigma^2/2) T_2}{\sigma\sqrt{T_2}},

    :math:`y_2 = y_1 - \sigma\sqrt{T_1}`, :math:`z_2 = z_1 - \sigma\sqrt{T_2}`
    and :math:`\rho = \sqrt{T_1 / T_2}`. A call on a call is worth

    .. math::

        S e^{-y T_2} M(z_1, y_1; \rho) - K_2 e^{-r T_2} M(z_2, y_2; \rho)
        - K_1 e^{-r T_1} N(y_2),

    where :math:`M` is the bivariate standard normal distribution function;
    the other three forms follow by symmetry (Haug, 2007). The forms satisfy
    the parity relation: call on X minus put on X equals the value of X
    minus :math:`K_1 e^{-r T_1}`. :math:`S^*` is found with Brent's method
    and :math:`M` with the algorithm of Drezner and Wesolowsky as refined by
    Genz (2004), accurate to about :math:`10^{-15}`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Extensions of option pricing: compound options", and ch. 29,
       "Sequential and compound options".
    .. [2] R. Geske, "The valuation of compound options", *Journal of
       Financial Economics* 7(1), 1979, 63-81.
    .. [3] E. G. Haug, *The Complete Guide to Option Pricing Formulas*, 2nd
       ed. (McGraw-Hill, 2007), ch. 4, "Options on options".
    .. [4] A. Genz, "Numerical computation of rectangular bivariate and
       trivariate normal and t probabilities", *Statistics and Computing*
       14, 2004, 251-260.

    Examples
    --------
    The right to buy, in six months and for 5, a one-year call struck at
    100 on an asset worth 100:

    >>> from investval.options import compound_option
    >>> round(compound_option(100.0, 5.0, 0.5, 100.0, 1.0, 0.25, 0.05), 4)
    8.3814

    Exercised with certainty (strike 0), it is worth the inner call itself:

    >>> from investval.options import black_scholes_call
    >>> round(compound_option(100.0, 0.0, 0.5, 100.0, 1.0, 0.25, 0.05), 4)
    12.3360
    >>> round(black_scholes_call(100.0, 100.0, 1.0, 0.25, 0.05), 4)
    12.3360
    """
    check_option(kind, "kind", _KINDS)
    check_option(inner_kind, "inner_kind", _KINDS)
    s, k1, t1, k2, t2, sigma, r, y = prepare(
        *_align_pandas(
            underlying,
            strike,
            maturity,
            inner_strike,
            inner_maturity,
            volatility,
            riskfree_rate,
            dividend_yield,
        )
    )
    mask = combine_masks(
        domain_check(s < 0.0, "underlying must be non-negative"),
        domain_check(k1 < 0.0, "strike must be non-negative"),
        domain_check(t1 < 0.0, "maturity must be non-negative"),
        domain_check(k2 < 0.0, "inner_strike must be non-negative"),
        domain_check(t2 < t1, "inner_maturity must not be shorter than maturity"),
        domain_check(sigma < 0.0, "volatility must be non-negative"),
    )
    phi_outer = 1.0 if kind == "call" else -1.0
    phi_inner = 1.0 if inner_kind == "call" else -1.0

    def _one(
        s_: float,
        k1_: float,
        t1_: float,
        k2_: float,
        t2_: float,
        sigma_: float,
        r_: float,
        y_: float,
    ) -> float:
        return _compound_scalar(
            s_, k1_, t1_, k2_, t2_, sigma_, r_, y_, phi_outer, phi_inner
        )

    value = apply_elementwise(_one, s, k1, t1, k2, t2, sigma, r, y)
    return finalize(apply_mask(value, mask))


# ---------------------------------------------------------------------------
# Exchange options (Margrabe 1978)
# ---------------------------------------------------------------------------


def exchange_option(
    underlying: FloatLike,
    strike_asset: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    strike_volatility: FloatLike,
    correlation: FloatLike,
    dividend_yield: FloatLike = 0.0,
    strike_yield: FloatLike = 0.0,
) -> Any:
    r"""Value of the option to exchange one risky asset for another (Margrabe).

    The holder receives the ``underlying`` asset A and gives up the
    ``strike_asset`` B at ``maturity`` if A is then worth more. This is the
    simplest rainbow option, one exposed to two sources of uncertainty. For
    real options it values the right to invest when the cost of the
    investment is uncertain too: A is the present value of the project's
    cash flows, B the cost of taking the project.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the asset received, :math:`S_A`.
    strike_asset : float, array_like or pandas object
        Current value of the asset given up, :math:`S_B`.
    maturity : float, array_like or pandas object
        Time to expiration in years, :math:`t`.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of A, :math:`\sigma_A`.
    strike_volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of B, :math:`\sigma_B`.
    correlation : float, array_like or pandas object
        Correlation between the log returns of A and B, :math:`\rho`.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous yield paid by A, :math:`y_A`.
    strike_yield : float, array_like or pandas object, default 0.0
        Continuous yield paid by B, :math:`y_B`.

    Returns
    -------
    float, ndarray or pandas object
        Value today of :math:`\max(S_A(t) - S_B(t), 0)` paid at maturity.

    See Also
    --------
    investval.options.black_scholes_call : The special case of a fixed
        strike.

    Notes
    -----
    .. math::

        V = S_A e^{-y_A t} N(d_1) - S_B e^{-y_B t} N(d_2), \quad
        d_1 = \frac{\ln(S_A/S_B) + (y_B - y_A + \sigma^2/2) t}{\sigma\sqrt{t}},
        \quad d_2 = d_1 - \sigma\sqrt{t},

    with :math:`\sigma^2 = \sigma_A^2 + \sigma_B^2 - 2\rho\sigma_A\sigma_B`,
    the variance of :math:`\ln(S_A/S_B)`. The risk-free rate drops out: the
    option is a call on A priced in units of B. With a riskless B
    (:math:`\sigma_B = 0`) yielding the risk-free rate the formula is
    Black-Scholes with strike :math:`S_B`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Extensions of option pricing: rainbow options", and ch. 28,
       "Multiple sources of uncertainty".
    .. [2] W. Margrabe, "The value of an option to exchange one asset for
       another", *Journal of Finance* 33(1), 1978, 177-186.

    Examples
    --------
    A project worth 100 whose cost, now 95, is uncertain too:

    >>> from investval.options import exchange_option
    >>> round(exchange_option(100.0, 95.0, 2.0, 0.30, 0.15, 0.4), 4)
    17.7463
    """
    sa, sb, t, va, vb, rho, ya, yb = prepare(
        *_align_pandas(
            underlying,
            strike_asset,
            maturity,
            volatility,
            strike_volatility,
            correlation,
            dividend_yield,
            strike_yield,
        )
    )
    mask = combine_masks(
        domain_check(sa < 0.0, "underlying must be non-negative"),
        domain_check(sb < 0.0, "strike_asset must be non-negative"),
        domain_check(t < 0.0, "maturity must be non-negative"),
        domain_check(va < 0.0, "volatility must be non-negative"),
        domain_check(vb < 0.0, "strike_volatility must be non-negative"),
        domain_check(
            (rho < -1.0) | (rho > 1.0), "correlation must be between -1 and 1"
        ),
    )
    a, b, tt, sig_a, sig_b, corr, yield_a, yield_b = _broadcast(
        sa, sb, t, va, vb, rho, ya, yb, mask=mask, safe=(1, 1, 1, 0, 0, 0, 0, 0)
    )
    variance = sig_a**2 + sig_b**2 - 2.0 * corr * sig_a * sig_b
    sigma = np.sqrt(np.maximum(variance, 0.0))
    value = _bs_core(a, b, tt, sigma, yield_b, yield_a, 1.0)
    value = wrap_like(value, sa, sb, t, va, vb, rho, ya, yb)
    return finalize(apply_mask(value, mask))


# ---------------------------------------------------------------------------
# Barrier options (Merton 1973; Reiner and Rubinstein 1991)
# ---------------------------------------------------------------------------


def _scaled(coefficient: Any, log_factor: Any, argument: Any) -> Any:
    """``coefficient * exp(log_factor) * N(argument)`` without overflow."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.exp(np.log(coefficient) + log_factor + special.log_ndtr(argument))


def _barrier_closed_form(s, k, h, t, sigma, r, y, rebate, phi, down, knock_in):
    """Reiner-Rubinstein formulas for a barrier not yet reached (arrays)."""
    eta = 1.0 if down else -1.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        vol = sigma * np.sqrt(t)
        mu = (r - y - 0.5 * sigma**2) / sigma**2
        lam = np.sqrt(mu**2 + 2.0 * r / sigma**2)
        log_hs = np.log(h / s)
        log_sk = np.log(s / k)
        x1 = log_sk / vol + (1.0 + mu) * vol
        x2 = -log_hs / vol + (1.0 + mu) * vol
        y1 = (2.0 * log_hs + log_sk) / vol + (1.0 + mu) * vol
        y2 = log_hs / vol + (1.0 + mu) * vol
        z = log_hs / vol + lam * vol
        forward_s = s * np.exp(-y * t)
        pv_k = k * np.exp(-r * t)
        ndtr = special.ndtr
        a_ = phi * forward_s * ndtr(phi * x1) - phi * pv_k * ndtr(phi * (x1 - vol))
        b_ = phi * forward_s * ndtr(phi * x2) - phi * pv_k * ndtr(phi * (x2 - vol))
        c_ = phi * _scaled(forward_s, 2.0 * (mu + 1.0) * log_hs, eta * y1) - (
            phi * _scaled(pv_k, 2.0 * mu * log_hs, eta * (y1 - vol))
        )
        d_ = phi * _scaled(forward_s, 2.0 * (mu + 1.0) * log_hs, eta * y2) - (
            phi * _scaled(pv_k, 2.0 * mu * log_hs, eta * (y2 - vol))
        )
        pv_rebate = rebate * np.exp(-r * t)
        e_ = pv_rebate * ndtr(eta * (x2 - vol)) - _scaled(
            pv_rebate, 2.0 * mu * log_hs, eta * (y2 - vol)
        )
        f_ = _scaled(rebate, (mu + lam) * log_hs, eta * z) + _scaled(
            rebate, (mu - lam) * log_hs, eta * (z - 2.0 * lam * vol)
        )
        f_ = np.where(rebate == 0.0, 0.0, f_)
    above = k >= h  # strike at or above the barrier
    call = phi > 0.0
    if knock_in:
        if down:
            pair = (
                (c_ + e_, a_ - b_ + d_ + e_) if call else (b_ - c_ + d_ + e_, a_ + e_)
            )
        else:
            pair = (
                (a_ + e_, b_ - c_ + d_ + e_) if call else (a_ - b_ + d_ + e_, c_ + e_)
            )
    elif down:
        pair = (a_ - c_ + f_, b_ - d_ + f_) if call else (a_ - b_ + c_ - d_ + f_, f_)
    else:
        pair = (f_, a_ - b_ + c_ - d_ + f_) if call else (b_ - d_ + f_, a_ - c_ + f_)
    return np.where(above, pair[0], pair[1])


def barrier_option(
    underlying: FloatLike,
    strike: FloatLike,
    barrier: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    kind: str = "call",
    barrier_type: str = "down-and-out",
    rebate: FloatLike = 0.0,
) -> Any:
    r"""Value of a European knock-out or knock-in option (continuous barrier).

    A knock-out option ceases to exist the first time the asset value
    reaches the ``barrier`` before maturity; a knock-in option comes into
    existence only then. "Down" barriers lie below the current value,
    "up" barriers above it. The book's examples are the down-and-out call
    (barrier below the strike) and the up-and-out put; many real options
    carry such limits, and ignoring them overstates their value.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset, :math:`S`.
    strike : float, array_like or pandas object
        Exercise price, :math:`K`.
    barrier : float, array_like or pandas object
        Barrier level, :math:`H > 0`. If the asset is already at or beyond
        it, the option is knocked out (worth ``rebate``) or knocked in
        (worth the plain option) today.
    maturity : float, array_like or pandas object
        Time to expiration in years, :math:`t`.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the asset,
        :math:`\sigma`.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate, :math:`r`.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous yield paid by the asset, :math:`y`.
    kind : {"call", "put"}, default "call"
        Type of the option.
    barrier_type : {"down-and-out", "down-and-in", "up-and-out", "up-and-in"}, default "down-and-out"
        Direction of the barrier and whether reaching it kills or activates
        the option.
    rebate : float, array_like or pandas object, default 0.0
        Cash paid instead of the option: at the moment of the knock-out for
        knock-out options, at maturity if the barrier was never reached for
        knock-in options.

    Returns
    -------
    float, ndarray or pandas object
        Value of the barrier option.

    See Also
    --------
    investval.options.black_scholes_call : The option without a barrier.

    Notes
    -----
    The asset follows the lognormal process of Black and Scholes and the
    barrier is monitored continuously. The value is a combination of six
    terms (Reiner and Rubinstein, 1991; Haug, 2007, ch. 4); for a
    down-and-out call with :math:`K \ge H`, for example,

    .. math::

        C_{do} = C - S e^{-yt} (H/S)^{2(\mu + 1)} N(y_1)
                 + K e^{-rt} (H/S)^{2\mu} N(y_1 - \sigma\sqrt{t}),

    where :math:`C` is the Black-Scholes call,
    :math:`\mu = (r - y - \sigma^2/2)/\sigma^2` and
    :math:`y_1 = \ln(H^2/(SK))/(\sigma\sqrt{t}) + (1 + \mu)\sigma\sqrt{t}`.
    Knock-in plus knock-out equals the plain option when the rebate is 0.
    With zero volatility the asset follows its forward path and the option
    is valued along it. Discretely monitored barriers (a daily close, say)
    are crossed less often than continuous ones.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Extensions of option pricing: capped and barrier options".
    .. [2] R. C. Merton, "Theory of rational option pricing", *Bell Journal
       of Economics and Management Science* 4(1), 1973, 141-183.
    .. [3] E. Reiner and M. Rubinstein, "Breaking down the barriers",
       *Risk* 4(8), 1991, 28-35.
    .. [4] E. G. Haug, *The Complete Guide to Option Pricing Formulas*, 2nd
       ed. (McGraw-Hill, 2007), ch. 4, "Standard barrier options".

    Examples
    --------
    A value from Haug's table of standard barrier options (2007, ch. 4): a
    six-month down-and-out call struck at 100 with a
    barrier at 95 and a rebate of 3 (S = 100, r = 8 %, y = 4 %, 25 %
    volatility):

    >>> from investval.options import barrier_option
    >>> round(barrier_option(100.0, 100.0, 95.0, 0.5, 0.25, 0.08, 0.04, rebate=3.0), 4)
    6.7924

    The knock-out feature makes the option cheaper than the plain call:

    >>> from investval.options import black_scholes_call
    >>> round(black_scholes_call(100.0, 100.0, 0.5, 0.25, 0.08, 0.04), 4)
    7.8494
    """
    check_option(kind, "kind", _KINDS)
    check_option(barrier_type, "barrier_type", _BARRIER_TYPES)
    s, k, h, t, sigma, r, y, rb = prepare(
        *_align_pandas(
            underlying,
            strike,
            barrier,
            maturity,
            volatility,
            riskfree_rate,
            dividend_yield,
            rebate,
        )
    )
    down = barrier_type.startswith("down")
    knock_in = barrier_type.endswith("in")
    masks = [
        domain_check(s < 0.0, "underlying must be non-negative"),
        domain_check(k < 0.0, "strike must be non-negative"),
        domain_check(h <= 0.0, "barrier must be positive"),
        domain_check(t < 0.0, "maturity must be non-negative"),
        domain_check(sigma < 0.0, "volatility must be non-negative"),
        domain_check(rb < 0.0, "rebate must be non-negative"),
    ]
    if not knock_in:
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = (r - y - 0.5 * sigma**2) / sigma**2
            negative = (rb > 0.0) & (sigma > 0.0) & (mu**2 + 2.0 * r / sigma**2 < 0.0)
        masks.append(
            domain_check(
                negative,
                "a rebate paid at the barrier needs mu**2 + 2 * riskfree_rate / "
                "volatility**2 >= 0 (riskfree_rate too negative)",
            )
        )
    mask = combine_masks(*masks)
    ss, kk, hh, tt, vol, rr, yy, reb = _broadcast(
        s, k, h, t, sigma, r, y, rb, mask=mask, safe=(1, 1, 0.5, 1, 0.2, 0, 0, 0)
    )
    phi = 1.0 if kind == "call" else -1.0
    closed = _barrier_closed_form(ss, kk, hh, tt, vol, rr, yy, reb, phi, down, knock_in)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Zero volatility (or a worthless asset): the asset follows its
        # forward path S e^{(r - y) t}, which crosses the barrier at most once.
        growth = rr - yy
        path_end = ss * np.exp(growth * tt)
        vanilla_end = np.exp(-rr * tt) * np.maximum(phi * (path_end - kk), 0.0)
        hit = path_end <= hh if down else path_end >= hh
        hit_time = np.log(hh / ss) / growth
        if knock_in:
            deterministic = np.where(hit, vanilla_end, reb * np.exp(-rr * tt))
        else:
            deterministic = np.where(hit, reb * np.exp(-rr * hit_time), vanilla_end)
        degenerate = (vol * np.sqrt(tt) == 0.0) | (ss == 0.0)
        breached = ss <= hh if down else ss >= hh
        at_barrier = _bs_core(ss, kk, tt, vol, rr, yy, phi) if knock_in else reb
        value = np.where(
            breached, at_barrier, np.where(degenerate, deterministic, closed)
        )
    value = wrap_like(value, s, k, h, t, sigma, r, y, rb)
    return finalize(apply_mask(value, mask))


# ---------------------------------------------------------------------------
# Jump-diffusion (Merton 1976)
# ---------------------------------------------------------------------------


def jump_diffusion_option(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    jump_intensity: FloatLike,
    mean_jump: FloatLike,
    jump_volatility: FloatLike = 0.0,
    kind: str = "call",
    n_terms: int = 100,
) -> Any:
    r"""Value of a European option when the asset price can jump (Merton).

    Merton (1976) superimposes jumps on the continuous price process of
    Black and Scholes: jumps arrive at random at the rate ``jump_intensity``
    (:math:`\lambda` per year) and change the price by ``mean_jump``
    (:math:`k`, as a fraction of the price) on average. The book names these
    two parameters and warns that they are hard to estimate for most firms,
    which limits the model's use in practice.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset, :math:`S`.
    strike : float, array_like or pandas object
        Exercise price, :math:`K`.
    maturity : float, array_like or pandas object
        Time to expiration in years, :math:`t`.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the continuous part of the log
        price, :math:`\sigma`.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate, :math:`r`.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous yield paid by the asset, :math:`y`.
    jump_intensity : float, array_like or pandas object
        Expected number of jumps per year, :math:`\lambda \ge 0`.
    mean_jump : float, array_like or pandas object
        Average jump as a fraction of the price, :math:`k > -1`
        (``-0.10`` for an average fall of 10 %).
    jump_volatility : float, array_like or pandas object, default 0.0
        Standard deviation of the log jump size, :math:`\delta`. The default
        0 gives jumps of a fixed size :math:`k`.
    kind : {"call", "put"}, default "call"
        Type of the option.
    n_terms : int, default 100
        Maximum number of terms of the Poisson series. The series stops as
        soon as the omitted probability mass is below 1e-15.

    Returns
    -------
    float, ndarray or pandas object
        Value of the option.

    Raises
    ------
    ConvergenceError
        If ``n_terms`` terms do not capture the Poisson distribution of the
        number of jumps (an expected number of jumps far above ``n_terms``).

    See Also
    --------
    investval.options.black_scholes_call : The model without jumps.

    Notes
    -----
    Conditional on :math:`n` jumps the log price is normal, so the value is
    a Poisson mixture of Black-Scholes values:

    .. math::

        V = \sum_{n=0}^{\infty} \frac{e^{-\lambda' t} (\lambda' t)^n}{n!}
            BS(S, K, t, \sigma_n, r_n, y), \quad \lambda' = \lambda (1 + k),

    with :math:`\sigma_n^2 = \sigma^2 + n\delta^2/t` and
    :math:`r_n = r - \lambda k + n \ln(1 + k)/t`. The drift is reduced by
    :math:`\lambda k` so that the expected return stays the risk-free rate;
    hence calls and puts still satisfy put-call parity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "Jump process option pricing models".
    .. [2] R. C. Merton, "Option pricing when underlying stock returns are
       discontinuous", *Journal of Financial Economics* 3(1-2), 1976,
       125-144.
    .. [3] J. C. Hull, *Options, Futures, and Other Derivatives*, 8th ed.
       (Pearson, 2012), "Merton's mixed jump-diffusion model".

    Examples
    --------
    One jump every two years on average, a 10 % fall with a 20 % standard
    deviation of the log jump:

    >>> from investval.options import jump_diffusion_option
    >>> round(
    ...     jump_diffusion_option(
    ...         100.0,
    ...         100.0,
    ...         1.0,
    ...         0.20,
    ...         0.05,
    ...         jump_intensity=0.5,
    ...         mean_jump=-0.10,
    ...         jump_volatility=0.20,
    ...     ),
    ...     4,
    ... )
    12.3168

    Without jumps the value is the Black-Scholes value:

    >>> round(
    ...     jump_diffusion_option(
    ...         100.0, 100.0, 1.0, 0.20, 0.05, jump_intensity=0.0, mean_jump=-0.10
    ...     ),
    ...     4,
    ... )
    10.4506
    """
    check_option(kind, "kind", _KINDS)
    if (
        isinstance(n_terms, bool)
        or not isinstance(n_terms, numbers.Integral)
        or n_terms < 1
    ):
        raise ValueError(f"n_terms must be a positive integer; got {n_terms!r}")
    s, k, t, sigma, r, y, lam, jump, delta = prepare(
        *_align_pandas(
            underlying,
            strike,
            maturity,
            volatility,
            riskfree_rate,
            dividend_yield,
            jump_intensity,
            mean_jump,
            jump_volatility,
        )
    )
    mask = combine_masks(
        domain_check(s < 0.0, "underlying must be non-negative"),
        domain_check(k < 0.0, "strike must be non-negative"),
        domain_check(t < 0.0, "maturity must be non-negative"),
        domain_check(sigma < 0.0, "volatility must be non-negative"),
        domain_check(lam < 0.0, "jump_intensity must be non-negative"),
        domain_check(jump <= -1.0, "mean_jump must be greater than -1 (-100 %)"),
        domain_check(delta < 0.0, "jump_volatility must be non-negative"),
    )
    ss, kk, tt, vol, rr, yy, ll, jj, dd = _broadcast(
        s,
        k,
        t,
        sigma,
        r,
        y,
        lam,
        jump,
        delta,
        mask=mask,
        safe=(1, 1, 1, 0.2, 0, 0, 0, 0, 0),
    )
    phi = 1.0 if kind == "call" else -1.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mean_jumps = ll * (1.0 + jj) * tt  # Poisson mean of the call weights
        # Puts are bounded by K e^{-r_n t}, whose weights follow Poisson(lambda t).
        largest = np.maximum(mean_jumps, ll * tt)
        finite = largest[np.isfinite(largest)]
        mu_max = float(finite.max()) if finite.size else 0.0
        needed = int(stats.poisson.isf(_POISSON_TAIL, mu_max)) + 1 if mu_max else 1
        if needed > n_terms:
            raise ConvergenceError(
                f"the jump-diffusion series needs {needed} terms for an expected "
                f"number of jumps of {mu_max:g}; increase n_terms"
            )
        log_one_plus_jump = np.log1p(jj)
        value = np.zeros(ss.shape)
        for n in range(needed):
            weight = np.exp(
                -mean_jumps + special.xlogy(n, mean_jumps) - special.gammaln(n + 1.0)
            )
            sigma_n = np.sqrt(vol**2 + n * dd**2 / tt)
            r_n = rr - ll * jj + n * log_one_plus_jump / tt
            value = value + weight * _bs_core(ss, kk, tt, sigma_n, r_n, yy, phi)
        intrinsic = np.maximum(phi * (ss - kk), 0.0)
        value = np.where(tt == 0.0, intrinsic, value)
    value = wrap_like(value, s, k, t, sigma, r, y, lam, jump, delta)
    return finalize(apply_mask(value, mask))
