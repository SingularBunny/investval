r"""Equity in distressed firms as a call option on the firm (book chapter 30).

The equity investors of a firm with limited liability can liquidate the
firm, pay off the debt and keep what is left; if the firm is worth less than
its debt they walk away and lose no more than their investment. At the
maturity of the debt the payoff to equity is therefore

.. math::

    \max(V - D, 0),

the payoff of a call option on the firm (value :math:`V`) with the face
value of the debt (:math:`D`) as the strike. For firms with large debts and
negative earnings this option view can give equity a value even when the
discounted cash flow value of equity is nil, and it splits the value of the
firm into equity and debt, which yields the risk-neutral probability of
default and the interest rate the debt should carry.

The module also provides the inputs the book recommends: the standard
deviation of firm value from the volatilities of the firm's stock and bonds
(or of two merging firms) and the face-value-weighted duration that turns
several debt issues into one zero-coupon equivalent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize, special

from .._results import Result
from .._typing import FloatLike
from .._validation import (
    apply_elementwise,
    apply_mask,
    as_1d,
    combine_masks,
    domain_check,
    finalize,
    prepare,
    wrap_like,
)
from ..exceptions import ConvergenceError
from ._pricing import _align_pandas

__all__ = [
    "EquityAsCallResult",
    "debt_duration",
    "equity_as_call",
    "firm_value_volatility",
    "implied_firm_volatility",
    "merged_firm_volatility",
]

# An equity value within this fraction of the firm value of the zero-volatility
# value of the call is treated as that value (implied volatility zero).
_TOLERANCE = 1e-12
# Upper end of the search for an implied volatility; the call is worth the
# whole (dividend-discounted) firm long before this.
_MAX_VOLATILITY = 1e6


@dataclass(frozen=True, repr=False)
class EquityAsCallResult(Result):
    r"""Equity valued as a call option on the firm, and what it implies.

    Each field is a float for scalar inputs and an array or pandas object
    (with the labels of the inputs) for vectorised inputs.

    Attributes
    ----------
    value : float, ndarray or pandas object
        Value of equity, the Black-Scholes value of a call on the firm with
        the face value of the debt as strike.
    debt_value : float, ndarray or pandas object
        Value of debt, ``firm_value - value``.
    firm_value : float, ndarray or pandas object
        Value of the firm's assets used as the underlying, :math:`V`.
    debt_face_value : float, ndarray or pandas object
        Face value of the debt used as the strike, :math:`D`.
    maturity : float, ndarray or pandas object
        Maturity of the (zero-coupon equivalent) debt in years, :math:`t`.
    volatility : float, ndarray or pandas object
        Standard deviation of the log firm value, :math:`\sigma`.
    riskfree_rate : float, ndarray or pandas object
        Risk-free rate for the maturity of the debt, :math:`r`.
    dividend_yield : float, ndarray or pandas object
        Annual payout from the firm (interest payments) as a fraction of
        firm value, :math:`y`.
    d1, d2 : float, ndarray or pandas object
        The Black-Scholes :math:`d_1` and :math:`d_2`.
    n_d1, n_d2 : float, ndarray or pandas object
        :math:`N(d_1)` and :math:`N(d_2)`; :math:`N(d_2)` is the
        risk-neutral probability that the firm is worth more than the face
        value of the debt at maturity.
    probability_of_default : float, ndarray or pandas object
        Risk-neutral probability of default, :math:`1 - N(d_2)`.
    interest_rate : float, ndarray or pandas object
        Annual yield implied for the debt, read as a zero-coupon bond:
        :math:`(D / \text{debt value})^{1/t} - 1`.
    default_spread : float, ndarray or pandas object
        ``interest_rate - riskfree_rate``.
    """

    value: Any
    debt_value: Any
    firm_value: Any
    debt_face_value: Any
    maturity: Any
    volatility: Any
    riskfree_rate: Any
    dividend_yield: Any
    d1: Any
    d2: Any
    n_d1: Any
    n_d2: Any
    probability_of_default: Any
    interest_rate: Any
    default_spread: Any


def equity_as_call(
    firm_value: FloatLike,
    debt_face_value: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
) -> EquityAsCallResult:
    r"""Value equity as a call option on the firm (Black-Scholes).

    The firm's assets are the underlying asset, the face value of the debt
    is the strike and the maturity of the debt is the life of the option.
    The value of debt is what is left of the firm; reading it as the price
    of a zero-coupon bond gives the interest rate the debt should carry and
    its default spread, and :math:`1 - N(d_2)` is the risk-neutral
    probability that the firm will be worth less than its debt.

    Parameters
    ----------
    firm_value : float, array_like or pandas object
        Value of the firm's assets, :math:`V`. The book prefers the value of
        the existing assets in liquidation (no growth potential): the market
        value of debt plus equity, a discounted cash flow value of the assets
        in place, or a revenue multiple of healthy peers.
    debt_face_value : float, array_like or pandas object
        Face value of all debt, :math:`D`: the principal, the principal plus
        the expected interest and coupon payments, or the principal alone
        with the interest passed as ``dividend_yield``.
    maturity : float, array_like or pandas object
        Life of the option in years: the maturity of zero-coupon debt or the
        face-value-weighted duration of several issues (see
        :func:`debt_duration`).
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the firm, for
        example from :func:`firm_value_volatility` or an industry average.
    riskfree_rate : float, array_like or pandas object
        Risk-free rate for the maturity of the debt. The book uses the
        Treasury bond rate directly.
    dividend_yield : float, array_like or pandas object, default 0.0
        Annual payments out of the firm as a fraction of firm value; with
        the third approach to the face value, the interest payments.

    Returns
    -------
    EquityAsCallResult
        Value of equity and debt, :math:`d_1, d_2, N(d_1), N(d_2)`, the
        risk-neutral probability of default, the implied interest rate on
        the debt and its default spread, plus the inputs.

    See Also
    --------
    firm_value_volatility : Standard deviation of firm value from equity and
        bond volatilities.
    debt_duration : Maturity of several debt issues as one zero-coupon bond.
    implied_firm_volatility : The inverse problem.
    investval.options.black_scholes_call : The option model used.

    Notes
    -----
    .. math::

        E = V e^{-yt} N(d_1) - D e^{-rt} N(d_2), \qquad
        d_1 = \frac{\ln(V/D) + (r - y + \sigma^2/2) t}{\sigma \sqrt{t}},
        \qquad d_2 = d_1 - \sigma\sqrt{t},

    debt :math:`= V - E`, probability of default :math:`= 1 - N(d_2)`,
    interest rate :math:`= (D/(V - E))^{1/t} - 1` and default spread
    :math:`=` interest rate :math:`- r`, as in the book's illustration 30.1.
    The interest rate is an annually compounded yield while the
    Black-Scholes rate is continuous, so with zero volatility the spread is
    :math:`e^{r} - 1 - r` rather than zero; it is small for usual rates.
    With a positive ``dividend_yield`` the debt is no longer a zero-coupon
    bond and the implied interest rate loses its meaning.

    The option view requires limited liability: owners of private firms who
    are personally liable for the debt do not hold a call. For most healthy
    firms the going-concern value exceeds the value of this liquidation
    option.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 30, "Payoff on equity as an option", "Probability of default and
       default spreads" and "Estimating the value of equity as an option".

    Examples
    --------
    Book illustration 30.1: a firm worth $100 million with a 40 % standard
    deviation and ten-year zero-coupon debt with a face value of $80
    million; the ten-year Treasury rate is 10 %:

    >>> from investval.options import equity_as_call
    >>> res = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
    >>> round(res.value, 2), round(res.debt_value, 2)
    (75.94, 24.06)
    >>> round(res.interest_rate, 4), round(res.default_spread, 4)
    (0.1277, 0.0277)
    >>> round(res.probability_of_default, 3)
    0.369

    Equity keeps a value when the firm is worth less than its debt
    (illustration 30.2; the book prints $30.44 after rounding
    :math:`N(d_1)`):

    >>> round(equity_as_call(50.0, 80.0, 10.0, 0.40, 0.10).value, 2)
    30.45
    """
    v, k, t, sigma, r, y = prepare(
        *_align_pandas(
            firm_value,
            debt_face_value,
            maturity,
            volatility,
            riskfree_rate,
            dividend_yield,
        ),
        names=(
            "firm_value",
            "debt_face_value",
            "maturity",
            "volatility",
            "riskfree_rate",
            "dividend_yield",
        ),
    )
    mask = combine_masks(
        domain_check(v <= 0.0, "firm_value must be positive"),
        domain_check(k <= 0.0, "debt_face_value must be positive"),
        domain_check(t <= 0.0, "maturity must be positive"),
        domain_check(sigma < 0.0, "volatility must be non-negative"),
    )
    va, ka, ta, sa, ra, ya = (
        np.asarray(x, dtype=np.float64) for x in (v, k, t, sigma, r, y)
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        discounted_firm = va * np.exp(-ya * ta)
        discounted_face = ka * np.exp(-ra * ta)
        vol_sqrt_t = sa * np.sqrt(ta)
        d1 = (np.log(va / ka) + (ra - ya + 0.5 * sa**2) * ta) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        # Zero volatility (or no time left): the firm surely ends above or
        # below the face value; N(d1) = N(d2) = 1 or 0.
        degenerate = vol_sqrt_t == 0.0
        certain = np.where(discounted_firm > discounted_face, np.inf, -np.inf)
        d1 = np.where(degenerate, certain, d1)
        d2 = np.where(degenerate, certain, d2)
        n_d1 = special.ndtr(d1)
        n_d2 = special.ndtr(d2)
        equity = discounted_firm * n_d1 - discounted_face * n_d2
        debt = va - equity
        interest_rate = (ka / debt) ** (1.0 / ta) - 1.0
        default_spread = interest_rate - ra
        probability_of_default = 1.0 - n_d2

    inputs = (v, k, t, sigma, r, y)

    def _out(x: Any) -> Any:
        return finalize(apply_mask(wrap_like(x, *inputs), mask))

    return EquityAsCallResult(
        value=_out(equity),
        debt_value=_out(debt),
        firm_value=finalize(v),
        debt_face_value=finalize(k),
        maturity=finalize(t),
        volatility=finalize(sigma),
        riskfree_rate=finalize(r),
        dividend_yield=finalize(y),
        d1=_out(d1),
        d2=_out(d2),
        n_d1=_out(n_d1),
        n_d2=_out(n_d2),
        probability_of_default=_out(probability_of_default),
        interest_rate=_out(interest_rate),
        default_spread=_out(default_spread),
    )


def _correlation_mask(rho: Any) -> Any:
    return domain_check(
        (rho < -1.0) | (rho > 1.0), "correlation must lie between -1 and 1"
    )


def _two_asset_volatility(
    weight_a: Any, weight_b: Any, volatility_a: Any, volatility_b: Any, rho: Any
) -> Any:
    """Standard deviation of a two-asset portfolio (labels preserved)."""
    with np.errstate(invalid="ignore", over="ignore"):
        variance = (
            weight_a**2 * volatility_a**2
            + weight_b**2 * volatility_b**2
            + 2.0 * weight_a * weight_b * rho * volatility_a * volatility_b
        )
        # Rounding can push a perfectly hedged variance a hair below zero.
        return np.sqrt(np.maximum(variance, 0.0))


def firm_value_volatility(
    equity_volatility: FloatLike,
    debt_volatility: FloatLike,
    correlation: FloatLike,
    debt_to_capital: FloatLike,
) -> Any:
    r"""Standard deviation of firm value from equity and bond volatilities.

    The firm is a portfolio of its equity and its debt, so the variance of
    firm value follows from the two-asset portfolio formula with market
    value weights.

    Parameters
    ----------
    equity_volatility : float, array_like or pandas object
        Annualised standard deviation of the log stock price,
        :math:`\sigma_e`.
    debt_volatility : float, array_like or pandas object
        Annualised standard deviation of the log bond price,
        :math:`\sigma_d`; for untraded debt, that of bonds with a similar
        rating.
    correlation : float, array_like or pandas object
        Correlation between stock and bond prices, :math:`\rho_{ed}`, in
        :math:`[-1, 1]`.
    debt_to_capital : float, array_like or pandas object
        Market value of debt over market value of debt plus equity,
        :math:`w_d`; the equity weight is :math:`w_e = 1 - w_d`.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\sigma_{firm} = \sqrt{w_e^2 \sigma_e^2 + w_d^2 \sigma_d^2 +
        2 w_e w_d \rho_{ed} \sigma_e \sigma_d}`. Square it for the variance
        the book prints.

    See Also
    --------
    merged_firm_volatility : The same formula for two merging firms.
    equity_as_call : Uses this volatility.

    Notes
    -----
    The book warns that the volatilities of stocks and bonds rise as a firm
    slides into distress, which can distort this estimate; the average
    standard deviation of firm value of other firms in the same business is
    often the more reliable choice.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 30, "Variance in firm value".

    Examples
    --------
    Eurotunnel (book illustration 30.5): stock 41 %, bonds 17 %,
    correlation 0.5, debt 85 % of capital; the variance is 0.0335:

    >>> from investval.options import firm_value_volatility
    >>> sigma = firm_value_volatility(0.41, 0.17, 0.5, 0.85)
    >>> round(sigma**2, 4)
    0.0335
    """
    se, sd, rho, wd = prepare(
        equity_volatility,
        debt_volatility,
        correlation,
        debt_to_capital,
        names=(
            "equity_volatility",
            "debt_volatility",
            "correlation",
            "debt_to_capital",
        ),
    )
    mask = combine_masks(
        domain_check(se < 0.0, "equity_volatility must be non-negative"),
        domain_check(sd < 0.0, "debt_volatility must be non-negative"),
        _correlation_mask(rho),
        domain_check(
            (wd < 0.0) | (wd > 1.0), "debt_to_capital must lie between 0 and 1"
        ),
    )
    result = _two_asset_volatility(1.0 - wd, wd, se, sd, rho)
    return finalize(apply_mask(result, mask))


def merged_firm_volatility(
    value_a: FloatLike,
    value_b: FloatLike,
    volatility_a: FloatLike,
    volatility_b: FloatLike,
    correlation: FloatLike,
) -> Any:
    r"""Standard deviation of the value of two firms combined in a merger.

    The merged firm is a portfolio of the two firms weighted by their
    values. When the firms' cash flows are imperfectly correlated the merged
    firm is less volatile than its parts, which lowers the option value of
    its equity and moves wealth to the bondholders.

    Parameters
    ----------
    value_a, value_b : float, array_like or pandas object
        Values of the two firms; their shares of the combined value are the
        weights :math:`w_1, w_2`.
    volatility_a, volatility_b : float, array_like or pandas object
        Annualised standard deviations of the two firm values,
        :math:`\sigma_1, \sigma_2`.
    correlation : float, array_like or pandas object
        Correlation between the two firms' values (cash flows),
        :math:`\rho_{12}`, in :math:`[-1, 1]`.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\sqrt{w_1^2 \sigma_1^2 + w_2^2 \sigma_2^2 +
        2 w_1 w_2 \rho_{12} \sigma_1 \sigma_2}`.

    See Also
    --------
    firm_value_volatility : The same formula for equity and debt.
    equity_as_call : Value equity before and after the merger.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 30, "Conglomerate mergers".

    Examples
    --------
    Lube & Auto ($100 million, 40 %) and Gianni Cosmetics ($150 million,
    50 %), correlation 0.4 (book, ch. 30): the merged variance is 0.154:

    >>> from investval.options import merged_firm_volatility
    >>> round(merged_firm_volatility(100.0, 150.0, 0.40, 0.50, 0.4) ** 2, 3)
    0.154
    """
    va, vb, sa, sb, rho = prepare(
        value_a,
        value_b,
        volatility_a,
        volatility_b,
        correlation,
        names=("value_a", "value_b", "volatility_a", "volatility_b", "correlation"),
    )
    mask = combine_masks(
        domain_check(va < 0.0, "value_a must be non-negative"),
        domain_check(vb < 0.0, "value_b must be non-negative"),
        domain_check(va + vb <= 0.0, "value_a + value_b must be positive"),
        domain_check(sa < 0.0, "volatility_a must be non-negative"),
        domain_check(sb < 0.0, "volatility_b must be non-negative"),
        _correlation_mask(rho),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        total = va + vb
        result = _two_asset_volatility(va / total, vb / total, sa, sb, rho)
    return finalize(apply_mask(result, mask))


def debt_duration(face_values: Any, durations: Any) -> float:
    r"""Face-value-weighted average duration of several debt issues.

    The option pricing model has a single expiration date, so a firm with
    several bonds and loans, most of them with coupons, is given one
    equivalent zero-coupon bond whose maturity is the average duration of
    the issues weighted by their face values.

    Parameters
    ----------
    face_values : array_like or pandas.Series of shape (n,)
        Face value of each issue (the book's Eurotunnel example includes
        accrued coupons).
    durations : array_like or pandas.Series of shape (n,)
        Duration of each issue in years.

    Returns
    -------
    float
        :math:`\sum_i F_i \, \text{dur}_i / \sum_i F_i`.

    Raises
    ------
    ValueError
        If the inputs are not one-dimensional or differ in length.

    See Also
    --------
    equity_as_call : Uses the duration as the maturity of the option.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 30, "Maturity of the debt".

    Examples
    --------
    Eurotunnel's debt at the end of 1997 (book illustration 30.5):

    >>> from investval.options import debt_duration
    >>> round(debt_duration([935, 2435, 3555, 1940], [0.5, 6.7, 12.6, 18.2]), 2)
    10.93
    """
    face_values, durations = _align_pandas(face_values, durations)
    face, _ = as_1d(face_values, "face_values")
    dur, _ = as_1d(durations, "durations")
    if face.shape != dur.shape:
        raise ValueError(
            "face_values and durations must have the same length; "
            f"got {face.size} and {dur.size}"
        )
    mask = combine_masks(
        domain_check(np.any(face < 0.0), "face_values must be non-negative"),
        domain_check(face.sum() <= 0.0, "face_values must have a positive sum"),
        domain_check(np.any(dur < 0.0), "durations must be non-negative"),
    )
    if mask is not None:
        return float("nan")
    return float(np.dot(face, dur) / face.sum())


def _call_value(
    v: float, k: float, t: float, sigma: float, r: float, y: float
) -> float:
    """Black-Scholes call on scalars (no checks), for the root finder."""
    discounted_firm = v * math.exp(-y * t)
    discounted_face = k * math.exp(-r * t)
    if sigma <= 0.0:
        return max(discounted_firm - discounted_face, 0.0)
    vol_sqrt_t = sigma * math.sqrt(t)
    d1 = (math.log(v / k) + (r - y + 0.5 * sigma * sigma) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return float(
        discounted_firm * special.ndtr(d1) - discounted_face * special.ndtr(d2)
    )


def implied_firm_volatility(
    equity_value: FloatLike,
    firm_value: FloatLike,
    debt_face_value: FloatLike,
    maturity: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
) -> Any:
    r"""Standard deviation of firm value implied by the value of equity.

    Solves :func:`equity_as_call` for the volatility at which the call on
    the firm equals the market value of equity, given the value of the
    firm, much as an implied volatility is read from an option price.

    Parameters
    ----------
    equity_value : float, array_like or pandas object
        Market value of equity (share price times shares outstanding).
    firm_value : float, array_like or pandas object
        Value of the firm's assets, :math:`V`.
    debt_face_value : float, array_like or pandas object
        Face value of the debt, :math:`D`.
    maturity : float, array_like or pandas object
        Maturity (duration) of the debt in years.
    riskfree_rate : float, array_like or pandas object
        Risk-free rate for the maturity of the debt.
    dividend_yield : float, array_like or pandas object, default 0.0
        Annual payments out of the firm as a fraction of firm value.

    Returns
    -------
    float, ndarray or pandas object
        The implied standard deviation of the log firm value. An equity
        value equal to the zero-volatility value of the call gives 0.

    Raises
    ------
    ConvergenceError
        If no volatility below :math:`10^6` reproduces the equity value
        (cannot happen for valid inputs).

    See Also
    --------
    equity_as_call : The forward problem.

    Notes
    -----
    A solution exists when the equity value lies between the value of the
    call at zero volatility, :math:`\max(V e^{-yt} - D e^{-rt}, 0)`, and
    its limit for infinite volatility, :math:`V e^{-yt}`; other values fall
    under the ``invalid`` policy (:func:`investval.set_config`).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 30, "Variance in firm value" and end-of-chapter problem 3.

    Examples
    --------
    The equity of book illustration 30.1 ($75.94 million) implies the 40 %
    standard deviation of firm value:

    >>> from investval.options import implied_firm_volatility
    >>> round(implied_firm_volatility(75.94, 100.0, 80.0, 10.0, 0.10), 3)
    0.4
    """
    e, v, k, t, r, y = prepare(
        *_align_pandas(
            equity_value,
            firm_value,
            debt_face_value,
            maturity,
            riskfree_rate,
            dividend_yield,
        ),
        names=(
            "equity_value",
            "firm_value",
            "debt_face_value",
            "maturity",
            "riskfree_rate",
            "dividend_yield",
        ),
    )
    bad_firm = v <= 0.0
    bad_face = k <= 0.0
    bad_maturity = t <= 0.0
    mask = combine_masks(
        domain_check(bad_firm, "firm_value must be positive"),
        domain_check(bad_face, "debt_face_value must be positive"),
        domain_check(bad_maturity, "maturity must be positive"),
    )
    with np.errstate(invalid="ignore", over="ignore"):
        upper = v * np.exp(-y * t)
        lower = np.maximum(upper - k * np.exp(-r * t), 0.0)
        tolerance = _TOLERANCE * abs(v)
        outside = ((e < lower - tolerance) | (e >= upper)) & ~(
            bad_firm | bad_face | bad_maturity
        )
    mask = combine_masks(
        mask,
        domain_check(
            outside,
            "equity_value must lie between the zero-volatility value of the "
            "call, max(V e^(-yt) - D e^(-rt), 0), and V e^(-yt)",
        ),
    )

    def _solve(e: float, v: float, k: float, t: float, r: float, y: float) -> float:
        if not all(map(math.isfinite, (e, v, k, t, r, y))):
            return math.nan
        if v <= 0.0 or k <= 0.0 or t <= 0.0:
            return math.nan
        upper = v * math.exp(-y * t)
        lower = _call_value(v, k, t, 0.0, r, y)
        tolerance = _TOLERANCE * v
        if e < lower - tolerance or e >= upper:
            return math.nan
        if e <= lower + tolerance:
            return 0.0
        high = 1.0
        while _call_value(v, k, t, high, r, y) < e:
            high *= 2.0
            if high > _MAX_VOLATILITY:  # pragma: no cover - e < upper prevents it
                raise ConvergenceError("could not bracket the implied volatility")
        return float(
            optimize.brentq(
                lambda s: _call_value(v, k, t, s, r, y) - e,
                0.0,
                high,
                xtol=1e-14,
                maxiter=500,
            )
        )

    result = apply_elementwise(_solve, e, v, k, t, r, y)
    return finalize(apply_mask(result, mask))
