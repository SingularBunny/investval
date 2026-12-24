r"""Risk: return distributions, diversification, market risk and default risk (ch. 4).

Chapter 4 of the book measures two kinds of risk. *Equity risk* is the
spread of actual returns around the expected return; a well-diversified
investor is exposed only to the part of it that diversification cannot
remove, the *market risk*, and the models of risk and return measure that
part with one beta (the CAPM) or several factor betas (the arbitrage
pricing model and multi-factor models), or replace betas by firm
characteristics that explained past returns (proxy models). *Default risk*
is the chance that promised cash flows are not paid; rating agencies
measure it with financial ratios.

Return distributions
    :func:`holding_period_returns`, :func:`return_moments`,
    :func:`exceedance_probability_normal`,
    :func:`exceedance_probability_power_law`.
Diversification and portfolios
    :func:`covariance_matrix`, :func:`two_asset_portfolio_variance`,
    :func:`portfolio_variance`, :func:`portfolio_expected_return`,
    :func:`equally_weighted_portfolio_variance`.
Market risk
    :func:`beta_from_covariance`, :func:`portfolio_beta`,
    :func:`risk_decomposition`.
Expected returns
    :func:`factor_model_expected_return` (APM, multi-factor and composite
    models), :func:`composite_cost_of_equity`,
    :func:`fama_french_expected_return` and the estimator
    :class:`FactorRegression`. The CAPM itself is
    :func:`investval.cost_of_capital.capm_cost_of_equity`.
Default risk
    :func:`sp_ratio_medians`, :func:`credit_ratios`,
    :func:`is_investment_grade`. Default spreads and the cost of debt are in
    :mod:`investval.rates` (ch. 7) and :mod:`investval.cost_of_capital`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import special

from ._results import Result
from ._typing import FloatLike
from ._validation import (
    apply_mask,
    combine_masks,
    domain_check,
    finalize,
    is_pandas,
    prepare,
)
from .base import BaseEstimator, RegressorMixin, check_is_fitted
from .cost_of_capital import capm_cost_of_equity

__all__ = [
    "CreditRatiosResult",
    "FactorRegression",
    "ReturnMomentsResult",
    "RiskDecompositionResult",
    "beta_from_covariance",
    "composite_cost_of_equity",
    "covariance_matrix",
    "credit_ratios",
    "equally_weighted_portfolio_variance",
    "exceedance_probability_normal",
    "exceedance_probability_power_law",
    "factor_model_expected_return",
    "fama_french_expected_return",
    "holding_period_returns",
    "is_investment_grade",
    "portfolio_beta",
    "portfolio_expected_return",
    "portfolio_variance",
    "return_moments",
    "risk_decomposition",
    "sp_ratio_medians",
    "two_asset_portfolio_variance",
]

_BOOK = "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012)"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _as_float_array(x: Any, name: str) -> np.ndarray:
    try:
        return np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{name} must be numbers, an array of numbers or a pandas object"
        ) from exc


def _last_axis_labels(x: Any) -> pd.Index | None:
    if isinstance(x, pd.Series):
        return x.index
    if isinstance(x, pd.DataFrame):
        return x.columns
    return None


def _align_labels(
    left_labels: pd.Index | None,
    right: Any,
    right_labels: pd.Index | None,
    left_name: str,
    right_name: str,
    *,
    axis: str = "index",
) -> Any:
    """Reorder ``right`` along ``axis`` to ``left_labels`` (same label sets)."""
    if left_labels is None or right_labels is None or left_labels.equals(right_labels):
        return right
    if (
        left_labels.has_duplicates
        or right_labels.has_duplicates
        or set(left_labels) != set(right_labels)
    ):
        raise ValueError(
            f"{left_name} and {right_name} must have the same labels; got "
            f"{list(left_labels)} and {list(right_labels)}"
        )
    if isinstance(right, pd.Series):
        return right.reindex(left_labels)
    if axis == "columns":
        return right.reindex(columns=left_labels)
    return right.reindex(index=left_labels)


def _contract(left: Any, right: Any, left_name: str, right_name: str) -> Any:
    """Sum the last axis of ``left`` against the first axis of ``right``.

    Pandas labels are aligned when both sides carry them; the result keeps
    the row labels of a DataFrame ``left`` and the column labels of a
    DataFrame ``right``.
    """
    right_labels = right.index if is_pandas(right) else None
    right = _align_labels(
        _last_axis_labels(left), right, right_labels, left_name, right_name
    )
    a = _as_float_array(left, left_name)
    b = _as_float_array(right, right_name)
    if a.ndim not in (1, 2):
        raise ValueError(f"{left_name} must be one- or two-dimensional")
    if b.ndim not in (1, 2):
        raise ValueError(f"{right_name} must be one- or two-dimensional")
    if a.shape[-1] != b.shape[0]:
        raise ValueError(
            f"{left_name} has {a.shape[-1]} elements per row but {right_name} "
            f"has {b.shape[0]}"
        )
    out = a @ b
    rows = left.index if isinstance(left, pd.DataFrame) else None
    cols = right.columns if isinstance(right, pd.DataFrame) else None
    if out.ndim == 0:
        return float(out)
    if out.ndim == 1:
        labels = rows if rows is not None else cols
        return pd.Series(out, index=labels) if labels is not None else out
    if rows is not None or cols is not None:
        return pd.DataFrame(out, index=rows, columns=cols)
    return out


def _check_square_symmetric(matrix: np.ndarray, name: str) -> None:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square matrix; got shape {matrix.shape}")
    if not np.allclose(matrix, matrix.T, equal_nan=True):
        raise ValueError(f"{name} must be symmetric")


# ---------------------------------------------------------------------------
# Return distributions
# ---------------------------------------------------------------------------


def holding_period_returns(prices: Any, dividends: Any = None) -> Any:
    r"""Returns earned by holding an asset from one period to the next.

    The book measures risk by the distribution of returns, which in practice
    is estimated from past returns (ch. 4, "Defining risk"). The return of
    period *t* includes the price change and the dividends received.

    Parameters
    ----------
    prices : array_like, pandas.Series or pandas.DataFrame
        Prices at the end of each period, periods along the first axis
        (columns of a 2-D input are separate assets). At least two periods.
    dividends : array_like, pandas.Series or pandas.DataFrame, optional
        Dividends (and other cash distributions) paid during each period,
        with the shape of ``prices``; the first row is ignored. Two pandas
        objects are aligned on their labels. ``None`` means no dividends.

    Returns
    -------
    ndarray, pandas.Series or pandas.DataFrame
        One return per period after the first, as decimals:
        :math:`R_t = (P_t + D_t - P_{t-1}) / P_{t-1}`. A pandas input keeps
        its labels from the second period on.

    Raises
    ------
    ValueError
        If there are fewer than two periods, the shapes differ, or (under
        the default policy) a price used as a base is not positive.

    See Also
    --------
    return_moments : Average, variance and higher moments of the returns.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Equity risk and expected return: defining risk" and review
       questions 1-2.

    Examples
    --------
    Unicom (review question 2 of ch. 4) went from $36.10 to $33.60 in 1990
    and paid a $3.00 dividend:

    >>> from investval import risk
    >>> risk.holding_period_returns([36.10, 33.60, 37.80], [3.00, 3.00, 3.00])
    array([0.01385042, 0.21428571])
    """
    p = _as_float_array(prices, "prices")
    if p.ndim not in (1, 2):
        raise ValueError(
            "prices must be one- or two-dimensional (periods along the first axis)"
        )
    if p.shape[0] < 2:
        raise ValueError("prices needs at least two periods")
    if dividends is None:
        d = np.zeros_like(p)
    else:
        if is_pandas(prices) and is_pandas(dividends):
            if type(prices) is not type(dividends):
                raise ValueError(
                    "dividends must be the same kind of pandas object as prices"
                )
            if isinstance(prices, pd.Series):
                dividends = dividends.reindex(prices.index)
            else:
                dividends = dividends.reindex(
                    index=prices.index, columns=prices.columns
                )
        d = _as_float_array(dividends, "dividends")
        if d.shape != p.shape:
            raise ValueError(
                f"dividends must have the same shape as prices; got {d.shape} "
                f"and {p.shape}"
            )
    previous = p[:-1]
    mask = domain_check(previous <= 0.0, "prices must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (p[1:] + d[1:]) / previous - 1.0
    result = apply_mask(result, mask)
    if isinstance(prices, pd.Series):
        return pd.Series(result, index=prices.index[1:], name=prices.name)
    if isinstance(prices, pd.DataFrame):
        return pd.DataFrame(result, index=prices.index[1:], columns=prices.columns)
    return result


@dataclass(frozen=True, repr=False)
class ReturnMomentsResult(Result):
    """Moments of a distribution of returns.

    Each field is a float for a single asset, an array for a 2-D array of
    returns and a :class:`pandas.Series` (indexed by asset) for a DataFrame.

    Attributes
    ----------
    expected_return : float, ndarray or pandas.Series
        Probability-weighted (or sample) mean return.
    variance : float, ndarray or pandas.Series
        Spread of returns around the expected return.
    standard_deviation : float, ndarray or pandas.Series
        Square root of the variance.
    skewness : float, ndarray or pandas.Series
        Asymmetry of the distribution; positive when large positive returns
        are more likely than large negative ones.
    excess_kurtosis : float, ndarray or pandas.Series
        Fatness of the tails relative to a normal distribution (zero for a
        normal distribution, positive for fat tails).
    n_observations : int
        Number of outcomes or historical observations used.
    """

    expected_return: Any
    variance: Any
    standard_deviation: Any
    skewness: Any
    excess_kurtosis: Any
    n_observations: int


def return_moments(returns: Any, probabilities: Any = None) -> ReturnMomentsResult:
    r"""Expected return, variance, skewness and kurtosis of returns.

    Without ``probabilities`` the returns are a historical sample, the usual
    case in practice (ch. 4), and the function returns sample estimates: the
    sample variance, which divides by :math:`n - 1`, and the bias-corrected
    sample skewness and kurtosis (Excel's ``VAR.S``, ``SKEW`` and ``KURT``).
    With ``probabilities`` the returns are the outcomes of a probability
    distribution and the function returns its probability-weighted moments;
    equal probabilities :math:`1/n` therefore divide by :math:`n`, not by
    :math:`n - 1`.

    Parameters
    ----------
    returns : array_like, pandas.Series or pandas.DataFrame
        Returns as decimals, outcomes (or periods) along the first axis;
        columns of a 2-D input are separate assets. Missing values propagate;
        drop them first.
    probabilities : array_like, optional
        Probability of each outcome; non-negative and summing to one.
        ``None`` treats ``returns`` as a historical sample and uses the
        sample estimators.

    Returns
    -------
    ReturnMomentsResult
        ``expected_return``, ``variance``, ``standard_deviation``,
        ``skewness``, ``excess_kurtosis`` and ``n_observations``.

    Raises
    ------
    ValueError
        If a historical sample has fewer than two observations, the
        probabilities do not match the outcomes, or (under the default
        policy) the probabilities are negative or do not sum to one.

    See Also
    --------
    holding_period_returns : Returns from prices and dividends.

    Notes
    -----
    For a distribution with probabilities :math:`p_j`,

    .. math::

        E(R) = \sum_j p_j R_j, \qquad
        \sigma^2 = \sum_j p_j [R_j - E(R)]^2,

    skewness is :math:`\sum_j p_j [R_j - E(R)]^3 / \sigma^3` and excess
    kurtosis :math:`\sum_j p_j [R_j - E(R)]^4 / \sigma^4 - 3`. Skewness needs
    at least three historical observations and kurtosis four; with fewer
    they are ``nan``, as they are for a riskless asset (zero variance).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Equity risk and expected return: defining risk".

    Examples
    --------
    Three scenarios for next year's return:

    >>> from investval import risk
    >>> res = risk.return_moments([-0.10, 0.05, 0.30], [0.25, 0.50, 0.25])
    >>> round(res.expected_return, 4), round(res.standard_deviation, 4)
    (0.075, 0.1436)

    Microsoft's annual returns, 1990-1998 (review question 1 of ch. 4):

    >>> prices = [1.20, 2.09, 4.64, 5.34, 5.05, 7.64, 10.97, 20.66, 32.31, 69.34]
    >>> res = risk.return_moments(risk.holding_period_returns(prices))
    >>> round(res.expected_return, 4), round(res.standard_deviation, 4)
    (0.6223, 0.4249)
    """
    x = _as_float_array(returns, "returns")
    if x.ndim not in (1, 2):
        raise ValueError("returns must be one- or two-dimensional")
    n = x.shape[0]
    nan = np.full(x.shape[1:], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        if probabilities is None:
            if n < 2:
                raise ValueError(
                    "returns needs at least two observations to estimate a variance"
                )
            mean = x.mean(axis=0)
            dev = x - mean
            variance = (dev**2).sum(axis=0) / (n - 1)
            sd = np.sqrt(variance)
            z = dev / sd
            skew = n / ((n - 1) * (n - 2)) * (z**3).sum(axis=0) if n > 2 else nan.copy()
            kurt = (
                n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * (z**4).sum(axis=0)
                - 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
                if n > 3
                else nan.copy()
            )
        else:
            p = _as_float_array(probabilities, "probabilities")
            if p.ndim != 1 or p.shape[0] != n:
                raise ValueError(
                    "probabilities must be one-dimensional with one value per "
                    "observation"
                )
            mask = domain_check(
                bool(np.any(p < 0.0) or np.any(p > 1.0) or abs(p.sum() - 1.0) > 1e-9),
                "probabilities must lie in [0, 1] and sum to 1",
            )
            weights = p.reshape((n,) + (1,) * (x.ndim - 1))
            mean = (weights * x).sum(axis=0)
            dev = x - mean
            variance = (weights * dev**2).sum(axis=0)
            sd = np.sqrt(variance)
            skew = (weights * dev**3).sum(axis=0) / sd**3
            kurt = (weights * dev**4).sum(axis=0) / variance**2 - 3.0
            if mask is not None:
                mean, variance, sd, skew, kurt = (nan.copy() for _ in range(5))

    def _out(value: Any) -> Any:
        if isinstance(returns, pd.DataFrame):
            return pd.Series(np.asarray(value, dtype=np.float64), index=returns.columns)
        return finalize(np.asarray(value, dtype=np.float64))

    return ReturnMomentsResult(
        expected_return=_out(mean),
        variance=_out(variance),
        standard_deviation=_out(sd),
        skewness=_out(skew),
        excess_kurtosis=_out(kurt),
        n_observations=int(n),
    )


def exceedance_probability_normal(
    threshold: FloatLike, mean: FloatLike, standard_deviation: FloatLike
) -> Any:
    r"""Probability that a normally distributed return exceeds a threshold.

    The book uses it to show how rarely a normal distribution expects
    extreme returns compared with what markets deliver (ch. 4, "Fat tails
    and power law distributions"); ``1 / probability`` is the expected
    number of periods between such returns.

    Parameters
    ----------
    threshold : float, array_like or pandas object
        Return level, as a decimal.
    mean : float, array_like or pandas object
        Expected return per period.
    standard_deviation : float, array_like or pandas object
        Standard deviation of returns per period; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`P(R > x) = 1 - \Phi\left(\frac{x - \mu}{\sigma}\right)`.

    See Also
    --------
    exceedance_probability_power_law : The fat-tailed alternative.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Alternative models for equity risk: fat tails and power law
       distributions".

    Examples
    --------
    With a mean of 10 % and a standard deviation of 15 %, a normal
    distribution expects a return above 40 % once in 44 years and above
    55 % once in about 740 years (book, ch. 4):

    >>> from investval import risk
    >>> years = 1 / risk.exceedance_probability_normal([0.40, 0.55], 0.10, 0.15)
    >>> years.round(1)
    array([ 44. , 740.8])
    """
    x, mu, sd = prepare(threshold, mean, standard_deviation)
    mask = domain_check(sd <= 0.0, "standard_deviation must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = special.ndtr((mu - x) / sd)
    return finalize(apply_mask(result, mask))


def exceedance_probability_power_law(
    threshold: FloatLike,
    exponent: FloatLike,
    reference_threshold: FloatLike,
    reference_probability: FloatLike,
) -> Any:
    r"""Probability that a power-law distributed return exceeds a threshold.

    In a power-law (Pareto) tail the probability of exceeding a level falls
    as a power of the level, :math:`P(R > x) \propto x^{-k}`: doubling the
    level divides the probability by :math:`2^k`, where *k* is the exponent.
    The tail is pinned down by one known point, a reference level and its
    exceedance probability.

    Parameters
    ----------
    threshold : float, array_like or pandas object
        Return level, as a decimal; positive and inside the tail.
    exponent : float, array_like or pandas object
        Power-law exponent *k*; positive. Exponents between 1 and 2 give
        the stable Paretian distributions with infinite variance; Fama
        (1965) estimated 1.7-1.9 for stocks (ch. 4).
    reference_threshold : float, array_like or pandas object
        A level whose exceedance probability is known; positive.
    reference_probability : float, array_like or pandas object
        Probability of exceeding ``reference_threshold``; in (0, 1].

    Returns
    -------
    float, ndarray or pandas object
        :math:`P(R > x) = p_0 (x / x_0)^{-k}`.

    Raises
    ------
    ValueError
        Under the default policy, if an input is out of its domain or the
        threshold lies so far below the reference that the implied
        probability exceeds one (outside the power-law tail).

    See Also
    --------
    exceedance_probability_normal : The thin-tailed benchmark.

    Notes
    -----
    The Russian translation of the book (Investitsionnaya otsenka, Alpina
    Publisher, 2025) prints the power law as :math:`Y = \alpha^k`; the
    variable is missing: the relationship is :math:`Y = \alpha X^k`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Alternative models for equity risk: fat tails and power law
       distributions".
    .. [2] B. Mandelbrot, "The variation of certain speculative prices",
       *Journal of Business* 36(4), 1963.

    Examples
    --------
    With an exponent of two, a return above 25 % once in 6 years implies a
    return above 50 % once in 24 years and above 100 % once in 96 years
    (book, ch. 4):

    >>> from investval import risk
    >>> p = risk.exceedance_probability_power_law([0.25, 0.50, 1.00], 2.0, 0.25, 1 / 6)
    >>> (1 / p).round(6)
    array([ 6., 24., 96.])
    """
    x, k, x0, p0 = prepare(
        threshold, exponent, reference_threshold, reference_probability
    )
    mask = combine_masks(
        domain_check(
            (x <= 0.0) | (x0 <= 0.0),
            "threshold and reference_threshold must be positive",
        ),
        domain_check(k <= 0.0, "exponent must be positive"),
        domain_check(
            (p0 <= 0.0) | (p0 > 1.0), "reference_probability must lie in (0, 1]"
        ),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = p0 * (x / x0) ** (-k)
    valid = (x > 0.0) & (x0 > 0.0) & (k > 0.0) & (p0 > 0.0) & (p0 <= 1.0)
    above_one = domain_check(
        (result > 1.0) & valid,
        "threshold is below the power-law tail: the implied probability exceeds 1",
    )
    return finalize(apply_mask(result, combine_masks(mask, above_one)))


# ---------------------------------------------------------------------------
# Diversification and portfolios
# ---------------------------------------------------------------------------


def covariance_matrix(standard_deviations: Any, correlation: Any) -> Any:
    r"""Covariance matrix from standard deviations and correlations.

    The covariance of two assets is their correlation times their standard
    deviations, :math:`\sigma_{AB} = \rho_{AB} \sigma_A \sigma_B` (ch. 4,
    "Why diversification reduces risk: a statistical analysis").

    Parameters
    ----------
    standard_deviations : array_like or pandas.Series of shape (k,)
        Standard deviation of each asset's returns; non-negative.
    correlation : float, array_like or pandas.DataFrame of shape (k, k)
        Correlation matrix: symmetric, entries in [-1, 1], ones on the
        diagonal. A single number is accepted for two assets.

    Returns
    -------
    ndarray or pandas.DataFrame of shape (k, k)
        :math:`\Sigma_{ij} = \rho_{ij} \sigma_i \sigma_j`. Labels come from a
        DataFrame ``correlation`` (a Series of standard deviations is
        aligned to them) or else from a Series of standard deviations.

    Raises
    ------
    ValueError
        If the shapes do not match or the correlation matrix is not
        symmetric, and (under the default policy) if a standard deviation is
        negative or a correlation is outside [-1, 1].

    See Also
    --------
    portfolio_variance : Variance of a portfolio from the covariance matrix.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Why diversification reduces or eliminates firm-specific risk".

    Examples
    --------
    Sony, Tesoro Petroleum and Storage Technology (review question 7 of
    ch. 4):

    >>> from investval import risk
    >>> corr = [[1.0, -0.15, 0.20], [-0.15, 1.0, -0.25], [0.20, -0.25, 1.0]]
    >>> risk.covariance_matrix([0.23, 0.27, 0.50], corr).round(5)
    array([[ 0.0529 , -0.00932,  0.023  ],
           [-0.00932,  0.0729 , -0.03375],
           [ 0.023  , -0.03375,  0.25   ]])
    """
    labels: pd.Index | None = None
    if isinstance(correlation, pd.DataFrame):
        if not correlation.columns.equals(correlation.index):
            raise ValueError("correlation must have identical row and column labels")
        labels = correlation.index
        if isinstance(standard_deviations, pd.Series):
            standard_deviations = _align_labels(
                labels,
                standard_deviations,
                standard_deviations.index,
                "correlation",
                "standard_deviations",
            )
    elif isinstance(standard_deviations, pd.Series):
        labels = standard_deviations.index
    sd = _as_float_array(standard_deviations, "standard_deviations")
    if sd.ndim != 1:
        raise ValueError("standard_deviations must be one-dimensional")
    k = sd.size
    if np.ndim(correlation) == 0:
        if k != 2:
            raise ValueError(
                "a scalar correlation needs exactly two standard deviations"
            )
        rho = float(correlation)
        corr = np.array([[1.0, rho], [rho, 1.0]])
    else:
        corr = _as_float_array(correlation, "correlation")
        if corr.shape != (k, k):
            raise ValueError(
                f"correlation must have shape ({k}, {k}); got shape {corr.shape}"
            )
    _check_square_symmetric(corr, "correlation")
    bad_sd = sd < 0.0
    bad_corr = (np.abs(corr) > 1.0 + 1e-12) | np.diag(
        np.abs(np.diag(corr) - 1.0) > 1e-12
    )
    mask = combine_masks(
        domain_check(
            bad_sd[:, None] | bad_sd[None, :],
            "standard_deviations must be non-negative",
        ),
        domain_check(
            bad_corr, "correlation must lie in [-1, 1] with ones on the diagonal"
        ),
    )
    result = apply_mask(corr * np.outer(sd, sd), mask)
    if labels is not None:
        return pd.DataFrame(result, index=labels, columns=labels)
    return result


def two_asset_portfolio_variance(
    weight: FloatLike,
    standard_deviation_a: FloatLike,
    standard_deviation_b: FloatLike,
    correlation: FloatLike,
) -> Any:
    r"""Variance of a portfolio of two assets.

    The variance depends on each asset's variance and on how the two move
    together; the lower the correlation, the larger the gain from
    diversification (ch. 4).

    Parameters
    ----------
    weight : float, array_like or pandas object
        Weight of asset A; asset B has :math:`1 - w`. Values outside [0, 1]
        are short positions or borrowing.
    standard_deviation_a : float, array_like or pandas object
        Standard deviation of asset A's returns; non-negative.
    standard_deviation_b : float, array_like or pandas object
        Standard deviation of asset B's returns; non-negative (zero for a
        riskless asset).
    correlation : float, array_like or pandas object
        Correlation of the two assets' returns, in [-1, 1].

    Returns
    -------
    float, ndarray or pandas object
        :math:`\sigma_p^2 = w^2 \sigma_A^2 + (1 - w)^2 \sigma_B^2
        + 2 w (1 - w) \rho_{AB} \sigma_A \sigma_B`.

    See Also
    --------
    portfolio_variance : Any number of assets.
    portfolio_expected_return : The portfolio's expected return.

    Notes
    -----
    With asset B the market portfolio and :math:`\rho \sigma_A \sigma_B` the
    covariance :math:`\sigma_{im}`, the same formula is the variance of the
    market portfolio after adding asset *i* (ch. 4, "Measuring
    non-diversifiable risk"). With B riskless it gives the risk of the
    portfolios that CAPM investors hold: :math:`\sigma_p = w \sigma_m`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Why diversification reduces or eliminates firm-specific risk".

    Examples
    --------
    60 % in Coca-Cola (standard deviation 36 %) and 40 % in Texas Utilities
    (22 %) with a correlation of 0.28 (review question 5 of ch. 4):

    >>> from investval import risk
    >>> variance = risk.two_asset_portfolio_variance(
    ...     weight=0.6,
    ...     standard_deviation_a=0.36,
    ...     standard_deviation_b=0.22,
    ...     correlation=0.28,
    ... )
    >>> round(variance**0.5, 4)
    0.255

    The standard deviation, 25.5 %, is below the weighted average of the two
    standard deviations, 30.4 %: the gain from diversification. Half in
    Times Mirror (25 %) and half in Unilever (40 %), for correlations of -1,
    0 and +1 (review question 6):

    >>> risk.two_asset_portfolio_variance(
    ...     weight=0.5,
    ...     standard_deviation_a=0.25,
    ...     standard_deviation_b=0.40,
    ...     correlation=[-1.0, 0.0, 1.0],
    ... ).round(4)
    array([0.0056, 0.0556, 0.1056])
    """
    w, sa, sb, rho = prepare(
        weight, standard_deviation_a, standard_deviation_b, correlation
    )
    mask = combine_masks(
        domain_check(
            (sa < 0.0) | (sb < 0.0), "standard deviations must be non-negative"
        ),
        domain_check(np.abs(rho) > 1.0, "correlation must lie in [-1, 1]"),
    )
    result = w**2 * sa**2 + (1.0 - w) ** 2 * sb**2 + 2.0 * w * (1.0 - w) * rho * sa * sb
    return finalize(apply_mask(result, mask))


def portfolio_variance(weights: Any, covariance: Any) -> Any:
    r"""Variance of a portfolio of any number of assets.

    Parameters
    ----------
    weights : array_like, pandas.Series or pandas.DataFrame
        Portfolio weights, shape (n,) for one portfolio or (m, n) for *m*
        portfolios (rows). Weights need not sum to one (borrowing, short
        sales). Labels are aligned with those of a DataFrame ``covariance``.
    covariance : array_like or pandas.DataFrame of shape (n, n)
        Covariance matrix of the assets' returns, symmetric and positive
        semi-definite; see :func:`covariance_matrix`.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\sigma_p^2 = w^\top \Sigma w` for each portfolio; a DataFrame
        of weights gives a Series indexed by portfolio.

    Raises
    ------
    ValueError
        If the shapes or labels do not match or ``covariance`` is not a
        symmetric square matrix, and (under the default policy) if a
        portfolio variance is negative, which means ``covariance`` is not a
        valid covariance matrix.

    See Also
    --------
    covariance_matrix : Build the covariance matrix from correlations.
    two_asset_portfolio_variance : The two-asset formula of the book.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Why diversification reduces or eliminates firm-specific risk"
       and review question 7.
    .. [2] H. Markowitz, "Portfolio selection", *Journal of Finance* 7(1),
       1952.

    Examples
    --------
    An equally weighted portfolio of Sony, Tesoro Petroleum and Storage
    Technology (review question 7 of ch. 4):

    >>> from investval import risk
    >>> corr = [[1.0, -0.15, 0.20], [-0.15, 1.0, -0.25], [0.20, -0.25, 1.0]]
    >>> cov = risk.covariance_matrix([0.23, 0.27, 0.50], corr)
    >>> round(risk.portfolio_variance([1 / 3, 1 / 3, 1 / 3], cov), 4)
    0.0373
    """
    if isinstance(covariance, pd.DataFrame) and not covariance.columns.equals(
        covariance.index
    ):
        raise ValueError("covariance must have identical row and column labels")
    cov = _as_float_array(covariance, "covariance")
    _check_square_symmetric(cov, "covariance")
    cov_labels = covariance.index if isinstance(covariance, pd.DataFrame) else None
    aligned = _align_labels(
        cov_labels,
        weights,
        _last_axis_labels(weights),
        "covariance",
        "weights",
        axis="columns",
    )
    w = _as_float_array(aligned, "weights")
    if w.ndim not in (1, 2):
        raise ValueError("weights must be one- or two-dimensional")
    if w.shape[-1] != cov.shape[0]:
        raise ValueError(
            f"weights has {w.shape[-1]} elements per row but covariance has "
            f"{cov.shape[0]} assets"
        )
    variance = np.einsum("...i,ij,...j->...", w, cov, w)
    scale = np.einsum("...i,ij,...j->...", np.abs(w), np.abs(cov), np.abs(w))
    mask = domain_check(
        variance < -1e-10 * scale,
        "covariance must be positive semi-definite: a portfolio variance is negative",
    )
    variance = apply_mask(variance, mask)
    if isinstance(weights, pd.DataFrame):
        return pd.Series(variance, index=weights.index)
    return finalize(variance)


def portfolio_expected_return(weights: Any, expected_returns: Any) -> Any:
    r"""Expected return of a portfolio: the weighted average of expected returns.

    Parameters
    ----------
    weights : array_like, pandas.Series or pandas.DataFrame
        Portfolio weights, shape (n,) or (m, n) for *m* portfolios. Labels
        are aligned with those of ``expected_returns``.
    expected_returns : array_like or pandas.Series of shape (n,)
        Expected return of each asset.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`E(R_p) = \sum_i w_i E(R_i)`.

    Raises
    ------
    ValueError
        If the shapes or labels do not match.

    See Also
    --------
    portfolio_variance : Risk of the same portfolio.
    portfolio_beta : Beta of the portfolio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Why diversification reduces or eliminates firm-specific risk".

    Examples
    --------
    Half in portfolio A (20 %) and half in portfolio B (12 %), the arbitrage
    example of ch. 4:

    >>> from investval import risk
    >>> risk.portfolio_expected_return([0.5, 0.5], [0.20, 0.12])
    0.16
    """
    return _contract(weights, expected_returns, "weights", "expected_returns")


def equally_weighted_portfolio_variance(
    n_assets: FloatLike, average_variance: FloatLike, average_covariance: FloatLike
) -> Any:
    r"""Variance of an equally weighted portfolio of *n* assets.

    With weights :math:`1/n`, each of the *n* variances and each of the
    :math:`n(n - 1)` covariances enters the portfolio variance with weight
    :math:`1/n^2`, so the average variance counts with :math:`1/n` and the
    average covariance with :math:`1 - 1/n`. As *n* grows the variance falls
    toward the average covariance, the risk that cannot be diversified away
    (ch. 4).

    Parameters
    ----------
    n_assets : float, array_like or pandas object
        Number of assets, at least one.
    average_variance : float, array_like or pandas object
        Average variance of the individual assets (decimal returns squared);
        non-negative.
    average_covariance : float, array_like or pandas object
        Average covariance between pairs of assets, in the same unit.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\sigma_p^2 = \bar\sigma^2 / n + (1 - 1/n)\, \overline{\mathrm{cov}}`.

    See Also
    --------
    portfolio_variance : Variance for arbitrary weights and covariances.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Why diversification reduces or eliminates firm-specific risk"
       and review question 8.

    Examples
    --------
    Review question 8 of ch. 4 gives an average variance of 50 and an
    average covariance of 10 without units; as squared percentage points
    they are 0.0050 and 0.0010. Portfolios of 5, 10, 20, 50 and 100 assets:

    >>> from investval import risk
    >>> risk.equally_weighted_portfolio_variance(
    ...     n_assets=[5, 10, 20, 50, 100],
    ...     average_variance=0.0050,
    ...     average_covariance=0.0010,
    ... ).round(5)
    array([0.0018 , 0.0014 , 0.0012 , 0.00108, 0.00104])
    """
    n, var, cov = prepare(n_assets, average_variance, average_covariance)
    mask = combine_masks(
        domain_check(n < 1.0, "n_assets must be at least 1"),
        domain_check(var < 0.0, "average_variance must be non-negative"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = var / n + (1.0 - 1.0 / n) * cov
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Market risk
# ---------------------------------------------------------------------------


def beta_from_covariance(
    covariance_with_market: FloatLike, market_variance: FloatLike
) -> Any:
    r"""Beta: covariance with the market portfolio over its variance.

    The risk an asset adds to the market portfolio is its covariance with
    the market; dividing by the market's variance standardises it so that
    the market has a beta of one and a riskless asset a beta of zero
    (ch. 4, "Standardising covariances").

    Parameters
    ----------
    covariance_with_market : float, array_like or pandas object
        Covariance of the asset's returns with the market's returns.
    market_variance : float, array_like or pandas object
        Variance of the market portfolio's returns; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_i = \sigma_{im} / \sigma_m^2`.

    See Also
    --------
    FactorRegression : Betas estimated by regression.
    investval.cost_of_capital.capm_cost_of_equity : Expected return for a
        beta.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "The capital asset pricing model: measuring the market risk of
       an individual asset".

    Examples
    --------
    >>> from investval import risk
    >>> risk.beta_from_covariance(0.06, 0.04)
    1.5
    """
    cov, var = prepare(covariance_with_market, market_variance)
    mask = domain_check(var <= 0.0, "market_variance must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = cov / var
    return finalize(apply_mask(result, mask))


def portfolio_beta(weights: Any, betas: Any) -> Any:
    r"""Beta of a portfolio: the weighted average of the assets' betas.

    Works for market betas and, with a matrix of factor betas, for each
    factor of an arbitrage pricing or multi-factor model.

    Parameters
    ----------
    weights : array_like, pandas.Series or pandas.DataFrame
        Portfolio weights, shape (n,) or (m, n) for *m* portfolios.
    betas : array_like, pandas.Series or pandas.DataFrame
        Betas of the *n* assets: shape (n,) for one factor or (n, k) for *k*
        factors (assets in rows, factors in columns). Labels are aligned
        with those of ``weights``.

    Returns
    -------
    float, ndarray, pandas.Series or pandas.DataFrame
        :math:`\beta_p = \sum_i w_i \beta_i`, one value per factor and
        portfolio.

    Raises
    ------
    ValueError
        If the shapes or labels do not match.

    See Also
    --------
    portfolio_expected_return : Weighted average of expected returns.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "The arbitrage pricing model: expected returns and betas".

    Examples
    --------
    Half in portfolio A (beta 2.0) and half in portfolio B (beta 1.0), the
    arbitrage example of ch. 4:

    >>> from investval import risk
    >>> risk.portfolio_beta([0.5, 0.5], [2.0, 1.0])
    1.5
    """
    return _contract(weights, betas, "weights", "betas")


@dataclass(frozen=True, repr=False)
class RiskDecompositionResult(Result):
    r"""Split of total variance into market and firm-specific risk.

    Attributes
    ----------
    total_variance : float, ndarray or pandas object
        Variance of the asset's returns, :math:`\sigma_i^2`.
    systematic_variance : float, ndarray or pandas object
        Market (non-diversifiable) risk, :math:`\beta_i^2 \sigma_m^2`.
    firm_specific_variance : float, ndarray or pandas object
        Diversifiable risk, total minus systematic variance.
    market_risk_share : float, ndarray or pandas object
        Share of the variance that is market risk (the :math:`R^2` of a
        regression of the asset's returns on the market's).
    correlation : float, ndarray or pandas object
        Correlation with the market, :math:`\beta_i \sigma_m / \sigma_i`.
    """

    total_variance: Any
    systematic_variance: Any
    firm_specific_variance: Any
    market_risk_share: Any
    correlation: Any


def risk_decomposition(
    beta: FloatLike,
    standard_deviation: FloatLike,
    market_standard_deviation: FloatLike,
) -> RiskDecompositionResult:
    r"""Split an asset's variance into market risk and firm-specific risk.

    A diversified investor bears only the market risk of an asset; the rest
    can be diversified away (ch. 4, "Diversifiable and non-diversifiable
    risk"). In the CAPM the market risk is :math:`\beta^2 \sigma_m^2`.

    Parameters
    ----------
    beta : float, array_like or pandas object
        Market beta of the asset.
    standard_deviation : float, array_like or pandas object
        Standard deviation of the asset's returns; positive.
    market_standard_deviation : float, array_like or pandas object
        Standard deviation of the market portfolio's returns; positive.

    Returns
    -------
    RiskDecompositionResult
        ``total_variance``, ``systematic_variance``,
        ``firm_specific_variance``, ``market_risk_share`` and
        ``correlation``.

    Raises
    ------
    ValueError
        Under the default policy, if a standard deviation is not positive
        or :math:`|\beta| \sigma_m > \sigma_i` (a correlation above one).

    See Also
    --------
    beta_from_covariance : Beta from the covariance with the market.

    Notes
    -----
    .. math::

        \sigma_i^2 = \beta_i^2 \sigma_m^2 + \sigma_\varepsilon^2, \qquad
        \rho_{im} = \beta_i \sigma_m / \sigma_i, \qquad
        R^2 = \rho_{im}^2.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Diversifiable and non-diversifiable risk" and review
       question 12.

    Examples
    --------
    United Airlines: a beta of 1.5, a standard deviation of 66 % and a
    market standard deviation of 22 % (review question 12 of ch. 4):

    >>> from investval import risk
    >>> res = risk.risk_decomposition(
    ...     beta=1.5, standard_deviation=0.66, market_standard_deviation=0.22
    ... )
    >>> round(res.correlation, 4), round(res.market_risk_share, 4)
    (0.5, 0.25)
    """
    b, sd, sdm = prepare(beta, standard_deviation, market_standard_deviation)
    positive = domain_check(
        (sd <= 0.0) | (sdm <= 0.0),
        "standard_deviation and market_standard_deviation must be positive",
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        total = sd**2
        systematic = b**2 * sdm**2
        share = systematic / total
        correlation = b * sdm / sd
    consistent = domain_check(
        (share > 1.0 + 1e-12) & (sd > 0.0) & (sdm > 0.0),
        "|beta| * market_standard_deviation cannot exceed standard_deviation "
        "(a correlation above 1)",
    )
    mask = combine_masks(positive, consistent)
    return RiskDecompositionResult(
        total_variance=finalize(apply_mask(total, mask)),
        systematic_variance=finalize(apply_mask(systematic, mask)),
        firm_specific_variance=finalize(apply_mask(total - systematic, mask)),
        market_risk_share=finalize(apply_mask(share, mask)),
        correlation=finalize(apply_mask(correlation, mask)),
    )


# ---------------------------------------------------------------------------
# Models of expected returns
# ---------------------------------------------------------------------------


def factor_model_expected_return(
    riskfree_rate: FloatLike, factor_betas: Any, factor_premiums: Any
) -> Any:
    r"""Expected return from factor betas and factor risk premiums.

    The arbitrage pricing model and multi-factor models measure market risk
    with one beta per factor; the expected return is the risk-free rate plus
    each beta times the factor's risk premium (ch. 4). With the market as
    the only factor this is the CAPM; with market, size and book-to-market
    factors it is the composite (Fama-French three-factor) model.

    Parameters
    ----------
    riskfree_rate : float, array_like or pandas object
        Risk-free rate (expected return of a zero-beta portfolio).
    factor_betas : array_like, pandas.Series or pandas.DataFrame
        Betas of one asset, shape (k,), or of *n* assets, shape (n, k)
        (assets in rows, factors in columns).
    factor_premiums : array_like or pandas.Series of shape (k,)
        Risk premium of each factor, :math:`E(R_j) - R_f`. Labels are
        aligned with those of ``factor_betas``.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`E(R) = R_f + \sum_{j=1}^{k} \beta_j [E(R_j) - R_f]`; one value
        per asset.

    Raises
    ------
    ValueError
        If ``factor_premiums`` is not one-dimensional or the shapes or
        labels do not match.

    See Also
    --------
    investval.cost_of_capital.capm_cost_of_equity : The one-factor case.
    FactorRegression : Estimate factor betas from returns.
    portfolio_beta : Factor betas of a portfolio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "The arbitrage pricing model", "Multi-factor models for risk
       and return" and "Regression or proxy models"; table 4.1.
    .. [2] S. A. Ross, "The arbitrage theory of capital asset pricing",
       *Journal of Economic Theory* 13(3), 1976.

    Examples
    --------
    Bethlehem Steel, five factors and a risk-free rate of 5 % (review
    question 13 of ch. 4):

    >>> from investval import risk
    >>> betas = [1.2, 0.6, 1.5, 2.2, 0.5]
    >>> premiums = [0.025, 0.015, 0.010, 0.008, 0.012]
    >>> round(risk.factor_model_expected_return(0.05, betas, premiums), 4)
    0.1276
    """
    rf = prepare(riskfree_rate)[0]
    if np.ndim(factor_premiums) != 1:
        raise ValueError(
            "factor_premiums must be one-dimensional (one premium per factor)"
        )
    exposure = _contract(
        factor_betas, factor_premiums, "factor_betas", "factor_premiums"
    )
    return finalize(rf + exposure)


def composite_cost_of_equity(
    riskfree_rate: FloatLike,
    beta: FloatLike,
    equity_risk_premium: FloatLike,
    small_cap_premium: FloatLike,
) -> Any:
    r"""Cost of equity from the CAPM plus a small-cap premium.

    Analysts who value small companies add a premium, estimated from the
    historical excess returns of small firms, to the CAPM expected return:
    a composite of the CAPM and the proxy models (ch. 4, "Regression or
    proxy models").

    Parameters
    ----------
    riskfree_rate : float, array_like or pandas object
        Risk-free rate.
    beta : float, array_like or pandas object
        Market beta.
    equity_risk_premium : float, array_like or pandas object
        Equity risk premium, :math:`E(R_m) - R_f`.
    small_cap_premium : float, array_like or pandas object
        Premium for small market capitalisation; zero for firms above the
        small-cap threshold (usually the lowest decile of listed firms).

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_e = R_f + \beta \times ERP + \text{small-cap premium}`.

    See Also
    --------
    investval.cost_of_capital.capm_cost_of_equity : Without the premium.
    factor_model_expected_return : Size and value as factor betas.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Regression or proxy models".

    Examples
    --------
    Illustrative inputs (the book gives no figures): a riskless rate of 3 %,
    a beta of 1.2, an equity risk premium of 5 % and a small-cap premium of
    2 %:

    >>> from investval import risk
    >>> cost = risk.composite_cost_of_equity(
    ...     riskfree_rate=0.03,
    ...     beta=1.2,
    ...     equity_risk_premium=0.05,
    ...     small_cap_premium=0.02,
    ... )
    >>> round(cost, 4)
    0.11
    """
    premium = prepare(small_cap_premium)[0]
    return finalize(
        capm_cost_of_equity(riskfree_rate, beta, equity_risk_premium) + premium
    )


def fama_french_expected_return(
    market_value: FloatLike,
    book_to_market: FloatLike,
    *,
    intercept: float = 0.0177,
    size_coefficient: float = -0.0011,
    value_coefficient: float = 0.0035,
    annualize: bool = False,
) -> Any:
    r"""Expected return from market capitalisation and book-to-market (proxy model).

    Fama and French (1992) found that, among US stocks from 1963 to 1990,
    size and the book-to-market ratio explained differences in returns
    better than beta. Their monthly cross-sectional regression is the book's
    example of a proxy model: it turns two observable characteristics into
    an expected return (ch. 4). All three coefficients are decimals per
    month, and the market value is in millions of dollars.

    Parameters
    ----------
    market_value : float, array_like or pandas object
        Market value of equity in **millions of dollars**, the unit of the
        regression; positive.
    book_to_market : float, array_like or pandas object
        Book value of equity over market value of equity; positive.
    intercept : float, default 0.0177
        Monthly intercept, 1.77 % (Fama and French 1992, US stocks 1963-1990,
        as printed in ch. 4; p. 124 of the Russian translation, Alpina
        Publisher, 2025).
    size_coefficient : float, default -0.0011
        Coefficient of :math:`\ln(\text{market value})`, -0.11 % per month
        (same source).
    value_coefficient : float, default 0.0035
        Coefficient of :math:`\ln(\text{book} / \text{market})`, 0.35 % per
        month (same source).
    annualize : bool, default False
        Return the compounded annual return :math:`(1 + R)^{12} - 1`
        instead of the monthly return.

    Returns
    -------
    float, ndarray or pandas object
        Monthly expected return
        :math:`a + b \ln(MV) + c \ln(BV / MV)`, or its annual equivalent.

    See Also
    --------
    factor_model_expected_return : The three-factor (composite) version
        with size and value betas.
    FactorRegression : Estimate a proxy model on your own data.

    Notes
    -----
    Review question 15 of the chapter (an end-of-chapter exercise) states
    market and book values "in hundreds of millions"; the original
    regression, and the text of the chapter, use millions. The book warns
    that proxy models reflect data mining, carry large standard errors and
    may capture mispricing rather than risk; for very large firms with low
    book-to-market ratios the regression can even give an expected return
    below the riskless rate (Lucent, below).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Regression or proxy models".
    .. [2] E. F. Fama and K. R. French, "The cross-section of expected stock
       returns", *Journal of Finance* 47(2), 1992, pp. 427-465.

    Examples
    --------
    Lucent Technologies: market value $180 billion (180,000 in $ millions),
    book value $73.5 billion (review question 15 of ch. 4):

    >>> from investval import risk
    >>> monthly = risk.fama_french_expected_return(
    ...     market_value=180_000.0, book_to_market=73.5 / 180
    ... )
    >>> round(monthly, 5)
    0.00125
    >>> annual = risk.fama_french_expected_return(
    ...     market_value=180_000.0, book_to_market=73.5 / 180, annualize=True
    ... )
    >>> round(annual, 4)
    0.0152

    1.5 % a year, below the 6 % riskless rate of the same question, although
    the CAPM gives Lucent (beta 1.55, risk premium 5.5 %) 14.5 %.
    """
    mv, bm, a, b, c = prepare(
        market_value, book_to_market, intercept, size_coefficient, value_coefficient
    )
    mask = domain_check(
        (mv <= 0.0) | (bm <= 0.0), "market_value and book_to_market must be positive"
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = a + b * np.log(mv) + c * np.log(bm)
        if annualize:
            result = (1.0 + result) ** 12 - 1.0
    return finalize(apply_mask(result, mask))


def _factor_matrix(X: Any) -> tuple[np.ndarray, np.ndarray | None]:
    names = None
    if isinstance(X, pd.DataFrame):
        names = np.asarray(X.columns, dtype=object)
    values = _as_float_array(X, "X")
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError(f"X must be two-dimensional; got shape {values.shape}")
    return values, names


class FactorRegression(RegressorMixin, BaseEstimator):
    r"""Factor betas from a regression of returns on factor returns.

    In the arbitrage pricing and multi-factor models the betas of an asset
    are the sensitivities of its returns to each factor, estimated by a
    time-series regression of the asset's returns on the factors' returns;
    the size and book-to-market betas of the composite model are estimated
    the same way (ch. 4). With firm characteristics instead of factor
    returns, and firms instead of periods as observations, the same
    least-squares fit estimates a proxy model, :math:`E(R) = a + b X_1 +
    c X_2` (table 4.1).

    Parameters
    ----------
    fit_intercept : bool, default True
        Estimate an intercept (the asset's alpha in a time-series
        regression).

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Factor betas (or proxy-model coefficients).
    intercept_ : float
        Intercept; 0.0 when ``fit_intercept`` is False.
    coef_standard_error_ : ndarray of shape (n_features,)
        Standard errors of the betas. The book warns that they can be so
        large, notably for the size and book-to-market betas, that the
        estimates add as much noise as precision.
    intercept_standard_error_ : float
        Standard error of the intercept; ``nan`` without an intercept.
    residual_std_ : float
        Standard deviation of the residuals (firm-specific risk), with
        :math:`n - p` degrees of freedom.
    r2_ : float
        In-sample coefficient of determination.
    n_features_in_ : int
        Number of factors seen during :meth:`fit`.
    feature_names_in_ : ndarray of str
        Factor names, when ``X`` was a DataFrame.

    See Also
    --------
    factor_model_expected_return : Expected return from betas and premiums.
    beta_from_covariance : The one-factor beta as a covariance ratio.

    Notes
    -----
    Ordinary least squares on :math:`R_t = \alpha + \sum_j \beta_j F_{jt} +
    \varepsilon_t`; standard errors come from
    :math:`s^2 (D^\top D)^{-1}`, with :math:`D` the design matrix and
    :math:`s` the residual standard deviation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "The arbitrage pricing model in practice" and "Regression or
       proxy models".

    Examples
    --------
    Simulated data: 250 months of returns on two factors and an asset whose
    true betas are 1.2 and 0.4, plus noise.

    >>> import numpy as np
    >>> from investval import risk
    >>> rng = np.random.default_rng(0)
    >>> factors = rng.normal(0.01, 0.04, size=(250, 2))
    >>> returns = 0.002 + factors @ np.array([1.2, 0.4]) + rng.normal(0, 0.005, 250)
    >>> est = risk.FactorRegression().fit(factors, returns)
    >>> est.coef_.round(2), est.coef_standard_error_.round(3)
    (array([1.21, 0.4 ]), array([0.008, 0.007]))

    Both estimates lie within one standard error of the true betas. The
    expected return for an illustrative risk-free rate of 3 % and factor
    premiums of 5 % and 3 % (the intercept is not part of it):

    >>> round(est.expected_return(riskfree_rate=0.03, factor_premiums=[0.05, 0.03]), 3)
    0.102
    """

    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept

    def fit(self, X: Any, y: Any) -> FactorRegression:
        """Estimate the betas by ordinary least squares.

        Parameters
        ----------
        X : array_like or pandas.DataFrame of shape (n_samples, n_features)
            Factor returns, one row per period (or firm characteristics,
            one row per firm). A 1-D input is a single factor.
        y : array_like or pandas.Series of shape (n_samples,)
            Returns of the asset (or of each firm).

        Returns
        -------
        self : FactorRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If the shapes do not match, the data are not finite, there are
            not more observations than parameters, or the factors are
            collinear.
        """
        values, names = _factor_matrix(X)
        target = _as_float_array(y, "y")
        if target.ndim != 1:
            raise ValueError("y must be one-dimensional (one asset)")
        n, k = values.shape
        if target.shape[0] != n:
            raise ValueError(
                f"X and y must have the same number of observations; got {n} and "
                f"{target.shape[0]}"
            )
        if not (np.all(np.isfinite(values)) and np.all(np.isfinite(target))):
            raise ValueError("X and y must be finite; drop missing observations first")
        design = np.column_stack([np.ones(n), values]) if self.fit_intercept else values
        p = design.shape[1]
        if n <= p:
            raise ValueError(
                f"need more observations ({n}) than parameters ({p}) to estimate "
                "standard errors"
            )
        coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if rank < p:
            raise ValueError("the factors are collinear (rank-deficient design matrix)")
        residuals = target - design @ coef
        ss_res = float(residuals @ residuals)
        s2 = ss_res / (n - p)
        se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(design.T @ design)), 0.0, None))
        if self.fit_intercept:
            self.intercept_ = float(coef[0])
            self.coef_ = coef[1:]
            self.intercept_standard_error_ = float(se[0])
            self.coef_standard_error_ = se[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = coef
            self.intercept_standard_error_ = float("nan")
            self.coef_standard_error_ = se
        ss_tot = float(np.sum((target - target.mean()) ** 2))
        if ss_tot == 0.0:
            self.r2_ = 1.0 if ss_res == 0.0 else 0.0
        else:
            self.r2_ = 1.0 - ss_res / ss_tot
        self.residual_std_ = float(np.sqrt(s2))
        self.n_features_in_ = k
        if names is not None:
            self.feature_names_in_ = names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def predict(self, X: Any) -> Any:
        r"""Fitted returns: the intercept plus the betas times the factors.

        Parameters
        ----------
        X : array_like or pandas.DataFrame of shape (n_samples, n_features)
            Factor returns (or firm characteristics) with the factors of
            :meth:`fit`, in the same order.

        Returns
        -------
        ndarray or pandas.Series of shape (n_samples,)
            :math:`\alpha + \sum_j \beta_j F_j`; a Series with the index of
            a DataFrame or Series ``X``.

        Raises
        ------
        ValueError
            If the number or the names of the factors differ from
            :meth:`fit`.
        """
        check_is_fitted(self)
        values, names = _factor_matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {values.shape[1]} features, but FactorRegression was "
                f"fitted with {self.n_features_in_} features"
            )
        fitted_names = getattr(self, "feature_names_in_", None)
        if (
            names is not None
            and fitted_names is not None
            and list(names) != list(fitted_names)
        ):
            raise ValueError("X has different feature names than during fit")
        out = self.intercept_ + values @ self.coef_
        if is_pandas(X):
            return pd.Series(out, index=X.index)
        return out

    def expected_return(self, riskfree_rate: FloatLike, factor_premiums: Any) -> Any:
        r"""Expected return implied by the fitted betas.

        Parameters
        ----------
        riskfree_rate : float, array_like or pandas object
            Risk-free rate.
        factor_premiums : array_like or pandas.Series of shape (n_features,)
            Risk premium of each factor; a Series is aligned on the factor
            names seen during :meth:`fit`.

        Returns
        -------
        float, ndarray or pandas object
            :math:`R_f + \sum_j \beta_j \lambda_j`; see
            :func:`factor_model_expected_return`.
        """
        check_is_fitted(self)
        names = getattr(self, "feature_names_in_", None)
        betas: Any = self.coef_
        if names is not None and isinstance(factor_premiums, pd.Series):
            betas = pd.Series(self.coef_, index=names)
        return factor_model_expected_return(riskfree_rate, betas, factor_premiums)


# ---------------------------------------------------------------------------
# Default risk
# ---------------------------------------------------------------------------

_SP_RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
# Table 4.3 of the book (p. 132, Russian ed.): medians of the key financial
# ratios of S&P-rated industrial companies, 2007-2009. Percentages are
# stored as decimals; coverage ratios and debt / EBITDA as multiples.
_SP_MEDIANS = {
    "ebitda_to_revenue": (0.222, 0.265, 0.198, 0.170, 0.172, 0.162, 0.105),
    "pretax_return_on_capital": (0.270, 0.284, 0.218, 0.152, 0.124, 0.087, 0.027),
    "ebit_interest_coverage": (26.2, 16.4, 11.2, 5.8, 3.4, 1.4, 0.4),
    "ebitda_interest_coverage": (32.0, 19.5, 13.5, 7.8, 4.8, 2.3, 1.1),
    "funds_from_operations_to_debt": (1.555, 0.792, 0.545, 0.355, 0.257, 0.115, 0.025),
    "free_operating_cash_flow_to_debt": (
        1.299,
        0.406,
        0.312,
        0.161,
        0.071,
        0.022,
        -0.036,
    ),
    "discretionary_cash_flow_to_debt": (
        0.844,
        0.233,
        0.199,
        0.103,
        0.055,
        0.007,
        -0.036,
    ),
    "debt_to_ebitda": (0.4, 0.9, 1.5, 2.2, 3.1, 5.5, 8.6),
    "book_debt_to_capital": (0.123, 0.352, 0.368, 0.445, 0.525, 0.732, 0.989),
}
_SP_SOURCE = (
    f"{_BOOK}, ch. 4, table 4.3 (p. 132 of the Russian translation, Альпина "
    "Паблишер, 2025): median "
    "financial ratios of S&P-rated industrial companies, 2007-2009; "
    "underlying data: Standard & Poor's"
)


def sp_ratio_medians() -> pd.DataFrame:
    """Median financial ratios of S&P-rated industrial firms by rating.

    Rating agencies base ratings mainly on ratios that measure how well
    cash flows cover debt payments and how stable they are; firms with
    better ratios tend to have higher ratings, although agencies add
    judgement about the future (ch. 4, "Determinants of bond ratings").

    Returns
    -------
    pandas.DataFrame
        Rows are the ratios of :func:`credit_ratios` (same names, same
        order), columns the ratings ``AAA`` to ``CCC``. Margins, returns and
        cash-flow ratios are decimals; coverage ratios and debt / EBITDA are
        multiples. ``attrs["source"]`` and ``attrs["as_of"]`` document the
        origin of the data. A new copy is returned on every call.

    See Also
    --------
    credit_ratios : The same ratios for one firm.
    investval.cost_of_capital.synthetic_rating : Rating from interest
        coverage alone, a deliberate shortcut used to estimate the cost of
        debt of unrated firms (ch. 8).

    Notes
    -----
    The medians are not cut-offs: a firm is not assigned the rating whose
    medians it matches, and two rows (EBITDA / revenue and return on
    capital) are not monotonic in the rating.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Default risk models", tables 4.2 and 4.3.

    Examples
    --------
    >>> from investval import risk
    >>> table = risk.sp_ratio_medians()
    >>> table.loc[["ebit_interest_coverage", "debt_to_ebitda"], ["AAA", "BBB", "CCC"]]
    rating                   AAA  BBB   CCC
    ratio
    ebit_interest_coverage  26.2  5.8   0.4
    debt_to_ebitda           0.4  2.2   8.6
    >>> table.attrs["as_of"]
    '2007-2009'
    """
    frame = pd.DataFrame.from_dict(
        _SP_MEDIANS, orient="index", columns=list(_SP_RATINGS)
    )
    frame.index.name = "ratio"
    frame.columns.name = "rating"
    frame.attrs["source"] = _SP_SOURCE
    frame.attrs["as_of"] = "2007-2009"
    return frame


@dataclass(frozen=True, repr=False)
class CreditRatiosResult(Result):
    """Financial ratios used by S&P to rate a firm's debt (table 4.2).

    The fields have the names and order of the rows of
    :func:`sp_ratio_medians`.

    Attributes
    ----------
    ebitda_to_revenue : float, ndarray or pandas object
        EBITDA over revenue.
    pretax_return_on_capital : float, ndarray or pandas object
        EBIT over book debt plus book equity minus cash (S&P's return on
        capital).
    ebit_interest_coverage : float, ndarray or pandas object
        EBIT over interest expense.
    ebitda_interest_coverage : float, ndarray or pandas object
        EBITDA over interest expense.
    funds_from_operations_to_debt : float, ndarray or pandas object
        Net income plus depreciation over debt.
    free_operating_cash_flow_to_debt : float, ndarray or pandas object
        Funds from operations minus capital expenditures minus the change in
        working capital, over debt.
    discretionary_cash_flow_to_debt : float, ndarray or pandas object
        Free operating cash flow minus dividends, over debt.
    debt_to_ebitda : float, ndarray or pandas object
        Book debt over EBITDA.
    book_debt_to_capital : float, ndarray or pandas object
        Book debt over book debt plus book equity.
    """

    ebitda_to_revenue: Any
    pretax_return_on_capital: Any
    ebit_interest_coverage: Any
    ebitda_interest_coverage: Any
    funds_from_operations_to_debt: Any
    free_operating_cash_flow_to_debt: Any
    discretionary_cash_flow_to_debt: Any
    debt_to_ebitda: Any
    book_debt_to_capital: Any


def credit_ratios(
    *,
    revenue: FloatLike,
    ebit: FloatLike,
    depreciation: FloatLike,
    interest_expense: FloatLike,
    net_income: FloatLike,
    capex: FloatLike,
    change_in_working_capital: FloatLike,
    dividends: FloatLike,
    book_debt: FloatLike,
    book_equity: FloatLike,
    cash: FloatLike,
) -> CreditRatiosResult:
    r"""Key financial ratios used by rating agencies to measure default risk.

    Default risk depends on the cash flows a firm generates relative to its
    financial obligations and on how stable those cash flows are; rating
    agencies measure it with the ratios of table 4.2 of the book. Compare
    the result with the medians by rating in :func:`sp_ratio_medians`.

    Parameters
    ----------
    revenue : float, array_like or pandas object
        Revenue (sales).
    ebit : float, array_like or pandas object
        Operating income.
    depreciation : float, array_like or pandas object
        Depreciation and amortisation; EBITDA is ``ebit + depreciation``.
    interest_expense : float, array_like or pandas object
        Gross interest expense; zero gives infinite coverage.
    net_income : float, array_like or pandas object
        Net income.
    capex : float, array_like or pandas object
        Capital expenditures.
    change_in_working_capital : float, array_like or pandas object
        Increase in non-cash working capital.
    dividends : float, array_like or pandas object
        Dividends paid.
    book_debt : float, array_like or pandas object
        Book value of debt.
    book_equity : float, array_like or pandas object
        Book value of equity.
    cash : float, array_like or pandas object
        Cash and marketable securities.

    Returns
    -------
    CreditRatiosResult
        The nine ratios, each of the same kind as the inputs.

    See Also
    --------
    sp_ratio_medians : Median ratios by rating (table 4.3).
    investval.cost_of_capital.interest_coverage_ratio : Coverage alone.

    Notes
    -----
    Funds from operations are net income plus depreciation (table 4.2).
    The Russian translation of the book (Investitsionnaya otsenka, Alpina
    Publisher, 2025) defines free operating cash flow / debt as funds from
    operations / debt and translates S&P's *discretionary* cash flow as
    "discounted cash flow"; this function follows S&P's definitions: free
    operating cash flow is funds from operations minus capital expenditures
    minus the increase in working capital, and discretionary cash flow is
    free operating cash flow minus dividends. The medians of table 4.3
    agree: discretionary cash flow never exceeds free operating cash flow,
    which never exceeds funds from operations.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Default risk models", table 4.2.
    .. [2] Standard & Poor's, *Corporate Ratings Criteria*, 2008.

    Examples
    --------
    >>> from investval import risk
    >>> res = risk.credit_ratios(
    ...     revenue=1000.0,
    ...     ebit=150.0,
    ...     depreciation=50.0,
    ...     interest_expense=20.0,
    ...     net_income=80.0,
    ...     capex=70.0,
    ...     change_in_working_capital=10.0,
    ...     dividends=30.0,
    ...     book_debt=400.0,
    ...     book_equity=600.0,
    ...     cash=100.0,
    ... )
    >>> res.ebit_interest_coverage, res.debt_to_ebitda
    (7.5, 2.0)
    """
    (rev, op, dep, interest, ni, cx, dwc, div, debt, equity, cash_) = prepare(
        revenue,
        ebit,
        depreciation,
        interest_expense,
        net_income,
        capex,
        change_in_working_capital,
        dividends,
        book_debt,
        book_equity,
        cash,
    )
    ebitda = op + dep
    ffo = ni + dep
    focf = ffo - cx - dwc
    discretionary = focf - div
    with np.errstate(divide="ignore", invalid="ignore"):
        return CreditRatiosResult(
            ebitda_to_revenue=finalize(ebitda / rev),
            pretax_return_on_capital=finalize(op / (debt + equity - cash_)),
            ebit_interest_coverage=finalize(op / interest),
            ebitda_interest_coverage=finalize(ebitda / interest),
            funds_from_operations_to_debt=finalize(ffo / debt),
            free_operating_cash_flow_to_debt=finalize(focf / debt),
            discretionary_cash_flow_to_debt=finalize(discretionary / debt),
            debt_to_ebitda=finalize(debt / ebitda),
            book_debt_to_capital=finalize(debt / (debt + equity)),
        )


# S&P (and Fitch) letter ratings with modifiers, Moody's ratings with numeric
# modifiers and the bare Moody's classes the book uses ("Baa").
_INVESTMENT_GRADE = frozenset(
    {"AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"}
    | {
        "Aaa",
        "Aa1",
        "Aa2",
        "Aa3",
        "Aa",
        "A1",
        "A2",
        "A3",
        "Baa1",
        "Baa2",
        "Baa3",
        "Baa",
    }
)
_SPECULATIVE_GRADE = frozenset(
    {"BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C"}
    | {"SD", "RD", "D"}
    | {"Ba1", "Ba2", "Ba3", "Ba", "B1", "B2", "B3", "Caa1", "Caa2", "Caa3", "Caa"}
    | {"Ca"}
)


def _classify_rating(value: Any) -> bool | None:
    if isinstance(value, str):
        key = value.strip()
        if key in _INVESTMENT_GRADE:
            return True
        if key in _SPECULATIVE_GRADE:
            return False
        raise ValueError(
            f"unknown rating {value!r}; use the S&P scale (AAA ... D) or "
            "Moody's (Aaa ... C)"
        )
    if (
        value is None
        or value is pd.NA
        or (isinstance(value, float) and np.isnan(value))
    ):
        return None
    raise TypeError(f"ratings must be strings; got {type(value).__name__}")


def is_investment_grade(rating: Any) -> Any:
    """Whether a bond rating is investment grade.

    Ratings of BBB (S&P) or Baa (Moody's) and above are investment grade:
    the agency judges the default risk of the bonds to be low (ch. 4, "Bond
    ratings and interest rates").

    Parameters
    ----------
    rating : str, sequence of str or pandas.Series
        S&P/Fitch ratings (``"AAA"`` ... ``"D"``, with ``+``/``-``
        modifiers) or Moody's ratings (``"Aaa"`` ... ``"C"``, with numeric
        modifiers). Missing ratings (``None``, ``NaN``) stay missing.

    Returns
    -------
    bool, ndarray or pandas.Series
        True for investment grade. A missing rating gives ``None`` (scalars
        and arrays, which then have ``object`` dtype) or ``<NA>`` (a Series
        of the nullable ``boolean`` dtype).

    Raises
    ------
    ValueError
        If a rating is not on either scale.
    TypeError
        If a rating is not a string.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4, "Bond ratings and interest rates".

    Examples
    --------
    >>> from investval import risk
    >>> risk.is_investment_grade("BBB-")
    True
    >>> risk.is_investment_grade(["AA", "Ba1", "Baa3"])
    array([ True, False,  True])
    """
    if isinstance(rating, str) or rating is None:
        return _classify_rating(rating)
    if isinstance(rating, pd.Series):
        values = [_classify_rating(v) for v in rating]
        dtype = "boolean" if any(v is None for v in values) else bool
        return pd.Series(values, index=rating.index, name=rating.name, dtype=dtype)
    arr = np.asarray(rating, dtype=object)
    flat = [_classify_rating(v) for v in arr.ravel()]
    if any(v is None for v in flat):
        return np.array(flat, dtype=object).reshape(arr.shape)
    return np.array(flat, dtype=bool).reshape(arr.shape)
