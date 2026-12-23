r"""Cost of equity, cost of debt and cost of capital (book chapter 8).

The discount rate of a valuation is the cost of the financing behind the
cash flows: the cost of equity for cash flows to equity, the weighted
average cost of capital (WACC) for cash flows to the whole firm. Chapter 8
of the book estimates the firm-specific inputs of these rates.

Betas (the risk parameter of the cost of equity):

* :class:`RegressionBeta` - historical beta from a regression of stock
  returns on market returns, with its standard error, R-squared and
  Jensen's alpha; the same regression on earnings changes gives an
  accounting beta;
* :func:`adjusted_beta` - regression betas pulled towards one, the way
  beta services (Bloomberg) adjust them;
* :func:`lever_beta` and :func:`unlever_beta` - the relationship between
  the beta of a firm's equity, the beta of its business and its financial
  leverage (Hamada);
* :func:`degree_of_operating_leverage`, :func:`remove_operating_leverage`
  and :func:`add_operating_leverage` - operating leverage as a determinant
  of beta;
* :func:`comparables_unlevered_beta`, :func:`cash_adjusted_beta` and
  :func:`bottom_up_beta` - bottom-up betas from the betas of comparable
  firms, weighted by the businesses a firm is in.

Costs of the components of capital:

* :func:`capm_cost_of_equity` - expected return from the CAPM
  (multi-factor models and the small-cap premium are in
  :mod:`investval.risk`);
* :func:`pretax_cost_of_debt`, :func:`after_tax_cost_of_debt`,
  :func:`synthetic_rating`, :func:`synthetic_default_spread` and
  :func:`rating_default_spread` - the cost of debt from an actual or a
  synthetic rating;
* :func:`cost_of_preferred_stock` and :func:`convertible_bond_components`
  - hybrid securities.

Weights and the cost of capital:

* :func:`market_value_of_debt` - book debt revalued as a coupon bond;
* :func:`debt_to_capital_ratio`, :func:`debt_to_equity_ratio` - market
  value weights;
* :func:`wacc` and :func:`cost_of_capital` - the weighted average cost of
  capital.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._results import Result
from ._typing import FloatLike
from ._validation import (
    apply_mask,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    is_pandas,
    prepare,
)
from .base import BaseEstimator, RegressorMixin, check_is_fitted

__all__ = [
    "BottomUpBetaResult",
    "ConvertibleBondResult",
    "CostOfCapitalResult",
    "RegressionBeta",
    "add_operating_leverage",
    "adjusted_beta",
    "after_tax_cost_of_debt",
    "bottom_up_beta",
    "bottom_up_beta_standard_error",
    "capm_cost_of_equity",
    "cash_adjusted_beta",
    "comparables_unlevered_beta",
    "convertible_bond_components",
    "cost_of_capital",
    "cost_of_preferred_stock",
    "debt_to_capital_ratio",
    "debt_to_equity_ratio",
    "degree_of_operating_leverage",
    "interest_coverage_ratio",
    "jensens_alpha",
    "lever_beta",
    "market_value_of_debt",
    "pretax_cost_of_debt",
    "rating_default_spread",
    "remove_operating_leverage",
    "synthetic_default_spread",
    "synthetic_rating",
    "unlever_beta",
    "wacc",
]

# Weight on the raw regression beta in the adjustment that beta services
# apply (adjusted = 0.67 raw + 0.33 x 1.0): Bloomberg's beta screen for
# Boeing, April 2001, book figure 8.2 (ch. 8, p. 276 of the Russian ed.).
BLOOMBERG_RAW_BETA_WEIGHT = 0.67


def _is_zero(x: Any) -> bool:
    """Return True if ``x`` is zero everywhere (a skipped optional term)."""
    return bool(np.all(np.asarray(x) == 0.0))


def _discount_and_annuity(rate: Any, n_periods: Any) -> tuple[Any, Any]:
    """Discount factor and annuity factor, aligning pandas inputs by label.

    Pure arithmetic, so two Series are matched on their labels (the
    ``np.where`` inside :func:`investval.tvm.annuity_present_value` pairs
    them by position). A zero rate gives an annuity factor of ``n``.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        discount = (1.0 + rate) ** -n_periods
        annuity = (1.0 - discount) / rate
    if not np.any(np.asarray(rate) == 0.0):
        return discount, annuity
    nonzero = rate != 0.0
    if is_pandas(annuity):
        if np.ndim(nonzero) == 0:
            # A single zero rate: the labels come from n_periods.
            return discount, n_periods * 1.0
        return discount, annuity.where(nonzero, n_periods)
    return discount, np.where(nonzero, annuity, n_periods)


def _aligned_vectors(
    values: list[Any], names: list[str]
) -> tuple[list[Any], pd.Index | None]:
    """Coerce per-firm or per-segment inputs to aligned 1-D float arrays.

    Pandas Series are aligned on their labels (all Series must carry the
    same labels); scalars are broadcast; ``None`` stays ``None``. Returns
    the arrays and the labels of the first Series (or ``None``).
    """
    index = None
    first = ""
    for value, name in zip(values, names, strict=True):
        if isinstance(value, pd.DataFrame):
            raise ValueError(f"{name} must be one-dimensional; got a DataFrame")
        if isinstance(value, pd.Series):
            if index is None:
                index, first = value.index, name
            elif len(value.index) != len(index) or set(value.index) != set(index):
                raise ValueError(
                    f"{first} and {name} must have the same labels; got "
                    f"{list(index)} and {list(value.index)}"
                )
    arrays: list[np.ndarray | None] = []
    for value, name in zip(values, names, strict=True):
        if value is None:
            arrays.append(None)
            continue
        if isinstance(value, pd.Series):
            arr = value.reindex(index).to_numpy(dtype=np.float64)
        else:
            try:
                arr = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{name} must be numeric") from exc
        if arr.ndim > 1:
            raise ValueError(f"{name} must be one-dimensional; got shape {arr.shape}")
        arrays.append(arr)
    lengths = {a.shape[0] for a in arrays if a is not None and a.ndim == 1}
    if len(lengths) > 1:
        given = [n for n, v in zip(names, values, strict=True) if v is not None]
        raise ValueError(
            f"{', '.join(given)} must have the same length; got lengths "
            f"{sorted(lengths)}"
        )
    n = lengths.pop() if lengths else 1
    out = [
        None if a is None else (np.full(n, a.item()) if a.ndim == 0 else a)
        for a in arrays
    ]
    return out, index


# ---------------------------------------------------------------------------
# Cost of equity
# ---------------------------------------------------------------------------


def capm_cost_of_equity(
    riskfree_rate: FloatLike, beta: FloatLike, equity_risk_premium: FloatLike
) -> Any:
    r"""Cost of equity from the capital asset pricing model.

    Parameters
    ----------
    riskfree_rate : float, array_like or pandas object
        Risk-free rate in the currency of the cash flows, as a decimal.
    beta : float, array_like or pandas object
        Levered (equity) beta.
    equity_risk_premium : float, array_like or pandas object
        Expected return of the market portfolio over the risk-free rate.

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_e = r_f + \beta \times ERP`.

    See Also
    --------
    lever_beta : Beta of equity for a given financial leverage.
    investval.risk.factor_model_expected_return : Several sources of market
        risk (arbitrage pricing and multi-factor models).
    investval.risk.composite_cost_of_equity : The CAPM plus a small-cap
        premium.

    Notes
    -----
    The book discusses, and treats with caution, adding a small-firm
    premium to the CAPM cost of equity (ch. 8, box on the small firm
    premium: 3.5 % + 1.2 x 5 % + 4 % = 13.5 %).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4 (the CAPM) and ch. 8 ("Cost of equity").

    Examples
    --------
    Consolidated Edison (book, illustration 13.1): a beta of 0.80, a
    risk-free rate of 3.5 % and an equity risk premium of 5 %:

    >>> from investval.cost_of_capital import capm_cost_of_equity
    >>> capm_cost_of_equity(0.035, beta=0.80, equity_risk_premium=0.05)
    0.075

    A Series of betas gives a Series of costs of equity:

    >>> import pandas as pd
    >>> betas = pd.Series({"KO": 0.6, "PEP": 0.55})
    >>> capm_cost_of_equity(0.035, betas, 0.05)
    KO     0.0650
    PEP    0.0625
    dtype: float64
    """
    rf, b, erp = prepare(riskfree_rate, beta, equity_risk_premium)
    return finalize(rf + b * erp)


# ---------------------------------------------------------------------------
# Regression betas
# ---------------------------------------------------------------------------


def jensens_alpha(
    intercept: FloatLike,
    beta: FloatLike,
    riskfree_rate: FloatLike,
    *,
    periods_per_year: float | None = None,
) -> Any:
    r"""Jensen's alpha: the intercept of a return regression less its CAPM value.

    In the regression :math:`R_j = a + b R_m` on raw (not excess) returns,
    the CAPM predicts an intercept of :math:`R_f (1 - \beta)`; the
    difference measures how much better or worse than expected, given its
    beta, the stock did over the regression period.

    Parameters
    ----------
    intercept : float, array_like or pandas object
        Intercept :math:`a` of the regression, per period (a monthly
        intercept for monthly returns).
    beta : float, array_like or pandas object
        Slope of the regression.
    riskfree_rate : float, array_like or pandas object
        Average risk-free rate per period over the regression period.
        Pass ``0.0`` for a regression on excess returns, whose intercept is
        Jensen's alpha itself.
    periods_per_year : float, optional
        If given, compound the per-period alpha to an annual excess return,
        :math:`(1 + \alpha)^{m} - 1` (``12`` for monthly regressions).

    Returns
    -------
    float, ndarray or pandas object
        :math:`\alpha = a - R_f (1 - \beta)`, per period or annualised.
        Positive values mean the stock beat the CAPM expectation.

    Raises
    ------
    ValueError
        If ``periods_per_year`` is not a positive number.

    See Also
    --------
    RegressionBeta : Estimates the intercept and slope from returns.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Historical market betas" (Jensen's alpha).
    .. [2] M. C. Jensen, "The performance of mutual funds in the period
       1945-1964", *Journal of Finance* 23(2), 1968.

    Examples
    --------
    Boeing, book illustration 8.1: a monthly intercept of 0.54 %, a beta of
    0.56 and a monthly risk-free rate of 0.4 % give 0.36 % a month:

    >>> from investval.cost_of_capital import jensens_alpha
    >>> round(jensens_alpha(0.0054, beta=0.56, riskfree_rate=0.004), 4)
    0.0036

    The book compounds its rounded monthly 0.36 % to 4.41 % a year:

    >>> round(jensens_alpha(0.0036, 1.0, 0.004, periods_per_year=12), 4)
    0.0441
    """
    a, b, rf = prepare(intercept, beta, riskfree_rate)
    alpha = a - rf * (1.0 - b)
    if periods_per_year is None:
        return finalize(alpha)
    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, numbers.Real)
        or not periods_per_year > 0
    ):
        raise ValueError(
            f"periods_per_year must be a positive number; got {periods_per_year!r}"
        )
    mask = domain_check(
        alpha <= -1.0, "Jensen's alpha per period must be greater than -1 to compound"
    )
    with np.errstate(invalid="ignore", over="ignore"):
        result = (1.0 + alpha) ** float(periods_per_year) - 1.0
    return finalize(apply_mask(result, mask))


def adjusted_beta(
    beta: FloatLike,
    *,
    weight: FloatLike = BLOOMBERG_RAW_BETA_WEIGHT,
    target_beta: FloatLike = 1.0,
) -> Any:
    r"""Regression beta pulled towards the average beta, as beta services adjust it.

    Betas tend to move towards one over time; services such as Bloomberg
    publish an *adjusted* beta that mixes the raw regression beta with one.
    The book finds the weights arbitrary but reproduces the adjustment.

    Parameters
    ----------
    beta : float, array_like or pandas object
        Raw regression beta.
    weight : float, array_like or pandas object, default 0.67
        Weight on the raw beta, between 0 and 1. The default is the
        Bloomberg weight printed on its beta screen for Boeing (book
        figure 8.2, ch. 8, data of April 2001; the same weights for all
        stocks). Blume (1975) estimated similar weights.
    target_beta : float, array_like or pandas object, default 1.0
        Beta towards which the raw beta is pulled: one, the average beta of
        the market (an industry average is a common alternative).

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_{adj} = w \beta + (1 - w) \beta_{target}`.

    See Also
    --------
    RegressionBeta : The raw beta.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Historical market betas" (betas from services).
    .. [2] M. E. Blume, "Betas and their regression tendencies", *Journal
       of Finance* 30(3), 1975.

    Examples
    --------
    Boeing's raw Bloomberg beta of 0.57 becomes 0.71 (book figure 8.2):

    >>> from investval.cost_of_capital import adjusted_beta
    >>> round(adjusted_beta(0.57), 2)
    0.71
    """
    b, w, target = prepare(beta, weight, target_beta)
    mask = domain_check((w < 0.0) | (w > 1.0), "weight must be between 0 and 1")
    result = w * b + (1.0 - w) * target
    return finalize(apply_mask(result, mask))


def _lagged_design(market: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Market returns shifted by each offset; NaN where out of range."""
    n = market.shape[0]
    design = np.full((n, offsets.size), np.nan)
    for j, offset in enumerate(int(o) for o in offsets):
        if abs(offset) >= n:
            continue
        if offset >= 0:
            design[: n - offset, j] = market[offset:]
        else:
            design[-offset:, j] = market[: n + offset]
    return design


def _r_squared(
    y: np.ndarray, fitted: np.ndarray, weights: np.ndarray | None, *, clip: bool
) -> float:
    """Coefficient of determination, with the convention of RegressorMixin."""
    w = np.ones_like(y) if weights is None else weights
    ss_res = float(np.sum(w * (y - fitted) ** 2))
    ss_tot = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
    if np.ptp(y) == 0.0 or ss_tot == 0.0:
        # A constant asset return: 1 for a perfect fit, 0 otherwise.
        return 1.0 if np.allclose(y, fitted) else 0.0
    r2 = 1.0 - ss_res / ss_tot
    # In-sample OLS with an intercept gives R-squared in [0, 1]; clip the
    # rounding error. Out of sample (score) it may be negative.
    return min(max(r2, 0.0), 1.0) if clip else r2


def _regression(design: np.ndarray, target: np.ndarray, label: Any) -> dict[str, Any]:
    """OLS of ``target`` on a constant and ``design``; beta = sum of slopes."""
    valid = np.isfinite(target) & np.all(np.isfinite(design), axis=1)
    z, y = design[valid], target[valid]
    n, p = z.shape
    who = "" if label is None else f"asset {label!r}: "
    if n < p + 2:
        raise ValueError(
            f"{who}the regression needs at least {p + 2} periods with returns "
            f"for both the market and the asset; got {n}"
        )
    if np.any(np.ptp(z, axis=0) == 0.0):
        raise ValueError(f"{who}market returns have zero variance; beta is undefined")
    zc = np.column_stack([np.ones(n), z])
    coef, *_ = np.linalg.lstsq(zc, y, rcond=None)
    fitted = zc @ coef
    dof = n - p - 1
    s2 = float(np.sum((y - fitted) ** 2)) / dof
    cov = s2 * np.linalg.inv(zc.T @ zc)
    ones = np.ones(p)
    return {
        "beta": float(coef[1:].sum()),
        "alpha": float(coef[0]),
        "r2": _r_squared(y, fitted, None, clip=True),
        "beta_stderr": float(np.sqrt(max(ones @ cov[1:, 1:] @ ones, 0.0))),
        "alpha_stderr": float(np.sqrt(max(cov[0, 0], 0.0))),
        "residual_std": float(np.sqrt(s2)),
        "n_observations": int(n),
        "lag_betas": coef[1:].copy(),
    }


def _market_vector(X: Any) -> tuple[np.ndarray, pd.Index | None, list[str] | None]:
    """Validate the market returns: one index, 1-D or a single column."""
    names = None
    if isinstance(X, pd.DataFrame):
        if X.shape[1] != 1:
            raise ValueError(
                "RegressionBeta regresses on one market index: X must be 1-D "
                f"or have one column; got {X.shape[1]} columns"
            )
        if all(isinstance(c, str) for c in X.columns):
            names = [str(c) for c in X.columns]
        return X.iloc[:, 0].to_numpy(dtype=np.float64), X.index, names
    if isinstance(X, pd.Series):
        return X.to_numpy(dtype=np.float64), X.index, names
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(
            "RegressionBeta regresses on one market index: X must be 1-D or "
            f"have one column; got shape {arr.shape}"
        )
    return arr, None, names


@dataclass
class _Returns:
    """Market and asset returns on a common, time-ordered set of periods."""

    market: np.ndarray
    assets: np.ndarray
    index: pd.Index | None
    order: np.ndarray | None
    feature_names: list[str] | None
    single: bool
    asset_names: pd.Index | None
    y_name: Any
    labelled: bool


def _align_returns(X: Any, y: Any) -> _Returns:
    """Put the asset returns on the market's periods, oldest first.

    Two pandas inputs are aligned on the market's index (periods missing for
    an asset become NaN, so lags are taken by date, not by row); otherwise
    the lengths must agree. A DatetimeIndex is sorted.
    """
    market, index, names = _market_vector(X)
    single = not (isinstance(y, pd.DataFrame) or (not is_pandas(y) and np.ndim(y) == 2))
    y_name = y.name if isinstance(y, pd.Series) else None
    asset_names = None
    if is_pandas(y):
        frame = y.to_frame() if isinstance(y, pd.Series) else y
        if not single:
            asset_names = frame.columns
        if index is not None:
            if index.intersection(frame.index).empty:
                raise ValueError(
                    "X and y share no index labels; align the market and asset "
                    "returns on the same periods or pass arrays"
                )
            frame = frame.reindex(index)
        elif len(frame) != market.shape[0]:
            raise ValueError(
                "X and y must have the same number of observations; got "
                f"{market.shape[0]} and {len(frame)}"
            )
        else:
            index = frame.index
        assets = frame.to_numpy(dtype=np.float64)
    else:
        assets = np.asarray(y, dtype=np.float64)
        if assets.ndim == 1:
            assets = assets[:, None]
        if assets.ndim != 2:
            raise ValueError(f"y must be 1-D or 2-D; got shape {assets.shape}")
        if assets.shape[0] != market.shape[0]:
            raise ValueError(
                "X and y must have the same number of observations; got "
                f"{market.shape[0]} and {assets.shape[0]}"
            )
    order = None
    if isinstance(index, pd.DatetimeIndex) and not index.is_monotonic_increasing:
        order = np.argsort(index.to_numpy(), kind="stable")
        market, assets, index = market[order], assets[order], index[order]
    return _Returns(
        market=market,
        assets=assets,
        index=index,
        order=order,
        feature_names=names,
        single=single,
        asset_names=asset_names,
        y_name=y_name,
        labelled=is_pandas(X) or is_pandas(y),
    )


class RegressionBeta(RegressorMixin, BaseEstimator):
    r"""Historical (regression) beta of one or several assets.

    Fits the market model :math:`R_j = a + b R_m` by ordinary least squares,
    the standard way to estimate a beta from past returns (ch. 8). The
    slope is the beta, the intercept compared with :math:`R_f (1 - \beta)`
    gives Jensen's alpha, the R-squared is the share of the asset's
    variance explained by the market (its systematic risk) and the standard
    error measures how precise the beta is.

    The choices that the book shows to move a regression beta - the market
    index, the length of the period and the return interval - are explicit:
    the index is the ``X`` you pass, the period and the interval are
    hyper-parameters. The same regression on changes in earnings instead of
    returns gives an *accounting beta* (illustration 8.8); on returns of a
    country's government bond, the country risk exposure *lambda*.

    Parameters
    ----------
    method : {"ols", "dimson"}, default "ols"
        ``"ols"`` regresses on contemporaneous market returns.
        ``"dimson"`` adds ``n_lags`` lagged and leading market returns and
        sums the slopes (Dimson, 1979), which reduces the downward bias of
        betas of thinly traded stocks (the non-trading bias the book
        mentions for daily returns and small markets).
    n_lags : int, default 1
        Number of lagged and of leading market returns for
        ``method="dimson"``; ignored by ``"ols"``.
    return_interval : str or pandas.DateOffset, optional
        Compound the returns to this interval before the regression, for
        example ``"W"`` (weekly) or ``"ME"`` (monthly) from daily returns.
        An interval counts for an asset only if the asset and the market
        have a return on every period in it. Requires returns indexed by a
        :class:`pandas.DatetimeIndex`; applies to :meth:`predict` and
        :meth:`score` too. ``None`` uses the returns as given.
    n_years : float, optional
        Estimate on the last ``n_years`` of data only, counted in whole
        calendar months back from the last date (``round(12 * n_years)``
        months, the last one possibly partial). The book's examples use
        five years of monthly returns; Bloomberg uses two years. Requires a
        :class:`pandas.DatetimeIndex`. ``None`` uses all observations.

    Attributes
    ----------
    beta_ : float, ndarray or pandas.Series
        Slope of the regression (the sum of the slopes for ``"dimson"``):
        a float for one asset, one value per asset otherwise.
    alpha_ : float, ndarray or pandas.Series
        Intercept, per return interval.
    r2_ : float, ndarray or pandas.Series
        Coefficient of determination: the share of the asset's variance
        explained by the market; ``1 - r2_`` is firm-specific risk.
    beta_stderr_ : float, ndarray or pandas.Series
        Standard error of the beta.
    alpha_stderr_ : float, ndarray or pandas.Series
        Standard error of the intercept.
    residual_std_ : float, ndarray or pandas.Series
        Standard deviation of the residuals (with ``n - k - 1`` degrees of
        freedom).
    n_observations_ : int, ndarray or pandas.Series
        Number of periods used for each asset; periods without a return for
        the asset or the market are dropped asset by asset.
    lag_betas_ : ndarray, pandas.Series or pandas.DataFrame
        Only for ``method="dimson"``: the slope on the market return of
        each offset ``-n_lags .. n_lags`` (negative offsets are past market
        returns).
    n_features_in_ : int
        Always 1: the market index.
    feature_names_in_ : ndarray of str
        Name of the market column, when ``X`` is a DataFrame.

    See Also
    --------
    jensens_alpha : Performance measure from the intercept.
    adjusted_beta : Beta adjusted towards one.
    bottom_up_beta : The book's preferred alternative to regression betas.

    Notes
    -----
    Regression betas are noisy: the book shows a standard error of 0.23 on
    Boeing's beta of 0.56, typical of US stocks, and warns that a narrow
    index dominated by a few firms (Nokia on the Helsinki exchange) gives
    small standard errors and meaningless betas. Averaging the betas of
    many comparable firms (:func:`comparables_unlevered_beta`) divides the
    standard error by the square root of their number
    (:func:`bottom_up_beta_standard_error`).

    When ``X`` and ``y`` are both pandas objects, the asset returns are
    aligned on the market's index: an asset period missing from ``y``
    becomes a missing return, so Dimson lags are taken by date. Every asset
    needs at least ``2 * n_lags + 3`` usable periods.

    For a regression on excess returns, subtract the risk-free rate from
    both series before fitting; the intercept is then Jensen's alpha
    itself (``jensens_alpha(0.0)``).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Historical market betas" and "Accounting betas".
    .. [2] E. Dimson, "Risk measurement when shares are subject to
       infrequent trading", *Journal of Financial Economics* 7(2), 1979.

    Examples
    --------
    Accounting beta of Boeing's defense business (book illustration 8.8):
    changes in its earnings regressed on changes in S&P 500 earnings,
    1980-1994:

    >>> import numpy as np
    >>> from investval.cost_of_capital import RegressionBeta
    >>> sp500 = [-2.10, -6.70, -45.50, 37.70, 41.80, -11.80, 7.00, 41.50]
    >>> sp500 += [41.80, 2.60, -18.00, -47.40, 64.50, 20.00, 25.30]
    >>> defense = [-12.70, -35.56, 27.59, 159.36, 13.11, -26.81, -16.83]
    >>> defense += [20.24, 18.81, -29.70, -40.00, -35.00, 10.00, -7.00, 11.00]
    >>> est = RegressionBeta().fit(np.array(sp500) / 100, np.array(defense) / 100)
    >>> round(est.beta_, 2), round(est.alpha_, 2)
    (0.65, -0.03)
    >>> low, high = est.beta_interval(2.0)
    >>> round(low, 2), round(high, 2)
    (-0.09, 1.39)
    """

    def __init__(
        self,
        *,
        method: str = "ols",
        n_lags: int = 1,
        return_interval: Any = None,
        n_years: float | None = None,
    ) -> None:
        self.method = method
        self.n_lags = n_lags
        self.return_interval = return_interval
        self.n_years = n_years

    def _check_hyper_parameters(self) -> int:
        check_option(self.method, "method", ("ols", "dimson"))
        if self.n_years is not None and (
            isinstance(self.n_years, bool)
            or not isinstance(self.n_years, numbers.Real)
            or not self.n_years > 0
        ):
            raise ValueError(
                f"n_years must be a positive number of years; got {self.n_years!r}"
            )
        if self.method == "ols":
            return 0
        lags = self.n_lags
        if isinstance(lags, bool) or not isinstance(lags, numbers.Integral) or lags < 0:
            raise ValueError(f"n_lags must be a non-negative integer; got {lags!r}")
        return int(lags)

    def fit(self, X: Any, y: Any) -> RegressionBeta:
        """Estimate the regression from market and asset returns.

        Parameters
        ----------
        X : array_like of shape (n_periods,) or (n_periods, 1), pandas.Series or pandas.DataFrame
            Returns of the market index, one per period (decimals). The
            choice of index is the choice of ``X``: the local index for a
            local investor, a global index for a globally diversified one.
        y : array_like of shape (n_periods,) or (n_periods, n_assets), pandas.Series or pandas.DataFrame
            Returns of the asset, or of several assets (one per column).
            When ``X`` and ``y`` are both pandas objects, ``y`` is aligned
            on the index of ``X``; otherwise they must have the same length.

        Returns
        -------
        self : RegressionBeta
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``X`` has more than one column, the lengths differ or the
            indexes share no label, an asset has too few periods (the
            message names it), the market returns are constant, or
            ``return_interval`` or ``n_years`` is set without a
            DatetimeIndex.
        """
        lags = self._check_hyper_parameters()
        data = _align_returns(X, y)
        market, assets, _ = self._resample(
            data.market, data.assets, data.index, window=True
        )
        offsets = np.arange(-lags, lags + 1)
        design = _lagged_design(market, offsets)
        n_assets = assets.shape[1]
        if data.single:
            labels: list[Any] = [None]
        elif data.asset_names is not None:
            labels = list(data.asset_names)
        else:
            labels = list(range(n_assets))
        fits = [_regression(design, assets[:, j], labels[j]) for j in range(n_assets)]
        self._store(fits, data.single, data.asset_names, offsets, data.labelled)
        self.n_features_in_ = 1
        if data.feature_names is not None:
            self.feature_names_in_ = np.asarray(data.feature_names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")
        self._single = data.single
        self._asset_names = data.asset_names
        self._y_name = data.y_name
        self._offsets = offsets
        self._alphas = np.array([f["alpha"] for f in fits])
        self._slopes = np.vstack([f["lag_betas"] for f in fits])
        return self

    def _resample(
        self,
        market: np.ndarray,
        assets: np.ndarray,
        index: pd.Index | None,
        *,
        window: bool,
    ) -> tuple[np.ndarray, np.ndarray, pd.Index | None]:
        use_window = window and self.n_years is not None
        if self.return_interval is None and not use_window:
            return market, assets, index
        if not isinstance(index, pd.DatetimeIndex):
            raise ValueError(
                "return_interval and n_years require returns indexed by a "
                "pandas DatetimeIndex"
            )
        frame = pd.DataFrame(np.column_stack([market, assets]), index=index)
        if use_window:
            months = max(round(12 * float(self.n_years)), 1)  # type: ignore[arg-type]
            dates = pd.DatetimeIndex(frame.index)
            month_number = np.asarray(dates.year * 12 + dates.month)
            frame = frame.loc[month_number > month_number.max() - months]
        if self.return_interval is not None:
            rule = self.return_interval
            compounded = (1.0 + frame).resample(rule).prod(min_count=1) - 1.0
            complete = (
                frame.notna()
                .resample(rule)
                .sum()
                .eq(frame.resample(rule).size(), axis=0)
            )
            frame = compounded.where(complete)
        values = frame.to_numpy(dtype=np.float64)
        return values[:, 0], values[:, 1:], frame.index

    def _store(
        self,
        fits: list[dict[str, Any]],
        single: bool,
        asset_names: pd.Index | None,
        offsets: np.ndarray,
        labelled: bool,
    ) -> None:
        def collect(key: str) -> Any:
            values = [f[key] for f in fits]
            if single:
                return values[0]
            arr = np.asarray(values)
            return arr if asset_names is None else pd.Series(arr, index=asset_names)

        self.beta_ = collect("beta")
        self.alpha_ = collect("alpha")
        self.r2_ = collect("r2")
        self.beta_stderr_ = collect("beta_stderr")
        self.alpha_stderr_ = collect("alpha_stderr")
        self.residual_std_ = collect("residual_std")
        self.n_observations_ = collect("n_observations")
        if self.method == "ols":
            if hasattr(self, "lag_betas_"):
                delattr(self, "lag_betas_")
            return
        stacked = np.vstack([f["lag_betas"] for f in fits])
        lag_betas: Any
        if single:
            lag_betas = (
                pd.Series(stacked[0], index=offsets, name="lag_beta")
                if labelled
                else stacked[0]
            )
        elif asset_names is not None:
            lag_betas = pd.DataFrame(stacked, index=asset_names, columns=offsets)
        else:
            lag_betas = stacked
        self.lag_betas_ = lag_betas

    def predict(self, X: Any) -> Any:
        r"""Asset returns predicted by the fitted regression.

        Parameters
        ----------
        X : array_like of shape (n_periods,) or (n_periods, 1), pandas.Series or pandas.DataFrame
            Market returns, compounded to ``return_interval`` first when it
            is set (``X`` then needs a DatetimeIndex).

        Returns
        -------
        ndarray, pandas.Series or pandas.DataFrame
            :math:`\hat R_j = a + b R_m`; for ``method="dimson"``,
            :math:`a + \sum_k b_k R_{m,t+k}`, missing for the first and last
            ``n_lags`` periods. One column per asset when the estimator was
            fitted on several assets. Pandas in, pandas out.
        """
        check_is_fitted(self)
        market, index, _ = _market_vector(X)
        if isinstance(index, pd.DatetimeIndex) and not index.is_monotonic_increasing:
            order = np.argsort(index.to_numpy(), kind="stable")
            market, index = market[order], index[order]
        market, _, index = self._resample(
            market, np.empty((market.shape[0], 0)), index, window=False
        )
        design = _lagged_design(market, self._offsets)
        pred = self._alphas[None, :] + design @ self._slopes.T
        if self._single:
            if index is not None:
                return pd.Series(pred[:, 0], index=index, name=self._y_name)
            return pred[:, 0]
        if index is not None:
            return pd.DataFrame(pred, index=index, columns=self._asset_names)
        return pred

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Coefficient of determination of the fitted regression on ``(X, y)``.

        The data go through the same alignment, return interval and lag
        structure as in :meth:`fit` (not the ``n_years`` window), so on the
        training data the score equals ``r2_``. Periods with a missing
        return are skipped.

        Parameters
        ----------
        X : array_like, pandas.Series or pandas.DataFrame
            Market returns.
        y : array_like, pandas.Series or pandas.DataFrame
            Asset returns, with the assets of :meth:`fit`.
        sample_weight : array_like of shape (n_periods,), optional
            One weight per row of ``X``; not allowed with
            ``return_interval``.

        Returns
        -------
        float
            :math:`R^2`, averaged over the assets.
        """
        check_is_fitted(self)
        data = _align_returns(X, y)
        weights = None
        if sample_weight is not None:
            if self.return_interval is not None:
                raise ValueError(
                    "sample_weight cannot be combined with return_interval"
                )
            weights = np.asarray(sample_weight, dtype=np.float64)
            if weights.shape != data.market.shape:
                raise ValueError("sample_weight must have one weight per row of X")
            if data.order is not None:
                weights = weights[data.order]
        market, assets, _ = self._resample(
            data.market, data.assets, data.index, window=False
        )
        if assets.shape[1] != self._slopes.shape[0]:
            raise ValueError(
                f"y has {assets.shape[1]} assets; the estimator was fitted on "
                f"{self._slopes.shape[0]}"
            )
        if data.asset_names is not None and self._asset_names is not None:
            if set(data.asset_names) != set(self._asset_names):
                raise ValueError("y must have the assets (columns) used in fit")
            positions = [list(data.asset_names).index(a) for a in self._asset_names]
            assets = assets[:, positions]
        design = _lagged_design(market, self._offsets)
        scores = []
        for j in range(assets.shape[1]):
            valid = np.isfinite(assets[:, j]) & np.all(np.isfinite(design), axis=1)
            if weights is not None:
                valid &= np.isfinite(weights)
            if not valid.any():
                scores.append(float("nan"))
                continue
            fitted = self._alphas[j] + design[valid] @ self._slopes[j]
            w = None if weights is None else weights[valid]
            scores.append(_r_squared(assets[valid, j], fitted, w, clip=False))
        return float(np.mean(scores))

    def jensens_alpha(
        self, riskfree_rate: FloatLike, *, periods_per_year: float | None = None
    ) -> Any:
        """Jensen's alpha of the fitted regression.

        Parameters
        ----------
        riskfree_rate : float, array_like or pandas object
            Average risk-free rate per return interval over the regression
            period (``0.0`` if the regression used excess returns).
        periods_per_year : float, optional
            Compound the result to an annual figure.

        Returns
        -------
        float, ndarray or pandas.Series
            ``alpha_ - riskfree_rate * (1 - beta_)``; see
            :func:`jensens_alpha`.
        """
        check_is_fitted(self)
        return jensens_alpha(
            self.alpha_, self.beta_, riskfree_rate, periods_per_year=periods_per_year
        )

    def beta_interval(self, n_std: float = 1.0) -> tuple[Any, Any]:
        """Range of the true beta: the estimate plus and minus standard errors.

        Parameters
        ----------
        n_std : float, default 1.0
            Number of standard errors on each side. The book reads one
            standard error as a 67 % and two as a 95 % confidence range.

        Returns
        -------
        tuple
            ``(beta_ - n_std * beta_stderr_, beta_ + n_std * beta_stderr_)``.
        """
        check_is_fitted(self)
        return (
            self.beta_ - n_std * self.beta_stderr_,
            self.beta_ + n_std * self.beta_stderr_,
        )


# ---------------------------------------------------------------------------
# Fundamental betas: financial and operating leverage
# ---------------------------------------------------------------------------


def lever_beta(
    unlevered_beta: FloatLike,
    debt_to_equity: FloatLike,
    tax_rate: FloatLike,
    *,
    debt_beta: FloatLike = 0.0,
) -> Any:
    r"""Levered (equity) beta from the beta of the business (Hamada).

    Parameters
    ----------
    unlevered_beta : float, array_like or pandas object
        Beta of the firm's operating assets, as if it had no debt.
    debt_to_equity : float, array_like or pandas object
        Market value of debt divided by market value of equity. A negative
        value (net debt when cash exceeds debt) is allowed.
    tax_rate : float, array_like or pandas object
        Marginal tax rate, as a decimal. ``0.0`` gives the variant without
        tax effects, :math:`\beta_L = \beta_U (1 + D/E)`.
    debt_beta : float, array_like or pandas object, default 0.0
        Beta of the debt, for debt that bears market risk.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_L = \beta_U \, [1 + (1 - t) D/E] - \beta_D (1 - t) D/E`.

    See Also
    --------
    unlever_beta : The inverse operation.

    Notes
    -----
    With the default ``debt_beta=0`` the formula assumes that debt bears no
    market risk and that the tax benefit of debt is certain; the book gives
    the two variants in a footnote to the Hamada formula.

    The inputs are not checked: a net debt so negative that
    :math:`1 + (1 - t) D/E \le 0` gives a meaningless (zero or negative)
    beta here, while :func:`unlever_beta` rejects it.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Determinants of betas: financial leverage".
    .. [2] R. S. Hamada, "The effect of the firm's capital structure on the
       systematic risk of common stocks", *Journal of Finance* 27(2), 1972.

    Examples
    --------
    >>> from investval.cost_of_capital import lever_beta
    >>> round(lever_beta(1.0, debt_to_equity=0.5, tax_rate=0.40), 4)
    1.3

    Boeing, book illustration 8.3: an unlevered beta of 0.51 relevered at a
    debt-to-equity ratio of 10 % and a 35 % tax rate:

    >>> round(lever_beta(0.51, 0.10, 0.35), 3)
    0.543
    """
    bu, de, t, bd = prepare(unlevered_beta, debt_to_equity, tax_rate, debt_beta)
    levered = bu * (1.0 + (1.0 - t) * de)
    if not _is_zero(bd):
        levered = levered - bd * (1.0 - t) * de
    return finalize(levered)


def unlever_beta(
    levered_beta: FloatLike,
    debt_to_equity: FloatLike,
    tax_rate: FloatLike,
    *,
    debt_beta: FloatLike = 0.0,
) -> Any:
    r"""Unlevered beta (beta of the business) from an equity beta (Hamada).

    Parameters
    ----------
    levered_beta : float, array_like or pandas object
        Beta of the firm's equity, for example a regression beta.
    debt_to_equity : float, array_like or pandas object
        Market value of debt divided by market value of equity. For a
        regression beta, use the average ratio over the regression period.
    tax_rate : float, array_like or pandas object
        Marginal tax rate, as a decimal.
    debt_beta : float, array_like or pandas object, default 0.0
        Beta of the debt.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_U = [\beta_L + \beta_D (1 - t) D/E] / [1 + (1 - t) D/E]`.

    Raises
    ------
    ValueError
        If :math:`1 + (1 - t) D/E` is not positive and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    lever_beta : The inverse operation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Determinants of betas: financial leverage".

    Examples
    --------
    >>> from investval.cost_of_capital import unlever_beta
    >>> round(unlever_beta(1.3, debt_to_equity=0.5, tax_rate=0.40), 4)
    1.0

    Boeing, book illustration 8.3: a regression beta of 0.56 at an average
    debt-to-equity ratio of 15.56 % and a 35 % tax rate:

    >>> round(unlever_beta(0.56, 0.1556, 0.35), 2)
    0.51
    """
    bl, de, t, bd = prepare(levered_beta, debt_to_equity, tax_rate, debt_beta)
    denominator = 1.0 + (1.0 - t) * de
    mask = domain_check(
        denominator <= 0.0, "1 + (1 - tax_rate) * debt_to_equity must be positive"
    )
    numerator = bl if _is_zero(bd) else bl + bd * (1.0 - t) * de
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    return finalize(apply_mask(result, mask))


def degree_of_operating_leverage(
    ebit_growth: FloatLike, revenue_growth: FloatLike
) -> Any:
    r"""Degree of operating leverage: change in operating income per change in sales.

    Operating leverage - the weight of fixed costs in total costs - makes
    operating income more volatile than revenue and raises beta. An
    outsider who cannot split costs into fixed and variable can measure it
    from the response of operating income to changes in sales.

    Parameters
    ----------
    ebit_growth : float, array_like or pandas object
        Percentage change in operating income, as a decimal.
    revenue_growth : float, array_like or pandas object
        Percentage change in revenue over the same period; must be
        non-zero.

    Returns
    -------
    float, ndarray or pandas object
        :math:`DOL = \%\Delta EBIT / \%\Delta \text{revenue}`.

    See Also
    --------
    remove_operating_leverage : Beta of a business without the effect of
        fixed costs.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Determinants of betas: degree of operating leverage".

    Examples
    --------
    Operating income up 32 % on revenue up 25 % (book, ch. 8, question 9,
    SynerCorp):

    >>> from investval.cost_of_capital import degree_of_operating_leverage
    >>> degree_of_operating_leverage(0.32, revenue_growth=0.25)
    1.28
    """
    g_ebit, g_revenue = prepare(ebit_growth, revenue_growth)
    mask = domain_check(g_revenue == 0.0, "revenue_growth must be non-zero")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = g_ebit / g_revenue
    return finalize(apply_mask(result, mask))


def remove_operating_leverage(
    unlevered_beta: FloatLike, fixed_to_variable: FloatLike
) -> Any:
    r"""Beta of a business stripped of the effect of operating leverage.

    Comparable firms with heavier fixed costs have higher unlevered betas.
    Dividing their unlevered beta by one plus the ratio of fixed to
    variable costs gives a "pure" business beta that can be relevered for
    the cost structure of the firm being valued, the way the Hamada
    formula handles financial leverage (taxes play no role here).

    Parameters
    ----------
    unlevered_beta : float, array_like or pandas object
        Unlevered beta, for example the average of comparable firms.
    fixed_to_variable : float, array_like or pandas object
        Fixed costs divided by variable costs of the same firms (the book
        uses SG&A over other operating expenses); non-negative.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_{business} = \beta_U / (1 + F/V)`.

    See Also
    --------
    add_operating_leverage : The inverse operation.
    degree_of_operating_leverage : A measure of operating leverage from
        operating income and sales.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Bottom-up betas" (controlling for differences in operating
       leverage) and illustration 8.4.

    Examples
    --------
    Footwear firms, book illustration 8.4: an unlevered beta of 0.5081 and
    average fixed-to-variable costs of 42.08 %:

    >>> from investval.cost_of_capital import remove_operating_leverage
    >>> round(remove_operating_leverage(0.5081, 0.4208), 4)
    0.3576
    """
    bu, fv = prepare(unlevered_beta, fixed_to_variable)
    mask = domain_check(fv < 0.0, "fixed_to_variable must be non-negative")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = bu / (1.0 + fv)
    return finalize(apply_mask(result, mask))


def add_operating_leverage(
    business_beta: FloatLike, fixed_to_variable: FloatLike
) -> Any:
    r"""Unlevered beta of a firm from a business beta and its cost structure.

    Parameters
    ----------
    business_beta : float, array_like or pandas object
        Beta of the business without operating leverage, from
        :func:`remove_operating_leverage`.
    fixed_to_variable : float, array_like or pandas object
        Fixed costs divided by variable costs of the firm; non-negative.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_U = \beta_{business} (1 + F/V)`.

    See Also
    --------
    remove_operating_leverage : The inverse operation.
    lever_beta : Add financial leverage next.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Bottom-up betas" and illustration 8.4.

    Examples
    --------
    Vans Shoes, book illustration 8.4: business beta 0.3576 and Vans'
    fixed-to-variable costs of 31.16 %:

    >>> from investval.cost_of_capital import add_operating_leverage
    >>> round(add_operating_leverage(0.3576, 0.3116), 4)
    0.469
    """
    bb, fv = prepare(business_beta, fixed_to_variable)
    mask = domain_check(fv < 0.0, "fixed_to_variable must be non-negative")
    result = bb * (1.0 + fv)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Bottom-up betas
# ---------------------------------------------------------------------------


def cash_adjusted_beta(unlevered_beta: FloatLike, cash_to_value: FloatLike) -> Any:
    r"""Unlevered beta of the operating business, net of the cash it holds.

    The unlevered beta of comparable firms describes firms that hold cash,
    and cash has a beta close to zero. Treating that beta as a
    value-weighted average of a business beta and a zero beta on cash gives
    the beta of the business alone.

    Parameters
    ----------
    unlevered_beta : float, array_like or pandas object
        Unlevered beta of the comparable firms (or of a firm).
    cash_to_value : float, array_like or pandas object
        Cash as a share of firm value (enterprise value plus cash), in
        :math:`[0, 1)`.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_{business} = \beta_U / (1 - \text{cash}/\text{value})`.

    See Also
    --------
    comparables_unlevered_beta : Takes ``cash_to_value`` directly.
    bottom_up_beta : Adds the cash of the firm back as a zero-beta asset.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, box "Cash and betas".

    Examples
    --------
    An unlevered sector beta of 1.00 for entertainment firms holding 10 %
    of their value in cash (book, ch. 8, box "Cash and betas"):

    >>> from investval.cost_of_capital import cash_adjusted_beta
    >>> round(cash_adjusted_beta(1.00, cash_to_value=0.10), 2)
    1.11
    """
    bu, c = prepare(unlevered_beta, cash_to_value)
    mask = domain_check((c < 0.0) | (c >= 1.0), "cash_to_value must be in [0, 1)")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = bu / (1.0 - c)
    return finalize(apply_mask(result, mask))


def comparables_unlevered_beta(
    betas: Any,
    debt_to_equity: Any,
    tax_rate: Any,
    *,
    average: str = "mean",
    weights: Any = None,
    unlever_each: bool = False,
    cash_to_value: Any = None,
) -> float:
    r"""Unlevered beta of a business from the betas of comparable firms.

    Step 3 of the bottom-up beta (ch. 8): average the regression betas of
    publicly traded firms in the business and unlever the average with the
    average debt-to-equity ratio. Averaging many noisy betas gives a much
    more precise estimate than any single regression.

    Parameters
    ----------
    betas : array_like or pandas.Series
        Regression betas of the comparable firms.
    debt_to_equity : array_like or pandas.Series
        Their market debt-to-equity ratios.
    tax_rate : float, array_like or pandas.Series
        Their tax rates (one rate for all, or one per firm).
    average : {"mean", "median"}, default "mean"
        How to average across firms. The book prefers the simple mean,
        which minimises the standard error, and the median when the data
        have large outliers.
    weights : array_like or pandas.Series, optional
        Weights for a weighted mean, typically market values. The book
        warns that value weights let a few large firms dominate and undo
        the gain in precision. Only with ``average="mean"``.
    unlever_each : bool, default False
        If False (the book's preference), unlever the average beta with the
        average debt-to-equity ratio and tax rate, which tends to offset
        errors in individual betas. If True, unlever each firm's beta and
        average the results.
    cash_to_value : float, array_like or pandas.Series, optional
        Cash as a share of firm value of the comparables (averaged the same
        way). When given, the result is corrected for cash with
        :func:`cash_adjusted_beta`.

    Returns
    -------
    float
        Unlevered beta of the business (cash-adjusted if
        ``cash_to_value`` is given).

    Raises
    ------
    ValueError
        If the inputs have different lengths or labels, or the options are
        inconsistent.

    See Also
    --------
    bottom_up_beta : Weights the business betas of a multi-business firm.
    remove_operating_leverage : Control for differences in fixed costs.

    Notes
    -----
    .. math::

        \beta_U = \frac{\bar\beta}{1 + (1 - \bar t)\,\overline{D/E}}

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Bottom-up betas" (step 3 and "Calculation details").

    Examples
    --------
    Cement firms worldwide, book illustration 8.6: average beta 0.99,
    debt-to-equity 27.06 %, tax rate 34.2 %:

    >>> from investval.cost_of_capital import comparables_unlevered_beta
    >>> round(comparables_unlevered_beta([0.99], [0.2706], 0.342), 2)
    0.84
    """
    check_option(average, "average", ("mean", "median"))
    if weights is not None and average != "mean":
        raise ValueError("weights apply only to average='mean'")
    (b, de, t, cash, w), _ = _aligned_vectors(
        [betas, debt_to_equity, tax_rate, cash_to_value, weights],
        ["betas", "debt_to_equity", "tax_rate", "cash_to_value", "weights"],
    )
    if b.size == 0:
        raise ValueError("at least one comparable firm is needed")
    invalid = False
    if w is not None:
        invalid = (
            domain_check(np.any(w < 0.0), "weights must be non-negative") is not None
        )
        invalid = invalid or (
            domain_check(np.sum(w) <= 0.0, "weights must have a positive sum")
            is not None
        )
    if invalid:
        return float("nan")

    def avg(x: np.ndarray) -> float:
        if average == "median":
            return float(np.median(x))
        return float(np.average(x, weights=w))

    if unlever_each:
        unlevered = avg(np.asarray(unlever_beta(b, de, t), dtype=np.float64))
    else:
        unlevered = float(unlever_beta(avg(b), avg(de), avg(t)))
    if cash is not None:
        unlevered = float(cash_adjusted_beta(unlevered, avg(cash)))
    return unlevered


@dataclass(frozen=True, repr=False)
class BottomUpBetaResult(Result):
    """Outcome of :func:`bottom_up_beta`.

    Attributes
    ----------
    levered_beta : float, ndarray or pandas object
        Beta of equity for the operating assets: ``unlevered_beta`` levered
        at the firm's debt-to-equity ratio. Use it for the cost of equity
        that discounts operating cash flows.
    unlevered_beta : float
        Value-weighted average of the unlevered betas of the businesses
        (the bottom-up unlevered beta).
    levered_beta_with_cash : float, ndarray or pandas object
        Beta of equity in all the firm's assets, cash included: comparable
        with a regression beta of the stock.
    unlevered_beta_with_cash : float
        Unlevered beta of all assets, with cash as a zero-beta asset.
    weights : ndarray or pandas.Series
        Share of each business in the value of the operating assets.
    """

    levered_beta: Any
    unlevered_beta: float
    levered_beta_with_cash: Any
    unlevered_beta_with_cash: float
    weights: Any


def bottom_up_beta(
    unlevered_betas: Any,
    values: Any,
    debt_to_equity: FloatLike,
    tax_rate: FloatLike,
    *,
    cash: float = 0.0,
) -> BottomUpBetaResult:
    r"""Bottom-up beta of a firm from the unlevered betas of its businesses.

    Steps 4 and 5 of the bottom-up beta (ch. 8): weight the unlevered beta
    of each business the firm is in by the value of the firm in that
    business, then lever the average at the firm's current debt-to-equity
    ratio. Unlike a regression beta, the result reflects today's business
    mix and leverage and needs no price history, so it works for private
    firms, divisions, IPOs and firms just restructured.

    Parameters
    ----------
    unlevered_betas : array_like or pandas.Series
        Unlevered beta of each business, for example from
        :func:`comparables_unlevered_beta` (cash-adjusted for the operating
        assets).
    values : array_like or pandas.Series
        Value of the firm in each business, non-negative; when values are
        not available, operating income or revenues (the book estimates
        values as revenue times the sector's EV/sales). Only proportions
        matter. Labels of two Series are matched.
    debt_to_equity : float, array_like or pandas object
        Current market debt-to-equity ratio of the firm (an array gives the
        levered betas at several ratios).
    tax_rate : float, array_like or pandas object
        Marginal tax rate of the firm.
    cash : float, default 0.0
        Cash and marketable securities of the firm, in the units of
        ``values``; it enters the "with cash" betas as a zero-beta asset.

    Returns
    -------
    BottomUpBetaResult
        Levered and unlevered betas of the operating assets and of all
        assets, and the weights of the businesses.

    Raises
    ------
    ValueError
        If the inputs have different lengths or labels.

    See Also
    --------
    comparables_unlevered_beta : Unlevered beta of one business.
    bottom_up_beta_standard_error : Precision of an average beta.
    lever_beta : The levering step.

    Notes
    -----
    .. math::

        \beta_U = \sum_{j=1}^{k} \beta_{U,j} \frac{V_j}{\sum_i V_i}, \qquad
        \beta_L = \beta_U \, [1 + (1 - t) D/E].

    The same weighted average gives the beta of a firm after an
    acquisition, with the firm values of the two firms as weights
    (illustration 8.7).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Bottom-up betas" and box "Cash and betas".

    Examples
    --------
    Boeing in 2000, book illustration 8.5: commercial aircraft (unlevered
    beta 0.91) worth revenue 26,929 x 1.12 and defense (0.80) worth
    18,125 x 0.70; debt 7.85 and equity 55.2 billion; tax rate 35 %:

    >>> from investval.cost_of_capital import bottom_up_beta
    >>> res = bottom_up_beta(
    ...     [0.91, 0.80], [26_929 * 1.12, 18_125 * 0.70], 7.85 / 55.2, 0.35
    ... )
    >>> round(res.unlevered_beta, 4), round(res.levered_beta, 4)
    (0.8774, 0.9585)
    """
    (b, v), index = _aligned_vectors(
        [unlevered_betas, values], ["unlevered_betas", "values"]
    )
    cash = float(cash)
    total = float(np.sum(v))
    mask = combine_masks(
        domain_check(np.any(v < 0.0), "values must be non-negative"),
        domain_check(total <= 0.0, "values must have a positive total"),
        domain_check(cash < 0.0, "cash must be non-negative"),
    )
    if mask is not None:
        weights = np.full(v.shape, np.nan)
        unlevered = unlevered_with_cash = float("nan")
    else:
        weights = v / total
        unlevered = float(np.sum(weights * b))
        unlevered_with_cash = float(np.sum(v * b) / (total + cash))
    return BottomUpBetaResult(
        levered_beta=lever_beta(unlevered, debt_to_equity, tax_rate),
        unlevered_beta=unlevered,
        levered_beta_with_cash=lever_beta(
            unlevered_with_cash, debt_to_equity, tax_rate
        ),
        unlevered_beta_with_cash=unlevered_with_cash,
        weights=weights
        if index is None
        else pd.Series(weights, index=index, name="weight"),
    )


def bottom_up_beta_standard_error(standard_error: FloatLike, n_firms: FloatLike) -> Any:
    r"""Standard error of an average of betas of comparable firms.

    If the estimation errors of the individual betas are uncorrelated,
    averaging the betas of :math:`n` firms divides the standard error by
    :math:`\sqrt{n}`: the main reason the book prefers bottom-up betas.

    Parameters
    ----------
    standard_error : float, array_like or pandas object
        Average standard error of the comparable firms' regression betas.
    n_firms : float, array_like or pandas object
        Number of firms averaged; at least 1.

    Returns
    -------
    float, ndarray or pandas object
        :math:`SE_{\bar\beta} = \overline{SE} / \sqrt{n}`.

    See Also
    --------
    comparables_unlevered_beta : The average itself.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "The case for bottom-up betas".

    Examples
    --------
    Software firms with an average standard error of 0.50; 100 of them
    (book, ch. 8):

    >>> from investval.cost_of_capital import bottom_up_beta_standard_error
    >>> bottom_up_beta_standard_error(0.50, n_firms=100)
    0.05
    """
    se, n = prepare(standard_error, n_firms)
    mask = combine_masks(
        domain_check(se < 0.0, "standard_error must be non-negative"),
        domain_check(n < 1.0, "n_firms must be at least 1"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = se / np.sqrt(n)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Cost of debt
# ---------------------------------------------------------------------------


def pretax_cost_of_debt(
    riskfree_rate: FloatLike,
    default_spread: FloatLike,
    *,
    country_default_spread: FloatLike = 0.0,
) -> Any:
    r"""Pre-tax cost of debt: the risk-free rate plus default spreads.

    Parameters
    ----------
    riskfree_rate : float, array_like or pandas object
        Risk-free rate in the currency of the debt.
    default_spread : float, array_like or pandas object
        Default spread of the firm: from the yield of its traded bonds,
        from its rating (:func:`rating_default_spread`) or from a synthetic
        rating (:func:`synthetic_default_spread`). Use the rating of the
        company, not of a particular (possibly secured) bond.
    country_default_spread : float, array_like or pandas object, default 0.0
        Sovereign default spread of the country, for firms in emerging
        markets: conservative analysts assume no firm borrows more cheaply
        than its government. Pass a fraction of it for firms with much of
        their revenue abroad.

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_d = r_f + \text{spread}_{country} + \text{spread}_{firm}`.

    See Also
    --------
    after_tax_cost_of_debt : Apply the tax benefit.
    synthetic_rating : Rating from the interest coverage ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Calculating the cost of debt".

    Examples
    --------
    Embraer, book illustration 8.12: 3.8 % Treasury rate, 2.00 % Brazilian
    sovereign spread and a 1.50 % spread for its BBB synthetic rating:

    >>> from investval.cost_of_capital import pretax_cost_of_debt
    >>> round(pretax_cost_of_debt(0.038, 0.015, country_default_spread=0.02), 4)
    0.073
    """
    rf, spread, country = prepare(riskfree_rate, default_spread, country_default_spread)
    return finalize(rf + spread + country)


def after_tax_cost_of_debt(cost_of_debt: FloatLike, tax_rate: FloatLike) -> Any:
    """After-tax cost of debt.

    Parameters
    ----------
    cost_of_debt : float, array_like or pandas object
        Pre-tax cost of borrowing, typically the risk-free rate plus a
        default spread.
    tax_rate : float, array_like or pandas object
        Marginal tax rate: interest saves taxes at the margin. A firm with
        operating losses gets no tax benefit in the loss years; pass ``0``
        for them.

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_d (1 - t)`.

    See Also
    --------
    pretax_cost_of_debt : The pre-tax cost.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Cost of debt".

    Examples
    --------
    >>> from investval.cost_of_capital import after_tax_cost_of_debt
    >>> round(after_tax_cost_of_debt(0.05, tax_rate=0.40), 4)
    0.03
    """
    kd, t = prepare(cost_of_debt, tax_rate)
    return finalize(kd * (1.0 - t))


def interest_coverage_ratio(
    ebit: FloatLike, interest_expense: FloatLike, *, lease_expense: FloatLike = 0.0
) -> Any:
    r"""Interest coverage ratio: operating income over interest expense.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Earnings before interest and taxes (operating income).
    interest_expense : float, array_like or pandas object
        Interest expense. Zero interest gives an infinite coverage ratio
        when operating income is positive (rated AAA), minus infinity when
        it is negative (rated D) and ``nan`` when both are zero.
    lease_expense : float, array_like or pandas object, default 0.0
        Current-year operating lease expense. For firms with significant
        operating leases the book adds it to both terms (the modified
        coverage ratio) before looking up a synthetic rating.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(EBIT + L) / (\text{interest expense} + L)`, with
        :math:`L` the lease expense.

    See Also
    --------
    synthetic_rating : Rating implied by the coverage ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Estimating synthetic ratings" and "Capitalizing operating
       leases".

    Examples
    --------
    >>> from investval.cost_of_capital import interest_coverage_ratio
    >>> interest_coverage_ratio(615.0, 100.0)
    6.15
    >>> interest_coverage_ratio(100.0, 20.0, lease_expense=30.0)
    2.6
    """
    e, i, lease = prepare(ebit, interest_expense, lease_expense)
    if not _is_zero(lease):
        e = e + lease
        i = i + lease
    with np.errstate(divide="ignore", invalid="ignore"):
        result = e / i
    return finalize(result)


def _rating_table(table: str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        required = {"min_coverage", "rating", "default_spread"}
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"rating table lacks columns {sorted(missing)}")
        return table.sort_values("min_coverage", ascending=False, ignore_index=True)
    from .datasets import load_rating_table

    return load_rating_table(table)


def _lookup(interest_coverage: Any, table: str | pd.DataFrame, column: str) -> Any:
    frame = _rating_table(table)
    lower = frame["min_coverage"].to_numpy(dtype=np.float64)[::-1]  # ascending
    values = frame[column].to_numpy()[::-1]
    cov = np.asarray(interest_coverage, dtype=np.float64)
    positions = np.searchsorted(lower, cov, side="right") - 1
    positions = np.clip(positions, 0, len(values) - 1)
    out = values[positions]
    nan = np.isnan(cov)
    if column == "rating":
        out = np.array(out, dtype=object, ndmin=1)
        out[np.atleast_1d(nan)] = None
        out = out.reshape(np.shape(cov))
    else:
        out = np.where(nan, np.nan, out.astype(np.float64))
    if isinstance(interest_coverage, pd.Series):
        return pd.Series(out, index=interest_coverage.index, name=column)
    if isinstance(interest_coverage, pd.DataFrame):
        return pd.DataFrame(
            out, index=interest_coverage.index, columns=interest_coverage.columns
        )
    if np.ndim(out) == 0:
        return out.item() if hasattr(out, "item") else out
    return out


def synthetic_rating(
    interest_coverage: FloatLike, *, table: str | pd.DataFrame = "small"
) -> Any:
    """Bond rating implied by the interest coverage ratio.

    A firm without a bond rating can be given a *synthetic* rating by
    finding the rating class whose firms have similar interest coverage
    ratios (ch. 8).

    Parameters
    ----------
    interest_coverage : float, array_like or pandas object
        EBIT divided by interest expense.
    table : {"small", "large"} or pandas.DataFrame, default "small"
        Mapping from coverage ratios to ratings. ``"small"`` and ``"large"``
        are tables 8.1 and 8.2 of the book (non-financial firms with market
        capitalisation below and above $5 billion, S&P ratings at the start
        of 2011); see :func:`investval.datasets.load_rating_table`. A
        DataFrame must have columns ``min_coverage``, ``rating`` and
        ``default_spread``; a firm gets the rating of the row with the
        highest ``min_coverage`` not above its coverage ratio.

    Returns
    -------
    str, ndarray of str or pandas object
        Rating such as ``"A"`` or ``"BB"``; missing coverage gives a missing
        rating (``None`` in arrays, ``NaN`` in a pandas Series).

    See Also
    --------
    synthetic_default_spread : Default spread for the same rating.
    investval.datasets.load_rating_table : The default tables.

    Notes
    -----
    The 2011 spreads are those printed in the book. Default spreads move
    with markets; pass a current table (Damodaran publishes one every
    January at https://pages.stern.nyu.edu/~adamodar/) for live work.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Estimating synthetic ratings", tables 8.1 and 8.2.

    Examples
    --------
    A small firm with an interest coverage ratio of 6.15 is rated A (book,
    ch. 8):

    >>> from investval.cost_of_capital import synthetic_rating
    >>> synthetic_rating(6.15)
    'A'
    >>> synthetic_rating([15.0, 2.2, -1.0], table="large")
    array(['AAA', 'BB', 'D'], dtype=object)
    """
    return _lookup(interest_coverage, table, "rating")


def synthetic_default_spread(
    interest_coverage: FloatLike, *, table: str | pd.DataFrame = "small"
) -> Any:
    """Default spread implied by the interest coverage ratio.

    Adding the spread to the risk-free rate gives the pre-tax cost of debt
    of a firm without a bond rating.

    Parameters
    ----------
    interest_coverage : float, array_like or pandas object
        EBIT divided by interest expense.
    table : {"small", "large"} or pandas.DataFrame, default "small"
        See :func:`synthetic_rating`.

    Returns
    -------
    float, ndarray or pandas object
        Default spread as a decimal.

    See Also
    --------
    synthetic_rating : The rating behind the spread.
    pretax_cost_of_debt : Add the spread to the risk-free rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, tables 8.1 and 8.2.

    Examples
    --------
    >>> from investval.cost_of_capital import synthetic_default_spread
    >>> synthetic_default_spread(6.15)
    0.01
    """
    return _lookup(interest_coverage, table, "default_spread")


def _normalize_rating(rating: Any) -> str:
    """Read the en dash, em dash and minus sign of printed ratings as a hyphen."""
    return str(rating).strip().replace("–", "-").replace("—", "-").replace("−", "-")


def _spread_table(table: str | pd.DataFrame) -> pd.DataFrame:
    """Resolve the ``table`` argument of :func:`rating_default_spread`."""
    if isinstance(table, pd.DataFrame):
        missing = {"rating", "default_spread"} - set(table.columns)
        if missing:
            raise ValueError(f"rating table lacks columns {sorted(missing)}")
        return table
    if isinstance(table, str) and table == "bonds":
        from .datasets import load_bond_default_spreads

        return load_bond_default_spreads()
    check_option(table, "table", ("bonds", "small", "large"))
    return _rating_table(table)


def rating_default_spread(rating: Any, *, table: str | pd.DataFrame = "bonds") -> Any:
    """Default spread for a bond rating.

    For a firm with an actual rating, the spread of its rating class added
    to the risk-free rate gives its pre-tax cost of debt (ch. 7-8).

    Parameters
    ----------
    rating : str, array_like of str or pandas object
        Rating class of the table on the S&P scale, such as ``"AA"``,
        ``"A-"`` or ``"BB+"``. The en dash and the minus sign of printed
        ratings (``"A–"``) are read as a hyphen. ``None`` or ``NaN`` give a
        missing spread.
    table : {"bonds", "small", "large"} or pandas.DataFrame, default "bonds"
        Rating-to-spread table. ``"bonds"`` is table 7.6 (10-year corporate
        bonds by rating, January 2011, every notch from AAA to D; see
        :func:`investval.datasets.load_bond_default_spreads`). ``"small"``
        and ``"large"`` are the synthetic-rating tables 8.1 and 8.2, which
        carry the same spreads without the BB+ notch, and a D spread of
        15 % and 14 %; use them to stay consistent with
        :func:`synthetic_default_spread`. A DataFrame needs the columns
        ``rating`` and ``default_spread``.

    Returns
    -------
    float, ndarray or pandas object
        Default spread as a decimal.

    Raises
    ------
    ValueError
        If a rating is not in the table, or a DataFrame lacks a column.

    See Also
    --------
    synthetic_default_spread : Spread from the interest coverage ratio.
    pretax_cost_of_debt : Add the spread to the risk-free rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Default spreads on bonds", table 7.6, and ch. 8,
       "Estimating the default risk and default spread of a firm",
       tables 8.1 and 8.2.

    Examples
    --------
    A BB+ bond in January 2011 paid 3 % over the T-bond rate (table 7.6):

    >>> from investval.cost_of_capital import pretax_cost_of_debt, rating_default_spread
    >>> rating_default_spread("BB+")
    0.03
    >>> rating_default_spread(["AA", "A–", "BBB"])
    array([0.0065, 0.011 , 0.016 ])
    >>> round(pretax_cost_of_debt(0.035, rating_default_spread("BBB")), 4)
    0.051
    """
    frame = _spread_table(table)
    spreads = {
        _normalize_rating(r): float(s)
        for r, s in zip(frame["rating"], frame["default_spread"], strict=True)
    }

    def one(r: Any) -> float:
        if r is None or (not isinstance(r, str) and pd.isna(r)):
            return float("nan")
        try:
            return float(spreads[_normalize_rating(r)])
        except KeyError:
            raise ValueError(
                f"unknown rating {r!r}; the table has {list(spreads)}"
            ) from None

    if isinstance(rating, str):
        return one(rating)
    if isinstance(rating, pd.Series):
        return pd.Series(
            [one(r) for r in rating],
            index=rating.index,
            name="default_spread",
            dtype=np.float64,
        )
    arr = np.asarray(rating, dtype=object)
    out = np.array([one(r) for r in arr.ravel()], dtype=np.float64)
    out = out.reshape(arr.shape)
    if isinstance(rating, pd.DataFrame):
        return pd.DataFrame(out, index=rating.index, columns=rating.columns)
    return finalize(out)


# ---------------------------------------------------------------------------
# Hybrid securities
# ---------------------------------------------------------------------------


def cost_of_preferred_stock(
    preferred_dividend: FloatLike, preferred_price: FloatLike
) -> Any:
    r"""Cost of preferred stock treated as a perpetuity.

    Parameters
    ----------
    preferred_dividend : float, array_like or pandas object
        Annual preferred dividend per share, assumed constant forever.
    preferred_price : float, array_like or pandas object
        Market price of a preferred share; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_{ps} = DPS_{preferred} / P_{preferred}`. Preferred
        dividends are not tax deductible, so no tax adjustment applies.

    See Also
    --------
    wacc : Takes the cost of preferred stock as ``cost_of_preferred``.

    Notes
    -----
    Special features (convertibility, call provisions) must be valued
    separately; the formula covers straight preferred stock only.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Cost of preferred stock".

    Examples
    --------
    Ford's preferred stock in April 2011 (book illustration 8.13): a
    $1.875 dividend and a $26.475 price:

    >>> from investval.cost_of_capital import cost_of_preferred_stock
    >>> round(cost_of_preferred_stock(1.875, 26.475), 4)
    0.0708
    """
    d, p = prepare(preferred_dividend, preferred_price)
    mask = domain_check(p <= 0.0, "preferred_price must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = d / p
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class ConvertibleBondResult(Result):
    """Outcome of :func:`convertible_bond_components`.

    Attributes
    ----------
    straight_debt : float, ndarray or pandas object
        Value of the bond without the conversion feature; counts as debt.
    conversion_option : float, ndarray or pandas object
        Market value of the convertible less the straight debt; counts as
        equity. A negative value suggests that ``cost_of_debt`` is too
        low for the issuer (the straight bond is then worth more than the
        convertible).
    """

    straight_debt: Any
    conversion_option: Any


def convertible_bond_components(
    market_value: FloatLike,
    face_value: FloatLike,
    coupon_rate: FloatLike,
    cost_of_debt: FloatLike,
    maturity: FloatLike,
    *,
    frequency: int = 1,
) -> ConvertibleBondResult:
    r"""Split a convertible bond into its debt and equity components.

    A convertible bond is a straight bond plus an option to convert into
    shares. The book values the straight bond at the rate the firm would
    pay on straight debt and counts it as debt; the rest of the market
    value is the conversion option, counted as equity.

    Parameters
    ----------
    market_value : float, array_like or pandas object
        Market value of the convertible (of one bond or of the whole
        issue).
    face_value : float, array_like or pandas object
        Face value on the same basis as ``market_value``; must be positive.
    coupon_rate : float, array_like or pandas object
        Annual coupon rate of the convertible, as a decimal of face value.
    cost_of_debt : float, array_like or pandas object
        Pre-tax rate the firm would pay on straight debt of the same
        maturity (from its rating).
    maturity : float, array_like or pandas object
        Years to maturity.
    frequency : int, default 1
        Coupon payments per year; the book assumes annual coupons.

    Returns
    -------
    ConvertibleBondResult
        ``straight_debt`` (the present value of coupons and face value at
        ``cost_of_debt``) and ``conversion_option`` (the remainder).

    See Also
    --------
    investval.tvm.bond_price : Values the straight bond.
    market_value_of_debt : Revalue conventional book debt.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Calculating the cost of other hybrid securities".

    Examples
    --------
    MGM Resorts, book illustration 8.14: a 4.25 % convertible with four
    years left, trading at 112 % of par, when straight debt would cost
    10 %:

    >>> from investval.cost_of_capital import convertible_bond_components
    >>> res = convertible_bond_components(1120.0, 1000.0, 0.0425, 0.10, 4.0)
    >>> round(res.straight_debt), round(res.conversion_option)
    (818, 302)
    """
    if (
        isinstance(frequency, bool)
        or not isinstance(frequency, numbers.Integral)
        or frequency < 1
    ):
        raise ValueError(f"frequency must be a positive integer; got {frequency!r}")
    price, face, coupon, kd, n = prepare(
        market_value, face_value, coupon_rate, cost_of_debt, maturity
    )
    m = float(frequency)
    mask = combine_masks(
        domain_check(price < 0.0, "market_value must be non-negative"),
        domain_check(face <= 0.0, "face_value must be positive"),
        domain_check(n < 0.0, "maturity must be non-negative"),
        domain_check(kd / m <= -1.0, "cost_of_debt per coupon period must exceed -1"),
    )
    discount, annuity = _discount_and_annuity(kd / m, n * m)
    straight = face * coupon / m * annuity + face * discount
    option = price - straight
    return ConvertibleBondResult(
        straight_debt=finalize(apply_mask(straight, mask)),
        conversion_option=finalize(apply_mask(option, mask)),
    )


# ---------------------------------------------------------------------------
# Weights and the cost of capital
# ---------------------------------------------------------------------------


def market_value_of_debt(
    book_debt: FloatLike,
    interest_expense: FloatLike,
    cost_of_debt: FloatLike,
    maturity: FloatLike,
) -> Any:
    r"""Market value of book debt, valued as a single coupon bond.

    Few firms have all their debt in traded bonds. The book treats the
    whole book debt as one bond whose coupon is the interest expense and
    whose maturity is the face-value-weighted average maturity of the debt,
    and values it at the firm's current pre-tax cost of debt.

    Parameters
    ----------
    book_debt : float, array_like or pandas object
        Book value of interest-bearing debt (the face value of the bond);
        non-negative.
    interest_expense : float, array_like or pandas object
        Annual interest expense on that debt (the coupon).
    cost_of_debt : float, array_like or pandas object
        Current pre-tax cost of debt of the firm.
    maturity : float, array_like or pandas object
        Average maturity of the debt in years (fractions allowed);
        non-negative.

    Returns
    -------
    float, ndarray or pandas object
        :math:`I \, \frac{1 - (1 + k_d)^{-n}}{k_d} + \frac{BV}{(1 + k_d)^n}`.
        Add the debt value of operating leases
        (``investval.accounting.capitalize_operating_leases``) for the
        total debt of the cost of capital.

    See Also
    --------
    investval.tvm.bond_price : The same value with a coupon rate.
    debt_to_capital_ratio : Market value weights.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Estimating the market values of equity and debt".

    Examples
    --------
    Boeing, book illustration 8.16: book debt $6,972 million, interest
    $453 million, average maturity 13.76 years, cost of debt 6 %:

    >>> from investval.cost_of_capital import market_value_of_debt
    >>> round(market_value_of_debt(6972.0, 453.0, 0.06, 13.76))
    7291
    """
    book, interest, kd, n = prepare(book_debt, interest_expense, cost_of_debt, maturity)
    mask = combine_masks(
        domain_check(book < 0.0, "book_debt must be non-negative"),
        domain_check(n < 0.0, "maturity must be non-negative"),
        domain_check(kd <= -1.0, "cost_of_debt must be greater than -1"),
    )
    discount, annuity = _discount_and_annuity(kd, n)
    value = interest * annuity + book * discount
    return finalize(apply_mask(value, mask))


def wacc(
    cost_of_equity: FloatLike,
    cost_of_debt: FloatLike,
    tax_rate: FloatLike,
    debt_to_capital: FloatLike,
    *,
    preferred_to_capital: FloatLike = 0.0,
    cost_of_preferred: FloatLike = 0.0,
) -> Any:
    r"""Weighted average cost of capital.

    Parameters
    ----------
    cost_of_equity : float, array_like or pandas object
        Cost of equity, as a decimal.
    cost_of_debt : float, array_like or pandas object
        **Pre-tax** cost of debt; the tax benefit is applied inside.
    tax_rate : float, array_like or pandas object
        Marginal tax rate.
    debt_to_capital : float, array_like or pandas object
        Market value of debt over market value of debt plus equity (plus
        preferred stock, if any). Must be non-negative: for negative net
        debt (cash above debt) use :func:`cost_of_capital`.
    preferred_to_capital : float, array_like or pandas object, default 0.0
        Weight of preferred stock in capital.
    cost_of_preferred : float, array_like or pandas object, default 0.0
        Cost of preferred stock (preferred dividend over preferred price).

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_e \frac{E}{V} + k_d (1 - t) \frac{D}{V} + k_{ps} \frac{PS}{V}`.

    Raises
    ------
    ValueError
        If a weight is negative or the weights sum to more than one, and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    capm_cost_of_equity : Cost of equity.
    after_tax_cost_of_debt : Cost of debt after taxes.
    cost_of_capital : The same from market values, with the weights; also
        accepts negative net debt.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "From cost of equity to cost of capital".

    Examples
    --------
    >>> from investval.cost_of_capital import wacc
    >>> round(wacc(0.10, cost_of_debt=0.06, tax_rate=0.40, debt_to_capital=0.30), 4)
    0.0808

    Boeing, book illustration 8.17: cost of equity 10.28 %, pre-tax cost of
    debt 6 %, tax rate 35 %, debt at 12.45 % of capital:

    >>> round(wacc(0.1028, 0.06, 0.35, 0.1245), 4)
    0.0949
    """
    ke, kd, t, dc, pc, kp = prepare(
        cost_of_equity,
        cost_of_debt,
        tax_rate,
        debt_to_capital,
        preferred_to_capital,
        cost_of_preferred,
    )
    equity_weight = 1.0 - dc - pc
    mask = domain_check(
        (equity_weight < 0.0) | (dc < 0.0) | (pc < 0.0),
        "capital weights must be non-negative and sum to at most 1",
    )
    result = ke * equity_weight + kd * (1.0 - t) * dc + kp * pc
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class CostOfCapitalResult(Result):
    """Outcome of :func:`cost_of_capital`.

    Attributes
    ----------
    cost_of_capital : float, ndarray or pandas object
        Weighted average cost of capital.
    cost_of_equity : float, ndarray or pandas object
        Cost of equity used.
    cost_of_debt : float, ndarray or pandas object
        Pre-tax cost of debt used.
    after_tax_cost_of_debt : float, ndarray or pandas object
        ``cost_of_debt * (1 - tax_rate)``.
    cost_of_preferred : float, ndarray or pandas object
        Cost of preferred stock used.
    equity_weight : float, ndarray or pandas object
        :math:`E / (D + E + PS)`; above one when net debt is negative.
    debt_weight : float, ndarray or pandas object
        :math:`D / (D + E + PS)`.
    preferred_weight : float, ndarray or pandas object
        :math:`PS / (D + E + PS)`.
    debt_to_equity : float, ndarray or pandas object
        :math:`D / E`, the ratio to lever the beta with, so that the cost
        of equity and the weights reflect the same leverage.
    """

    cost_of_capital: Any
    cost_of_equity: Any
    cost_of_debt: Any
    after_tax_cost_of_debt: Any
    cost_of_preferred: Any
    equity_weight: Any
    debt_weight: Any
    preferred_weight: Any
    debt_to_equity: Any


def cost_of_capital(
    cost_of_equity: FloatLike,
    cost_of_debt: FloatLike,
    tax_rate: FloatLike,
    equity: FloatLike,
    debt: FloatLike,
    *,
    preferred: FloatLike = 0.0,
    cost_of_preferred: FloatLike = 0.0,
) -> CostOfCapitalResult:
    r"""Cost of capital from the market values of equity, debt and preferred stock.

    Weights each source of financing by its market value, as the book
    insists (book value weights understate the weight of equity for most
    firms and so understate the cost of capital). Unlike :func:`wacc`,
    ``debt`` may be negative: the book's net-debt version subtracts cash
    from debt, which makes the equity weight exceed one when cash exceeds
    debt.

    Parameters
    ----------
    cost_of_equity : float, array_like or pandas object
        Cost of equity, levered at the same ``debt / equity`` as the
        weights (see ``debt_to_equity`` in the result).
    cost_of_debt : float, array_like or pandas object
        Pre-tax cost of debt.
    tax_rate : float, array_like or pandas object
        Marginal tax rate.
    equity : float, array_like or pandas object
        Market value of equity (shares times price, plus equity options
        and the conversion option of convertibles); must be positive.
    debt : float, array_like or pandas object
        Market value of debt, including the debt value of operating leases
        and the straight-debt part of convertibles; gross debt, or net
        debt (debt minus cash) used consistently throughout.
    preferred : float, array_like or pandas object, default 0.0
        Market value of preferred stock; non-negative.
    cost_of_preferred : float, array_like or pandas object, default 0.0
        Cost of preferred stock.

    Returns
    -------
    CostOfCapitalResult
        The cost of capital, its inputs, the weights and the debt-to-equity
        ratio.

    See Also
    --------
    wacc : The same formula with weights as inputs.
    market_value_of_debt : Market value of book debt.
    convertible_bond_components : Split convertibles into debt and equity.

    Notes
    -----
    .. math::

        k_c = k_e \frac{E}{D + E + PS} + k_d (1 - t) \frac{D}{D + E + PS}
              + k_{ps} \frac{PS}{D + E + PS}

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Calculating the weights of debt and equity components" and
       "Estimating the cost of capital".

    Examples
    --------
    Boeing, book illustrations 8.16-8.17: cost of equity 10.28 %, pre-tax
    cost of debt 6 %, tax rate 35 %, equity $55,197 million and debt
    $7,847 million at market value:

    >>> from investval.cost_of_capital import cost_of_capital
    >>> res = cost_of_capital(0.1028, 0.06, 0.35, equity=55_197.0, debt=7_847.0)
    >>> round(res.debt_weight, 4), round(res.cost_of_capital, 4)
    (0.1245, 0.0949)
    """
    ke, kd, t, e, d, ps, kps = prepare(
        cost_of_equity,
        cost_of_debt,
        tax_rate,
        equity,
        debt,
        preferred,
        cost_of_preferred,
    )
    total = e + d + ps
    mask = combine_masks(
        domain_check(e <= 0.0, "equity must be positive"),
        domain_check(ps < 0.0, "preferred must be non-negative"),
        domain_check(total <= 0.0, "equity + debt + preferred must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        equity_weight = e / total
        debt_weight = d / total
        preferred_weight = ps / total
        debt_to_equity = d / e
    kd_after_tax = kd * (1.0 - t)
    value = ke * equity_weight + kd_after_tax * debt_weight + kps * preferred_weight
    return CostOfCapitalResult(
        cost_of_capital=finalize(apply_mask(value, mask)),
        cost_of_equity=finalize(ke),
        cost_of_debt=finalize(kd),
        after_tax_cost_of_debt=finalize(kd_after_tax),
        cost_of_preferred=finalize(kps),
        equity_weight=finalize(apply_mask(equity_weight, mask)),
        debt_weight=finalize(apply_mask(debt_weight, mask)),
        preferred_weight=finalize(apply_mask(preferred_weight, mask)),
        debt_to_equity=finalize(apply_mask(debt_to_equity, mask)),
    )


def debt_to_capital_ratio(debt: FloatLike, equity: FloatLike) -> Any:
    """Debt over debt plus equity.

    Parameters
    ----------
    debt : float, array_like or pandas object
        Market value of debt (including the debt value of operating leases,
        ch. 8-9).
    equity : float, array_like or pandas object
        Market value of equity.

    Returns
    -------
    float, ndarray or pandas object
        :math:`D / (D + E)`.

    See Also
    --------
    debt_to_equity_ratio : Debt over equity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Book value versus market value debt ratios".

    Examples
    --------
    >>> from investval.cost_of_capital import debt_to_capital_ratio
    >>> debt_to_capital_ratio(30.0, 70.0)
    0.3

    Boeing at market and at book value (book illustration 8.16):

    >>> round(debt_to_capital_ratio(7_847.0, 55_197.0), 4)
    0.1245
    >>> round(debt_to_capital_ratio(6_972.0, 12_316.0), 4)
    0.3615
    """
    d, e = prepare(debt, equity)
    mask = domain_check((d + e) <= 0.0, "debt + equity must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = d / (d + e)
    return finalize(apply_mask(result, mask))


def debt_to_equity_ratio(debt: FloatLike, equity: FloatLike) -> Any:
    """Debt over equity.

    Parameters
    ----------
    debt : float, array_like or pandas object
        Market value of debt.
    equity : float, array_like or pandas object
        Market value of equity; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`D / E`.

    See Also
    --------
    debt_to_capital_ratio : Debt over capital.
    lever_beta : Uses the ratio to lever a beta.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Book value versus market value debt ratios".

    Examples
    --------
    >>> from investval.cost_of_capital import debt_to_equity_ratio
    >>> round(debt_to_equity_ratio(30.0, 70.0), 4)
    0.4286
    """
    d, e = prepare(debt, equity)
    mask = domain_check(e <= 0.0, "equity must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = d / e
    return finalize(apply_mask(result, mask))
