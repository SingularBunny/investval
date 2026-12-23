r"""Estimating growth (book chapter 11).

Growth is the input that moves a valuation most, and the book gives three
ways to estimate it [1]_.

* **Historical growth.** :class:`HistoricalGrowth` learns arithmetic and
  geometric average growth rates and the growth implied by linear and
  log-linear regressions of earnings on time from an earnings series;
  :func:`earnings_growth_rate` handles years with negative earnings and
  :func:`compound_growth_rate` annualises a change over several years;
  :class:`QuarterlyEarningsModel` fits the seasonal time-series models of
  quarterly EPS the chapter reviews.
* **Analysts' forecasts.** :func:`weighted_growth_estimate` weights
  forecasts from different sources.
* **Fundamentals.** Growth equals the share of earnings reinvested times
  the return earned on the reinvestment:

  .. math::

      g_{EPS} = b \times ROE, \quad
      g_{NI} = \text{equity reinvestment rate} \times ROE, \quad
      g_{EBIT} = \text{reinvestment rate} \times ROC,

  plus an *efficiency* term when the return on existing assets changes
  (:func:`fundamental_growth_eps`, :func:`fundamental_growth_net_income`,
  :func:`fundamental_growth_ebit`). The inputs come from
  :func:`reinvestment_rate`, :func:`equity_reinvestment_rate`,
  :func:`return_on_capital`, :func:`roe_from_roc` and
  :func:`marginal_return`.

Firms that lose money have no meaningful earnings growth; their growth is
built from revenue growth and a target operating margin
(:func:`revenue_growth_from_market_share`, :func:`transition_path`,
:func:`reinvestment_from_sales_to_capital`, :func:`revenue_projection`).

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 11,
   "Estimating growth".
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np
import pandas as pd

from ._typing import FloatLike
from ._validation import (
    apply_mask,
    as_1d,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from .accounting import _sum_last_axis, return_on_capital, roe_from_roc
from .base import BaseEstimator, check_is_fitted

__all__ = [
    "HistoricalGrowth",
    "QuarterlyEarningsModel",
    "compound_growth_rate",
    "earnings_growth_rate",
    "equity_reinvestment_rate",
    "fundamental_growth_ebit",
    "fundamental_growth_eps",
    "fundamental_growth_net_income",
    "marginal_return",
    "reinvestment_from_sales_to_capital",
    "reinvestment_rate",
    "return_on_capital",
    "revenue_growth_from_market_share",
    "revenue_projection",
    "roe_from_roc",
    "transition_path",
    "weighted_growth_estimate",
]

_GROWTH_METHODS = ("standard", "absolute", "max")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _positive_int(value: Any, name: str) -> int:
    """Validate a count of years (structural check)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return int(value)


def _ratio(numerator: Any, denominator: Any, aggregate: bool, message: str) -> Any:
    """Divide, optionally after summing both terms over the periods."""
    if aggregate:
        # Broadcast both terms to a common shape before summing (a scalar
        # denominator counts once per period).
        numerator, denominator = (
            numerator + 0.0 * denominator,
            denominator + 0.0 * numerator,
        )
        numerator = _sum_last_axis(numerator)
        denominator = _sum_last_axis(denominator)
    mask = domain_check(denominator <= 0.0, message)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    return finalize(apply_mask(result, mask))


def _period_growth(current: Any, previous: Any, method: str) -> tuple[Any, Any]:
    """Growth from ``previous`` to ``current`` and the mask of undefined values."""
    if method == "standard":
        denominator = previous
        invalid = ~(previous > 0.0)
    elif method == "absolute":
        denominator = np.abs(previous)
        invalid = ~(previous != 0.0)
    else:
        denominator = np.maximum(current, previous)
        invalid = ~(denominator > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (current - previous) / denominator
    return result, invalid


def _fundamental_growth(
    rate: Any,
    returns: Any,
    base: Any,
    existing: Any,
    n_years: Any,
    names: tuple[str, str, str],
) -> Any:
    """Growth = reinvestment x return, plus the efficiency term."""
    return_name, base_name, existing_name = names
    r, k, b, x, n = prepare(rate, returns, base, existing, n_years)
    steady = r * k
    if b is None:
        if x is not None:
            raise ValueError(f"{existing_name} requires {base_name}")
        return finalize(steady)
    if x is None:
        x = k
    mask = combine_masks(
        domain_check(b <= 0.0, f"{base_name} must be positive"),
        domain_check(
            x <= 0.0, f"{existing_name} (default: {return_name}) must be positive"
        ),
        domain_check(n <= 0.0, "n_years must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        efficiency = (x / b) ** (1.0 / n) - 1.0
    return finalize(apply_mask(steady + efficiency, mask))


# ---------------------------------------------------------------------------
# Historical growth
# ---------------------------------------------------------------------------


def earnings_growth_rate(
    earnings: FloatLike, previous_earnings: FloatLike, *, method: str = "standard"
) -> Any:
    r"""Growth of earnings over one period, with options for negative earnings.

    The standard percentage change is meaningless when last period's
    earnings were negative or zero: a loss that deepens from -$52 million to
    -$154 million shows up as +196 % growth. The book offers two fixes:
    divide by the absolute value of last period's earnings, or by the larger
    of the two periods' earnings.

    Parameters
    ----------
    earnings : float, array_like or pandas object
        Earnings (EPS, net income, operating income) of period *t*.
    previous_earnings : float, array_like or pandas object
        Earnings of period *t - 1*.
    method : {"standard", "absolute", "max"}, default "standard"
        Denominator of the growth rate: :math:`E_{t-1}`,
        :math:`|E_{t-1}|` or :math:`\max(E_t, E_{t-1})`.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(E_t - E_{t-1}) / \text{denominator}`.

    Raises
    ------
    ValueError
        If the denominator is not positive (``"standard"``, ``"max"``) or is
        zero (``"absolute"``) and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    HistoricalGrowth : Average growth rates of a whole earnings series.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Historical growth: negative earnings".

    Examples
    --------
    Aracruz Celulose lost 0.067 reais a share in 1998 and earned 0.065 in
    1999 (book illustration 11.3):

    >>> from investval.growth import earnings_growth_rate
    >>> round(earnings_growth_rate(0.065, -0.067, method="absolute"), 2)
    1.97
    >>> round(earnings_growth_rate(0.065, -0.067, method="max"), 2)
    2.03
    """
    check_option(method, "method", _GROWTH_METHODS)
    e, p = prepare(earnings, previous_earnings, names=("earnings", "previous_earnings"))
    if method == "standard":
        mask = domain_check(
            p <= 0.0,
            "previous_earnings must be positive for the standard growth rate; "
            "use method='absolute' or method='max'",
        )
    elif method == "absolute":
        mask = domain_check(p == 0.0, "previous_earnings must be non-zero")
    else:
        mask = domain_check(
            np.maximum(e, p) <= 0.0,
            "max(earnings, previous_earnings) must be positive",
        )
    result, _ = _period_growth(e, p, method)
    return finalize(apply_mask(result, mask))


def compound_growth_rate(
    start_value: FloatLike, end_value: FloatLike, n_years: FloatLike
) -> Any:
    """Annual growth rate that turns ``start_value`` into ``end_value``.

    This is the geometric average growth rate of chapter 11 and the way the
    book spreads a total change over several years (a 25 % increase over
    three years is :math:`1.25^{1/3} - 1` a year).

    Parameters
    ----------
    start_value : float, array_like or pandas object
        Value at the start, for example earnings in the first year of a
        series; must be positive.
    end_value : float, array_like or pandas object
        Value after ``n_years``; must be positive.
    n_years : float, array_like or pandas object
        Number of years between the two values.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(V_n / V_0)^{1/n} - 1`.

    Raises
    ------
    ValueError
        If a value or ``n_years`` is not positive and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    HistoricalGrowth : Learns the geometric mean among other measures.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Arithmetic versus geometric averages".

    Examples
    --------
    General Electric's EPS grew from $0.42 in 1991 to $1.27 in 2000 (book
    illustration 11.2):

    >>> from investval.growth import compound_growth_rate
    >>> round(compound_growth_rate(0.42, 1.27, 9), 4)
    0.1308
    """
    v0, vn, n = prepare(start_value, end_value, n_years)
    mask = combine_masks(
        domain_check(
            (v0 <= 0.0) | (vn <= 0.0), "start_value and end_value must be positive"
        ),
        domain_check(n <= 0.0, "n_years must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = (vn / v0) ** (1.0 / n) - 1.0
    return finalize(apply_mask(result, mask))


class HistoricalGrowth(BaseEstimator):
    r"""Historical growth rates of an earnings series.

    Learns from a series of earnings (or revenue, operating income, ...)
    ordered from the oldest to the latest period the growth measures of
    chapter 11:

    * the arithmetic mean of the period-by-period growth rates,
    * the geometric mean :math:`(E_n / E_0)^{1/n} - 1`, which compounds and
      looks only at the first and the last observation,
    * the linear regression :math:`E_t = a + b t` (:math:`t = 1, 2, \ldots`),
      whose slope divided by the average earnings is a growth rate,
    * the log-linear regression :math:`\ln E_t = a + b t`, whose slope
      measures compounded growth.

    Parameters
    ----------
    method : {"standard", "absolute", "max"}, default "standard"
        Denominator of the period-by-period growth rates, see
        :func:`earnings_growth_rate`. With ``"standard"`` a period that
        starts from negative or zero earnings has an undefined (``nan``)
        growth rate.

    Attributes
    ----------
    growth_rates_ : ndarray, pandas.Series or pandas.DataFrame
        Growth rate of every period after the first, labelled with the
        index of ``X`` when it is a pandas object.
    arithmetic_mean_ : float, ndarray or pandas.Series
        Average of ``growth_rates_``; ``nan`` if any rate is undefined.
    geometric_mean_ : float, ndarray or pandas.Series
        Compounded growth between the first and the last observation;
        ``nan`` unless both are positive.
    std_ : float, ndarray or pandas.Series
        Sample standard deviation (``ddof=1``) of ``growth_rates_``.
    linear_slope_, linear_intercept_, linear_r2_ : float, ndarray or pandas.Series
        Coefficients and :math:`R^2` of the regression of earnings on time.
    linear_ : float, ndarray or pandas.Series
        ``linear_slope_`` divided by the average earnings; ``nan`` when the
        average is not positive.
    log_linear_intercept_, log_linear_r2_ : float, ndarray or pandas.Series
        Intercept and (unadjusted) :math:`R^2` of the regression of log
        earnings on time; ``nan`` unless all earnings are positive.
    log_linear_ : float, ndarray or pandas.Series
        Slope of the log-linear regression, read by the book as the
        compounded growth rate (it is the continuously compounded rate).
    log_linear_annual_ : float, ndarray or pandas.Series
        The same growth as an annually compounded rate,
        :math:`e^{b} - 1`.
    n_features_in_ : int
        Number of series in ``X``.
    feature_names_in_ : ndarray of str
        Column names of ``X``, defined only when ``X`` is a DataFrame.

    See Also
    --------
    earnings_growth_rate : Growth over a single period.
    compound_growth_rate : Geometric growth between two values.

    Notes
    -----
    The book warns that past growth is a noisy predictor of future growth,
    especially for small firms and for earnings rather than revenue, and
    that the arithmetic mean overstates the true growth of volatile series.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Historical growth".

    Examples
    --------
    General Electric's EPS, 1991-2000 (book illustration 11.2):

    >>> from investval.growth import HistoricalGrowth
    >>> eps = [0.42, 0.41, 0.40, 0.58, 0.65, 0.72, 0.82, 0.93, 1.07, 1.27]
    >>> est = HistoricalGrowth().fit(eps)
    >>> round(est.arithmetic_mean_, 4), round(est.geometric_mean_, 4)
    (0.1379, 0.1308)
    >>> round(est.linear_slope_, 4), round(est.linear_, 4)
    (0.0952, 0.131)
    >>> round(est.log_linear_, 4)
    0.1335
    """

    def __init__(self, method: str = "standard"):
        self.method = method

    def fit(self, X: Any, y: Any = None) -> HistoricalGrowth:
        """Learn the growth measures from an earnings series.

        Parameters
        ----------
        X : array_like, pandas.Series or pandas.DataFrame
            Earnings ordered from the oldest to the latest period. A
            one-dimensional input is one series; a two-dimensional array or
            a DataFrame holds one series per column.
        y : None
            Ignored; present for API consistency.

        Returns
        -------
        self : HistoricalGrowth
            The fitted estimator.
        """
        method = check_option(self.method, "method", _GROWTH_METHODS)
        values, index, columns, kind, name = _as_panel(X)
        n_obs, n_series = values.shape
        if n_obs < 2:
            raise ValueError(
                f"HistoricalGrowth needs at least two observations; got {n_obs}"
            )
        rates, invalid = _period_growth(values[1:], values[:-1], method)
        rates = np.where(invalid, np.nan, rates)
        arithmetic = rates.mean(axis=0)
        if rates.shape[0] > 1:
            std = rates.std(axis=0, ddof=1)
        else:
            std = np.full(n_series, np.nan)
        first, last = values[0], values[-1]
        both_positive = (first > 0.0) & (last > 0.0)
        ratio = np.where(both_positive, last, 1.0) / np.where(both_positive, first, 1.0)
        geometric = np.where(both_positive, ratio ** (1.0 / (n_obs - 1)) - 1.0, np.nan)
        t = np.arange(1.0, n_obs + 1.0)
        slope, intercept, r2 = _time_regression(t, values)
        mean = values.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            linear = np.where(mean > 0.0, slope / np.where(mean > 0, mean, 1.0), np.nan)
        positive = (values > 0.0).all(axis=0)
        logs = np.log(np.where(values > 0.0, values, 1.0))
        log_slope, log_intercept, log_r2 = _time_regression(t, logs)
        log_slope = np.where(positive, log_slope, np.nan)
        log_intercept = np.where(positive, log_intercept, np.nan)
        log_r2 = np.where(positive, log_r2, np.nan)

        def wrap(arr: np.ndarray) -> Any:
            if kind == "frame":
                return pd.Series(arr, index=columns)
            if kind == "array2d":
                return arr
            return float(arr[0])

        growth_rates: Any
        if kind == "frame":
            growth_rates = pd.DataFrame(rates, index=index[1:], columns=columns)
            self.feature_names_in_ = np.asarray(columns, dtype=object)
        elif kind == "series":
            growth_rates = pd.Series(rates[:, 0], index=index[1:], name=name)
        elif kind == "array2d":
            growth_rates = rates
        else:
            growth_rates = rates[:, 0]
        self.growth_rates_ = growth_rates
        self.arithmetic_mean_ = wrap(arithmetic)
        self.geometric_mean_ = wrap(geometric)
        self.std_ = wrap(std)
        self.linear_slope_ = wrap(slope)
        self.linear_intercept_ = wrap(intercept)
        self.linear_r2_ = wrap(r2)
        self.linear_ = wrap(linear)
        self.log_linear_ = wrap(log_slope)
        self.log_linear_intercept_ = wrap(log_intercept)
        self.log_linear_r2_ = wrap(log_r2)
        self.log_linear_annual_ = wrap(np.expm1(log_slope))
        self.n_features_in_ = n_series
        return self


def _as_panel(X: Any) -> tuple[np.ndarray, Any, Any, str, Any]:
    """Return values as (n_obs, n_series), the labels and the input kind."""
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=np.float64), X.index, X.columns, "frame", None
    if isinstance(X, pd.Series):
        values = X.to_numpy(dtype=np.float64)[:, np.newaxis]
        return values, X.index, None, "series", X.name
    try:
        arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("X must be a sequence of numbers or a DataFrame") from exc
    if arr.ndim == 1:
        return arr[:, np.newaxis], None, None, "array1d", None
    if arr.ndim == 2:
        return arr, None, None, "array2d", None
    raise ValueError(f"X must be one- or two-dimensional; got shape {arr.shape}")


def _time_regression(
    t: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS of each column of ``values`` on ``t``: slope, intercept and R^2."""
    t_centered = t - t.mean()
    y_mean = values.mean(axis=0)
    slope = t_centered @ (values - y_mean) / (t_centered @ t_centered)
    intercept = y_mean - slope * t.mean()
    fitted = intercept + np.outer(t, slope)
    ss_res = ((values - fitted) ** 2).sum(axis=0)
    ss_tot = ((values - y_mean) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(
            ss_tot > 0.0,
            1.0 - ss_res / np.where(ss_tot > 0.0, ss_tot, 1.0),
            np.where(ss_res == 0.0, 1.0, 0.0),
        )
    return slope, intercept, r2


_QUARTERLY_MODELS = {
    "foster": ("ar", "intercept"),
    "griffin_watts": ("ma", "seasonal_ma"),
    "brown_rozeff": ("ar", "seasonal_ma", "intercept"),
}


def _quarterly_residuals(
    y: np.ndarray, model: str, s: int, params: dict[str, float]
) -> np.ndarray:
    """Conditional residuals for t = s + 1, ..., n - 1 (pre-sample shocks zero)."""
    n = y.size
    ar = params.get("ar", 0.0)
    ma = params.get("ma", 0.0)
    sma = params.get("seasonal_ma", 0.0)
    delta = params.get("intercept", 0.0)
    e = np.zeros(n)
    for t in range(s + 1, n):
        if model == "griffin_watts":
            z = (y[t] - y[t - 1]) - (y[t - s] - y[t - s - 1])
            e[t] = z + ma * e[t - 1] + sma * e[t - s] - ma * sma * e[t - s - 1]
        else:
            w = y[t] - y[t - s]
            w_prev = y[t - 1] - y[t - 1 - s]
            e[t] = w - ar * w_prev - delta + sma * e[t - s]
    return e[s + 1 :]


class QuarterlyEarningsModel(BaseEstimator):
    r"""Seasonal time-series models of quarterly earnings per share.

    Chapter 11 lists three seasonal ARIMA models that forecast next
    quarter's EPS better than simple averages of past growth:

    * ``"foster"`` (Foster, 1977), SARIMA :math:`(1,0,0)\times(0,1,0)_4`:
      :math:`EPS_t = \phi_1 EPS_{t-1} + EPS_{t-4} - \phi_1 EPS_{t-5} +
      \theta_0 + \varepsilon_t`;
    * ``"griffin_watts"`` (Griffin, 1977; Watts, 1975), SARIMA
      :math:`(0,1,1)\times(0,1,1)_4`: :math:`EPS_t = EPS_{t-1} + EPS_{t-4} -
      EPS_{t-5} + \varepsilon_t - \theta_1 \varepsilon_{t-1} - \Theta
      \varepsilon_{t-4} + \theta_1 \Theta \varepsilon_{t-5}`;
    * ``"brown_rozeff"`` (Brown and Rozeff, 1979), SARIMA
      :math:`(1,0,0)\times(0,1,1)_4`: :math:`EPS_t = \phi_1 EPS_{t-1} +
      EPS_{t-4} - \phi_1 EPS_{t-5} + \theta_0 + \varepsilon_t - \Theta
      \varepsilon_{t-4}`.

    Parameters are estimated by conditional least squares (pre-sample
    shocks set to zero): ordinary least squares for the Foster model, a
    bounded nonlinear least-squares fit for the moving-average models.

    Parameters
    ----------
    model : {"foster", "griffin_watts", "brown_rozeff"}, default "foster"
        Which of the three models to fit.
    season : int, default 4
        Number of periods in a seasonal cycle (4 for quarterly data).

    Attributes
    ----------
    params_ : pandas.Series
        Estimated parameters of the model: ``ar`` (:math:`\phi_1`), ``ma``
        (:math:`\theta_1`), ``seasonal_ma`` (:math:`\Theta`) and
        ``intercept`` (:math:`\theta_0`), as applicable.
    residuals_ : ndarray or pandas.Series
        Fitted shocks :math:`\varepsilon_t` from period ``season + 1`` on,
        labelled with the index of ``X`` when it is a Series.
    sigma_ : float
        Standard deviation of the shocks (sum of squares over the degrees of
        freedom).
    n_features_in_ : int
        Always 1: the estimator fits one series.

    See Also
    --------
    HistoricalGrowth : Average growth rates of annual earnings.

    Notes
    -----
    The book prints the last moving-average term of the Griffin-Watts model
    with a minus sign and writes the Brown-Rozeff seasonal term as
    :math:`+\Theta \varepsilon_{t-4}` without :math:`\varepsilon_t`; the
    multiplicative forms above are the models as published (the sign of
    :math:`\Theta` is a convention). The book's verdict: these models beat
    simple forecasts for the next quarter, their edge fades with the
    horizon, analysts beat them, and for valuation, which needs annual
    earnings several years out, their costs usually exceed their benefits.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Time series models to predict earnings per share".
    .. [2] G. Foster, "Quarterly accounting data: time-series properties and
       predictive-ability results", *The Accounting Review* 52(1), 1977.
    .. [3] L. D. Brown and M. S. Rozeff, "Univariate time-series models of
       quarterly accounting earnings per share: a proposed model", *Journal
       of Accounting Research* 17(1), 1979.

    Examples
    --------
    A quarterly pattern that grows by 0.10 a year:

    >>> import numpy as np
    >>> from investval.growth import QuarterlyEarningsModel
    >>> pattern = np.array([1.0, 1.4, 0.8, 1.2])
    >>> eps = np.concatenate([pattern + 0.1 * k for k in range(8)])
    >>> QuarterlyEarningsModel(model="foster").fit(eps).forecast(4).round(2)
    array([1.8, 2.2, 1.6, 2. ])
    """

    def __init__(self, model: str = "foster", season: int = 4):
        self.model = model
        self.season = season

    def fit(self, X: Any, y: Any = None) -> QuarterlyEarningsModel:
        """Estimate the model from a series of quarterly EPS.

        Parameters
        ----------
        X : array_like or pandas.Series
            Earnings per share ordered from the oldest to the latest quarter;
            at least ``2 * season + 3`` observations and no missing values.
        y : None
            Ignored; present for API consistency.

        Returns
        -------
        self : QuarterlyEarningsModel
            The fitted estimator.
        """
        if self.model not in _QUARTERLY_MODELS:
            check_option(self.model, "model", tuple(_QUARTERLY_MODELS))
        names = _QUARTERLY_MODELS[self.model]
        s = _positive_int(self.season, "season")
        values, index = as_1d(X, "X")
        if values.size < 2 * s + 3:
            raise ValueError(
                f"QuarterlyEarningsModel needs at least {2 * s + 3} observations; "
                f"got {values.size}"
            )
        if not np.isfinite(values).all():
            raise ValueError("X must not contain missing or infinite values")
        w = values[s:] - values[:-s]
        design = np.column_stack([np.ones(w.size - 1), w[:-1]])
        (delta, ar), *_ = np.linalg.lstsq(design, w[1:], rcond=None)
        start = {"ar": ar, "ma": 0.0, "seasonal_ma": 0.0, "intercept": delta}
        params = {name: float(start[name]) for name in names}
        if self.model != "foster":
            from scipy.optimize import least_squares

            bounds = {"ar": 0.999, "ma": 0.999, "seasonal_ma": 0.999}
            lower = [-bounds.get(name, np.inf) for name in names]
            upper = [bounds.get(name, np.inf) for name in names]
            x0 = np.clip([params[name] for name in names], lower, upper)
            fit = least_squares(
                lambda p: _quarterly_residuals(
                    values, self.model, s, dict(zip(names, p, strict=True))
                ),
                x0,
                bounds=(lower, upper),
            )
            params = dict(zip(names, map(float, fit.x), strict=True))
        residuals = _quarterly_residuals(values, self.model, s, params)
        dof = max(residuals.size - len(names), 1)
        self.params_ = pd.Series(params, name="params")
        self.residuals_ = (
            residuals
            if index is None
            else pd.Series(residuals, index=index[s + 1 :], name="residuals")
        )
        self.sigma_ = float(np.sqrt(residuals @ residuals / dof))
        self.n_features_in_ = 1
        self._history = values
        return self

    def forecast(self, n_periods: int = 1) -> np.ndarray:
        """Forecast the next quarters, setting future shocks to zero.

        Parameters
        ----------
        n_periods : int, default 1
            Number of quarters to forecast.

        Returns
        -------
        ndarray of shape (n_periods,)
            Expected EPS of the next ``n_periods`` quarters.
        """
        check_is_fitted(self)
        h = _positive_int(n_periods, "n_periods")
        s = int(self.season)
        p = self.params_
        ar = float(p.get("ar", 0.0))
        ma = float(p.get("ma", 0.0))
        sma = float(p.get("seasonal_ma", 0.0))
        delta = float(p.get("intercept", 0.0))
        y = np.concatenate([self._history, np.zeros(h)])
        resid = np.asarray(self.residuals_, dtype=np.float64)
        e = np.concatenate([np.zeros(s + 1), resid, np.zeros(h)])
        n = self._history.size
        for t in range(n, n + h):
            if self.model == "griffin_watts":
                y[t] = (
                    y[t - 1]
                    + y[t - s]
                    - y[t - s - 1]
                    - ma * e[t - 1]
                    - sma * e[t - s]
                    + ma * sma * e[t - s - 1]
                )
            else:
                w_prev = y[t - 1] - y[t - 1 - s]
                y[t] = y[t - s] + ar * w_prev + delta - sma * e[t - s]
        return y[n:]


def weighted_growth_estimate(estimates: Any, weights: Any) -> Any:
    r"""Weighted average of growth estimates from different sources.

    The book suggests weighting analysts' forecasts more heavily when there
    is significant recent information about the firm, when many analysts
    follow it, when they disagree little and when their past forecasts have
    been accurate; and weighting historical and fundamental estimates more
    heavily otherwise. The weights are a judgement; this function only keeps
    the arithmetic straight.

    Parameters
    ----------
    estimates : array_like, pandas.Series or pandas.DataFrame
        Growth estimates along the last axis (for a DataFrame, one row per
        firm and one column per source).
    weights : array_like or pandas.Series
        Non-negative weight of each source; they need not sum to one. A
        Series is aligned with the index of a Series of estimates or the
        columns of a DataFrame.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\sum_i w_i g_i / \sum_i w_i`, one value per row.

    Raises
    ------
    ValueError
        If ``weights`` does not match the estimates, or (when the
        ``invalid`` option is ``"raise"``) if a weight is negative or all
        weights are zero.

    See Also
    --------
    HistoricalGrowth : Historical estimates.
    fundamental_growth_eps : Fundamental estimates.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "How to use analyst forecasts in estimating future growth".

    Examples
    --------
    >>> from investval.growth import weighted_growth_estimate
    >>> round(weighted_growth_estimate([0.10, 0.20, 0.06], [0.5, 0.25, 0.25]), 4)
    0.115
    """
    labels = None
    if isinstance(estimates, pd.DataFrame):
        if isinstance(weights, pd.Series):
            weights = weights.reindex(estimates.columns)
        labels = estimates.index
    elif isinstance(estimates, pd.Series) and isinstance(weights, pd.Series):
        weights = weights.reindex(estimates.index)
    est = np.asarray(estimates, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or est.ndim == 0 or w.shape[0] != est.shape[-1]:
        raise ValueError(
            "weights must be one-dimensional with the same length as the last "
            "axis of estimates"
        )
    if np.isnan(w).any():
        raise ValueError("weights must give a weight to every estimate")
    mask = domain_check(
        bool((w < 0.0).any() or w.sum() <= 0.0),
        "weights must be non-negative with a positive sum",
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (est * w).sum(axis=-1) / w.sum()
    result = apply_mask(result, mask)
    if labels is not None:
        return pd.Series(np.asarray(result), index=labels)
    return finalize(result)


# ---------------------------------------------------------------------------
# Fundamental growth
# ---------------------------------------------------------------------------


def fundamental_growth_eps(
    retention_ratio: FloatLike,
    roe: FloatLike,
    *,
    base_roe: FloatLike | None = None,
    existing_roe: FloatLike | None = None,
    n_years: FloatLike = 1,
) -> Any:
    r"""Growth of earnings per share from the retention ratio and the ROE.

    A firm that retains a share *b* of its earnings and earns *ROE* on the
    new equity grows its EPS at :math:`b \times ROE` (no new shares are
    issued). If the return on the *existing* equity changes as well, the
    change adds "efficiency" growth:

    .. math::

        g = b \times ROE + \left[\left(\frac{ROE_{existing}}{ROE_{base}}
        \right)^{1/n} - 1\right],

    which for a one-year change is the book's
    :math:`(ROE_t - ROE_{t-1}) / ROE_{t-1}`.

    Parameters
    ----------
    retention_ratio : float, array_like or pandas object
        Share of earnings retained, :math:`1 - \text{payout ratio}`.
    roe : float, array_like or pandas object
        Return on equity earned on new investments.
    base_roe : float, array_like or pandas object, optional
        Current return on the existing equity (net income over book equity
        at the start of the year). Give it to add the efficiency term.
    existing_roe : float, array_like or pandas object, optional
        Return the existing equity will earn after ``n_years``. Defaults to
        ``roe``: existing and new investments end up earning the same.
    n_years : float, array_like or pandas object, default 1
        Number of years over which the return on existing equity moves from
        ``base_roe`` to ``existing_roe``; the efficiency growth is spread
        evenly (compounded) over them.

    Returns
    -------
    float, ndarray or pandas object
        Expected annual growth rate of EPS.

    Raises
    ------
    ValueError
        If ``base_roe``, ``existing_roe`` or ``n_years`` is not positive and
        the ``invalid`` option is ``"raise"``, or if ``existing_roe`` is
        given without ``base_roe``.

    See Also
    --------
    fundamental_growth_net_income : Growth of net income.
    fundamental_growth_ebit : Growth of operating income.
    roe_from_roc : ROE as a function of the return on capital and leverage.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Fundamental determinants of growth: growth in earnings per
       share" and "Effect of changing return on equity".

    Examples
    --------
    Consolidated Edison retains 36 % of its earnings and earns a 9.79 %
    ROE (book illustration 11.5):

    >>> from investval.growth import fundamental_growth_eps
    >>> round(fundamental_growth_eps(0.36, 0.0979), 4)
    0.0352

    If the ROE on existing and new investments rises to 11 % next year
    (illustration 11.8):

    >>> round(fundamental_growth_eps(0.36, 0.11, base_roe=0.0979), 4)
    0.1632
    """
    return _fundamental_growth(
        retention_ratio,
        roe,
        base_roe,
        existing_roe,
        n_years,
        ("roe", "base_roe", "existing_roe"),
    )


def fundamental_growth_net_income(
    equity_reinvestment_rate: FloatLike,
    roe: FloatLike,
    *,
    base_roe: FloatLike | None = None,
    existing_roe: FloatLike | None = None,
    n_years: FloatLike = 1,
) -> Any:
    r"""Growth of net income from the equity reinvestment rate and the ROE.

    Net income can grow faster than EPS because a firm can issue new equity;
    the right measure of reinvestment is then the equity reinvestment rate
    (net capital expenditure plus the change in working capital, minus net
    new debt, over net income), which can exceed 100 %:

    .. math::

        g_{NI} = \text{equity reinvestment rate} \times ROE
        + \left[\left(\frac{ROE_{existing}}{ROE_{base}}\right)^{1/n} - 1\right].

    Parameters
    ----------
    equity_reinvestment_rate : float, array_like or pandas object
        Share of net income reinvested in the firm, see
        :func:`equity_reinvestment_rate`.
    roe : float, array_like or pandas object
        Return on equity earned on new investments (the non-cash ROE in an
        FCFE valuation).
    base_roe : float, array_like or pandas object, optional
        Current return on the existing equity; adds the efficiency term.
    existing_roe : float, array_like or pandas object, optional
        Return on existing equity after ``n_years``; defaults to ``roe``.
    n_years : float, array_like or pandas object, default 1
        Years over which the return on existing equity changes.

    Returns
    -------
    float, ndarray or pandas object
        Expected annual growth rate of net income.

    Raises
    ------
    ValueError
        If ``base_roe``, ``existing_roe`` or ``n_years`` is not positive and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    equity_reinvestment_rate : The reinvestment input.
    fundamental_growth_eps : The same formula with the retention ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Growth in net income", and ch. 14, "Estimating growth in
       FCFE".

    Examples
    --------
    Coca-Cola reinvested 12.64 % of its net income in 2010 and earned a
    46.59 % ROE (book illustration 11.6):

    >>> from investval.growth import fundamental_growth_net_income
    >>> round(fundamental_growth_net_income(0.1264, 0.4659), 4)
    0.0589
    """
    return _fundamental_growth(
        equity_reinvestment_rate,
        roe,
        base_roe,
        existing_roe,
        n_years,
        ("roe", "base_roe", "existing_roe"),
    )


def fundamental_growth_ebit(
    reinvestment_rate: FloatLike,
    roc: FloatLike,
    *,
    base_roc: FloatLike | None = None,
    existing_roc: FloatLike | None = None,
    n_years: FloatLike = 1,
) -> Any:
    r"""Growth of operating income from the reinvestment rate and the ROC.

    .. math::

        g_{EBIT} = \text{reinvestment rate} \times ROC
        + \left[\left(\frac{ROC_{existing}}{ROC_{base}}\right)^{1/n} - 1\right],

    where the bracket is the efficiency growth that comes from a change in
    the return on existing assets (zero when ``base_roc`` is not given).
    The book prints the one-year efficiency term as
    :math:`(ROC_t - ROC_{t-1}) / ROC_t`, but its example divides by
    :math:`ROC_{t-1}`, which is what this function does.

    Parameters
    ----------
    reinvestment_rate : float, array_like or pandas object
        Share of after-tax operating income reinvested in net capital
        expenditure and working capital, see :func:`reinvestment_rate`.
    roc : float, array_like or pandas object
        After-tax return on capital earned on new investments (the marginal
        return).
    base_roc : float, array_like or pandas object, optional
        Current return on the existing invested capital; adds the
        efficiency term.
    existing_roc : float, array_like or pandas object, optional
        Return on existing capital after ``n_years``; defaults to ``roc``.
    n_years : float, array_like or pandas object, default 1
        Years over which the return on existing capital changes, linearly in
        the book's Motorola example; the change is compounded evenly.

    Returns
    -------
    float, ndarray or pandas object
        Expected annual growth rate of operating income.

    Raises
    ------
    ValueError
        If ``base_roc``, ``existing_roc`` or ``n_years`` is not positive and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    reinvestment_rate : The reinvestment input.
    return_on_capital : The return input.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Growth in operating income".

    Examples
    --------
    Tata Motors reinvested 116.83 % of its after-tax operating income and
    earned 11.81 % on capital in 2009 (book illustration 11.9):

    >>> from investval.growth import fundamental_growth_ebit
    >>> round(fundamental_growth_ebit(1.1683, 0.1181), 4)
    0.138

    Motorola's ROC rising from 12.18 % to 17.22 % over five years
    (illustration 11.11):

    >>> round(fundamental_growth_ebit(0.5299, 0.1722, base_roc=0.1218, n_years=5), 4)
    0.163
    """
    return _fundamental_growth(
        reinvestment_rate,
        roc,
        base_roc,
        existing_roc,
        n_years,
        ("roc", "base_roc", "existing_roc"),
    )


def marginal_return(change_in_earnings: FloatLike, change_in_capital: FloatLike) -> Any:
    r"""Marginal return: the change in earnings over the change in capital.

    The average return (earnings over book capital) mixes old and new
    projects; the marginal return measures what the latest investments earn.
    For the marginal ROE use the change in net income in year *t* over the
    change in book equity in year *t - 1*; for the marginal ROC, after-tax
    operating income over invested capital.

    Parameters
    ----------
    change_in_earnings : float, array_like or pandas object
        Change in net income (or after-tax operating income).
    change_in_capital : float, array_like or pandas object
        Change in book equity (or invested capital); must be non-zero.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\Delta E / \Delta C`.

    Raises
    ------
    ValueError
        If ``change_in_capital`` is zero and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    return_on_capital : Average return on capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, box "Marginal and average returns".

    Examples
    --------
    Disney's net income rose from $3,307 million to $3,963 million while its
    book equity rose from $33,667 million to $35,425 million:

    >>> from investval.growth import marginal_return
    >>> round(marginal_return(3963.0 - 3307.0, 35425.0 - 33667.0), 4)
    0.3732
    """
    e, c = prepare(change_in_earnings, change_in_capital)
    mask = domain_check(c == 0.0, "change_in_capital must be non-zero")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = e / c
    return finalize(apply_mask(result, mask))


def reinvestment_rate(
    capex: FloatLike,
    depreciation: FloatLike,
    change_in_working_capital: FloatLike,
    ebit: FloatLike,
    tax_rate: FloatLike,
    *,
    aggregate: bool = False,
) -> Any:
    r"""Share of after-tax operating income reinvested in the business.

    .. math::

        \text{reinvestment rate} = \frac{\text{capex} - \text{depreciation}
        + \Delta \text{working capital}}{EBIT (1 - t)}.

    Research and development and acquisitions count as capital expenditure,
    consistently with the treatment of operating income (ch. 9). The rate of
    a single year is volatile; the book prefers an average over several
    years, best computed as the ratio of the totals (``aggregate=True``).

    Parameters
    ----------
    capex : float, array_like or pandas object
        Capital expenditure.
    depreciation : float, array_like or pandas object
        Depreciation and amortisation.
    change_in_working_capital : float, array_like or pandas object
        Change in non-cash working capital.
    ebit : float, array_like or pandas object
        Operating income. Pass after-tax operating income with
        ``tax_rate=0``.
    tax_rate : float, array_like or pandas object
        Tax rate on operating income (the book uses the effective rate).
    aggregate : bool, default False
        Sum numerator and denominator over the periods (the last axis of an
        array, the index of a Series, the columns of a DataFrame) and return
        the pooled rate.

    Returns
    -------
    float, ndarray or pandas object
        Reinvestment rate, one value per period or (``aggregate=True``) per
        series.

    Raises
    ------
    ValueError
        If after-tax operating income is not positive and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    fundamental_growth_ebit : Growth from reinvestment and ROC.
    equity_reinvestment_rate : Reinvestment of equity investors.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Reinvestment rate".

    Examples
    --------
    Tata Motors in 2009 (book illustration 11.9), effective tax rate 21 %:

    >>> from investval.growth import reinvestment_rate
    >>> round(reinvestment_rate(40291.0, 25072.0, 957.0, 17527.0, 0.21), 4)
    1.1683
    """
    cx, dep, dwc, e, t = prepare(
        capex, depreciation, change_in_working_capital, ebit, tax_rate
    )
    return _ratio(
        cx - dep + dwc,
        e * (1.0 - t),
        aggregate,
        "ebit * (1 - tax_rate) must be positive",
    )


def equity_reinvestment_rate(
    capex: FloatLike,
    depreciation: FloatLike,
    change_in_working_capital: FloatLike,
    net_borrowing: FloatLike,
    net_income: FloatLike,
    *,
    aggregate: bool = False,
) -> Any:
    r"""Share of net income reinvested by equity investors.

    .. math::

        \text{equity reinvestment rate} = \frac{\text{capex} -
        \text{depreciation} + \Delta \text{working capital} -
        (\text{new debt} - \text{debt repaid})}{\text{net income}}.

    Unlike the retention ratio it can exceed 100 %, because the firm can
    raise new equity. It equals :math:`1 - FCFE / \text{net income}`.

    Parameters
    ----------
    capex : float, array_like or pandas object
        Capital expenditure. Pass net capital expenditure with
        ``depreciation=0`` when only the difference is known.
    depreciation : float, array_like or pandas object
        Depreciation and amortisation.
    change_in_working_capital : float, array_like or pandas object
        Change in non-cash working capital.
    net_borrowing : float, array_like or pandas object
        New debt issued minus debt repaid.
    net_income : float, array_like or pandas object
        Net income; must be positive.
    aggregate : bool, default False
        Pool the periods: sum numerator and denominator over the last axis
        (the index of a Series) before dividing.

    Returns
    -------
    float, ndarray or pandas object
        Equity reinvestment rate.

    Raises
    ------
    ValueError
        If net income is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    fundamental_growth_net_income : Growth from equity reinvestment and ROE.
    investval.dcf.fcfe : Free cash flow to equity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Growth in net income", and ch. 14, "Estimating growth in
       FCFE".

    Examples
    --------
    Coca-Cola in 2010 (book illustration 11.6): net capital expenditure
    $3,006 million, working capital up $335 million, net debt issued $1,848
    million, net income $11,809 million:

    >>> from investval.growth import equity_reinvestment_rate
    >>> round(equity_reinvestment_rate(3006.0, 0.0, 335.0, 1848.0, 11809.0), 4)
    0.1264
    """
    cx, dep, dwc, nb, ni = prepare(
        capex, depreciation, change_in_working_capital, net_borrowing, net_income
    )
    return _ratio(cx - dep + dwc - nb, ni, aggregate, "net_income must be positive")


# ---------------------------------------------------------------------------
# Growth of firms with negative earnings
# ---------------------------------------------------------------------------


def revenue_growth_from_market_share(
    base_revenue: FloatLike,
    market_size: FloatLike,
    market_growth: FloatLike,
    market_share: FloatLike,
    n_years: FloatLike,
) -> Any:
    r"""Revenue growth needed to reach a target market share.

    Working backwards from the share of the market a young firm is expected
    to win when it matures gives a discipline to revenue forecasts:

    .. math::

        g = \left(\frac{M_0 (1 + g_M)^n \, s}{R_0}\right)^{1/n} - 1.

    Parameters
    ----------
    base_revenue : float, array_like or pandas object
        Current revenue of the firm.
    market_size : float, array_like or pandas object
        Current revenue of the whole market, in the same unit.
    market_growth : float, array_like or pandas object
        Expected annual growth of the market.
    market_share : float, array_like or pandas object
        Share of the market the firm is expected to have after ``n_years``.
    n_years : float, array_like or pandas object
        Number of years to reach the target share.

    Returns
    -------
    float, ndarray or pandas object
        Compounded annual revenue growth.

    Raises
    ------
    ValueError
        If revenue, market size, share or ``n_years`` is not positive, or the
        market growth is not above -100 %, and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    revenue_projection : Revenue and operating income year by year.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, box "Market size, market share and revenue growth".

    Examples
    --------
    An online toy retailer with $100 million of revenue aiming at 5 % of a
    $70 billion market that grows 3 % a year, in ten years:

    >>> from investval.growth import revenue_growth_from_market_share
    >>> round(revenue_growth_from_market_share(0.1, 70.0, 0.03, 0.05, 10), 4)
    0.4698
    """
    r0, m0, gm, s, n = prepare(
        base_revenue, market_size, market_growth, market_share, n_years
    )
    mask = combine_masks(
        domain_check(
            (r0 <= 0.0) | (m0 <= 0.0) | (s <= 0.0),
            "base_revenue, market_size and market_share must be positive",
        ),
        domain_check(gm <= -1.0, "market_growth must be greater than -1"),
        domain_check(n <= 0.0, "n_years must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        target = m0 * (1.0 + gm) ** n * s
        result = (target / r0) ** (1.0 / n) - 1.0
    return finalize(apply_mask(result, mask))


def transition_path(
    start: FloatLike,
    end: FloatLike,
    n_years: int,
    *,
    gap_closed: float | None = None,
) -> Any:
    r"""Year-by-year path of an input moving from its current to its target level.

    Multi-stage models move growth, payout, reinvestment, beta and margins
    from their high-growth to their stable values. The book uses two rules:

    * **linear** (default): equal steps reaching the target in the last
      year, :math:`x_k = x_0 + (x^* - x_0) k / n` for :math:`k = 1, \ldots,
      n` (transition periods of three-stage models);
    * **closing a fraction of the gap** each year,
      :math:`x_k = x^* + (x_0 - x^*) (1 - f)^k` (operating margins of young
      firms, illustration 11.13), which approaches the target without
      reaching it.

    Parameters
    ----------
    start : float, array_like or pandas.Series
        Current value :math:`x_0` (not part of the path).
    end : float, array_like or pandas.Series
        Target value :math:`x^*`.
    n_years : int
        Length of the path.
    gap_closed : float, optional
        Fraction *f* of the remaining gap closed each year, in (0, 1]; for
        example 0.5 for a margin that moves halfway to its target every
        year. ``None`` gives the linear path.

    Returns
    -------
    ndarray or pandas.DataFrame
        Values for years 1 to ``n_years`` along the last axis: an array of
        shape ``broadcast(start, end).shape + (n_years,)``, or a DataFrame
        with one row per label of a Series input and columns 1, ...,
        ``n_years``.

    Raises
    ------
    ValueError
        If ``n_years`` is not a positive integer, or ``gap_closed`` is
        outside (0, 1] and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    revenue_projection : Uses a margin path.
    investval.dcf.ddm_three_stage : Linear transition of growth and payout.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Operating margin forecasts", and ch. 13, "Three-stage
       dividend discount model".

    Examples
    --------
    Coca-Cola's growth falling from 9.10 % to 3 % over five years (book
    illustration 13.8):

    >>> from investval.growth import transition_path
    >>> transition_path(0.091, 0.03, 5).round(4)
    array([0.0788, 0.0666, 0.0544, 0.0422, 0.03  ])

    Linkedin's operating margin moving halfway from 8.23 % to 15 % each year
    (illustration 11.13):

    >>> transition_path(0.0823, 0.15, 3, gap_closed=0.5).round(4)
    array([0.1162, 0.1331, 0.1415])
    """
    n = _positive_int(n_years, "n_years")
    if isinstance(start, pd.DataFrame) or isinstance(end, pd.DataFrame):
        raise TypeError("start and end must be scalars, arrays or Series")
    labels = None
    if isinstance(start, pd.Series) and isinstance(end, pd.Series):
        start, end = start.align(end)
    for x in (start, end):
        if isinstance(x, pd.Series):
            labels = x.index
    k = np.arange(1, n + 1, dtype=np.float64)
    mask = None
    if gap_closed is None:
        weights = k / n
    else:
        f = float(gap_closed)
        mask = domain_check(not (0.0 < f <= 1.0), "gap_closed must be in (0, 1]")
        weights = 1.0 - (1.0 - f) ** k
    s = np.asarray(start, dtype=np.float64)[..., np.newaxis]
    e = np.asarray(end, dtype=np.float64)[..., np.newaxis]
    path = s + (e - s) * weights
    if mask is not None:
        path = np.full_like(path, np.nan)
    if labels is not None:
        return pd.DataFrame(path, index=labels, columns=pd.RangeIndex(1, n + 1))
    return path


def reinvestment_from_sales_to_capital(
    change_in_revenue: FloatLike, sales_to_capital: FloatLike
) -> Any:
    r"""Reinvestment needed to support a revenue increase.

    The sales-to-capital ratio measures the revenue each dollar of invested
    capital generates; dividing the expected change in revenue by it gives
    the reinvestment (capital expenditure, acquisitions, working capital)
    the growth requires. A lower ratio means more reinvestment and lower
    cash flows.

    Parameters
    ----------
    change_in_revenue : float, array_like or pandas object
        Expected change in revenue over the year.
    sales_to_capital : float, array_like or pandas object
        Revenue per unit of invested capital, from the firm's history (the
        change in revenue over the reinvestment of a year) or the industry
        average; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\Delta \text{revenue} / (\text{sales} / \text{capital})`.

    Raises
    ------
    ValueError
        If ``sales_to_capital`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    revenue_projection : Applies the ratio year by year.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Sales to capital ratios".

    Examples
    --------
    A $1 billion increase in revenue at a sales-to-capital ratio of 2.5:

    >>> from investval.growth import reinvestment_from_sales_to_capital
    >>> reinvestment_from_sales_to_capital(1000.0, 2.5)
    400.0
    """
    dr, s2c = prepare(change_in_revenue, sales_to_capital)
    mask = domain_check(s2c <= 0.0, "sales_to_capital must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = dr / s2c
    return finalize(apply_mask(result, mask))


def _per_period(x: Any, n: int, name: str) -> np.ndarray:
    """Broadcast a scalar or check a per-period sequence of length ``n``."""
    if np.ndim(x) == 0 and not isinstance(x, pd.Series):
        return np.full(n, float(x))
    values, _ = as_1d(x, name)
    if values.size != n:
        raise ValueError(
            f"{name} must be a scalar or have one value per period ({n}); "
            f"got {values.size}"
        )
    return values


def _taxes_with_nol(
    ebit: np.ndarray, tax_rate: float, nol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Taxes when losses are carried forward and no tax is paid on losses."""
    taxes = np.zeros_like(ebit)
    remaining = np.zeros_like(ebit)
    carry = nol
    for i, income in enumerate(ebit):
        if income <= 0.0:
            carry += -income
        else:
            used = min(carry, income)
            carry -= used
            taxes[i] = tax_rate * (income - used)
        remaining[i] = carry
    return taxes, remaining


def revenue_projection(
    base_revenue: float,
    revenue_growth: Any,
    operating_margin: Any,
    *,
    sales_to_capital: Any = None,
    base_invested_capital: float | None = None,
    tax_rate: float | None = None,
    nol: float = 0.0,
) -> pd.DataFrame:
    r"""Revenue, operating income and reinvestment of a growing firm, year by year.

    For firms that lose money today the book forecasts revenue growth first,
    applies an operating margin that moves towards a target, and ties
    reinvestment to the revenue increase through a sales-to-capital ratio.
    The return on capital implied by these assumptions (after-tax operating
    income over the capital invested at the start of the year) is the check:
    it should approach the industry average and the cost of capital.

    Parameters
    ----------
    base_revenue : float
        Revenue of the current year (year 0).
    revenue_growth : array_like or pandas.Series
        Revenue growth of each forecast year; its length sets the horizon
        and a Series index labels the rows.
    operating_margin : float or array_like
        Pre-tax operating margin (EBIT over revenue) of each year, for
        example from :func:`transition_path`.
    sales_to_capital : float or array_like, optional
        Sales-to-capital ratio of each year; adds the reinvestment column.
    base_invested_capital : float, optional
        Invested capital at the start of year 1; with ``sales_to_capital``
        adds the invested capital column (start of each year).
    tax_rate : float, optional
        Marginal tax rate; adds taxes, after-tax operating income and the
        remaining loss carryforward. No tax is paid on losses, which are
        carried forward and offset against later profits. With
        ``base_invested_capital`` adds the return on capital.
    nol : float, default 0.0
        Net operating loss carried forward from past years.

    Returns
    -------
    pandas.DataFrame
        One row per year with the columns ``revenue_growth``, ``revenue``,
        ``operating_margin`` and ``ebit``, then, when the inputs allow,
        ``taxes``, ``ebit_after_tax``, ``nol``, ``reinvestment``,
        ``invested_capital`` and ``roc``.

    Raises
    ------
    ValueError
        If a per-year input has the wrong length, ``base_invested_capital``
        is given without ``sales_to_capital``, or (with the ``invalid``
        option ``"raise"``) if ``base_revenue``, ``base_invested_capital`` or
        a sales-to-capital ratio is not positive, or ``nol`` is negative.

    See Also
    --------
    transition_path : Margin paths towards a target.
    reinvestment_from_sales_to_capital : The reinvestment rule.
    revenue_growth_from_market_share : Growth implied by a target market share.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 11, "Negative return on capital scenario".

    Examples
    --------
    Linkedin (book illustrations 11.12-11.14): revenue of $243 million
    growing 80 % and then 70 %, margin moving halfway from 8.23 % to 15 %
    each year, sales-to-capital ratio 2.2, invested capital $126 million:

    >>> from investval.growth import revenue_projection, transition_path
    >>> margins = transition_path(0.0823, 0.15, 2, gap_closed=0.5)
    >>> table = revenue_projection(
    ...     243.0,
    ...     [0.80, 0.70],
    ...     margins,
    ...     sales_to_capital=2.2,
    ...     base_invested_capital=126.0,
    ... )
    >>> table[["revenue", "ebit", "reinvestment", "invested_capital"]].round(1)
            revenue  ebit  reinvestment  invested_capital
    period
    1         437.4  50.8          88.4             126.0
    2         743.6  99.0         139.2             214.4
    """
    growth, index = as_1d(revenue_growth, "revenue_growth")
    n = growth.size
    margin = _per_period(operating_margin, n, "operating_margin")
    r0 = float(base_revenue)
    mask = domain_check(r0 <= 0.0, "base_revenue must be positive")
    if base_invested_capital is not None and sales_to_capital is None:
        raise ValueError("base_invested_capital requires sales_to_capital")
    revenue = r0 * np.cumprod(1.0 + growth)
    if mask is not None:
        revenue = np.full(n, np.nan)
    ebit = revenue * margin
    table: dict[str, np.ndarray] = {
        "revenue_growth": growth,
        "revenue": revenue,
        "operating_margin": margin,
        "ebit": ebit,
    }
    after_tax = None
    if tax_rate is not None:
        carry = float(nol)
        nol_mask = domain_check(carry < 0.0, "nol must be non-negative")
        taxes, remaining = _taxes_with_nol(ebit, float(tax_rate), max(carry, 0.0))
        if nol_mask is not None:
            taxes = np.full(n, np.nan)
            remaining = np.full(n, np.nan)
        after_tax = ebit - taxes
        table.update(taxes=taxes, ebit_after_tax=after_tax, nol=remaining)
    if sales_to_capital is not None:
        s2c = _per_period(sales_to_capital, n, "sales_to_capital")
        change = np.diff(np.concatenate(([r0], revenue)))
        reinvestment = np.asarray(reinvestment_from_sales_to_capital(change, s2c))
        table["reinvestment"] = reinvestment
        if base_invested_capital is not None:
            k0 = float(base_invested_capital)
            k_mask = domain_check(k0 <= 0.0, "base_invested_capital must be positive")
            capital = k0 + np.concatenate(([0.0], np.cumsum(reinvestment)[:-1]))
            if k_mask is not None:
                capital = np.full(n, np.nan)
            table["invested_capital"] = capital
            if after_tax is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    table["roc"] = after_tax / capital
    if index is None:
        index = pd.RangeIndex(1, n + 1, name="period")
    return pd.DataFrame(table, index=index)
