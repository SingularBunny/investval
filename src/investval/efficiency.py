r"""Tests of market efficiency (book chapter 6).

A market is efficient when its price is an unbiased estimate of the true
value of an investment: prices can be wrong, but not predictably so, and no
group of investors can consistently earn more than the return that
compensates for risk once transaction costs are paid [1]_. An *excess* (or
*abnormal*) return is the actual return minus the return expected from a
risk and return model, so a test based on excess returns is a joint test of
the market and of that model; tests of predictability (serial correlation,
runs) implicitly assume constant expected returns (ch. 6, "Testing market
efficiency").

The module implements the tests the chapter describes:

* **Event studies** examine the market's reaction to information events
  (earnings, acquisitions, option listings). :class:`EventStudy` fits a
  market model on an estimation window and measures abnormal returns around
  each event; :func:`abnormal_return`, :func:`cumulative_abnormal_return`
  and :func:`abnormal_return_statistics` are its building blocks.
* **Portfolio studies** test strategies based on an observable
  characteristic (price-earnings ratio, market value, price-to-book ratio):
  :func:`assign_portfolios` sorts firms into classes,
  :func:`portfolio_return` computes the portfolio returns and
  :func:`compare_portfolios` tests whether their excess returns differ.
* **Time-series tests** of price changes: :func:`serial_correlation`,
  :func:`runs_test`, :func:`roll_spread` (the bid-ask bounce that biases
  serial correlation), and the trading rules :func:`filter_rule` and
  :func:`relative_strength`.
* **Anomalies and professional investors**: :func:`calendar_returns`
  (January and weekend effects) and :func:`performance_persistence` (do
  the best fund managers stay the best?).
* :func:`critical_t_value` gives the significance levels used to read the
  t-statistics.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 6,
   "Market efficiency: definition, tests and evidence".
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import special, stats

from ._results import Result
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
from .base import BaseEstimator, check_is_fitted

__all__ = [
    "EventStudy",
    "FilterRuleResult",
    "PersistenceResult",
    "PortfolioComparisonResult",
    "RunsTestResult",
    "SerialCorrelationResult",
    "abnormal_return",
    "abnormal_return_statistics",
    "assign_portfolios",
    "calendar_returns",
    "compare_portfolios",
    "critical_t_value",
    "cumulative_abnormal_return",
    "filter_rule",
    "performance_persistence",
    "portfolio_return",
    "relative_strength",
    "roll_spread",
    "runs_test",
    "serial_correlation",
]

_EVENT_MODELS = ("market", "capm", "market_adjusted", "mean_adjusted")
_MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_WEEKDAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _along_rows(x: Any, frame: pd.DataFrame) -> Any:
    """Broadcast a Series indexed like the rows of ``frame`` across its columns."""
    if (
        isinstance(x, pd.Series)
        and x.index.equals(frame.index)
        and not x.index.equals(frame.columns)
    ):
        values = np.repeat(
            x.to_numpy(dtype=np.float64)[:, None], frame.shape[1], axis=1
        )
        return pd.DataFrame(values, index=frame.index, columns=frame.columns)
    return x


def _to_frame(x: Any, name: str) -> pd.DataFrame:
    """Coerce a 1-D or 2-D input to a float DataFrame (rows = periods)."""
    if isinstance(x, pd.DataFrame):
        return x.astype(np.float64)
    if isinstance(x, pd.Series):
        return x.astype(np.float64).to_frame()
    (arr,) = prepare(x, names=[name])
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be one- or two-dimensional; got shape {arr.shape}"
        )
    return pd.DataFrame(arr)


def _columns(x: Any, name: str) -> tuple[np.ndarray, Any, str]:
    """Split an input into column vectors for per-series statistics.

    Returns the values as a 2-D array (periods x series), the column labels
    (DataFrame input only) and the output kind: ``"scalar"`` for a single
    series, ``"pandas"`` for a DataFrame, ``"array"`` for a 2-D array.
    """
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=np.float64), x.columns, "pandas"
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=np.float64)[:, None], None, "scalar"
    (arr,) = prepare(x, names=[name])
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr[:, None], None, "scalar"
    if arr.ndim == 2:
        return arr, None, "array"
    raise ValueError(f"{name} must be one- or two-dimensional; got shape {arr.shape}")


def _pack(values: np.ndarray, labels: Any, kind: str, name: str) -> Any:
    """Return per-series statistics in the kind of the input."""
    if kind == "scalar":
        return values[0].item()
    if kind == "pandas":
        return pd.Series(values, index=labels, name=name)
    return values


def _two_sided_t_p_value(t: Any, df: Any) -> Any:
    """Two-sided p-value of a t-statistic; ``nan`` when ``df < 1``."""
    t_arr = np.asarray(t, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        p = 2.0 * special.stdtr(np.where(df_arr >= 1, df_arr, 1.0), -np.abs(t_arr))
    return np.where(df_arr >= 1, p, np.nan)


def _row_mean_test(frame: pd.DataFrame) -> dict[str, Any]:
    """Cross-sectional mean, standard error and t-test of each row."""
    n = frame.notna().sum(axis=1)
    mean = frame.mean(axis=1)
    std = frame.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = std / np.sqrt(n)
        t = mean / se
    p = pd.Series(_two_sided_t_p_value(t, n - 1), index=frame.index)
    return {"n": n, "mean": mean, "se": se, "t": t, "p": p}


# ---------------------------------------------------------------------------
# Event studies
# ---------------------------------------------------------------------------


def abnormal_return(
    returns: FloatLike,
    market_return: FloatLike,
    beta: FloatLike = 1.0,
    *,
    alpha: FloatLike = 0.0,
    riskfree_rate: FloatLike = 0.0,
) -> Any:
    r"""Abnormal (excess) return: actual return minus the expected return.

    The expected return comes from a one-factor model with an optional
    intercept and risk-free rate,

    .. math::

        E(R_{jt}) = \alpha_j + r_f + \beta_j \, (R_{mt} - r_f),

    where :math:`R_{jt}` is the return of security *j* in period *t* and
    :math:`R_{mt}` the return of the market index. It covers the
    expected-return models used in the chapter's tests:

    * market-adjusted returns: :math:`\alpha = 0, \beta = 1` (the defaults),
      so the abnormal return is :math:`R_{jt} - R_{mt}`; at
      :math:`\beta = 1` the risk-free rate cancels;
    * the form of illustration 6.1: :math:`R_{jt} - \beta_j R_{mt}`
      (:math:`\alpha = 0, r_f = 0`);
    * the market model: :math:`R_{jt} - (\alpha_j + \beta_j R_{mt})` with
      the regression intercept and slope;
    * the capital asset pricing model (CAPM):
      :math:`R_{jt} - [r_f + \beta_j (R_{mt} - r_f)]`. Averaged over time
      for a fund or a portfolio this is Jensen's alpha (Jensen, 1968), the
      measure of fund performance in the chapter.

    Parameters
    ----------
    returns : float, array_like or pandas object
        Actual returns :math:`R_{jt}` of the security or portfolio, as
        decimals (0.015 for 1.5 %).
    market_return : float, array_like or pandas object
        Return :math:`R_{mt}` of the market index over the same periods.
    beta : float, array_like or pandas object, default 1.0
        Sensitivity of the security to the market.
    alpha : float, array_like or pandas object, default 0.0
        Intercept of the market model (zero for the CAPM).
    riskfree_rate : float, array_like or pandas object, default 0.0
        Risk-free rate :math:`r_f` per period (a daily rate for daily
        returns); it matters only when ``beta`` differs from one.

    Returns
    -------
    float, ndarray or pandas object
        :math:`AR_{jt} = R_{jt} - E(R_{jt})`. When ``returns`` is a
        DataFrame (periods x securities), a Series indexed like its rows,
        such as market returns by date, applies row by row; a Series
        indexed like its columns, such as betas, applies column by column.

    See Also
    --------
    EventStudy : Estimates the model and the abnormal returns around events.
    cumulative_abnormal_return : Cumulates abnormal returns over the window.

    Notes
    -----
    With daily returns the risk-free rate is usually neglected
    (:math:`r_f = 0`), and the CAPM form reduces to
    :math:`R_{jt} - \beta_j R_{mt}`, the form of illustration 6.1.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Event study" and illustration 6.1.
    .. [2] M. C. Jensen, "The performance of mutual funds in the period
       1945-1964", *Journal of Finance* 23(2), 1968.

    Examples
    --------
    A stock with a beta of 1.2 returns 1.5 % on a day the market index
    returns 1 % (made-up numbers). Measured as in illustration 6.1,
    :math:`R - \beta R_m`, its abnormal return is 0.3 %:

    >>> from investval.efficiency import abnormal_return
    >>> round(abnormal_return(returns=0.015, market_return=0.01, beta=1.2), 6)
    0.003

    Risk-adjusted performance of a fund (end-of-chapter problem 14): the
    fund returned 16 % a year (11 % price appreciation plus a 5 % dividend
    yield) with a beta of 0.8, the market index also returned 16 % and the
    risk-free rate was 6 %:

    >>> round(
    ...     abnormal_return(
    ...         returns=0.16, market_return=0.16, beta=0.8, riskfree_rate=0.06
    ...     ),
    ...     6,
    ... )
    0.02
    """
    r, m, b, a, rf = prepare(returns, market_return, beta, alpha, riskfree_rate)
    if isinstance(r, pd.DataFrame):
        m, b, a, rf = (_along_rows(x, r) for x in (m, b, a, rf))
    expected = a + rf + b * (m - rf)
    return finalize(r - expected)


def cumulative_abnormal_return(abnormal_returns: FloatLike, *, axis: int = 0) -> Any:
    r"""Cumulative abnormal return (CAR) over an event window.

    The cumulative abnormal return of event *j* up to event day
    :math:`\tau` is the sum of its abnormal returns :math:`AR_{jt}` (the
    abnormal return of event *j* on event day *t*) from the first day of the
    window to :math:`\tau`. Cumulating the average abnormal returns of a
    sample of events gives the cumulative average abnormal return.

    Parameters
    ----------
    abnormal_returns : array_like or pandas object
        Abnormal returns in event time, as decimals: one row per event day
        (or week), one column per event for a table, or the average abnormal
        returns of a sample of events.
    axis : int, default 0
        Axis of event time for arrays and DataFrames.

    Returns
    -------
    ndarray or pandas object
        :math:`CAR_{j}(\tau) = \sum_{t \le \tau} AR_{jt}`, with the shape and
        labels of the input. Missing values stay missing and are skipped in
        the running sum (the pandas ``cumsum`` convention).

    See Also
    --------
    abnormal_return_statistics : Averages, standard errors and t-statistics.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Event study", illustration 6.1.

    Examples
    --------
    The first days of illustration 6.1 (Conrad, 1989): average abnormal
    returns of 0.17 %, 0.48 % and -0.24 % cumulate to 0.17 %, 0.65 % and
    0.41 %, as printed in the book:

    >>> import pandas as pd
    >>> from investval.efficiency import cumulative_abnormal_return
    >>> average = pd.Series([0.0017, 0.0048, -0.0024], index=[-10, -9, -8])
    >>> cumulative_abnormal_return(average).round(4)
    -10    0.0017
    -9     0.0065
    -8     0.0041
    dtype: float64
    """
    if isinstance(abnormal_returns, pd.Series | pd.DataFrame):
        return cast(Any, abnormal_returns).cumsum(axis=axis)
    (arr,) = prepare(abnormal_returns, names=["abnormal_returns"])
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr)
    out = np.nancumsum(arr, axis=axis)
    out[np.isnan(arr)] = np.nan
    return out


def abnormal_return_statistics(abnormal_returns: Any) -> pd.DataFrame:
    r"""Average abnormal returns of a sample of events and their t-statistics.

    Steps 4 and 5 of an event study (ch. 6): average the abnormal returns of
    each event day across the N events, compute the standard error of that
    average, and divide the average by the standard error to test whether
    it differs from zero. The same test is run on the cumulative abnormal
    returns (CAR).

    Parameters
    ----------
    abnormal_returns : pandas.DataFrame or array_like
        Abnormal returns in event time, one row per event day and one column
        per event. The row labels (event days) are kept; arrays get a
        ``RangeIndex``. Missing values are left out of that day's
        statistics.

    Returns
    -------
    pandas.DataFrame
        One row per event day with the columns:

        * ``n_events`` - number of events :math:`N_t` with an abnormal
          return that day;
        * ``average_abnormal_return`` - :math:`\overline{AR}_t`;
        * ``standard_error`` - :math:`s_t / \sqrt{N_t}`, where :math:`s_t`
          is the standard deviation of the events' abnormal returns that day
          (``ddof=1``);
        * ``t_statistic`` and ``p_value`` - the t-test of
          :math:`\overline{AR}_t = 0`; the p-value is two-sided, from
          Student's t with :math:`N_t - 1` degrees of freedom;
        * ``cumulative_abnormal_return`` - the average across events of
          their cumulative abnormal returns from the first day of the table
          to day *t*;
        * ``car_standard_error``, ``car_t_statistic``, ``car_p_value`` -
          the same test on the events' cumulative abnormal returns: the
          standard deviation across events of :math:`CAR_j(t)` divided by
          :math:`\sqrt{N_t}`, Student's t with :math:`N_t - 1` degrees of
          freedom, two-sided.

    See Also
    --------
    EventStudy : Computes the abnormal returns and this table.
    critical_t_value : Critical values to compare the t-statistics with.

    Notes
    -----
    .. math::

        \overline{AR}_t = \frac{1}{N} \sum_{j=1}^{N} AR_{jt}, \qquad
        SE_t = \frac{1}{\sqrt{N}}
        \sqrt{\frac{\sum_{j=1}^{N} (AR_{jt} - \overline{AR}_t)^2}{N - 1}},
        \qquad t = \frac{\overline{AR}_t}{SE_t}.

    This is the cross-sectional test of event studies (Brown and Warner,
    1985). It treats the events as independent: events that cluster on the
    same dates share market-wide shocks, and their t-statistics overstate
    significance. With few events, compare the t-statistic with
    ``critical_t_value(significance, df=N - 1)`` rather than with the
    normal value 1.96, or read the p-value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Event study".
    .. [2] S. J. Brown and J. B. Warner, "Using daily stock returns: the
       case of event studies", *Journal of Financial Economics* 14(1), 1985.

    Examples
    --------
    Abnormal returns of three events (columns) on the day before and the
    day of the announcement (rows):

    >>> import pandas as pd
    >>> from investval.efficiency import abnormal_return_statistics
    >>> ar = pd.DataFrame(
    ...     {"e1": [0.0, 0.01], "e2": [0.01, 0.02], "e3": [-0.01, 0.03]},
    ...     index=pd.Index([-1, 0], name="event_day"),
    ... )
    >>> table = abnormal_return_statistics(ar)
    >>> table[["average_abnormal_return", "t_statistic", "p_value"]].round(4)
               average_abnormal_return  t_statistic  p_value
    event_day
    -1                            0.00       0.0000   1.0000
     0                            0.02       3.4641   0.0742

    With three events the t-statistic has two degrees of freedom: 3.46 is
    below the 5 % two-tailed critical value of 4.30, as the p-value of
    0.074 says.
    """
    frame = _to_frame(abnormal_returns, "abnormal_returns")
    daily = _row_mean_test(frame)
    cumulative = _row_mean_test(frame.cumsum())
    return pd.DataFrame(
        {
            "n_events": daily["n"],
            "average_abnormal_return": daily["mean"],
            "standard_error": daily["se"],
            "t_statistic": daily["t"],
            "p_value": daily["p"],
            "cumulative_abnormal_return": cumulative["mean"],
            "car_standard_error": cumulative["se"],
            "car_t_statistic": cumulative["t"],
            "car_p_value": cumulative["p"],
        },
        index=frame.index,
    )


def critical_t_value(
    significance: FloatLike = 0.05, *, tails: int = 2, df: FloatLike | None = None
) -> Any:
    r"""Critical value of a t-statistic at a given significance level.

    A test statistic larger than the critical value (in absolute value for a
    two-tailed test) is statistically significant: the event or the
    strategy affects returns, and the sign of the excess return tells in
    which direction (ch. 6, "Event study", step 5).

    Parameters
    ----------
    significance : float, array_like or pandas object, default 0.05
        Significance level, a probability between 0 and 1 (0.05 for 5 %).
    tails : {1, 2}, default 2
        Two-tailed test (is the excess return different from zero?) or
        one-tailed test (is it positive?).
    df : float, array_like or pandas object, optional
        Degrees of freedom of Student's t distribution: :math:`N - 1` for a
        t-statistic of the average of *N* observations, such as the average
        abnormal return of *N* events. ``None`` uses the normal distribution,
        the large-sample limit, which understates the critical value of
        small samples (4.30 instead of 1.96 with two degrees of freedom).

    Returns
    -------
    float, ndarray or pandas object
        The positive critical value :math:`c` with
        :math:`P(T > c) = \text{significance} / \text{tails}`.

    See Also
    --------
    abnormal_return_statistics : Produces the t-statistics and p-values.

    Notes
    -----
    The book's table of critical values (5 %: 1.66 one-tailed, 1.96
    two-tailed; 1 %: 2.33 one-tailed) gives large-sample values; 1.66 is the
    Student t value for about 100 degrees of freedom.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Event study", footnote on significance levels.

    Examples
    --------
    Large-sample (normal) critical values:

    >>> from investval.efficiency import critical_t_value
    >>> round(critical_t_value(0.05), 2)
    1.96
    >>> round(critical_t_value(0.01, tails=1), 2)
    2.33

    The average abnormal return of three events has two degrees of freedom:

    >>> round(critical_t_value(0.05, df=2), 2)
    4.3
    """
    check_option(tails, "tails", (1, 2))
    a, d = prepare(significance, df)
    mask = domain_check(
        (a <= 0.0) | (a >= 1.0), "significance must be between 0 and 1 (exclusive)"
    )
    probability = 1.0 - a / tails
    with np.errstate(invalid="ignore", divide="ignore"):
        if d is None:
            value = special.ndtri(probability)
        else:
            mask = combine_masks(mask, domain_check(d <= 0.0, "df must be positive"))
            value = special.stdtrit(d, probability)
    return finalize(apply_mask(value, mask))


def _window(value: Any, name: str) -> tuple[int, int]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, str)
        or len(value) != 2
        or not all(_is_int(v) for v in value)
    ):
        raise ValueError(
            f"{name} must be a pair of integers (start, end); got {value!r}"
        )
    start, end = int(value[0]), int(value[1])
    if start > end:
        raise ValueError(f"{name} must have start <= end; got {value!r}")
    return start, end


def _estimation_windows(value: Any) -> list[tuple[int, int]]:
    if (
        isinstance(value, Sequence)
        and len(value) == 2
        and all(_is_int(v) for v in value)
    ):
        return [_window(value, "estimation_window")]
    if isinstance(value, Sequence) and not isinstance(value, str) and len(value) > 0:
        return [_window(w, "estimation_window") for w in value]
    raise ValueError(
        "estimation_window must be a pair of integers (start, end) or a sequence "
        f"of such pairs; got {value!r}"
    )


def _market_panel(y: Any, returns: pd.DataFrame, by_label: bool) -> pd.DataFrame:
    """Market returns with the shape and labels of the returns panel."""
    if by_label and isinstance(y, pd.DataFrame):
        missing = [c for c in returns.columns if c not in y.columns]
        if missing:
            raise ValueError(f"y lacks market returns for events {missing!r}")
        return y.reindex(index=returns.index, columns=returns.columns).astype(
            np.float64
        )
    if by_label and isinstance(y, pd.Series):
        values = y.reindex(returns.index).to_numpy(dtype=np.float64)
    else:
        values = np.asarray(y, dtype=np.float64)
    if values.ndim == 1:
        if values.size != returns.shape[0]:
            raise ValueError(
                f"y has {values.size} market returns for {returns.shape[0]} rows of X"
            )
        values = np.repeat(values[:, None], returns.shape[1], axis=1)
    elif values.shape != returns.shape:
        raise ValueError(f"y has shape {values.shape}; X has shape {returns.shape}")
    return pd.DataFrame(values, index=returns.index, columns=returns.columns)


def _event_time_panels(
    X: Any, y: Any, event_days: Any
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if isinstance(X, pd.DataFrame):
        returns = X.astype(np.float64)
        if event_days is not None:
            returns.index = pd.Index(np.asarray(event_days))
        if not pd.api.types.is_integer_dtype(returns.index):
            raise ValueError(
                "without event_dates, X must be indexed by event day (integers, "
                "0 = event day); pass event_dates to use calendar dates"
            )
        by_label = event_days is None
    else:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"X must be two-dimensional; got shape {arr.shape}")
        if event_days is None:
            raise ValueError(
                "pass event_days (the event day of each row of X) when X is not "
                "a DataFrame indexed by event day"
            )
        returns = pd.DataFrame(arr, index=pd.Index(np.asarray(event_days)))
        by_label = False
    if len(returns.index) != returns.shape[0] or not returns.index.is_unique:
        raise ValueError("event days must be unique")
    returns = returns.rename_axis("event_day")
    market = None if y is None else _market_panel(y, returns, by_label)
    return returns, market


def _calendar_panels(
    X: Any, y: Any, event_dates: Any, days: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("with event_dates, X must be a DataFrame indexed by date")
    if not (X.index.is_monotonic_increasing and X.index.is_unique):
        raise ValueError("the dates of X must be unique and sorted")
    if isinstance(event_dates, pd.Series):
        events = dict(event_dates.items())
    elif isinstance(event_dates, Mapping):
        events = dict(event_dates)
    else:
        raise TypeError("event_dates must be a mapping or a Series: event -> date")
    values = X.to_numpy(dtype=np.float64)
    if y is None:
        market_values = None
    elif isinstance(y, pd.Series):
        market_values = y.reindex(X.index).to_numpy(dtype=np.float64)
    else:
        market_values = np.asarray(y, dtype=np.float64)
        if market_values.shape != (X.shape[0],):
            raise ValueError("y must hold one market return per row of X")
    n_rows = X.shape[0]
    r_panel = np.full((days.size, len(events)), np.nan)
    m_panel = np.full((days.size, len(events)), np.nan)
    for j, (label, date) in enumerate(events.items()):
        if label not in X.columns:
            raise ValueError(f"event {label!r} is not a column of X")
        key = pd.Timestamp(date) if isinstance(X.index, pd.DatetimeIndex) else date
        day_zero = int(X.index.searchsorted(key, side="left"))
        if day_zero >= n_rows:
            raise ValueError(
                f"event date {date!r} of {label!r} is after the last return in X"
            )
        positions = day_zero + days
        ok = (positions >= 0) & (positions < n_rows)
        r_panel[ok, j] = values[positions[ok], X.columns.get_loc(label)]
        if market_values is not None:
            m_panel[ok, j] = market_values[positions[ok]]
    index = pd.Index(days, name="event_day")
    columns = pd.Index(list(events))
    returns = pd.DataFrame(r_panel, index=index, columns=columns)
    market = (
        None
        if market_values is None
        else pd.DataFrame(m_panel, index=index, columns=columns)
    )
    return returns, market


def _ols_by_column(
    r: np.ndarray, m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intercept and slope of ``r`` on ``m``, column by column, skipping gaps."""
    valid = ~np.isnan(r) & ~np.isnan(m)
    n = valid.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        m_mean = np.where(valid, m, 0.0).sum(axis=0) / n
        r_mean = np.where(valid, r, 0.0).sum(axis=0) / n
        dm = np.where(valid, m - m_mean, 0.0)
        dr = np.where(valid, r - r_mean, 0.0)
        slope = (dm * dr).sum(axis=0) / (dm * dm).sum(axis=0)
        intercept = r_mean - slope * m_mean
    m_max = np.where(valid, m, -np.inf).max(axis=0, initial=-np.inf)
    m_min = np.where(valid, m, np.inf).min(axis=0, initial=np.inf)
    degenerate = (n < 2) | ~(m_max > m_min)
    slope = np.where(degenerate, np.nan, slope)
    intercept = np.where(degenerate, np.nan, intercept)
    return intercept, slope, n


class EventStudy(BaseEstimator):
    r"""Event study: abnormal returns around information events.

    Of the five steps of the chapter, the user does the first two: choose
    the events, their announcement dates (day 0) and the window, and supply
    the returns. The estimator does the rest: it fits a model of expected
    returns on an estimation window outside the event window, computes the
    abnormal returns (actual minus expected returns) in the event window,
    averages them across events and tests the averages with t-statistics,
    day by day and cumulatively.

    Parameters
    ----------
    event_window : tuple of int, default (-10, 10)
        First and last event day of the event window, both included.
        Illustration 6.1 uses the 10 trading days before and after the
        announcement.
    estimation_window : tuple of int or sequence of tuples, default (-250, -11)
        Event days used to estimate the model, both ends included. The
        default, a common choice, is about one year of daily returns (250
        trading days) ending just before the default event window. Several
        windows are pooled, for example ``((-110, -11), (11, 110))`` for the
        100 days before and after the event window used in illustration
        6.1. It must not overlap the event window. Ignored by
        ``model="market_adjusted"``.
    model : {"market", "capm", "market_adjusted", "mean_adjusted"}, default "market"
        Expected-return model:

        * ``"market"`` - the market model :math:`\alpha_j + \beta_j R_{mt}`,
          estimated by least squares on the estimation window;
        * ``"capm"`` - the capital asset pricing model
          :math:`r_f + \beta_j (R_{mt} - r_f)`, with :math:`\beta_j`
          estimated on the estimation window and :math:`r_f` given by
          ``riskfree_rate``; with ``riskfree_rate=0`` this is the
          :math:`\beta_j R_{mt}` of illustration 6.1;
        * ``"market_adjusted"`` - the market return :math:`R_{mt}`
          (:math:`\alpha = 0`, :math:`\beta = 1`), no estimation;
        * ``"mean_adjusted"`` - the firm's own average return over the
          estimation window, a constant; needs no market returns.
    riskfree_rate : float, default 0.0
        Risk-free rate per period used by ``model="capm"`` (a daily rate
        for daily returns); ignored by the other models.

    Attributes
    ----------
    alpha_ : pandas.Series
        Intercept of the expected-return model of each event; for
        ``"capm"`` the implied intercept :math:`r_f (1 - \beta)`.
    beta_ : pandas.Series
        Slope on the market return of each event.
    n_estimation_ : pandas.Series
        Number of estimation-window observations used for each event.
    abnormal_returns_ : pandas.DataFrame
        Abnormal returns, one row per event day of the event window and one
        column per event.
    cumulative_abnormal_returns_ : pandas.DataFrame
        Cumulative abnormal returns of each event from the first day of the
        event window.
    statistics_ : pandas.DataFrame
        Output of :func:`abnormal_return_statistics`: average and cumulative
        average abnormal returns, standard errors, t-statistics and p-values
        by event day.
    n_features_in_ : int
        Number of events.
    feature_names_in_ : ndarray of object
        Labels of the events.

    See Also
    --------
    abnormal_return : The abnormal return formula.
    abnormal_return_statistics : The tests on a table of abnormal returns.

    Notes
    -----
    An event without enough estimation data (fewer than two observations or
    a constant market return) gets ``nan`` parameters and abnormal returns
    and drops out of the averages. Abnormal returns use the parameters as
    estimated, without the prediction-error adjustment some studies apply.

    Two data layouts are accepted by :meth:`fit`, which returns the fitted
    estimator itself:

    * **event time**: ``X`` has one row per event day (integers, 0 = event
      day) and one column per event, and ``y`` holds the market returns in
      the same layout or as one Series for all events;
    * **calendar time**: ``X`` is indexed by date with one column per firm,
      ``y`` is a Series of market returns by date and ``event_dates`` maps
      each firm (column) to its announcement date. Day 0 is the first date
      in ``X`` on or after the date given, so for an announcement made
      after the close pass the next trading day.

    The t-statistics of :attr:`statistics_` have :math:`N - 1` degrees of
    freedom for *N* events; see :func:`abnormal_return_statistics`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Event study" and illustration 6.1.
    .. [2] A. C. MacKinlay, "Event studies in economics and finance",
       *Journal of Economic Literature* 35(1), 1997.

    Examples
    --------
    Three events (columns A, B, C) observed from five days before to one day
    after the announcement (rows). Their returns follow a market model
    exactly on the estimation days -5 to -2, so the model fits perfectly,
    and they earn abnormal returns of 1 %, 2 % and 3 % on day 0; on days -1
    and +1 the abnormal returns are zero (their t-statistics are
    meaningless rounding noise or ``nan``):

    >>> import numpy as np
    >>> import pandas as pd
    >>> from investval.efficiency import EventStudy
    >>> days = pd.Index(range(-5, 2), name="event_day")
    >>> market = pd.Series([0.01, -0.02, 0.015, 0.005, 0.0, 0.01, -0.01], days)
    >>> returns = pd.DataFrame(
    ...     np.outer(market, [1.0, 1.5, 0.5]), index=days, columns=["A", "B", "C"]
    ... )
    >>> returns.loc[0] += [0.01, 0.02, 0.03]
    >>> study = EventStudy(event_window=(-1, 1), estimation_window=(-5, -2))
    >>> study = study.fit(returns, market)
    >>> study.beta_.round(4).tolist()
    [1.0, 1.5, 0.5]
    >>> day0 = study.statistics_.loc[0]
    >>> round(float(day0["average_abnormal_return"]), 4)
    0.02
    >>> round(float(day0["t_statistic"]), 4), round(float(day0["p_value"]), 4)
    (3.4641, 0.0742)

    With three events the t-statistic has two degrees of freedom, and 3.46
    is not significant at 5 % (two-tailed p-value 0.074).
    """

    def __init__(
        self,
        event_window: tuple[int, int] = (-10, 10),
        estimation_window: Any = (-250, -11),
        model: str = "market",
        riskfree_rate: float = 0.0,
    ):
        self.event_window = event_window
        self.estimation_window = estimation_window
        self.model = model
        self.riskfree_rate = riskfree_rate

    def fit(
        self,
        X: Any,
        y: Any = None,
        *,
        event_dates: Mapping[Any, Any] | pd.Series | None = None,
        event_days: Any = None,
    ) -> EventStudy:
        """Estimate the expected-return model and the abnormal returns.

        Parameters
        ----------
        X : pandas.DataFrame or array_like of shape (n_days, n_events)
            Returns of the securities. Without ``event_dates``: in event
            time, indexed by event day. With ``event_dates``: in calendar
            time, indexed by date, one column per firm.
        y : pandas.Series, pandas.DataFrame or array_like, optional
            Market returns: a Series (or 1-D array) applied to every event,
            or a DataFrame shaped like ``X`` in event time. Required by every
            model except ``"mean_adjusted"``.
        event_dates : mapping or pandas.Series, optional
            Announcement date of each event, keyed by column of ``X``;
            switches to the calendar-time layout.
        event_days : array_like of int, optional
            Event day of each row of ``X`` when ``X`` is an array (or to
            relabel the rows of a DataFrame).

        Returns
        -------
        self : EventStudy
            The fitted estimator.

        Raises
        ------
        ValueError
            If the windows are malformed or overlap, the model is unknown,
            market returns are missing, or an event cannot be located.
        """
        check_option(self.model, "model", _EVENT_MODELS)
        start, end = _window(self.event_window, "event_window")
        estimating = self.model != "market_adjusted"
        windows = _estimation_windows(self.estimation_window) if estimating else []
        for first, last in windows:
            if first <= end and last >= start:
                raise ValueError(
                    f"estimation_window {(first, last)} must not overlap "
                    f"event_window {(start, end)}"
                )
        if self.model != "mean_adjusted" and y is None:
            raise ValueError(f"model={self.model!r} needs market returns: pass y")
        lo = min([start, *(w[0] for w in windows)])
        hi = max([end, *(w[1] for w in windows)])
        days = np.arange(lo, hi + 1)
        if event_dates is None:
            returns, market = _event_time_panels(X, y, event_days)
            returns = returns.reindex(days).rename_axis("event_day")
            if market is not None:
                market = market.reindex(days).rename_axis("event_day")
        else:
            returns, market = _calendar_panels(X, y, event_dates, days)
        if self.model == "mean_adjusted":
            market = None

        estimation = np.zeros(days.size, dtype=bool)
        for first, last in windows:
            estimation |= (days >= first) & (days <= last)
        r_est = returns.to_numpy()[estimation]
        n_events = returns.shape[1]
        if self.model in ("market", "capm"):
            assert market is not None
            m_est = market.to_numpy()[estimation]
            rf = float(self.riskfree_rate) if self.model == "capm" else 0.0
            intercept, slope, n_used = _ols_by_column(r_est - rf, m_est - rf)
            if self.model == "capm":
                intercept = rf * (1.0 - slope)
        elif self.model == "mean_adjusted":
            n_used = (~np.isnan(r_est)).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                intercept = np.where(np.isnan(r_est), 0.0, r_est).sum(axis=0) / n_used
            intercept = np.where(n_used >= 1, intercept, np.nan)
            slope = np.zeros(n_events)
        else:  # market_adjusted
            intercept = np.zeros(n_events)
            slope = np.ones(n_events)
            n_used = np.zeros(n_events, dtype=int)

        labels = returns.columns
        self.alpha_ = pd.Series(intercept, index=labels, name="alpha")
        self.beta_ = pd.Series(slope, index=labels, name="beta")
        self.n_estimation_ = pd.Series(n_used.astype(int), index=labels, name="n")

        in_window = (days >= start) & (days <= end)
        window_returns = returns.loc[in_window]
        expected = pd.DataFrame(
            np.broadcast_to(intercept, window_returns.shape),
            index=window_returns.index,
            columns=labels,
        )
        if market is not None:
            expected = expected + market.loc[in_window] * slope
        self.abnormal_returns_ = window_returns - expected
        self.cumulative_abnormal_returns_ = self.abnormal_returns_.cumsum()
        self.statistics_ = abnormal_return_statistics(self.abnormal_returns_)
        self.n_features_in_ = n_events
        self.feature_names_in_ = np.asarray(labels, dtype=object)
        return self

    def predict(self, X: Any) -> Any:
        r"""Expected (normal) returns given market returns.

        Parameters
        ----------
        X : pandas.Series, pandas.DataFrame or array_like
            Market returns: a Series or 1-D array applied to every event, or
            a DataFrame (or 2-D array) with one column per event.

        Returns
        -------
        pandas.DataFrame or ndarray
            :math:`\alpha_j + \beta_j R_{mt}`, one column per event; a
            DataFrame for pandas input.
        """
        check_is_fitted(self)
        alpha = self.alpha_.to_numpy()
        beta = self.beta_.to_numpy()
        labels = self.alpha_.index
        if isinstance(X, pd.DataFrame):
            frame = X.reindex(columns=labels).astype(np.float64)
            return frame * beta + alpha
        if isinstance(X, pd.Series):
            values = X.to_numpy(dtype=np.float64)[:, None]
            return pd.DataFrame(alpha + values * beta, index=X.index, columns=labels)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            return alpha + arr[:, None] * beta
        if arr.ndim == 2 and arr.shape[1] == alpha.size:
            return alpha + arr * beta
        raise ValueError(
            f"X must be 1-D or have {alpha.size} columns (one per event); "
            f"got shape {arr.shape}"
        )


# ---------------------------------------------------------------------------
# Portfolio studies
# ---------------------------------------------------------------------------


def assign_portfolios(characteristic: Any, n_portfolios: int = 5) -> Any:
    """Sort firms into portfolios of equal size on a characteristic.

    Step 2 of a portfolio study (ch. 6): with the characteristic chosen in
    step 1 (price-earnings ratio, market value, price-to-book ratio)
    measured for every firm at the start of the test period, classify the
    firms from the lowest to the highest value.

    Parameters
    ----------
    characteristic : pandas.Series, pandas.DataFrame or array_like
        Value of the characteristic for each firm: a Series or 1-D array for
        one cross-section; a DataFrame or 2-D array with one row per
        formation date and one column per firm. Missing values (for example
        firms with negative earnings removed from a sort on price-earnings
        ratios, as in illustration 6.2) get no portfolio.
    n_portfolios : int, default 5
        Number of classes; 5 (quintiles) in illustration 6.2.

    Returns
    -------
    pandas object or ndarray
        Portfolio number of each firm, from 1 (lowest values) to
        ``n_portfolios`` (highest), as floats with ``nan`` for missing
        values. Ties are broken by order of appearance so that the classes
        have equal sizes (they differ by at most one firm).

    See Also
    --------
    portfolio_return : Returns of the portfolios.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Portfolio study", illustration 6.2.

    Examples
    --------
    Four firms sorted into two classes on their price-earnings ratios:

    >>> import pandas as pd
    >>> from investval.efficiency import assign_portfolios
    >>> pe = pd.Series({"a": 12.0, "b": 5.0, "c": 30.0, "d": 8.0})
    >>> assign_portfolios(pe, 2)
    a    2.0
    b    1.0
    c    2.0
    d    1.0
    Name: portfolio, dtype: float64
    """
    if not _is_int(n_portfolios) or n_portfolios < 1:
        raise ValueError(
            f"n_portfolios must be a positive integer; got {n_portfolios!r}"
        )
    if isinstance(characteristic, pd.DataFrame):
        values = characteristic.astype(np.float64)
        ranks = values.rank(axis=1, method="first")
        counts = values.notna().sum(axis=1)
        return np.ceil(ranks.mul(n_portfolios).div(counts, axis=0))
    if isinstance(characteristic, pd.Series):
        series = characteristic.astype(np.float64)
        series_ranks = series.rank(method="first")
        out = cast(
            pd.Series, np.ceil(series_ranks * n_portfolios / series.notna().sum())
        )
        return out.rename("portfolio")
    (arr,) = prepare(characteristic, names=["characteristic"])
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return assign_portfolios(pd.Series(arr), n_portfolios).to_numpy()
    if arr.ndim == 2:
        return assign_portfolios(pd.DataFrame(arr), n_portfolios).to_numpy()
    raise ValueError(
        f"characteristic must be one- or two-dimensional; got shape {arr.shape}"
    )


def _broadcast_like(x: Any, frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Shape per-firm or per-period-and-firm values like ``frame``."""
    if isinstance(x, pd.DataFrame):
        return x.reindex(index=frame.index, columns=frame.columns).astype(np.float64)
    if isinstance(x, pd.Series):
        values = x.reindex(frame.columns).to_numpy(dtype=np.float64)
    else:
        values = np.asarray(x, dtype=np.float64)
    if values.ndim == 1:
        if values.size != frame.shape[1]:
            raise ValueError(
                f"{name} has {values.size} values for {frame.shape[1]} firms"
            )
        values = np.broadcast_to(values, frame.shape)
    elif values.shape != frame.shape:
        raise ValueError(f"{name} has shape {values.shape}; returns have {frame.shape}")
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def portfolio_return(returns: Any, portfolios: Any, *, weights: Any = None) -> Any:
    r"""Equally weighted or value-weighted returns of portfolios.

    Step 3 of a portfolio study (ch. 6): the return of each portfolio over
    each period of the test, assuming the stocks are held in equal amounts
    or in proportion to their market value.

    Parameters
    ----------
    returns : pandas.DataFrame, pandas.Series or array_like
        Returns of the firms: one row per period and one column per firm,
        or a single cross-section (Series or 1-D array). Missing returns are
        left out of the period's average, so the function does not apply the
        -100 % return the book assigns to firms that go bankrupt or are
        delisted (illustration 6.2, step 2): enter it yourself. A delisting
        by merger or acquisition is not a loss; use the return to the
        shareholders up to the delisting.
    portfolios : pandas.Series, pandas.DataFrame or array_like
        Portfolio of each firm, typically from :func:`assign_portfolios`:
        one value per firm (Series indexed by firm or 1-D array) or one per
        period and firm.
    weights : pandas.Series, pandas.DataFrame or array_like, optional
        Weights such as market values, shaped like ``portfolios``. ``None``
        gives equally weighted portfolios. Weights must be non-negative.

    Returns
    -------
    pandas object or ndarray
        :math:`R_{pt} = \sum_{j \in p} w_{jt} R_{jt} / \sum_{j \in p} w_{jt}`,
        one column per portfolio (sorted labels) and one row per period; a
        Series indexed by portfolio for a single cross-section.

    See Also
    --------
    assign_portfolios : Forms the portfolios.
    compare_portfolios : Tests the differences between portfolios.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Portfolio study".

    Examples
    --------
    >>> import pandas as pd
    >>> from investval.efficiency import portfolio_return
    >>> returns = pd.DataFrame(
    ...     {"a": [0.10, 0.05], "b": [0.20, 0.01], "c": [-0.10, 0.15]},
    ...     index=[1988, 1989],
    ... )
    >>> portfolio_return(returns, pd.Series({"a": 1, "b": 1, "c": 2}))
    portfolio     1     2
    1988       0.15 -0.10
    1989       0.03  0.15
    """
    single = isinstance(returns, pd.Series) or (
        not isinstance(returns, pd.DataFrame) and np.ndim(returns) == 1
    )
    pandas_in = isinstance(returns, pd.Series | pd.DataFrame)
    if isinstance(returns, pd.Series):
        frame = returns.astype(np.float64).to_frame().T
    elif isinstance(returns, pd.DataFrame):
        frame = returns.astype(np.float64)
    else:
        (arr,) = prepare(returns, names=["returns"])
        arr = np.atleast_2d(np.asarray(arr))
        if arr.ndim != 2:
            raise ValueError(
                f"returns must be one- or two-dimensional; got {arr.shape}"
            )
        frame = pd.DataFrame(arr)
    groups = _broadcast_like(portfolios, frame, "portfolios")
    if weights is None:
        w = pd.DataFrame(1.0, index=frame.index, columns=frame.columns)
    else:
        w = _broadcast_like(weights, frame, "weights")
        mask = domain_check((w < 0.0).to_numpy(), "weights must be non-negative")
        if mask is not None:
            w = w.mask(mask)
    codes = groups.to_numpy()
    labels = np.unique(codes[~np.isnan(codes)])
    columns = {}
    for label in labels:
        member = (groups == label) & frame.notna() & w.notna()
        numerator = (frame * w).where(member).sum(axis=1)
        denominator = w.where(member).sum(axis=1)
        columns[label] = numerator / denominator.where(denominator > 0)
    names = [int(g) if float(g).is_integer() else g for g in labels]
    out = pd.DataFrame(
        {name: columns[g] for name, g in zip(names, labels, strict=True)},
        index=frame.index,
    )
    out.columns = pd.Index(names, name="portfolio")
    if single:
        series = out.iloc[0].rename(None)
        return series if pandas_in else series.to_numpy()
    return out if pandas_in else out.to_numpy()


@dataclass(frozen=True, repr=False)
class PortfolioComparisonResult(Result):
    """Tests of the differences between the excess returns of portfolios.

    Attributes
    ----------
    portfolio_statistics : pandas.DataFrame
        One row per portfolio: ``n_periods``, ``mean``, ``std``,
        ``standard_error``, ``t_statistic`` and ``p_value`` (two-sided,
        Student t with ``n_periods - 1`` degrees of freedom) of the test
        that its mean excess return is zero.
    paired : bool
        Whether the tests treated the periods as blocks (matched samples).
    f_test : str
        The F-test used: ``"blocked"`` (two-way analysis of variance with
        periods as blocks), ``"welch"`` (Welch's one-way analysis of
        variance) or ``"classical"`` (one-way analysis of variance with equal
        variances).
    f_statistic : float
        F-statistic of the test that all portfolios have the same mean.
    f_p_value : float
        p-value of the F-test.
    rank_test : str
        The rank (non-parametric) test used: ``"friedman"`` (ranks within
        each period) or ``"kruskal"`` (Kruskal-Wallis, ranks across the
        pooled sample).
    rank_statistic : float
        Statistic of the rank test, approximately chi-square with k - 1
        degrees of freedom for k portfolios; ``nan`` for the Friedman test
        of fewer than three portfolios.
    rank_p_value : float
        p-value of the rank test.
    t_test : str
        The t-test of the extreme portfolios: ``"paired"``, ``"welch"`` or
        ``"student"`` (pooled variance).
    extreme_difference : float
        Mean excess return of the first portfolio minus that of the last.
    extreme_t_statistic : float
        t-statistic of that difference.
    extreme_df : float
        Degrees of freedom of that t-statistic.
    extreme_p_value : float
        Two-sided p-value of the difference.
    """

    portfolio_statistics: pd.DataFrame
    paired: bool
    f_test: str
    f_statistic: float
    f_p_value: float
    rank_test: str
    rank_statistic: float
    rank_p_value: float
    t_test: str
    extreme_difference: float
    extreme_t_statistic: float
    extreme_df: float
    extreme_p_value: float


def _paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """t-statistic, degrees of freedom and p-value of the mean of ``a - b``."""
    d = a - b
    n = d.size
    if n < 2:
        return np.nan, np.nan, np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    df = float(n - 1)
    return float(t), df, float(_two_sided_t_p_value(t, df))


def _two_sample_t(
    a: np.ndarray, b: np.ndarray, equal_var: bool
) -> tuple[float, float, float]:
    """Student's (pooled) or Welch's two-sample t-test."""
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan, np.nan
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if equal_var:
            df = float(n1 + n2 - 2)
            pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
            se = np.sqrt(pooled * (1.0 / n1 + 1.0 / n2))
        else:
            u1, u2 = v1 / n1, v2 / n2
            se = np.sqrt(u1 + u2)
            df = float((u1 + u2) ** 2 / (u1**2 / (n1 - 1) + u2**2 / (n2 - 1)))
        t = (a.mean() - b.mean()) / se
    return float(t), df, float(_two_sided_t_p_value(t, df))


def _welch_anova(groups: list[np.ndarray]) -> tuple[float, float]:
    """Welch's heteroscedastic one-way analysis of variance (F, p-value)."""
    k = len(groups)
    n = np.array([g.size for g in groups], dtype=np.float64)
    if k < 2 or np.any(n < 2):
        return np.nan, np.nan
    means = np.array([g.mean() for g in groups])
    variances = np.array([g.var(ddof=1) for g in groups])
    with np.errstate(divide="ignore", invalid="ignore"):
        w = n / variances
        weighted_mean = (w * means).sum() / w.sum()
        a = (w * (means - weighted_mean) ** 2).sum() / (k - 1)
        h = ((1.0 - w / w.sum()) ** 2 / (n - 1)).sum()
        f = a / (1.0 + 2.0 * (k - 2) / (k**2 - 1) * h)
        df2 = (k**2 - 1) / (3.0 * h)
    return float(f), float(stats.f.sf(f, k - 1, df2))


def _block_anova(values: np.ndarray) -> tuple[float, float]:
    """F-test of equal column means with rows as blocks (F, p-value)."""
    n, k = values.shape
    if n < 2 or k < 2:
        return np.nan, np.nan
    grand = values.mean()
    ss_total = ((values - grand) ** 2).sum()
    ss_columns = n * ((values.mean(axis=0) - grand) ** 2).sum()
    ss_rows = k * ((values.mean(axis=1) - grand) ** 2).sum()
    ss_error = ss_total - ss_columns - ss_rows
    if ss_error <= 1e-12 * ss_total:  # rounding noise of an exact fit
        ss_error = 0.0
    df1, df2 = k - 1, (k - 1) * (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (ss_columns / df1) / (ss_error / df2)
    return float(f), float(stats.f.sf(f, df1, df2))


def compare_portfolios(
    excess_returns: Any, *, paired: bool = True, equal_var: bool = False
) -> PortfolioComparisonResult:
    """Test whether portfolios formed on a characteristic earn different returns.

    Steps 6 and 7 of a portfolio study (ch. 6): the mean excess return of
    each portfolio with its standard error, an F-test that all means are
    equal, a non-parametric rank test of the same hypothesis, and the
    t-test of the difference between the extreme portfolios, which are the
    first and the last column.

    Parameters
    ----------
    excess_returns : pandas.DataFrame or array_like
        Excess (risk-adjusted) returns, one row per period and one column
        per portfolio, ordered from the first to the last class (for example
        lowest to highest price-earnings ratio). Array columns are labelled
        1, 2, ...
    paired : bool, default True
        Treat the periods (rows) as blocks: all portfolios are observed in
        the same periods, so their returns come in matched sets. The tests
        are then the F-test of a two-way analysis of variance with periods
        as blocks, the Friedman rank test, and the paired t-test of the
        extreme portfolios, on the periods in which all portfolios have a
        return. ``False`` gives the tests for independent samples that the
        book names (one-way F-test, Kruskal-Wallis test, two-sample
        t-test). They ignore the pairing: portfolios whose returns move
        together make them too conservative, portfolios that move in
        opposite directions make them overstate the evidence.
    equal_var : bool, default False
        For ``paired=False`` only: assume equal variances (the classical
        F-test and Student's pooled t-test) instead of Welch's tests.

    Returns
    -------
    PortfolioComparisonResult
        Per-portfolio statistics and the test statistics; the fields
        ``f_test``, ``rank_test`` and ``t_test`` name the tests used.

    Raises
    ------
    ValueError
        If there are fewer than two portfolios.

    See Also
    --------
    portfolio_return : Portfolio returns.
    abnormal_return : Excess returns over a risk-adjusted benchmark.

    Notes
    -----
    The book suggests an F-test that the means are equal, a non-parametric
    chi-square test and a t-test of the difference between the extreme
    portfolios, without saying how to treat the common periods. Its rank
    test, which "ranks the returns in the sample and sums the ranks within
    each group", is the Kruskal-Wallis test; the Friedman test is its
    version for blocked data, ranking the portfolios within each period.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Portfolio study", illustration 6.2.
    .. [2] M. Friedman, "The use of ranks to avoid the assumption of
       normality implicit in the analysis of variance", *Journal of the
       American Statistical Association* 32(200), 1937.

    Examples
    --------
    Illustration 6.2: annual excess returns of the lowest and highest
    price-earnings quintiles, 1988-1992. Paired by year, the difference of
    4.3 % a year has a t-statistic of 2.31 with 4 degrees of freedom:

    >>> import pandas as pd
    >>> from investval.efficiency import compare_portfolios
    >>> excess = pd.DataFrame(
    ...     {
    ...         "lowest PE": [0.0384, -0.0083, 0.0210, 0.0668, 0.0064],
    ...         "highest PE": [-0.0174, -0.0063, -0.0144, -0.0406, -0.0125],
    ...     },
    ...     index=[1988, 1989, 1990, 1991, 1992],
    ... )
    >>> result = compare_portfolios(excess)
    >>> round(result.extreme_difference, 4), round(result.extreme_t_statistic, 2)
    (0.0431, 2.31)
    >>> result.extreme_df, round(result.extreme_p_value, 3)
    (4.0, 0.082)

    The two quintiles move in opposite directions from year to year
    (correlation -0.94), so treating them as independent samples (Welch's
    test) overstates the evidence:

    >>> unpaired = compare_portfolios(excess, paired=False)
    >>> round(unpaired.extreme_t_statistic, 2), round(unpaired.extreme_p_value, 3)
    (3.01, 0.026)
    """
    if isinstance(excess_returns, pd.DataFrame):
        frame = excess_returns.astype(np.float64)
    else:
        frame = _to_frame(excess_returns, "excess_returns")
        frame.columns = pd.RangeIndex(1, frame.shape[1] + 1)
    if frame.shape[1] < 2:
        raise ValueError("compare_portfolios needs at least two portfolios (columns)")
    n = frame.notna().sum()
    mean = frame.mean()
    std = frame.std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = std / np.sqrt(n)
        t = mean / se
    table = pd.DataFrame(
        {
            "n_periods": n,
            "mean": mean,
            "std": std,
            "standard_error": se,
            "t_statistic": t,
            "p_value": _two_sided_t_p_value(t, n - 1),
        }
    )
    table.index.name = "portfolio"
    nan = float("nan")
    if paired:
        complete = frame.dropna(how="any").to_numpy()
        f_name, rank_name, t_name = "blocked", "friedman", "paired"
        f_stat, f_p = _block_anova(complete)
        rank_stat, rank_p = nan, nan
        if complete.shape[1] >= 3 and complete.shape[0] >= 2:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                try:
                    friedman = stats.friedmanchisquare(*complete.T)
                    rank_stat = float(friedman.statistic)
                    rank_p = float(friedman.pvalue)
                except ValueError:  # degenerate ranks
                    pass
        first, last = complete[:, 0], complete[:, -1]
        difference = float((first - last).mean()) if first.size else nan
        t_stat, t_df, t_p = _paired_t(first, last)
    else:
        groups = [frame[c].dropna().to_numpy() for c in frame.columns]
        f_name = "classical" if equal_var else "welch"
        rank_name = "kruskal"
        t_name = "student" if equal_var else "welch"
        with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            if equal_var:
                classical = stats.f_oneway(*groups)
                f_stat, f_p = float(classical.statistic), float(classical.pvalue)
            else:
                f_stat, f_p = _welch_anova(groups)
            try:
                kruskal = stats.kruskal(*groups)
                rank_stat, rank_p = float(kruskal.statistic), float(kruskal.pvalue)
            except ValueError:  # all values identical
                rank_stat, rank_p = nan, nan
        difference = float(mean.iloc[0] - mean.iloc[-1])
        t_stat, t_df, t_p = _two_sample_t(groups[0], groups[-1], equal_var)
    return PortfolioComparisonResult(
        portfolio_statistics=table,
        paired=bool(paired),
        f_test=f_name,
        f_statistic=f_stat,
        f_p_value=f_p,
        rank_test=rank_name,
        rank_statistic=rank_stat,
        rank_p_value=rank_p,
        t_test=t_name,
        extreme_difference=difference,
        extreme_t_statistic=t_stat,
        extreme_df=t_df,
        extreme_p_value=t_p,
    )


# ---------------------------------------------------------------------------
# Time-series properties of price changes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class SerialCorrelationResult(Result):
    r"""Serial correlation of returns and its significance.

    Fields hold Python scalars for a single series and Series (indexed by
    column) for a DataFrame of series.

    Attributes
    ----------
    coefficient : float or pandas.Series
        Correlation between the return of a period and the return ``lag``
        periods earlier.
    standard_error : float or pandas.Series
        Large-sample standard error under the hypothesis of no correlation,
        :math:`1 / \sqrt{n}`.
    z_statistic : float or pandas.Series
        ``coefficient / standard_error``.
    p_value : float or pandas.Series
        Two-sided p-value from the normal distribution.
    n_observations : int or pandas.Series
        Number of pairs of returns used.
    lag : int
        The lag.
    """

    coefficient: Any
    standard_error: Any
    z_statistic: Any
    p_value: Any
    n_observations: Any
    lag: int


def serial_correlation(returns: Any, lag: int = 1) -> SerialCorrelationResult:
    r"""Serial correlation of returns, a test of short-term predictability.

    A serial correlation of zero means that price changes in consecutive
    periods are unrelated, so past prices cannot predict future prices. A
    significantly positive value indicates price momentum, a significantly
    negative one price reversals (ch. 6, "Serial correlation").

    Parameters
    ----------
    returns : pandas.Series, pandas.DataFrame or array_like
        Returns (or price changes) in time order; a DataFrame or 2-D array
        is tested column by column.
    lag : int, default 1
        Number of periods between the correlated returns; 1 compares
        consecutive periods.

    Returns
    -------
    SerialCorrelationResult
        Coefficient, standard error, z-statistic, p-value and number of
        pairs.

    See Also
    --------
    runs_test : A non-parametric test of the same hypothesis.
    roll_spread : The bid-ask bounce that creates negative serial correlation.

    Notes
    -----
    The coefficient is the Pearson correlation of the pairs
    :math:`(R_t, R_{t-k})`, as computed by :meth:`pandas.Series.autocorr`;
    pairs with a missing value are dropped. Under the hypothesis of no
    correlation it is approximately normal with standard error
    :math:`1/\sqrt{n}` (Bartlett). Non-trading of illiquid stocks biases
    the serial correlation of index returns upwards and the bid-ask bounce
    biases that of transaction prices downwards; a statistically
    significant correlation also has to survive transaction costs to be
    exploitable.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Time series properties of price changes".
    .. [2] E. F. Fama, "The behavior of stock-market prices", *Journal of
       Business* 38(1), 1965.

    Examples
    --------
    Returns that alternate in sign have a serial correlation of -1:

    >>> from investval.efficiency import serial_correlation
    >>> result = serial_correlation([0.01, -0.01] * 10)
    >>> round(result.coefficient, 4), result.n_observations
    (-1.0, 19)
    """
    if not _is_int(lag) or lag < 1:
        raise ValueError(f"lag must be a positive integer; got {lag!r}")
    values, labels, kind = _columns(returns, "returns")
    k = values.shape[1]
    coefficient = np.full(k, np.nan)
    n_pairs = np.zeros(k, dtype=int)
    for j in range(k):
        current, previous = values[lag:, j], values[:-lag, j]
        valid = ~np.isnan(current) & ~np.isnan(previous)
        n_pairs[j] = int(valid.sum())
        if n_pairs[j] < 3:
            continue
        a = current[valid] - current[valid].mean()
        b = previous[valid] - previous[valid].mean()
        denominator = np.sqrt((a * a).sum() * (b * b).sum())
        if denominator > 0:
            coefficient[j] = (a * b).sum() / denominator
    with np.errstate(divide="ignore", invalid="ignore"):
        se = 1.0 / np.sqrt(n_pairs)
        z = coefficient / se
    p = 2.0 * special.ndtr(-np.abs(z))
    return SerialCorrelationResult(
        coefficient=_pack(coefficient, labels, kind, "coefficient"),
        standard_error=_pack(se, labels, kind, "standard_error"),
        z_statistic=_pack(z, labels, kind, "z_statistic"),
        p_value=_pack(p, labels, kind, "p_value"),
        n_observations=_pack(n_pairs, labels, kind, "n_observations"),
        lag=int(lag),
    )


@dataclass(frozen=True, repr=False)
class RunsTestResult(Result):
    """Runs test of randomness of the sequence of price changes.

    Fields hold Python scalars for a single series and Series (indexed by
    column) for a DataFrame.

    Attributes
    ----------
    n_observations : int or pandas.Series
        Number of price changes in the sequence.
    n_runs : int or pandas.Series
        Number of runs (maximal sequences of identical signs or labels).
    expected_runs : float or pandas.Series
        Expected number of runs if the sequence were random.
    standard_deviation : float or pandas.Series
        Standard deviation of the number of runs under randomness.
    z_statistic : float or pandas.Series
        ``(n_runs - expected_runs) / standard_deviation``; negative values
        (fewer runs than expected) indicate positive serial correlation,
        positive values negative correlation.
    p_value : float or pandas.Series
        Two-sided p-value from the normal approximation.
    """

    n_observations: Any
    n_runs: Any
    expected_runs: Any
    standard_deviation: Any
    z_statistic: Any
    p_value: Any


def _run_labels(x: Any, zeros: str) -> np.ndarray:
    if isinstance(x, str):
        return np.array([c for c in x if not c.isspace()], dtype=object)
    arr = np.asarray(x.to_numpy() if isinstance(x, pd.Series) else x)
    if arr.ndim != 1:
        raise ValueError(
            "x must be one-dimensional (pass a DataFrame to test several series)"
        )
    if arr.dtype.kind in "iuf":
        values = arr.astype(np.float64)
        signs = np.sign(values[~np.isnan(values)])
        return signs[signs != 0] if zeros == "drop" else signs
    return arr[~pd.isna(arr)]


def _runs_statistics(labels: np.ndarray) -> tuple[float, ...]:
    n = labels.size
    n_runs = 0 if n == 0 else 1 + int(np.sum(labels[1:] != labels[:-1]))
    counts = np.unique(labels, return_counts=True)[1].astype(np.float64)
    s2 = float((counts**2).sum())
    s3 = float((counts**3).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.float64(n * (n + 1) - s2) / n
        variance = np.float64(s2 * (s2 + n * (n + 1)) - 2 * n * s3 - n**3) / (
            n**2 * (n - 1)
        )
        sd = np.sqrt(np.maximum(variance, 0.0)) if np.isfinite(variance) else np.nan
        z = (n_runs - expected) / sd
    p = 2.0 * special.ndtr(-np.abs(z))
    return n, n_runs, float(expected), float(sd), float(z), float(p)


def runs_test(x: Any, *, zeros: str = "drop") -> RunsTestResult:
    r"""Runs test: compare the number of runs of price changes with chance.

    A run is a maximal sequence of price changes of the same sign; the
    series up, up, up, down, down, up (``"UUU DD U"``) has three runs. More
    runs than expected in a random series indicate negative correlation of
    price changes, fewer runs positive correlation (ch. 6, "Runs tests").

    Parameters
    ----------
    x : str, array_like, pandas.Series or pandas.DataFrame
        The sequence of price *changes*: numbers (returns or price changes,
        whose signs are used; do not pass price levels, which are all
        positive), labels such as ``["U", "D", ...]``, or a string of
        one-character labels in which whitespace is ignored (``"UUU DD U"``,
        U for up and D for down). A DataFrame is tested column by column.
        Missing values are dropped.
    zeros : {"drop", "separate"}, default "drop"
        For numeric input, drop zero changes or treat them as a third
        category (as in Fama, 1965). Labels are always used as given.

    Returns
    -------
    RunsTestResult
        Number of observations and runs, expected runs, their standard
        deviation, the z-statistic and its p-value.

    See Also
    --------
    serial_correlation : The parametric counterpart.

    Notes
    -----
    With :math:`n_i` observations in category *i* and :math:`N = \sum n_i`,
    the number of runs of a random sequence has mean and variance
    (Wald and Wolfowitz; Fama, 1965)

    .. math::

        E(R) = \frac{N(N+1) - \sum n_i^2}{N}, \qquad
        \operatorname{Var}(R) = \frac{\sum n_i^2 \left(\sum n_i^2 + N(N+1)\right)
        - 2N \sum n_i^3 - N^3}{N^2 (N-1)},

    which for two categories reduce to :math:`2 n_1 n_2 / N + 1` and
    :math:`2 n_1 n_2 (2 n_1 n_2 - N) / [N^2 (N - 1)]`. The z-statistic uses
    the normal approximation, without a continuity correction.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Runs tests".
    .. [2] E. F. Fama, "The behavior of stock-market prices", *Journal of
       Business* 38(1), 1965.

    Examples
    --------
    The sequence of the book: 33 price changes (17 up, 16 down) in 18 runs,
    against 17.48 expected in a random series:

    >>> from investval.efficiency import runs_test
    >>> result = runs_test("UUU DD U DDD UU DD U D UU DD U DD UUU DD UU D UU D")
    >>> result.n_observations, result.n_runs, round(result.expected_runs, 2)
    (33, 18, 17.48)
    """
    check_option(zeros, "zeros", ("drop", "separate"))
    if isinstance(x, pd.DataFrame):
        rows = [_runs_statistics(_run_labels(x[c], zeros)) for c in x.columns]
        table = pd.DataFrame(
            rows,
            index=x.columns,
            columns=[
                "n_observations",
                "n_runs",
                "expected_runs",
                "standard_deviation",
                "z_statistic",
                "p_value",
            ],
        )
        return RunsTestResult(**{c: table[c] for c in table.columns})
    n, n_runs, expected, sd, z, p = _runs_statistics(_run_labels(x, zeros))
    return RunsTestResult(
        n_observations=int(n),
        n_runs=int(n_runs),
        expected_runs=expected,
        standard_deviation=sd,
        z_statistic=z,
        p_value=p,
    )


def roll_spread(returns: Any) -> Any:
    r"""Effective bid-ask spread implied by the serial covariance of returns (Roll).

    When trades alternate randomly between the bid and the ask price,
    transaction prices bounce, and consecutive price changes are negatively
    correlated even if the underlying value follows a random walk. Roll
    (1984) inverts the relationship to measure the spread.

    Parameters
    ----------
    returns : pandas.Series, pandas.DataFrame or array_like
        Returns (giving the spread as a fraction of the price) or price
        changes (giving it in price units), in time order. A DataFrame or
        2-D array is measured column by column.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`s = 2 \sqrt{-\operatorname{Cov}(R_t, R_{t-1})}`; a Series
        indexed by column for a DataFrame.

    Raises
    ------
    ValueError
        If the serial covariance is positive (the square root is undefined)
        and the ``invalid`` policy is ``"raise"``.

    See Also
    --------
    serial_correlation : The serial correlation of returns.

    Notes
    -----
    The covariance is the sample covariance (``ddof=1``) of the pairs
    :math:`(R_t, R_{t-1})`. In Roll's model the serial covariance of price
    changes is :math:`-s^2/4`, hence :math:`s = 2\sqrt{-\text{cov}}`. A
    positive serial covariance, common when prices trend or other effects
    dominate the bounce, leaves the spread undefined: the function then
    raises ``ValueError`` under the default ``invalid`` policy and returns
    ``nan`` under ``investval.config_context(invalid="nan")``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Serial correlation".
    .. [2] R. Roll, "A simple implicit measure of the effective bid-ask
       spread in an efficient market", *Journal of Finance* 39(4), 1984.

    Examples
    --------
    A stock worth $100 that trades at random at the bid ($99.75) or the
    ask ($100.25): the measure recovers the 50-cent spread from the price
    changes alone.

    >>> import numpy as np
    >>> from investval.efficiency import roll_spread
    >>> rng = np.random.default_rng(0)
    >>> prices = 100.0 + 0.25 * rng.choice([-1.0, 1.0], size=10_000)
    >>> round(roll_spread(np.diff(prices)), 2)
    0.5
    """
    values, labels, kind = _columns(returns, "returns")
    k = values.shape[1]
    covariance = np.full(k, np.nan)
    for j in range(k):
        current, previous = values[1:, j], values[:-1, j]
        valid = ~np.isnan(current) & ~np.isnan(previous)
        n = int(valid.sum())
        if n >= 2:
            a = current[valid] - current[valid].mean()
            b = previous[valid] - previous[valid].mean()
            covariance[j] = (a * b).sum() / (n - 1)
    mask = domain_check(
        covariance > 0.0,
        "serial covariance of returns is positive; Roll's spread 2 sqrt(-cov) "
        "is undefined",
    )
    with np.errstate(invalid="ignore"):
        spread = 2.0 * np.sqrt(-covariance)
    spread = np.asarray(apply_mask(spread, mask), dtype=np.float64)
    return _pack(spread, labels, kind, "roll_spread")


# ---------------------------------------------------------------------------
# Trading rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class FilterRuleResult(Result):
    """Outcome of a filter rule trading strategy.

    Attributes
    ----------
    strategy_return : float
        Return of the strategy before transaction costs (total, or
        annualised when ``periods_per_year`` was given); an open position
        is valued at the last price.
    buy_and_hold_return : float
        Return of buying at the first price and holding to the last, with
        no transaction cost.
    return_after_costs : float
        Return of the strategy after paying ``transaction_cost`` on every
        transaction, compounded.
    n_transactions : int
        Number of purchases and sales executed; the purchase of a position
        still open at the end counts, its sale does not happen.
    positions : pandas.Series or ndarray
        1 when the strategy holds the asset at the end of a period, else 0.
    trades : pandas.DataFrame
        One row per transaction with columns ``action`` (``"buy"`` or
        ``"sell"``) and ``price``, indexed by period.
    """

    strategy_return: float
    buy_and_hold_return: float
    return_after_costs: float
    n_transactions: int
    positions: Any
    trades: pd.DataFrame


def filter_rule(
    prices: Any,
    threshold: float,
    *,
    transaction_cost: float = 0.0,
    periods_per_year: float | None = None,
) -> FilterRuleResult:
    r"""Backtest an X % filter rule against buy and hold.

    The investor buys when the price rises X % above its previous low and
    holds until the price falls X % below its subsequent high, then sells
    and waits for the next buy signal (ch. 6, "Filter rules", figure 6.1).
    The rule bets on price momentum; the smaller the filter, the more
    transactions and the higher the costs.

    Parameters
    ----------
    prices : pandas.Series or array_like
        Prices (or a total return index, to include dividends) in time
        order. A Series keeps its labels in ``positions`` and ``trades``.
    threshold : float
        The filter X as a decimal (0.05 for a 5 % filter).
    transaction_cost : float, default 0.0
        Cost of each purchase or sale as a fraction of the amount traded.
    periods_per_year : float, optional
        Number of price observations per year (252 for daily prices) to
        annualise the returns; ``None`` reports total returns.

    Returns
    -------
    FilterRuleResult
        Returns of the strategy with and without costs, of buy and hold,
        the number of transactions, the positions and the trades.

    Raises
    ------
    ValueError
        If fewer than two prices are given, or (under the default
        ``invalid`` policy) a price is not positive, ``threshold`` is not
        positive or ``transaction_cost`` is outside [0, 1).

    See Also
    --------
    relative_strength : Another momentum indicator.
    serial_correlation : Tests the momentum the rule bets on.

    Notes
    -----
    Conventions: the strategy starts in cash, with the first price as the
    running low; trades are executed at the price that triggers them; cash
    earns nothing; a position still open at the end is valued at the last
    price, its purchase counts as a transaction and no sale is charged.
    Each transaction costs the fraction *c* of the amount traded, so the
    costs compound over the *n* transactions,

    .. math::

        1 + R_{after\ costs} = (1 + R_{strategy}) (1 - c)^{n},

    while buy and hold is charged no cost.

    Table 6.1 of the book (from Fama and Blume, 1966, and Jensen and
    Bennington, 1970) reports the returns of filters from 0.5 % to 20 %:
    only the 0.5 % filter beat buy and hold, and only before transaction
    costs.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Filter rules", figure 6.1 and table 6.1.
    .. [2] E. F. Fama and M. E. Blume, "Filter rules and stock-market
       trading", *Journal of Business* 39(1), 1966.

    Examples
    --------
    A 5 % filter buys at 100 (5 % above the low of 95), sells at 104 (5 %
    below the high of 110) and buys again at 105:

    >>> from investval.efficiency import filter_rule
    >>> prices = [100.0, 95.0, 100.0, 106.0, 110.0, 104.0, 99.0, 105.0]
    >>> result = filter_rule(prices, 0.05)
    >>> result.n_transactions, round(result.strategy_return, 4)
    (3, 0.04)
    >>> round(result.buy_and_hold_return, 4)
    0.05
    """
    labels = prices.index if isinstance(prices, pd.Series) else None
    p, _ = as_1d(prices, "prices")
    if p.size < 2:
        raise ValueError("filter_rule needs at least two prices")
    if np.ndim(threshold) or np.ndim(transaction_cost):
        raise ValueError("threshold and transaction_cost must be scalars")
    x, cost = float(threshold), float(transaction_cost)
    mask = combine_masks(
        domain_check(not x > 0.0, "threshold must be positive"),
        domain_check(not 0.0 <= cost < 1.0, "transaction_cost must be in [0, 1)"),
        domain_check(bool(np.any(~(p > 0.0))), "prices must be positive"),
    )
    index = labels if labels is not None else pd.RangeIndex(p.size)
    empty_trades = pd.DataFrame(
        {"action": pd.Series(dtype=object), "price": pd.Series(dtype=np.float64)}
    )
    if mask is not None:
        nan = float("nan")
        positions: Any = np.full(p.size, np.nan)
        if labels is not None:
            positions = pd.Series(positions, index=labels, name="position")
        return FilterRuleResult(nan, nan, nan, 0, positions, empty_trades)

    holding = np.zeros(p.size, dtype=int)
    trades: list[tuple[int, str, float]] = []
    invested, low, high, entry, wealth = False, p[0], p[0], np.nan, 1.0
    for t in range(1, p.size):
        price = p[t]
        if not invested:
            low = min(low, price)
            if price >= low * (1.0 + x):
                invested, entry, high = True, price, price
                trades.append((t, "buy", float(price)))
        else:
            high = max(high, price)
            if price <= high * (1.0 - x):
                wealth *= price / entry
                invested, low = False, price
                trades.append((t, "sell", float(price)))
        holding[t] = int(invested)
    if invested:
        wealth *= p[-1] / entry
    n_trades = len(trades)
    total = {
        "strategy": wealth - 1.0,
        "buy_and_hold": p[-1] / p[0] - 1.0,
        "after_costs": wealth * (1.0 - cost) ** n_trades - 1.0,
    }
    if periods_per_year is not None:
        years = (p.size - 1) / float(periods_per_year)
        total = {k: (1.0 + v) ** (1.0 / years) - 1.0 for k, v in total.items()}
    if trades:
        rows, actions, executed = zip(*trades, strict=True)
        trade_table = pd.DataFrame(
            {"action": list(actions), "price": list(executed)},
            index=index[list(rows)],
        )
    else:
        trade_table = empty_trades
    positions = (
        pd.Series(holding, index=labels, name="position")
        if labels is not None
        else holding
    )
    return FilterRuleResult(
        strategy_return=float(total["strategy"]),
        buy_and_hold_return=float(total["buy_and_hold"]),
        return_after_costs=float(total["after_costs"]),
        n_transactions=n_trades,
        positions=positions,
        trades=trade_table,
    )


def relative_strength(prices: Any, window: int, *, method: str = "average") -> Any:
    r"""Relative strength: the current price relative to past prices.

    A variant of the filter rule popular with investors (ch. 6): stocks
    whose recent prices are high relative to their average price over a
    period (say six months) or to the price at the start of the period are
    expected to keep rising. It is not Wilder's relative strength index.

    Parameters
    ----------
    prices : pandas.Series, pandas.DataFrame or array_like
        Prices in time order; a DataFrame or 2-D array holds one column per
        stock.
    window : int
        Length of the look-back period in observations (for example 126
        trading days for six months).
    method : {"average", "start"}, default "average"
        Divide the price by its moving average over the last ``window``
        observations (including the current one), or by the price
        ``window`` observations earlier.

    Returns
    -------
    pandas object or ndarray
        :math:`P_t / \bar P_{t-w+1..t}` or :math:`P_t / P_{t-w}`, with the
        shape and labels of ``prices``; ``nan`` until enough history is
        available.

    See Also
    --------
    filter_rule : The trading rule relative strength generalises.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Filter rules".

    Examples
    --------
    >>> from investval.efficiency import relative_strength
    >>> relative_strength([10.0, 11.0, 12.0, 13.0], 2, method="start")
    array([       nan,        nan, 1.2       , 1.18181818])
    """
    if not _is_int(window) or window < 1:
        raise ValueError(f"window must be a positive integer; got {window!r}")
    check_option(method, "method", ("average", "start"))
    pandas_in = isinstance(prices, pd.Series | pd.DataFrame)
    if pandas_in:
        frame = prices.astype(np.float64)
    else:
        (arr,) = prepare(prices, names=["prices"])
        arr = np.asarray(arr)
        if arr.ndim == 1:
            frame = pd.Series(arr)
        elif arr.ndim == 2:
            frame = pd.DataFrame(arr)
        else:
            raise ValueError(f"prices must be one- or two-dimensional; got {arr.shape}")
    mask = domain_check((frame <= 0.0).to_numpy(), "prices must be positive")
    if mask is not None:
        frame = frame.mask(mask)
    base = frame.rolling(window).mean() if method == "average" else frame.shift(window)
    out = frame / base
    return out if pandas_in else out.to_numpy()


# ---------------------------------------------------------------------------
# Anomalies and professional investors
# ---------------------------------------------------------------------------


def calendar_returns(returns: pd.Series, *, by: str = "month") -> pd.DataFrame:
    """Average returns by calendar month or weekday, tested against other periods.

    The January effect (returns in January far above those of other
    months; Roll, 1983) and the weekend effect (negative returns from
    Friday's close to Monday's close; Gibbons and Hess, 1981) are the
    best-documented temporal anomalies (ch. 6, "Temporal anomalies").

    Parameters
    ----------
    returns : pandas.Series
        Returns indexed by a :class:`pandas.DatetimeIndex` (monthly returns
        for month effects, daily returns for weekday effects).
    by : {"month", "weekday"}, default "month"
        Calendar grouping.

    Returns
    -------
    pandas.DataFrame
        One row per month ("January", ...) or weekday ("Monday", ...)
        present in the data, in calendar order, with the columns
        ``n_observations``, ``mean_return``, ``standard_error``,
        ``mean_other`` (mean return of all other periods), ``difference``
        (``mean_return - mean_other``), and ``t_statistic`` and ``p_value``
        of Welch's two-sample t-test that the difference is zero
        (two-sided).

    Raises
    ------
    TypeError
        If ``returns`` is not a Series with a DatetimeIndex.

    See Also
    --------
    compare_portfolios : Tests across portfolios instead of calendar periods.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Temporal anomalies", figures 6.12 to 6.18.
    .. [2] R. Roll, "Vas ist das? The turn-of-the-year effect and the
       return premia of small firms", *Journal of Portfolio Management*
       9(2), 1983.
    .. [3] M. R. Gibbons and P. Hess, "Day of the week effects and asset
       returns", *Journal of Business* 54(4), 1981.

    Examples
    --------
    Ten years of monthly returns (dated at the start of each month) with
    3 % added every January:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from investval.efficiency import calendar_returns
    >>> dates = pd.date_range("2001-01-01", periods=120, freq="MS")
    >>> monthly = pd.Series(0.01 + 0.02 * np.sin(np.arange(120)), index=dates)
    >>> monthly[dates.month == 1] += 0.03
    >>> table = calendar_returns(monthly)
    >>> table.loc["January", ["difference", "t_statistic", "p_value"]].round(4)
    difference     0.0287
    t_statistic    5.7641
    p_value        0.0002
    Name: January, dtype: float64
    """
    if not isinstance(returns, pd.Series) or not isinstance(
        returns.index, pd.DatetimeIndex
    ):
        raise TypeError("returns must be a pandas Series with a DatetimeIndex")
    check_option(by, "by", ("month", "weekday"))
    data = returns.astype(np.float64).dropna()
    dates = pd.DatetimeIndex(data.index)
    names: tuple[str, ...]
    if by == "month":
        keys = np.asarray(dates.month) - 1
        names = _MONTH_NAMES
    else:
        keys = np.asarray(dates.day_of_week)
        names = _WEEKDAY_NAMES
    values = data.to_numpy()
    rows = {}
    for key in np.unique(keys):
        group, other = values[keys == key], values[keys != key]
        n = group.size
        with np.errstate(divide="ignore", invalid="ignore"):
            se = group.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        mean_other = other.mean() if other.size else np.nan
        t_stat, _, p_value = _two_sample_t(group, other, equal_var=False)
        rows[names[key]] = {
            "n_observations": n,
            "mean_return": group.mean(),
            "standard_error": se,
            "mean_other": mean_other,
            "difference": group.mean() - mean_other,
            "t_statistic": t_stat,
            "p_value": p_value,
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = by
    return table


@dataclass(frozen=True, repr=False)
class PersistenceResult(Result):
    """Transitions of funds between performance groups from one period to the next.

    Attributes
    ----------
    probabilities : pandas.DataFrame
        Probability of moving from group *i* this period (rows) to group *j*
        next period (columns); group 1 holds the best performers. Without
        persistence every entry is close to ``1 / n_groups``.
    counts : pandas.DataFrame
        Number of observed transitions.
    chi2_statistic : float
        Chi-square statistic of the test that the next period's group is
        independent of this period's.
    p_value : float
        p-value of the chi-square test.
    """

    probabilities: pd.DataFrame
    counts: pd.DataFrame
    chi2_statistic: float
    p_value: float


def performance_persistence(returns: Any, n_groups: int = 4) -> PersistenceResult:
    """Do winners keep winning? Transition matrix of performance quartiles.

    Funds are ranked into groups by their return in each period, and the
    transitions between consecutive periods are counted. If performance
    did not persist, every transition probability would be close to
    ``1 / n_groups`` (25 % for quartiles). Table 6.4 of the book (fund
    managers, 1983-1990; the source is not named) shows that a manager in
    the top quartile one year had a 26 % chance of staying there the next
    year and a 27 % chance of falling to the bottom quartile: little
    persistence (ch. 6, "Money managers").

    Parameters
    ----------
    returns : pandas.DataFrame or array_like
        Returns (or risk-adjusted excess returns) of the funds, one row per
        period and one column per fund. Funds missing in a period are left
        out of the transitions into and out of that period.
    n_groups : int, default 4
        Number of performance groups (4 for quartiles, as in table 6.4).

    Returns
    -------
    PersistenceResult
        Transition probabilities and counts, and the chi-square test of
        independence.

    Raises
    ------
    ValueError
        If there are fewer than two periods.

    See Also
    --------
    assign_portfolios : The ranking into groups (here 1 = best).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 6, "Money managers", table 6.4.

    Examples
    --------
    Four funds whose ranking never changes stay in their quartile:

    >>> import pandas as pd
    >>> from investval.efficiency import performance_persistence
    >>> returns = pd.DataFrame(
    ...     [
    ...         [0.10, 0.05, 0.00, -0.05],
    ...         [0.20, 0.10, 0.05, 0.0],
    ...         [0.0, -0.1, -0.2, -0.3],
    ...     ]
    ... )
    >>> performance_persistence(returns).probabilities
    next_group    1    2    3    4
    group
    1           1.0  0.0  0.0  0.0
    2           0.0  1.0  0.0  0.0
    3           0.0  0.0  1.0  0.0
    4           0.0  0.0  0.0  1.0
    """
    frame = _to_frame(returns, "returns")
    if frame.shape[0] < 2:
        raise ValueError("performance_persistence needs at least two periods")
    groups = assign_portfolios(-frame, n_groups).to_numpy()
    current, following = groups[:-1].ravel(), groups[1:].ravel()
    valid = ~np.isnan(current) & ~np.isnan(following)
    counts = np.zeros((n_groups, n_groups))
    np.add.at(
        counts,
        (current[valid].astype(int) - 1, following[valid].astype(int) - 1),
        1.0,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        probabilities = counts / counts.sum(axis=1, keepdims=True)
    nan = float("nan")
    if (counts.sum(axis=0) > 0).all() and (counts.sum(axis=1) > 0).all():
        test = stats.chi2_contingency(counts, correction=False)
        chi2, p_value = float(test.statistic), float(test.pvalue)
    else:
        chi2, p_value = nan, nan
    labels = pd.RangeIndex(1, n_groups + 1)
    index = pd.Index(labels, name="group")
    columns = pd.Index(labels, name="next_group")
    return PersistenceResult(
        probabilities=pd.DataFrame(probabilities, index=index, columns=columns),
        counts=pd.DataFrame(counts.astype(int), index=index, columns=columns),
        chi2_statistic=chi2,
        p_value=p_value,
    )
