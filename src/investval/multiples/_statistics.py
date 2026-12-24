r"""Descriptive tests of a multiple (book chapter 17).

Before a multiple is used to call a firm cheap or expensive, the analyst
needs to know what a high, a low and a typical value of it are, across the
sector and across the market (ch. 17, "Descriptive tests"). Multiples are
bounded below by zero and unbounded above, so their distributions are
skewed to the right: the mean exceeds the median, and a few firms whose
earnings collapsed to cents can carry multiples of 500 or 10,000 that make
the mean meaningless. Firms with negative earnings drop out of a PE sample
altogether, and since they are the loss makers, the remaining sample is
biased.

* :func:`describe_multiples` summarises the distribution: the mean, the
  median, the standard deviation, percentiles, and how many firms were
  excluded because the multiple was not meaningful, with optional capping or
  dropping of outliers above a limit (the practice of data services);
* :func:`aggregate_multiple` computes the multiple from aggregated values
  (total market value over total earnings, loss makers included), one of the
  book's three fixes for the bias;
* :func:`mismatch_quadrant` places each firm in the matrix of a multiple
  against its companion variable (PBV against ROE, EV/invested capital
  against the return on capital, PS against the net margin), where a low
  multiple with a high companion variable flags a cheap firm (ch. 19-20);
* :func:`market_multiple_statistics` and :func:`price_of_growth_us` are the
  reference tables the book prints for the US and global markets in
  January 2011: what a typical multiple was, and what the market paid for
  growth over 2000-2011.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 17,
   "Descriptive tests".
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._validation import apply_mask, check_option, domain_check, finalize

__all__ = [
    "MultipleStatisticsResult",
    "aggregate_multiple",
    "describe_multiples",
    "market_multiple_statistics",
    "mismatch_quadrant",
    "price_of_growth_us",
]

# Percentiles the book recommends looking at besides the median (ch. 17,
# "Distributional characteristics", p. 637 of the Russian edition).
_BOOK_PERCENTILES = (0.10, 0.25, 0.75, 0.90)


@dataclass(frozen=True, repr=False)
class MultipleStatisticsResult(Result):
    """Distribution of a multiple across firms.

    For a 1-D input every field is a scalar; for a DataFrame (one column per
    multiple or per sector) every scalar field is a :class:`pandas.Series`
    indexed by the columns and ``percentiles`` is a DataFrame.

    Attributes
    ----------
    n_firms : int or pandas.Series
        Number of observations passed in.
    n_used : int or pandas.Series
        Number of observations the statistics are computed from.
    n_excluded : int or pandas.Series
        Observations left out because the multiple is missing or not
        meaningful (zero or negative, typically a negative denominator such
        as negative earnings). The excluded firms are the source of the
        sampling bias the book warns about.
    n_outliers : int or pandas.Series
        Observations above ``upper_limit`` that were capped or dropped.
    mean : float or pandas.Series
        Arithmetic mean; pulled up by outliers.
    median : float or pandas.Series
        Median, the better measure of a typical firm for a skewed
        distribution.
    standard_deviation : float or pandas.Series
        Sample standard deviation (divides by :math:`n - 1`).
    skewness : float or pandas.Series
        Bias-corrected sample skewness; positive for the right-skewed
        distributions multiples usually have. ``nan`` with fewer than three
        observations.
    minimum : float or pandas.Series
        Smallest value used.
    maximum : float or pandas.Series
        Largest value used (after capping).
    percentiles : pandas.Series or pandas.DataFrame
        Requested percentiles, indexed by the percentile as a fraction
        (``0.25`` for the 25th percentile), linear interpolation.
    """

    n_firms: Any
    n_used: Any
    n_excluded: Any
    n_outliers: Any
    mean: Any
    median: Any
    standard_deviation: Any
    skewness: Any
    minimum: Any
    maximum: Any
    percentiles: Any


def _check_percentiles(percentiles: Any) -> np.ndarray:
    if isinstance(percentiles, numbers.Real):
        percentiles = [percentiles]
    try:
        q = np.asarray(percentiles, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("percentiles must be a sequence of numbers") from exc
    if q.ndim != 1:
        raise ValueError("percentiles must be one-dimensional")
    if np.any(~np.isfinite(q)) or np.any(q < 0.0) or np.any(q > 1.0):
        raise ValueError(
            "percentiles must be fractions between 0 and 1 (0.25 for the 25th)"
        )
    return q


def _skewness(x: np.ndarray) -> float:
    n = x.size
    if n < 3:
        return float("nan")
    sd = x.std(ddof=1)
    if sd == 0.0:
        return float("nan")
    z = (x - x.mean()) / sd
    return float(n / ((n - 1) * (n - 2)) * np.sum(z**3))


def _describe_column(
    values: np.ndarray,
    q: np.ndarray,
    exclude_nonpositive: bool,
    upper_limit: float | None,
    outliers: str,
) -> dict[str, Any]:
    n_firms = int(values.size)
    keep = np.isfinite(values)
    if exclude_nonpositive:
        keep &= values > 0.0
    x = values[keep]
    n_excluded = n_firms - int(x.size)
    n_outliers = 0
    if upper_limit is not None:
        above = x > upper_limit
        n_outliers = int(above.sum())
        x = np.minimum(x, upper_limit) if outliers == "cap" else x[~above]
    n_used = int(x.size)
    if n_used == 0:
        nan = float("nan")
        stats = dict.fromkeys(
            ("mean", "median", "standard_deviation", "skewness", "minimum", "maximum"),
            nan,
        )
        pct = np.full(q.shape, np.nan)
    else:
        stats = {
            "mean": float(x.mean()),
            "median": float(np.median(x)),
            "standard_deviation": float(x.std(ddof=1)) if n_used > 1 else float("nan"),
            "skewness": _skewness(x),
            "minimum": float(x.min()),
            "maximum": float(x.max()),
        }
        pct = np.percentile(x, 100.0 * q) if q.size else np.empty(0)
    return {
        "n_firms": n_firms,
        "n_used": n_used,
        "n_excluded": n_excluded,
        "n_outliers": n_outliers,
        **stats,
        "percentiles": np.asarray(pct, dtype=np.float64),
    }


def describe_multiples(
    multiples: Any,
    *,
    percentiles: Sequence[float] = _BOOK_PERCENTILES,
    exclude_nonpositive: bool = True,
    upper_limit: float | None = None,
    outliers: str = "cap",
) -> MultipleStatisticsResult:
    r"""Distribution of a multiple across firms: mean, median, spread, percentiles.

    Knowing the distribution of a multiple - its typical value and what
    counts as high or low - is the second of the four steps of relative
    valuation (ch. 17). The standard statistics are a start, but multiples
    cannot be negative and have no upper bound, so their distributions are
    skewed to the right and the median describes a typical firm far better
    than the mean; percentiles (10th, 25th, 75th, 90th) tell which values
    are high or low for the group.

    Firms whose multiple cannot be computed - a PE with negative earnings -
    are excluded and counted in ``n_excluded``. Because the excluded firms
    are the loss makers, statistics of the remaining firms are biased; see
    :func:`aggregate_multiple` for a multiple that keeps them. Outliers can
    be capped at a limit or dropped, the two practices of data services the
    book describes (for example, every PE above 500 set to 500).

    Parameters
    ----------
    multiples : array_like, pandas.Series or pandas.DataFrame
        Values of the multiple, one per firm. A DataFrame is described
        column by column (one column per multiple or per sector). Missing
        values (``nan``) count as excluded.
    percentiles : sequence of float, default (0.10, 0.25, 0.75, 0.90)
        Percentiles to report, as fractions. The default is the set the
        book suggests (ch. 17, p. 637 of the Russian edition); the median is
        always reported separately.
    exclude_nonpositive : bool, default True
        Exclude zero and negative values, which arise from a negative
        denominator and are "not meaningful". Set to False for a quantity
        that may legitimately be negative, such as an earnings yield.
    upper_limit : float, optional
        Treat values above this limit as outliers. ``None`` keeps all
        values.
    outliers : {"cap", "drop"}, default "cap"
        With ``upper_limit``: ``"cap"`` sets outliers to the limit,
        ``"drop"`` leaves them out of the statistics.

    Returns
    -------
    MultipleStatisticsResult
        Counts, ``mean``, ``median``, ``standard_deviation``, ``skewness``,
        ``minimum``, ``maximum`` and ``percentiles``.

    Raises
    ------
    ValueError
        If ``multiples`` has more than two dimensions or no columns, a
        percentile lies outside [0, 1] or ``outliers`` is not one of the
        options.
    TypeError
        If the values are not numeric.

    See Also
    --------
    aggregate_multiple : The multiple of the aggregated sector.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Descriptive tests".

    Examples
    --------
    Trailing PE ratios of 16 beverage firms in 2001 (book illustration
    17.1); the book prints an average of 22.66:

    >>> from investval.multiples import describe_multiples
    >>> pe = [
    ...     29.18,
    ...     43.65,
    ...     24.31,
    ...     16.24,
    ...     21.76,
    ...     8.96,
    ...     8.94,
    ...     10.07,
    ...     23.02,
    ...     33.00,
    ...     44.33,
    ...     10.59,
    ...     25.19,
    ...     16.47,
    ...     37.14,
    ...     9.70,
    ... ]
    >>> stats = describe_multiples(pe)
    >>> round(stats.mean, 2), round(stats.median, 2), stats.n_used
    (22.66, 22.39, 16)
    >>> stats.percentiles.round(1)
    0.10     9.3
    0.25    10.5
    0.75    30.1
    0.90    40.4
    dtype: float64

    A firm with negative earnings has no meaningful PE and is excluded; a
    firm whose earnings fell to a few cents is an outlier, here capped at
    500:

    >>> stats = describe_multiples([12.0, 15.0, -8.0, 18.0, 2000.0], upper_limit=500)
    >>> stats.n_excluded, stats.n_outliers, stats.maximum, round(stats.mean, 2)
    (1, 1, 500.0, 136.25)
    """
    check_option(outliers, "outliers", ("cap", "drop"))
    q = _check_percentiles(percentiles)
    if upper_limit is not None:
        if isinstance(upper_limit, bool) or not isinstance(upper_limit, numbers.Real):
            raise TypeError(f"upper_limit must be a number; got {upper_limit!r}")
        upper_limit = float(upper_limit)
    frame = multiples if isinstance(multiples, pd.DataFrame) else None
    try:
        values = np.asarray(multiples, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("multiples must contain numbers") from exc
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim > 2:
        raise ValueError(
            f"multiples must be one- or two-dimensional; got shape {values.shape}"
        )
    if values.ndim == 1:
        out = _describe_column(values, q, exclude_nonpositive, upper_limit, outliers)
        out["percentiles"] = pd.Series(out["percentiles"], index=pd.Index(q))
        return MultipleStatisticsResult(**out)
    if values.shape[1] == 0:
        raise ValueError("multiples has no columns to describe")
    columns = frame.columns if frame is not None else pd.RangeIndex(values.shape[1])
    per_column = [
        _describe_column(values[:, j], q, exclude_nonpositive, upper_limit, outliers)
        for j in range(values.shape[1])
    ]
    fields: dict[str, Any] = {}
    for key in per_column[0]:
        if key == "percentiles":
            continue
        fields[key] = pd.Series([c[key] for c in per_column], index=columns)
    fields["percentiles"] = pd.DataFrame(
        np.column_stack([c["percentiles"] for c in per_column]),
        index=pd.Index(q),
        columns=columns,
    )
    return MultipleStatisticsResult(**fields)


def aggregate_multiple(value: Any, metric: Any) -> Any:
    r"""Multiple of a group computed from aggregated values.

    The ratio of the sum of the numerators to the sum of the denominators
    over all firms, money losers included,

    .. math::

        \text{aggregate multiple} = \frac{\sum_i V_i}{\sum_i X_i},

    for example the total market value of equity of a sector over its total
    net income. It is one of the three ways the book offers to remove the
    bias that excluding firms with negative earnings creates in an average
    PE (ch. 17, figure 17.2): it keeps those firms in the denominator. The
    result is a value-weighted harmonic mean of the individual multiples.

    Parameters
    ----------
    value : array_like, pandas.Series or pandas.DataFrame
        Numerator of each firm: market value of equity (or price times
        shares), enterprise value, ... Firms run along the first axis; the
        columns of a 2-D input are separate groups.
    metric : array_like, pandas.Series or pandas.DataFrame
        Denominator of each firm on the same basis: net income, EBITDA,
        book value, revenue. Negative values (losses) are included. Two
        Series, or two DataFrames, are aligned on their labels; an array
        pairs with the other input by position. The two inputs must have
        the same shape: a Series is not broadcast against a DataFrame,
        because the sums run over the firms of each column.

    Returns
    -------
    float, ndarray or pandas.Series
        The aggregate multiple: a float for 1-D inputs, one value per
        column for 2-D inputs (a Series indexed by the columns of a
        DataFrame). Firms with a missing value or metric are ignored; a
        group in which no firm has both is ``nan``.

    Raises
    ------
    ValueError
        If the inputs do not have the same shape, or (``invalid`` option
        ``"raise"``) the aggregated metric of a group with firms is not
        positive, so that the multiple is not meaningful.

    See Also
    --------
    describe_multiples : Mean, median and percentiles of the multiple.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Biases in estimating multiples".

    Examples
    --------
    Three firms, one losing money: its PE cannot be computed, but its loss
    reduces the aggregate earnings of the group:

    >>> from investval.multiples import aggregate_multiple
    >>> aggregate_multiple([1000.0, 600.0, 400.0], [50.0, 40.0, -10.0])
    25.0

    Columns of a DataFrame are separate sectors:

    >>> import pandas as pd
    >>> market_cap = pd.DataFrame(
    ...     {"software": [900.0, 300.0], "chemicals": [500.0, 700.0]}
    ... )
    >>> net_income = pd.DataFrame(
    ...     {"software": [30.0, -10.0], "chemicals": [40.0, 50.0]}
    ... )
    >>> aggregate_multiple(market_cap, net_income).round(2)
    software     60.00
    chemicals    13.33
    dtype: float64
    """
    frame = next((a for a in (value, metric) if isinstance(a, pd.DataFrame)), None)
    if isinstance(value, pd.Series) and isinstance(metric, pd.Series):
        value, metric = value.align(metric, join="outer")
    elif isinstance(value, pd.DataFrame) and isinstance(metric, pd.DataFrame):
        value, metric = value.align(metric, join="outer")
        frame = value
    try:
        v = np.asarray(value, dtype=np.float64)
        m = np.asarray(metric, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("value and metric must contain numbers") from exc
    if v.shape != m.shape:
        hint = (
            " (a Series or 1-D array is not broadcast against a DataFrame: the "
            "sums run over the firms of each column)"
            if v.ndim != m.ndim and frame is not None
            else ""
        )
        raise ValueError(
            f"value and metric must have the same shape{hint}; got {v.shape} and "
            f"{m.shape}"
        )
    if v.ndim == 0 or v.ndim > 2:
        raise ValueError("value and metric must be one- or two-dimensional")
    usable = np.isfinite(v) & np.isfinite(m)
    has_firms = usable.any(axis=0)
    total_value = np.where(usable, v, 0.0).sum(axis=0)
    total_metric = np.where(usable, m, 0.0).sum(axis=0)
    mask = domain_check(
        has_firms & (total_metric <= 0.0),
        "the aggregated metric must be positive for the multiple to be meaningful",
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(has_firms, total_value / total_metric, np.nan)
    result = apply_mask(ratio, mask)
    if v.ndim == 2 and frame is not None:
        return pd.Series(np.asarray(result, dtype=np.float64), index=frame.columns)
    return finalize(np.asarray(result, dtype=np.float64))


_QUADRANTS = {
    (False, True): "undervalued",
    (True, False): "overvalued",
    (True, True): "high multiple, high fundamental",
    (False, False): "low multiple, low fundamental",
}


def mismatch_quadrant(
    multiple: Any,
    fundamental: Any,
    *,
    multiple_cutoff: float | None = None,
    fundamental_cutoff: float | None = None,
) -> Any:
    """Quadrant of each firm in the matrix of a multiple against its driver.

    The book's matrices plot a multiple against its companion variable:
    the PBV against the return on equity (or ROE minus the cost of equity),
    the value to book capital against the return on capital minus the cost
    of capital, the PS against the net margin (ch. 19-20). Firms with a low
    multiple and a high companion variable are potentially undervalued,
    firms with a high multiple and a low companion variable potentially
    overvalued; the other two quadrants are priced consistently with their
    fundamentals.

    Parameters
    ----------
    multiple : array_like or pandas.Series
        The multiple of each firm.
    fundamental : array_like or pandas.Series
        Its companion variable for the same firms (aligned on the index
        when both are Series).
    multiple_cutoff : float, optional
        Line between high and low multiples; defaults to the median of the
        firms (the book draws the lines at typical values of the group
        without fixing them).
    fundamental_cutoff : float, optional
        Line between high and low values of the fundamental; defaults to
        the median. For a PBV-ROE matrix the cost of equity is a natural
        choice.

    Returns
    -------
    ndarray of str or pandas.Series
        ``"undervalued"``, ``"overvalued"``, ``"high multiple, high
        fundamental"`` or ``"low multiple, low fundamental"`` for each
        firm (a value at a cutoff counts as high), ``None`` where a value
        or a cutoff is missing. A Series keeps the firm labels.

    Raises
    ------
    ValueError
        If the inputs are not one-dimensional or differ in length.

    See Also
    --------
    investval.multiples.companion_variable : Which fundamental to use.
    investval.multiples.MultiplesRegression : The regression alternative,
        which also measures how much the multiple should differ.

    Notes
    -----
    The book lists the limits of the screen: it uses current rather than
    expected values of the fundamental, it assumes the relation is linear
    and it ignores differences in risk and growth.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 19, "Looking for undervalued securities: PBV and ROE"; ch. 20,
       "Looking for undervalued securities: PS and margins".

    Examples
    --------
    >>> import pandas as pd
    >>> from investval.multiples import mismatch_quadrant
    >>> pbv = pd.Series({"A": 0.8, "B": 3.0, "C": 2.5, "D": 1.0})
    >>> roe = pd.Series({"A": 0.18, "B": 0.06, "C": 0.20, "D": 0.05})
    >>> mismatch_quadrant(pbv, roe, multiple_cutoff=2.0, fundamental_cutoff=0.10)
    A                        undervalued
    B                         overvalued
    C    high multiple, high fundamental
    D      low multiple, low fundamental
    dtype: object
    """
    if isinstance(multiple, pd.Series) and isinstance(fundamental, pd.Series):
        multiple, fundamental = multiple.align(fundamental, join="outer")
    index = next(
        (a.index for a in (multiple, fundamental) if isinstance(a, pd.Series)), None
    )
    try:
        m = np.asarray(multiple, dtype=np.float64)
        f = np.asarray(fundamental, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("multiple and fundamental must contain numbers") from exc
    if m.ndim != 1 or f.ndim != 1:
        raise ValueError("multiple and fundamental must be one-dimensional")
    if m.shape != f.shape:
        raise ValueError(
            f"multiple and fundamental must have the same length; got {m.size} and "
            f"{f.size}"
        )
    usable = np.isfinite(m) & np.isfinite(f)
    nan = float("nan")
    if multiple_cutoff is None:
        multiple_cutoff = float(np.median(m[usable])) if usable.any() else nan
    if fundamental_cutoff is None:
        fundamental_cutoff = float(np.median(f[usable])) if usable.any() else nan
    m_cut, f_cut = float(multiple_cutoff), float(fundamental_cutoff)
    if np.isnan(m_cut) or np.isnan(f_cut):
        # A missing cutoff leaves every quadrant unknown.
        usable = np.zeros_like(usable)
    labels = np.empty(m.shape, dtype=object)
    for k in range(m.size):
        if usable[k]:
            labels[k] = _QUADRANTS[(bool(m[k] >= m_cut), bool(f[k] >= f_cut))]
        else:
            labels[k] = None
    if index is not None:
        return pd.Series(labels, index=index, dtype=object)
    return labels


# Distributions of multiples printed in the book, January 2011. Columns:
# multiple, market, n_firms, mean, median, standard_deviation,
# percentile_25, percentile_75, minimum, maximum, source (Russian edition
# pages). None where the book prints no value.
_MARKET_STATISTICS = (
    (
        "pe_current",
        "US",
        3316,
        49.82,
        19.50,
        None,
        12.38,
        33.44,
        0.01,
        11270.0,
        "ch. 18, table 18.1, p. 654",
    ),
    (
        "pe_trailing",
        "US",
        3374,
        38.19,
        17.79,
        None,
        11.99,
        28.02,
        0.0,
        6680.7,
        "ch. 18, table 18.1, p. 654",
    ),
    (
        "pe_forward",
        "US",
        2310,
        21.40,
        16.16,
        None,
        12.44,
        22.13,
        1.82,
        717.0,
        "ch. 18, table 18.1, p. 654",
    ),
    (
        "peg",
        "US",
        1914,
        6.82,
        2.13,
        73.21,
        None,
        None,
        None,
        None,
        "ch. 18, table 18.3, p. 678 (Value Line)",
    ),
    (
        "peg",
        "US technology",
        116,
        4.68,
        2.06,
        12.8,
        None,
        None,
        None,
        None,
        "ch. 18, table 18.3, p. 678 (Value Line)",
    ),
    (
        "ev_to_ebitda",
        "Australia, New Zealand and Canada",
        None,
        26.94,
        10.17,
        None,
        6.07,
        18.45,
        None,
        None,
        "ch. 18, figure 18.14, p. 695",
    ),
    (
        "ev_to_ebitda",
        "Developed Europe",
        None,
        37.25,
        10.28,
        None,
        6.08,
        19.26,
        None,
        None,
        "ch. 18, figure 18.14, p. 695",
    ),
    (
        "ev_to_ebitda",
        "Emerging markets",
        None,
        40.59,
        10.04,
        None,
        6.12,
        18.54,
        None,
        None,
        "ch. 18, figure 18.14, p. 695",
    ),
    (
        "ev_to_ebitda",
        "Japan",
        None,
        26.54,
        9.93,
        None,
        6.02,
        19.04,
        None,
        None,
        "ch. 18, figure 18.14, p. 695",
    ),
    (
        "ev_to_ebitda",
        "US",
        None,
        54.80,
        10.04,
        None,
        6.22,
        19.29,
        None,
        None,
        "ch. 18, figure 18.14, p. 695",
    ),
    ("pbv", "US", None, 4.59, 1.79, None, None, None, None, None, "ch. 19, p. 710"),
    (
        "ev_to_invested_capital",
        "US",
        None,
        None,
        1.68,
        None,
        None,
        None,
        None,
        None,
        "ch. 19, p. 737",
    ),
    (
        "value_to_book_capital",
        "US",
        None,
        None,
        1.53,
        None,
        None,
        None,
        None,
        None,
        "ch. 19, p. 737",
    ),
    (
        "ps",
        "US",
        4766,
        36.36,
        1.30,
        None,
        0.55,
        3.10,
        None,
        None,
        "ch. 20, table 20.1, p. 754",
    ),
    (
        "ev_to_sales",
        "US",
        4766,
        34.45,
        1.48,
        None,
        0.32,
        3.29,
        None,
        None,
        "ch. 20, table 20.1, p. 754",
    ),
)

_STATISTICS_COLUMNS = (
    "multiple",
    "market",
    "n_firms",
    "mean",
    "median",
    "standard_deviation",
    "percentile_25",
    "percentile_75",
    "minimum",
    "maximum",
    "source",
)

_BOOK = "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012)"


def market_multiple_statistics() -> pd.DataFrame:
    """Distributions of multiples across firms printed in the book, January 2011.

    The reference points the book gives for judging whether a multiple is
    high or low: for US firms, the current, trailing and forward PE, the
    PEG (market and technology firms), the PBV, EV/invested capital, value
    to book capital, PS and EV/sales; for five regions, EV/EBITDA. Means
    far above medians show how skewed the distributions are.

    Returns
    -------
    pandas.DataFrame
        One row per multiple and market with columns ``multiple``,
        ``market``, ``n_firms``, ``mean``, ``median``,
        ``standard_deviation``, ``percentile_25``, ``percentile_75``,
        ``minimum``, ``maximum`` (``nan`` where the book prints no value)
        and ``source`` (chapter, table and page of the Russian edition).
        ``attrs["source"]`` and ``attrs["as_of"]`` document the origin. A
        new copy is returned on every call.

    See Also
    --------
    describe_multiples : The same statistics for your own sample.

    Notes
    -----
    The PE table comes from a sample of 5,928 firms, of which 3,316 (current
    PE) to 2,310 (forward PE) have a meaningful value. The book says the
    PE values were capped at 200 and the PEG values at 10, which its own
    maxima and standard deviations contradict. These are January 2011 data:
    use them to understand the method, not as current benchmarks.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18-20, "Description" sections.

    Examples
    --------
    >>> from investval.multiples import market_multiple_statistics
    >>> table = market_multiple_statistics()
    >>> table.set_index(["multiple", "market"]).loc[("ps", "US"), ["mean", "median"]]
    mean      36.36
    median     1.30
    Name: (ps, US), dtype: float64
    """
    frame = pd.DataFrame(list(_MARKET_STATISTICS), columns=list(_STATISTICS_COLUMNS))
    numeric = [
        c for c in _STATISTICS_COLUMNS if c not in ("multiple", "market", "source")
    ]
    frame[numeric] = frame[numeric].astype(np.float64)
    frame.attrs["source"] = (
        f"{_BOOK}, ch. 18-20 (pages of the Russian edition, Альпина Паблишер, 2025); "
        "underlying data: Value Line, Capital IQ, Damodaran Online"
    )
    frame.attrs["as_of"] = "January 2011"
    return frame


# Ch. 18, p. 672 of the Russian edition: the change in the PE of US firms
# for one extra percentage point of expected growth (the growth
# coefficient of the January market regression divided by 100) and the
# implied equity risk premium of the same month (ch. 7), in percent.
_PRICE_OF_GROWTH = (
    (2011, 0.836, 5.20),
    (2010, 0.550, 4.36),
    (2009, 0.780, 6.43),
    (2008, 1.427, 4.37),
    (2007, 1.178, 4.16),
    (2006, 1.131, 4.07),
    (2005, 0.914, 3.65),
    (2004, 0.812, 3.69),
    (2003, 2.621, 4.10),
    (2002, 1.003, 3.62),
    (2001, 1.457, 2.75),
    (2000, 2.105, 2.05),
)


def price_of_growth_us() -> pd.DataFrame:
    """What the US market paid for growth, January 2000 to January 2011.

    The coefficient on expected growth in the January market regression of
    PE ratios measures how much the market pays for growth; the book sets it
    next to the implied equity risk premium, the price of risk (ch. 18,
    "Updated market regressions"). At the peak of the dot-com boom in
    January 2000 the market paid the most for growth and the least for
    risk; by January 2002 the price of growth had fallen by more than half
    and the premium had risen by almost 80 %.

    Returns
    -------
    pandas.DataFrame
        Indexed by year (January of each year), with columns
        ``pe_per_point_of_growth`` (change in PE for one extra percentage
        point of expected growth) and ``implied_equity_risk_premium`` (a
        decimal). ``attrs["source"]`` and ``attrs["as_of"]`` document the
        origin. A new copy is returned on every call.

    See Also
    --------
    investval.multiples.published_regression : The January 2011 regression
        (``"pe_us_2011"``), whose growth coefficient 83.56 is the 0.836 of
        2011.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "PE ratios: cross-sectional regressions".

    Examples
    --------
    >>> from investval.multiples import price_of_growth_us
    >>> table = price_of_growth_us()
    >>> table.loc[[2000, 2002, 2011]]
          pe_per_point_of_growth  implied_equity_risk_premium
    year
    2000                   2.105                       0.0205
    2002                   1.003                       0.0362
    2011                   0.836                       0.0520
    """
    frame = pd.DataFrame(
        list(_PRICE_OF_GROWTH),
        columns=["year", "pe_per_point_of_growth", "implied_equity_risk_premium"],
    ).set_index("year")
    frame["implied_equity_risk_premium"] = frame["implied_equity_risk_premium"] / 100.0
    frame.attrs["source"] = (
        f"{_BOOK}, ch. 18, p. 672 of the Russian edition (Альпина Паблишер, 2025)"
    )
    frame.attrs["as_of"] = "January 2000 - January 2011"
    return frame
