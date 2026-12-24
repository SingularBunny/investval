r"""Ratio studies: how well estimated values match sale prices (IAAO).

*An addition to the book.* Damodaran's *Investment Valuation* values one
asset at a time; it does not ask how good a valuation procedure is across
many assets. Mass appraisal does, and its yardstick is the ratio study of
the International Association of Assessing Officers (IAAO), *Standard on
Ratio Studies* [1]_ [2]_: estimate the value of objects that later sold,
divide each estimate by the sale price and study the ratios. This module
implements the standard's measures for any estimator of value - an
assessor's roll, an automated valuation model, a comparable-sales
estimate such as :func:`investval.real_estate.comparable_property_value`.

* **Level** - the median ratio; 1.00 is the target, 0.90-1.10 acceptable.
* **Uniformity** - the coefficient of dispersion (COD), the average
  absolute deviation of the ratios from their median, in percent of the
  median. The acceptable range depends on the property class
  (:data:`COD_RANGES`).
* **Vertical equity** - whether cheap and expensive objects are estimated at
  the same level: the price-related differential (PRD, mean ratio over the
  value-weighted mean ratio, acceptable 0.98-1.03) and the coefficient of
  price-related bias (PRB, the percentage change of the ratio when value
  doubles, acceptable within :math:`\pm 0.05`) [3]_.
* **Shares within tolerance** - the share of estimates within
  :math:`\pm 10\%` and :math:`\pm 20\%` of the price, the dispersion
  figures the European standards for automated valuation models quote
  most often [4]_ (they answer an owner's question - how likely is it
  that the estimate of *my* object is close - which COD and PRB, being
  about the whole sample, do not).

Vertical equity has a trap the standard describes in section 8.2: the sale
price is itself a noisy measure of value, and the same noise sits in the
denominator of the ratio. Regressing the ratio on the price makes even a
perfect estimate look regressive; regressing it on the estimate makes it
look progressive. The PRB's value proxy (half the price, half the estimate
rescaled to the median level) offsets the two biases only partly, so when
the estimate is noisy PRD and PRB can point in opposite directions.
:func:`vertical_bias` makes the check explicit: it compares the slopes on
the price and on the estimate and, given an independent value measure (an
earlier listing price of the same object, a cadastral value), measures the
slope on that measure instead.

Functions
---------
ratio_study
    Level, uniformity, vertical equity, shares within tolerance and IAAO verdicts.
price_related_bias
    The PRB with a confidence interval, on the IAAO proxy, the price, the
    estimate or an independent value measure; optionally a cluster
    bootstrap.
vertical_bias
    Slopes on every proxy side by side and the direction of the bias, or
    "undetermined" when the proxies disagree.
median_confidence_interval
    The distribution-free interval for the median ratio of Appendix D.
level_verdict, cod_verdict, prd_verdict, prb_verdict, bias_direction
    Verdicts against the published thresholds, which are parameters.

The defaults follow the 2013 edition [1]_, whose PRB rule has two
thresholds (acceptable within :math:`\pm 0.05`; unacceptable when the 95 %
confidence interval lies entirely outside :math:`\pm 0.10`). The edition of
September 2026 [2]_ keeps the :math:`\pm 0.05` band only, prefers 90 %
two-tailed intervals and adds the Vertical Equity Indicator, which this
module does not implement; pass ``confidence=0.90`` and
``prb_unacceptable=0.05`` to follow it.

References
----------
.. [1] International Association of Assessing Officers, *Standard on Ratio
   Studies* (approved April 2013), sections 9 and Appendix D.
.. [2] International Association of Assessing Officers, *Standard on Ratio
   Studies* (approved September 2026), sections 7, 8, 11 and Appendix D,
   https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf
.. [3] R. J. Gloudemans, "The Coefficient of Price-Related Bias: A Measure
   of Vertical Equity", *Fair & Equitable* 9(8), 2011, pp. 3-8.
.. [4] European AVM Alliance, *European Standards for Statistical Valuation
   Methods*, 3rd ed. (effective 1 March 2022), section 5.2, "Accuracy",
   formula 2,
   https://www.europeanavmalliance.org/files/eaa/Downloads/EAA_Standards_3rd_Edition.pdf
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import stats

from ._results import Result
from ._typing import FloatLike, RandomStateLike
from ._validation import (
    apply_elementwise,
    check_option,
    check_random_state,
    domain_check,
    prepare,
)

__all__ = [
    "COD_RANGES",
    "LEVEL_RANGE",
    "MIN_SAMPLE",
    "PRB_ACCEPTABLE",
    "PRB_UNACCEPTABLE",
    "PRD_RANGE",
    "PriceRelatedBiasResult",
    "RatioStudyResult",
    "VerticalBiasResult",
    "bias_direction",
    "cod_verdict",
    "level_verdict",
    "median_confidence_interval",
    "prb_verdict",
    "prd_verdict",
    "price_related_bias",
    "ratio_study",
    "vertical_bias",
]

# ---------------------------------------------------------------------------
# Published thresholds. Each is a default of a parameter, never a literal in a
# formula; the comment names the edition and section it comes from.
# ---------------------------------------------------------------------------

#: Acceptable level of the median ratio: 0.90 to 1.10 for any class of
#: property (2013 edition, Table 1-3; 2026 edition, section 11.1).
LEVEL_RANGE: tuple[float, float] = (0.90, 1.10)

#: Acceptable PRD: 0.98 to 1.03 (2013 edition, Table 1-3; 2026 edition,
#: section 11.2.6, which announces that the PRD will be retired).
PRD_RANGE: tuple[float, float] = (0.98, 1.03)

#: PRB within which vertical equity is good: +-0.05 (both editions).
PRB_ACCEPTABLE: float = 0.05

#: PRB whose confidence interval lies entirely beyond it shows unacceptable
#: vertical inequity: +-0.10 (2013 edition, section 9.2.7). The 2026 edition
#: has no such second threshold.
PRB_UNACCEPTABLE: float = 0.10

#: Smallest sample the measures are computed on. Not a minimum the standard
#: prescribes: it is the size at which Appendix D of both editions switches
#: from small-sample (binomial) to large-sample confidence intervals for the
#: median, below which the statistics rest on a handful of sales.
MIN_SAMPLE: int = 30

#: Acceptable COD ranges by property class, in percent: Table 11.1 of the
#: 2026 edition (sales-based studies; studies against independent
#: appraisals typically give lower CODs). The lower end is a diagnostic
#: warning: a COD below it suggests sales chasing or an unrepresentative
#: sample. Classes absent from the table have no standard range.
COD_RANGES: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "residential": (5.0, 15.0),
        "residential, newer or homogeneous": (4.0, 10.0),
        "residential, rural or seasonal": (10.0, 20.0),
        "multi-unit apartments": (7.0, 20.0),
        "multi-unit apartments, rural": (10.0, 25.0),
        "commercial": (10.0, 25.0),
        "commercial condominiums": (5.0, 15.0),
        "commercial, less active market": (10.0, 30.0),
        "vacant land": (10.0, 20.0),
        "vacant land, less active market": (10.0, 25.0),
        "vacant land, rural": (10.0, 30.0),
        "agricultural land": (10.0, 25.0),
    }
)

_DEFAULT_TOLERANCES = (0.10, 0.20)
_PROXIES = ("iaao", "price", "estimate", "value")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class RatioStudyResult(Result):
    r"""Measures of a ratio study and the IAAO verdicts.

    Attributes
    ----------
    n_observations : int
        Pairs the measures are computed on.
    n_excluded : int
        Pairs dropped because the estimate or the price is missing, zero or
        negative.
    confidence : float
        Confidence level of the intervals.
    mean_ratio : float
        Arithmetic mean of the ratios estimate / price.
    median_ratio : float
        Median ratio, the level of the estimates.
    median_ratio_lower, median_ratio_upper : float
        Confidence interval of the median ratio
        (:func:`median_confidence_interval`).
    weighted_mean_ratio : float
        Sum of estimates over sum of prices.
    cod : float
        Coefficient of dispersion, in percent of the median ratio.
    prd : float
        Price-related differential, ``mean_ratio / weighted_mean_ratio``;
        above 1 cheap objects are estimated relatively higher (regressivity).
    prb : float
        Coefficient of price-related bias: the relative change of the ratio
        when value doubles; negative is regressive, positive progressive.
    prb_standard_error : float
        Standard error of ``prb``.
    prb_lower, prb_upper : float
        Confidence interval of ``prb`` (Student's t with n - 2 degrees of
        freedom).
    share_within : pandas.Series
        Share of estimates within each tolerance of the price,
        :math:`|ratio - 1| \le tol`, indexed by the tolerance.
    level_verdict : str or None
        ``"acceptable"``, ``"watch"`` or ``"unacceptable"``
        (:func:`level_verdict`).
    cod_verdict : str or None
        :func:`cod_verdict` against ``cod_range``; ``None`` without a range.
    prd_verdict : str or None
        :func:`prd_verdict`.
    prb_verdict : str or None
        :func:`prb_verdict` with the confidence interval of ``prb``.
    bias_direction : str or None
        ``"none"``, ``"regressive"``, ``"progressive"`` or
        ``"undetermined"`` (:func:`bias_direction`).
    """

    n_observations: int
    n_excluded: int
    confidence: float
    mean_ratio: float
    median_ratio: float
    median_ratio_lower: float
    median_ratio_upper: float
    weighted_mean_ratio: float
    cod: float
    prd: float
    prb: float
    prb_standard_error: float
    prb_lower: float
    prb_upper: float
    share_within: pd.Series
    level_verdict: str | None
    cod_verdict: str | None
    prd_verdict: str | None
    prb_verdict: str | None
    bias_direction: str | None


@dataclass(frozen=True, repr=False)
class PriceRelatedBiasResult(Result):
    r"""Coefficient of price-related bias and its confidence interval.

    Attributes
    ----------
    prb : float
        Slope of :math:`(r - \tilde r) / \tilde r` on :math:`\log_2` of
        the value proxy.
    standard_error : float
        Standard error of the slope: from the regression (``method="ols"``)
        or the standard deviation of the bootstrap slopes.
    lower, upper : float
        Confidence interval of the slope.
    n_observations : int
        Pairs used.
    confidence : float
        Confidence level of the interval.
    proxy : str
        Value proxy on the horizontal axis: ``"iaao"``, ``"price"``,
        ``"estimate"`` or ``"value"`` (an independent measure).
    method : str
        ``"ols"`` or ``"cluster bootstrap"``.
    """

    prb: float
    standard_error: float
    lower: float
    upper: float
    n_observations: int
    confidence: float
    proxy: str
    method: str


@dataclass(frozen=True, repr=False)
class VerticalBiasResult(Result):
    """Slopes of the ratio on several value proxies and the bias direction.

    Attributes
    ----------
    slopes : pandas.DataFrame
        One row per proxy (``"price"``, ``"estimate"``, ``"iaao"`` and, with
        an independent measure, ``"value"``); columns ``prb``,
        ``standard_error``, ``lower``, ``upper``, ``n_observations``.
    log_correlation : float
        Correlation of the logarithms of the estimate and the price. The
        lower it is, the more the slopes on price and on estimate are pulled
        apart by regression to the mean.
    measures_disagree : bool
        True when the slope on the price and the slope on the estimate have
        opposite signs: the sign is drawn by the noise of whichever side is
        on the horizontal axis, not by a bias.
    direction : str
        ``"regressive"``, ``"progressive"`` or ``"undetermined"``. With an
        independent measure, the side its slope's interval lies on; without
        one, the common side of the slopes on price and on estimate when
        both intervals exclude zero.
    n_observations : int
        Pairs used (the same for every proxy).
    confidence : float
        Confidence level of the intervals.
    """

    slopes: pd.DataFrame
    log_correlation: float
    measures_disagree: bool
    direction: str
    n_observations: int
    confidence: float


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _check_confidence(confidence: Any) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, numbers.Real):
        raise TypeError(f"confidence must be a number; got {confidence!r}")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError(
            f"confidence must lie strictly between 0 and 1; got {confidence}"
        )
    return float(confidence)


def _check_min_sample(min_sample: Any) -> int:
    if isinstance(min_sample, bool) or not isinstance(min_sample, numbers.Integral):
        raise TypeError(f"min_sample must be an integer; got {min_sample!r}")
    if min_sample < 3:
        raise ValueError(f"min_sample must be at least 3; got {min_sample}")
    return int(min_sample)


def _check_range(bounds: Any, name: str) -> tuple[float, float]:
    try:
        low, high = (float(b) for b in bounds)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a pair of numbers (low, high)") from exc
    if not low < high:
        raise ValueError(f"{name} must be (low, high) with low < high; got {bounds!r}")
    return low, high


def _as_vector(x: Any, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {arr.shape}")
    return arr


def _clean_pairs(
    estimate: Any, price: Any, value: Any = None, groups: Any = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    """Pair the inputs, drop unusable pairs and return the count dropped."""
    est, sp, val = prepare(estimate, price, value, names=("estimate", "price", "value"))
    reference = est if isinstance(est, pd.Series) else None
    a = _as_vector(est, "estimate")
    s = _as_vector(sp, "price")
    if a.shape != s.shape:
        raise ValueError(
            "estimate and price must have the same number of observations; got "
            f"{a.size} and {s.size}"
        )
    keep = np.isfinite(a) & np.isfinite(s) & (a > 0) & (s > 0)
    v = None
    if val is not None:
        v = _as_vector(val, "value")
        if v.shape != a.shape:
            raise ValueError(
                f"value must have one entry per observation; got {v.size} for {a.size}"
            )
        keep &= np.isfinite(v) & (v > 0)
    g = None
    if groups is not None:
        if isinstance(groups, pd.Series) and reference is not None:
            groups = groups.reindex(reference.index)
        g = np.asarray(groups, dtype=object)
        if g.ndim != 1 or g.shape != a.shape:
            raise ValueError(
                f"groups must have one label per observation; got shape {g.shape} "
                f"for {a.size} observations"
            )
        keep &= ~pd.isna(g)
    n_excluded = int(a.size - keep.sum())
    return (
        a[keep],
        s[keep],
        None if v is None else v[keep],
        None if g is None else g[keep],
        n_excluded,
    )


def _has_spread(x: np.ndarray) -> bool:
    # Comparing the variance with zero is not enough: identical values give a
    # sum of squares of order 1e-30 after rounding, and a slope in billions.
    return bool(x.size > 2 and np.std(x) > 1e-9 * max(1.0, abs(float(np.mean(x)))))


def _ols_slope(
    x: np.ndarray, y: np.ndarray, confidence: float
) -> tuple[float, float, float, float]:
    """Slope, standard error and t-interval of a regression with intercept."""
    n = x.size
    xc = x - x.mean()
    sxx = float(xc @ xc)
    slope = float(xc @ (y - y.mean())) / sxx
    resid = y - y.mean() - slope * xc
    se = math.sqrt(float(resid @ resid) / (n - 2) / sxx)
    half = float(stats.t.ppf(0.5 + confidence / 2.0, n - 2)) * se
    return slope, se, slope - half, slope + half


def _slope_only(x: np.ndarray, y: np.ndarray) -> float:
    if not _has_spread(x):
        return float("nan")
    xc = x - x.mean()
    return float(xc @ (y - y.mean())) / float(xc @ xc)


def _bootstrap_slope(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    confidence: float,
    n_resamples: int,
    random_state: RandomStateLike,
) -> tuple[float, float, float]:
    """Standard error and percentile interval from resampling whole groups."""
    rng = check_random_state(random_state)
    _, codes = np.unique(groups.astype(str), return_inverse=True)
    members = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    n_groups = len(members)
    slopes = np.empty(n_resamples)
    for b in range(n_resamples):
        pick = rng.integers(0, n_groups, n_groups)
        ix = np.concatenate([members[k] for k in pick])
        slopes[b] = _slope_only(x[ix], y[ix])
    tail = 100.0 * (1.0 - confidence) / 2.0
    lower, upper = np.nanpercentile(slopes, [tail, 100.0 - tail])
    return float(np.nanstd(slopes, ddof=1)), float(lower), float(upper)


def _proxy_axis(
    proxy: str, a: np.ndarray, s: np.ndarray, v: np.ndarray | None, median: float
) -> np.ndarray:
    if proxy == "iaao":
        return np.log2(0.5 * s + 0.5 * a / median)
    if proxy == "price":
        return np.log2(s)
    if proxy == "estimate":
        return np.log2(a)
    assert v is not None
    return np.log2(v)


def _prb_on_clean(
    a: np.ndarray,
    s: np.ndarray,
    v: np.ndarray | None,
    g: np.ndarray | None,
    proxy: str,
    confidence: float,
    n_resamples: int,
    random_state: RandomStateLike,
) -> tuple[float, float, float, float]:
    r = a / s
    median = float(np.median(r))
    y = (r - median) / median
    x = _proxy_axis(proxy, a, s, v, median)
    if not _has_spread(x):
        nan = float("nan")
        return nan, nan, nan, nan
    slope, se, lower, upper = _ols_slope(x, y, confidence)
    if g is not None:
        se, lower, upper = _bootstrap_slope(
            x, y, g, confidence, n_resamples, random_state
        )
    return slope, se, lower, upper


def _resolve_proxy(proxy: str | None, value: Any) -> str:
    if proxy is None:
        return "iaao" if value is None else "value"
    check_option(proxy, "proxy", _PROXIES)
    if value is not None and proxy != "value":
        raise ValueError(
            f"an independent value measure is its own proxy; got value with proxy={proxy!r}"
        )
    if value is None and proxy == "value":
        raise ValueError("proxy='value' needs the independent measure in value")
    return proxy


def _check_n_resamples(n_resamples: Any) -> int:
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, numbers.Integral):
        raise TypeError(f"n_resamples must be an integer; got {n_resamples!r}")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be at least 100; got {n_resamples}")
    return int(n_resamples)


# ---------------------------------------------------------------------------
# Median confidence interval (Appendix D)
# ---------------------------------------------------------------------------


def _median_interval(ratios: np.ndarray, confidence: float) -> tuple[float, float]:
    r = np.sort(ratios)
    n = r.size
    nan = float("nan")
    if n == 0:
        return nan, nan
    if n > MIN_SAMPLE:
        # Appendix D.2: count j ranks up and down from the median.
        z = float(stats.norm.ppf(0.5 + confidence / 2.0))
        half = z * math.sqrt(n) / 2.0
        if n % 2:
            j = math.ceil(half - 1e-12)
            centre = (n + 1) // 2
            low_rank, high_rank = centre - j, centre + j
        else:
            j = math.ceil(half - 0.5 - 1e-12)
            low_rank, high_rank = n // 2 - j, n // 2 + 1 + j
        low_rank, high_rank = max(low_rank, 1), min(high_rank, n)
        return float(r[low_rank - 1]), float(r[high_rank - 1])
    # Appendix D.4: the coverage of [R_k, R_(n+1-k)] is P(k <= B <= n-k) with
    # B ~ Binomial(n, 1/2); the bound interpolates linearly between the two
    # order statistics whose coverages bracket the confidence level.
    ks = np.arange(1, n // 2 + 1)
    coverage = 1.0 - 2.0 * stats.binom.cdf(ks - 1, n, 0.5)
    reach = np.flatnonzero(coverage >= confidence - 1e-12)
    if reach.size == 0:
        return nan, nan
    k = int(ks[reach[-1]])
    if k + 1 <= n - k - 1:
        gamma_k = coverage[k - 1]
        gamma_next = coverage[k]
        weight = (gamma_k - confidence) / (gamma_k - gamma_next)
    else:
        weight = 0.0
    lower = (1.0 - weight) * r[k - 1] + weight * r[k]
    upper = (1.0 - weight) * r[n - k] + weight * r[n - k - 1]
    return float(lower), float(upper)


def median_confidence_interval(
    ratios: Any, *, confidence: float = 0.95
) -> tuple[float, float]:
    r"""Distribution-free confidence interval for the median ratio.

    The interval of Appendix D of the IAAO standard: order statistics of the
    sorted ratios, so no assumption about their distribution is needed.
    Above 30 observations the ranks are counted from the median with the
    normal approximation to the binomial distribution (D.2); up to 30 the
    exact binomial coverage of each pair of order statistics is computed and
    the bounds interpolated between the two pairs that bracket the
    confidence level (D.4, Tables D.4.1 and D.4.2).

    Parameters
    ----------
    ratios : array_like or pandas.Series
        Ratios estimate / price. Missing values are ignored.
    confidence : float, default 0.95
        Two-sided confidence level. The 2026 edition recommends 0.90.

    Returns
    -------
    tuple of float
        ``(lower, upper)``. Both are ``nan`` when the sample is too small to
        reach the confidence level (five or fewer observations at 0.95).

    Raises
    ------
    ValueError
        If ``ratios`` is not one-dimensional or ``confidence`` lies outside
        (0, 1).

    Notes
    -----
    For :math:`n > 30`, with :math:`z` the normal quantile of the
    confidence level, the bounds are :math:`j = \lceil z\sqrt n/2 \rceil`
    ranks below and above the median rank for odd :math:`n`, and
    :math:`j = \lceil z\sqrt n/2 - 1/2 \rceil` ranks from the nearer of
    the two middle ranks for even :math:`n`.

    References
    ----------
    .. [1] International Association of Assessing Officers, *Standard on
       Ratio Studies* (approved September 2026), Appendix D.2 and D.4,
       https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf

    Examples
    --------
    Seven ratios at 90 %: the lower bound is 0.2286 R1 + 0.7714 R2, as in
    Table D.4.1 of the standard.

    >>> from investval.ratio_study import median_confidence_interval
    >>> lo, hi = median_confidence_interval(
    ...     [0.82, 0.90, 0.95, 1.00, 1.02, 1.10, 1.25], confidence=0.90
    ... )
    >>> round(lo, 4), round(hi, 4)
    (0.8817, 1.1343)
    """
    c = _check_confidence(confidence)
    r = _as_vector(ratios, "ratios")
    return _median_interval(r[np.isfinite(r)], c)


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------


def _missing(x: float) -> bool:
    return math.isnan(x)


def prb_verdict(
    prb: FloatLike,
    lower: FloatLike | None = None,
    upper: FloatLike | None = None,
    *,
    acceptable: float = PRB_ACCEPTABLE,
    unacceptable: float = PRB_UNACCEPTABLE,
) -> Any:
    r"""Verdict on a coefficient of price-related bias.

    A PRB within :math:`\pm` ``acceptable`` is ``"acceptable"``. Beyond it,
    the 2013 edition of the IAAO standard calls the bias unacceptable only
    when the confidence interval lies entirely outside :math:`\pm`
    ``unacceptable``; when the interval reaches back inside, the bias is
    real but not proven unacceptable, ``"watch"``. Without an interval the
    point estimate is compared with the thresholds.

    Parameters
    ----------
    prb : float, array_like or pandas.Series
        Coefficient of price-related bias.
    lower, upper : float, array_like or pandas.Series, optional
        Confidence interval of ``prb``.
    acceptable : float, default 0.05
        Half-width of the acceptable band; both editions of the standard.
    unacceptable : float, default 0.10
        Half-width beyond which the bias is unacceptable (2013 edition,
        section 9.2.7). Set it equal to ``acceptable`` for the 2026 edition,
        which has one band only.

    Returns
    -------
    str, None, ndarray of object or pandas.Series
        ``"acceptable"``, ``"watch"`` or ``"unacceptable"``; ``None`` where
        ``prb`` is missing. Same kind as ``prb``.

    Raises
    ------
    ValueError
        If ``unacceptable`` is smaller than ``acceptable``.

    References
    ----------
    .. [1] International Association of Assessing Officers, *Standard on
       Ratio Studies* (approved April 2013), section 9.2.7.

    Examples
    --------
    The 2013 standard's illustration: PRB -0.115 with interval -0.155 to
    -0.075 shows a bias above 5 %, not proven above 10 %:

    >>> from investval.ratio_study import prb_verdict
    >>> prb_verdict(-0.115, -0.155, -0.075)
    'watch'
    >>> prb_verdict([0.02, 0.08, 0.25]).tolist()
    ['acceptable', 'watch', 'unacceptable']
    """
    if not 0.0 <= acceptable <= unacceptable:
        raise ValueError(
            "prb thresholds must satisfy 0 <= acceptable <= unacceptable; got "
            f"acceptable={acceptable}, unacceptable={unacceptable}"
        )

    def one(b: float, lo: float, hi: float) -> str | None:
        if _missing(b):
            return None
        if abs(b) <= acceptable:
            return "acceptable"
        if not (_missing(lo) or _missing(hi)):
            outside = lo > unacceptable or hi < -unacceptable
            return "unacceptable" if outside else "watch"
        return "watch" if abs(b) <= unacceptable else "unacceptable"

    nan = float("nan")
    lo = nan if lower is None else lower
    hi = nan if upper is None else upper
    return apply_elementwise(cast(Any, one), *prepare(prb, lo, hi), otype=object)


def level_verdict(
    level: FloatLike,
    lower: FloatLike | None = None,
    upper: FloatLike | None = None,
    *,
    level_range: tuple[float, float] = LEVEL_RANGE,
) -> Any:
    """Verdict on the level of the estimates (the median ratio).

    A level inside ``level_range`` is ``"acceptable"``. Outside it, the
    standard asks for proof: with a confidence interval, the level is
    ``"unacceptable"`` only when the whole interval lies outside the range,
    and ``"watch"`` otherwise; without one the point estimate decides.

    Parameters
    ----------
    level : float, array_like or pandas.Series
        Median (or other central) ratio.
    lower, upper : float, array_like or pandas.Series, optional
        Confidence interval of ``level``.
    level_range : tuple of float, default (0.90, 1.10)
        Acceptable range; both editions, for any property class.

    Returns
    -------
    str, None, ndarray of object or pandas.Series
        ``"acceptable"``, ``"watch"`` or ``"unacceptable"``; ``None`` where
        ``level`` is missing.

    Raises
    ------
    ValueError
        If ``level_range`` is not an increasing pair.

    References
    ----------
    .. [1] International Association of Assessing Officers, *Standard on
       Ratio Studies* (approved September 2026), section 11.1.

    Examples
    --------
    >>> from investval.ratio_study import level_verdict
    >>> level_verdict(1.04), level_verdict(1.13, 1.06, 1.21)
    ('acceptable', 'watch')
    """
    low, high = _check_range(level_range, "level_range")

    def one(m: float, lo: float, hi: float) -> str | None:
        if _missing(m):
            return None
        if low <= m <= high:
            return "acceptable"
        if not (_missing(lo) or _missing(hi)):
            return "unacceptable" if hi < low or lo > high else "watch"
        return "unacceptable"

    nan = float("nan")
    lo = nan if lower is None else lower
    hi = nan if upper is None else upper
    return apply_elementwise(cast(Any, one), *prepare(level, lo, hi), otype=object)


def prd_verdict(prd: FloatLike, *, prd_range: tuple[float, float] = PRD_RANGE) -> Any:
    """Verdict on a price-related differential.

    The standard gives no analytic interval for the PRD, so the point
    estimate decides: inside ``prd_range`` it is ``"acceptable"``, outside
    ``"unacceptable"`` (above the range regressive, below progressive).

    Parameters
    ----------
    prd : float, array_like or pandas.Series
        Price-related differential.
    prd_range : tuple of float, default (0.98, 1.03)
        Acceptable range (2013 edition, Table 1-3; 2026 edition, section
        11.2.6).

    Returns
    -------
    str, None, ndarray of object or pandas.Series
        ``"acceptable"`` or ``"unacceptable"``; ``None`` where ``prd`` is
        missing.

    Raises
    ------
    ValueError
        If ``prd_range`` is not an increasing pair.

    Examples
    --------
    >>> from investval.ratio_study import prd_verdict
    >>> prd_verdict(1.01), prd_verdict(1.08)
    ('acceptable', 'unacceptable')
    """
    low, high = _check_range(prd_range, "prd_range")

    def one(d: float) -> str | None:
        if _missing(d):
            return None
        return "acceptable" if low <= d <= high else "unacceptable"

    return apply_elementwise(cast(Any, one), *prepare(prd), otype=object)


def cod_verdict(cod: FloatLike, *, cod_range: tuple[float, float]) -> Any:
    """Verdict on a coefficient of dispersion.

    Inside ``cod_range`` the uniformity is ``"acceptable"``; above it
    ``"unacceptable"``. Below the lower end the estimates are suspiciously
    uniform - the standard's diagnostic warning for sales chasing (estimates
    revised towards the prices of the objects that sold) or an
    unrepresentative sample - and the verdict is ``"watch"``.

    Parameters
    ----------
    cod : float, array_like or pandas.Series
        Coefficient of dispersion, in percent.
    cod_range : tuple of float
        Acceptable range in percent. It depends on the property class and
        has no default; :data:`COD_RANGES` holds Table 11.1 of the 2026
        edition.

    Returns
    -------
    str, None, ndarray of object or pandas.Series
        ``"acceptable"``, ``"watch"`` or ``"unacceptable"``; ``None`` where
        ``cod`` is missing.

    Raises
    ------
    ValueError
        If ``cod_range`` is not an increasing pair.

    References
    ----------
    .. [1] International Association of Assessing Officers, *Standard on
       Ratio Studies* (approved September 2026), sections 11.2.2 and
       11.2.5.

    Examples
    --------
    >>> from investval.ratio_study import COD_RANGES, cod_verdict
    >>> cod_verdict(12.0, cod_range=COD_RANGES["residential"])
    'acceptable'
    """
    low, high = _check_range(cod_range, "cod_range")

    def one(c: float) -> str | None:
        if _missing(c):
            return None
        if c < low:
            return "watch"
        return "acceptable" if c <= high else "unacceptable"

    return apply_elementwise(cast(Any, one), *prepare(cod), otype=object)


def bias_direction(
    prb: float,
    prd: float | None = None,
    *,
    prb_acceptable: float = PRB_ACCEPTABLE,
    prd_range: tuple[float, float] = PRD_RANGE,
) -> str | None:
    """Which side of the value range the estimates favour, if any.

    A PRB within the acceptable band means no bias worth naming
    (``"none"``). Otherwise the sign of the PRB names the side - negative
    is regressive (cheap objects estimated relatively high), positive
    progressive - unless the PRD, outside its range, points the other way.
    Then the two measures disagree, which is what a noisy estimate does
    (see :func:`vertical_bias`), and the direction is ``"undetermined"``:
    the data establish a large dispersion, not a side.

    Parameters
    ----------
    prb : float
        Coefficient of price-related bias.
    prd : float, optional
        Price-related differential of the same sample.
    prb_acceptable : float, default 0.05
        Half-width of the acceptable PRB band.
    prd_range : tuple of float, default (0.98, 1.03)
        Acceptable PRD range; a PRD above it is regressive, below it
        progressive.

    Returns
    -------
    str or None
        ``"none"``, ``"regressive"``, ``"progressive"`` or
        ``"undetermined"``; ``None`` when ``prb`` is missing.

    Raises
    ------
    ValueError
        If ``prd_range`` is not an increasing pair.

    Examples
    --------
    A PRD of 1.08 (regressive) next to a PRB of +0.12 (progressive):

    >>> from investval.ratio_study import bias_direction
    >>> bias_direction(0.12, prd=1.08)
    'undetermined'
    >>> bias_direction(-0.2, prd=1.12)
    'regressive'
    """
    low, high = _check_range(prd_range, "prd_range")
    b = float(prb)
    if math.isnan(b):
        return None
    if abs(b) <= prb_acceptable:
        return "none"
    if prd is not None and not math.isnan(float(prd)):
        d = float(prd)
        if (d > high and b > 0) or (d < low and b < 0):
            return "undetermined"
    return "progressive" if b > 0 else "regressive"


# ---------------------------------------------------------------------------
# Ratio study
# ---------------------------------------------------------------------------


def ratio_study(
    estimate: Any,
    price: Any,
    *,
    confidence: float = 0.95,
    min_sample: int = MIN_SAMPLE,
    tolerances: Sequence[float] = _DEFAULT_TOLERANCES,
    level_range: tuple[float, float] = LEVEL_RANGE,
    cod_range: tuple[float, float] | None = None,
    prd_range: tuple[float, float] = PRD_RANGE,
    prb_acceptable: float = PRB_ACCEPTABLE,
    prb_unacceptable: float = PRB_UNACCEPTABLE,
) -> RatioStudyResult:
    r"""Ratio study of estimated values against sale prices (IAAO).

    *An addition to the book.* Divides each estimate by the price the
    object sold for and measures the level, the uniformity and the vertical
    equity of the ratios as the IAAO *Standard on Ratio Studies* defines
    them, with verdicts against its published thresholds.

    The ratio must be taken to a fact - a sale price - and not to another
    estimate: comparing a valuation with asking prices measures how much two
    guesses agree, not how accurate either is. Pairs with a missing, zero or
    negative estimate or price are dropped and counted (a ratio to zero is
    undefined, and one near zero alone moves the median); nothing is filled
    in.

    Parameters
    ----------
    estimate : array_like or pandas.Series
        Estimated (assessed, appraised, model) values, one per object.
    price : array_like or pandas.Series
        Sale prices of the same objects, in the same currency. Series are
        paired by label; a label missing from one of them is a dropped pair.
    confidence : float, default 0.95
        Two-sided confidence level of the intervals for the median ratio
        and the PRB. The 2026 edition recommends 0.90.
    min_sample : int, default 30
        Fewest usable pairs to compute on (:data:`MIN_SAMPLE`).
    tolerances : sequence of float, default (0.10, 0.20)
        Relative distances from the price for ``share_within``.
    level_range : tuple of float, default (0.90, 1.10)
        Acceptable median ratio.
    cod_range : tuple of float, optional
        Acceptable COD in percent for the property class
        (:data:`COD_RANGES`). Without it there is no COD verdict: the
        standard has no range for a class it does not list, and borrowing
        the range of a similar class would pass an assumption off as a
        standard.
    prd_range : tuple of float, default (0.98, 1.03)
        Acceptable PRD.
    prb_acceptable, prb_unacceptable : float, default 0.05 and 0.10
        PRB thresholds (:func:`prb_verdict`).

    Returns
    -------
    RatioStudyResult
        Counts, ``median_ratio`` with its interval, ``mean_ratio``,
        ``weighted_mean_ratio``, ``cod``, ``prd``, ``prb`` with its
        interval, ``share_within`` and the verdicts.

    Raises
    ------
    ValueError
        If the inputs are not one-dimensional or differ in length, an
        option is out of range, or - under the default ``invalid="raise"``
        policy - fewer than ``min_sample`` pairs are usable or the value
        proxy has no spread (all objects at one value), so that the PRB is
        undefined. Under the ``"nan"`` and ``"warn"`` policies the affected
        measures are ``nan`` and their verdicts ``None``.
    TypeError
        If the inputs are not numeric.

    See Also
    --------
    price_related_bias : The PRB on another proxy or with a cluster bootstrap.
    vertical_bias : Whether a PRB is a bias or regression to the mean.

    Notes
    -----
    With ratios :math:`r_i = A_i / S_i` and their median :math:`\tilde r`:

    .. math::

        COD = \frac{100}{\tilde r}\,\frac{1}{n}\sum_i |r_i - \tilde r|, \qquad
        PRD = \frac{\bar r}{\sum_i A_i / \sum_i S_i}.

    The PRB is the slope of the regression

    .. math::

        \frac{r_i - \tilde r}{\tilde r} = \beta_0 + PRB\,
        \log_2\!\left(\tfrac12 S_i + \tfrac12 A_i / \tilde r\right) + e_i,

    whose value proxy weighs the price and the estimate rescaled to the
    median level equally, so that the measurement error of either biases
    the slope less. ``share_within`` counts :math:`|r_i - 1| \le tol`:
    distance from the price, not from the median.

    References
    ----------
    .. [1] International Association of Assessing Officers, *Standard on
       Ratio Studies* (approved April 2013), section 9, Appendix D.
    .. [2] International Association of Assessing Officers, *Standard on
       Ratio Studies* (approved September 2026), sections 7, 8 and 11,
       https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf
    .. [3] European AVM Alliance, *European Standards for Statistical
       Valuation Methods*, 3rd ed. (2022), section 5.2, formula 2.

    Examples
    --------
    The illustration of the PRB in the 2013 standard (Appendix D, Table
    D-1): 25 sales, for which the standard prints median 0.910, COD 7.5,
    PRD 1.027 and PRB -0.120 with a 95 % interval of -0.172 to -0.067. The
    sample is below the default minimum, which is lowered here to show the
    published figures:

    >>> from investval.ratio_study import ratio_study
    >>> av = [
    ...     116_700,
    ...     130_300,
    ...     130_200,
    ...     145_500,
    ...     134_100,
    ...     153_900,
    ...     143_400,
    ...     156_900,
    ...     169_000,
    ...     149_200,
    ...     160_100,
    ...     191_400,
    ...     177_200,
    ...     205_500,
    ...     206_500,
    ...     243_800,
    ...     211_600,
    ...     242_500,
    ...     258_400,
    ...     265_900,
    ...     305_700,
    ...     291_600,
    ...     312_800,
    ...     352_200,
    ...     354_900,
    ... ]
    >>> sp = [
    ...     114_500,
    ...     121_000,
    ...     133_900,
    ...     139_000,
    ...     145_000,
    ...     156_500,
    ...     161_100,
    ...     169_500,
    ...     175_000,
    ...     181_000,
    ...     188_900,
    ...     205_000,
    ...     216_150,
    ...     219_000,
    ...     235_000,
    ...     249_000,
    ...     258_900,
    ...     263_000,
    ...     305_900,
    ...     312_500,
    ...     336_000,
    ...     360_000,
    ...     399_900,
    ...     418_500,
    ...     459_000,
    ... ]
    >>> res = ratio_study(av, sp, min_sample=20)
    >>> round(res.median_ratio, 3), round(res.cod, 1), round(res.prd, 3)
    (0.91, 7.5, 1.027)
    >>> round(res.prb, 3), round(res.prb_lower, 3), round(res.prb_upper, 3)
    (-0.12, -0.172, -0.067)

    The level and the PRD pass; the PRB is significantly beyond 0.05 but
    not provably beyond 0.10:

    >>> res.level_verdict, res.prd_verdict, res.prb_verdict, res.bias_direction
    ('acceptable', 'acceptable', 'watch', 'regressive')
    >>> res.share_within
    tolerance
    0.1    0.52
    0.2    0.92
    Name: share_within, dtype: float64
    """
    c = _check_confidence(confidence)
    n_min = _check_min_sample(min_sample)
    tol = np.asarray(tolerances, dtype=np.float64).reshape(-1)
    if tol.size == 0 or np.any(~np.isfinite(tol)) or np.any(tol < 0):
        raise ValueError("tolerances must be non-negative numbers")
    _check_range(level_range, "level_range")
    _check_range(prd_range, "prd_range")
    if cod_range is not None:
        _check_range(cod_range, "cod_range")
    prb_verdict(0.0, acceptable=prb_acceptable, unacceptable=prb_unacceptable)

    a, s, _, _, n_excluded = _clean_pairs(estimate, price)
    n = int(a.size)
    nan = float("nan")
    shares = pd.Series(
        np.nan, index=pd.Index(tol, name="tolerance"), name="share_within"
    )

    if (
        domain_check(
            n < n_min,
            f"ratio_study needs at least {n_min} usable pairs of estimate and price; "
            f"got {n}",
        )
        is not None
    ):
        return RatioStudyResult(
            n_observations=n,
            n_excluded=n_excluded,
            confidence=c,
            mean_ratio=nan,
            median_ratio=nan,
            median_ratio_lower=nan,
            median_ratio_upper=nan,
            weighted_mean_ratio=nan,
            cod=nan,
            prd=nan,
            prb=nan,
            prb_standard_error=nan,
            prb_lower=nan,
            prb_upper=nan,
            share_within=shares,
            level_verdict=None,
            cod_verdict=None,
            prd_verdict=None,
            prb_verdict=None,
            bias_direction=None,
        )

    r = a / s
    median = float(np.median(r))
    mean = float(r.mean())
    weighted = float(a.sum() / s.sum())
    cod = float(100.0 * np.mean(np.abs(r - median)) / median)
    prd = mean / weighted
    med_lo, med_hi = _median_interval(r, c)
    shares = pd.Series(
        [float(np.mean(np.abs(r - 1.0) <= t)) for t in tol],
        index=shares.index,
        name="share_within",
    )

    x = np.log2(0.5 * s + 0.5 * a / median)
    if (
        domain_check(
            not _has_spread(x),
            "the value proxy has no spread (all objects at one value); the PRB "
            "is undefined",
        )
        is None
    ):
        prb, prb_se, prb_lo, prb_hi = _ols_slope(x, (r - median) / median, c)
    else:
        prb = prb_se = prb_lo = prb_hi = nan

    return RatioStudyResult(
        n_observations=n,
        n_excluded=n_excluded,
        confidence=c,
        mean_ratio=mean,
        median_ratio=median,
        median_ratio_lower=med_lo,
        median_ratio_upper=med_hi,
        weighted_mean_ratio=weighted,
        cod=cod,
        prd=prd,
        prb=prb,
        prb_standard_error=prb_se,
        prb_lower=prb_lo,
        prb_upper=prb_hi,
        share_within=shares,
        level_verdict=level_verdict(median, med_lo, med_hi, level_range=level_range),
        cod_verdict=None
        if cod_range is None
        else cod_verdict(cod, cod_range=cod_range),
        prd_verdict=prd_verdict(prd, prd_range=prd_range),
        prb_verdict=prb_verdict(
            prb,
            prb_lo,
            prb_hi,
            acceptable=prb_acceptable,
            unacceptable=prb_unacceptable,
        ),
        bias_direction=bias_direction(
            prb, prd, prb_acceptable=prb_acceptable, prd_range=prd_range
        ),
    )


# ---------------------------------------------------------------------------
# PRB on other proxies, and the regression-to-the-mean check
# ---------------------------------------------------------------------------


def price_related_bias(
    estimate: Any,
    price: Any,
    *,
    value: Any = None,
    proxy: str | None = None,
    groups: Any = None,
    confidence: float = 0.95,
    min_sample: int = MIN_SAMPLE,
    n_resamples: int = 2000,
    random_state: RandomStateLike = None,
) -> PriceRelatedBiasResult:
    r"""Coefficient of price-related bias on a chosen value proxy.

    *An addition to the book.* The PRB of :func:`ratio_study` puts the IAAO
    value proxy on the horizontal axis. Because the market value is unknown,
    any proxy carries measurement error, and error in the proxy that is
    correlated with the ratio tilts the slope: the price is in the
    denominator of the ratio and biases the slope towards regressivity, the
    estimate towards progressivity (section 8.2 of the 2026 standard). The
    standard recommends an independent measure instead - a listing price, a
    value from a separate, well-tested model (Appendix A) - whose error is
    unrelated to either side of the ratio. This function computes the slope
    on any of them.

    Objects are often not independent - units of one building share most of
    their value drivers - and then the regression's standard error is too
    small. With ``groups`` the interval comes from a cluster bootstrap that
    resamples whole groups.

    Parameters
    ----------
    estimate : array_like or pandas.Series
        Estimated values.
    price : array_like or pandas.Series
        Sale prices of the same objects.
    value : array_like or pandas.Series, optional
        Independent measure of the value of each object.
    proxy : {"iaao", "price", "estimate", "value"}, optional
        Horizontal axis. Defaults to ``"value"`` when ``value`` is given and
        to the IAAO proxy otherwise.
    groups : array_like or pandas.Series, optional
        Cluster label of each object (a building, a street) for the
        bootstrap.
    confidence : float, default 0.95
        Two-sided confidence level.
    min_sample : int, default 30
        Fewest usable observations (:data:`MIN_SAMPLE`).
    n_resamples : int, default 2000
        Bootstrap resamples, with ``groups``.
    random_state : int, numpy.random.Generator or None, optional
        Seed of the bootstrap.

    Returns
    -------
    PriceRelatedBiasResult
        ``prb``, ``standard_error``, ``lower``, ``upper``, counts and the
        proxy and method used.

    Raises
    ------
    ValueError
        If ``proxy`` is unknown or conflicts with ``value``, the inputs
        differ in length, or - under the default ``invalid="raise"``
        policy - fewer than ``min_sample`` observations are usable or the
        proxy has no spread.
    TypeError
        If the inputs are not numeric.

    See Also
    --------
    ratio_study : All measures of a ratio study.
    vertical_bias : Slopes on every proxy at once.

    Notes
    -----
    The dependent variable is always :math:`(r_i - \tilde r)/\tilde r`
    with the median :math:`\tilde r` of the whole sample; the regressor is
    :math:`\log_2` of the proxy, so the slope is the relative change of the
    ratio when the proxy doubles. The interval is Student's t with
    :math:`n - 2` degrees of freedom, or the percentile interval of the
    bootstrap slopes.

    References
    ----------
    .. [1] International Association of Assessing Officers, *Standard on
       Ratio Studies* (approved September 2026), section 8.2 and Appendix A,
       https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf
    .. [2] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*
       (Chapman & Hall, 1993), ch. 13, percentile intervals.

    Examples
    --------
    An estimate with no vertical bias but a 30 % error on both sides of the
    ratio looks regressive on the price and progressive on the estimate:

    >>> import numpy as np
    >>> from investval.ratio_study import price_related_bias
    >>> rng = np.random.default_rng(0)
    >>> value = np.exp(rng.normal(15.0, 0.5, 500))
    >>> estimate = value * np.exp(rng.normal(0.0, 0.3, 500))
    >>> price = value * np.exp(rng.normal(0.0, 0.3, 500))
    >>> on_price = price_related_bias(estimate, price, proxy="price")
    >>> on_estimate = price_related_bias(estimate, price, proxy="estimate")
    >>> bool(on_price.upper < 0 < on_estimate.lower)
    True
    """
    chosen = _resolve_proxy(proxy, value)
    c = _check_confidence(confidence)
    n_min = _check_min_sample(min_sample)
    n_boot = _check_n_resamples(n_resamples)
    a, s, v, g, _ = _clean_pairs(estimate, price, value, groups)
    n = int(a.size)
    nan = float("nan")
    method = "ols" if g is None else "cluster bootstrap"
    if (
        domain_check(
            n < n_min,
            f"price_related_bias needs at least {n_min} usable pairs; got {n}",
        )
        is not None
    ):
        return PriceRelatedBiasResult(nan, nan, nan, nan, n, c, chosen, method)
    median = float(np.median(a / s))
    x = _proxy_axis(chosen, a, s, v, median)
    if (
        domain_check(
            not _has_spread(x),
            f"the {chosen} proxy has no spread; the PRB is undefined",
        )
        is not None
    ):
        return PriceRelatedBiasResult(nan, nan, nan, nan, n, c, chosen, method)
    slope, se, lower, upper = _prb_on_clean(a, s, v, g, chosen, c, n_boot, random_state)
    return PriceRelatedBiasResult(slope, se, lower, upper, n, c, chosen, method)


def vertical_bias(
    estimate: Any,
    price: Any,
    *,
    value: Any = None,
    groups: Any = None,
    confidence: float = 0.95,
    min_sample: int = MIN_SAMPLE,
    n_resamples: int = 2000,
    random_state: RandomStateLike = None,
) -> VerticalBiasResult:
    r"""Slopes of the ratio on every value proxy: bias or regression to the mean.

    *An addition to the book.* Puts the slopes of the PRB regression on the
    price, on the estimate, on the IAAO proxy and, when given, on an
    independent value measure side by side, all on the same pairs.

    When the estimate is noisy, the slope on the price is negative and the
    slope on the estimate positive even if the estimate has no vertical
    bias at all: each axis carries the noise of one side of the ratio, and
    the regression to the mean draws the slope. The two slopes then
    disagree in sign, PRD and PRB can disagree too, and the data establish a
    wide dispersion, not a direction. A real bias tilts both slopes the same
    way. An independent measure decides: its noise is unrelated to the
    ratio, so the side its interval lies on is the direction of the bias.

    Parameters
    ----------
    estimate : array_like or pandas.Series
        Estimated values.
    price : array_like or pandas.Series
        Sale prices of the same objects.
    value : array_like or pandas.Series, optional
        Independent measure of value (an earlier price of the same object,
        a cadastral or other separately modelled value). Pairs where it is
        missing are dropped from every slope.
    groups : array_like or pandas.Series, optional
        Cluster labels; the intervals then come from a cluster bootstrap
        (:func:`price_related_bias`).
    confidence : float, default 0.95
        Two-sided confidence level.
    min_sample : int, default 30
        Fewest usable observations.
    n_resamples : int, default 2000
        Bootstrap resamples, with ``groups``.
    random_state : int, numpy.random.Generator or None, optional
        Seed of the bootstrap.

    Returns
    -------
    VerticalBiasResult
        ``slopes`` table, ``log_correlation``, ``measures_disagree`` and
        ``direction``.

    Raises
    ------
    ValueError
        If the inputs differ in length, fewer than ``min_sample`` pairs are
        usable or a proxy has no spread (both under the default
        ``invalid="raise"`` policy; otherwise those slopes are ``nan``).

    See Also
    --------
    price_related_bias : One slope with its interval.
    bias_direction : The same question answered from PRD and PRB alone.

    Notes
    -----
    Without an independent measure the direction is the common sign of the
    slopes on the price and on the estimate when both intervals exclude
    zero, and ``"undetermined"`` otherwise. With one, it is the side of
    zero the interval of the slope on ``value`` lies on, and
    ``"undetermined"`` when the interval covers zero. An independent
    measure that is itself built from the same market data as the estimate
    may share its errors; check the correlation of the two residuals
    against the price before trusting it.

    References
    ----------
    .. [1] International Association of Assessing Officers, *Standard on
       Ratio Studies* (approved September 2026), section 8.2,
       https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf
    .. [2] J. M. Clapp, "A New Test for Equitable Real Estate Tax
       Assessment", *Journal of Real Estate Finance and Economics* 3, 1990,
       pp. 233-249.

    Examples
    --------
    >>> import numpy as np
    >>> from investval.ratio_study import vertical_bias
    >>> rng = np.random.default_rng(0)
    >>> value = np.exp(rng.normal(15.0, 0.5, 500))
    >>> estimate = value * np.exp(rng.normal(0.0, 0.3, 500))
    >>> price = value * np.exp(rng.normal(0.0, 0.3, 500))
    >>> res = vertical_bias(estimate, price)
    >>> res.measures_disagree, res.direction
    (True, 'undetermined')
    """
    c = _check_confidence(confidence)
    n_min = _check_min_sample(min_sample)
    n_boot = _check_n_resamples(n_resamples)
    a, s, v, g, _ = _clean_pairs(estimate, price, value, groups)
    n = int(a.size)
    proxies = ["price", "estimate", "iaao"] + ([] if v is None else ["value"])
    rows = []
    enough = (
        domain_check(
            n < n_min, f"vertical_bias needs at least {n_min} usable pairs; got {n}"
        )
        is None
    )
    median = float(np.median(a / s)) if n else float("nan")
    for name in proxies:
        if (
            enough
            and domain_check(
                not _has_spread(_proxy_axis(name, a, s, v, median)),
                f"the {name} proxy has no spread; its slope is undefined",
            )
            is None
        ):
            rows.append(_prb_on_clean(a, s, v, g, name, c, n_boot, random_state))
        else:
            rows.append((float("nan"),) * 4)
    slopes = pd.DataFrame(
        rows,
        index=pd.Index(proxies, name="proxy"),
        columns=["prb", "standard_error", "lower", "upper"],
    )
    slopes["n_observations"] = n
    log_corr = (
        float(np.corrcoef(np.log(a), np.log(s))[0, 1]) if enough else float("nan")
    )
    by_proxy = dict(zip(proxies, rows, strict=True))
    disagree = bool(by_proxy["price"][0] * by_proxy["estimate"][0] < 0)

    def side(proxy: str) -> str | None:
        _, _, lower, upper = by_proxy[proxy]
        if upper < 0:
            return "regressive"
        if lower > 0:
            return "progressive"
        return None

    if v is not None:
        direction = side("value") or "undetermined"
    else:
        a_side, b_side = side("price"), side("estimate")
        direction = (
            a_side if a_side is not None and a_side == b_side else "undetermined"
        )
    return VerticalBiasResult(
        slopes=slopes,
        log_correlation=log_corr,
        measures_disagree=disagree,
        direction=direction,
        n_observations=n,
        confidence=c,
    )
