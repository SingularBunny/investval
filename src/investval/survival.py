r"""Time on the market and the cost of vacancy: survival analysis.

*An addition to the book.* *Investment Valuation* treats vacancy in the cash
flows of real estate as an assumed rate. Whether a vacant unit lets in a
month or in a year - and whether cutting the rent shortens that - is a
question about durations, and durations have their own statistics:
survival analysis, the toolkit medicine built for times to death or relapse
and property economics borrowed for marketing time, the time a property
stays on the market before it sells or lets [7]_.

The naive answer, the average age of the listings that were removed, is
wrong in a predictable direction. Listings still on the market are left
out, and they are the longest-lived ones: the sample is *censored on the
right*, and its mean is optimistic. Listings found already on the market
when observation began enter late: the sample is *truncated on the left*,
and counting their life from the first sighting calls a year-old listing a
new one. Both are handled by the methods below.

Functions and classes
---------------------
kaplan_meier
    Kaplan-Meier survival curve [1]_ with right censoring and left
    truncation (delayed entry) [3]_, Greenwood standard errors, pointwise
    confidence bands and the median time with the Brookmeyer-Crowley
    confidence interval [4]_.
restricted_mean_survival_time
    Expected time on the market within a horizon: the area under the curve
    [8]_, with its standard error [3]_.
CoxProportionalHazards
    Cox proportional-hazards regression [2]_ as a scikit-learn estimator:
    which features speed up removal, at equal other features. Newton's
    method on the partial likelihood with Efron's [5]_ or Breslow's [6]_
    handling of ties, delayed entry, and the Grambsch-Therneau test of
    proportionality [9]_.
rent_cut_breakeven, rent_cut_net_gain
    Does a rent cut pay back: the months of vacancy it must save, and the
    money it gains for a given saving.
listing_durations
    Turns repeated observations of listings (seen, missed, not looked at)
    into durations, events and entry times for the functions above.

The event is the *removal of a listing*, not the letting or sale of the
object: a listing may be withdrawn unlet, or relisted under a new number.
Every conclusion inherits that gap.

References
----------
.. [1] E. L. Kaplan and P. Meier, "Nonparametric Estimation from Incomplete
   Observations", *JASA* 53(282), 1958, pp. 457-481,
   https://doi.org/10.1080/01621459.1958.10501452
.. [2] D. R. Cox, "Regression Models and Life-Tables", *Journal of the
   Royal Statistical Society B* 34(2), 1972, pp. 187-220,
   https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
.. [3] J. P. Klein and M. L. Moeschberger, *Survival Analysis: Techniques
   for Censored and Truncated Data*, 2nd ed. (Springer, 2003), ch. 4
   (Greenwood's formula, section 4.2; restricted mean, section 4.5; left
   truncation, section 4.6), https://doi.org/10.1007/b97377
.. [4] R. Brookmeyer and J. Crowley, "A Confidence Interval for the Median
   Survival Time", *Biometrics* 38(1), 1982, pp. 29-41,
   https://doi.org/10.2307/2530286
.. [5] B. Efron, "The Efficiency of Cox's Likelihood Function for Censored
   Data", *JASA* 72(359), 1977, pp. 557-565,
   https://doi.org/10.1080/01621459.1977.10480613
.. [6] N. Breslow, "Covariance Analysis of Censored Survival Data",
   *Biometrics* 30(1), 1974, pp. 89-99, https://doi.org/10.2307/2529620
.. [7] D. Haurin, "The Duration of Marketing Time of Residential Housing",
   *AREUEA Journal* (now *Real Estate Economics*) 16(4), 1988,
   pp. 396-410, https://doi.org/10.1111/1540-6229.00463
.. [8] P. Royston and M. K. B. Parmar, "Restricted mean survival time: an
   alternative to the hazard ratio for the design and analysis of
   randomized trials with a time-to-event outcome", *BMC Medical Research
   Methodology* 13, 2013, 152, https://doi.org/10.1186/1471-2288-13-152
.. [9] P. M. Grambsch and T. M. Therneau, "Proportional hazards tests and
   diagnostics based on weighted residuals", *Biometrika* 81(3), 1994,
   pp. 515-526, https://doi.org/10.1093/biomet/81.3.515
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ._results import Result
from ._typing import FloatLike
from ._validation import (
    apply_mask,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
    wrap_like,
)
from .base import BaseEstimator, check_is_fitted
from .exceptions import ConvergenceError

__all__ = [
    "MISSED_OBSERVATIONS",
    "CoxProportionalHazards",
    "KaplanMeierResult",
    "ListingDurationsResult",
    "RestrictedMeanResult",
    "kaplan_meier",
    "listing_durations",
    "rent_cut_breakeven",
    "rent_cut_net_gain",
    "restricted_mean_survival_time",
]

#: Consecutive missed observations after which a listing counts as removed.
#: A convention, not a measurement: a single miss is too often a failed
#: request or a page the crawl did not reach, and a long wait delays every
#: event. Three is a compromise for a daily crawl; measure the share of
#: removals that reappear (:attr:`ListingDurationsResult.n_false_removals`)
#: on your own feed and change it.
MISSED_OBSERVATIONS: int = 3

_CONF_TYPES = ("log-log", "log", "plain")
_EVENT_TIMES = ("midpoint", "last_seen", "first_missed", "detected")
_TIES = ("efron", "breslow")
_PH_TRANSFORMS = ("rank", "identity", "log", "km")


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


def _as_vector(x: Any, name: str, size: int | None = None) -> np.ndarray:
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric") from exc
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {arr.shape}")
    if size is not None and arr.size != size:
        raise ValueError(
            f"{name} must have one entry per observation; got {arr.size} for {size}"
        )
    return arr


def _clean_survival(
    durations: np.ndarray, events: np.ndarray | None, entry: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Validate durations, events and entry; return the rows kept.

    Returns ``(keep, durations, events, entry, n_excluded)`` where the arrays
    are already restricted to ``keep``. ``entry`` is ``-inf`` without
    truncation, so that an observation is at risk at ``t`` exactly when
    ``entry < t <= duration``.
    """
    n = durations.size
    e = np.ones(n) if events is None else events
    finite_e = e[np.isfinite(e)]
    if not np.isin(finite_e, (0.0, 1.0)).all():
        raise ValueError("events must be 0 or 1 (or booleans): 1 marks an event")
    truncated = entry is not None
    en = np.full(n, -np.inf) if entry is None else entry
    missing = ~np.isfinite(durations) | np.isnan(e)
    if truncated:
        missing |= ~np.isfinite(en)
    ok = ~missing
    with np.errstate(invalid="ignore"):
        masks = [
            domain_check(ok & (durations < 0), "durations must not be negative"),
        ]
        if truncated:
            masks.append(domain_check(ok & (en < 0), "entry must not be negative"))
            masks.append(
                domain_check(
                    ok & (en > durations),
                    "entry must not exceed the duration: an observation cannot "
                    "leave before it enters",
                )
            )
    flagged = combine_masks(*masks)
    keep = ok.copy()
    if flagged is not None:
        keep &= ~np.asarray(flagged, dtype=bool)
    if truncated:
        # No time under observation: first seen on the day it left. Such a
        # row is in no risk set, so it cannot carry an event either.
        keep &= ~(en >= durations)
    return keep, durations[keep], e[keep], en[keep], int(n - keep.sum())


def _survival_arrays(
    durations: Any, events: Any, entry: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    d, e, en = prepare(durations, events, entry, names=("durations", "events", "entry"))
    d_arr = _as_vector(d, "durations")
    e_arr = None if e is None else _as_vector(e, "events", d_arr.size)
    en_arr = None if en is None else _as_vector(en, "entry", d_arr.size)
    _, d_arr, e_arr2, en_arr2, n_excluded = _clean_survival(d_arr, e_arr, en_arr)
    return d_arr, e_arr2, en_arr2, n_excluded


# ---------------------------------------------------------------------------
# Kaplan-Meier
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class KaplanMeierResult(Result):
    r"""Kaplan-Meier survival curve and the median time.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per distinct event time (index ``time``): ``at_risk``, the
        number under observation just before the time; ``events``;
        ``survival``, the share still on the market just after it;
        ``standard_error`` by Greenwood's formula (``nan`` once the risk
        set is exhausted); ``lower`` and ``upper``, the pointwise
        confidence band.
    median : float
        First event time at which the survival falls to one half or below;
        ``inf`` when the curve does not fall that far within the data.
    median_lower, median_upper : float
        Brookmeyer-Crowley confidence interval of the median: the first
        event times at which the lower and the upper band fall to one
        half. ``inf`` for a bound not reached: the median is at least the
        lower bound, and how much more the data do not say.
    at_risk_at_median : int or None
        Observations at risk at the median time. A median read where a
        handful remain watched is a coincidence more than a measurement;
        ``None`` when the median is not reached.
    n_observations : int
        Observations used.
    n_events : int
        Events among them.
    n_excluded : int
        Observations dropped: missing values, zero time under observation
        (entry equal to the duration), or values outside the domain under a
        non-raising ``invalid`` policy.
    max_time : float
        Largest duration observed; the curve is not identified beyond it
        unless it has reached zero.
    confidence : float
        Confidence level of the band and of the median interval.
    conf_type : str
        Scale of the band: ``"log-log"``, ``"log"`` or ``"plain"``.
    left_truncated : bool
        Whether entry times were given.
    """

    table: pd.DataFrame
    median: float
    median_lower: float
    median_upper: float
    at_risk_at_median: int | None
    n_observations: int
    n_events: int
    n_excluded: int
    max_time: float
    confidence: float
    conf_type: str
    left_truncated: bool

    @property
    def survival_function(self) -> pd.Series:
        """The survival curve as a Series indexed by event time.

        Returns
        -------
        pandas.Series
            The ``survival`` column of :attr:`table`.
        """
        return self.table["survival"]

    def survival_at(self, times: FloatLike) -> FloatLike:
        """Evaluate the step curve at given times.

        The curve is right-continuous: at an event time it already includes
        that event's step. Before the first event it is 1; beyond
        :attr:`max_time` it is ``nan`` unless it has reached zero, because
        no observation was followed that long.

        Parameters
        ----------
        times : float, array_like or pandas object
            Times in the unit of the durations.

        Returns
        -------
        float, ndarray or pandas object
            Survival at each time, of the same kind as ``times``.

        Examples
        --------
        >>> from investval.survival import kaplan_meier
        >>> km = kaplan_meier([2, 4, 4, 9], [1, 1, 0, 1])
        >>> km.survival_at(3.0)
        0.75
        >>> km.survival_at([0.0, 4.0, 9.0])
        array([1. , 0.5, 0. ])
        """
        (t,) = prepare(times, names=("times",))
        arr = np.asarray(t, dtype=np.float64)
        event_times = self.table.index.to_numpy(dtype=np.float64)
        steps = np.concatenate([[1.0], self.table["survival"].to_numpy()])
        values = steps[np.searchsorted(event_times, arr, side="right")]
        beyond = arr > self.max_time
        if steps[-1] > 0.0:
            values = np.where(beyond, np.nan, values)
        values = np.where(np.isnan(arr), np.nan, values)
        return wrap_like(values, t)


def _km_curve(
    durations: np.ndarray, events: np.ndarray, entry: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Event times, risk sets, events, survival and the Greenwood sum."""
    times, counts = np.unique(durations[events == 1], return_counts=True)
    n = durations.size
    d_sorted = np.sort(durations)
    e_sorted = np.sort(entry)
    # At risk at t: entry < t <= duration. Every kept row has entry < duration,
    # so #{entry < t <= d} = #{d >= t} - #{entry >= t}.
    at_risk = (n - np.searchsorted(d_sorted, times, side="left")) - (
        n - np.searchsorted(e_sorted, times, side="left")
    )
    survival = np.cumprod(1.0 - counts / at_risk)
    with np.errstate(divide="ignore"):
        terms = np.where(
            at_risk > counts, counts / (at_risk * (at_risk - counts + 0.0)), np.inf
        )
    greenwood = np.cumsum(terms)
    return times, at_risk, counts, survival, greenwood


def _km_band(
    survival: np.ndarray, greenwood: np.ndarray, z: float, conf_type: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greenwood standard error and the pointwise band on the chosen scale."""
    defined = (survival > 0.0) & np.isfinite(greenwood)
    root = np.sqrt(np.where(defined, greenwood, 0.0))
    se = np.where(defined, survival * root, np.nan)
    s = np.where(defined, survival, 0.5)  # placeholder where undefined
    with np.errstate(divide="ignore", invalid="ignore"):
        if conf_type == "log-log":
            theta = z * root / np.abs(np.log(s))
            lower = s ** np.exp(theta)
            upper = s ** np.exp(-theta)
        elif conf_type == "log":
            lower = s * np.exp(-z * root)
            upper = np.minimum(1.0, s * np.exp(z * root))
        else:
            lower = np.maximum(0.0, s - z * s * root)
            upper = np.minimum(1.0, s + z * s * root)
    # Once the risk set is exhausted the variance is undefined; the honest
    # interval is the whole unit interval.
    lower = np.where(defined, lower, 0.0)
    upper = np.where(defined, upper, 1.0)
    return se, lower, upper


def kaplan_meier(
    durations: Any,
    events: Any = None,
    *,
    entry: Any = None,
    confidence: float = 0.95,
    conf_type: str = "log-log",
) -> KaplanMeierResult:
    r"""Kaplan-Meier survival curve with censoring and delayed entry.

    *An addition to the book.* Estimates the share of objects still on the
    market (listed, vacant, unsold) after each time. Observations whose
    event has not happened yet are *censored*: they leave the risk set
    without a step and are not thrown away. Observations first seen at a
    positive age are *left-truncated*: they join the risk set only after
    their entry age, because about the time before it they say nothing.

    Parameters
    ----------
    durations : array_like or pandas.Series
        Time from the origin (listing, start of vacancy) to the event or to
        the end of observation, in any unit.
    events : array_like or pandas.Series, optional
        1 (or True) where the event happened, 0 where the observation is
        censored. Default: every observation is an event.
    entry : array_like or pandas.Series, optional
        Age at which each observation entered the study (delayed entry).
        Default: all observed from the origin.
    confidence : float, default 0.95
        Confidence level of the band and of the median interval.
    conf_type : {"log-log", "log", "plain"}, default "log-log"
        Scale of the pointwise band. ``"log-log"`` (Kalbfleisch-Prentice)
        keeps the bounds inside [0, 1] at both ends of the curve and is
        the default of lifelines and Stata; ``"log"`` is the default of R's
        ``survfit``; ``"plain"`` is the symmetric Greenwood interval,
        clipped.

    Returns
    -------
    KaplanMeierResult
        The curve table, the median with its interval and the counts.

    Raises
    ------
    ValueError
        If the inputs have different lengths or are not one-dimensional, if
        ``events`` is not binary, if an option is unknown, or (under the
        default ``invalid="raise"`` policy) if a duration or an entry is
        negative or an entry exceeds its duration.

    See Also
    --------
    restricted_mean_survival_time : Expected time within a horizon.
    listing_durations : Durations from repeated listing observations.
    CoxProportionalHazards : What shortens the time, at equal other features.

    Notes
    -----
    With distinct event times :math:`t_j`, :math:`d_j` events at
    :math:`t_j` and :math:`n_j` observations at risk
    (:math:`e_i < t_j \le T_i`, entry :math:`e_i`, duration
    :math:`T_i`),

    .. math::

        \hat S(t) = \prod_{t_j \le t} \Big(1 - \frac{d_j}{n_j}\Big), \qquad
        \widehat{\mathrm{Var}}\,\hat S(t) = \hat S(t)^2
            \sum_{t_j \le t} \frac{d_j}{n_j (n_j - d_j)}

    (Greenwood). The log-log band is
    :math:`\hat S^{\exp(\pm z\sigma/\ln \hat S)}` with
    :math:`\sigma^2` the Greenwood sum. The median is the first
    :math:`t_j` with :math:`\hat S \le 1/2`; its interval collects the
    times whose pointwise band covers one half (Brookmeyer and Crowley
    [3]_), read off the band as its first crossings of one half. Ties
    between an event and a censoring at the same time count the censored
    observation as still at risk.

    References
    ----------
    .. [1] E. L. Kaplan and P. Meier, "Nonparametric Estimation from
       Incomplete Observations", *JASA* 53(282), 1958, pp. 457-481,
       https://doi.org/10.1080/01621459.1958.10501452
    .. [2] J. P. Klein and M. L. Moeschberger, *Survival Analysis*, 2nd ed.
       (Springer, 2003), sections 4.2-4.3 and 4.6,
       https://doi.org/10.1007/b97377
    .. [3] R. Brookmeyer and J. Crowley, "A Confidence Interval for the
       Median Survival Time", *Biometrics* 38(1), 1982, pp. 29-41,
       https://doi.org/10.2307/2530286

    Examples
    --------
    Weeks in remission under 6-mercaptopurine (Freireich et al., 1963),
    the example of Klein and Moeschberger, Table 4.1A:

    >>> from investval.survival import kaplan_meier
    >>> weeks = [
    ...     6,
    ...     6,
    ...     6,
    ...     6,
    ...     7,
    ...     9,
    ...     10,
    ...     10,
    ...     11,
    ...     13,
    ...     16,
    ...     17,
    ...     19,
    ...     20,
    ...     22,
    ...     23,
    ...     25,
    ...     32,
    ...     32,
    ...     34,
    ...     35,
    ... ]
    >>> relapse = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
    >>> km = kaplan_meier(weeks, relapse)
    >>> km.table["survival"].round(3).tolist()
    [0.857, 0.807, 0.753, 0.69, 0.627, 0.538, 0.448]
    >>> km.median, km.median_lower, km.median_upper
    (23.0, 13.0, inf)
    """
    confidence = _check_confidence(confidence)
    check_option(conf_type, "conf_type", _CONF_TYPES)
    d, e, en, n_excluded = _survival_arrays(durations, events, entry)
    times, at_risk, counts, survival, greenwood = _km_curve(d, e, en)
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    se, lower, upper = _km_band(survival, greenwood, z, conf_type)
    table = pd.DataFrame(
        {
            "at_risk": at_risk.astype(np.int64),
            "events": counts.astype(np.int64),
            "survival": survival,
            "standard_error": se,
            "lower": lower,
            "upper": upper,
        },
        index=pd.Index(times, name="time"),
    )

    def first_at_or_below_half(values: np.ndarray) -> float:
        hits = np.flatnonzero(values <= 0.5)
        return float(times[hits[0]]) if hits.size else float("inf")

    median = first_at_or_below_half(survival)
    at_risk_at_median = None
    if np.isfinite(median):
        at_risk_at_median = int(at_risk[np.flatnonzero(times == median)[0]])
    return KaplanMeierResult(
        table=table,
        median=median,
        median_lower=first_at_or_below_half(lower),
        median_upper=first_at_or_below_half(upper),
        at_risk_at_median=at_risk_at_median,
        n_observations=int(d.size),
        n_events=int(counts.sum()),
        n_excluded=n_excluded,
        max_time=float(d.max()) if d.size else float("nan"),
        confidence=confidence,
        conf_type=conf_type,
        left_truncated=entry is not None,
    )


# ---------------------------------------------------------------------------
# Restricted mean
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class RestrictedMeanResult(Result):
    """Restricted mean survival time and its confidence interval.

    Attributes
    ----------
    mean : float
        Area under the survival curve from 0 to ``horizon``: the expected
        time on the market (vacant, unsold) within the horizon.
    standard_error : float
        Standard error of ``mean``.
    lower, upper : float
        Normal confidence interval, clipped to ``[0, horizon]``.
    horizon : float
        Upper limit of the integral, in the unit of the durations.
    confidence : float
        Confidence level of the interval.
    """

    mean: float
    standard_error: float
    lower: float
    upper: float
    horizon: float
    confidence: float


def restricted_mean_survival_time(
    survival: KaplanMeierResult, horizon: float, *, confidence: float | None = None
) -> RestrictedMeanResult:
    r"""Expected time on the market within a horizon (restricted mean).

    *An addition to the book.* A survival curve whose tail is censored has
    no mean: nobody knows how long the last listings would have stayed.
    The *restricted* mean - the expected time on the market counting at
    most ``horizon`` - is identified whenever the curve is known up to the
    horizon, and it is in the unit an owner needs: expected months vacant
    out of the next twelve, say.

    Parameters
    ----------
    survival : KaplanMeierResult
        A curve from :func:`kaplan_meier`.
    horizon : float
        Upper limit, in the unit of the durations. It must not exceed the
        longest observation unless the curve has reached zero.
    confidence : float, optional
        Confidence level; defaults to that of ``survival``.

    Returns
    -------
    RestrictedMeanResult
        The restricted mean, its standard error and interval; ``nan``
        fields when the horizon lies beyond the data under a non-raising
        ``invalid`` policy.

    Raises
    ------
    TypeError
        If ``survival`` is not a :class:`KaplanMeierResult`.
    ValueError
        If ``horizon`` is not positive, or (under the default policy) lies
        beyond the longest observation while the curve is above zero.

    See Also
    --------
    kaplan_meier : The curve.
    rent_cut_breakeven : The vacancy a rent cut must save.

    Notes
    -----
    With the step curve :math:`\hat S` and event times
    :math:`t_j \le \tau`,

    .. math::

        \hat\mu(\tau) = \int_0^\tau \hat S(t)\,dt, \qquad
        \widehat{\mathrm{Var}}\,\hat\mu = \sum_{t_j \le \tau}
            \frac{A_j^2\, d_j}{n_j (n_j - d_j)}, \quad
            A_j = \int_{t_j}^{\tau} \hat S(t)\,dt

    (Klein and Moeschberger [1]_, section 4.5). Without censoring the
    restricted mean equals the sample mean of :math:`\min(T_i, \tau)`.

    References
    ----------
    .. [1] J. P. Klein and M. L. Moeschberger, *Survival Analysis*, 2nd ed.
       (Springer, 2003), section 4.5, https://doi.org/10.1007/b97377
    .. [2] P. Royston and M. K. B. Parmar, "Restricted mean survival time",
       *BMC Medical Research Methodology* 13, 2013, 152,
       https://doi.org/10.1186/1471-2288-13-152

    Examples
    --------
    >>> from investval.survival import kaplan_meier, restricted_mean_survival_time
    >>> km = kaplan_meier([1.0, 2.0, 2.5, 4.0, 6.0], [1, 1, 0, 1, 0])
    >>> rmst = restricted_mean_survival_time(km, 6.0)
    >>> round(rmst.mean, 3)
    3.6
    """
    if not isinstance(survival, KaplanMeierResult):
        raise TypeError(
            f"survival must be a KaplanMeierResult; got {type(survival).__name__}"
        )
    conf = survival.confidence if confidence is None else _check_confidence(confidence)
    if isinstance(horizon, bool) or not isinstance(horizon, numbers.Real):
        raise TypeError(f"horizon must be a number; got {horizon!r}")
    tau = float(horizon)
    if not tau > 0.0:
        raise ValueError(f"horizon must be positive; got {horizon}")
    table = survival.table
    s_all = table["survival"].to_numpy()
    reached_zero = s_all.size > 0 and s_all[-1] == 0.0
    mask = domain_check(
        (tau > survival.max_time) and not reached_zero,
        f"horizon ({tau:g}) lies beyond the longest observation "
        f"({survival.max_time:g}) while the curve is above zero: the curve is "
        "unknown there",
    )
    if mask is not None:
        nan = float("nan")
        return RestrictedMeanResult(nan, nan, nan, nan, tau, conf)

    inside = table.index.to_numpy(dtype=np.float64) <= tau
    times = table.index.to_numpy(dtype=np.float64)[inside]
    s = s_all[inside]
    n = table["at_risk"].to_numpy(dtype=np.float64)[inside]
    d = table["events"].to_numpy(dtype=np.float64)[inside]
    knots = np.concatenate([[0.0], times, [tau]])
    levels = np.concatenate([[1.0], s])
    pieces = levels * np.diff(knots)
    mean = float(pieces.sum())
    # Area to the right of each event time: the pieces after it.
    tail = np.cumsum(pieces[::-1])[::-1][1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(tail > 0.0, tail**2 * d / (n * (n - d)), 0.0)
    se = float(np.sqrt(terms.sum()))
    z = float(stats.norm.ppf(0.5 + conf / 2.0))
    return RestrictedMeanResult(
        mean=mean,
        standard_error=se,
        lower=max(0.0, mean - z * se),
        upper=min(tau, mean + z * se),
        horizon=tau,
        confidence=conf,
    )


# ---------------------------------------------------------------------------
# Rent cut against vacancy
# ---------------------------------------------------------------------------


def _rent_cut_masks(r: Any, c: Any, lease: Any, relet: Any) -> Any:
    with np.errstate(invalid="ignore"):
        return combine_masks(
            domain_check(r <= 0, "rent must be positive"),
            domain_check(
                (c <= 0) | (c >= r), "cut must lie strictly between 0 and rent"
            ),
            domain_check(lease <= 0, "lease_months must be positive"),
            domain_check(relet < 0, "relet_cost must not be negative"),
        )


def rent_cut_breakeven(
    rent: FloatLike,
    cut: FloatLike,
    lease_months: FloatLike,
    *,
    relet_cost: FloatLike = 0.0,
) -> FloatLike:
    r"""Months of vacancy a rent cut must save to pay back.

    *An addition to the book.* A cut of the asking rent is paid on every
    month of the lease; a month of vacancy saved is won once. The cut pays
    back when it shortens the vacancy by more than
    :math:`(\Delta L + K)/R` months, where :math:`\Delta` is the cut,
    :math:`L` the lease length in months, :math:`K` the cost of finding
    the extra tenant and :math:`R` the current rent. The answer is a
    condition the owner can check against the time-on-market data - not a
    guess of how much faster the unit will let.

    Parameters
    ----------
    rent : float, array_like or pandas object
        Current monthly rent :math:`R`.
    cut : float, array_like or pandas object
        Monthly reduction :math:`\Delta`, in money (not a share of the
        rent); strictly between 0 and ``rent``.
    lease_months : float, array_like or pandas object
        Lease length :math:`L` in months: the months over which the cut is
        paid. It is a property of the asset type (a parking space lets by
        the month, a flat for a year), not a constant.
    relet_cost : float, array_like or pandas object, default 0.0
        Cost of one more change of tenant :math:`K` (agent's fee, cleaning,
        a vacant day between tenants).

    Returns
    -------
    float, ndarray or pandas object
        Breakeven vacancy saving in months.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if ``rent`` or
        ``lease_months`` is not positive, ``cut`` is not strictly between 0
        and ``rent``, or ``relet_cost`` is negative.

    See Also
    --------
    rent_cut_net_gain : Money gained for a given vacancy saving.
    restricted_mean_survival_time : Expected vacancy from a survival curve.

    Notes
    -----
    Compare two lettings of the same unit over the window that ends when
    the lease at the current rent ends. At rent :math:`R` the unit is
    vacant :math:`V_0` months and then let for :math:`L` months; at
    :math:`R - \Delta` it is vacant :math:`V_1 < V_0` months, let for
    :math:`L` months at the lower rent, and the :math:`V_0 - V_1` months
    left in the window go to the next tenant at :math:`R`, at the cost
    :math:`K` of one more change of tenant. Incomes over the window:

    .. math::

        I_0 = R L, \qquad
        I_1 = (R - \Delta) L + R (V_0 - V_1) - K,

    so :math:`I_1 > I_0` exactly when

    .. math::

        V_0 - V_1 > \frac{\Delta L + K}{R}.

    The comparison ignores discounting within the window (months, not
    years) and assumes the next tenant pays the old rent; a renewal at the
    cut rent makes the cut costlier still. The longer the lease, the
    higher the threshold - whatever the elasticity of demand.

    Examples
    --------
    A cut of 2,000 on a rent of 20,000 under an 11-month lease must save
    more than 1.1 months of vacancy:

    >>> from investval.survival import rent_cut_breakeven
    >>> rent_cut_breakeven(20_000.0, 2_000.0, 11)
    1.1
    >>> rent_cut_breakeven(20_000.0, 2_000.0, [1, 11])
    array([0.1, 1.1])
    """
    r, c, lease, relet = prepare(
        rent,
        cut,
        lease_months,
        relet_cost,
        names=("rent", "cut", "lease_months", "relet_cost"),
    )
    mask = _rent_cut_masks(r, c, lease, relet)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (c * lease + relet) / r
    return finalize(apply_mask(result, mask))


def rent_cut_net_gain(
    rent: FloatLike,
    cut: FloatLike,
    lease_months: FloatLike,
    vacancy_saved: FloatLike,
    *,
    relet_cost: FloatLike = 0.0,
) -> FloatLike:
    r"""Money a rent cut gains, given the vacancy it saves.

    *An addition to the book.* The other side of
    :func:`rent_cut_breakeven`: once the vacancy saving is measured (for
    example as the difference of restricted means of two price bands, see
    :func:`restricted_mean_survival_time`), the net gain of the cut is
    :math:`R\,(V_0 - V_1) - \Delta L - K`. Positive means the cut pays.

    Parameters
    ----------
    rent : float, array_like or pandas object
        Current monthly rent :math:`R`.
    cut : float, array_like or pandas object
        Monthly reduction :math:`\Delta`, in money; strictly between 0 and
        ``rent``.
    lease_months : float, array_like or pandas object
        Lease length :math:`L` in months.
    vacancy_saved : float, array_like or pandas object
        Months of vacancy the cut saves, :math:`V_0 - V_1`.
    relet_cost : float, array_like or pandas object, default 0.0
        Cost of one more change of tenant :math:`K`.

    Returns
    -------
    float, ndarray or pandas object
        Net gain in money over the comparison window.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, for the inputs
        :func:`rent_cut_breakeven` rejects.

    See Also
    --------
    rent_cut_breakeven : The saving at which the net gain is zero.

    Notes
    -----
    The derivation and its assumptions are in :func:`rent_cut_breakeven`.

    Examples
    --------
    A quarter off a monthly rent of 20,000 on a one-month lease, saving
    six days (0.2 months): 4,000 won once against 5,000 lost.

    >>> from investval.survival import rent_cut_net_gain
    >>> rent_cut_net_gain(20_000.0, 5_000.0, 1, 0.2)
    -1000.0
    """
    r, c, lease, saved, relet = prepare(
        rent,
        cut,
        lease_months,
        vacancy_saved,
        relet_cost,
        names=("rent", "cut", "lease_months", "vacancy_saved", "relet_cost"),
    )
    mask = _rent_cut_masks(r, c, lease, relet)
    result = r * saved - c * lease - relet
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Listing observations to durations
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class ListingDurationsResult(Result):
    """Durations, events and entry times built from listing observations.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per listing kept: ``duration``, ``event``, ``entry``,
        ``first_seen``, ``last_seen``, ``removal_detected`` (the time of
        the deciding miss; missing for censored listings),
        ``interval_width`` (last sighting to first miss of the final run:
        how precisely the removal is dated; ``nan`` for censored listings)
        and ``false_removals`` (runs of misses long enough to count as a
        removal after which the listing was seen again).
    durations : pandas.Series
        ``table["duration"]``: time from listing (or first sighting) to
        the event or to the last sighting.
    events : pandas.Series
        ``table["event"]``, booleans.
    entry : pandas.Series
        ``table["entry"]``: age at the first sighting (0 without
        ``listed_at``).
    n_listings : int
        Listings kept.
    n_events : int
        Listings counted as removed.
    n_never_seen : int
        Rows without a single sighting, left out.
    n_false_removals : int
        Runs of at least ``missed_observations`` misses followed by a new
        sighting, over all listings. Their share among removals estimates
        how often the rule declares a removal that did not happen.
    n_without_listing_time : int
        Listings whose listing time was missing; their origin is the first
        sighting and their entry is 0.
    n_excluded : int
        Listings dropped because the listing time came after the first
        sighting, under a non-raising ``invalid`` policy.
    missed_observations : int
        Consecutive misses that count as a removal.
    event_time : str
        Convention used to date a removal.
    time_unit : str
        ``"days"`` for datetime observation times, otherwise
        ``"time units"`` (those of ``times``).
    """

    table: pd.DataFrame
    durations: pd.Series
    events: pd.Series
    entry: pd.Series
    n_listings: int
    n_events: int
    n_never_seen: int
    n_false_removals: int
    n_without_listing_time: int
    n_excluded: int
    missed_observations: int
    event_time: str
    time_unit: str


def _numeric_times(times: Any) -> tuple[np.ndarray, pd.Index, bool]:
    index = pd.Index(times)
    is_dt = pd.api.types.is_datetime64_any_dtype(index)
    if is_dt:
        dt_index = pd.DatetimeIndex(index)
        numeric = ((dt_index - dt_index[0]) / pd.Timedelta(days=1)).to_numpy(
            dtype=np.float64
        )
    else:
        try:
            numeric = index.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError("times must be numbers or datetimes") from exc
    if numeric.size and not (
        np.all(np.isfinite(numeric)) and np.all(np.diff(numeric) > 0)
    ):
        raise ValueError("times of the observations must be strictly increasing")
    return numeric, index, is_dt


def _numeric_listed_at(
    listed_at: Any, rows: pd.Index, times: pd.Index, is_dt: bool, aligned: bool
) -> np.ndarray:
    if isinstance(listed_at, pd.Series) and aligned:
        listed_at = listed_at.reindex(rows)
    if is_dt:
        values = pd.to_datetime(pd.Series(np.asarray(listed_at, dtype=object)))
        out = ((values - pd.Timestamp(times[0])) / pd.Timedelta(days=1)).to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    else:
        out = _as_vector(listed_at, "listed_at")
    if out.size != rows.size:
        raise ValueError(
            f"listed_at must have one entry per listing; got {out.size} for {rows.size}"
        )
    return out


def listing_durations(
    presence: Any,
    *,
    times: Any = None,
    listed_at: Any = None,
    missed_observations: int = MISSED_OBSERVATIONS,
    event_time: str = "midpoint",
) -> ListingDurationsResult:
    """Durations of listings from repeated observations of a feed.

    *An addition to the book.* A listing portal does not report when a
    listing is removed; a crawler sees it, then one day does not. This
    function applies the usual rule - a listing counts as removed after
    ``missed_observations`` consecutive misses - and returns durations,
    events and entry times ready for :func:`kaplan_meier` and
    :class:`CoxProportionalHazards`.

    Parameters
    ----------
    presence : pandas.DataFrame or array_like
        One row per listing, one column per observation (crawl), in time
        order: 1 (or True) where the listing was seen, 0 where the crawl
        looked and did not find it, ``NaN`` where the crawl did not look
        (a failed request, an area not reached). ``NaN`` is neither a
        sighting nor a miss. With a DataFrame the columns are the
        observation times.
    times : array_like, optional
        Observation times, required when ``presence`` is an array. Numbers
        (in any unit) or datetimes (durations come out in days).
    listed_at : array_like or pandas.Series, optional
        When each listing was put on the market, if the portal says so, in
        the kind of ``times``. A Series is aligned with the rows of a
        DataFrame on labels. The duration is then counted from this time
        and the age at the first sighting becomes the entry time (left
        truncation); missing values fall back to the first sighting.
        Without it, durations count from the first sighting, which
        understates the time of listings already on the market when the
        crawl began.
    missed_observations : int, default :data:`MISSED_OBSERVATIONS`
        Consecutive misses that count as a removal.
    event_time : {"midpoint", "last_seen", "first_missed", "detected"}, default "midpoint"
        Date given to a removal. It happened between the last sighting and
        the first miss of the final run; ``"midpoint"`` takes the middle of
        that interval (the usual imputation for interval-censored data,
        which slightly understates uncertainty), ``"last_seen"`` and
        ``"first_missed"`` its ends, ``"detected"`` the miss that decided
        the removal (what a nightly job that sets a "removed" flag
        records; biased upwards by the waiting rule).

    Returns
    -------
    ListingDurationsResult
        The table per listing, the three Series for the estimators and the
        counts.

    Raises
    ------
    TypeError
        If ``missed_observations`` is not an integer or ``times`` are
        neither numbers nor datetimes.
    ValueError
        If ``presence`` holds values other than 1, 0 and ``NaN``, the
        times are not strictly increasing, ``times`` is missing for an
        array, an option is unknown, or (under the default policy) a
        listing time comes after the first sighting.

    See Also
    --------
    kaplan_meier : The survival curve of the durations.

    Notes
    -----
    Censoring is at the *last sighting*, not at the end of the record: a
    listing the crawl stopped reaching is not known to have stayed on the
    market, and counting it to the end would credit it with time nobody
    observed. A listing with fewer trailing misses than the rule needs is
    censored the same way.

    The rule misfires when the feed is truncated: a portal that returns
    only the first pages of results, or a crawl that loses part of its
    area for several nights, makes listings "disappear" that are still on
    the market. Such false removals shorten every estimate. Two
    safeguards: mark the cells the crawl did not reach as ``NaN`` rather
    than 0, and watch ``n_false_removals`` - listings seen again after a
    run long enough to count as removed. A recent removal cannot be told
    from a gap yet; to wait until reappearances have had time to show,
    drop the latest columns of ``presence`` (administrative censoring at
    an earlier date).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from investval.survival import listing_durations, kaplan_meier
    >>> presence = pd.DataFrame(
    ...     [[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, 0, np.nan, 0, 1, 1]],
    ...     index=["a", "b", "c"],
    ...     columns=[0, 7, 14, 21, 28, 35],
    ... )
    >>> res = listing_durations(presence)
    >>> res.table[["duration", "event", "interval_width"]]
       duration  event  interval_width
    a      10.5   True             7.0
    b      35.0  False             NaN
    c      35.0  False             NaN
    >>> km = kaplan_meier(res.durations, res.events, entry=res.entry)
    >>> km.n_events
    1
    """
    if isinstance(missed_observations, bool) or not isinstance(
        missed_observations, numbers.Integral
    ):
        raise TypeError(
            f"missed_observations must be an integer; got {missed_observations!r}"
        )
    k = int(missed_observations)
    if k < 1:
        raise ValueError(f"missed_observations must be at least 1; got {k}")
    check_option(event_time, "event_time", _EVENT_TIMES)

    if isinstance(presence, pd.DataFrame):
        rows = presence.index
        values = presence.to_numpy(dtype=np.float64, na_value=np.nan)
        if times is None:
            times = presence.columns
    else:
        values = np.asarray(presence, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(
                f"presence must be two-dimensional (listings x observations); "
                f"got shape {values.shape}"
            )
        rows = pd.RangeIndex(values.shape[0])
        if times is None:
            raise ValueError("times are required when presence is not a DataFrame")
    numeric, time_index, is_dt = _numeric_times(times)
    if numeric.size != values.shape[1]:
        raise ValueError(
            f"times must have one entry per observation; got {numeric.size} "
            f"for {values.shape[1]}"
        )
    finite = values[np.isfinite(values)]
    if not np.isin(finite, (0.0, 1.0)).all():
        raise ValueError(
            "presence must hold 1 (seen), 0 (missed) or NaN (not observed)"
        )

    origin = np.full(values.shape[0], np.nan)
    if listed_at is not None:
        origin = _numeric_listed_at(
            listed_at, rows, time_index, is_dt, isinstance(presence, pd.DataFrame)
        )

    seen_any = (values == 1.0).any(axis=1)
    first_idx = np.where(seen_any, np.argmax(values == 1.0, axis=1), 0)
    first_time = numeric[first_idx]
    with np.errstate(invalid="ignore"):
        late = seen_any & np.isfinite(origin) & (origin > first_time)
    mask = domain_check(
        late,
        "listed_at must not come after the first sighting of the listing",
    )
    excluded = np.zeros(values.shape[0], dtype=bool)
    if mask is not None:
        excluded = np.asarray(mask, dtype=bool)

    records = []
    labels = []
    n_false = n_without = 0
    for row in np.flatnonzero(seen_any & ~excluded):
        cells = values[row]
        looked = np.flatnonzero(np.isfinite(cells))
        looked = looked[looked >= first_idx[row]]
        last_seen = first_idx[row]
        run = 0
        run_first = run_detect = -1
        false_here = 0
        for j in looked:
            if cells[j] == 1.0:
                if run >= k:
                    false_here += 1
                run = 0
                last_seen = j
            else:
                if run == 0:
                    run_first = j
                run += 1
                if run == k:
                    run_detect = j
        event = run >= k
        t_last = numeric[last_seen]
        if event:
            t_first_miss = numeric[run_first]
            end = {
                "midpoint": 0.5 * (t_last + t_first_miss),
                "last_seen": t_last,
                "first_missed": t_first_miss,
                "detected": numeric[run_detect],
            }[event_time]
            width = t_first_miss - t_last
            detected = time_index[run_detect]
        else:
            end = t_last
            width = np.nan
            detected = pd.NaT if is_dt else np.nan
        start = origin[row]
        if not np.isfinite(start):
            if listed_at is not None:
                n_without += 1
            start = first_time[row]
        n_false += false_here
        labels.append(rows[row])
        records.append(
            {
                "duration": float(end - start),
                "event": bool(event),
                "entry": float(first_time[row] - start),
                "first_seen": time_index[first_idx[row]],
                "last_seen": time_index[last_seen],
                "removal_detected": detected,
                "interval_width": float(width),
                "false_removals": false_here,
            }
        )

    columns = [
        "duration",
        "event",
        "entry",
        "first_seen",
        "last_seen",
        "removal_detected",
        "interval_width",
        "false_removals",
    ]
    table = pd.DataFrame.from_records(records, index=pd.Index(labels), columns=columns)
    table.index.name = rows.name
    table["event"] = table["event"].astype(bool)
    table["false_removals"] = table["false_removals"].astype(np.int64)
    for name in ("duration", "entry", "interval_width"):
        table[name] = table[name].astype(np.float64)
    return ListingDurationsResult(
        table=table,
        durations=table["duration"],
        events=table["event"],
        entry=table["entry"],
        n_listings=len(table),
        n_events=int(table["event"].sum()),
        n_never_seen=int((~seen_any).sum()),
        n_false_removals=int(n_false),
        n_without_listing_time=int(n_without),
        n_excluded=int(excluded.sum()),
        missed_observations=k,
        event_time=event_time,
        time_unit="days" if is_dt else "time units",
    )


# ---------------------------------------------------------------------------
# Cox proportional hazards
# ---------------------------------------------------------------------------


class _PartialLikelihood:
    """Cox partial likelihood with delayed entry, Efron or Breslow ties."""

    def __init__(
        self,
        x: np.ndarray,
        durations: np.ndarray,
        events: np.ndarray,
        entry: np.ndarray,
        ties: str,
    ) -> None:
        self.x = x
        self.n, self.p = x.shape
        is_event = events == 1
        self.event_rows = np.flatnonzero(is_event)
        self.times, inverse = np.unique(durations[is_event], return_inverse=True)
        self.n_times = self.times.size
        self.event_time_index = inverse  # per event row
        counts = np.bincount(inverse, minlength=self.n_times)
        # Expand: one term per event, l = 0..m-1 within its time.
        order = np.argsort(inverse, kind="stable")
        self.term_time = inverse[order]
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        rank_within = np.arange(order.size) - starts[self.term_time]
        m = counts[self.term_time].astype(np.float64)
        self.phi = rank_within / m if ties == "efron" else np.zeros(order.size)
        self.term_m = m
        self.x_event_sum = x[self.event_rows].sum(axis=0)
        # Sorted orders for risk-set sums by suffix sums.
        self.order_d = np.argsort(durations, kind="stable")
        self.order_e = np.argsort(entry, kind="stable")
        self.idx_d = np.searchsorted(durations[self.order_d], self.times, side="left")
        self.idx_e = np.searchsorted(entry[self.order_e], self.times, side="left")

    @staticmethod
    def _suffix(values: np.ndarray) -> np.ndarray:
        out = np.zeros((values.shape[0] + 1, *values.shape[1:]))
        out[:-1] = np.cumsum(values[::-1], axis=0)[::-1]
        return out

    def sums(self, beta: np.ndarray, second: bool = True):
        """Risk-set and tie sums at each event time, scaled by exp(-shift)."""
        eta = self.x @ beta
        shift = float(eta.max())
        w = np.exp(eta - shift)
        wx = w[:, None] * self.x
        parts = [w, wx]
        if second:
            parts.append(wx[:, :, None] * self.x[:, None, :])
        risk = []
        for part in parts:
            suf_d = self._suffix(part[self.order_d])
            suf_e = self._suffix(part[self.order_e])
            risk.append(suf_d[self.idx_d] - suf_e[self.idx_e])
        ties = []
        for part in parts:
            acc = np.zeros((self.n_times, *part.shape[1:]))
            np.add.at(acc, self.event_time_index, part[self.event_rows])
            ties.append(acc)
        return eta, shift, risk, ties

    def evaluate(self, beta: np.ndarray, derivatives: bool = True):
        eta, shift, risk, ties = self.sums(beta, second=derivatives)
        k, phi = self.term_time, self.phi
        s0 = risk[0][k] - phi * ties[0][k]
        loglik = float(eta[self.event_rows].sum() - np.sum(np.log(s0) + shift))
        if not derivatives:
            return loglik, None, None
        s1 = risk[1][k] - phi[:, None] * ties[1][k]
        s2 = risk[2][k] - phi[:, None, None] * ties[2][k]
        mean = s1 / s0[:, None]
        grad = self.x_event_sum - mean.sum(axis=0)
        info = (s2 / s0[:, None, None]).sum(axis=0) - np.einsum("ij,ik->jk", mean, mean)
        return loglik, grad, info

    def schoenfeld(self, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Schoenfeld residuals of the event rows and their times."""
        _, _, risk, ties = self.sums(beta, second=False)
        k, phi = self.term_time, self.phi
        s0 = risk[0][k] - phi * ties[0][k]
        s1 = risk[1][k] - phi[:, None] * ties[1][k]
        # Efron-weighted mean of the covariates at each event time.
        per_term = s1 / s0[:, None] / self.term_m[:, None]
        means = np.zeros((self.n_times, self.p))
        np.add.at(means, k, per_term)
        residuals = self.x[self.event_rows] - means[self.event_time_index]
        return residuals, self.times[self.event_time_index]


class CoxProportionalHazards(BaseEstimator):
    r"""Cox proportional-hazards regression with delayed entry.

    *An addition to the book.* Which features of an object shorten its time
    on the market, each at equal other features: the hazard of removal of
    object :math:`i` at time :math:`t` is
    :math:`h_0(t)\exp(x_i^\top\beta)` with the baseline :math:`h_0` left
    unspecified, so :math:`e^{\beta_j}` is the factor by which feature
    :math:`j` multiplies the speed of removal (above 1 faster). Censored
    and left-truncated observations enter the partial likelihood through
    the risk sets, as in :func:`kaplan_meier`.

    Parameters
    ----------
    ties : {"efron", "breslow"}, default "efron"
        Handling of events at the same time. Efron's approximation is the
        default of R's ``coxph`` and of lifelines; Breslow's is that of
        older software (SAS, Stata) and of many printed examples.
    confidence : float, default 0.95
        Confidence level of the intervals.
    ph_time_transform : {"rank", "identity", "log", "km"}, default "rank"
        Function of time against which the scaled Schoenfeld residuals are
        tested for proportionality: the rank of the event time (the
        default of lifelines), time itself, its logarithm, or one minus
        the Kaplan-Meier curve (the default of R's ``cox.zph``).
    max_iter : int, default 50
        Most Newton iterations.
    tol : float, default 1e-9
        Convergence when the relative change of the log partial
        likelihood falls below it, the criterion of R's ``coxph``.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Coefficients :math:`\beta`, per unit of each feature.
    hazard_ratios_ : ndarray of shape (n_features,)
        :math:`e^{\beta}`.
    standard_errors_ : ndarray of shape (n_features,)
        Standard errors of ``coef_`` from the observed information.
    confidence_intervals_ : ndarray of shape (n_features, 2)
        Wald confidence intervals of the hazard ratios.
    p_values_ : ndarray of shape (n_features,)
        Two-sided Wald p-values of :math:`\beta_j = 0`.
    covariance_ : ndarray of shape (n_features, n_features)
        Inverse of the observed information at the estimate.
    summary_ : pandas.DataFrame
        One row per feature: ``coef``, ``hazard_ratio``,
        ``standard_error``, ``z``, ``p_value``, ``lower``, ``upper``
        (hazard-ratio scale).
    proportional_hazards_test_ : pandas.DataFrame
        Grambsch-Therneau test per feature: ``statistic`` (chi-squared,
        one degree of freedom) and ``p_value``. A small p-value says the
        effect changes with time, and a single hazard ratio averages it.
    log_likelihood_ : float
        Log partial likelihood at the estimate.
    log_likelihood_null_ : float
        Log partial likelihood at :math:`\beta = 0`.
    n_iter_ : int
        Newton iterations used.
    n_observations_ : int
        Observations used.
    n_events_ : int
        Events among them.
    n_excluded_ : int
        Observations dropped: missing values, zero time under observation,
        values outside the domain under a non-raising ``invalid`` policy.
    n_features_in_ : int
        Number of features.
    feature_names_in_ : ndarray of str
        Feature names, when ``X`` is a DataFrame.

    See Also
    --------
    kaplan_meier : The survival curve without features.

    Notes
    -----
    With event times :math:`t_k`, risk sets
    :math:`R_k = \{i: e_i < t_k \le T_i\}`, :math:`m_k` tied events
    :math:`D_k` and :math:`w_i = e^{x_i^\top\beta}`, Efron's log partial
    likelihood is

    .. math::

        \ell(\beta) = \sum_k \Big[\sum_{i\in D_k} x_i^\top\beta
            - \sum_{l=0}^{m_k-1} \ln\Big(\sum_{i\in R_k} w_i
            - \frac{l}{m_k}\sum_{i\in D_k} w_i\Big)\Big];

    Breslow's drops the :math:`l/m_k` term. It is maximized by Newton's
    method with step halving from :math:`\beta = 0`. The proportionality
    statistic of feature :math:`j` is
    :math:`(\sum_k (g_k - \bar g) s^*_{kj})^2 /
    (D\,\mathrm{se}_j^2 \sum_k (g_k - \bar g)^2)` with scaled Schoenfeld
    residuals :math:`s^* = D\, r V` (:math:`D` events, :math:`V` the
    covariance), the approximation of Grambsch and Therneau [4]_ used by
    lifelines and by R's ``cox.zph`` before version 3.0 of ``survival``.
    Tied event times get average ranks under ``"rank"``.

    References
    ----------
    .. [1] D. R. Cox, "Regression Models and Life-Tables", *Journal of the
       Royal Statistical Society B* 34(2), 1972, pp. 187-220,
       https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
    .. [2] B. Efron, "The Efficiency of Cox's Likelihood Function for
       Censored Data", *JASA* 72(359), 1977, pp. 557-565,
       https://doi.org/10.1080/01621459.1977.10480613
    .. [3] N. Breslow, "Covariance Analysis of Censored Survival Data",
       *Biometrics* 30(1), 1974, pp. 89-99, https://doi.org/10.2307/2529620
    .. [4] P. M. Grambsch and T. M. Therneau, "Proportional hazards tests and
       diagnostics based on weighted residuals", *Biometrika* 81(3), 1994,
       pp. 515-526, https://doi.org/10.1093/biomet/81.3.515
    .. [5] D. G. Kleinbaum and M. Klein, *Survival Analysis: A Self-Learning
       Text*, 3rd ed. (Springer, 2012), ch. 3,
       https://doi.org/10.1007/978-1-4419-6646-9

    Examples
    --------
    Remission of leukaemia, placebo against 6-mercaptopurine (Freireich
    et al., 1963), with Breslow ties as printed by Kleinbaum and Klein:

    >>> import numpy as np
    >>> from investval.survival import CoxProportionalHazards
    >>> weeks = [
    ...     6,
    ...     6,
    ...     6,
    ...     6,
    ...     7,
    ...     9,
    ...     10,
    ...     10,
    ...     11,
    ...     13,
    ...     16,
    ...     17,
    ...     19,
    ...     20,
    ...     22,
    ...     23,
    ...     25,
    ...     32,
    ...     32,
    ...     34,
    ...     35,
    ...     1,
    ...     1,
    ...     2,
    ...     2,
    ...     3,
    ...     4,
    ...     4,
    ...     5,
    ...     5,
    ...     8,
    ...     8,
    ...     8,
    ...     8,
    ...     11,
    ...     11,
    ...     12,
    ...     12,
    ...     15,
    ...     17,
    ...     22,
    ...     23,
    ... ]
    >>> relapse = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0] + [
    ...     1
    ... ] * 21
    >>> placebo = np.repeat([0.0, 1.0], 21)[:, None]
    >>> model = CoxProportionalHazards(ties="breslow").fit(placebo, weeks, relapse)
    >>> model.coef_.round(3), model.standard_errors_.round(3)
    (array([1.509]), array([0.41]))
    >>> model.confidence_intervals_.round(3)
    array([[ 2.027, 10.094]])
    """

    def __init__(
        self,
        *,
        ties: str = "efron",
        confidence: float = 0.95,
        ph_time_transform: str = "rank",
        max_iter: int = 50,
        tol: float = 1e-9,
    ) -> None:
        self.ties = ties
        self.confidence = confidence
        self.ph_time_transform = ph_time_transform
        self.max_iter = max_iter
        self.tol = tol

    # -- input -----------------------------------------------------------

    def _features(self, X: Any) -> tuple[np.ndarray, list[str] | None]:
        if isinstance(X, pd.Series):
            X = X.to_frame()
        names = None
        if isinstance(X, pd.DataFrame):
            names = [str(c) for c in X.columns]
            values = X.to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            values = np.asarray(X, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(
                f"X must be two-dimensional (objects x features); got shape {values.shape}"
            )
        return values, names

    @staticmethod
    def _target(y: Any, X: Any, name: str, size: int) -> np.ndarray | None:
        if y is None:
            return None
        if isinstance(y, pd.Series) and isinstance(X, (pd.DataFrame, pd.Series)):
            y = y.reindex(X.index)
        return _as_vector(y, name, size)

    # -- fit -------------------------------------------------------------

    def fit(
        self, X: Any, durations: Any, events: Any = None, entry: Any = None
    ) -> CoxProportionalHazards:
        """Fit the model by maximizing the partial likelihood.

        Parameters
        ----------
        X : array_like or pandas.DataFrame of shape (n_objects, n_features)
            Features. Rows with a missing feature are dropped.
        durations : array_like or pandas.Series
            Time from the origin to the event or to the end of
            observation. A Series is aligned with a DataFrame ``X`` on
            labels.
        events : array_like or pandas.Series, optional
            1 where the event happened, 0 where censored; default all
            events.
        entry : array_like or pandas.Series, optional
            Age at entry (delayed entry); default 0 for all.

        Returns
        -------
        self : CoxProportionalHazards
            The fitted estimator.

        Raises
        ------
        ValueError
            If an option is unknown, shapes disagree, there are no events,
            a feature does not vary, or (under the default policy) a
            duration or entry is negative or an entry exceeds its duration.
        ConvergenceError
            If Newton's method does not converge within ``max_iter``, or a
            coefficient runs off to infinity because a feature separates
            the events perfectly (the check of R's ``coxph``).
        """
        check_option(self.ties, "ties", _TIES)
        check_option(self.ph_time_transform, "ph_time_transform", _PH_TRANSFORMS)
        confidence = _check_confidence(self.confidence)
        values, names = self._features(X)
        n = values.shape[0]
        d = self._target(durations, X, "durations", n)
        assert d is not None
        e = self._target(events, X, "events", n)
        en = self._target(entry, X, "entry", n)
        rows_ok = np.isfinite(values).all(axis=1)
        d_masked = np.where(rows_ok, d, np.nan)
        keep, d, e, en, n_excluded = _clean_survival(d_masked, e, en)
        x = values[keep]
        if names is None:
            names = [f"x{j}" for j in range(x.shape[1])]
        if not (e == 1).any():
            raise ValueError("no event among the observations: nothing to estimate")
        spread = x.std(axis=0) if x.shape[0] else np.zeros(x.shape[1])
        for name, s, col in zip(names, spread, x.T, strict=True):
            if not s > 1e-12 * max(1.0, float(np.abs(col).max())):
                raise ValueError(f"feature {name!r} has no variation")

        x_centered = x - x.mean(axis=0)
        lik = _PartialLikelihood(x_centered, d, e, en, self.ties)
        beta = np.zeros(x.shape[1])
        loglik, grad, info = lik.evaluate(beta)
        loglik_null = loglik
        converged = False
        n_iter = 0
        for iteration in range(1, int(self.max_iter) + 1):
            n_iter = iteration
            try:
                step = np.linalg.solve(info, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(info, grad, rcond=None)[0]
            scale = 1.0
            while True:
                candidate = beta + scale * step
                new_loglik, _, _ = lik.evaluate(candidate, derivatives=False)
                if np.isfinite(new_loglik) and new_loglik >= loglik - 1e-12:
                    break
                scale /= 2.0
                if scale < 1e-10:
                    break
            change = abs(new_loglik - loglik) / max(1.0, abs(new_loglik))
            beta = candidate
            loglik, grad, info = lik.evaluate(beta)
            if change < float(self.tol):
                converged = True
                break
        if not converged:
            raise ConvergenceError(
                f"the partial likelihood did not converge in {self.max_iter} "
                "iterations; a feature may separate events from non-events "
                "perfectly (infinite hazard ratio)"
            )

        covariance = np.linalg.inv(info)
        # A coefficient running off to infinity (a feature that separates
        # early from late events perfectly) lets the likelihood converge
        # while each Newton step still moves the coefficient by about one.
        # The rule of R's coxph: flag a next step above tol and above
        # sqrt(tol) times the coefficient.
        next_step = np.abs(covariance @ grad)
        tol = float(self.tol)
        infinite = (next_step > tol) & (next_step > np.sqrt(tol) * np.abs(beta))
        if infinite.any():
            flagged = [n for n, f in zip(names, infinite, strict=True) if f]
            raise ConvergenceError(
                f"the coefficient of {flagged} may be infinite: the feature "
                "separates the events perfectly, and no finite hazard ratio "
                "maximizes the partial likelihood"
            )
        se = np.sqrt(np.diag(covariance))
        z_value = float(stats.norm.ppf(0.5 + confidence / 2.0))
        z = beta / se
        p_values = 2.0 * stats.norm.sf(np.abs(z))
        bounds = np.column_stack(
            [np.exp(beta - z_value * se), np.exp(beta + z_value * se)]
        )

        self.coef_ = beta
        self.hazard_ratios_ = np.exp(beta)
        self.standard_errors_ = se
        self.confidence_intervals_ = bounds
        self.p_values_ = p_values
        self.covariance_ = covariance
        self.log_likelihood_ = loglik
        self.log_likelihood_null_ = loglik_null
        self.n_iter_ = n_iter
        self.n_observations_ = int(d.size)
        self.n_events_ = int((e == 1).sum())
        self.n_excluded_ = n_excluded
        self.n_features_in_ = int(x.shape[1])
        if isinstance(X, (pd.DataFrame, pd.Series)):
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        index = pd.Index(names, name="feature")
        self.summary_ = pd.DataFrame(
            {
                "coef": beta,
                "hazard_ratio": np.exp(beta),
                "standard_error": se,
                "z": z,
                "p_value": p_values,
                "lower": bounds[:, 0],
                "upper": bounds[:, 1],
            },
            index=index,
        )
        self.proportional_hazards_test_ = self._ph_test(
            lik, beta, covariance, d, e, en, index
        )
        return self

    def _ph_test(
        self,
        lik: _PartialLikelihood,
        beta: np.ndarray,
        covariance: np.ndarray,
        d: np.ndarray,
        e: np.ndarray,
        en: np.ndarray,
        index: pd.Index,
    ) -> pd.DataFrame:
        residuals, times = lik.schoenfeld(beta)
        n_events = residuals.shape[0]
        scaled = n_events * residuals @ covariance
        transform = self.ph_time_transform
        if transform == "rank":
            g = stats.rankdata(times)
        elif transform == "identity":
            g = times.astype(np.float64)
        elif transform == "log":
            with np.errstate(divide="ignore"):
                g = np.log(times)
        else:
            truncated = bool(np.isfinite(en).any())
            km = kaplan_meier(d, e, entry=en if truncated else None)
            g = 1.0 - np.asarray(km.survival_at(times), dtype=np.float64)
        centered = g - g.mean()
        se2 = np.diag(covariance)
        with np.errstate(divide="ignore", invalid="ignore"):
            statistic = (centered @ scaled) ** 2 / (
                n_events * se2 * float(centered @ centered)
            )
        return pd.DataFrame(
            {"statistic": statistic, "p_value": stats.chi2.sf(statistic, 1)},
            index=index,
        )

    # -- use -------------------------------------------------------------

    def _check_X(self, X: Any) -> tuple[np.ndarray, Any]:
        if isinstance(X, pd.DataFrame) and hasattr(self, "feature_names_in_"):
            missing = [c for c in self.feature_names_in_ if c not in X.columns]
            if missing:
                raise ValueError(f"X lacks the features seen in fit: {missing}")
            X = X[list(self.feature_names_in_)]
        values, _ = self._features(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {values.shape[1]} features; the model was fitted on "
                f"{self.n_features_in_}"
            )
        return values, X

    def predict(self, X: Any) -> Any:
        r"""Partial hazard: the speed of removal relative to all-zero features.

        Parameters
        ----------
        X : array_like or pandas.DataFrame of shape (n_objects, n_features)
            Features; a DataFrame is matched on the column names seen in
            :meth:`fit`.

        Returns
        -------
        ndarray or pandas.Series
            :math:`\exp(x^\top\beta)` per object; a Series with the
            index of ``X`` when ``X`` is a DataFrame.
        """
        check_is_fitted(self)
        values, X = self._check_X(X)
        out = np.exp(values @ self.coef_)
        if isinstance(X, (pd.DataFrame, pd.Series)):
            return pd.Series(out, index=X.index, name="partial_hazard")
        return out

    def score(self, X: Any, durations: Any, events: Any = None) -> float:
        """Harrell's concordance index of the predicted hazards.

        The share of comparable pairs - an event before the other
        object's time - in which the object that left first had the
        higher predicted hazard; ties in the prediction count one half.
        0.5 is no better than chance, 1 a perfect ranking.

        Parameters
        ----------
        X : array_like or pandas.DataFrame of shape (n_objects, n_features)
            Features.
        durations : array_like or pandas.Series
            Observed times.
        events : array_like or pandas.Series, optional
            1 where the event happened; default all events.

        Returns
        -------
        float
            Concordance index; ``nan`` without a comparable pair.
        """
        check_is_fitted(self)
        values, X = self._check_X(X)
        n = values.shape[0]
        d = self._target(durations, X, "durations", n)
        assert d is not None
        e = self._target(events, X, "events", n)
        e = np.ones(n) if e is None else e
        risk = values @ self.coef_
        ok = np.isfinite(d) & np.isfinite(e) & np.isfinite(risk)
        d, e, risk = d[ok], e[ok], risk[ok]
        concordant = 0.0
        comparable = 0
        for i in np.flatnonzero(e == 1):
            later = d > d[i]
            comparable += int(later.sum())
            concordant += float((risk[i] > risk[later]).sum())
            concordant += 0.5 * float((risk[i] == risk[later]).sum())
        return concordant / comparable if comparable else float("nan")
