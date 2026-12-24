r"""Auction prices as a distribution: premium over the start, win probability.

*An addition to the book.* *Investment Valuation* prices an asset as if it
could be bought at a known price. At an ascending (English) auction with a
starting price the buyer does not know that price: it is decided by the
other bidders. Auction theory explains the shape of what is paid [1]_. In an
English auction the price is the larger of the starting (reserve) price and
the second-highest willingness to pay. A lot with one bidder sells at the
start; a contested lot goes as high as the runner-up is willing to follow.
The premium over the start is therefore a mixture: a point mass at zero
(the share of uncontested lots) plus a continuous distribution of positive
premia. Its mean describes no outcome that happens, which is why this
module reports probabilities and quantiles rather than an average.

Three questions a buyer asks before an auction, answered from closed ones:

* how likely is it that a given bid would have been enough
  (:func:`win_probability`);
* what bid would have been enough in, say, 80 % of closed auctions
  (:func:`sufficient_bid`, a quantile of the empirical distribution [2]_);
* what does buying at auctions earn on average, given what the asset is
  worth to the buyer and the most they will pay
  (:func:`expected_auction_npv`, :func:`expected_purchase_price`).

The last answer matters when lots are ranked or a budget is planned by
their starting prices. The net present value :math:`V - S` of buying at
the start :math:`S` overstates the expectation twice: contested lots cost
more than the start, and a buyer who will not pay more than a maximum
loses some lots altogether. The expected value is

.. math::

    E[\text{NPV}] = E\big[(V - C)\,\mathbf 1\{C \le m\}\big]
    = W(m)\,\big(V - E[C \mid C \le m]\big),

where :math:`C` is the clearing price, :math:`m` the buyer's maximum and
:math:`W(m) = P(C \le m)` the win probability. Bidding up to the value,
:math:`m = V`, maximises it: in an ascending auction, staying in until the
price reaches one's own value is a weakly dominant strategy [1]_.

Two cautions. First, auctions held on the same day (by the same seller,
with the same crowd) have similar outcomes, so the effective sample size
is closer to the number of days than to the number of lots. Pass the day
or session as ``groups``: the minimum-sample checks count groups, and the
interval of the share of contested lots is cluster-robust [3]_. Second,
the observed prices are what lots cleared at *without* the buyer. A newcomer
must outbid the winner, whose willingness to pay was at least the price
paid (the winner of an uncontested lot would have bid against the
newcomer, too). The win probabilities here are therefore an upper bound and
the expected prices a lower bound, the more so the more often the same
bidders return. Uninformed bidders also overpay at real-estate auctions
[4]_: a premium over the start is not evidence that the start was too low.

Functions
---------
premium_distribution
    Fit the premium distribution from closed auctions (start, final),
    empirical or with a lognormal tail.
win_probability
    Probability that a bid would have cleared.
sufficient_bid
    The bid that would have won in a given share of closed auctions.
expected_purchase_price
    Expected clearing price, given that it does not exceed a maximum.
expected_auction_npv
    Expected net present value of bidding up to a maximum price.

References
----------
.. [1] V. Krishna, *Auction Theory*, 2nd ed. (Academic Press, 2010),
   ch. 2, "Private Value Auctions: A First Look" (English auctions and
   reserve prices), https://doi.org/10.1016/C2009-0-22474-3
.. [2] R. J. Hyndman and Y. Fan, "Sample Quantiles in Statistical
   Packages", *The American Statistician* 50(4), 1996, pp. 361-365,
   https://doi.org/10.1080/00031305.1996.10473566
.. [3] A. C. Cameron and D. L. Miller, "A Practitioner's Guide to
   Cluster-Robust Inference", *Journal of Human Resources* 50(2), 2015,
   pp. 317-372, https://doi.org/10.3368/jhr.50.2.317
.. [4] O. Ashenfelter and D. Genesove, "Testing for Price Anomalies in Real
   Estate Auctions", NBER Working Paper 4036 (1992),
   https://doi.org/10.3386/w4036
"""

from __future__ import annotations

import dataclasses
import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats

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

__all__ = [
    "MIN_GROUPS",
    "MIN_OBSERVATIONS",
    "PremiumDistributionResult",
    "expected_auction_npv",
    "expected_purchase_price",
    "premium_distribution",
    "sufficient_bid",
    "win_probability",
]

#: Fewest closed auctions to fit on. A floor, not a standard: with 20
#: observations the 80 % quantile rests on the four largest premia, and
#: fewer leave the upper quantiles to one or two lots.
MIN_OBSERVATIONS: int = 20

#: Fewest groups (auction days or sessions) to fit on. A floor, not a
#: standard: with G groups the cluster-robust interval has G - 1 degrees of
#: freedom, and Cameron and Miller (2015, section VI) show that even a few
#: dozen clusters can be too few for reliable inference, so results near
#: the floor are indicative only.
MIN_GROUPS: int = 5

_DEFAULT_QUANTILES = (0.5, 0.8, 0.9, 0.95)
_METHODS = ("empirical", "lognormal")
# A bid equal to a clearing price within floating-point rounding clears it.
_RELATIVE_SLACK = 1e-12


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class PremiumDistributionResult(Result):
    r"""Distribution of the premium of the clearing price over the start.

    The premium of a closed auction is ``final / start - 1``. Premia at or
    below ``tolerance`` count as zero: the lot sold at the start.

    Attributes
    ----------
    method : str
        ``"empirical"``, or ``"lognormal"`` when the positive premia follow
        a fitted lognormal distribution.
    n_observations : int
        Closed auctions used.
    n_excluded : int
        Auctions dropped because the start or the final price is missing,
        zero or negative.
    n_groups : int
        Distinct groups (auction days or sessions) among the auctions used;
        auctions without a group label form one group together.
    share_at_start : float
        Share of auctions that cleared at the start, the point mass at zero
        premium.
    share_above_start : float
        ``1 - share_at_start``, the share of contested auctions.
    share_above_start_standard_error : float
        Cluster-robust standard error of ``share_above_start``.
    share_above_start_lower, share_above_start_upper : float
        Confidence interval of ``share_above_start`` (Student's t with
        ``n_groups - 1`` degrees of freedom, clipped to [0, 1]).
    confidence : float
        Confidence level of the interval.
    mean_premium : float
        Mean premium over all auctions, zeros included. It describes no
        actual outcome; it is what the expected purchase price needs.
    mean_premium_when_contested, median_premium_when_contested : float
        Mean and median of the positive premia (observed, whatever the
        method).
    quantiles : pandas.Series
        Premium quantiles under ``method``, indexed by the probability.
    premiums : numpy.ndarray
        All premia, sorted, with those at or below ``tolerance`` set to 0.
        Read-only.
    tolerance : float
        Premium up to which a lot counts as sold at the start.
    lognormal_mu, lognormal_sigma : float
        Maximum-likelihood mean and standard deviation of the logarithm of
        the positive premia; ``nan`` for the empirical method.
    """

    method: str
    n_observations: int
    n_excluded: int
    n_groups: int
    share_at_start: float
    share_above_start: float
    share_above_start_standard_error: float
    share_above_start_lower: float
    share_above_start_upper: float
    confidence: float
    mean_premium: float
    mean_premium_when_contested: float
    median_premium_when_contested: float
    quantiles: pd.Series
    premiums: np.ndarray
    tolerance: float
    lognormal_mu: float
    lognormal_sigma: float


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _check_int(x: Any, name: str, minimum: int) -> int:
    if isinstance(x, bool) or not isinstance(x, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {x!r}")
    if x < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {x}")
    return int(x)


def _check_unit_open(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        raise TypeError(f"{name} must be a number; got {x!r}")
    if not 0.0 < float(x) < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1; got {x}")
    return float(x)


def _check_distribution(dist: Any) -> PremiumDistributionResult:
    if not isinstance(dist, PremiumDistributionResult):
        raise TypeError(
            "premium_distribution must be a PremiumDistributionResult returned by "
            f"premium_distribution(); got {type(dist).__name__}"
        )
    return dist


def _as_vector(x: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a sequence of numbers") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {arr.shape}")
    return arr


def _group_codes(groups: Any, reference: pd.Index | None, n: int) -> np.ndarray:
    """Integer codes of the groups; missing labels share one code."""
    if groups is None:
        return np.arange(n)
    if isinstance(groups, pd.Series) and reference is not None:
        groups = groups.reindex(reference)
    labels = pd.Series(np.asarray(groups, dtype=object).reshape(-1))
    if labels.size != n:
        raise ValueError(
            f"groups must have one label per auction; got {labels.size} labels "
            f"for {n} auctions"
        )
    codes, _ = pd.factorize(labels, use_na_sentinel=True)
    return np.where(codes < 0, codes.max(initial=-1) + 1, codes)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _share_interval(
    contested: np.ndarray, codes: np.ndarray, confidence: float
) -> tuple[float, float, float]:
    """Cluster-robust (CR1) standard error and t interval of a share."""
    n = contested.size
    p = float(contested.mean())
    _, inverse = np.unique(codes, return_inverse=True)
    g = int(inverse.max()) + 1
    counts = np.bincount(inverse).astype(np.float64)
    hits = np.bincount(inverse, weights=contested.astype(np.float64))
    if g < 2:
        return math.nan, math.nan, math.nan
    var = g / (g - 1) * float(np.sum((hits - p * counts) ** 2)) / n**2
    se = math.sqrt(var)
    t = float(stats.t.ppf(0.5 + confidence / 2.0, g - 1))
    return se, max(0.0, p - t * se), min(1.0, p + t * se)


def _empty_result(
    method: str,
    n: int,
    n_excluded: int,
    n_groups: int,
    confidence: float,
    quantiles: np.ndarray,
    tolerance: float,
) -> PremiumDistributionResult:
    nan = math.nan
    premiums = np.empty(0)
    premiums.flags.writeable = False
    return PremiumDistributionResult(
        method=method,
        n_observations=n,
        n_excluded=n_excluded,
        n_groups=n_groups,
        share_at_start=nan,
        share_above_start=nan,
        share_above_start_standard_error=nan,
        share_above_start_lower=nan,
        share_above_start_upper=nan,
        confidence=confidence,
        mean_premium=nan,
        mean_premium_when_contested=nan,
        median_premium_when_contested=nan,
        quantiles=pd.Series(
            np.nan,
            index=pd.Index(quantiles, name="probability"),
            name="premium",
        ),
        premiums=premiums,
        tolerance=tolerance,
        lognormal_mu=nan,
        lognormal_sigma=nan,
    )


def premium_distribution(
    start: Any,
    final: Any,
    *,
    groups: Any = None,
    method: str = "empirical",
    tolerance: float = 0.001,
    min_observations: int = MIN_OBSERVATIONS,
    min_groups: int = MIN_GROUPS,
    quantiles: Sequence[float] = _DEFAULT_QUANTILES,
    confidence: float = 0.95,
) -> PremiumDistributionResult:
    r"""Fit the distribution of auction premia from closed auctions.

    *An addition to the book.* The premium of a closed auction is
    ``final / start - 1``. The fit keeps the two parts of its distribution
    apart: the share of auctions that cleared at the start (a point mass at
    zero, the lots with a single bidder) and the distribution of the
    positive premia of contested lots, either as observed or as a lognormal
    fitted to them.

    Auctions with a missing, zero or negative start or final price are
    dropped and counted. A final price below the start (a data error, or a
    descending format) counts as sold at the start.

    Parameters
    ----------
    start : array_like or pandas.Series
        Starting (reserve) prices of closed auctions.
    final : array_like or pandas.Series
        Clearing prices of the same auctions, in the same currency. Series
        are paired by label.
    groups : array_like or pandas.Series, optional
        Auction day or session of each auction. Outcomes of one day are
        alike, so the minimum-sample check counts groups and the interval of
        the contested share is cluster-robust. Auctions without a label form
        one group together, so that undated auctions cannot inflate the
        number of days. Without ``groups`` every auction is its own group.
    method : {"empirical", "lognormal"}, default "empirical"
        Distribution of the positive premia: the observed premia, or a
        lognormal fitted to them by maximum likelihood (smooth quantiles
        and a tail beyond the largest observed premium).
    tolerance : float, default 0.001
        Premium up to which a lot counts as sold at the start: prices are
        often rounded, and 0.04 % over the start is rounding, not bidding.
        Pass 0 for exact comparison.
    min_observations : int, default 20
        Fewest usable auctions (:data:`MIN_OBSERVATIONS`).
    min_groups : int, default 5
        Fewest groups among them (:data:`MIN_GROUPS`).
    quantiles : sequence of float, default (0.5, 0.8, 0.9, 0.95)
        Probabilities for the ``quantiles`` table, each strictly between 0
        and 1.
    confidence : float, default 0.95
        Confidence level of the interval of the contested share.

    Returns
    -------
    PremiumDistributionResult
        Counts, the shares at and above the start with an interval, mean
        and median premia, premium quantiles, the sorted premia and the
        lognormal parameters.

    Raises
    ------
    ValueError
        If the inputs differ in length or are not one-dimensional, an option
        is out of range, or - under the default ``invalid="raise"`` policy -
        there are fewer usable auctions than ``min_observations``, fewer
        groups than ``min_groups``, or (lognormal) fewer than two distinct
        positive premia. Under the ``"nan"`` and ``"warn"`` policies the
        result then holds the counts and ``nan`` elsewhere, and the
        functions that take it return ``nan``.
    TypeError
        If the inputs are not numeric or an integer option is not an
        integer.

    See Also
    --------
    win_probability : Probability that a bid would have cleared.
    sufficient_bid : The bid that would have won in a given share.

    Notes
    -----
    With :math:`s` the share at the start and :math:`F_+` the distribution
    of positive premia, the premium :math:`P` has distribution

    .. math::

        F(x) = P(P \le x) = s + (1 - s)\,F_+(x), \qquad x \ge 0,

    and :math:`F(x) = 0` for :math:`x < 0`. Empirically :math:`F` is the
    share of closed auctions with premium at most :math:`x`; its quantiles
    are the inverse (Hyndman and Fan's type 1 [2]_), the smallest observed
    premium with at least the given share at or below it. The lognormal
    tail is :math:`F_+(x) = \Phi((\ln x - \mu)/\sigma)`.

    The interval of the contested share :math:`\hat p = \sum_g a_g / N`
    (:math:`a_g` contested auctions of :math:`n_g` in group :math:`g`) uses
    the cluster-robust variance with the small-sample factor of Cameron and
    Miller [3]_,

    .. math::

        \widehat{\operatorname{Var}}(\hat p) = \frac{G}{G - 1}
        \frac{\sum_g (a_g - \hat p\, n_g)^2}{N^2},

    and Student's t with :math:`G - 1` degrees of freedom. With one auction
    per group it reduces to :math:`\hat p (1 - \hat p)/(N - 1)`.

    References
    ----------
    .. [1] V. Krishna, *Auction Theory*, 2nd ed. (Academic Press, 2010),
       ch. 2, https://doi.org/10.1016/C2009-0-22474-3
    .. [2] R. J. Hyndman and Y. Fan, "Sample Quantiles in Statistical
       Packages", *The American Statistician* 50(4), 1996, pp. 361-365,
       https://doi.org/10.1080/00031305.1996.10473566
    .. [3] A. C. Cameron and D. L. Miller, "A Practitioner's Guide to
       Cluster-Robust Inference", *Journal of Human Resources* 50(2), 2015,
       pp. 317-372, https://doi.org/10.3368/jhr.50.2.317

    Examples
    --------
    Twenty closed auctions on ten days: twelve lots sold at the start, the
    others went 10 % to 80 % above it.

    >>> from investval.auctions import premium_distribution
    >>> start = [100.0] * 20
    >>> final = [100.0] * 12 + [110, 120, 130, 140, 150, 160, 170, 180]
    >>> days = [i % 10 for i in range(20)]
    >>> dist = premium_distribution(start, final, groups=days)
    >>> dist.share_at_start, round(dist.mean_premium_when_contested, 2)
    (0.6, 0.45)
    >>> dist.quantiles
    probability
    0.50    0.0
    0.80    0.4
    0.90    0.6
    0.95    0.7
    Name: premium, dtype: float64
    """
    check_option(method, "method", _METHODS)
    n_min = _check_int(min_observations, "min_observations", 2)
    g_min = _check_int(min_groups, "min_groups", 2)
    c = _check_unit_open(confidence, "confidence")
    if isinstance(tolerance, bool) or not isinstance(tolerance, numbers.Real):
        raise TypeError(f"tolerance must be a number; got {tolerance!r}")
    if not (math.isfinite(float(tolerance)) and float(tolerance) >= 0.0):
        raise ValueError(f"tolerance must be a non-negative number; got {tolerance}")
    tol = float(tolerance)
    qs = np.asarray(quantiles, dtype=np.float64).reshape(-1)
    if qs.size == 0 or np.any(~((qs > 0) & (qs < 1))):
        raise ValueError("quantiles must lie strictly between 0 and 1")

    s_in, f_in = prepare(start, final, names=("start", "final"))
    reference = s_in.index if isinstance(s_in, pd.Series) else None
    s = _as_vector(s_in, "start")
    f = _as_vector(f_in, "final")
    if s.shape != f.shape:
        raise ValueError(
            "start and final must have the same number of auctions; got "
            f"{s.size} and {f.size}"
        )
    codes_all = _group_codes(groups, reference, s.size)
    keep = np.isfinite(s) & np.isfinite(f) & (s > 0) & (f > 0)
    n_excluded = int(s.size - keep.sum())
    s, f, codes = s[keep], f[keep], codes_all[keep]
    n = int(s.size)
    n_groups = int(np.unique(codes).size)

    def refuse() -> PremiumDistributionResult:
        return _empty_result(method, n, n_excluded, n_groups, c, qs, tol)

    if (
        domain_check(
            n < n_min,
            f"premium_distribution needs at least {n_min} usable observations "
            f"(closed auctions); got {n}",
        )
        is not None
    ):
        return refuse()
    if (
        domain_check(
            n_groups < g_min,
            f"premium_distribution needs auctions from at least {g_min} groups "
            f"(auction days or sessions); got {n_groups}: outcomes of one day "
            "are alike, so many lots from few days are few observations",
        )
        is not None
    ):
        return refuse()

    premia = f / s - 1.0
    contested = premia > tol
    premia = np.where(contested, premia, 0.0)
    positive = premia[contested]
    share_at_start = 1.0 - float(contested.mean())

    mu = sigma = math.nan
    if method == "lognormal":
        logs = np.log(positive)
        if (
            domain_check(
                logs.size < 2 or float(np.ptp(logs)) == 0.0,
                "the lognormal method needs at least two distinct positive premia",
            )
            is not None
        ):
            return refuse()
        mu, sigma = float(logs.mean()), float(logs.std())

    order = np.sort(premia)
    order.flags.writeable = False
    se, lo, hi = _share_interval(contested, codes, c)
    if method == "lognormal":
        mean_premium = (1.0 - share_at_start) * math.exp(mu + sigma**2 / 2.0)
    else:
        mean_premium = float(premia.mean())

    dist = PremiumDistributionResult(
        method=method,
        n_observations=n,
        n_excluded=n_excluded,
        n_groups=n_groups,
        share_at_start=share_at_start,
        share_above_start=1.0 - share_at_start,
        share_above_start_standard_error=se,
        share_above_start_lower=lo,
        share_above_start_upper=hi,
        confidence=c,
        mean_premium=mean_premium,
        mean_premium_when_contested=(
            float(positive.mean()) if positive.size else math.nan
        ),
        median_premium_when_contested=(
            float(np.median(positive)) if positive.size else math.nan
        ),
        quantiles=pd.Series(np.nan, index=pd.Index(qs, name="probability")),
        premiums=order,
        tolerance=tol,
        lognormal_mu=mu,
        lognormal_sigma=sigma,
    )
    table = pd.Series(
        _premium_quantile(dist, qs),
        index=pd.Index(qs, name="probability"),
        name="premium",
    )
    return dataclasses.replace(dist, quantiles=table)


# ---------------------------------------------------------------------------
# Distribution functions on raw arrays
# ---------------------------------------------------------------------------


def _is_empty(dist: PremiumDistributionResult) -> bool:
    return dist.premiums.size == 0


def _cdf(dist: PremiumDistributionResult, x: np.ndarray) -> np.ndarray:
    """P(premium <= x), nan where x is nan."""
    x = np.asarray(x, dtype=np.float64)
    if _is_empty(dist):
        return np.full(x.shape, np.nan)
    slack = x + _RELATIVE_SLACK * (1.0 + np.abs(x))
    if dist.method == "empirical":
        counts = np.searchsorted(
            dist.premiums, np.where(np.isnan(x), 0.0, slack), "right"
        )
        out = counts / dist.premiums.size
    else:
        s = dist.share_at_start
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(np.where(slack > 0, slack, 1.0)) - dist.lognormal_mu) / (
                dist.lognormal_sigma
            )
        tail = np.where(slack > 0, special.ndtr(z), 0.0)
        out = np.where(slack >= 0, s + (1.0 - s) * tail, 0.0)
    return np.where(np.isnan(x), np.nan, out)


def _partial_mean(dist: PremiumDistributionResult, x: np.ndarray) -> np.ndarray:
    """E[premium * 1{premium <= x}], nan where x is nan."""
    x = np.asarray(x, dtype=np.float64)
    if _is_empty(dist):
        return np.full(x.shape, np.nan)
    slack = x + _RELATIVE_SLACK * (1.0 + np.abs(x))
    if dist.method == "empirical":
        cumulative = np.concatenate([[0.0], np.cumsum(dist.premiums)])
        counts = np.searchsorted(
            dist.premiums, np.where(np.isnan(x), 0.0, slack), "right"
        )
        out = cumulative[counts] / dist.premiums.size
    else:
        s, mu, sigma = dist.share_at_start, dist.lognormal_mu, dist.lognormal_sigma
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(np.where(slack > 0, slack, 1.0)) - mu - sigma**2) / sigma
        part = math.exp(mu + sigma**2 / 2.0) * special.ndtr(z)
        out = np.where(slack > 0, (1.0 - s) * part, 0.0)
    return np.where(np.isnan(x), np.nan, out)


def _premium_quantile(dist: PremiumDistributionResult, q: np.ndarray) -> np.ndarray:
    """Smallest premium with P(premium <= x) >= q, for 0 < q < 1."""
    q = np.asarray(q, dtype=np.float64)
    if _is_empty(dist):
        return np.full(q.shape, np.nan)
    if dist.method == "empirical":
        n = dist.premiums.size
        # ceil(q n) without being misled by rounding (0.8 * 20 = 16.000...04).
        k = np.ceil(np.round(np.where(np.isnan(q), 0.5, q) * n, 9)).astype(int)
        out = dist.premiums[np.clip(k, 1, n) - 1]
    else:
        s = dist.share_at_start
        with np.errstate(divide="ignore", invalid="ignore"):
            inner = (q - s) / (1.0 - s)
            z = special.ndtri(np.clip(inner, 0.0, 1.0))
            tail = np.exp(dist.lognormal_mu + dist.lognormal_sigma * z)
        out = np.where(q <= s, 0.0, tail)
    return np.where(np.isnan(q), np.nan, out)


def _prices_mask(*pairs: tuple[Any, str]) -> Any:
    masks = [
        domain_check(x <= 0, f"{name} must be positive")
        for x, name in pairs
        if x is not None
    ]
    return combine_masks(*masks)


def _premium_of(price: Any, start: Any) -> Any:
    with np.errstate(divide="ignore", invalid="ignore"):
        return price / start - 1.0


def _finish(out: np.ndarray, template: Any, mask: Any) -> Any:
    return finalize(apply_mask(wrap_like(out, template), mask))


# ---------------------------------------------------------------------------
# Public formulas
# ---------------------------------------------------------------------------


def win_probability(
    bid: FloatLike, start: FloatLike, premium_distribution: PremiumDistributionResult
) -> Any:
    r"""Probability that a bid would have cleared a closed auction.

    *An addition to the book.* The share of closed auctions whose clearing
    price, scaled to this lot's start, was at most ``bid``:
    :math:`W(b) = F(b / S - 1)`. A bid at the start wins the uncontested
    share; a bid below the start wins nothing.

    It answers "how often would this much have been enough", not "will I
    win": the clearing prices were set without this buyer, and the winner
    of each closed auction was willing to pay at least what they paid. Read
    the result as an upper bound.

    Parameters
    ----------
    bid : float, array_like or pandas object
        The most the buyer will pay.
    start : float, array_like or pandas object
        Starting price of the lot, in the same currency.
    premium_distribution : PremiumDistributionResult
        Fitted distribution (:func:`premium_distribution`).

    Returns
    -------
    float, ndarray or pandas object
        Probability between 0 and 1, same kind as the inputs; ``nan`` where
        a price is missing or the distribution could not be fitted.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if ``bid`` or
        ``start`` is not positive.
    TypeError
        If ``premium_distribution`` is not a fitted distribution.

    See Also
    --------
    sufficient_bid : The inverse: the bid that wins a given share.

    Examples
    --------
    >>> from investval.auctions import premium_distribution, win_probability
    >>> start = [100.0] * 20
    >>> final = [100.0] * 12 + [110, 120, 130, 140, 150, 160, 170, 180]
    >>> dist = premium_distribution(start, final, groups=[i % 10 for i in range(20)])
    >>> win_probability(100.0, 100.0, dist)
    0.6
    >>> win_probability([1.0e6, 1.3e6, 2.0e6], 1.0e6, dist)
    array([0.6 , 0.75, 1.  ])
    """
    dist = _check_distribution(premium_distribution)
    b, s = prepare(bid, start, names=("bid", "start"))
    mask = _prices_mask((b, "bid"), (s, "start"))
    x = _premium_of(b, s)
    return _finish(_cdf(dist, np.asarray(x, dtype=np.float64)), x, mask)


def sufficient_bid(
    start: FloatLike,
    premium_distribution: PremiumDistributionResult,
    probability: FloatLike = 0.8,
) -> Any:
    r"""The bid that would have won in a given share of closed auctions.

    *An addition to the book.* The smallest bid :math:`b` with
    :math:`W(b) \ge q`: the start times one plus the :math:`q`-quantile of
    the premium. Below the uncontested share the answer is the start
    itself. It is the number to take to an auction "to be safe in four
    cases out of five", which the mean premium is not.

    Parameters
    ----------
    start : float, array_like or pandas object
        Starting price of the lot.
    premium_distribution : PremiumDistributionResult
        Fitted distribution (:func:`premium_distribution`).
    probability : float, array_like or pandas object, default 0.8
        Share of closed auctions the bid should have won, strictly between
        0 and 1. The default is a buyer's choice, not a standard; the
        empirical distribution cannot promise a share of one, and the
        lognormal tail would ask for an infinite bid.

    Returns
    -------
    float, ndarray or pandas object
        The bid, in the currency of ``start``; inputs broadcast.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if ``start`` is not
        positive or ``probability`` is outside (0, 1).
    TypeError
        If ``premium_distribution`` is not a fitted distribution.

    See Also
    --------
    win_probability : The probability for a given bid.

    Notes
    -----
    The empirical quantile is the inverse of the empirical distribution
    (Hyndman and Fan's type 1), so ``win_probability(sufficient_bid(q))``
    is at least ``q`` and any smaller observed premium wins less.

    Examples
    --------
    >>> from investval.auctions import premium_distribution, sufficient_bid
    >>> start = [100.0] * 20
    >>> final = [100.0] * 12 + [110, 120, 130, 140, 150, 160, 170, 180]
    >>> dist = premium_distribution(start, final, groups=[i % 10 for i in range(20)])
    >>> sufficient_bid(1.0e6, dist)
    1400000.0
    >>> sufficient_bid(1.0e6, dist, probability=[0.5, 0.9])
    array([1000000., 1600000.])
    """
    dist = _check_distribution(premium_distribution)
    s, q = prepare(start, probability, names=("start", "probability"))
    mask = combine_masks(
        _prices_mask((s, "start")),
        domain_check(
            (q <= 0) | (q >= 1), "probability must lie strictly between 0 and 1"
        ),
    )
    q_arr = np.asarray(q, dtype=np.float64)
    q_safe = np.where((q_arr > 0) & (q_arr < 1), q_arr, np.nan)
    with np.errstate(invalid="ignore"):
        template = s * (1.0 + q * 0.0)
    premium = _premium_quantile(dist, q_safe)
    out = np.asarray(template, dtype=np.float64) * (1.0 + premium)
    return _finish(out, template, mask)


def expected_purchase_price(
    start: FloatLike,
    premium_distribution: PremiumDistributionResult,
    *,
    max_price: FloatLike | None = None,
) -> Any:
    r"""Expected clearing price, given that it does not exceed a maximum.

    *An addition to the book.* :math:`E[C \mid C \le m]` with
    :math:`C = S (1 + P)`: what the lots a buyer wins cost on average when
    they will not pay more than :math:`m`. Without ``max_price`` it is the
    unconditional expectation :math:`S (1 + E[P])`.

    The expectation is the right input for a budget over many lots, and
    the wrong one for a single lot, whose price is either the start or
    well above it; for that use :func:`sufficient_bid`.

    Parameters
    ----------
    start : float, array_like or pandas object
        Starting price of the lot.
    premium_distribution : PremiumDistributionResult
        Fitted distribution (:func:`premium_distribution`).
    max_price : float, array_like or pandas object, optional
        The most the buyer will pay. ``None`` (default) for no limit.

    Returns
    -------
    float, ndarray or pandas object
        Expected price of the lots won; inputs broadcast.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if ``start`` or
        ``max_price`` is not positive, or no closed auction cleared at or
        below ``max_price`` (the conditional expectation is undefined).
    TypeError
        If ``premium_distribution`` is not a fitted distribution.

    See Also
    --------
    expected_auction_npv : What buying at this price earns.

    Examples
    --------
    >>> from investval.auctions import expected_purchase_price, premium_distribution
    >>> start = [100.0] * 20
    >>> final = [100.0] * 12 + [110, 120, 130, 140, 150, 160, 170, 180]
    >>> dist = premium_distribution(start, final, groups=[i % 10 for i in range(20)])
    >>> expected_purchase_price(1.0e6, dist)
    1180000.0
    >>> round(expected_purchase_price(1.0e6, dist, max_price=1.3e6))
    1040000
    """
    dist = _check_distribution(premium_distribution)
    s, m = prepare(start, max_price, names=("start", "max_price"))
    mask = _prices_mask((s, "start"), (m, "max_price"))
    if m is None:
        template = s
        x = np.full(np.shape(np.asarray(s)), np.inf)
    else:
        template = _premium_of(m, s)
        x = np.asarray(template, dtype=np.float64)
    w = _cdf(dist, x)
    part = _partial_mean(dist, x)
    s_arr = np.broadcast_to(np.asarray(s, dtype=np.float64), np.shape(w))
    never = np.asarray(np.nan_to_num(w, nan=1.0) == 0.0)
    if m is not None:
        never &= np.asarray(m > 0) & np.asarray(s > 0)
    mask = combine_masks(
        mask,
        domain_check(
            never,
            "no closed auction cleared at or below max_price; the expected "
            "price of a lot won is undefined",
        ),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        out = s_arr * (w + part) / w
    return _finish(out, template, mask)


def expected_auction_npv(
    value: FloatLike,
    start: FloatLike,
    premium_distribution: PremiumDistributionResult,
    *,
    max_price: FloatLike | None = None,
) -> Any:
    r"""Expected net present value of bidding up to a maximum price.

    *An addition to the book.* A buyer to whom the asset is worth
    :math:`V` (a discounted cash flow value, or a reservation price such as
    :func:`investval.real_estate.reservation_price`) bids up to :math:`m`.
    They win when the clearing price :math:`C` is at most :math:`m`, pay
    :math:`C` and earn :math:`V - C`; otherwise they earn nothing:

    .. math::

        E[\text{NPV}] = E\big[(V - C)\,\mathbf 1\{C \le m\}\big]
        = V\,W(m) - E\big[C\,\mathbf 1\{C \le m\}\big].

    Ranking lots by :math:`V - S`, the NPV at the start, overstates this:
    contested lots cost more, and the lots above the maximum are lost.
    The expectation is largest at :math:`m = V`, bidding up to the value.

    Parameters
    ----------
    value : float, array_like or pandas object
        Value of the asset to the buyer, in the currency of the prices.
    start : float, array_like or pandas object
        Starting price of the lot.
    premium_distribution : PremiumDistributionResult
        Fitted distribution (:func:`premium_distribution`).
    max_price : float, array_like or pandas object, optional
        The most the buyer will pay. ``None`` (default) for no limit, which
        gives :math:`V - S (1 + E[P])`.

    Returns
    -------
    float, ndarray or pandas object
        Expected NPV per lot bid on; inputs broadcast.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if ``start`` or
        ``max_price`` is not positive.
    TypeError
        If ``premium_distribution`` is not a fitted distribution.

    See Also
    --------
    expected_purchase_price : Expected price of the lots won.
    win_probability : The share of lots won, :math:`W(m)`.

    Notes
    -----
    The clearing prices come from auctions held without this buyer, so
    :math:`W(m)` is optimistic and the prices paid on winning are
    understated (see the module notes); the overstatement of the naive
    :math:`V - S` is a lower bound.

    Examples
    --------
    A lot that starts at 1,000,000 and is worth 1,500,000 to the buyer
    promises 500,000 at the start. Bidding up to its value earns 350,000 on
    average, and refusing to pay more than the start earns 300,000:

    >>> from investval.auctions import expected_auction_npv, premium_distribution
    >>> start = [100.0] * 20
    >>> final = [100.0] * 12 + [110, 120, 130, 140, 150, 160, 170, 180]
    >>> dist = premium_distribution(start, final, groups=[i % 10 for i in range(20)])
    >>> round(expected_auction_npv(1.5e6, 1.0e6, dist, max_price=1.5e6))
    350000
    >>> round(expected_auction_npv(1.5e6, 1.0e6, dist, max_price=1.0e6))
    300000
    """
    dist = _check_distribution(premium_distribution)
    v, s, m = prepare(value, start, max_price, names=("value", "start", "max_price"))
    mask = _prices_mask((s, "start"), (m, "max_price"))
    with np.errstate(invalid="ignore"):
        if m is None:
            template = v + s * 0.0
            x = np.full(np.shape(np.asarray(template)), np.inf)
        else:
            template = v + _premium_of(m, s) * 0.0
            x = np.broadcast_to(
                np.asarray(_premium_of(m, s), dtype=np.float64),
                np.shape(np.asarray(template)),
            )
    w = _cdf(dist, x)
    part = _partial_mean(dist, x)
    shape = np.shape(w)
    v_arr = np.broadcast_to(np.asarray(v, dtype=np.float64), shape)
    s_arr = np.broadcast_to(np.asarray(s, dtype=np.float64), shape)
    out = v_arr * w - s_arr * (w + part)
    return _finish(out, template, mask)
