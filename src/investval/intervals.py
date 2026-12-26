r"""Conformal prediction intervals for value estimates.

*An addition to the book.* A valuation gives a number; a user also needs to
know how far from it the price may land. Split conformal prediction gives
such a range with a guarantee that needs no model of the error: if the
objects to value are exchangeable with a calibration set of objects whose
outcome is known, an interval built from the calibration errors covers the
outcome with probability at least :math:`1 - \alpha` [1]_ [2]_.

The error is measured as the log ratio
:math:`e = \ln(\text{actual} / \text{estimate})`: valuation errors are
proportional to the value, and on the log scale a +20 % and a -17 %
miss weigh the same. The interval is then
:math:`[\hat v\, e^{q_{lo}},\ \hat v\, e^{q_{hi}}]`.

* :func:`conformal_quantiles` - the finite-sample quantiles of calibration
  scores (equal tails or symmetric);
* :class:`ConformalRegressor` - a scikit-learn style wrapper: ``fit`` on
  calibration data, ``predict(X, alpha=...)``. Three variants, combinable:
  plain split conformal; *Mondrian* (``groups``), a separate calibration
  per group so that each group, not just the whole sample, gets its
  coverage [1]_; *normalized* (``spread``), errors divided by a scale
  :math:`\sigma = a + b \cdot spread` learnt from a per-object dispersion
  such as the spread of the comparables behind an estimate, so that the
  interval is narrow where the evidence agrees and wide where it does not
  [3]_ [4]_;
* :func:`winkler_score` and :func:`interval_coverage` - how good an interval
  is: coverage, overall and per group, and the Winkler interval score that
  rewards narrow intervals and penalises misses [5]_ [6]_.

The guarantee is marginal and needs exchangeability. Calibrate on objects
like those you will value, from the same period: with prices that drift,
calibrate on the past and check coverage on later data, never the reverse.

References
----------
.. [1] V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a
   Random World* (Springer, 2005), ch. 2 and 4 (inductive and Mondrian
   conformal predictors), https://doi.org/10.1007/b106715
.. [2] J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani and L. Wasserman,
   "Distribution-Free Predictive Inference for Regression", *Journal of the
   American Statistical Association* 113(523), 2018, pp. 1094-1111,
   https://doi.org/10.1080/01621459.2017.1307116
.. [3] H. Papadopoulos, K. Proedrou, V. Vovk and A. Gammerman, "Inductive
   Confidence Machines for Regression", *ECML 2002*, LNCS 2430, pp. 345-356,
   https://doi.org/10.1007/3-540-36755-1_29
.. [4] H. Papadopoulos, V. Vovk and A. Gammerman, "Regression Conformal
   Prediction with Nearest Neighbours", *Journal of Artificial Intelligence
   Research* 40, 2011, pp. 815-840, https://doi.org/10.1613/jair.3198
.. [5] R. L. Winkler, "A Decision-Theoretic Approach to Interval
   Estimation", *Journal of the American Statistical Association* 67(337),
   1972, pp. 187-191, https://doi.org/10.1080/01621459.1972.10481224
.. [6] T. Gneiting and A. E. Raftery, "Strictly Proper Scoring Rules,
   Prediction, and Estimation", *Journal of the American Statistical
   Association* 102(477), 2007, pp. 359-378, section 6.2,
   https://doi.org/10.1198/016214506000001437
"""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np
import pandas as pd

from ._typing import FloatLike, RandomStateLike
from ._validation import (
    align_periods,
    apply_mask,
    check_option,
    check_random_state,
    domain_check,
    finalize,
    prepare,
)
from .base import BaseEstimator, RegressorMixin, check_is_fitted, clone

__all__ = [
    "ConformalRegressor",
    "conformal_quantiles",
    "interval_coverage",
    "winkler_score",
]


def _check_alpha(alpha: Any) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        raise TypeError(f"alpha must be a number; got {alpha!r}")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(
            f"alpha (the miscoverage rate) must lie strictly between 0 and 1; got {alpha}"
        )
    return float(alpha)


def _sorted_scores(scores: Any) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    return np.sort(s[~np.isnan(s)])


def _quantiles_sorted(s: np.ndarray, alpha: float, tails: str) -> tuple[float, float]:
    n = s.size
    if tails == "equal":
        # floor((alpha/2)(n+1)) scores may lie beyond each bound; with none
        # allowed, no finite bound keeps the guarantee.
        k = math.floor(alpha / 2.0 * (n + 1) + 1e-12)
        if k < 1:
            return -math.inf, math.inf
        return float(s[k - 1]), float(s[n - k])
    a = np.sort(np.abs(s))
    k = math.ceil((1.0 - alpha) * (n + 1) - 1e-12)
    if k > n:
        return -math.inf, math.inf
    q = float(a[k - 1])
    return -q, q


def conformal_quantiles(
    scores: Any, alpha: float, *, tails: str = "equal"
) -> tuple[float, float]:
    r"""Split conformal bounds from calibration scores.

    Given the scores (residuals) of :math:`n` calibration objects, returns
    the bounds that a new, exchangeable score falls within with probability
    at least :math:`1 - \alpha`. The bounds are order statistics with the
    finite-sample correction :math:`n + 1` in place of :math:`n`.

    Parameters
    ----------
    scores : array_like or pandas.Series
        Calibration scores, for example :math:`\ln(actual / estimate)`.
        Missing values are ignored.
    alpha : float
        Miscoverage rate: 0.2 for an 80 % interval.
    tails : {"equal", "symmetric"}, default "equal"
        ``"equal"`` puts at most :math:`\alpha/2` in each tail and allows an
        asymmetric interval (valuation errors are often skewed);
        ``"symmetric"`` uses the absolute scores and returns
        :math:`(-q, q)`.

    Returns
    -------
    tuple of float
        ``(lower, upper)``; ``(-inf, inf)`` when the calibration set is too
        small for the level (fewer than :math:`2/\alpha - 1` scores with equal
        tails).

    Raises
    ------
    ValueError
        If ``alpha`` lies outside (0, 1) or ``tails`` is unknown.

    Notes
    -----
    With the sorted scores :math:`s_{(1)} \le \dots \le s_{(n)}` and
    :math:`k = \lfloor (\alpha/2)(n+1) \rfloor`, the equal-tailed bounds are
    :math:`s_{(k)}` and :math:`s_{(n+1-k)}`; the symmetric bound is the
    :math:`\lceil (1-\alpha)(n+1) \rceil`-th smallest :math:`|s|`. Ties and
    the ``"equal"`` split make the coverage conservative: at least
    :math:`1 - 2k/(n+1) \ge 1 - \alpha`.

    References
    ----------
    .. [1] J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani and L. Wasserman,
       "Distribution-Free Predictive Inference for Regression", *JASA*
       113(523), 2018, section 2.2,
       https://doi.org/10.1080/01621459.2017.1307116

    Examples
    --------
    99 calibration scores, 80 % interval: the 10th smallest and the 10th
    largest.

    >>> import numpy as np
    >>> from investval.intervals import conformal_quantiles
    >>> conformal_quantiles(np.arange(1.0, 100.0), 0.2)
    (10.0, 90.0)
    """
    a = _check_alpha(alpha)
    check_option(tails, "tails", ("equal", "symmetric"))
    return _quantiles_sorted(_sorted_scores(scores), a, tails)


def winkler_score(
    actual: FloatLike, lower: FloatLike, upper: FloatLike, alpha: float
) -> Any:
    r"""Winkler interval score of a central :math:`(1-\alpha)` interval.

    The width of the interval plus a penalty of :math:`2/\alpha` per unit by
    which the outcome falls outside it. Lower is better; averaged over
    objects, it is minimised by the true :math:`\alpha/2` and
    :math:`1-\alpha/2` quantiles, so it ranks interval methods on width and
    coverage at once.

    Parameters
    ----------
    actual : float, array_like or pandas object
        Observed outcomes (on the scale of the bounds; for log-ratio
        intervals, :math:`\ln(actual / estimate)`).
    lower, upper : float, array_like or pandas object
        Bounds of the interval.
    alpha : float
        Miscoverage rate the interval was built for.

    Returns
    -------
    float, ndarray or pandas object
        The score of each outcome, broadcast over the inputs.

    Raises
    ------
    ValueError
        If ``alpha`` lies outside (0, 1), or - under the default
        ``invalid="raise"`` policy - a lower bound exceeds its upper bound.

    Notes
    -----
    .. math::

        S = (u - l) + \frac{2}{\alpha}(l - y)\,1\{y < l\}
            + \frac{2}{\alpha}(y - u)\,1\{y > u\}

    References
    ----------
    .. [1] R. L. Winkler, "A Decision-Theoretic Approach to Interval
       Estimation", *JASA* 67(337), 1972, pp. 187-191,
       https://doi.org/10.1080/01621459.1972.10481224
    .. [2] T. Gneiting and A. E. Raftery, "Strictly Proper Scoring Rules,
       Prediction, and Estimation", *JASA* 102(477), 2007, section 6.2.

    Examples
    --------
    An 80 % interval [1, 3]: an outcome inside scores the width, one 0.5
    below it adds 0.5 x 2 / 0.2 = 5.

    >>> from investval.intervals import winkler_score
    >>> winkler_score(2.0, 1.0, 3.0, 0.2), winkler_score(0.5, 1.0, 3.0, 0.2)
    (2.0, 7.0)
    """
    a = _check_alpha(alpha)
    y, lo, hi = prepare(actual, lower, upper, names=("actual", "lower", "upper"))
    mask = domain_check(lo > hi, "lower must not exceed upper")
    penalty = 2.0 / a
    with np.errstate(invalid="ignore"):
        below = np.maximum(lo - y, 0.0)
        above = np.maximum(y - hi, 0.0)
        result = (hi - lo) + penalty * below + penalty * above
    return finalize(apply_mask(result, mask))


def interval_coverage(
    actual: Any, lower: Any, upper: Any, *, groups: Any = None
) -> Any:
    """Share of outcomes inside their intervals, overall or per group.

    Objects without an interval (a missing bound) are left out, so the
    coverage describes the intervals that were given; count them separately.

    Parameters
    ----------
    actual : array_like or pandas.Series
        Observed outcomes.
    lower, upper : float, array_like or pandas.Series
        Bounds of the intervals, broadcast against ``actual``. Series are
        paired by label.
    groups : array_like or pandas.Series, optional
        Group label of each outcome; a Series is paired with a Series
        ``actual`` by label.

    Returns
    -------
    float or pandas.Series
        The coverage, or a Series of coverages indexed by group (sorted).

    Raises
    ------
    ValueError
        If ``groups`` does not have one label per outcome.

    Examples
    --------
    >>> from investval.intervals import interval_coverage
    >>> interval_coverage([1.0, 2.0, 3.0, 4.0], 1.5, 3.5)
    0.5
    >>> interval_coverage([1.0, 2.0, 3.0, 4.0], 1.5, 3.5, groups=["a", "a", "b", "b"])
    a    0.5
    b    0.5
    Name: coverage, dtype: float64
    """
    y, lo, hi = prepare(actual, lower, upper, names=("actual", "lower", "upper"))
    reference = y if isinstance(y, pd.Series) else None
    yv, lov, hiv = np.broadcast_arrays(
        *(np.asarray(v, dtype=np.float64) for v in (y, lo, hi))
    )
    yv, lov, hiv = yv.reshape(-1), lov.reshape(-1), hiv.reshape(-1)
    known = ~(np.isnan(lov) | np.isnan(hiv) | np.isnan(yv))
    inside = (yv >= lov) & (yv <= hiv)
    if groups is None:
        return float(inside[known].mean()) if known.any() else float("nan")
    labels = _labels(groups, reference, yv.size)
    frame = pd.DataFrame({"group": labels[known], "inside": inside[known]})
    return frame.groupby("group")["inside"].mean().rename("coverage").rename_axis(None)


def _labels(groups: Any, reference: pd.Series | None, n: int) -> np.ndarray:
    if isinstance(groups, pd.Series) and reference is not None:
        groups = align_periods(reference, groups, ("the data", "groups"))
    g = np.asarray(groups, dtype=object)
    if g.ndim != 1 or g.size != n:
        raise ValueError(
            f"groups must have one label per observation; got shape {g.shape} for {n}"
        )
    return g


def _take(x: Any, idx: np.ndarray) -> Any:
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x.iloc[idx]
    return np.asarray(x)[idx]


class ConformalRegressor(RegressorMixin, BaseEstimator):
    r"""Split conformal intervals on the log ratio of actual to estimate.

    *An addition to the book.* Wraps a value estimator - an investval or
    scikit-learn regressor, or none at all when the estimates are computed
    elsewhere (a median of comparables, an appraisal) - and learns from a
    calibration set how far the actual values fall from the estimates.
    ``predict(X, alpha=0.2)`` then returns the estimate and an 80 %
    interval around it.

    The calibration score of an object is
    :math:`e = \ln(actual / estimate)`. Passing ``groups`` to :meth:`fit`
    calibrates each group separately (Mondrian conformal prediction), so
    that each group - say, estimates from comparables in the same building
    versus from a wider neighbourhood - has its own coverage and not just
    the average one. Passing ``spread`` normalizes the score by a scale
    :math:`\sigma = \max(a + b \cdot spread, \sigma_{min})` fitted on a
    random part of the calibration set, by least squares of :math:`|e|`
    on ``spread``; the scores of the other part are :math:`e / \sigma`.

    Parameters
    ----------
    estimator : object, optional
        Value estimator with ``predict``. It must already be fitted on data
        other than the calibration set, unless ``calibration_size`` is set.
        ``None`` means that ``X`` is itself the estimate.
    calibration_size : float, optional
        Share of the data :meth:`fit` holds out for calibration; a clone of
        ``estimator`` is fitted on the rest. This makes the wrapper usable
        in cross-validation and pipelines. ``None`` (default) calibrates on
        all of the data passed to :meth:`fit`.
    min_samples : int, default 30
        Fewest calibration scores per group (and per part, with
        ``spread``); smaller groups get no interval (``nan``).
    tails : {"equal", "symmetric"}, default "equal"
        See :func:`conformal_quantiles`.
    scale_fraction : float, default 0.5
        With ``spread``: the share of each group's calibration data used to
        fit :math:`\sigma`; the rest gives the scores.
    scale_floor : float, default 0.25
        With ``spread``: :math:`\sigma_{min}` is this quantile of
        :math:`|e|` on the part that fits :math:`\sigma`, so that a small or
        negative fitted scale cannot shrink the interval to nothing.
        ``scale_fraction``, ``scale_floor`` and ``min_samples`` are the
        maintainers' choices, not published values (see the evidence
        register of the documentation).
    random_state : int, numpy.random.Generator or None, optional
        Seed of the random splits.

    Attributes
    ----------
    estimator_ : object or None
        The estimator used for prediction (``estimator`` itself, or its
        fitted clone with ``calibration_size``).
    calibration_scores_ : dict
        Sorted calibration scores by group (key ``None`` without groups).
    scale_ : dict
        ``(a, b, sigma_min)`` by group with ``spread``; empty otherwise.
    groups_ : ndarray or None
        Groups seen in calibration (Mondrian), ``None`` otherwise.
    mondrian_ : bool
        Whether :meth:`fit` received ``groups``.
    normalized_ : bool
        Whether :meth:`fit` received ``spread``.
    n_calibration_ : int
        Calibration objects used.
    n_excluded_ : int
        Calibration objects dropped: missing, zero or negative estimate or
        actual value, missing spread or group.

    See Also
    --------
    conformal_quantiles : The quantiles behind the interval.
    interval_coverage : Coverage of intervals on new data, per group.
    winkler_score : Width and misses in one score.

    Notes
    -----
    For a group with sorted scores and scale :math:`\sigma(x)`, the
    interval of an estimate :math:`\hat v` is
    :math:`[\hat v\, e^{q_{lo}\sigma(x)},\ \hat v\, e^{q_{hi}\sigma(x)}]`,
    :math:`(q_{lo}, q_{hi})` from :func:`conformal_quantiles`. The coverage
    guarantee holds per group, for new objects exchangeable with that
    group's calibration objects.

    The return convention of ``predict(X, alpha=...)`` - a pair of point
    predictions and intervals - follows the MAPIE library [3]_.

    References
    ----------
    .. [1] V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a
       Random World* (Springer, 2005), https://doi.org/10.1007/b106715
    .. [2] J. Lei et al., "Distribution-Free Predictive Inference for
       Regression", *JASA* 113(523), 2018,
       https://doi.org/10.1080/01621459.2017.1307116
    .. [3] V. Taquet, V. Blot, T. Morzadec, L. Lacombe and N. Brunel,
       "MAPIE: an open-source library for distribution-free uncertainty
       quantification", 2022, https://arxiv.org/abs/2207.12274

    Examples
    --------
    Estimates computed elsewhere, outcomes 20 % log-normal around them:

    >>> import numpy as np
    >>> from investval.intervals import ConformalRegressor, interval_coverage
    >>> rng = np.random.default_rng(0)
    >>> estimate = np.exp(rng.normal(12.0, 0.4, 4000))
    >>> actual = estimate * np.exp(rng.normal(0.0, 0.2, 4000))
    >>> model = ConformalRegressor().fit(estimate[:2000], actual[:2000])
    >>> point, bounds = model.predict(estimate[2000:], alpha=0.2)
    >>> bounds.shape
    (2000, 2)
    >>> round(interval_coverage(actual[2000:], bounds[:, 0], bounds[:, 1]), 2)
    0.8
    >>> np.round(bounds[0] / point[0], 3)
    array([0.783, 1.298])
    """

    def __init__(
        self,
        estimator: Any = None,
        *,
        calibration_size: float | None = None,
        min_samples: int = 30,
        tails: str = "equal",
        scale_fraction: float = 0.5,
        scale_floor: float = 0.25,
        random_state: RandomStateLike = None,
    ) -> None:
        self.estimator = estimator
        self.calibration_size = calibration_size
        self.min_samples = min_samples
        self.tails = tails
        self.scale_fraction = scale_fraction
        self.scale_floor = scale_floor
        self.random_state = random_state

    # -- estimates ---------------------------------------------------------

    def _estimate(self, estimator: Any, X: Any) -> Any:
        """Point estimates as a float, an array or a Series labelled like X."""
        if estimator is None:
            if isinstance(X, pd.DataFrame):
                if X.shape[1] != 1:
                    raise ValueError(
                        "without an estimator X must be the estimate itself: one "
                        f"column; got {X.shape[1]}"
                    )
                X = X.iloc[:, 0]
            if isinstance(X, pd.Series):
                return prepare(X, names=("estimate",))[0]
            values = np.asarray(X, dtype=np.float64)
            if values.ndim == 2 and values.shape[1] == 1:
                values = values[:, 0]
            if values.ndim > 1:
                raise ValueError(
                    "without an estimator X must be the estimate itself: one "
                    f"column; got shape {values.shape}"
                )
            return finalize(values)
        out = np.asarray(estimator.predict(X), dtype=np.float64)
        if out.ndim == 2 and out.shape[1] == 1:
            out = out[:, 0]
        if isinstance(X, (pd.Series, pd.DataFrame)) and out.ndim == 1:
            return pd.Series(out, index=X.index)
        return finalize(out)

    def _check_hyper(self) -> None:
        check_option(self.tails, "tails", ("equal", "symmetric"))
        m = self.min_samples
        if isinstance(m, bool) or not isinstance(m, numbers.Integral) or m < 1:
            raise ValueError(f"min_samples must be a positive integer; got {m!r}")
        if not 0.0 < float(self.scale_fraction) < 1.0:
            raise ValueError(
                f"scale_fraction must lie strictly between 0 and 1; got {self.scale_fraction}"
            )
        if not 0.0 <= float(self.scale_floor) <= 1.0:
            raise ValueError(f"scale_floor must lie in [0, 1]; got {self.scale_floor}")
        size = self.calibration_size
        if size is not None:
            if self.estimator is None:
                raise ValueError(
                    "calibration_size needs an estimator to fit on the rest of the data"
                )
            if not 0.0 < float(size) < 1.0:
                raise ValueError(
                    f"calibration_size must lie strictly between 0 and 1; got {size}"
                )

    # -- fit -----------------------------------------------------------------

    def fit(
        self, X: Any, y: Any, *, groups: Any = None, spread: Any = None
    ) -> ConformalRegressor:
        """Calibrate the intervals on objects with known outcomes.

        Parameters
        ----------
        X : array_like, pandas.Series or pandas.DataFrame
            Features for ``estimator``, or the estimates themselves when
            there is no estimator.
        y : array_like or pandas.Series
            Actual values (sale prices, rents) of the same objects. With
            pandas inputs, paired with the estimates by label.
        groups : array_like or pandas.Series, optional
            Group of each object, for Mondrian calibration.
        spread : array_like or pandas.Series, optional
            Dispersion behind each estimate, for normalized calibration.

        Returns
        -------
        self : ConformalRegressor
            The calibrated estimator.

        Raises
        ------
        ValueError
            If a hyper-parameter is out of range, ``X`` has several columns
            without an estimator, or the inputs differ in length.
        """
        self._check_hyper()
        rng = check_random_state(self.random_state)
        estimator = self.estimator
        if self.calibration_size is not None:
            n_all = len(y)
            order = rng.permutation(n_all)
            n_cal = math.ceil(float(self.calibration_size) * n_all)
            cal, train = np.sort(order[:n_cal]), np.sort(order[n_cal:])
            estimator = clone(self.estimator).fit(_take(X, train), _take(y, train))
            X, y = _take(X, cal), _take(y, cal)
            groups = None if groups is None else _take(groups, cal)
            spread = None if spread is None else _take(spread, cal)
        estimate = self._estimate(estimator, X)
        est = np.atleast_1d(np.asarray(estimate, dtype=np.float64))
        reference = estimate if isinstance(estimate, pd.Series) else None
        actual = self._paired(y, reference, est.size, "y")
        keep = np.isfinite(est) & np.isfinite(actual) & (est > 0) & (actual > 0)
        spr = None
        if spread is not None:
            spr = self._paired(spread, reference, est.size, "spread")
            keep &= np.isfinite(spr)
        labels = None
        if groups is not None:
            labels = _labels(groups, reference, est.size)
            keep &= ~pd.isna(labels)
        e = np.log(actual[keep] / est[keep])
        spr = None if spr is None else spr[keep]
        labels = None if labels is None else labels[keep]

        scores: dict[Any, np.ndarray] = {}
        scale: dict[Any, tuple[float, float, float]] = {}
        keys = [None] if labels is None else list(pd.unique(labels))
        for key in keys:
            member = slice(None) if labels is None else labels == key
            e_g = e[member]
            if spr is None:
                if e_g.size >= self.min_samples:
                    scores[key] = np.sort(e_g)
                continue
            s_g = spr[member]
            n_scale = math.floor(float(self.scale_fraction) * e_g.size)
            if min(n_scale, e_g.size - n_scale) < self.min_samples:
                continue
            perm = rng.permutation(e_g.size)
            fit_part, score_part = perm[:n_scale], perm[n_scale:]
            a, b, floor = self._fit_scale(s_g[fit_part], np.abs(e_g[fit_part]))
            sigma = np.maximum(a + b * s_g[score_part], floor)
            scores[key] = np.sort(e_g[score_part] / sigma)
            scale[key] = (a, b, floor)

        self.estimator_ = estimator
        self.calibration_scores_ = scores
        self.scale_ = scale
        self.mondrian_ = labels is not None
        self.normalized_ = spr is not None
        self.groups_ = None if labels is None else np.asarray(keys, dtype=object)
        self.n_calibration_ = int(keep.sum())
        self.n_excluded_ = int(keep.size - keep.sum())
        return self

    def _fit_scale(
        self, spread: np.ndarray, size: np.ndarray
    ) -> tuple[float, float, float]:
        floor = float(np.quantile(size, float(self.scale_floor)))
        centred = spread - spread.mean()
        sxx = float(centred @ centred)
        slope = float(centred @ (size - size.mean())) / sxx if sxx > 0 else 0.0
        intercept = float(size.mean() - slope * spread.mean())
        return intercept, slope, floor

    @staticmethod
    def _paired(x: Any, reference: pd.Series | None, n: int, name: str) -> np.ndarray:
        if isinstance(x, pd.Series) and reference is not None:
            x = align_periods(reference, x, ("the estimates", name))
        values = np.atleast_1d(np.asarray(x, dtype=np.float64))
        if values.ndim != 1 or values.size != n:
            raise ValueError(
                f"{name} must have one value per object; got shape {values.shape} for {n}"
            )
        return values

    # -- predict -------------------------------------------------------------

    def predict(
        self,
        X: Any,
        *,
        alpha: float | None = None,
        groups: Any = None,
        spread: Any = None,
    ) -> Any:
        """Point estimates and, with ``alpha``, conformal intervals.

        Parameters
        ----------
        X : array_like, pandas.Series or pandas.DataFrame
            Features for the estimator, or the estimates themselves.
        alpha : float, optional
            Miscoverage rate: 0.2 for 80 % intervals. Without it only the
            point estimates are returned, as by any regressor.
        groups : array_like or pandas.Series, optional
            Group of each object; required when :meth:`fit` received groups.
            Objects of a group not calibrated (unknown, or with fewer than
            ``min_samples`` scores) get no interval.
        spread : array_like or pandas.Series, optional
            Dispersion behind each estimate; required when :meth:`fit`
            received it.

        Returns
        -------
        estimate : float, ndarray or pandas.Series
            Point estimates (a Series labelled like ``X`` for pandas input).
        intervals : ndarray of shape (n, 2) or pandas.DataFrame
            Only with ``alpha``: lower and upper bounds, columns ``lower``
            and ``upper`` for pandas input; ``nan`` where no interval is
            available.

        Raises
        ------
        NotFittedError
            If the estimator has not been calibrated.
        ValueError
            If ``alpha`` lies outside (0, 1), ``groups`` or ``spread`` is
            missing when the calibration used it, or - under the default
            ``invalid="raise"`` policy - an estimate is not positive.
        """
        check_is_fitted(self)
        estimate = self._estimate(self.estimator_, X)
        if alpha is None:
            return estimate
        a = _check_alpha(alpha)
        if self.mondrian_ and groups is None:
            raise ValueError("this model was calibrated per group; pass groups")
        if self.normalized_ and spread is None:
            raise ValueError("this model was calibrated with spread; pass spread")
        est = np.atleast_1d(np.asarray(estimate, dtype=np.float64))
        reference = estimate if isinstance(estimate, pd.Series) else None
        n = est.size
        labels = _labels(groups, reference, n) if self.mondrian_ else None
        spr = self._paired(spread, reference, n, "spread") if self.normalized_ else None
        bad = domain_check(
            ~(est > 0), "estimate must be positive for a log-ratio interval"
        )
        bounds = np.full((n, 2), np.nan)
        keys = [None] if labels is None else list(pd.unique(labels))
        for key in keys:
            member = np.ones(n, bool) if labels is None else labels == key
            if key not in self.calibration_scores_:
                continue
            q_lo, q_hi = _quantiles_sorted(self.calibration_scores_[key], a, self.tails)
            if self.normalized_:
                assert spr is not None
                c, b, floor = self.scale_[key]
                sigma = np.maximum(c + b * spr[member], floor)
            else:
                sigma = np.ones(int(member.sum()))
            with np.errstate(invalid="ignore", over="ignore"):
                bounds[member, 0] = est[member] * np.exp(q_lo * sigma)
                bounds[member, 1] = est[member] * np.exp(q_hi * sigma)
        if bad is not None:
            bounds[np.asarray(bad, dtype=bool).reshape(-1)] = np.nan
        intervals: Any = bounds
        if reference is not None:
            intervals = pd.DataFrame(
                bounds, index=reference.index, columns=["lower", "upper"]
            )
        elif np.ndim(estimate) == 0:
            intervals = bounds[0]
        return estimate, intervals
