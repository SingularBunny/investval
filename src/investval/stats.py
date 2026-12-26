r"""Small statistics the valuation modules share.

*An addition to the book.* Helpers that several modules need with one
definition, fast enough to call inside loops (a jackknife over the
comparables of every property, for example).

Functions
---------
weighted_median
    Lower or upper weighted median of a sample: always an observed value.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from itertools import accumulate
from typing import Any

import numpy as np

from ._validation import check_option, domain_check

__all__ = ["weighted_median"]

#: Up to this many values the median is found in plain Python, which for a
#: short sample costs a fraction of the overhead of the NumPy calls; above it
#: NumPy is faster. Both paths give the same result, value for value.
_PYTHON_PATH_MAX = 64

_KINDS = ("lower", "upper")
_SEQUENCES = (list, tuple)


def weighted_median(values: Any, weights: Any = None, *, kind: str = "lower") -> float:
    r"""Weighted median of a sample, taken as one of its values.

    The values are sorted, their weights accumulated in that order, and the
    median is the first value at which the cumulative weight reaches half
    the total weight (``kind="lower"``) or exceeds it (``kind="upper"``).
    With equal weights this is the lower (upper) of the two middle values of
    an even sample and the middle value of an odd one. Unlike the
    interpolated median of :func:`numpy.median`, the result is always an
    observed value, which is what a median of comparable prices needs: the
    price of an actual comparable rather than an average of two of them.

    Parameters
    ----------
    values : array_like
        One-dimensional sample. Missing values (``nan``) are left out
        together with their weights.
    weights : array_like, optional
        Non-negative weight of each value, the same length as ``values``.
        Equal weights by default. A missing weight leaves its value out.
    kind : {"lower", "upper"}, default "lower"
        Which median of an even split: ``"lower"`` takes the first value at
        which the cumulative weight reaches half the total, ``"upper"`` the
        first at which it exceeds half.

    Returns
    -------
    float
        The weighted median; ``nan`` when no value has a positive weight,
        and (under the ``"warn"`` and ``"nan"`` invalid options) when a
        weight is negative or infinite.

    Raises
    ------
    ValueError
        If ``values`` or ``weights`` is not one-dimensional, the two differ
        in length, ``kind`` is not one of the two options, or (under the
        default ``invalid`` option) a weight is negative or infinite.

    See Also
    --------
    investval.real_estate.comparable_median_value : The median comparable
        price, which uses this definition.

    Notes
    -----
    With values :math:`x_{(1)} \le \dots \le x_{(n)}` and their weights
    :math:`w_{(i)}`, the lower weighted median is :math:`x_{(k)}` with the
    smallest :math:`k` such that
    :math:`\sum_{i \le k} w_{(i)} \ge \tfrac12 \sum_i w_{(i)}`; the upper one
    replaces :math:`\ge` with :math:`>`. Ties in the values keep the order of
    the input (a stable sort). The cumulative sums are added left to right
    in both the Python path for short samples and the NumPy path for long
    ones, so the two give the same median, value for value.

    Examples
    --------
    >>> from investval.stats import weighted_median
    >>> weighted_median([3.0, 1.0, 4.0, 2.0])
    2.0
    >>> weighted_median([3.0, 1.0, 4.0, 2.0], kind="upper")
    3.0
    >>> weighted_median([1.0, 2.0, 3.0], [1.0, 1.0, 5.0])
    3.0
    """
    if kind != "lower" and kind != "upper":
        check_option(kind, "kind", _KINDS)
    upper = kind == "upper"
    if (
        type(values) in _SEQUENCES
        and len(values) <= _PYTHON_PATH_MAX
        and (weights is None or type(weights) in _SEQUENCES)
    ):
        return _python_median(values, weights, upper)
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError(f"values must be one-dimensional; got shape {v.shape}")
    if weights is None:
        w = np.ones(v.size)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != v.shape:
            raise ValueError(
                f"weights must have one value per value ({v.size}); got shape {w.shape}"
            )
    if v.size <= _PYTHON_PATH_MAX:
        return _python_median(
            v.tolist(), None if weights is None else w.tolist(), upper
        )
    keep = ~(np.isnan(v) | np.isnan(w))
    v, w = v[keep], w[keep]
    if ((w < 0.0) | np.isinf(w)).any():
        return _invalid_weight()
    if v.size == 0:
        return math.nan
    order = np.argsort(v, kind="stable")
    cumulative = np.cumsum(w[order])
    total = float(cumulative[-1])
    if not total > 0.0:
        return math.nan
    # Half of the smallest subnormal total rounds to zero, which would let a
    # value of zero weight "reach" it; the whole total is then the half.
    half = total / 2.0 or total
    index = int(
        np.searchsorted(cumulative, half, side="right")
        if upper
        else np.searchsorted(cumulative, half, side="left")
    )
    return float(v[order][min(index, v.size - 1)])


def _python_median(values: Any, weights: Any, upper: bool) -> float:
    # Every loop here runs in C (sum, sorted, accumulate, bisect): a short
    # sample costs a few microseconds, a pandas round trip hundreds.
    vs = values if type(values) is list else list(values)
    ws = weights if weights is None or type(weights) is list else list(weights)
    n = len(vs)
    if ws is not None and len(ws) != n:
        raise ValueError(f"weights must have one value per value ({n}); got {len(ws)}")
    try:
        # One sum flags a nan (or opposite infinities) without a Python loop.
        clean = not math.isnan(sum(vs)) and (ws is None or math.isfinite(sum(ws)))
    except TypeError:
        raise ValueError("values and weights must be one-dimensional numbers") from None
    if not clean:
        keep = [
            i
            for i in range(n)
            if not math.isnan(vs[i]) and (ws is None or not math.isnan(ws[i]))
        ]
        vs = [vs[i] for i in keep]
        ws = None if ws is None else [ws[i] for i in keep]
        n = len(vs)
    if n == 0:
        return math.nan
    if ws is None:
        # Equal weights: the cumulative weight after the k-th value is k.
        return float(sorted(vs)[n // 2 if upper else (n - 1) // 2])
    if min(ws) < 0.0 or max(ws) == math.inf:
        return _invalid_weight()
    order = sorted(range(n), key=vs.__getitem__)
    cumulative = list(accumulate(map(ws.__getitem__, order)))
    total = cumulative[-1]
    if not total > 0.0:
        return math.nan
    find = bisect_right if upper else bisect_left
    half = total / 2.0 or total  # see the NumPy path
    return float(vs[order[min(find(cumulative, half), n - 1)]])


def _invalid_weight() -> float:
    domain_check(True, "weights must be non-negative and finite")
    return math.nan
