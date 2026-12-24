"""Input coercion, domain checks and output finalisation.

Every public formula in investval follows the "same kind in, same kind out"
rule (see ``docs/development/conventions.rst``):

* Python scalars become :class:`numpy.float64` for the computation and a
  Python :class:`float` on output;
* lists, tuples and arrays become ``float64`` arrays;
* :class:`pandas.Series` and :class:`pandas.DataFrame` pass through untouched,
  so their labels survive the arithmetic (NumPy ufuncs dispatch to pandas via
  ``__array_ufunc__``, NEP 13).

Value-domain problems in vectorised formulas (a growth rate above the
discount rate, a negative volatility) go through :func:`domain_check`, which
applies the ``invalid`` policy from :func:`investval.set_config`. Structural
problems (wrong shape, unknown option string, wrong type) always raise.
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from ._config import get_config
from .exceptions import InvalidInputWarning

__all__ = [
    "align_pandas",
    "align_periods",
    "apply_elementwise",
    "apply_mask",
    "as_1d",
    "check_option",
    "check_random_state",
    "combine_masks",
    "domain_check",
    "finalize",
    "is_pandas",
    "prepare",
    "wrap_like",
]

_PANDAS_TYPES = (pd.Series, pd.DataFrame)


def is_pandas(x: Any) -> bool:
    """Return True if ``x`` is a pandas Series or DataFrame."""
    return isinstance(x, _PANDAS_TYPES)


def _float_pandas(x: Any, name: str | None) -> Any:
    """Return a pandas object with float64 values, labels unchanged.

    Integer columns and the nullable extension dtypes (``Float64``,
    ``Int64``, ``boolean``) become ``float64``, with missing values as
    ``nan``, so that comparisons inside formulas give plain booleans.
    """
    dtypes = [x.dtype] if isinstance(x, pd.Series) else list(x.dtypes)
    if all(dtype == np.float64 for dtype in dtypes):
        return x
    try:
        return x.astype(np.float64)
    except (TypeError, ValueError) as exc:
        label = f"{name} " if name else ""
        raise TypeError(f"{label}must hold numbers; got dtypes {dtypes}") from exc


def _prepare_one(x: Any, name: str | None = None) -> Any:
    if x is None:
        return x
    if isinstance(x, _PANDAS_TYPES):
        return _float_pandas(x, name)
    if isinstance(x, numbers.Real) and not isinstance(x, np.ndarray):
        return np.float64(x)
    try:
        return np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        label = f"{name} " if name else ""
        raise TypeError(
            f"{label}must be a number, an array of numbers or a pandas object; "
            f"got {type(x).__name__}"
        ) from exc


def _same_axes(x: Any, reference: Any) -> bool:
    if isinstance(x, pd.Series):
        return bool(x.index.equals(reference.index))
    return bool(x.index.equals(reference.index) and x.columns.equals(reference.columns))


def align_pandas(*args: Any) -> tuple[Any, ...]:
    """Align the pandas inputs among ``args`` on their labels.

    DataFrames are aligned with DataFrames and, when no DataFrame is among
    the inputs, Series with Series, by an outer join: the rule pandas
    arithmetic follows. Labels missing from one input give ``nan`` there.
    When a DataFrame is present, Series are left alone: next to a table a
    Series may label either its rows (a market return per date) or its
    columns (a beta per asset), and only the formula knows which. Other
    inputs pass through unchanged.

    Formulas that compute on raw arrays (``np.where``, ``np.asarray``,
    loops) pair their inputs by position; aligning first keeps them paired
    by label. :func:`prepare` and :func:`apply_elementwise` call this, so
    most formulas need not.

    Parameters
    ----------
    *args : object
        Inputs of a formula.

    Returns
    -------
    tuple
        The inputs, with pandas objects reindexed to the union of their
        labels. When all pandas inputs already share their labels, they are
        returned unchanged.
    """
    out = list(args)
    has_frame = any(isinstance(a, pd.DataFrame) for a in out)
    for kind in (pd.DataFrame,) if has_frame else (pd.Series,):
        positions = [k for k, a in enumerate(out) if isinstance(a, kind)]
        if len(positions) < 2:
            continue
        first = out[positions[0]]
        if all(_same_axes(out[k], first) for k in positions[1:]):
            continue
        for k in positions[1:]:
            first, _ = first.align(out[k], join="outer")
        for k in positions:
            out[k] = out[k].reindex_like(first)
    return tuple(out)


def align_periods(reference: Any, other: Any, names: tuple[str, str]) -> Any:
    """Reorder a per-period Series to the periods of another Series.

    Per-period inputs of a projection (cash flows and discount rates by
    year, say) describe the same periods; pairing them by position would
    silently mix the years up when one Series is sorted differently. Unlike
    :func:`align_pandas` this does not take the union of the labels: a
    period present in one input and missing in the other is a structural
    error.

    Parameters
    ----------
    reference : object
        The input whose periods define the projection.
    other : object
        The input to reorder. Anything that is not a Series is returned
        unchanged, as is ``other`` when ``reference`` is not a Series.
    names : tuple of str
        Parameter names of ``reference`` and ``other``, for the error
        message.

    Returns
    -------
    object
        ``other``, reordered to the index of ``reference`` when both are
        Series.

    Raises
    ------
    ValueError
        If both are Series and their labels differ.
    """
    if not (isinstance(reference, pd.Series) and isinstance(other, pd.Series)):
        return other
    if other.index.equals(reference.index):
        return other
    if (
        len(other.index) != len(reference.index)
        or other.index.has_duplicates
        or not other.index.isin(reference.index).all()
    ):
        raise ValueError(
            f"{names[0]} and {names[1]} must cover the same periods; got labels "
            f"{list(reference.index[:6])} and {list(other.index[:6])}"
        )
    return other.reindex(reference.index)


def prepare(*args: Any, names: Sequence[str] | None = None) -> tuple[Any, ...]:
    """Coerce numeric inputs for computation without losing pandas labels.

    Parameters
    ----------
    *args : scalar, array_like, pandas object or None
        Inputs of a formula.
    names : sequence of str, optional
        Parameter names used in error messages.

    Returns
    -------
    tuple
        One coerced value per input: ``np.float64`` for scalars, ``float64``
        arrays for sequences, pandas objects with ``float64`` values and
        their labels unchanged, ``None`` unchanged. Pandas inputs are aligned
        on their labels with :func:`align_pandas`.
    """
    if names is None:
        coerced = [_prepare_one(a) for a in args]
    else:
        coerced = [_prepare_one(a, n) for a, n in zip(args, names, strict=True)]
    return align_pandas(*coerced)


def finalize(x: Any) -> Any:
    """Turn 0-d results into Python scalars; leave everything else alone."""
    if isinstance(x, _PANDAS_TYPES):
        return x
    if isinstance(x, np.ndarray):
        return x.item() if x.ndim == 0 else x
    if isinstance(x, np.generic):
        return x.item()
    return x


def wrap_like(result: Any, *inputs: Any, name: Any = None) -> Any:
    """Re-attach pandas labels to a NumPy result computed from ``inputs``.

    The labels of the first pandas input whose shape equals the shape of
    ``result`` are used. Without such an input the result is finalised with
    :func:`finalize`.
    """
    arr = np.asarray(result)
    for x in inputs:
        if isinstance(x, pd.Series) and arr.shape == x.shape:
            return pd.Series(arr, index=x.index, name=x.name if name is None else name)
        if isinstance(x, pd.DataFrame) and arr.shape == x.shape:
            return pd.DataFrame(arr, index=x.index, columns=x.columns)
    return finalize(arr)


def domain_check(invalid: Any, message: str) -> Any:
    """Apply the configured ``invalid`` policy to a boolean mask.

    Parameters
    ----------
    invalid : bool, array_like of bool or pandas object
        True where the inputs fall outside the formula's domain.
    message : str
        Human-readable description of the violated condition, for example
        ``"discount_rate must be greater than growth"``.

    Returns
    -------
    mask or None
        ``None`` when nothing is invalid; otherwise ``invalid`` itself, to be
        passed to :func:`apply_mask` once the result is computed.

    Raises
    ------
    ValueError
        If something is invalid and the policy is ``"raise"``.
    """
    if isinstance(invalid, _PANDAS_TYPES):
        flags = invalid.to_numpy(dtype=bool, na_value=False)
    else:
        flags = np.asarray(invalid, dtype=bool)
    if not flags.any():
        return None
    policy = get_config()["invalid"]
    if policy == "raise":
        raise ValueError(message)
    if policy == "warn":
        warnings.warn(message, InvalidInputWarning, stacklevel=3)
    return invalid


def combine_masks(*masks: Any) -> Any:
    """Combine masks returned by :func:`domain_check` with logical OR."""
    present = [m for m in masks if m is not None]
    if not present:
        return None
    combined = present[0]
    for m in present[1:]:
        if isinstance(combined, _PANDAS_TYPES) or isinstance(m, _PANDAS_TYPES):
            combined = combined | m
        else:
            combined = np.logical_or(combined, m)
    return combined


def _frame_flags(result: pd.DataFrame, mask: Any) -> np.ndarray:
    """Boolean array of the shape of ``result`` from a mask of any kind.

    A Series mask follows pandas arithmetic: it labels the columns of the
    table (a beta per asset), or its rows when its labels are the row
    labels and not the column labels (a return per date).
    """
    if isinstance(mask, pd.DataFrame):
        aligned = mask.reindex(index=result.index, columns=result.columns)
        return aligned.to_numpy(dtype=bool, na_value=False)
    if isinstance(mask, pd.Series):
        labels = mask.index
        by_rows = not labels.isin(result.columns).all() and bool(
            labels.isin(result.index).all()
        )
        if by_rows:
            flags = mask.reindex(result.index).to_numpy(dtype=bool, na_value=False)
            return np.broadcast_to(flags[:, np.newaxis], result.shape)
        flags = mask.reindex(result.columns).to_numpy(dtype=bool, na_value=False)
        return np.broadcast_to(flags[np.newaxis, :], result.shape)
    return np.broadcast_to(np.asarray(mask, dtype=bool), result.shape)


def apply_mask(result: Any, mask: Any) -> Any:
    """Replace the elements flagged by ``mask`` with ``nan``."""
    if mask is None:
        return result
    if isinstance(result, pd.DataFrame):
        return result.mask(_frame_flags(result, mask))
    if isinstance(result, pd.Series):
        if isinstance(mask, pd.Series):
            flags = mask.reindex(result.index).to_numpy(dtype=bool, na_value=False)
        elif isinstance(mask, pd.DataFrame):
            return result.mask(cast(Any, mask))
        else:
            flags = np.broadcast_to(np.asarray(mask, dtype=bool), result.shape)
        return result.mask(flags)
    arr = np.asarray(result, dtype=np.float64)
    array_flags: np.ndarray
    if isinstance(mask, _PANDAS_TYPES):
        array_flags = mask.to_numpy(dtype=bool, na_value=False)
    else:
        array_flags = np.asarray(mask, dtype=bool)
    return np.where(array_flags, np.nan, arr)


def check_option(value: Any, name: str, allowed: Sequence[Any]) -> Any:
    """Raise ``ValueError`` unless ``value`` is one of ``allowed``."""
    if value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)!r}; got {value!r}")
    return value


def as_1d(x: Any, name: str) -> tuple[np.ndarray, pd.Index | None]:
    """Convert a sequence of per-period values to a 1-D float array.

    Returns
    -------
    values : ndarray of shape (n,)
    index : pandas.Index or None
        The index of ``x`` when it is a Series, so that labels (for example
        years) can be restored in tabular output.
    """
    index = x.index if isinstance(x, pd.Series) else None
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a 1-D sequence of numbers") from exc
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {arr.shape}")
    return arr, index


def apply_elementwise(
    func: Callable[..., float], *args: Any, otype: type = float
) -> Any:
    """Evaluate a scalar-only ``func`` over broadcast ``args``.

    Used for routines that cannot be vectorised directly, such as root
    finding. Pandas labels of the inputs are preserved through
    :func:`wrap_like`.
    """
    args = align_pandas(*args)
    arrays = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in args))
    shape = arrays[0].shape if arrays else ()
    out: np.ndarray = np.empty(shape, dtype=otype)
    for idx in np.ndindex(shape):
        out[idx] = func(*(float(a[idx]) for a in arrays))
    return wrap_like(out, *args)


def check_random_state(seed: Any) -> np.random.Generator:
    """Turn ``seed`` into a :class:`numpy.random.Generator`.

    Parameters
    ----------
    seed : None, int, numpy.random.Generator or numpy.random.RandomState
        ``None`` gives a fresh unpredictable generator, an int a seeded one;
        generators are returned as is. Mirrors scikit-learn's
        ``random_state`` convention, but returns the modern ``Generator``.
    """
    if seed is None:
        return np.random.default_rng()
    if isinstance(seed, numbers.Integral):
        return np.random.default_rng(int(seed))
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, np.random.RandomState):
        return np.random.Generator(seed._bit_generator)
    raise TypeError(
        f"random_state must be None, an int or a numpy Generator; got {seed!r}"
    )
