"""Coercion of the inputs of the formulas of :mod:`investval.multiples`.

The formulas of the subpackage combine their inputs element by element,
some with pandas arithmetic and some on raw arrays (``np.where``, loops).
:func:`prepare_inputs` gives every pandas input the same labels before the
computation, so that the result never depends on which of the two a formula
uses and inputs are always paired by label:

* :func:`investval._validation.prepare` coerces the inputs, aligns Series
  with Series and DataFrames with DataFrames;
* next to a DataFrame, a Series labels its columns, as in pandas arithmetic
  (an outer join on the labels), or its rows when its labels are row labels
  and not column labels, the rule of :func:`investval._validation.apply_mask`;
  it is expanded to a DataFrame;
* an array next to a DataFrame is broadcast to the shape of the table with
  NumPy rules and takes its labels; next to Series an array must broadcast
  to their length;
* an array that does not broadcast to the shape of the pandas inputs (a 2-D
  grid next to a Series) raises ``ValueError`` naming both parameters,
  because a result with pandas labels must have the shape of its pandas
  inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._validation import prepare

__all__: list[str] = []


def _labels_rows(series: pd.Series, frame: pd.DataFrame) -> bool:
    """Whether ``series`` labels the rows of ``frame`` rather than its columns."""
    labels = series.index
    return not bool(labels.isin(frame.columns).all()) and bool(
        labels.isin(frame.index).all()
    )


def _broadcasts(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    try:
        return np.broadcast_shapes(shape, target) == target
    except ValueError:
        return False


def prepare_inputs(**inputs: Any) -> tuple[Any, ...]:
    """Coerce named inputs and give their pandas objects common labels.

    Parameters
    ----------
    **inputs : scalar, array_like, pandas object or None
        The inputs of a formula, by parameter name (the names appear in
        error messages).

    Returns
    -------
    tuple
        The inputs in the order given: as :func:`investval._validation.prepare`
        returns them, and, when a DataFrame is among them, every Series and
        every array of one or more dimensions as a DataFrame with the labels
        of the table.

    Raises
    ------
    ValueError
        If an array does not broadcast to the shape of the pandas inputs.
    TypeError
        If an input is not numeric.
    """
    names = list(inputs)
    values = list(prepare(*inputs.values(), names=names))
    pandas_positions = [
        k for k, v in enumerate(values) if isinstance(v, pd.Series | pd.DataFrame)
    ]
    if not pandas_positions:
        return tuple(values)
    frame_position = next(
        (k for k in pandas_positions if isinstance(values[k], pd.DataFrame)), None
    )
    reference = names[pandas_positions[0] if frame_position is None else frame_position]
    if frame_position is None:
        template: Any = values[pandas_positions[0]]
        by_rows: dict[int, bool] = {}
    else:
        frame = values[frame_position]
        by_rows = {
            k: _labels_rows(values[k], frame)
            for k in pandas_positions
            if isinstance(values[k], pd.Series)
        }
        template = frame
        for k, rows in by_rows.items():
            if not rows:
                template, _ = template.align(values[k], axis=1, join="outer")
    shape = template.shape
    kind = "Series" if frame_position is None else "DataFrame"
    for k, value in enumerate(values):
        if (
            isinstance(value, np.ndarray)
            and value.ndim > 0
            and not _broadcasts(value.shape, shape)
        ):
            raise ValueError(
                f"{names[k]} has shape {value.shape}, which does not broadcast "
                f"to the shape {shape} of {reference}, a pandas {kind}: a result "
                "with pandas labels has the shape of its pandas inputs; pass a "
                "DataFrame for a table, or arrays for every input"
            )
    if frame_position is None:
        return tuple(values)
    for k, value in enumerate(values):
        if isinstance(value, pd.DataFrame):
            if not value.columns.equals(template.columns):
                values[k] = value.reindex(columns=template.columns)
        elif isinstance(value, pd.Series):
            axis = template.index if by_rows[k] else template.columns
            same = value.index.equals(axis)
            flat = (value if same else value.reindex(axis)).to_numpy(dtype=np.float64)
            if by_rows[k]:
                expanded = np.broadcast_to(flat[:, np.newaxis], shape)
            else:
                expanded = np.broadcast_to(flat[np.newaxis, :], shape)
            values[k] = pd.DataFrame(
                expanded.copy(), index=template.index, columns=template.columns
            )
        elif isinstance(value, np.ndarray) and value.ndim > 0:
            values[k] = pd.DataFrame(
                np.broadcast_to(value, shape).copy(),
                index=template.index,
                columns=template.columns,
            )
    return tuple(values)
