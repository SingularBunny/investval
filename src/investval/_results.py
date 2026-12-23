"""Base class for result objects.

Valuation functions that produce more than one number return a frozen
dataclass derived from :class:`Result`. Attribute access gives PyCharm and
other IDEs autocompletion; ``to_dict``, ``to_series`` and ``summary`` give
the plain-data views, and Jupyter renders the object as an HTML table.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["Result"]


def _is_scalar(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim == 0
    return value is None or isinstance(value, (numbers.Number, str, bool, np.generic))


def _short_repr(value: Any) -> str:
    if isinstance(value, pd.DataFrame):
        return f"<DataFrame: {value.shape[0]} rows x {value.shape[1]} columns>"
    if isinstance(value, pd.Series):
        return f"<Series: {value.shape[0]} values>"
    if isinstance(value, np.ndarray) and value.ndim > 0:
        return np.array2string(value, precision=6, threshold=8, separator=", ")
    if isinstance(value, Result):
        return f"<{type(value).__name__}>"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}"
    return repr(value)


@dataclass(frozen=True, repr=False)
class Result:
    """Common behaviour of all result objects.

    Subclasses are frozen dataclasses: fields are read-only attributes, the
    object can be compared with ``==`` field by field, and every field is
    documented in the subclass docstring.
    """

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a dictionary.

        Returns
        -------
        dict
            Field name to value, in declaration order.
        """
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def to_series(self, name: str | None = None) -> pd.Series:
        """Return the scalar fields as a :class:`pandas.Series`.

        Array and table fields (for example a year-by-year projection) are
        left out; read them as attributes.

        Parameters
        ----------
        name : str, optional
            Name of the Series. Defaults to the class name.

        Returns
        -------
        pandas.Series
        """
        data = {k: v for k, v in self.to_dict().items() if _is_scalar(v)}
        return pd.Series(data, name=name or type(self).__name__, dtype=object)

    def summary(self) -> str:
        """Return a plain-text report: scalar fields, then tables.

        Returns
        -------
        str
        """
        items = self.to_dict()
        scalars = {k: v for k, v in items.items() if _is_scalar(v)}
        width = max((len(k) for k in scalars), default=0)
        lines = [type(self).__name__, "=" * len(type(self).__name__)]
        for key, value in scalars.items():
            shown = (
                f"{value:,.6g}" if isinstance(value, (float, np.floating)) else value
            )
            lines.append(f"{key:<{width}}  {shown}")
        for key, value in items.items():
            if isinstance(value, (pd.DataFrame, pd.Series)):
                lines.extend(["", f"{key}:", value.to_string()])
            elif isinstance(value, np.ndarray) and value.ndim > 0:
                lines.extend(["", f"{key}:", _short_repr(value)])
        return "\n".join(lines)

    def __repr__(self) -> str:
        body = ",\n".join(
            f"    {k}={_short_repr(v)}" for k, v in self.to_dict().items()
        )
        return (
            f"{type(self).__name__}(\n{body},\n)"
            if body
            else f"{type(self).__name__}()"
        )

    def _repr_html_(self) -> str:
        items = self.to_dict()
        parts = [f"<strong>{type(self).__name__}</strong>"]
        scalars = {k: v for k, v in items.items() if _is_scalar(v)}
        if scalars:
            frame = pd.Series(scalars, dtype=object).to_frame("value")
            parts.append(frame.to_html())
        for key, value in items.items():
            if isinstance(value, pd.DataFrame):
                parts.append(f"<p><code>{key}</code></p>{value.to_html(max_rows=60)}")
            elif isinstance(value, pd.Series):
                parts.append(
                    f"<p><code>{key}</code></p>{value.to_frame().to_html(max_rows=60)}"
                )
        return "\n".join(parts)
