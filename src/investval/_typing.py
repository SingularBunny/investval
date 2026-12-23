"""Type aliases shared across the package."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd

__all__ = ["ArrayLike", "FloatLike", "RandomStateLike"]

ArrayLike: TypeAlias = npt.ArrayLike
"""Anything :func:`numpy.asarray` accepts: scalars, sequences, arrays."""

FloatLike: TypeAlias = npt.ArrayLike | pd.Series | pd.DataFrame
"""A float, a NumPy array or a pandas object.

Functions typed with ``FloatLike`` follow the "same kind in, same kind out"
rule: a float in gives a float out, an array gives an array, a
:class:`pandas.Series` gives a Series with the same index.
"""

RandomStateLike: TypeAlias = int | np.random.Generator | np.random.RandomState | None
"""Seed or generator, following the scikit-learn ``random_state`` convention."""
