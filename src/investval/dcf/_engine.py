"""Generic discounting engine shared by all discounted cash flow models.

Every DCF model in the book has the same skeleton: an explicit forecast
period with year-by-year cash flows and (possibly changing) discount rates,
followed by a terminal value at the end of that period (ch. 12-15). The
model functions build the cash flows; :func:`discount_cash_flows` discounts
them and returns a :class:`DCFResult` with the projection table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._validation import align_periods, as_1d, domain_check
from ..tvm import cumulative_discount_factors

__all__ = ["DCFResult", "discount_cash_flows"]


@dataclass(frozen=True, repr=False)
class DCFResult(Result):
    """Outcome of discounting an explicit forecast plus a terminal value.

    Attributes
    ----------
    value : float
        Present value of the forecast cash flows plus the present value of
        the terminal value.
    pv_cash_flows : float
        Present value of the cash flows of the explicit forecast period.
    terminal_value : float
        Value at the end of the forecast period of all later cash flows,
        undiscounted.
    pv_terminal_value : float
        ``terminal_value`` discounted to today.
    projection : pandas.DataFrame
        One row per forecast period with at least the columns
        ``cash_flow``, ``discount_rate``, ``discount_factor`` and
        ``present_value``, preceded by any model-specific columns.
    """

    value: float
    pv_cash_flows: float
    terminal_value: float
    pv_terminal_value: float
    projection: pd.DataFrame


def discount_cash_flows(
    cash_flows: Any,
    discount_rates: Any,
    *,
    terminal_value: float = 0.0,
    mid_year: bool = False,
    columns: Mapping[str, Any] | pd.DataFrame | None = None,
) -> DCFResult:
    """Discount an explicit forecast and a terminal value.

    Parameters
    ----------
    cash_flows : array_like or pandas.Series of shape (n,)
        Cash flows of periods 1, ..., n (end of period). A Series keeps its
        index, for example calendar years, in the projection table.
    discount_rates : float or array_like of shape (n,)
        Discount rate of each period. A scalar applies to every period; an
        array is compounded period by period (see
        :func:`investval.tvm.cumulative_discount_factors`). A Series is
        matched to the cash flows by label when ``cash_flows`` is a Series
        too; both must then cover the same periods.
    terminal_value : float, default 0.0
        Value at the end of period n of the cash flows after period n. It is
        discounted with the end-of-period factor of period n. ``nan`` (a
        missing value) propagates to the result; an infinite value is
        invalid.
    mid_year : bool, default False
        Discount forecast cash flows from the middle of each period. The
        terminal value is always discounted from the end of period n.
    columns : mapping or pandas.DataFrame, optional
        Additional per-period columns (revenue, EBIT, reinvestment, ...) to
        show in the projection table before the cash flow column.

    Returns
    -------
    DCFResult
        Value, its components and the projection table.

    See Also
    --------
    investval.tvm.cumulative_discount_factors : The discount factors used.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 12 (terminal value) and ch. 15 (changing costs of capital).

    Examples
    --------
    >>> from investval.dcf import discount_cash_flows
    >>> res = discount_cash_flows([100.0, 110.0], 0.10, terminal_value=1500.0)
    >>> round(res.value, 2)
    1421.49
    >>> res.projection.round(4)
            cash_flow  discount_rate  discount_factor  present_value
    period
    1           100.0            0.1           0.9091        90.9091
    2           110.0            0.1           0.8264        90.9091
    """
    discount_rates = align_periods(
        cash_flows, discount_rates, ("cash_flows", "discount_rates")
    )
    flows, index = as_1d(cash_flows, "cash_flows")
    n = flows.size
    rates = np.broadcast_to(np.asarray(discount_rates, dtype=np.float64), (n,)).copy()
    if index is None:
        index = pd.RangeIndex(1, n + 1, name="period")
    end_factors = cumulative_discount_factors(rates)
    factors = (
        cumulative_discount_factors(rates, mid_year=True) if mid_year else end_factors
    )
    pv = flows * factors
    tv = float(terminal_value)
    # A nan terminal value is a missing input (often because a model already
    # flagged its stable-growth inputs) and propagates; an infinite one is
    # an invalid input.
    mask = domain_check(np.isinf(tv), "terminal_value must be finite")
    pv_tv = tv * float(end_factors[-1]) if n else tv
    if mask is not None:
        pv_tv = float("nan")
    table = pd.DataFrame(
        {
            "cash_flow": flows,
            "discount_rate": rates,
            "discount_factor": factors,
            "present_value": pv,
        },
        index=index,
    )
    if columns is not None:
        extra = (
            pd.DataFrame(dict(columns), index=index)
            if not isinstance(columns, pd.DataFrame)
            else columns.set_axis(index)
        )
        table = pd.concat([extra, table], axis=1)
    pv_flows = float(pv.sum())
    return DCFResult(
        value=pv_flows + pv_tv,
        pv_cash_flows=pv_flows,
        terminal_value=tv,
        pv_terminal_value=pv_tv,
        projection=table,
    )
