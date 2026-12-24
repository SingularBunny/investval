r"""Sector-specific multiples and the value of a subscriber (book chapter 20).

Some firms are compared on multiples that exist only in their sector:
enterprise value per barrel of reserves for oil companies, per ton of
capacity for steel makers, per subscriber for cable and telecom firms, per
member or user for social networks (ch. 20, "Sector-specific multiples").
They are useful when earnings and revenues are negligible or not yet
comparable, but dangerous: they cannot be compared with other sectors or
the market, so a whole sector can stay over- or underpriced, and they are
hard to tie to fundamentals.

* :func:`value_per_unit` - the multiple itself, enterprise value per unit;
* :func:`subscriber_value` - the present value of the cash flows a
  subscriber generates over its life;
* :func:`subscriber_base_value` - the value of a firm as the value of its
  existing subscribers plus the value added by new ones, and the value per
  existing subscriber that it justifies.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 20,
   "Sector-specific multiples".
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._typing import FloatLike
from .._validation import apply_mask, as_1d, domain_check, finalize
from ..tvm import annuity_present_value
from ._inputs import prepare_inputs

__all__ = [
    "SubscriberBaseResult",
    "subscriber_base_value",
    "subscriber_value",
    "value_per_unit",
]


def value_per_unit(value: FloatLike, units: FloatLike) -> Any:
    r"""Sector-specific multiple: value per unit of an operating measure.

    .. math::

        \text{value per unit} = \frac{EV}{\text{units}},

    where the units are subscribers, customers, users, site visitors,
    barrels of reserves, tons or kilowatt-hours of capacity. The numerator
    is the enterprise value (market value of equity plus debt minus cash),
    since the units are produced by the whole firm (ch. 20).

    Parameters
    ----------
    value : float, array_like or pandas object
        Enterprise value (or another value measure, consistently).
    units : float, array_like or pandas object
        Number of units; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Value per unit, in the currency of ``value`` divided by the scale
        of ``units``.

    Raises
    ------
    ValueError
        If ``units <= 0`` and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    subscriber_value : What a subscriber is worth from its cash flows.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Sector-specific multiples".

    Examples
    --------
    Social networks in 2011 (book illustration 20.16): Facebook's estimated
    value of $50 billion for 500 million users, LinkedIn's $10 billion for
    75 million:

    >>> from investval.multiples import value_per_unit
    >>> value_per_unit([50_000.0, 10_000.0], [500.0, 75.0]).round(2)
    array([100.  , 133.33])
    """
    v, u = prepare_inputs(value=value, units=units)
    mask = domain_check(u <= 0.0, "units must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = v / u
    return finalize(apply_mask(result, mask))


def subscriber_value(
    cash_flow: FloatLike, n_years: FloatLike, discount_rate: FloatLike
) -> Any:
    r"""Present value of the cash flows a subscriber generates.

    A subscriber who stays :math:`n` years and generates a net cash flow
    :math:`CF_X` a year is worth (ch. 20)

    .. math::

        V_X = \sum_{t=1}^{n} \frac{CF_X}{(1 + r)^t}.

    The discount rate lies between the risk-free rate (subscribers bound by
    long contracts) and the cost of capital.

    Parameters
    ----------
    cash_flow : float, array_like or pandas object
        Net cash flow per subscriber per year, after the costs of serving
        it and taxes.
    n_years : float, array_like or pandas object
        Expected life of a subscriber in years.
    discount_rate : float, array_like or pandas object
        Discount rate.

    Returns
    -------
    float, ndarray or pandas object
        Value of one subscriber.

    Raises
    ------
    ValueError
        If ``discount_rate <= -1`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    subscriber_base_value : Value of the firm from its subscribers.
    investval.tvm.annuity_present_value : The underlying annuity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Value per subscriber".

    Examples
    --------
    Golive Online (book illustration 20.15): $100 a year for three years at
    15 %:

    >>> from investval.multiples import subscriber_value
    >>> round(subscriber_value(100.0, 3, 0.15), 2)
    228.32
    """
    cf, n, r = prepare_inputs(
        cash_flow=cash_flow, n_years=n_years, discount_rate=discount_rate
    )
    return annuity_present_value(cf, r, n)


@dataclass(frozen=True, repr=False)
class SubscriberBaseResult(Result):
    """Value of a firm built from its subscribers.

    Attributes
    ----------
    value : float
        Value of the firm: existing subscribers plus new ones.
    value_of_existing_subscribers : float
        Number of existing subscribers times the value of a subscriber.
    value_of_new_subscribers : float
        Present value of the value added by future subscribers net of the
        cost of acquiring them.
    value_per_existing_subscriber : float
        Value of the firm divided by its existing subscribers: the value per
        subscriber that its fundamentals justify. It exceeds the value of a
        subscriber only when new subscribers are worth more than they cost.
    projection : pandas.DataFrame
        One row per year: ``value_added`` (value of a new subscriber),
        ``acquisition_cost``, ``new_subscribers``, ``net_value`` and
        ``present_value``.
    """

    value: float
    value_of_existing_subscribers: float
    value_of_new_subscribers: float
    value_per_existing_subscriber: float
    projection: pd.DataFrame


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number; got {value!r}")
    return float(value)


def subscriber_base_value(
    n_subscribers: float,
    subscriber_value: float,
    new_subscribers: Any,
    acquisition_cost: float,
    cost_of_capital: float,
    *,
    value_growth: float = 0.0,
    cost_growth: float = 0.0,
) -> SubscriberBaseResult:
    r"""Value of a firm as its existing subscribers plus the new ones.

    The firm is worth the value of its existing subscribers plus the
    present value of what new subscribers add beyond the cost of acquiring
    them (ch. 20):

    .. math::

        V = N_X V_X + \sum_{t=1}^{T} \frac{\Delta N_t (V_t - C_t)}{(1 + k_c)^t},
        \qquad
        V_t = V_X (1 + g_V)^t, \quad C_t = C_0 (1 + g_C)^t.

    Dividing by the number of existing subscribers gives the value per
    subscriber the firm should trade at. Firms that serve subscribers more
    cheaply, acquire them more cheaply or add them faster deserve a higher
    value per subscriber; in a competitive market, where acquiring a
    subscriber costs what it is worth, the value per subscriber is just
    :math:`V_X`.

    Parameters
    ----------
    n_subscribers : float
        Existing subscribers.
    subscriber_value : float
        Value of a subscriber today, :func:`subscriber_value`.
    new_subscribers : array_like or pandas.Series
        New subscribers in each year 1, 2, ..., T (a Series keeps its index
        as the year labels).
    acquisition_cost : float
        Cost of acquiring a subscriber today.
    cost_of_capital : float
        Discount rate for the value added by new subscribers.
    value_growth : float, default 0.0
        Annual growth of the value of a new subscriber (from year 1 on).
    cost_growth : float, default 0.0
        Annual growth of the acquisition cost (from year 1 on).

    Returns
    -------
    SubscriberBaseResult
        Firm value, its two parts, the value per existing subscriber and
        the year-by-year projection.

    Raises
    ------
    ValueError
        If ``n_subscribers <= 0``, or ``cost_of_capital <= -1`` under the
        ``"raise"`` policy.
    TypeError
        If a scalar input is not a number.

    See Also
    --------
    subscriber_value : Value of one subscriber.
    value_per_unit : The observed multiple.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Value per subscriber".

    Examples
    --------
    Golive Online (book illustration 20.15): one million subscribers worth
    $228.32 each, 100,000 new subscribers a year for ten years, a $100
    acquisition cost, value and cost growing 3 % a year, cost of capital
    15 %:

    >>> from investval.multiples import subscriber_base_value, subscriber_value
    >>> res = subscriber_base_value(
    ...     1_000_000,
    ...     subscriber_value(100.0, 3, 0.15),
    ...     [100_000] * 10,
    ...     100.0,
    ...     0.15,
    ...     value_growth=0.03,
    ...     cost_growth=0.03,
    ... )
    >>> round(res.value_of_new_subscribers)
    73554309
    >>> round(res.value_per_existing_subscriber, 2)
    301.88
    """
    n_x = _number(n_subscribers, "n_subscribers")
    v_x = _number(subscriber_value, "subscriber_value")
    c_0 = _number(acquisition_cost, "acquisition_cost")
    kc = _number(cost_of_capital, "cost_of_capital")
    g_v = _number(value_growth, "value_growth")
    g_c = _number(cost_growth, "cost_growth")
    if n_x <= 0.0:
        raise ValueError("n_subscribers must be positive")
    mask = domain_check(kc <= -1.0, "cost_of_capital must be greater than -1 (-100 %)")
    counts, index = as_1d(new_subscribers, "new_subscribers")
    years = np.arange(1, counts.size + 1, dtype=np.float64)
    value_added = v_x * (1.0 + g_v) ** years
    cost = c_0 * (1.0 + g_c) ** years
    net = counts * (value_added - cost)
    with np.errstate(invalid="ignore", divide="ignore"):
        present = net / (1.0 + kc) ** years
    new_value = float(apply_mask(np.float64(present.sum()), mask))
    existing = n_x * v_x
    total = existing + new_value
    projection = pd.DataFrame(
        {
            "value_added": value_added,
            "acquisition_cost": cost,
            "new_subscribers": counts,
            "net_value": net,
            "present_value": present,
        },
        index=index if index is not None else pd.RangeIndex(1, counts.size + 1),
    )
    projection.index.name = "year" if index is None else index.name
    return SubscriberBaseResult(
        value=finalize(total),
        value_of_existing_subscribers=finalize(existing),
        value_of_new_subscribers=finalize(new_value),
        value_per_existing_subscriber=finalize(total / n_x),
        projection=projection,
    )
