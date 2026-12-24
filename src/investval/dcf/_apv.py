r"""Adjusted present value (book chapter 15).

The adjusted present value (APV) approach values a firm in pieces: first as
if it had no debt, then adds the effect of borrowing - the present value of
the tax benefits of interest minus the expected cost of bankruptcy:

.. math::

    V_L = V_U + PV(\text{tax benefits}) - \pi_a \, BC,

where :math:`V_U` discounts the free cash flows to the firm at the
unlevered cost of equity (:func:`investval.dcf.fcff_stable` or the
multi-stage FCFF models with that rate), the tax benefits are those of a
permanent debt, :math:`t_c D`, or of a debt schedule discounted at the
pre-tax cost of debt (:func:`debt_tax_benefits`), and the expected
bankruptcy cost is the probability of default times the cost of
bankruptcy (:func:`expected_bankruptcy_cost`; probabilities by bond rating
in :func:`rating_default_probability`, the book's table 15.2).

:func:`apv` assembles the pieces into an :class:`APVResult`;
:func:`unlevered_firm_value` backs the unlevered value out of the market
value of a firm. The APV approach suits deals with a fixed dollar debt and
repayment schedule (leveraged buyouts); the cost of capital approach suits
firms that manage a debt ratio. Under the same assumptions they agree;
analysts who drop the bankruptcy costs find that debt always adds value.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 15,
   "Firm valuation: the adjusted present value approach".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._typing import FloatLike
from .._validation import (
    align_pandas,
    apply_mask,
    as_1d,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from ..growth import _per_period
from ._ddm import _scalar
from ._engine import DCFResult, discount_cash_flows

__all__ = [
    "APVResult",
    "apv",
    "debt_tax_benefits",
    "expected_bankruptcy_cost",
    "rating_default_probability",
    "unlevered_firm_value",
]

#: Cumulative ten-year default rates by S&P rating class, 1999-2008, book
#: table 15.2 (ch. 15, p. 557 of the Russian edition), from E. Altman (2009);
#: the book extrapolated the classes the study does not cover.
DEFAULT_RATES_ALTMAN_2009 = pd.Series(
    {
        "AAA": 0.0007,
        "AA": 0.0051,
        "A+": 0.0060,
        "A": 0.0066,
        "A-": 0.0250,
        "BBB": 0.0754,
        "BB+": 0.1000,
        "BB": 0.1663,
        "B+": 0.2500,
        "B": 0.3680,
        "B-": 0.4500,
        "CCC": 0.5901,
        "CC": 0.7000,
        "C": 0.8500,
        "D": 1.0000,
    },
    name="probability_of_default",
)
DEFAULT_RATES_ALTMAN_2009.attrs["source"] = (
    "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), ch. 15, "
    "table 15.2; E. Altman (2009), cumulative ten-year default rates "
    "1999-2008, some classes extrapolated"
)


@dataclass(frozen=True, repr=False)
class APVResult(Result):
    r"""Outcome of :func:`apv`.

    Attributes
    ----------
    value : float
        Value of the levered firm (operating assets),
        ``unlevered_firm_value + pv_tax_benefits - expected_bankruptcy_cost``.
    unlevered_firm_value : float
        Value of the firm as if it had no debt.
    pv_tax_benefits : float
        Present value of the tax benefits of the debt.
    expected_bankruptcy_cost : float
        Probability of default times the cost of bankruptcy.
    probability_of_default : float
        Probability of default at this level of debt.
    bankruptcy_cost : float
        Cost of bankruptcy as a share of ``bankruptcy_cost_base``.
    bankruptcy_cost_base : str
        ``"levered"``: the cost is a share of the unlevered value plus the
        tax benefits (the book's illustrations); ``"unlevered"``: of the
        unlevered value.
    tax_benefits : pandas.DataFrame
        Year-by-year schedule of a debt that changes over time (``debt``,
        ``interest_expense``, ``tax_rate``, ``tax_benefit`` and the
        discounting columns); empty for a permanent debt.
    """

    value: float
    unlevered_firm_value: float
    pv_tax_benefits: float
    expected_bankruptcy_cost: float
    probability_of_default: float
    bankruptcy_cost: float
    bankruptcy_cost_base: str
    tax_benefits: pd.DataFrame


_SCHEDULE_COLUMNS = (
    "debt",
    "interest_expense",
    "tax_rate",
    "tax_benefit",
    "cash_flow",
    "discount_rate",
    "discount_factor",
    "present_value",
)


def _empty_schedule() -> pd.DataFrame:
    """Tax benefit schedule of a permanent debt: no explicit years."""
    return pd.DataFrame(
        {c: pd.Series(dtype=np.float64) for c in _SCHEDULE_COLUMNS},
        index=pd.RangeIndex(1, 1, name="period"),
    )


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def rating_default_probability(
    rating: Any, *, table: Mapping[str, float] | pd.Series | None = None
) -> Any:
    """Probability of default for a bond rating.

    The probability of bankruptcy cannot be observed directly; the book
    infers it from a firm's (actual or synthetic) bond rating and the
    empirical default rates of each rating class.

    Parameters
    ----------
    rating : str, array_like of str, pandas.Series or pandas.DataFrame
        Rating class such as ``"A"``, ``"BB+"`` or ``"CCC"``; ``None`` or
        ``NaN`` give a missing probability.
    table : mapping or pandas.Series, optional
        Rating to probability. Defaults to the book's table 15.2: ten-year
        cumulative default rates by S&P rating for 1999-2008 from Altman
        (2009), with the classes the study lacks extrapolated by the book.
        Pass a current table for live work.

    Returns
    -------
    float, ndarray or pandas object
        Probability of default, as a decimal, with the labels of a pandas
        input.

    Raises
    ------
    ValueError
        If a rating is not in the table.

    See Also
    --------
    expected_bankruptcy_cost : Uses the probability.
    investval.cost_of_capital.synthetic_rating : Rating from the interest
        coverage ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, table 15.2; E. I. Altman, "Default recovery rates and LGD
       in credit risk modeling and practice", 2009.

    Examples
    --------
    >>> from investval.dcf import rating_default_probability
    >>> rating_default_probability("A")
    0.0066
    >>> rating_default_probability(["AAA", "BBB", "CCC"])
    array([0.0007, 0.0754, 0.5901])
    """
    lookup = dict(DEFAULT_RATES_ALTMAN_2009 if table is None else table)

    def one(r: Any) -> float:
        if r is None or (not isinstance(r, str) and pd.isna(r)):
            return float("nan")
        try:
            return float(lookup[r])
        except KeyError:
            raise ValueError(
                f"unknown rating {r!r}; the table has {list(lookup)}"
            ) from None

    if isinstance(rating, str):
        return one(rating)
    if isinstance(rating, pd.Series):
        return pd.Series(
            [one(r) for r in rating],
            index=rating.index,
            name="probability_of_default",
            dtype=np.float64,
        )
    if isinstance(rating, pd.DataFrame):
        values = [[one(r) for r in row] for row in rating.to_numpy(dtype=object)]
        return pd.DataFrame(
            np.array(values, dtype=np.float64).reshape(rating.shape),
            index=rating.index,
            columns=rating.columns,
        )
    arr = np.asarray(rating, dtype=object)
    out = np.array([one(r) for r in arr.ravel()], dtype=np.float64).reshape(arr.shape)
    return finalize(out)


def expected_bankruptcy_cost(
    probability_of_default: FloatLike,
    bankruptcy_cost: FloatLike,
    firm_value: FloatLike,
) -> Any:
    r"""Expected cost of bankruptcy.

    .. math::

        E[BC] = \pi_a \times c \times V,

    the probability of default at the chosen level of debt times the
    direct and indirect costs of bankruptcy, expressed as a share of firm
    value. Direct costs are small relative to firm value (about 5 % in
    Warner's 1977 study of railroads); indirect costs - lost customers and
    suppliers, higher costs - may reach 25-30 % (Shapiro, Titman).

    Parameters
    ----------
    probability_of_default : float, array_like or pandas object
        Probability of bankruptcy, in [0, 1]
        (:func:`rating_default_probability`).
    bankruptcy_cost : float, array_like or pandas object
        Cost of bankruptcy as a share of ``firm_value``, in [0, 1].
    firm_value : float, array_like or pandas object
        Value on which the costs are levied: in the book's illustrations
        the unlevered value plus the tax benefits of debt.

    Returns
    -------
    float, ndarray or pandas object
        Present value of the expected bankruptcy costs.

    Raises
    ------
    ValueError
        If the probability or the cost share lies outside [0, 1] and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    apv : Subtracts the expected cost from the levered value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Estimating expected bankruptcy costs and the net effect".

    Examples
    --------
    J. Crew (book illustration 15.5): bankruptcy costs of 30 % of the value
    of $2321 + $305 million with a 20 % probability of default:

    >>> from investval.dcf import expected_bankruptcy_cost
    >>> round(expected_bankruptcy_cost(0.20, 0.30, 2321.0 + 305.0), 2)
    157.56
    """
    p, c, v = prepare(probability_of_default, bankruptcy_cost, firm_value)
    mask = combine_masks(
        domain_check((p < 0.0) | (p > 1.0), "probability_of_default must be in [0, 1]"),
        domain_check((c < 0.0) | (c > 1.0), "bankruptcy_cost must be in [0, 1]"),
    )
    return finalize(apply_mask(p * c * v, mask))


def unlevered_firm_value(
    firm_value: FloatLike,
    debt: FloatLike,
    tax_rate: FloatLike,
    *,
    probability_of_default: FloatLike = 0.0,
    bankruptcy_cost: FloatLike = 0.0,
) -> Any:
    r"""Value of a firm without debt, backed out of its current value.

    If the market value of the firm is taken as right, the APV identity
    gives the unlevered value: remove the tax benefits of the existing debt
    (treated as permanent, :math:`t D`) and add back the expected
    bankruptcy cost it creates, levied on the current value:

    .. math::

        V_U = V - t D + \pi_a \, c \, V.

    Parameters
    ----------
    firm_value : float, array_like or pandas object
        Current value of the firm (market value of equity plus debt).
    debt : float, array_like or pandas object
        Current debt, including the debt value of operating leases.
    tax_rate : float, array_like or pandas object
        Marginal tax rate.
    probability_of_default : float, array_like or pandas object, default 0.0
        Probability of default at the current rating.
    bankruptcy_cost : float, array_like or pandas object, default 0.0
        Cost of bankruptcy as a share of firm value.

    Returns
    -------
    float, ndarray or pandas object
        Unlevered firm value.

    Raises
    ------
    ValueError
        If the probability or the cost share lies outside [0, 1] and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    apv : The reverse step, at any level of debt.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Adjusted present value and financial leverage".

    Examples
    --------
    Disney in 2009 (book illustration 15.8), $ millions: market value
    61 875, debt 16 682, tax rate 38 %, rating A (0.66 % default
    probability), bankruptcy costs 25 % of value:

    >>> from investval.dcf import unlevered_firm_value
    >>> round(
    ...     unlevered_firm_value(
    ...         61_875.0,
    ...         16_682.0,
    ...         0.38,
    ...         probability_of_default=0.0066,
    ...         bankruptcy_cost=0.25,
    ...     )
    ... )
    55638
    """
    v, d, t, p, c = prepare(
        firm_value, debt, tax_rate, probability_of_default, bankruptcy_cost
    )
    mask = combine_masks(
        domain_check((p < 0.0) | (p > 1.0), "probability_of_default must be in [0, 1]"),
        domain_check((c < 0.0) | (c > 1.0), "bankruptcy_cost must be in [0, 1]"),
    )
    return finalize(apply_mask(v - t * d + p * c * v, mask))


def debt_tax_benefits(
    debt: Any,
    cost_of_debt: Any,
    tax_rate: Any,
    *,
    discount_rate: float | None = None,
    perpetual: bool = True,
) -> DCFResult:
    r"""Present value of the tax benefits of a debt.

    The interest on debt saves :math:`t \times k_d \times D_t` of taxes each
    year. The book discounts these savings at the pre-tax cost of debt, the
    riskiness of the debt that creates them. For a permanent debt the value
    is a perpetuity,

    .. math::

        PV = \frac{t \, k_d \, D}{k_d} = t D;

    for a debt that changes over time (a leveraged buyout paying down its
    loans) the yearly benefits are discounted one by one, and the benefits
    of the debt left at the end, if it stays forever, are added as a
    perpetuity discounted from the last year.

    Parameters
    ----------
    debt : float, array_like or pandas.Series
        Debt outstanding during each year (at its start, the base for that
        year's interest). A scalar is a permanent debt. A Series index
        labels the schedule. An empty schedule has no tax benefits.
    cost_of_debt : float, array_like or pandas.Series
        Pre-tax interest rate on the debt, per year.
    tax_rate : float, array_like or pandas.Series
        Marginal tax rate, per year (zero in years with operating losses).
    discount_rate : float, optional
        Rate at which to discount the benefits; defaults to the (last
        year's) cost of debt. Variants of the approach use the unlevered
        cost of equity or the cost of capital, which brings the APV closer
        to the cost of capital value.
    perpetual : bool, default True
        Keep the last year's debt (and its benefits) forever.

    Returns
    -------
    DCFResult
        ``value`` is the present value of the tax benefits; the projection
        has the columns ``debt``, ``interest_expense``, ``tax_rate`` and
        ``tax_benefit`` before the discounting columns (empty for a
        permanent debt); ``terminal_value`` is the perpetuity at the end.

    Raises
    ------
    ValueError
        If a per-year input has the wrong length or (``invalid`` option
        ``"raise"``) the discount rate is not positive while a perpetuity is
        needed.
    TypeError
        If ``perpetual`` is not a bool.

    Notes
    -----
    Per-year inputs given as Series are matched by label, as pandas
    arithmetic does (an outer join): a year missing from one of them gives
    a missing (``nan``) benefit for that year. Lists and arrays are matched
    by position.

    See Also
    --------
    apv : Adds the tax benefits to the unlevered value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Expected tax benefits from borrowing" (illustration 15.5).

    Examples
    --------
    J. Crew (book illustration 15.5): $1850 million of debt at 7 % paid down
    by $150 million a year to $500 million in year 10 and kept there, 35 %
    tax rate:

    >>> import numpy as np
    >>> from investval.dcf import debt_tax_benefits
    >>> res = debt_tax_benefits(np.linspace(1850.0, 500.0, 10), 0.07, 0.35)
    >>> round(res.terminal_value, 2), round(res.pv_terminal_value, 2)
    (175.0, 88.96)
    >>> round(res.value, 2)
    305.45
    """
    if not isinstance(perpetual, (bool, np.bool_)):
        raise TypeError(f"perpetual must be a bool; got {perpetual!r}")
    # Per-year Series are paired by label, never by position.
    debt, cost_of_debt, tax_rate = align_pandas(debt, cost_of_debt, tax_rate)
    permanent = np.ndim(debt) == 0 and not isinstance(debt, pd.Series)
    if permanent:
        d = np.array([_scalar(debt, "debt")])
        index = None
    else:
        d, index = as_1d(debt, "debt")
    n = d.size
    kd = _per_period(cost_of_debt, n, "cost_of_debt")
    t = _per_period(tax_rate, n, "tax_rate")
    if n == 0:
        # No years of debt: nothing to deduct, now or later.
        return DCFResult(
            value=0.0,
            pv_cash_flows=0.0,
            terminal_value=0.0,
            pv_terminal_value=0.0,
            projection=_empty_schedule()
            if index is None
            else _empty_schedule().set_axis(index),
        )
    benefit = t * kd * d
    if discount_rate is None:
        r = float(kd[-1])
        message = "discount_rate (by default the cost of debt) must be positive"
    else:
        r = _scalar(discount_rate, "discount_rate")
        message = "discount_rate must be positive"
    terminal = 0.0
    if perpetual:
        if domain_check(r <= 0.0, message) is not None:
            terminal = float("nan")
        else:
            terminal = float(benefit[-1]) / r
    if permanent:
        # A permanent debt has no explicit schedule: its value is the
        # perpetuity of the benefit, starting next year.
        value = terminal if perpetual else 0.0
        return DCFResult(
            value=value,
            pv_cash_flows=0.0,
            terminal_value=value,
            pv_terminal_value=value,
            projection=_empty_schedule(),
        )
    flows = benefit if index is None else pd.Series(benefit, index=index)
    finite = bool(np.isfinite(terminal))
    base = discount_cash_flows(
        flows,
        r,
        terminal_value=terminal if finite else 0.0,
        columns={
            "debt": d,
            "interest_expense": kd * d,
            "tax_rate": t,
            "tax_benefit": benefit,
        },
    )
    if not finite:
        nan = float("nan")
        return DCFResult(nan, base.pv_cash_flows, nan, nan, base.projection)
    return base


def apv(
    unlevered_firm_value: float,
    debt: Any,
    tax_rate: Any,
    *,
    cost_of_debt: Any = None,
    discount_rate: float | None = None,
    perpetual: bool = True,
    probability_of_default: float = 0.0,
    bankruptcy_cost: float = 0.0,
    bankruptcy_cost_base: str = "levered",
) -> APVResult:
    r"""Value of a levered firm by the adjusted present value approach.

    .. math::

        V_L = V_U + PV(\text{tax benefits}) - \pi_a \, c \, B,

    where the bankruptcy cost share :math:`c` applies to
    :math:`B = V_U + PV(\text{tax benefits})` (the book's illustrations) or
    to :math:`B = V_U` (the five-step procedure of the text). Value the
    unlevered firm first by discounting its free cash flows at the
    unlevered cost of equity (for example
    ``investval.dcf.fcff_stable(next_fcff, unlevered_cost_of_equity,
    growth)``).

    Parameters
    ----------
    unlevered_firm_value : float
        Value of the firm as if it had no debt.
    debt : float or array_like
        A permanent debt (scalar), or the debt outstanding during each year
        of a schedule (see :func:`debt_tax_benefits`).
    tax_rate : float or array_like
        Marginal tax rate (per year for a schedule).
    cost_of_debt : float or array_like, optional
        Pre-tax cost of debt; required for a schedule and with
        ``discount_rate``. For a permanent debt discounted at its own cost
        the benefits are :math:`t D` whatever the rate, so it may be
        omitted.
    discount_rate : float, optional
        Rate for discounting the tax benefits; defaults to the cost of debt.
    perpetual : bool, default True
        For a schedule, keep the last year's debt forever. A permanent
        (scalar) debt is kept forever regardless.
    probability_of_default : float, default 0.0
        Probability of bankruptcy at this level of debt.
    bankruptcy_cost : float, default 0.0
        Direct and indirect costs of bankruptcy as a share of the base.
    bankruptcy_cost_base : {"levered", "unlevered"}, default "levered"
        Value on which the bankruptcy costs are levied (see above).

    Returns
    -------
    APVResult
        Levered value and its three components.

    Raises
    ------
    ValueError
        If a schedule or ``discount_rate`` lacks ``cost_of_debt``, the base
        option is unknown, or (``invalid`` option ``"raise"``) the
        probability or the cost share lies outside [0, 1].
    TypeError
        If ``unlevered_firm_value`` is not a scalar or ``perpetual`` is not
        a bool.

    See Also
    --------
    unlevered_firm_value : Back out the unlevered value from market values.
    investval.dcf.apv_capital_structure : Value at many debt levels.

    Notes
    -----
    Under the same assumptions - permanent riskless debt, no bankruptcy
    costs - APV equals the value from discounting FCFF at the cost of
    capital with a Hamada levered beta. They differ in practice because
    the APV approach usually rests on the existing dollar debt while a cost
    of capital with a fixed debt ratio implies borrowing more as the firm
    grows, and because the two treat bankruptcy costs differently.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Firm valuation: the adjusted present value approach".

    Examples
    --------
    J. Crew (book illustration 15.5), $ millions: unlevered value 2321, the
    debt schedule of the leveraged buyout at 7 % and a 35 % tax rate, a 20 %
    probability of bankruptcy costing 30 % of value:

    >>> import numpy as np
    >>> from investval.dcf import apv
    >>> res = apv(
    ...     2321.0,
    ...     np.linspace(1850.0, 500.0, 10),
    ...     0.35,
    ...     cost_of_debt=0.07,
    ...     probability_of_default=0.20,
    ...     bankruptcy_cost=0.30,
    ... )
    >>> round(res.pv_tax_benefits, 2), round(res.expected_bankruptcy_cost, 1)
    (305.45, 157.6)
    >>> round(res.value)
    2469
    """
    vu = _scalar(unlevered_firm_value, "unlevered_firm_value")
    check_option(bankruptcy_cost_base, "bankruptcy_cost_base", ("levered", "unlevered"))
    if not isinstance(perpetual, (bool, np.bool_)):
        raise TypeError(f"perpetual must be a bool; got {perpetual!r}")
    permanent = np.ndim(debt) == 0 and not isinstance(debt, pd.Series)
    if not permanent and cost_of_debt is None:
        raise ValueError("cost_of_debt is required for a debt schedule")
    if discount_rate is not None and cost_of_debt is None:
        raise ValueError(
            "cost_of_debt is required to discount the tax benefits at discount_rate"
        )
    if permanent and cost_of_debt is None:
        d = _scalar(debt, "debt")
        t = _scalar(tax_rate, "tax_rate")
        pv_tb = t * d
        schedule = _empty_schedule()
    else:
        tb = debt_tax_benefits(
            debt,
            cost_of_debt,
            tax_rate,
            discount_rate=discount_rate,
            # A permanent debt is kept forever; ``perpetual`` is for schedules.
            perpetual=True if permanent else perpetual,
        )
        pv_tb = tb.value
        schedule = tb.projection
    p = _scalar(probability_of_default, "probability_of_default")
    c = _scalar(bankruptcy_cost, "bankruptcy_cost")
    base = vu + pv_tb if bankruptcy_cost_base == "levered" else vu
    ebc = expected_bankruptcy_cost(p, c, base)
    return APVResult(
        value=vu + pv_tb - ebc,
        unlevered_firm_value=vu,
        pv_tax_benefits=pv_tb,
        expected_bankruptcy_cost=ebc,
        probability_of_default=p,
        bankruptcy_cost=c,
        bankruptcy_cost_base=bankruptcy_cost_base,
        tax_benefits=schedule,
    )
