r"""Acquisitions, takeovers and leveraged buyouts (book chapter 25).

An acquisition is valued in layers. The target is first valued as it is
run today (the *status quo* value); a buyer who can manage it better adds
the *value of control*; a buyer whose combination with the target makes
more money than the two apart adds the *value of synergy*. Together they
set the most a buyer can pay, and the price paid decides who keeps the
value created (ch. 25) [1]_:

.. math::

    V_{control} = V_{optimal} - V_{status\ quo}, \qquad
    V_{synergy} = V_{AB} - (V_A + V_B).

The module follows the chapter:

* **Price and premium** - :func:`acquisition_premium`, :func:`goodwill` and
  :func:`maximum_acquisition_premium` (figure 25.2 and the conditions for
  buying undervalued firms).
* **Valuing the target** - :func:`acquisition_dcf`, the two-stage free cash
  flow model of the chapter's illustrations (status quo, optimally managed
  and combined firm), :func:`control_value`, :func:`synergy_value`,
  :func:`delayed_synergy_value` and :func:`combined_operating_margin`; the
  beta of the combined firm is :func:`investval.cost_of_capital.bottom_up_beta`.
* **Financial synergy** - :func:`combined_cost_of_capital` and
  :func:`combined_firm_value` (diversification adds no value; table 25.3),
  debt capacity (table 25.4), and tax benefits: :func:`nol_tax_benefit` and
  :func:`step_up_tax_benefit`.
* **Structuring the deal** - :func:`maximum_acquisition_price` (table 25.2),
  :func:`exchange_ratio` and :func:`offer_value_per_share` for stock swaps,
  and :func:`market_implied_synergy` from announcement-day prices.
* **Leveraged buyouts** - :func:`debt_schedule` (paying down the tranches),
  :func:`lbo_cost_of_capital` (the debt ratio, beta, cost of equity and cost
  of capital change every year) and :func:`lbo_valuation` (cumulative
  discounting).

Rates are decimals; money is in any unit, used consistently.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 25,
   "Acquisitions and takeovers".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import tvm
from ._results import Result
from ._typing import FloatLike
from ._validation import (
    align_pandas,
    apply_mask,
    as_1d,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from .cost_of_capital import capm_cost_of_equity, lever_beta
from .dcf import DCFResult, discount_cash_flows

__all__ = [
    "AcquisitionDCFResult",
    "CombinedCostOfCapitalResult",
    "CombinedFirmResult",
    "LBOCostOfCapitalResult",
    "LBOResult",
    "TaxBenefitResult",
    "acquisition_dcf",
    "acquisition_premium",
    "combined_cost_of_capital",
    "combined_firm_value",
    "combined_operating_margin",
    "control_value",
    "debt_schedule",
    "delayed_synergy_value",
    "exchange_ratio",
    "goodwill",
    "lbo_cost_of_capital",
    "lbo_valuation",
    "market_implied_synergy",
    "maximum_acquisition_premium",
    "maximum_acquisition_price",
    "nol_tax_benefit",
    "offer_value_per_share",
    "step_up_tax_benefit",
    "synergy_value",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _scalar(x: Any, name: str) -> float:
    """Return ``x`` as a float, raising ``TypeError`` for arrays."""
    if np.ndim(x) != 0:
        raise TypeError(f"{name} must be a scalar; got {type(x).__name__}")
    try:
        return float(x)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number; got {x!r}") from exc


def _positive_int(x: Any, name: str) -> int:
    """Return ``x`` as a positive int, raising ``ValueError`` otherwise."""
    if isinstance(x, bool) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a positive integer; got {x!r}")
    value = float(x)
    if not value.is_integer() or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {x!r}")
    return int(value)


def _per_period(x: Any, n: int, name: str) -> np.ndarray:
    """Broadcast a scalar or a length-``n`` sequence to a float array."""
    arr = np.asarray(x, dtype=np.float64)
    try:
        return np.array(np.broadcast_to(arr, (n,)), dtype=np.float64)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a scalar or have length {n}; got shape {arr.shape}"
        ) from exc


def _firm_sum(x: Any) -> Any:
    """Sum over firms: the last axis, the columns of a DataFrame."""
    if isinstance(x, pd.DataFrame):
        return x.sum(axis=1, skipna=False)
    if isinstance(x, pd.Series):
        return np.float64(x.sum(skipna=False))
    if np.ndim(x) == 0:
        return x
    return np.sum(x, axis=-1)


def _firm_vector(x: Any, labels: Any, k: int, name: str) -> np.ndarray:
    """One value per firm, matched to ``labels`` when ``x`` is a Series."""
    if isinstance(x, pd.Series) and labels is not None:
        x = x.reindex(labels)
    arr = np.asarray(x, dtype=np.float64)
    try:
        return np.array(np.broadcast_to(arr, (k,)), dtype=np.float64)
    except ValueError as exc:
        raise ValueError(
            f"{name} must have one value per firm ({k}); got shape {arr.shape}"
        ) from exc


def _year_index(index: Any, n: int, name: str = "year") -> pd.Index:
    return index if index is not None else pd.RangeIndex(1, n + 1, name=name)


# ---------------------------------------------------------------------------
# Price, premium and goodwill
# ---------------------------------------------------------------------------


def acquisition_premium(
    acquisition_price: FloatLike, market_price: FloatLike, *, relative: bool = False
) -> Any:
    r"""Premium paid over the target's market price before the acquisition.

    Parameters
    ----------
    acquisition_price : float, array_like or pandas object
        Price paid for the target (per share or in total).
    market_price : float, array_like or pandas object
        Market price of the target before the bid, on the same basis.
    relative : bool, default False
        Return the premium as a fraction of the market price instead of an
        amount.

    Returns
    -------
    float, ndarray or pandas object
        :math:`P_{acq} - P_{market}`, or :math:`P_{acq} / P_{market} - 1`
        when ``relative`` is True.

    Raises
    ------
    ValueError
        If ``relative`` is True, ``market_price`` is not positive and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    goodwill : Price over the adjusted book value instead of market price.
    maximum_acquisition_premium : The premium that still creates value.

    Notes
    -----
    The bid that starts a contest is often not the price paid: rival
    bidders and holdouts push it up.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "The acquisition process" and figure 25.2.

    Examples
    --------
    AT&T bid $80 for NCR, $25 above the market price of $55, and in the end
    paid $110 (book, ch. 25):

    >>> from investval.acquisitions import acquisition_premium
    >>> acquisition_premium(80.0, 55.0)
    25.0
    >>> acquisition_premium(110.0, 55.0, relative=True)
    1.0
    """
    p, m = prepare(acquisition_price, market_price)
    if not relative:
        return finalize(p - m)
    mask = domain_check(
        m <= 0.0, "market_price must be positive for a relative premium"
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = p / m - 1.0
    return finalize(apply_mask(result, mask))


def goodwill(acquisition_price: FloatLike, adjusted_book_value: FloatLike) -> Any:
    r"""Goodwill recorded on an acquisition.

    Parameters
    ----------
    acquisition_price : float, array_like or pandas object
        Price paid for the target.
    adjusted_book_value : float, array_like or pandas object
        Book value of the target's assets (net of liabilities) after they
        are restated at fair value.

    Returns
    -------
    float, ndarray or pandas object
        :math:`P_{acq} - BV_{adjusted}`.

    See Also
    --------
    acquisition_premium : Price over the pre-bid market price.

    Notes
    -----
    Goodwill reconciles a market price with an accounting value. Its
    impairment usually is not tax-deductible, so it changes earnings but not
    cash flows or value; only where it lowers taxes (assets rather than
    shares bought) does it matter for the price to pay.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, figure 25.2 and "Accounting considerations: goodwill".

    Examples
    --------
    Firm A pays $2.5 billion for firm B, whose restated assets are worth
    $1.5 billion on the books (book, ch. 25):

    >>> from investval.acquisitions import goodwill
    >>> goodwill(2.5, 1.5)
    1.0
    """
    p, b = prepare(acquisition_price, adjusted_book_value)
    return finalize(p - b)


def maximum_acquisition_premium(value: FloatLike, market_price: FloatLike) -> Any:
    r"""Largest premium over the market price that does not destroy value.

    Buying an undervalued firm creates value for the buyer only if the
    premium paid is smaller than the gap between value and price.

    Parameters
    ----------
    value : float, array_like or pandas object
        Value of the target to the buyer.
    market_price : float, array_like or pandas object
        Market price of the target before the bid; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`V / P_{market} - 1`, as a fraction of the market price.

    Raises
    ------
    ValueError
        If ``market_price`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    acquisition_premium : The premium actually paid.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Acquiring undervalued firms".

    Examples
    --------
    A firm worth $100 million trades at $75 million: a premium above a
    third of the price leaves the buyer worse off (book, ch. 25):

    >>> from investval.acquisitions import maximum_acquisition_premium
    >>> round(maximum_acquisition_premium(100.0, 75.0), 4)
    0.3333
    """
    v, m = prepare(value, market_price)
    mask = domain_check(m <= 0.0, "market_price must be positive")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = v / m - 1.0
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Valuing the target
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class AcquisitionDCFResult(DCFResult):
    """Outcome of :func:`acquisition_dcf`.

    Attributes
    ----------
    value : float
        Value of the firm (operating assets): present value of the free
        cash flows to the firm of the high-growth years plus the present
        value of the terminal value.
    pv_cash_flows : float
        Present value of the cash flows of the high-growth years.
    terminal_value : float
        Value at the end of year *n* of the cash flows after it,
        :math:`FCFF_{n+1} / (k_{stable} - g_{stable})`.
    pv_terminal_value : float
        ``terminal_value`` discounted to today.
    projection : pandas.DataFrame
        One row per high-growth year: ``revenue``, ``ebit_after_tax``,
        ``net_capex``, ``change_in_working_capital``, then ``cash_flow``
        (the FCFF), ``discount_rate``, ``discount_factor`` and
        ``present_value``.
    terminal_cash_flow : float
        Free cash flow to the firm of the first stable year, :math:`n + 1`.
    terminal_year : pandas.Series
        The first stable year: ``revenue``, ``ebit_after_tax``,
        ``net_capex``, ``change_in_working_capital`` and ``cash_flow``.
    """

    terminal_cash_flow: float
    terminal_year: pd.Series


def acquisition_dcf(
    base_ebit: float,
    tax_rate: float,
    base_revenue: float,
    base_capex: float,
    base_depreciation: float,
    working_capital_ratio: float,
    high_growth: float,
    n_years: int,
    cost_of_capital: float,
    stable_growth: float,
    stable_cost_of_capital: float,
    stable_capex_to_depreciation: float,
) -> AcquisitionDCFResult:
    r"""Two-stage free cash flow to the firm model of the acquisition chapter.

    The chapter values the target as it is run today (status quo), the
    target optimally managed, the acquirer and the combined firm with the
    same model, changing only the inputs; the differences between the
    values are the value of control and the value of synergy (see
    :func:`control_value` and :func:`synergy_value`). Operating income, net
    capital expenditure and revenue grow at ``high_growth`` for ``n_years``;
    non-cash working capital is a fixed share of revenue. From year
    :math:`n + 1` the firm grows at ``stable_growth`` forever, spends a
    fixed multiple of depreciation on capital and has a new cost of capital.

    Parameters
    ----------
    base_ebit : float
        Operating income (EBIT) of the current year.
    tax_rate : float
        Tax rate on operating income.
    base_revenue : float
        Revenue of the current year.
    base_capex : float
        Capital expenditure of the current year.
    base_depreciation : float
        Depreciation of the current year.
    working_capital_ratio : float
        Non-cash working capital as a share of revenue; the change in
        working capital is this ratio times the change in revenue.
    high_growth : float
        Growth rate of operating income, net capital expenditure and revenue
        in the high-growth years.
    n_years : int
        Number of high-growth years (at least one).
    cost_of_capital : float
        Cost of capital of the high-growth years.
    stable_growth : float
        Growth rate after year *n*, forever.
    stable_cost_of_capital : float
        Cost of capital after year *n*; must exceed ``stable_growth``.
    stable_capex_to_depreciation : float
        Capital expenditure as a multiple of depreciation in stable growth
        (the book uses 1.10); depreciation keeps growing at
        ``stable_growth``.

    Returns
    -------
    AcquisitionDCFResult
        Value, its components, the projection of the high-growth years and
        the first stable year.

    Raises
    ------
    TypeError
        If an input is not a scalar.
    ValueError
        If ``n_years`` is not a positive integer, or (under the default
        ``invalid`` option) ``stable_cost_of_capital`` does not exceed
        ``stable_growth``.

    See Also
    --------
    control_value : Optimal value minus status quo value.
    synergy_value : Combined value minus the stand-alone values.
    investval.cost_of_capital.bottom_up_beta : The beta of a combined firm.
    investval.dcf.discount_cash_flows : The discounting engine.

    Notes
    -----
    For :math:`t = 1, \dots, n`, with :math:`g` the high growth rate:

    .. math::

        FCFF_t = EBIT_0 (1 - t)(1 + g)^t - (CapEx_0 - Dep_0)(1 + g)^t
                 - wc \, (R_t - R_{t-1}),

    and in the first stable year

    .. math::

        FCFF_{n+1} = EBIT_n (1 - t)(1 + g_n) - (\gamma - 1) Dep_n (1 + g_n)
                     - wc \, R_n g_n,

    where :math:`\gamma` is ``stable_capex_to_depreciation``. The firm value
    discounts the high-growth cash flows at ``cost_of_capital`` and adds
    :math:`FCFF_{n+1} / (k_{stable} - g_n)` discounted over *n* years.

    To value control, change the inputs the new management changes (a
    higher margin, a higher return on capital and so growth, a better debt
    ratio); to value synergy, value the combined firm with the combined
    revenue, operating income, capital expenditure and depreciation, the
    margin after cost savings (:func:`combined_operating_margin`) and the
    combined cost of capital. Value the target with its own cost of
    capital, not the acquirer's: using the acquirer's cheaper debt or debt
    capacity hands the acquirer's value to the target's stockholders.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Status quo valuation", "Valuing operating synergy" and
       illustrations 25.1-25.3.

    Examples
    --------
    Digital Equipment as it was run in 1997 (book illustration 25.1): EBIT
    $391.38 million on revenue of $13,046 million, a 36 % tax rate, capital
    spending $475 million, depreciation $461 million, working capital 15 %
    of revenue, 6 % growth for five years at a cost of capital of 11.59 %,
    then 5 % growth at 10.75 % with capital spending at 110 % of
    depreciation:

    >>> from investval.acquisitions import acquisition_dcf
    >>> res = acquisition_dcf(
    ...     391.38,
    ...     0.36,
    ...     13_046.0,
    ...     475.0,
    ...     461.0,
    ...     0.15,
    ...     0.06,
    ...     5,
    ...     0.115925,
    ...     0.05,
    ...     0.1075,
    ...     1.10,
    ... )
    >>> round(res.terminal_value, 2), round(res.value, 2)
    (2717.35, 2110.41)
    >>> res.projection["cash_flow"].round(2).tolist()
    [133.26, 141.25, 149.73, 158.71, 168.24]
    """
    ebit = _scalar(base_ebit, "base_ebit")
    t = _scalar(tax_rate, "tax_rate")
    revenue0 = _scalar(base_revenue, "base_revenue")
    capex0 = _scalar(base_capex, "base_capex")
    dep0 = _scalar(base_depreciation, "base_depreciation")
    wc = _scalar(working_capital_ratio, "working_capital_ratio")
    g = _scalar(high_growth, "high_growth")
    n = _positive_int(n_years, "n_years")
    k = _scalar(cost_of_capital, "cost_of_capital")
    gs = _scalar(stable_growth, "stable_growth")
    ks = _scalar(stable_cost_of_capital, "stable_cost_of_capital")
    ratio = _scalar(stable_capex_to_depreciation, "stable_capex_to_depreciation")

    years = np.arange(1, n + 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        growth = (1.0 + g) ** years
        revenue = revenue0 * growth
        ebit_after_tax = ebit * (1.0 - t) * growth
        net_capex = (capex0 - dep0) * growth
        change_wc = wc * (revenue - revenue0 * (1.0 + g) ** (years - 1))
        cash_flows = ebit_after_tax - net_capex - change_wc

        revenue_next = revenue[-1] * (1.0 + gs)
        ebit_after_tax_next = ebit_after_tax[-1] * (1.0 + gs)
        depreciation_next = dep0 * (1.0 + g) ** n * (1.0 + gs)
        net_capex_next = (ratio - 1.0) * depreciation_next
        change_wc_next = wc * (revenue_next - revenue[-1])
        cash_flow_next = ebit_after_tax_next - net_capex_next - change_wc_next

    mask = domain_check(
        ks <= gs, "stable_cost_of_capital must be greater than stable_growth"
    )
    terminal = float("nan") if mask is not None else cash_flow_next / (ks - gs)
    base = discount_cash_flows(
        cash_flows,
        k,
        terminal_value=terminal,
        columns={
            "revenue": revenue,
            "ebit_after_tax": ebit_after_tax,
            "net_capex": net_capex,
            "change_in_working_capital": change_wc,
        },
    )
    terminal_year = pd.Series(
        {
            "revenue": revenue_next,
            "ebit_after_tax": ebit_after_tax_next,
            "net_capex": net_capex_next,
            "change_in_working_capital": change_wc_next,
            "cash_flow": cash_flow_next,
        },
        name="terminal_year",
    )
    return AcquisitionDCFResult(
        **base.to_dict(),
        terminal_cash_flow=float(cash_flow_next),
        terminal_year=terminal_year,
    )


def control_value(
    optimal_value: FloatLike,
    status_quo_value: FloatLike,
    *,
    probability_of_management_change: FloatLike = 1.0,
) -> Any:
    r"""Value of control: optimal value minus status quo value.

    Control is worth what changes in investment, financing and dividend
    policy would add to the value of the firm. It is small for a firm run
    close to optimally and large for a badly managed one.

    Parameters
    ----------
    optimal_value : float, array_like or pandas object
        Value of the firm run optimally (by the new management).
    status_quo_value : float, array_like or pandas object
        Value of the firm with its current management and policies.
    probability_of_management_change : float, array_like or pandas object, default 1.0
        Probability that management actually changes. ``1.0`` (the book's
        case) is a buyer who takes control; for a minority stake or a
        contest of uncertain outcome the expected value of control is the
        probability times the gain. Must lie in [0, 1].

    Returns
    -------
    float, ndarray or pandas object
        :math:`p \, (V_{optimal} - V_{status\ quo})`.

    Raises
    ------
    ValueError
        If the probability lies outside [0, 1] and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    acquisition_dcf : The model behind both values.
    maximum_acquisition_price : Status quo, control and synergy combined.

    Notes
    -----
    The book sets the probability to one; the probability-weighted version
    is in Damodaran's later work on the value of control [2]_.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "The value of corporate control" and illustration 25.2.
    .. [2] A. Damodaran, "The value of control: implications for control
       premia, minority discounts and voting share differentials", working
       paper, Stern School of Business, 2005.

    Examples
    --------
    Digital Equipment optimally managed is worth $4,531.59 million against
    $2,110.41 million as it is run (book illustration 25.2):

    >>> from investval.acquisitions import control_value
    >>> round(control_value(4531.59, 2110.41), 2)
    2421.18
    >>> round(control_value(4531.59, 2110.41, probability_of_management_change=0.5), 2)
    1210.59
    """
    opt, sq, p = prepare(
        optimal_value, status_quo_value, probability_of_management_change
    )
    mask = domain_check(
        (p < 0.0) | (p > 1.0), "probability_of_management_change must lie in [0, 1]"
    )
    result = p * (opt - sq)
    return finalize(apply_mask(result, mask))


def synergy_value(
    combined_value: FloatLike, acquirer_value: FloatLike, target_value: FloatLike
) -> Any:
    r"""Value of synergy: the combined firm minus the stand-alone firms.

    Parameters
    ----------
    combined_value : float, array_like or pandas object
        Value of the combined firm with the synergy built into its cash
        flows, growth and cost of capital.
    acquirer_value : float, array_like or pandas object
        Value of the acquirer on its own.
    target_value : float, array_like or pandas object
        Value of the target on its own. Use the value *with* control (the
        optimally managed value) when control is valued separately, so that
        control is not counted twice.

    Returns
    -------
    float, ndarray or pandas object
        :math:`V_{AB} - (V_A + V_B)`.

    See Also
    --------
    acquisition_dcf : The model behind the three values.
    delayed_synergy_value : Synergy that takes time to show up.
    combined_operating_margin : The margin after cost savings.

    Notes
    -----
    Synergy has value only through the inputs of a valuation: higher cash
    flows from existing assets, higher growth, a longer growth period or a
    lower cost of capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Valuing operating synergy" and illustration 25.3.

    Examples
    --------
    Compaq and Digital (book illustration 25.3): $45,510.58 million
    combined, Compaq $38,546.91 million alone, Digital optimally managed
    $4,531.59 million. (The book prints $2,422.08 million; its own total of
    $6,964 million for Digital in illustration 25.5 confirms $2,432.08.)

    >>> from investval.acquisitions import synergy_value
    >>> round(synergy_value(45_510.58, 38_546.91, 4531.59), 2)
    2432.08
    """
    c, a, b = prepare(combined_value, acquirer_value, target_value)
    return finalize(c - (a + b))


def delayed_synergy_value(
    synergy: FloatLike, discount_rate: FloatLike, n_years: FloatLike
) -> Any:
    r"""Present value of synergy that takes several years to appear.

    Parameters
    ----------
    synergy : float, array_like or pandas object
        Value of the synergy if it were created at once.
    discount_rate : float, array_like or pandas object
        Discount rate, the cost of capital of the combined firm.
    n_years : float, array_like or pandas object
        Years before the synergy shows up; non-negative.

    Returns
    -------
    float, ndarray or pandas object
        :math:`V_{synergy} / (1 + k)^n`.

    Raises
    ------
    ValueError
        If ``discount_rate`` is not above -1 or ``n_years`` is negative and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    synergy_value : The synergy created at once.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, illustration 25.3.

    Examples
    --------
    Compaq-Digital synergy of $2,422 million that takes three years to
    create, at the combined cost of capital of 11.98 % (book illustration
    25.3):

    >>> from investval.acquisitions import delayed_synergy_value
    >>> round(delayed_synergy_value(2422.0, 0.1198, 3), 2)
    1724.86
    """
    s, r, n = prepare(synergy, discount_rate, n_years)
    mask = combine_masks(
        domain_check(r <= -1.0, "discount_rate must be greater than -1 (-100 %)"),
        domain_check(n < 0.0, "n_years must be non-negative"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = s / (1.0 + r) ** n
    return finalize(apply_mask(result, mask))


def combined_operating_margin(
    ebit: Any, revenue: Any, *, cost_savings: FloatLike = 0.0
) -> Any:
    r"""Pre-tax operating margin of a combined firm.

    Parameters
    ----------
    ebit : array_like, pandas.Series or pandas.DataFrame
        Operating income of each firm, firms along the last axis (the
        columns of a DataFrame, whose rows can be scenarios or years).
    revenue : array_like, pandas.Series or pandas.DataFrame
        Revenue of each firm, shaped like ``ebit``.
    cost_savings : float, array_like or pandas object, default 0.0
        Annual pre-tax savings from economies of scale: one amount, or one
        per scenario (a Series labelled by scenario, matched by label to
        the rows of a DataFrame ``ebit``).

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`(\sum EBIT_i + \text{savings}) / \sum R_i`. The operating
        income and revenue are summed over the firms first, so a Series of
        firms and a Series of scenarios combine into one margin per
        scenario.

    Raises
    ------
    ValueError
        If the total revenue is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    acquisition_dcf : Value the combined firm at this margin.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, illustration 25.3.

    Examples
    --------
    Compaq (EBIT $2,987 million on $25,484 million) and Digital ($522
    million on $13,046 million), with $100 million of savings (book
    illustration 25.3):

    >>> from investval.acquisitions import combined_operating_margin
    >>> round(combined_operating_margin([2987.0, 522.0], [25_484.0, 13_046.0]), 4)
    0.0911
    >>> round(
    ...     combined_operating_margin(
    ...         [2987.0, 522.0], [25_484.0, 13_046.0], cost_savings=100.0
    ...     ),
    ...     4,
    ... )
    0.0937
    """
    # Firm labels and scenario labels must not be aligned with each other:
    # sum over the firms first, then bring in the per-scenario savings.
    e, r = prepare(ebit, revenue)
    total_ebit, total_revenue, c = prepare(_firm_sum(e), _firm_sum(r), cost_savings)
    mask = domain_check(total_revenue <= 0.0, "total revenue must be positive")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = (total_ebit + c) / total_revenue
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Financial synergy
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class CombinedCostOfCapitalResult(Result):
    """Outcome of :func:`combined_cost_of_capital`.

    Attributes
    ----------
    cost_of_capital : float, ndarray or pandas.Series
        Cost of capital of the combined firm.
    cost_of_equity : float, ndarray or pandas.Series
        Equity-value-weighted average cost of equity.
    cost_of_debt : float, ndarray or pandas.Series
        Debt-value-weighted average pre-tax cost of debt (``nan`` when no
        firm has debt).
    after_tax_cost_of_debt : float, ndarray or pandas.Series
        Debt-value-weighted average after-tax cost of debt (``nan`` when no
        firm has debt).
    debt_to_capital : float, ndarray or pandas.Series
        Debt of the combined firm over its debt plus equity.
    value_weights : ndarray, pandas.Series or pandas.DataFrame
        Share of each firm in the combined value (debt plus equity).
    """

    cost_of_capital: Any
    cost_of_equity: Any
    cost_of_debt: Any
    after_tax_cost_of_debt: Any
    debt_to_capital: Any
    value_weights: Any


def combined_cost_of_capital(
    cost_of_equity: Any,
    cost_of_debt: Any,
    tax_rate: Any,
    equity: Any,
    debt: Any,
) -> CombinedCostOfCapitalResult:
    r"""Cost of capital of two or more firms combined, with no synergy.

    The cost of equity of the combined firm is the average of the costs of
    equity of the firms weighted by the market values of their equity, and
    the cost of debt the average weighted by their debt; with the weights of
    debt and equity of the combined firm the cost of capital follows (ch. 25,
    table 25.3). It equals the average of the firms' costs of capital
    weighted by firm value.

    Parameters
    ----------
    cost_of_equity : array_like, pandas.Series or pandas.DataFrame
        Cost of equity of each firm, firms along the last axis (the columns
        of a DataFrame, whose rows can be years).
    cost_of_debt : array_like, pandas.Series or pandas.DataFrame
        Pre-tax cost of debt of each firm. When the after-tax cost is
        given, pass it here with ``tax_rate=0``.
    tax_rate : float, array_like or pandas object
        Marginal tax rate, one for all firms or one per firm.
    equity : array_like, pandas.Series or pandas.DataFrame
        Market value of the equity of each firm.
    debt : array_like, pandas.Series or pandas.DataFrame
        Market value of the debt of each firm.

    Returns
    -------
    CombinedCostOfCapitalResult
        Costs of capital, equity and debt, the debt ratio and the value
        weights of the firms.

    Raises
    ------
    ValueError
        If the total equity or the total capital is not positive and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    combined_firm_value : Value the combined firm year by year.
    investval.cost_of_capital.bottom_up_beta : Beta of the combined firm.

    Notes
    -----
    .. math::

        k_e = \frac{\sum k_{e,i} E_i}{\sum E_i}, \quad
        k_d = \frac{\sum k_{d,i} D_i}{\sum D_i}, \quad
        k_c = \frac{\sum k_{e,i} E_i + \sum k_{d,i} (1 - t_i) D_i}
                   {\sum E_i + \sum D_i}.

    Combining the firms reduces the variance of earnings but not the market
    risk the costs of equity price, so a merger for diversification alone
    leaves value unchanged. A combined firm that borrows more because its
    earnings are steadier (debt capacity) does gain value; value it with the
    higher debt ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Diversification", "Debt capacity" and tables 25.3-25.4.

    Examples
    --------
    Lube & Auto (cost of equity 13.6 %, after-tax cost of debt 6 %) and
    Dalton Motors (12.5 % and 5.4 %), worth $4,020.91 and $5,760.47 million
    with 30 % debt (book table 25.3, year 1):

    >>> import numpy as np
    >>> from investval.acquisitions import combined_cost_of_capital
    >>> values = np.array([4020.91, 5760.47])
    >>> res = combined_cost_of_capital(
    ...     [0.136, 0.125], [0.06, 0.054], 0.0, 0.7 * values, 0.3 * values
    ... )
    >>> round(res.cost_of_equity, 4), round(res.cost_of_debt, 4)
    (0.1295, 0.0565)
    >>> round(res.cost_of_capital, 4)
    0.1076
    """
    ke, kd, t, e, d = prepare(cost_of_equity, cost_of_debt, tax_rate, equity, debt)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        weighted_equity = _firm_sum(ke * e)
        weighted_debt = _firm_sum(kd * d)
        weighted_after_tax = _firm_sum(kd * (1.0 - t) * d)
        total_equity = _firm_sum(e)
        total_debt = _firm_sum(d)
        total = total_equity + total_debt
        mask = combine_masks(
            domain_check(total_equity <= 0.0, "total equity must be positive"),
            domain_check(total <= 0.0, "total equity plus debt must be positive"),
        )
        firm_values = e + d
        weights: Any
        if isinstance(firm_values, pd.DataFrame):
            weights = firm_values.div(firm_values.sum(axis=1), axis=0)
        elif isinstance(firm_values, pd.Series):
            weights = firm_values / firm_values.sum()
        else:
            weights = firm_values / np.sum(firm_values, axis=-1, keepdims=True)
        out = {
            "cost_of_capital": (weighted_equity + weighted_after_tax) / total,
            "cost_of_equity": weighted_equity / total_equity,
            "cost_of_debt": weighted_debt / total_debt,
            "after_tax_cost_of_debt": weighted_after_tax / total_debt,
            "debt_to_capital": total_debt / total,
        }
    return CombinedCostOfCapitalResult(
        **{key: finalize(apply_mask(value, mask)) for key, value in out.items()},
        value_weights=finalize(weights),
    )


@dataclass(frozen=True, repr=False)
class CombinedFirmResult(DCFResult):
    """Outcome of :func:`combined_firm_value`.

    Attributes
    ----------
    value : float
        Value of the combined firm: its cash flows discounted at the
        value-weighted cost of capital of each year. With no synergy it is
        the sum of ``stand_alone_values``.
    pv_cash_flows : float
        Present value of the combined cash flows of the forecast years.
    terminal_value : float
        Sum of the terminal values of the firms.
    pv_terminal_value : float
        ``terminal_value`` discounted to today.
    projection : pandas.DataFrame
        One row per year: ``cash_flow`` (combined), ``discount_rate`` (the
        combined cost of capital), ``discount_factor``, ``present_value``.
    stand_alone_values : ndarray or pandas.Series
        Value of each firm on its own.
    weights : pandas.DataFrame
        Share of each firm in the combined value at the start of each year,
        the weights of the combined cost of capital.
    stable_discount_rate : float
        Cost of capital of the combined firm after the forecast, weighted by
        the terminal values; ``nan`` unless the stable rates are given.
    """

    stand_alone_values: Any
    weights: pd.DataFrame
    stable_discount_rate: float


def combined_firm_value(
    cash_flows: Any,
    discount_rates: Any,
    terminal_values: Any,
    *,
    stable_discount_rates: Any = None,
) -> CombinedFirmResult:
    r"""Value a combined firm whose cost of capital is weighted year by year.

    Each firm is valued on its own; the combined firm's cash flow is the
    sum of the firms' cash flows and its cost of capital in each year is
    the average of the firms' costs of capital weighted by their values at
    the start of that year. Because the relative values change over time,
    so does the combined cost of capital (ch. 25, table 25.3). The combined
    value is then exactly the sum of the stand-alone values: diversification
    alone creates no value.

    Parameters
    ----------
    cash_flows : array_like or pandas.DataFrame of shape (n_years, n_firms)
        Free cash flows to the firm of each firm, years along the rows and
        firms along the columns. A DataFrame keeps its labels.
    discount_rates : float, array_like, pandas.Series or pandas.DataFrame
        Cost of capital of each firm: one rate for all, one per firm
        (shape ``(n_firms,)``, a Series labelled by firm) or one per year
        and firm.
    terminal_values : array_like or pandas.Series of shape (n_firms,)
        Terminal value of each firm at the end of the last year.
    stable_discount_rates : array_like or pandas.Series, optional
        Stable-growth cost of capital of each firm, to report the combined
        firm's stable rate (weighted by the terminal values).

    Returns
    -------
    CombinedFirmResult
        Combined value, the projection with the combined cost of capital,
        the stand-alone values and the weights.

    Raises
    ------
    ValueError
        If the shapes do not match, or (under the default ``invalid``
        option) a rate is not above -1 or the total value is not positive
        at the start of some year.

    See Also
    --------
    combined_cost_of_capital : The same weighting with debt and equity.
    synergy_value : Value added beyond the sum of the parts.

    Notes
    -----
    With :math:`V_{i,t-1}` the value of firm *i* at the start of year *t*,

    .. math::

        k_{c,t} = \sum_i \frac{V_{i,t-1}}{\sum_j V_{j,t-1}} k_{i,t},

    and since :math:`V_{i,t-1} (1 + k_{i,t}) = CF_{i,t} + V_{i,t}` for every
    firm, the combined value is the sum of the stand-alone values.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Diversification" and table 25.3.

    Examples
    --------
    Lube & Auto (cash flow 100 growing 20 %, cost of capital 11.32 %,
    terminal value 5,796.97) and Dalton Motors (200 growing 10 %, 10.37 %,
    7,813.00), book table 25.3:

    >>> import numpy as np
    >>> from investval.acquisitions import combined_firm_value
    >>> t = np.arange(1, 6)
    >>> flows = np.column_stack([100 * 1.2**t, 200 * 1.1**t])
    >>> res = combined_firm_value(flows, [0.1132, 0.1037], [5796.97, 7813.00])
    >>> res.projection["discount_rate"].round(4).tolist()
    [0.1076, 0.1076, 0.1077, 0.1077, 0.1077]
    >>> round(res.value, 2), res.stand_alone_values.round(2).tolist()
    (9781.38, [4020.91, 5760.47])
    """
    period_index = firm_index = None
    if isinstance(cash_flows, pd.DataFrame):
        period_index, firm_index = cash_flows.index, cash_flows.columns
    cf = np.asarray(cash_flows, dtype=np.float64)
    if cf.ndim != 2:
        raise ValueError(
            f"cash_flows must be two-dimensional, years by firms; got shape {cf.shape}"
        )
    n, k = cf.shape
    if isinstance(discount_rates, pd.DataFrame) and firm_index is not None:
        discount_rates = discount_rates.reindex(index=period_index, columns=firm_index)
    elif isinstance(discount_rates, pd.Series) and firm_index is not None:
        discount_rates = discount_rates.reindex(firm_index)
    try:
        rates = np.array(
            np.broadcast_to(np.asarray(discount_rates, dtype=np.float64), (n, k))
        )
    except ValueError as exc:
        raise ValueError(
            "discount_rates must be a scalar, one rate per firm or one per year "
            f"and firm; cash_flows has shape {cf.shape}"
        ) from exc
    tv = _firm_vector(terminal_values, firm_index, k, "terminal_values")
    rate_mask = domain_check(
        rates <= -1.0, "discount_rates must be greater than -1 (-100 %)"
    )
    if rate_mask is not None:
        rates = np.where(np.asarray(rate_mask, dtype=bool), np.nan, rates)

    values = np.empty((n + 1, k))
    values[n] = tv
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for j in range(n - 1, -1, -1):
            values[j] = (cf[j] + values[j + 1]) / (1.0 + rates[j])
        start = values[:n]
        total = start.sum(axis=1)
        mask = domain_check(
            total <= 0.0,
            "the stand-alone values must add up to a positive value at the start "
            "of every year",
        )
        weights = start / total[:, None]
        combined_rates = np.sum(weights * rates, axis=1)
    if mask is not None:
        combined_rates = np.where(np.asarray(mask, dtype=bool), np.nan, combined_rates)

    flows = cf.sum(axis=1)
    base = discount_cash_flows(
        pd.Series(flows, index=period_index) if period_index is not None else flows,
        combined_rates,
        terminal_value=float(tv.sum()),
    )
    stable = float("nan")
    if stable_discount_rates is not None:
        stable_rates = _firm_vector(
            stable_discount_rates, firm_index, k, "stable_discount_rates"
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            stable = float(np.sum(tv * stable_rates) / tv.sum())
    columns = firm_index if firm_index is not None else pd.RangeIndex(k, name="firm")
    weight_table = pd.DataFrame(weights, index=base.projection.index, columns=columns)
    stand_alone = (
        pd.Series(values[0], index=firm_index, name="value")
        if firm_index is not None
        else values[0].copy()
    )
    return CombinedFirmResult(
        **base.to_dict(),
        stand_alone_values=stand_alone,
        weights=weight_table,
        stable_discount_rate=stable,
    )


@dataclass(frozen=True, repr=False)
class TaxBenefitResult(Result):
    """Outcome of :func:`nol_tax_benefit` and :func:`step_up_tax_benefit`.

    Attributes
    ----------
    value : float
        Present value of the tax savings.
    total_tax_savings : float
        Undiscounted sum of the tax savings.
    schedule : pandas.DataFrame
        One row per year with the inputs, ``tax_savings``,
        ``discount_factor`` and ``present_value``.
    """

    value: float
    total_tax_savings: float
    schedule: pd.DataFrame


def _tax_rates(tax_rate: Any, n: int) -> np.ndarray:
    rates = _per_period(tax_rate, n, "tax_rate")
    mask = domain_check((rates < 0.0) | (rates > 1.0), "tax_rate must lie in [0, 1]")
    if mask is not None:
        rates = np.where(np.asarray(mask, dtype=bool), np.nan, rates)
    return rates


def _discounted(
    savings: np.ndarray, discount_rate: Any
) -> tuple[np.ndarray, np.ndarray]:
    rates = _per_period(discount_rate, savings.size, "discount_rate")
    factors = np.asarray(tvm.cumulative_discount_factors(rates), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return factors, savings * factors


def step_up_tax_benefit(
    depreciation_before: Any,
    depreciation_after: Any,
    tax_rate: Any,
    discount_rate: Any,
) -> TaxBenefitResult:
    r"""Value of the tax savings from writing up the target's assets.

    When an acquisition lets the buyer restate the target's assets at a
    higher value, the extra depreciation saves taxes in the years it is
    charged (ch. 25, illustration 25.4).

    Parameters
    ----------
    depreciation_before : array_like or pandas.Series of shape (n,)
        Depreciation of each year without the write-up. A Series keeps its
        index (years) in the schedule.
    depreciation_after : array_like or pandas.Series of shape (n,)
        Depreciation of each year after the write-up.
    tax_rate : float, array_like or pandas.Series of shape (n,)
        Marginal tax rate, in [0, 1].
    discount_rate : float, array_like or pandas.Series of shape (n,)
        Discount rate, normally the cost of capital of the firm; per-year
        rates are compounded. Series inputs are matched by label (year).

    Returns
    -------
    TaxBenefitResult
        Present value and total of the savings and the schedule with
        ``depreciation_before``, ``depreciation_after``,
        ``change_in_depreciation``, ``tax_savings``, ``discount_factor`` and
        ``present_value``.

    Raises
    ------
    ValueError
        If the depreciation schedules differ in length, or (under the
        default ``invalid`` option) a tax rate lies outside [0, 1] or a
        discount rate is not above -1.

    See Also
    --------
    nol_tax_benefit : Tax savings from the target's operating losses.

    Notes
    -----
    Tax law limits write-ups (to fair value in the United States), and
    goodwill is usually not deductible; only depreciation the tax
    authorities accept counts here.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Tax benefits" and illustration 25.4.

    Examples
    --------
    Congoleum's buyout in 1979 (book illustration 25.4): depreciation
    before and after the write-up for 1980-1989, a 48 % tax rate and a
    14.5 % cost of capital:

    >>> from investval.acquisitions import step_up_tax_benefit
    >>> before = [8.00, 8.80, 9.68, 10.65, 11.71, 12.65, 13.66, 14.75, 15.94, 17.21]
    >>> after = [35.51, 36.26, 37.07, 37.95, 21.23, 17.50, 16.00, 14.75, 15.94, 17.21]
    >>> res = step_up_tax_benefit(before, after, 0.48, 0.145)
    >>> round(res.total_tax_savings, 2), round(res.value, 2)
    (60.66, 41.76)
    """
    depreciation_before, depreciation_after, tax_rate, discount_rate = align_pandas(
        depreciation_before, depreciation_after, tax_rate, discount_rate
    )
    before, index = as_1d(depreciation_before, "depreciation_before")
    after, index_after = as_1d(depreciation_after, "depreciation_after")
    if before.size != after.size:
        raise ValueError(
            "depreciation_before and depreciation_after must have the same length; "
            f"got {before.size} and {after.size}"
        )
    n = before.size
    rates = _tax_rates(tax_rate, n)
    change = after - before
    savings = change * rates
    factors, pv = _discounted(savings, discount_rate)
    schedule = pd.DataFrame(
        {
            "depreciation_before": before,
            "depreciation_after": after,
            "change_in_depreciation": change,
            "tax_savings": savings,
            "discount_factor": factors,
            "present_value": pv,
        },
        index=_year_index(index if index is not None else index_after, n),
    )
    return TaxBenefitResult(
        value=float(np.sum(pv)),
        total_tax_savings=float(np.sum(savings)),
        schedule=schedule,
    )


def nol_tax_benefit(
    nol: float,
    taxable_income: Any,
    tax_rate: Any,
    discount_rate: Any,
    *,
    annual_limit: float | None = None,
) -> TaxBenefitResult:
    r"""Value of a target's net operating loss to a profitable acquirer.

    A firm losing money cannot use its tax losses; a profitable acquirer
    that may carry them forward against its own income saves the taxes as
    soon as it has income to shelter (ch. 25, "Tax benefits").

    Parameters
    ----------
    nol : float
        Net operating loss carried forward by the target; non-negative.
    taxable_income : array_like or pandas.Series of shape (n,)
        Taxable income of the acquirer (or the combined firm) in each future
        year, before the target's loss; years with no taxable income shelter
        nothing. A Series keeps its index.
    tax_rate : float, array_like or pandas.Series of shape (n,)
        Marginal tax rate of the acquirer, in [0, 1].
    discount_rate : float, array_like or pandas.Series of shape (n,)
        Discount rate, the acquirer's cost of capital; per-year rates are
        compounded. Series inputs are matched by label (year).
    annual_limit : float, optional
        Largest loss that may be deducted in one year, where the tax law
        caps the use of acquired losses. ``None`` means no cap.

    Returns
    -------
    TaxBenefitResult
        Present value and total of the savings and the schedule with
        ``taxable_income``, ``beginning_nol``, ``nol_used``, ``ending_nol``,
        ``tax_savings``, ``discount_factor`` and ``present_value``. Loss left
        at the end of the schedule is not valued.

    Raises
    ------
    TypeError
        If ``nol`` is not a scalar.
    ValueError
        Under the default ``invalid`` option, if ``nol`` or
        ``annual_limit`` is negative or a tax rate lies outside [0, 1].

    See Also
    --------
    investval.cashflows.taxes_with_nol : The firm's own losses in a
        valuation.
    step_up_tax_benefit : Tax savings from writing up assets.

    Notes
    -----
    In each year the loss used is
    :math:`\min(N, \max(TI, 0), \text{limit})` and the saving is that loss
    times the tax rate. Adding the loss times the tax rate to value, as if
    the savings were immediate and certain, overstates them.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Tax benefits" and end-of-chapter problem 6.

    Examples
    --------
    A $2 billion loss used next year against $3 billion of taxable income,
    a 40 % tax rate and a 12 % cost of capital (book, ch. 25, problem 6):

    >>> from investval.acquisitions import nol_tax_benefit
    >>> round(nol_tax_benefit(2000.0, [3000.0], 0.40, 0.12).value, 2)
    714.29

    If only $200 million a year may be deducted over four years:

    >>> res = nol_tax_benefit(2000.0, [3000.0] * 4, 0.40, 0.12, annual_limit=200.0)
    >>> round(res.value, 2), float(res.schedule["ending_nol"].iloc[-1])
    (242.99, 1200.0)
    """
    taxable_income, tax_rate, discount_rate = align_pandas(
        taxable_income, tax_rate, discount_rate
    )
    income, index = as_1d(taxable_income, "taxable_income")
    n = income.size
    if np.ndim(nol) != 0:
        raise TypeError(f"nol must be a scalar; got {type(nol).__name__}")
    remaining = float(nol)
    if domain_check(remaining < 0.0, "nol must be non-negative") is not None:
        remaining = float("nan")
    limit = (
        float("inf") if annual_limit is None else _scalar(annual_limit, "annual_limit")
    )
    if domain_check(limit < 0.0, "annual_limit must be non-negative") is not None:
        limit = float("nan")
    rates = _tax_rates(tax_rate, n)
    columns = {key: np.empty(n) for key in ("beginning_nol", "nol_used", "ending_nol")}
    for i, value in enumerate(income):
        columns["beginning_nol"][i] = remaining
        used = float(np.minimum(np.minimum(remaining, np.maximum(value, 0.0)), limit))
        remaining = remaining - used
        columns["nol_used"][i] = used
        columns["ending_nol"][i] = remaining
    savings = columns["nol_used"] * rates
    factors, pv = _discounted(savings, discount_rate)
    schedule = pd.DataFrame(
        {
            "taxable_income": income,
            **columns,
            "tax_savings": savings,
            "discount_factor": factors,
            "present_value": pv,
        },
        index=_year_index(index, n),
    )
    return TaxBenefitResult(
        value=float(np.sum(pv)),
        total_tax_savings=float(np.sum(savings)),
        schedule=schedule,
    )


# ---------------------------------------------------------------------------
# Structuring and paying for the deal
# ---------------------------------------------------------------------------


def maximum_acquisition_price(
    status_quo_value: FloatLike,
    control_value: FloatLike = 0.0,
    synergy_value: FloatLike = 0.0,
    *,
    synergy_needs_target: bool = True,
) -> Any:
    r"""Most an acquirer should pay for the target's operating assets.

    The value of the target with control and synergy is a ceiling on the
    price, not a floor: paying it hands all the value created to the
    target's stockholders (ch. 25, table 25.2).

    Parameters
    ----------
    status_quo_value : float, array_like or pandas object
        Value of the target as it is run: the ceiling when the motive is
        undervaluation.
    control_value : float, array_like or pandas object, default 0.0
        Value of control (:func:`control_value`), when the buyer will change
        the way the target is run.
    synergy_value : float, array_like or pandas object, default 0.0
        Value of synergy (:func:`synergy_value`).
    synergy_needs_target : bool, default True
        Whether the synergy needs this particular target. If any firm would
        do (the acquirer brings the scarce resource), do not pay for it.

    Returns
    -------
    float, ndarray or pandas object
        :math:`V_{status\ quo} + V_{control} + V_{synergy}`, without the
        synergy when ``synergy_needs_target`` is False.

    See Also
    --------
    exchange_ratio : Turning the price into terms for a stock swap.

    Notes
    -----
    Subtract the target's debt to get the ceiling for its equity. How much
    of the synergy the acquirer can keep depends on the market price of the
    target, on which firm's contribution is scarce and on rival bidders.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, table 25.2, "Deciding on an acquisition price" and table
       25.5.

    Examples
    --------
    Digital: status quo $2,110.41 million, control $2,421.18 million,
    synergy $2,432.08 million (book table 25.5 and illustration 25.5,
    $6,964 million):

    >>> from investval.acquisitions import maximum_acquisition_price
    >>> round(maximum_acquisition_price(2110.41, 2421.18, 2432.08), 2)
    6963.67
    """
    sq, c, s = prepare(status_quo_value, control_value, synergy_value)
    result = sq + c + s if synergy_needs_target else sq + c
    return finalize(result)


def exchange_ratio(
    target_value_per_share: FloatLike, acquirer_value_per_share: FloatLike
) -> Any:
    r"""Acquirer shares to offer for each target share in a stock swap.

    Setting the ratio from values rather than market prices keeps an
    overvalued firm from gaining at the expense of an undervalued one.

    Parameters
    ----------
    target_value_per_share : float, array_like or pandas object
        Value per share of the target (with whatever control and synergy
        the acquirer is willing to pay for).
    acquirer_value_per_share : float, array_like or pandas object
        Value per share of the acquirer; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(V/\text{share})_{target} / (V/\text{share})_{acquirer}`.

    Raises
    ------
    ValueError
        If ``acquirer_value_per_share`` is not positive and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    offer_value_per_share : Value of an offer of cash and shares.

    Notes
    -----
    A ratio above this one transfers value from the acquirer's
    stockholders to the target's; below it, the other way.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Cash versus stock" and illustration 25.5.

    Examples
    --------
    Digital is worth ($6,964 - $1,006) / 146.789 = $40.59 a share, Compaq
    ($38,546.91 - $3,200) / 1,305.76 = $27.07 (book illustration 25.5):

    >>> from investval.acquisitions import exchange_ratio
    >>> round(exchange_ratio(40.59, 27.07), 2)
    1.5
    """
    t, a = prepare(target_value_per_share, acquirer_value_per_share)
    mask = domain_check(a <= 0.0, "acquirer_value_per_share must be positive")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = t / a
    return finalize(apply_mask(result, mask))


def offer_value_per_share(
    exchange_ratio: FloatLike,
    acquirer_price: FloatLike,
    *,
    cash_per_share: FloatLike = 0.0,
) -> Any:
    r"""Value per target share of an offer of cash and acquirer shares.

    Parameters
    ----------
    exchange_ratio : float, array_like or pandas object
        Acquirer shares offered per target share; non-negative.
    acquirer_price : float, array_like or pandas object
        Price (or value) per acquirer share.
    cash_per_share : float, array_like or pandas object, default 0.0
        Cash offered per target share.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\text{cash} + \text{ratio} \times P_{acquirer}`.

    Raises
    ------
    ValueError
        If ``exchange_ratio`` is negative and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    exchange_ratio : The ratio that matches value per share.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, illustration 25.5.

    Examples
    --------
    Compaq offered $30 in cash and 0.945 Compaq shares, at $27.07, per
    Digital share worth $40.59 (book illustration 25.5):

    >>> from investval.acquisitions import offer_value_per_share
    >>> offer = offer_value_per_share(0.945, 27.07, cash_per_share=30.0)
    >>> round(offer, 2), round(offer - 40.59, 2)
    (55.58, 14.99)
    """
    x, p, c = prepare(exchange_ratio, acquirer_price, cash_per_share)
    mask = domain_check(x < 0.0, "exchange_ratio must be non-negative")
    result = c + x * p
    return finalize(apply_mask(result, mask))


def market_implied_synergy(price_before: Any, price_after: Any, n_shares: Any) -> Any:
    r"""Change in the combined market value of the firms when a deal is announced.

    The market's estimate of the synergy (net of the premium transferred)
    is the change in the market value of the acquirer plus the change in
    the market value of the target.

    Parameters
    ----------
    price_before : array_like, pandas.Series or pandas.DataFrame
        Share price of each firm before the announcement, firms along the
        last axis (the columns of a DataFrame).
    price_after : array_like, pandas.Series or pandas.DataFrame
        Share price of each firm after the announcement.
    n_shares : array_like or pandas.Series
        Shares outstanding of each firm.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\sum_i (P_{i,after} - P_{i,before}) N_i`.

    See Also
    --------
    synergy_value : Synergy from valuations.

    Notes
    -----
    Studies of announcement returns find the combined value rising on
    average (7.48 % in Bradley, Desai and Kim's sample of tender offers), a
    weak test of synergy because undervaluation and control also lift it.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Empirical evidence on synergy" and end-of-chapter problem 5.

    Examples
    --------
    Aetna fell from $57 to $52.50 (400 million shares) and U.S. Healthcare
    rose from $31 to $37.50 (50 million) on the announcement (book, ch. 25,
    problem 5):

    >>> from investval.acquisitions import market_implied_synergy
    >>> market_implied_synergy([57.0, 31.0], [52.5, 37.5], [400.0, 50.0])
    -1475.0
    """
    before, after, n = prepare(price_before, price_after, n_shares)
    return finalize(_firm_sum((after - before) * n))


# ---------------------------------------------------------------------------
# Leveraged buyouts
# ---------------------------------------------------------------------------


def debt_schedule(
    principal: Any,
    interest_rate: Any,
    repayment: Any,
    n_years: int,
    *,
    first_repayment_year: Any = 1,
) -> pd.DataFrame:
    r"""Debt outstanding, interest and repayments of loans paid down in installments.

    A leveraged buyout borrows heavily and pays the debt down out of cash
    flows and asset sales; the falling debt ratio lowers the beta and the
    cost of equity year by year (see :func:`lbo_cost_of_capital`).

    Parameters
    ----------
    principal : float, array_like or pandas.Series of shape (k,)
        Amount of each tranche at the start of year 1; non-negative.
    interest_rate : float, array_like or pandas.Series of shape (k,)
        Interest rate of each tranche on the debt outstanding at the start
        of the year.
    repayment : float, array_like or pandas.Series of shape (k,)
        Annual installment of each tranche (``0`` for a bullet loan not
        repaid within the schedule); the last installment is what is left.
    n_years : int
        Number of years in the schedule.
    first_repayment_year : int, array_like of int or pandas.Series, default 1
        Year of the first installment of each tranche (1 = the first year).
        Series tranche inputs are matched by label (the tranche names).

    Returns
    -------
    pandas.DataFrame
        One row per year (index ``year``, 1 to ``n_years``) with the totals
        over the tranches: ``beginning_debt``, ``interest_expense``,
        ``repayment``, ``ending_debt`` and ``interest_rate`` (interest over
        beginning debt, the average pre-tax cost of debt of the year;
        ``nan`` in the years after the debt is repaid, when no debt is
        outstanding - :func:`lbo_cost_of_capital` gives those years the
        cost of equity).

    Raises
    ------
    ValueError
        If ``n_years`` or ``first_repayment_year`` is not a positive
        integer, the tranche inputs do not broadcast, or (under the default
        ``invalid`` option) a principal or installment is negative.

    See Also
    --------
    lbo_cost_of_capital : The cost of capital along the paydown.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Valuing a leveraged buyout" and illustration 25.6.

    Examples
    --------
    Congoleum's buyout debt (book illustration 25.6): a $125 million bank
    loan at 14 % repaid at $16.666 million a year from the first year,
    $115 million of senior notes at 11.25 % repaid at $7.636 million a year
    from the second, $92 million of subordinated notes at 12.25 % from the
    tenth:

    >>> from investval.acquisitions import debt_schedule
    >>> sched = debt_schedule(
    ...     [125.0, 115.0, 92.0],
    ...     [0.14, 0.1125, 0.1225],
    ...     [16.666, 7.636, 7.636],
    ...     10,
    ...     first_repayment_year=[1, 2, 10],
    ... )
    >>> sched.loc[1, ["beginning_debt", "interest_expense", "interest_rate"]].round(4)
    beginning_debt      332.0000
    interest_expense     41.7075
    interest_rate         0.1256
    Name: 1, dtype: float64
    """
    n = _positive_int(n_years, "n_years")
    principal, interest_rate, repayment, first_repayment_year = align_pandas(
        principal, interest_rate, repayment, first_repayment_year
    )
    try:
        p, rate, pay, first = np.broadcast_arrays(
            np.atleast_1d(np.asarray(principal, dtype=np.float64)),
            np.atleast_1d(np.asarray(interest_rate, dtype=np.float64)),
            np.atleast_1d(np.asarray(repayment, dtype=np.float64)),
            np.atleast_1d(np.asarray(first_repayment_year, dtype=np.float64)),
        )
    except ValueError as exc:
        raise ValueError(
            "principal, interest_rate, repayment and first_repayment_year must "
            "broadcast to one value per tranche"
        ) from exc
    if p.ndim != 1:
        raise ValueError("the tranche inputs must be one-dimensional")
    if np.any((first < 1) | (first != np.floor(first))):
        raise ValueError("first_repayment_year must hold positive integers")
    p = p.copy()
    mask = combine_masks(
        domain_check(p < 0.0, "principal must be non-negative"),
        domain_check(pay < 0.0, "repayment must be non-negative"),
    )
    if mask is not None:
        p = np.where(np.asarray(mask, dtype=bool), np.nan, p)
    rows = []
    balance = p
    for year in range(1, n + 1):
        due = np.where(year >= first, np.minimum(pay, balance), 0.0)
        due = np.where(np.isnan(balance), np.nan, due)
        interest = balance * rate
        rows.append((balance.sum(), interest.sum(), due.sum(), (balance - due).sum()))
        balance = balance - due
    table = pd.DataFrame(
        rows,
        columns=["beginning_debt", "interest_expense", "repayment", "ending_debt"],
        index=pd.RangeIndex(1, n + 1, name="year"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        table["interest_rate"] = table["interest_expense"] / table["beginning_debt"]
    return table


@dataclass(frozen=True, repr=False)
class LBOCostOfCapitalResult(Result):
    """Outcome of :func:`lbo_cost_of_capital`.

    Attributes
    ----------
    cost_of_capital : ndarray or pandas.Series
        Cost of capital of each year.
    schedule : pandas.DataFrame
        One row per year: ``debt``, ``equity``, ``preferred``,
        ``debt_to_capital``, ``equity_to_capital``,
        ``preferred_to_capital``, ``levered_beta``, ``cost_of_equity``,
        ``after_tax_cost_of_debt``, ``cost_of_preferred`` and
        ``cost_of_capital``.
    """

    cost_of_capital: Any
    schedule: pd.DataFrame


def lbo_cost_of_capital(
    debt: Any,
    equity: Any,
    unlevered_beta: Any,
    tax_rate: Any,
    riskfree_rate: Any,
    equity_risk_premium: Any,
    cost_of_debt: Any,
    *,
    preferred: Any = 0.0,
    cost_of_preferred: Any = 0.0,
    preferred_as_debt: bool = True,
) -> LBOCostOfCapitalResult:
    r"""Year-by-year cost of capital of a leveraged buyout.

    As the buyout pays its debt down the debt ratio falls, and with it the
    levered beta, the cost of equity and the cost of capital: each year has
    its own rate (ch. 25, illustration 25.6).

    Parameters
    ----------
    debt : array_like or pandas.Series of shape (n,)
        Debt outstanding at the start of each year. Series among the
        per-year inputs are matched by label (year).
    equity : array_like or pandas.Series of shape (n,)
        Value of equity at the start of each year; must be positive. The
        book uses estimated market values (which makes the computation
        circular); the book value of equity, last year's plus net income
        when no dividends are paid, avoids the circularity.
    unlevered_beta : float or array_like of shape (n,)
        Beta of the operating assets.
    tax_rate : float or array_like of shape (n,)
        Marginal tax rate.
    riskfree_rate : float or array_like of shape (n,)
        Risk-free rate.
    equity_risk_premium : float or array_like of shape (n,)
        Equity risk premium.
    cost_of_debt : float or array_like of shape (n,)
        Pre-tax cost of debt (for example the ``interest_rate`` of
        :func:`debt_schedule`). It is not needed in a year with no debt:
        there the cost of debt may be ``nan`` and the cost of capital is
        the cost of equity (with preferred stock, its weighted average with
        the cost of preferred).
    preferred : float or array_like of shape (n,), default 0.0
        Preferred stock outstanding.
    cost_of_preferred : float or array_like of shape (n,), default 0.0
        Cost of preferred stock; not needed in a year with no preferred
        stock.
    preferred_as_debt : bool, default True
        Lever the beta with preferred stock counted as debt,
        :math:`\beta_U [1 + (1 - t)(D + PS)/E]`, as the book's illustration
        does. False counts it without a tax shield,
        :math:`\beta_U [1 + (1 - t) D/E + PS/E]`.

    Returns
    -------
    LBOCostOfCapitalResult
        Cost of capital of each year and the schedule of weights, betas
        and component costs.

    Raises
    ------
    ValueError
        If the inputs have different lengths, or (under the default
        ``invalid`` option) equity is not positive.

    See Also
    --------
    debt_schedule : Debt outstanding along the paydown.
    lbo_valuation : Discount at these rates.
    investval.cost_of_capital.lever_beta : The levering formula.

    Notes
    -----
    For each year *t*,

    .. math::

        k_{c,t} = k_{e,t} \frac{E_t}{V_t} + k_{d,t} (1 - t) \frac{D_t}{V_t}
                  + k_{ps,t} \frac{PS_t}{V_t}, \qquad
        k_{e,t} = r_f + \beta_{L,t} \, ERP,

    with :math:`V_t = D_t + E_t + PS_t`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Valuing a leveraged buyout" and illustration 25.6.

    Examples
    --------
    Congoleum 1980-1981 (book illustration 25.6): debt $327.10 and $309.96
    million, equity $275.39 and $319.40 million, preferred stock $26.20
    million at 13.5 %, unlevered beta 1.215, tax rate 48 %, Treasury rate
    9.5 %, risk premium 5.5 %, pre-tax cost of debt 12.5625 %:

    >>> from investval.acquisitions import lbo_cost_of_capital
    >>> res = lbo_cost_of_capital(
    ...     [327.10, 309.96],
    ...     [275.39, 319.40],
    ...     1.21496,
    ...     0.48,
    ...     0.095,
    ...     0.055,
    ...     0.125625,
    ...     preferred=26.20,
    ...     cost_of_preferred=0.135,
    ... )
    >>> res.schedule["levered_beta"].round(4).tolist()
    [2.0255, 1.8799]
    >>> res.cost_of_capital.round(4).tolist()
    [0.13, 0.1329]
    """
    (
        debt,
        equity,
        preferred,
        unlevered_beta,
        tax_rate,
        riskfree_rate,
        equity_risk_premium,
        cost_of_debt,
        cost_of_preferred,
    ) = align_pandas(
        debt,
        equity,
        preferred,
        unlevered_beta,
        tax_rate,
        riskfree_rate,
        equity_risk_premium,
        cost_of_debt,
        cost_of_preferred,
    )
    d, index = as_1d(debt, "debt")
    e, index_e = as_1d(equity, "equity")
    if index is None:
        index = index_e
    n = d.size
    if e.size != n:
        raise ValueError(
            f"debt and equity must have the same length; got {n} and {e.size}"
        )
    ps = _per_period(preferred, n, "preferred")
    bu = _per_period(unlevered_beta, n, "unlevered_beta")
    t = _per_period(tax_rate, n, "tax_rate")
    rf = _per_period(riskfree_rate, n, "riskfree_rate")
    erp = _per_period(equity_risk_premium, n, "equity_risk_premium")
    kd = _per_period(cost_of_debt, n, "cost_of_debt")
    kps = _per_period(cost_of_preferred, n, "cost_of_preferred")
    mask = domain_check(e <= 0.0, "equity must be positive")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        total = d + e + ps
        if preferred_as_debt:
            beta = lever_beta(bu, (d + ps) / e, t)
        else:
            beta = lever_beta(bu, d / e, t) + bu * ps / e
        ke = capm_cost_of_equity(rf, beta, erp)
        kd_after_tax = kd * (1.0 - t)
        # A source of capital with no weight adds nothing, even when its cost
        # is undefined (the interest rate of a repaid loan is 0 / 0).
        debt_term = np.where(d == 0.0, 0.0, kd_after_tax * d)
        preferred_term = np.where(ps == 0.0, 0.0, kps * ps)
        k = (ke * e + debt_term + preferred_term) / total
        weights = {
            "debt_to_capital": d / total,
            "equity_to_capital": e / total,
            "preferred_to_capital": ps / total,
        }
    beta, ke, k = (apply_mask(x, mask) for x in (beta, ke, k))
    schedule = pd.DataFrame(
        {
            "debt": d,
            "equity": e,
            "preferred": ps,
            **weights,
            "levered_beta": beta,
            "cost_of_equity": ke,
            "after_tax_cost_of_debt": kd_after_tax,
            "cost_of_preferred": kps,
            "cost_of_capital": k,
        },
        index=_year_index(index, n),
    )
    rates = (
        schedule["cost_of_capital"].copy()
        if index is not None
        else np.asarray(k).copy()
    )
    return LBOCostOfCapitalResult(cost_of_capital=rates, schedule=schedule)


@dataclass(frozen=True, repr=False)
class LBOResult(DCFResult):
    """Outcome of :func:`lbo_valuation`.

    Attributes
    ----------
    value : float
        Value of the firm: the forecast cash flows and the terminal value
        discounted at the cumulative cost of capital.
    pv_cash_flows : float
        Present value of the cash flows of the forecast years.
    terminal_value : float
        Value at the end of the forecast,
        :math:`FCFF_{n+1} / (k_{c,n+1} - g)`.
    pv_terminal_value : float
        ``terminal_value`` discounted to today.
    projection : pandas.DataFrame
        One row per forecast year: ``cash_flow``, ``discount_rate``,
        ``discount_factor`` and ``present_value``.
    equity_value : float
        ``value`` minus the debt and preferred stock outstanding today: the
        value of the equity investors' stake.
    stable_cost_of_capital : float
        Cost of capital used for the terminal value.
    """

    equity_value: float
    stable_cost_of_capital: float


def lbo_valuation(
    fcff: Any,
    cost_of_capital: Any,
    stable_growth: float,
    *,
    debt: float = 0.0,
    preferred: float = 0.0,
) -> LBOResult:
    r"""Value a leveraged buyout with a cost of capital that changes every year.

    Parameters
    ----------
    fcff : array_like or pandas.Series of shape (n + 1,)
        Free cash flows to the firm of the forecast years followed by the
        cash flow of the first stable-growth year.
    cost_of_capital : float, array_like or pandas.Series of shape (n + 1,)
        Cost of capital of each of those years (for example from
        :func:`lbo_cost_of_capital`); the last one is the stable rate of
        the terminal value. A Series is matched to a Series ``fcff`` by
        label.
    stable_growth : float
        Growth rate after the forecast, forever.
    debt : float, default 0.0
        Debt outstanding today, subtracted for ``equity_value``.
    preferred : float, default 0.0
        Preferred stock outstanding today, subtracted for ``equity_value``.

    Returns
    -------
    LBOResult
        Value, its components, the projection and the value of equity.

    Raises
    ------
    ValueError
        If ``fcff`` has fewer than two values, the lengths differ, or (under
        the default ``invalid`` option) the stable cost of capital does not
        exceed ``stable_growth``.

    See Also
    --------
    lbo_cost_of_capital : The year-by-year rates.
    investval.tvm.cumulative_discount_factors : The discount factors.

    Notes
    -----
    The cash flow of year *t* is discounted with the product of the
    one-year factors, :math:`\prod_{i \le t} (1 + k_{c,i})^{-1}`, not with
    :math:`(1 + k_{c,t})^{-t}`. Compare the value with the total cost of
    the deal (or ``equity_value`` with the equity put in): the buyout
    creates value if it exceeds it.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 25, "Valuing a leveraged buyout" and illustration 25.6.

    Examples
    --------
    Congoleum (book illustration 25.6): cash flows for 1980-1985 and the
    costs of capital of those years, 8 % growth after 1984:

    >>> from investval.acquisitions import lbo_valuation
    >>> res = lbo_valuation(
    ...     [55.79, 53.30, 56.45, 77.09, 60.11, 72.09],
    ...     [0.13, 0.1329, 0.1366, 0.14, 0.1431, 0.1421],
    ...     0.08,
    ...     debt=327.10,
    ...     preferred=26.20,
    ... )
    >>> round(res.terminal_value, 2), round(res.value, 2)
    (1160.87, 820.21)
    >>> round(res.equity_value, 2)
    466.91
    """
    fcff, cost_of_capital = align_pandas(fcff, cost_of_capital)
    flows, index = as_1d(fcff, "fcff")
    if index is None and isinstance(cost_of_capital, pd.Series):
        index = cost_of_capital.index
    n1 = flows.size
    if n1 < 2:
        raise ValueError(
            "fcff needs at least two values: the forecast years and the first "
            "stable year"
        )
    rates = _per_period(cost_of_capital, n1, "cost_of_capital")
    g = _scalar(stable_growth, "stable_growth")
    k_stable = float(rates[-1])
    # A nan rate or growth is missing, not invalid: it propagates.
    mask = domain_check(
        k_stable <= g,
        "the stable cost of capital must be greater than stable_growth",
    )
    terminal = float("nan") if mask is not None else float(flows[-1] / (k_stable - g))
    forecast = (
        pd.Series(flows[:-1], index=index[:-1]) if index is not None else flows[:-1]
    )
    base = discount_cash_flows(forecast, rates[:-1], terminal_value=terminal)
    return LBOResult(
        **base.to_dict(),
        equity_value=base.value
        - _scalar(debt, "debt")
        - _scalar(preferred, "preferred"),
        stable_cost_of_capital=k_stable,
    )
