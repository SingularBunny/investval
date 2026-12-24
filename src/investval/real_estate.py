r"""Valuing real estate (book chapter 26).

Real estate is valued with the same principle as stocks: the value of a
property is the present value of the cash flows it is expected to generate,
discounted at a rate that reflects their risk. What differs is practice:
the cash flows are rents net of vacancies, operating expenses and capital
maintenance; the discount rate is hard to measure because properties do
not trade often; a building's life is finite, although its land is not;
and appraisers lean on capitalization rates and comparable sales (ch. 26) [1]_.

* **Discount rates** - :func:`property_cost_of_capital` (beta of the
  property class levered at the property's debt ratio, with the total beta
  of an undiversified investor) and :func:`property_interest_coverage` for
  a synthetic rating.
* **Cash flows** - :func:`effective_gross_income` (rent after vacancies and
  credit losses plus other income), :func:`property_fcff` (cash flow before
  debt payments) and :func:`property_fcfe` (cash flow to the equity
  investor after interest).
* **Discounted cash flow value** - :func:`property_dcf`, with a terminal
  value from stable growth, from an exit capitalization rate or given.
* **Capitalization rates** - :func:`capitalization_rate`,
  :func:`implied_capitalization_rate` and :func:`direct_capitalization_value`.
* **Relative valuation** - :func:`comparable_property_value` (price per
  square foot, occupancy adjustment, price over operating income or gross
  income) and :class:`HedonicPriceRegression` (price per square foot
  regressed on the characteristics of the properties).
* **Undeveloped land** - :func:`land_breakeven_appreciation` and
  :func:`land_holding_npv`.
* **Real estate businesses** - :func:`real_estate_tax_rate` (REITs and
  master limited partnerships pay no entity tax).
* **Reference tables** - :func:`asset_class_returns` (table 26.1) and
  :func:`asset_class_correlations` (table 26.2).

Rates are decimals; money and areas are in any units, used consistently.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 26,
   "Valuing real estate".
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
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from .base import BaseEstimator, RegressorMixin, check_is_fitted
from .cost_of_capital import capm_cost_of_equity, lever_beta
from .dcf import DCFResult, discount_cash_flows
from .risk import FactorRegression

__all__ = [
    "ComparablePropertyResult",
    "HedonicPriceRegression",
    "PropertyCostOfCapitalResult",
    "PropertyDCFResult",
    "asset_class_correlations",
    "asset_class_returns",
    "capitalization_rate",
    "comparable_property_value",
    "direct_capitalization_value",
    "effective_gross_income",
    "implied_capitalization_rate",
    "land_breakeven_appreciation",
    "land_holding_npv",
    "property_cost_of_capital",
    "property_dcf",
    "property_fcfe",
    "property_fcff",
    "property_interest_coverage",
    "real_estate_tax_rate",
]


_ENTITIES = ("reit", "mlp", "business_trust", "corporation")
_PASS_THROUGH = ("reit", "mlp")


def _tax_mask(t: Any) -> Any:
    return domain_check((t < 0.0) | (t > 1.0), "tax_rate must lie in [0, 1]")


def _nan_where(x: Any, flags: Any) -> Any:
    """``x`` with ``nan`` where ``flags`` (computed from ``x``) is True."""
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x.mask(flags)
    return np.where(flags, np.nan, x)


# ---------------------------------------------------------------------------
# Discount rates
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class PropertyCostOfCapitalResult(Result):
    """Outcome of :func:`property_cost_of_capital`.

    Attributes
    ----------
    levered_beta : float, ndarray or pandas object
        Beta of the property class levered at the property's debt ratio.
    total_beta : float, ndarray or pandas object
        ``levered_beta`` divided by the correlation of the investor's
        portfolio with the market; equal to it for a diversified investor.
    cost_of_equity : float, ndarray or pandas object
        CAPM cost of equity with the total beta.
    after_tax_cost_of_debt : float, ndarray or pandas object
        Cost of debt after taxes.
    cost_of_capital : float, ndarray or pandas object
        Weighted average of the cost of equity and the after-tax cost of
        debt.
    """

    levered_beta: Any
    total_beta: Any
    cost_of_equity: Any
    after_tax_cost_of_debt: Any
    cost_of_capital: Any


def property_cost_of_capital(
    unlevered_beta: FloatLike,
    debt_to_capital: FloatLike,
    tax_rate: FloatLike,
    riskfree_rate: FloatLike,
    equity_risk_premium: FloatLike,
    cost_of_debt: FloatLike,
    *,
    correlation_with_market: FloatLike = 1.0,
) -> PropertyCostOfCapitalResult:
    r"""Cost of equity and cost of capital of a real estate investment.

    The beta of the property class (from REITs, real estate firms or the
    businesses that rent the space) is levered at the debt ratio of the
    deal; an investor who is not diversified scales it up to a total beta.

    Parameters
    ----------
    unlevered_beta : float, array_like or pandas object
        Unlevered beta of the property class, for example the average of
        REITs in the same sector.
    debt_to_capital : float, array_like or pandas object
        Debt over the *value* of the property (not over its cost), in
        [0, 1).
    tax_rate : float, array_like or pandas object
        Marginal tax rate of the buyer (zero for a REIT or a master limited
        partnership, see :func:`real_estate_tax_rate`).
    riskfree_rate : float, array_like or pandas object
        Risk-free rate.
    equity_risk_premium : float, array_like or pandas object
        Equity risk premium.
    cost_of_debt : float, array_like or pandas object
        Pre-tax cost of debt, for example the rate on the mortgage loan.
    correlation_with_market : float, array_like or pandas object, default 1.0
        Correlation of the marginal investor's portfolio with the market,
        in (0, 1]. ``1.0`` is a diversified investor (a corporation, a
        REIT), the book's choice when the buyer's investors are diversified.

    Returns
    -------
    PropertyCostOfCapitalResult
        Levered and total betas, cost of equity, after-tax cost of debt and
        cost of capital.

    Raises
    ------
    ValueError
        Under the default ``invalid`` option, if ``debt_to_capital`` lies
        outside [0, 1) or ``correlation_with_market`` outside (0, 1].

    See Also
    --------
    property_dcf : Discount the property's cash flows.
    investval.cost_of_capital.lever_beta : The levering formula.
    property_interest_coverage : Coverage ratio for a synthetic rating.

    Notes
    -----
    .. math::

        \beta_L = \beta_U \left[1 + (1 - t)\frac{D}{E}\right], \quad
        \beta_{total} = \frac{\beta_L}{\rho}, \quad
        k_c = (r_f + \beta_{total} ERP) \frac{E}{V} + k_d (1 - t) \frac{D}{V}.

    Measure the debt ratio on value: $3 million borrowed against a $4
    million cost is 75 % of cost but 60 % of a $5 million value. The
    circularity (the value needs the cost of capital) can be broken by
    iterating.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Estimating discount rates" and illustration 26.1.

    Examples
    --------
    711 Third Avenue (book illustration 26.1): office REITs' unlevered beta
    0.62, 60 % debt at 6.5 %, a 38 % tax rate, a 5.4 % risk-free rate and a
    4 % risk premium:

    >>> from investval.real_estate import property_cost_of_capital
    >>> res = property_cost_of_capital(0.62, 0.60, 0.38, 0.054, 0.04, 0.065)
    >>> round(res.levered_beta, 2), round(res.cost_of_equity, 4)
    (1.2, 0.1019)
    >>> round(res.cost_of_capital, 4)
    0.0649

    An undiversified investor whose portfolio has a correlation of 0.5 with
    the market sees a class beta of 0.40 as a total beta of 0.80 (book,
    ch. 26):

    >>> property_cost_of_capital(
    ...     0.40, 0.0, 0.0, 0.05, 0.05, 0.06, correlation_with_market=0.5
    ... ).total_beta
    0.8
    """
    bu, dc, t, rf, erp, kd, rho = prepare(
        unlevered_beta,
        debt_to_capital,
        tax_rate,
        riskfree_rate,
        equity_risk_premium,
        cost_of_debt,
        correlation_with_market,
    )
    mask = combine_masks(
        domain_check((dc < 0.0) | (dc >= 1.0), "debt_to_capital must lie in [0, 1)"),
        domain_check(
            (rho <= 0.0) | (rho > 1.0), "correlation_with_market must lie in (0, 1]"
        ),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        levered = lever_beta(bu, dc / (1.0 - dc), t)
        total = levered / rho
        ke = capm_cost_of_equity(rf, total, erp)
        kd_after_tax = kd * (1.0 - t)
        k = ke * (1.0 - dc) + kd_after_tax * dc
    return PropertyCostOfCapitalResult(
        levered_beta=finalize(apply_mask(levered, mask)),
        total_beta=finalize(apply_mask(total, mask)),
        cost_of_equity=finalize(apply_mask(ke, mask)),
        after_tax_cost_of_debt=finalize(kd_after_tax),
        cost_of_capital=finalize(apply_mask(k, mask)),
    )


def property_interest_coverage(
    ebit: FloatLike, depreciation: FloatLike, interest_expense: FloatLike
) -> Any:
    r"""Interest coverage of a property, with depreciation added back.

    A property has a finite life and needs little reinvestment, so its
    ability to service a loan is measured before depreciation; the ratio
    can then be mapped to a synthetic rating and a default spread.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Operating income of the property, after depreciation.
    depreciation : float, array_like or pandas object
        Depreciation.
    interest_expense : float, array_like or pandas object
        Interest on the property's debt; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(EBIT + \text{depreciation}) / \text{interest}`.

    Raises
    ------
    ValueError
        If ``interest_expense`` is not positive and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    investval.cost_of_capital.synthetic_default_spread : Spread from the
        coverage ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "From cost of equity to cost of capital".

    Examples
    --------
    711 Third Avenue in year 1 (book illustrations 26.1-26.2): operating
    income $5.10 million after $2 million of depreciation, interest $3.96
    million:

    >>> from investval.real_estate import property_interest_coverage
    >>> round(property_interest_coverage(5.10, 2.0, 3.96), 2)
    1.79
    """
    e, d, i = prepare(ebit, depreciation, interest_expense)
    mask = domain_check(i <= 0.0, "interest_expense must be positive")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = (e + d) / i
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Cash flows
# ---------------------------------------------------------------------------


def effective_gross_income(
    rentable_area: FloatLike,
    occupancy: FloatLike,
    rent: FloatLike,
    *,
    credit_loss_rate: FloatLike = 0.0,
    other_income: FloatLike = 0.0,
    reimbursements: FloatLike = 0.0,
) -> Any:
    r"""Revenue of a rental property after vacancies and credit losses.

    Parameters
    ----------
    rentable_area : float, array_like or pandas object
        Rentable area (square feet or metres).
    occupancy : float, array_like or pandas object
        Share of the area let, in [0, 1]. Even tight markets leave some
        space vacant, and a new building takes time to fill.
    rent : float, array_like or pandas object
        Rent per unit of area, per year.
    credit_loss_rate : float, array_like or pandas object, default 0.0
        Share of rental income lost to tenants who do not pay, in [0, 1].
    other_income : float, array_like or pandas object, default 0.0
        Other revenue, for example a garage.
    reimbursements : float, array_like or pandas object, default 0.0
        Operating expenses recovered from tenants.

    Returns
    -------
    float, ndarray or pandas object
        :math:`A \times occ \times rent \times (1 - loss) + other +
        reimbursements`.

    Raises
    ------
    ValueError
        Under the default ``invalid`` option, if ``occupancy`` or
        ``credit_loss_rate`` lies outside [0, 1].

    See Also
    --------
    property_fcff : From revenue less expenses to cash flow.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Estimating cash flows: cash inflows" and illustration 26.1.

    Examples
    --------
    711 Third Avenue in year 1 (book illustration 26.1): 528,357 square
    feet, 95 % let at $28.07 x 1.03 a foot, 2.5 % credit losses, garage
    income $824,000 and $353,735 of expenses recovered from tenants:

    >>> from investval.real_estate import effective_gross_income
    >>> round(
    ...     effective_gross_income(
    ...         528_357,
    ...         0.95,
    ...         28.07 * 1.03,
    ...         credit_loss_rate=0.025,
    ...         other_income=824_000.0,
    ...         reimbursements=353_735.0,
    ...     )
    ... )
    15327047
    """
    a, occ, rent_, loss, other, reimb = prepare(
        rentable_area, occupancy, rent, credit_loss_rate, other_income, reimbursements
    )
    mask = combine_masks(
        domain_check((occ < 0.0) | (occ > 1.0), "occupancy must lie in [0, 1]"),
        domain_check(
            (loss < 0.0) | (loss > 1.0), "credit_loss_rate must lie in [0, 1]"
        ),
    )
    result = a * occ * rent_ * (1.0 - loss) + other + reimb
    return finalize(apply_mask(result, mask))


def property_fcff(
    net_operating_income: FloatLike,
    depreciation: FloatLike,
    capex: FloatLike,
    tax_rate: FloatLike,
) -> Any:
    r"""Cash flow of a property before debt payments.

    Parameters
    ----------
    net_operating_income : float, array_like or pandas object
        Revenue less operating expenses, before depreciation, interest and
        taxes (NOI).
    depreciation : float, array_like or pandas object
        Depreciation, deductible for taxes.
    capex : float, array_like or pandas object
        Capital maintenance and improvements (including improvements for
        new tenants).
    tax_rate : float, array_like or pandas object
        Marginal tax rate of the owner, in [0, 1] (zero for a REIT).

    Returns
    -------
    float, ndarray or pandas object
        :math:`NOI - t (NOI - Dep) - CapEx`.

    Raises
    ------
    ValueError
        If ``tax_rate`` lies outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    property_fcfe : The equity investor's cash flow.
    property_dcf : Discount the cash flows at the cost of capital.

    Notes
    -----
    Valuing pre-tax cash flows at a pre-tax rate, as many appraisers do,
    misses the value of the tax deductions of depreciation and interest.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Estimating cash flows" and illustration 26.1.

    Examples
    --------
    711 Third Avenue in year 1 (book illustration 26.1): NOI $7,101,363,
    depreciation $2 million, maintenance $1,545,000, a 38 % tax rate:

    >>> from investval.real_estate import property_fcff
    >>> round(property_fcff(7_101_363.0, 2_000_000.0, 1_545_000.0, 0.38))
    3617845
    """
    noi, dep, cap, t = prepare(net_operating_income, depreciation, capex, tax_rate)
    mask = _tax_mask(t)
    result = noi - t * (noi - dep) - cap
    return finalize(apply_mask(result, mask))


def property_fcfe(
    net_operating_income: FloatLike,
    interest_expense: FloatLike,
    depreciation: FloatLike,
    capex: FloatLike,
    tax_rate: FloatLike,
    *,
    net_borrowing: FloatLike = 0.0,
) -> Any:
    r"""Cash flow of a property to its equity investors.

    Parameters
    ----------
    net_operating_income : float, array_like or pandas object
        Revenue less operating expenses, before depreciation, interest and
        taxes.
    interest_expense : float, array_like or pandas object
        Interest on the property's debt.
    depreciation : float, array_like or pandas object
        Depreciation.
    capex : float, array_like or pandas object
        Capital maintenance and improvements.
    tax_rate : float, array_like or pandas object
        Marginal tax rate of the owner, in [0, 1]. Losses are assumed to
        save taxes elsewhere.
    net_borrowing : float, array_like or pandas object, default 0.0
        New debt less principal repaid (zero for an interest-only loan).

    Returns
    -------
    float, ndarray or pandas object
        :math:`(NOI - \text{interest} - Dep)(1 - t) + Dep - CapEx +
        \text{net borrowing}`.

    Raises
    ------
    ValueError
        If ``tax_rate`` lies outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    property_fcff : The cash flow before debt payments.

    Notes
    -----
    Discounted at the cost of equity, these cash flows value the equity
    stake directly. The equity value plus the debt can differ from the
    value of the whole property: a constant debt ratio in the cost of
    capital implies borrowing more as the property's value grows, and the
    tax benefits of that debt are in the property value but not in cash
    flows to equity that leave the debt unchanged (illustration 26.2).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, illustration 26.2.

    Examples
    --------
    The equity stake in 711 Third Avenue in year 1 (book illustration
    26.2): interest $3,957,737 on an interest-only loan:

    >>> from investval.real_estate import property_fcfe
    >>> round(property_fcfe(7_101_363.0, 3_957_737.0, 2_000_000.0, 1_545_000.0, 0.38))
    1164048
    """
    noi, i, dep, cap, t, nb = prepare(
        net_operating_income,
        interest_expense,
        depreciation,
        capex,
        tax_rate,
        net_borrowing,
    )
    mask = _tax_mask(t)
    result = (noi - i - dep) * (1.0 - t) + dep - cap + nb
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Discounted cash flow value
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class PropertyDCFResult(DCFResult):
    """Outcome of :func:`property_dcf`.

    Attributes
    ----------
    value : float
        Present value of the cash flows and of the terminal value: the
        value of the property (cash flows before debt, discounted at the
        cost of capital) or of the equity stake (cash flows to equity at the
        cost of equity).
    pv_cash_flows : float
        Present value of the cash flows of the forecast years.
    terminal_value : float
        Value of the property (or stake) at the end of the forecast.
    pv_terminal_value : float
        ``terminal_value`` discounted to today.
    projection : pandas.DataFrame
        One row per year: ``cash_flow``, ``discount_rate``,
        ``discount_factor`` and ``present_value``.
    terminal_capitalization_rate : float
        Income of the first year after the forecast over the terminal value:
        the exit cap rate given, or :math:`r - g` for a stable-growth
        terminal value; ``nan`` for a terminal value given directly or zero.
    """

    terminal_capitalization_rate: float


def property_dcf(
    cash_flows: Any,
    discount_rate: Any,
    *,
    stable_growth: float | None = None,
    terminal_cash_flow: float | None = None,
    terminal_value: float | None = None,
    exit_capitalization_rate: float | None = None,
    terminal_income: float | None = None,
    mid_year: bool = False,
) -> PropertyDCFResult:
    r"""Discounted cash flow value of a property or of an equity stake in it.

    Parameters
    ----------
    cash_flows : array_like or pandas.Series of shape (n,)
        Cash flows of years 1, ..., n: before debt payments
        (:func:`property_fcff`) to value the property, to equity
        (:func:`property_fcfe`) to value the stake. A Series keeps its
        index.
    discount_rate : float, array_like or pandas.Series of shape (n,)
        Cost of capital (property) or cost of equity (stake); per-year rates
        are compounded. A Series is matched to a Series ``cash_flows`` by
        label (year).
    stable_growth : float, optional
        Growth rate after year *n*, forever: the terminal value is
        ``terminal_cash_flow`` over the last discount rate minus this rate.
        Land lives forever; a building does only if maintenance keeps it
        up (capital spending equal to depreciation).
    terminal_cash_flow : float, optional
        Cash flow of year :math:`n + 1`, with ``stable_growth``; defaults to
        the last cash flow grown at ``stable_growth``.
    terminal_value : float, optional
        Terminal value given directly, for example the property's terminal
        value less the debt outstanding for an equity stake.
    exit_capitalization_rate : float, optional
        Capitalization rate applied to ``terminal_income`` (the appraiser's
        terminal value); must be positive.
    terminal_income : float, optional
        Operating income capitalized at ``exit_capitalization_rate``.
    mid_year : bool, default False
        Discount the forecast cash flows from the middle of each year. The
        terminal value is not affected: a stable-growth perpetuity or an
        exit cap rate values the cash flows after year *n* as end-of-year
        flows, and the terminal value is discounted from the end of year
        *n* (the convention of :func:`investval.dcf.discount_cash_flows`).
        If the cash flows after year *n* also arrive mid-year, multiply the
        terminal value by :math:`(1 + r)^{1/2}` and pass it as
        ``terminal_value``.

    Returns
    -------
    PropertyDCFResult
        Value, its components, the projection and the cap rate implied by
        the terminal value.

    Raises
    ------
    ValueError
        If more than one terminal value is specified, ``terminal_income``
        is missing for an exit cap rate, or (under the default ``invalid``
        option) the last discount rate does not exceed ``stable_growth`` or
        the exit cap rate is not positive.

    See Also
    --------
    property_fcff, property_fcfe : The cash flows.
    property_cost_of_capital : The discount rates.
    direct_capitalization_value : Value from a cap rate alone.

    Notes
    -----
    With none of ``stable_growth``, ``terminal_value`` and
    ``exit_capitalization_rate`` the terminal value is zero: a building at
    the end of its life with no land value. A third option, growing
    today's value at inflation (:func:`investval.tvm.future_value`),
    assumes the current value is right.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Terminal value" and illustrations 26.1-26.2.

    Examples
    --------
    711 Third Avenue (book illustration 26.1): cash flows before debt for
    five years, a cost of capital of 6.4926 %, a year-6 cash flow of
    $4,079,682 growing 3 % a year:

    >>> from investval.real_estate import property_dcf
    >>> fcff = [3_617_845, 3_761_185, 3_909_538, 4_063_068, 4_221_946]
    >>> res = property_dcf(
    ...     fcff, 0.0649256, stable_growth=0.03, terminal_cash_flow=4_079_682.37
    ... )
    >>> round(res.terminal_value / 1e6, 2), round(res.value / 1e6, 2)
    (116.81, 101.48)
    """
    cash_flows, discount_rate = align_pandas(cash_flows, discount_rate)
    flows, index = as_1d(cash_flows, "cash_flows")
    n = flows.size
    if n == 0:
        raise ValueError("cash_flows must hold at least one year")
    options = [stable_growth, terminal_value, exit_capitalization_rate]
    if sum(option is not None for option in options) > 1:
        raise ValueError(
            "give only one of stable_growth, terminal_value and "
            "exit_capitalization_rate"
        )
    if terminal_cash_flow is not None and stable_growth is None:
        raise ValueError("terminal_cash_flow needs stable_growth")
    if (exit_capitalization_rate is None) != (terminal_income is None):
        raise ValueError(
            "exit_capitalization_rate and terminal_income go together; give both"
        )
    rates = np.asarray(discount_rate, dtype=np.float64)
    try:
        rates = np.array(np.broadcast_to(rates, (n,)), dtype=np.float64)
    except ValueError as exc:
        raise ValueError(
            f"discount_rate must be a scalar or have length {n}; got shape {rates.shape}"
        ) from exc
    implied = float("nan")
    tv = 0.0
    # A nan rate, growth or cap rate is missing, not invalid: it propagates.
    if stable_growth is not None:
        g = float(stable_growth)
        r = float(rates[-1])
        next_flow = (
            float(flows[-1] * (1.0 + g))
            if terminal_cash_flow is None
            else float(terminal_cash_flow)
        )
        mask = domain_check(
            r <= g, "the last discount_rate must be greater than stable_growth"
        )
        tv = float("nan") if mask is not None else next_flow / (r - g)
        implied = float("nan") if mask is not None else r - g
    elif exit_capitalization_rate is not None and terminal_income is not None:
        cap = float(exit_capitalization_rate)
        mask = domain_check(cap <= 0.0, "exit_capitalization_rate must be positive")
        tv = float("nan") if mask is not None else float(terminal_income) / cap
        implied = float("nan") if mask is not None else cap
    elif terminal_value is not None:
        tv = float(terminal_value)
    forecast = pd.Series(flows, index=index) if index is not None else flows
    base = discount_cash_flows(forecast, rates, terminal_value=tv, mid_year=mid_year)
    return PropertyDCFResult(**base.to_dict(), terminal_capitalization_rate=implied)


# ---------------------------------------------------------------------------
# Capitalization rates
# ---------------------------------------------------------------------------


def capitalization_rate(net_operating_income: FloatLike, value: FloatLike) -> Any:
    r"""Capitalization rate: operating income over the value of a property.

    The cap rate of recent sales (or surveys of investors) is the yield
    appraisers apply to a property's income; it is the inverse of a
    value-to-income multiple.

    Parameters
    ----------
    net_operating_income : float, array_like or pandas object
        Operating income of the property (after taxes, in the book's
        valuation; appraisers often use pre-tax income).
    value : float, array_like or pandas object
        Value or sale price of the property; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`NOI / V`.

    Raises
    ------
    ValueError
        If ``value`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    direct_capitalization_value : The inverse.
    implied_capitalization_rate : The cap rate implied by a DCF model.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Terminal value: capitalization rate".

    Examples
    --------
    >>> from investval.real_estate import capitalization_rate
    >>> round(capitalization_rate(1.2 * 1.03, 12.36), 4)
    0.1
    """
    noi, v = prepare(net_operating_income, value)
    mask = domain_check(v <= 0.0, "value must be positive")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = noi / v
    return finalize(apply_mask(result, mask))


def implied_capitalization_rate(
    discount_rate: FloatLike, growth: FloatLike, *, income: str = "current"
) -> Any:
    r"""Capitalization rate implied by a discount rate and a perpetual growth rate.

    If operating income equals the cash flow (capital maintenance equals
    depreciation) and grows forever at *g*, capitalizing it is the same as
    discounting it.

    Parameters
    ----------
    discount_rate : float, array_like or pandas object
        Cost of capital (for operating income) or cost of equity (for net
        income).
    growth : float, array_like or pandas object
        Expected growth rate forever; must be below ``discount_rate``.
    income : {"current", "next"}, default "current"
        Whether the cap rate will be applied to this year's income or to
        next year's.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(r - g) / (1 + g)` for current income, :math:`r - g` for
        next year's.

    Raises
    ------
    ValueError
        If ``income`` is not a known option, or (under the default
        ``invalid`` option) ``growth`` is not below ``discount_rate``.

    See Also
    --------
    direct_capitalization_value : Value from a cap rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Terminal value: capitalization rate".

    Examples
    --------
    A 13 % cost of capital and 3 % growth (book, ch. 26, printed 9.70 %):

    >>> from investval.real_estate import implied_capitalization_rate
    >>> round(implied_capitalization_rate(0.13, 0.03), 4)
    0.0971
    >>> round(implied_capitalization_rate(0.13, 0.03, income="next"), 4)
    0.1
    """
    check_option(income, "income", ("current", "next"))
    r, g = prepare(discount_rate, growth)
    mask = combine_masks(
        domain_check(r <= g, "discount_rate must be greater than growth"),
        domain_check(g <= -1.0, "growth must be greater than -1 (-100 %)"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = r - g if income == "next" else (r - g) / (1.0 + g)
    return finalize(apply_mask(result, mask))


def direct_capitalization_value(
    net_operating_income: FloatLike, capitalization_rate: FloatLike
) -> Any:
    r"""Value of a property as its income divided by a capitalization rate.

    Parameters
    ----------
    net_operating_income : float, array_like or pandas object
        Operating income to capitalize (current or next year's, matching
        how the cap rate was set).
    capitalization_rate : float, array_like or pandas object
        Cap rate; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`NOI / \text{cap rate}`.

    Raises
    ------
    ValueError
        If ``capitalization_rate`` is not positive and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    implied_capitalization_rate : A cap rate consistent with a DCF model.
    property_dcf : Terminal value from an exit cap rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Terminal value: capitalization rate".

    Examples
    --------
    $1.2 million of income growing 3 % a year at a 13 % cost of capital
    (book, ch. 26): capitalize next year's income at 10 %:

    >>> from investval.real_estate import direct_capitalization_value
    >>> round(direct_capitalization_value(1.2 * 1.03, 0.10), 2)
    12.36
    """
    noi, cap = prepare(net_operating_income, capitalization_rate)
    mask = domain_check(cap <= 0.0, "capitalization_rate must be positive")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = noi / cap
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Relative valuation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class ComparablePropertyResult(Result):
    """Outcome of :func:`comparable_property_value`.

    Attributes
    ----------
    value_from_area : float, ndarray or pandas object
        Area of the property times the average price per unit of area.
    value_occupancy_adjusted : float, ndarray or pandas object
        The same scaled by the property's occupancy over the average
        occupancy; ``nan`` without occupancy data.
    value_from_income : float, ndarray or pandas object
        Operating income times the average price over operating income;
        ``nan`` without income data.
    value_from_gross_income : float, ndarray or pandas object
        Gross income times the average gross income multiplier; ``nan``
        without gross income data.
    price_per_area : float
        Average price per unit of area of the comparables.
    mean_occupancy : float
        Average occupancy of the comparables.
    price_to_income : float
        Average price over operating income, over the comparables that
        report a positive operating income.
    price_to_gross_income : float
        Average price over gross income (the gross income multiplier), over
        the comparables that report a positive gross income.
    comparables : pandas.DataFrame
        The comparables with the columns ``price_per_area``,
        ``price_to_income`` and ``price_to_gross_income`` added (``nan``
        where the multiple is not meaningful or the data are missing).
    """

    value_from_area: Any
    value_occupancy_adjusted: Any
    value_from_income: Any
    value_from_gross_income: Any
    price_per_area: float
    mean_occupancy: float
    price_to_income: float
    price_to_gross_income: float
    comparables: pd.DataFrame


def comparable_property_value(
    comparables: pd.DataFrame,
    area: FloatLike,
    *,
    occupancy: FloatLike | None = None,
    net_operating_income: FloatLike | None = None,
    gross_income: FloatLike | None = None,
) -> ComparablePropertyResult:
    r"""Value a property from the prices of comparable properties sold.

    Prices are standardized by size (price per square foot), by occupancy
    and by income (price over operating income, price over gross income);
    the averages of the comparables applied to the property give one value
    per measure (ch. 26, illustration 26.3).

    Parameters
    ----------
    comparables : pandas.DataFrame
        One row per comparable sale with the columns ``price`` and ``area``
        and, optionally, ``occupancy``, ``net_operating_income`` and
        ``gross_income``. Missing values (``nan``) leave that comparable out
        of the corresponding average, and so does a zero or negative income
        for the income multiples.
    area : float, array_like or pandas object
        Area of the property to value; must be positive.
    occupancy : float, array_like or pandas object, optional
        Occupancy of the property, for the occupancy-adjusted value.
    net_operating_income : float, array_like or pandas object, optional
        Operating income of the property, for the income-based value.
    gross_income : float, array_like or pandas object, optional
        Gross income (rent before expenses, before debt payments) of the
        property, for the gross income multiplier value.

    Returns
    -------
    ComparablePropertyResult
        Values from each measure, the averages and the augmented table.

    Raises
    ------
    TypeError
        If ``comparables`` is not a DataFrame.
    ValueError
        If ``price`` or ``area`` is missing, or (under the default
        ``invalid`` option) an area is not positive. Under the ``"nan"`` and
        ``"warn"`` options an invalid area blanks only the values per unit
        of area (``value_from_area``, ``value_occupancy_adjusted`` and, for
        a comparable's area, ``price_per_area``); the income values do not
        use the areas.

    See Also
    --------
    HedonicPriceRegression : Control for several characteristics at once.

    Notes
    -----
    Which value to use depends on why the property earns less (or more)
    than its comparables: weak management can be fixed by a buyer, a poor
    location or building cannot. Comparables in the same neighbourhood
    share growth and risk more closely than stocks in one industry, which
    makes the approach work better for real estate than for stocks.

    A comparable that loses money has no meaningful price-to-income
    multiple: its multiple is ``nan`` in ``comparables`` and it is left out
    of the average, as the book drops firms with negative earnings from
    averages of multiples (ch. 17, "Biases in estimating multiples"). The
    average then describes the profitable comparables only; when many
    comparables lose money, prefer the price per unit of area, or the
    aggregate multiple (total price over total income of all comparables),
    the book's remedy for that selection bias.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Relative valuation" and illustration 26.3; ch. 17,
       "Biases in estimating multiples".

    Examples
    --------
    711 Third Avenue against eight Manhattan office buildings (book
    illustration 26.3): 528,357 square feet, 95 % let:

    >>> import pandas as pd
    >>> from investval.real_estate import comparable_property_value
    >>> comps = pd.DataFrame(
    ...     {
    ...         "price": [182e6, 95e6, 70.06e6, 154.5e6, 172e6, 118e6, 59e6, 141e6],
    ...         "area": [
    ...             560_000,
    ...             456_007,
    ...             310_000,
    ...             838_680,
    ...             874_434,
    ...             507_178,
    ...             580_000,
    ...             646_000,
    ...         ],
    ...         "occupancy": [0.99, 0.95, 0.97, 0.96, 0.97, 0.95, 0.95, 0.95],
    ...     }
    ... )
    >>> res = comparable_property_value(comps, 528_357, occupancy=0.95)
    >>> round(res.price_per_area, 2), round(res.mean_occupancy, 5)
    (211.61, 0.96125)
    >>> (
    ...     round(res.value_from_area / 1e6, 3),
    ...     round(res.value_occupancy_adjusted / 1e6, 3),
    ... )
    (111.807, 110.498)
    """
    if not isinstance(comparables, pd.DataFrame):
        raise TypeError(
            f"comparables must be a pandas DataFrame; got {type(comparables).__name__}"
        )
    for column in ("price", "area"):
        if column not in comparables.columns:
            raise ValueError(f"comparables needs a {column!r} column")
    table = comparables.copy()
    price = table["price"].astype(float)
    comp_area = table["area"].astype(float)
    a, occ, noi, gross = prepare(area, occupancy, net_operating_income, gross_income)
    # Each mask blanks only the values computed from the input it checks:
    # the areas enter the values per unit of area, not the income values.
    area_mask = domain_check(a <= 0.0, "area must be positive")
    comparable_mask = domain_check(
        bool((comp_area <= 0.0).any()), "the comparables' area must be positive"
    )

    def _mean(series: pd.Series) -> float:
        values = series.to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        return float(values.mean()) if values.size else float("nan")

    def _multiple(column: str) -> Any:
        if column not in table.columns:
            return np.nan
        income = table[column].astype(float)
        # Price over zero or negative income is not a meaningful multiple:
        # those comparables are left out of the average (ch. 17).
        return (price / income).where(income > 0.0)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        table["price_per_area"] = (price / comp_area).where(~(comp_area <= 0.0))
        table["price_to_income"] = _multiple("net_operating_income")
        table["price_to_gross_income"] = _multiple("gross_income")
        per_area = (
            _mean(table["price_per_area"]) if comparable_mask is None else float("nan")
        )
        mean_occ = _mean(table["occupancy"]) if "occupancy" in table.columns else np.nan
        to_income = _mean(table["price_to_income"])
        to_gross = _mean(table["price_to_gross_income"])
        value_area = a * per_area
        value_occ = a * (occ / mean_occ) * per_area if occ is not None else np.nan * a
        value_income = noi * to_income if noi is not None else np.nan * a
        value_gross = gross * to_gross if gross is not None else np.nan * a
    return ComparablePropertyResult(
        value_from_area=finalize(apply_mask(value_area, area_mask)),
        value_occupancy_adjusted=finalize(apply_mask(value_occ, area_mask)),
        value_from_income=finalize(value_income),
        value_from_gross_income=finalize(value_gross),
        price_per_area=per_area,
        mean_occupancy=float(mean_occ),
        price_to_income=to_income,
        price_to_gross_income=to_gross,
        comparables=table,
    )


class HedonicPriceRegression(RegressorMixin, BaseEstimator):
    r"""Regression of property prices on their characteristics.

    Extends comparables to several characteristics at once: the price per
    unit of area (or another standardized price) of the properties sold is
    regressed on what makes them differ - occupancy, size, age, income -
    and the fitted line prices the property to value (ch. 26, illustration
    26.4). The least-squares fit is
    :class:`investval.risk.FactorRegression`.

    Parameters
    ----------
    fit_intercept : bool, default True
        Estimate an intercept.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Coefficients of the characteristics.
    intercept_ : float
        Intercept; 0.0 when ``fit_intercept`` is False.
    coef_standard_error_ : ndarray of shape (n_features,)
        Standard errors of the coefficients.
    intercept_standard_error_ : float
        Standard error of the intercept; ``nan`` without an intercept.
    t_values_ : ndarray of shape (n_features,)
        t-statistics of the coefficients (the numbers in brackets under a
        regression in the book).
    intercept_t_value_ : float
        t-statistic of the intercept; ``nan`` without an intercept.
    r2_ : float
        In-sample coefficient of determination.
    n_features_in_ : int
        Number of characteristics seen during :meth:`fit`.
    feature_names_in_ : ndarray of str
        Names of the characteristics, when ``X`` was a DataFrame.
    regression_ : investval.risk.FactorRegression
        The fitted least-squares regression.

    See Also
    --------
    comparable_property_value : Averages of standardized prices.

    Notes
    -----
    With few comparables and characteristics that barely differ, the
    regression is fragile; the book's example has eight buildings and one
    characteristic, and more observations and variables such as age would
    improve it.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "The regression approach" and illustration 26.4.

    Examples
    --------
    Price per square foot of the eight buildings of illustration 26.4 on
    their occupancy:

    >>> import numpy as np
    >>> from investval.real_estate import HedonicPriceRegression
    >>> occupancy = np.array([0.99, 0.95, 0.97, 0.96, 0.97, 0.95, 0.95, 0.95])
    >>> price = np.array(
    ...     [325.00, 208.33, 226.00, 184.22, 196.70, 232.66, 101.72, 218.27]
    ... )
    >>> est = HedonicPriceRegression().fit(occupancy, price)
    >>> round(est.intercept_, 1), round(float(est.coef_[0]), 1), round(est.r2_, 2)
    (-2535.5, 2857.9, 0.46)
    >>> round(float(est.predict(np.array([0.95]))[0]), 2)
    179.46
    """

    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept

    def fit(self, X: Any, y: Any) -> HedonicPriceRegression:
        """Estimate the coefficients by ordinary least squares.

        Parameters
        ----------
        X : array_like or pandas.DataFrame of shape (n_samples, n_features)
            Characteristics of the properties sold, one row per property; a
            1-D input is a single characteristic.
        y : array_like or pandas.Series of shape (n_samples,)
            Standardized prices, for example price per square foot.

        Returns
        -------
        self : HedonicPriceRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If the shapes do not match, the data are not finite, there are
            not more observations than parameters, or the characteristics
            are collinear.
        """
        ols = FactorRegression(fit_intercept=self.fit_intercept).fit(X, y)
        self.regression_ = ols
        self.coef_ = np.asarray(ols.coef_, dtype=np.float64)
        self.intercept_ = float(ols.intercept_)
        self.coef_standard_error_ = np.asarray(
            ols.coef_standard_error_, dtype=np.float64
        )
        self.intercept_standard_error_ = float(ols.intercept_standard_error_)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            self.t_values_ = self.coef_ / self.coef_standard_error_
            self.intercept_t_value_ = (
                self.intercept_ / self.intercept_standard_error_
                if self.fit_intercept
                else float("nan")
            )
        self.r2_ = float(ols.r2_)
        self.n_features_in_ = int(ols.n_features_in_)
        if hasattr(ols, "feature_names_in_"):
            self.feature_names_in_ = ols.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            # Refit on unnamed data: forget the names of an earlier fit, as
            # scikit-learn does.
            del self.feature_names_in_
        return self

    def predict(self, X: Any) -> Any:
        """Standardized prices predicted for properties with characteristics ``X``.

        Parameters
        ----------
        X : array_like or pandas.DataFrame of shape (n_samples, n_features)
            Characteristics, in the order (and with the names) of
            :meth:`fit`.

        Returns
        -------
        ndarray or pandas.Series of shape (n_samples,)
            Intercept plus coefficients times characteristics; a Series
            with the index of a pandas ``X``. Multiply by the area for the
            value of a property.
        """
        check_is_fitted(self)
        return self.regression_.predict(X)


# ---------------------------------------------------------------------------
# Undeveloped land
# ---------------------------------------------------------------------------


def land_breakeven_appreciation(
    cost_of_capital: FloatLike, property_tax_rate: FloatLike
) -> Any:
    r"""Price appreciation that makes holding undeveloped land break even.

    Land held for speculation pays no cash flows and costs property taxes
    every year, so its price must rise by the cost of capital plus the tax
    rate for the investment to have a zero net present value.

    Parameters
    ----------
    cost_of_capital : float, array_like or pandas object
        Cost of capital of the investor.
    property_tax_rate : float, array_like or pandas object
        Annual property tax as a share of the land's estimated value;
        non-negative.

    Returns
    -------
    float, ndarray or pandas object
        :math:`k + \tau`.

    Raises
    ------
    ValueError
        If ``property_tax_rate`` is negative and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    land_holding_npv : The net present value of holding land.

    Notes
    -----
    The rule assumes the tax is charged on each year's estimated value; a
    tax on the original cost needs a lower appreciation. Land can also be
    valued as an option to develop it (ch. 28): with volatile land prices,
    buying can make sense even when expected appreciation is below this
    rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, box "Speculative investments in undeveloped land".

    Examples
    --------
    A 10 % cost of capital and a 2 % property tax (book, ch. 26):

    >>> from investval.real_estate import land_breakeven_appreciation
    >>> round(land_breakeven_appreciation(0.10, 0.02), 4)
    0.12
    """
    k, tau = prepare(cost_of_capital, property_tax_rate)
    mask = domain_check(tau < 0.0, "property_tax_rate must be non-negative")
    return finalize(apply_mask(k + tau, mask))


def land_holding_npv(
    land_value: FloatLike,
    appreciation: FloatLike,
    cost_of_capital: FloatLike,
    property_tax_rate: FloatLike,
    n_years: FloatLike,
) -> Any:
    r"""Net present value of buying land, paying its taxes and selling it later.

    Parameters
    ----------
    land_value : float, array_like or pandas object
        Price of the land today.
    appreciation : float, array_like or pandas object
        Expected annual increase in the price of the land.
    cost_of_capital : float, array_like or pandas object
        Cost of capital of the investor.
    property_tax_rate : float, array_like or pandas object
        Annual property tax as a share of the land's value at the start of
        each year, paid at the end of the year; non-negative.
    n_years : float, array_like or pandas object
        Holding period in years; non-negative.

    Returns
    -------
    float, ndarray or pandas object
        :math:`V_0 \left[\left(\frac{1 + g}{1 + k}\right)^n - 1 - \tau
        \sum_{t=1}^{n} \frac{(1 + g)^{t-1}}{(1 + k)^t}\right]`.

    Raises
    ------
    ValueError
        Under the default ``invalid`` option, if ``property_tax_rate`` or
        ``n_years`` is negative, or a rate is not above -1.

    See Also
    --------
    land_breakeven_appreciation : The appreciation that gives a zero NPV.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, box "Speculative investments in undeveloped land".

    Examples
    --------
    Land worth $100 bought for five years, at a 10 % cost of capital and a
    2 % property tax: 12 % appreciation breaks even, 15 % creates value:

    >>> from investval.real_estate import land_holding_npv
    >>> abs(land_holding_npv(100.0, 0.12, 0.10, 0.02, 5)) < 1e-9
    True
    >>> round(land_holding_npv(100.0, 0.15, 0.10, 0.02, 5), 2)
    14.93
    """
    v, g, k, tau, n = prepare(
        land_value, appreciation, cost_of_capital, property_tax_rate, n_years
    )
    mask = combine_masks(
        domain_check(tau < 0.0, "property_tax_rate must be non-negative"),
        domain_check(n < 0.0, "n_years must be non-negative"),
        domain_check(k <= -1.0, "cost_of_capital must be greater than -1 (-100 %)"),
        domain_check(g <= -1.0, "appreciation must be greater than -1 (-100 %)"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Taxes of year t are tau V0 (1 + g)^(t - 1): a growing annuity. The
        # rates were checked above; nan stands in for the invalid ones so
        # that the annuity does not report them a second time.
        taxes = tvm.growing_annuity_present_value(
            1.0, _nan_where(k, k <= -1.0), _nan_where(g, g <= -1.0), n
        )
        result = v * (((1.0 + g) / (1.0 + k)) ** n - 1.0 - tau * taxes)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Real estate businesses
# ---------------------------------------------------------------------------


def real_estate_tax_rate(entity: str, marginal_tax_rate: FloatLike) -> Any:
    """Tax rate to use in valuing a real estate business, by its legal form.

    Parameters
    ----------
    entity : {"reit", "mlp", "business_trust", "corporation"}
        Organizational form: real estate investment trust, master limited
        partnership, business trust or real estate corporation.
    marginal_tax_rate : float, array_like or pandas object
        Marginal corporate tax rate.

    Returns
    -------
    float, ndarray or pandas object
        Zero for REITs and master limited partnerships, which are taxed
        only at the level of their investors; ``marginal_tax_rate`` for
        business trusts and corporations, taxed at the entity level and
        again on dividends.

    Raises
    ------
    ValueError
        If ``entity`` is not one of the four forms.

    See Also
    --------
    property_cost_of_capital : Uses the tax rate in the cost of capital.
    property_fcff : Uses it in the cash flows.

    Notes
    -----
    A zero tax rate does not mean depreciation and interest save no taxes:
    the savings pass through to the investors. REITs must distribute 95 %
    of their taxable income (the U.S. rule at the time of the book, now
    90 %), so without external financing they grow slowly however well
    they are run: ``investval.growth.fundamental_growth_eps(0.05, roe)``.
    Master limited partnerships pay out most of their income too.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Valuing real estate businesses: organizational structure".

    Examples
    --------
    >>> from investval.real_estate import real_estate_tax_rate
    >>> real_estate_tax_rate("reit", 0.38), real_estate_tax_rate("corporation", 0.38)
    (0.0, 0.38)
    """
    check_option(entity, "entity", _ENTITIES)
    (t,) = prepare(marginal_tax_rate)
    result = 0.0 * t if entity in _PASS_THROUGH else t
    return finalize(result)


# ---------------------------------------------------------------------------
# Reference tables
# ---------------------------------------------------------------------------

# Table 26.1, pp. 1016-1017 of the Russian edition: annual returns by asset
# class (arithmetic mean, standard deviation, geometric mean), data through
# 2010.
_ASSET_CLASS_RETURNS = (
    ("Stocks", "Bloomberg", "1928-2010", "dividends + price appreciation", 0.1131, 0.2021, 0.0932),
    ("Treasury bonds", "Federal Reserve", "1928-2010", "total return, 10-year bonds", 0.0528, 0.0774, 0.0501),
    ("Treasury bills", "Federal Reserve", "1928-2010", "3-month bills", 0.0370, 0.0304, 0.0366),
    ("Corporate bonds", "Federal Reserve", "1928-2010", "total return, Baa bonds", 0.0615, 0.0966, 0.0585),
    ("Equity REITs", "FTSE", "1971-2010", "dividends + price appreciation", 0.1187, 0.2164, 0.0951),
    ("Mortgage REITs", "FTSE", "1971-2010", "dividends + price appreciation", 0.0936, 0.3056, 0.0497),
    ("All REITs", "FTSE", "1971-2010", "dividends + price appreciation", 0.1375, 0.1894, 0.1201),
    ("Commercial real estate", "NCREIF", "1978-2010", "total return, appraised values", 0.0922, 0.0821, 0.0890),
    ("Residential real estate", "Case-Shiller", "1987-2010", "transaction prices", 0.0328, 0.0751, 0.0301),
    ("Farmland", "NCREIF", "1978-2010", "total return, appraised values", 0.1124, 0.0744, 0.1066),
)  # fmt: skip

# Table 26.2, p. 1018 of the Russian edition: correlations, 1947-1982 (source:
# Ibbotson and Brinson, 1996). Lower triangle, row by row.
_CORRELATION_LABELS = (
    "Ibbotson-Siegel",
    "CREF",
    "Housing",
    "Case-Shiller",
    "Farmland",
    "S&P 500",
    "Treasury bonds",
    "Treasury bills",
    "Inflation",
)
_CORRELATION_ROWS = (
    (1.00,),
    (0.79, 1.00),
    (0.52, 0.12, 1.00),
    (0.26, 0.16, 0.62, 1.00),
    (0.06, -0.06, 0.51, 0.49, 1.00),
    (0.16, 0.25, -0.13, -0.20, -0.10, 1.00),
    (-0.04, 0.01, -0.22, -0.54, -0.44, 0.11, 1.00),
    (0.53, 0.42, 0.13, -0.56, -0.32, -0.07, 0.48, 1.00),
    (0.70, 0.35, 0.77, 0.56, 0.49, -0.02, -0.17, 0.25, 1.00),
)


def asset_class_returns() -> pd.DataFrame:
    """Historical returns of stocks, bonds and real estate (book table 26.1).

    Returns
    -------
    pandas.DataFrame
        One row per asset class with the columns ``source``, ``period``,
        ``note``, ``arithmetic_mean``, ``standard_deviation`` and
        ``geometric_mean`` (annual, as decimals). ``attrs["source"]`` and
        ``attrs["as_of"]`` describe the data. A new copy on every call.

    See Also
    --------
    asset_class_correlations : Correlations between the asset classes.

    Notes
    -----
    Returns of appraisal-based indices (NCREIF) are smoothed and serially
    correlated, which understates their volatility; REITs behave more like
    stocks than the other real estate series.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, table 26.1.

    Examples
    --------
    >>> from investval.real_estate import asset_class_returns
    >>> asset_class_returns().loc[
    ...     ["Stocks", "Commercial real estate"], "standard_deviation"
    ... ]
    Stocks                    0.2021
    Commercial real estate    0.0821
    Name: standard_deviation, dtype: float64
    """
    table = pd.DataFrame(
        list(_ASSET_CLASS_RETURNS),
        columns=[
            "asset_class",
            "source",
            "period",
            "note",
            "arithmetic_mean",
            "standard_deviation",
            "geometric_mean",
        ],
    ).set_index("asset_class")
    table.index.name = None
    table.attrs["source"] = (
        "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), table 26.1 "
        "(Bloomberg, Federal Reserve, FTSE, NCREIF, Case-Shiller)"
    )
    table.attrs["as_of"] = "2010"
    return table


def asset_class_correlations() -> pd.DataFrame:
    """Correlations between real estate and financial assets, 1947-1982 (book table 26.2).

    Returns
    -------
    pandas.DataFrame
        Symmetric correlation matrix of the Ibbotson-Siegel and CREF real
        estate indices, house prices, the Case-Shiller index, farmland, the
        S&P 500, Treasury bonds, Treasury bills and inflation, with
        ``attrs["source"]`` and ``attrs["as_of"]``. A new copy on every
        call.

    See Also
    --------
    asset_class_returns : Returns of the asset classes.

    Notes
    -----
    Real estate correlated weakly or negatively with financial assets in
    this period and positively with inflation; the book warns that with
    securitization the correlations have risen, so the old advice to
    diversify into real estate may no longer hold.

    As printed, the matrix is not positive semi-definite: its smallest
    eigenvalue is about -0.04, so some portfolio would get a negative
    variance from it. Read it pair by pair; before using it for portfolio
    variances or simulations, replace it with the nearest valid
    correlation matrix.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, table 26.2 (from Ibbotson and Brinson, 1996).

    Examples
    --------
    >>> from investval.real_estate import asset_class_correlations
    >>> asset_class_correlations().loc["Housing", ["S&P 500", "Inflation"]]
    S&P 500     -0.13
    Inflation    0.77
    Name: Housing, dtype: float64
    """
    k = len(_CORRELATION_LABELS)
    matrix = np.eye(k)
    for i, row in enumerate(_CORRELATION_ROWS):
        for j, value in enumerate(row):
            matrix[i, j] = matrix[j, i] = value
    table = pd.DataFrame(matrix, index=_CORRELATION_LABELS, columns=_CORRELATION_LABELS)
    table.attrs["source"] = (
        "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), table 26.2, "
        "from Ibbotson and Brinson (1996)"
    )
    table.attrs["as_of"] = "1947-1982"
    return table
