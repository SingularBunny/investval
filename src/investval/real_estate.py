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
  investor after interest), taxed at one marginal rate or under a regime
  of :mod:`investval.tax` (``tax=``) when the owner's tax is not a rate.
* **Discounted cash flow value** - :func:`property_dcf`, with a terminal
  value from stable growth, from an exit capitalization rate or given.
* **Capitalization rates** - :func:`capitalization_rate`,
  :func:`implied_capitalization_rate` and :func:`direct_capitalization_value`.
* **Relative valuation** - :func:`comparable_property_value` (price per
  square foot, occupancy adjustment, price over operating income or gross
  income) and :class:`HedonicPriceRegression` (price per square foot
  regressed on the characteristics of the properties).
* **Size and stability of comparables** (additions to the book) -
  :func:`price_area_elasticity` (slope of log price on log area, after
  Rosen's hedonic regression), used by the ``area_elasticity`` option of
  :func:`comparable_property_value`; :func:`comparable_median_value` (the
  median comparable scaled to the property's area, with the jackknife
  shift of Efron's leave-one-out resampling as a stability check).
* **Choosing comparables and testing the choice** (additions to the book) -
  :func:`select_comparables` (the subject's own building first, as the
  Fannie Mae Selling Guide prefers, then a radius widened until it holds
  enough, with the basis of the choice recorded),
  :func:`gaussian_distance_weights` (the kernel of geographically weighted
  regression of Brunsdon, Fotheringham and Charlton),
  :func:`adaptive_comparable_value` (selection, optional distance weights
  and :func:`comparable_median_value` in one step) and
  :func:`comparable_backtest` (each removed listing valued from the
  listings live with it, the share of hits reported by basis).
* **Undeveloped land** - :func:`land_breakeven_appreciation` and
  :func:`land_holding_npv`.
* **Reservation price** (an addition to the book) - :func:`reservation_price`,
  the highest price that earns an investor's required return with a resale
  at the end (the investment value of IVS 104), and
  :func:`breakeven_appreciation`, the price growth a given price needs.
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
from .stats import weighted_median
from .tax import TaxRegime

__all__ = [
    "AdaptiveComparableResult",
    "BreakevenAppreciationResult",
    "ComparableBacktestResult",
    "ComparableMedianResult",
    "ComparablePropertyResult",
    "ComparableSelectionResult",
    "HedonicPriceRegression",
    "PriceAreaElasticityResult",
    "PropertyCostOfCapitalResult",
    "PropertyDCFResult",
    "adaptive_comparable_value",
    "asset_class_correlations",
    "asset_class_returns",
    "breakeven_appreciation",
    "capitalization_rate",
    "comparable_backtest",
    "comparable_median_value",
    "comparable_property_value",
    "direct_capitalization_value",
    "effective_gross_income",
    "gaussian_distance_weights",
    "implied_capitalization_rate",
    "land_breakeven_appreciation",
    "land_holding_npv",
    "price_area_elasticity",
    "property_cost_of_capital",
    "property_dcf",
    "property_fcfe",
    "property_fcff",
    "property_interest_coverage",
    "real_estate_tax_rate",
    "reservation_price",
    "select_comparables",
]


_ENTITIES = ("reit", "mlp", "business_trust", "corporation")
_PASS_THROUGH = ("reit", "mlp")


def _tax_mask(t: Any) -> Any:
    return domain_check((t < 0.0) | (t > 1.0), "tax_rate must lie in [0, 1]")


def _owner_tax(
    noi: Any,
    interest: Any,
    dep: Any,
    capex: Any,
    tax_rate: Any,
    tax: Any,
    operating_expenses: Any,
) -> tuple[Any, Any]:
    """Tax of the year from a marginal rate or a regime, and its domain mask.

    The marginal rate is :class:`~investval.tax.FlatTax` written out, so
    that ``tax_rate=t`` and ``tax=FlatTax(t)`` give identical numbers.
    """
    if (tax_rate is None) == (tax is None):
        raise ValueError("give exactly one of tax_rate and tax")
    if tax is None:
        (t,) = prepare(tax_rate)
        return t * (noi - interest - dep), _tax_mask(t)
    if not isinstance(tax, TaxRegime):
        raise TypeError(
            f"tax must be a TaxRegime of investval.tax; got {type(tax).__name__}"
        )
    if operating_expenses is None and tax.needs_revenue:
        raise ValueError(
            f"{type(tax).__name__} taxes revenue, not net operating income: "
            "give operating_expenses (revenue = net_operating_income + "
            "operating_expenses)"
        )
    (opex,) = prepare(0.0 if operating_expenses is None else operating_expenses)
    noi, opex = align_pandas(noi, opex)
    res = tax.breakdown(
        noi + opex,
        operating_expenses=opex,
        interest_expense=interest,
        depreciation=dep,
        capex=capex,
    )
    return res.total, None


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
    tax_rate: FloatLike | None = None,
    *,
    tax: TaxRegime | None = None,
    operating_expenses: FloatLike | None = None,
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
    tax_rate : float, array_like or pandas object, optional
        Marginal tax rate of the owner, in [0, 1] (zero for a REIT). Give
        either this or ``tax``.
    tax : TaxRegime, optional
        A tax regime of :mod:`investval.tax` instead of one rate, for
        owners whose tax is not a rate on income (a sole proprietor on a
        simplified system, a progressive personal income tax). The tax
        subtracted is the regime's
        :attr:`~investval.tax.TaxBreakdownResult.total`; read the
        components with :meth:`~investval.tax.TaxRegime.breakdown`.
    operating_expenses : float, array_like or pandas object, optional
        Operating expenses behind ``net_operating_income``, so that revenue
        is their sum. Required with a regime that taxes revenue
        (``tax.needs_revenue``); zero otherwise.

    Returns
    -------
    float, ndarray or pandas object
        :math:`NOI - t (NOI - Dep) - CapEx`, or :math:`NOI - T - CapEx`
        with the regime's tax :math:`T`.

    Raises
    ------
    ValueError
        If not exactly one of ``tax_rate`` and ``tax`` is given, if
        ``operating_expenses`` is missing for a regime on revenue, or if
        ``tax_rate`` lies outside [0, 1] and the ``invalid`` option is
        ``"raise"``.
    TypeError
        If ``tax`` is not a :class:`~investval.tax.TaxRegime`.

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
    noi, dep, cap = prepare(net_operating_income, depreciation, capex)
    taxes, mask = _owner_tax(noi, 0.0, dep, cap, tax_rate, tax, operating_expenses)
    result = noi - taxes - cap
    return finalize(apply_mask(result, mask))


def property_fcfe(
    net_operating_income: FloatLike,
    interest_expense: FloatLike,
    depreciation: FloatLike,
    capex: FloatLike,
    tax_rate: FloatLike | None = None,
    *,
    net_borrowing: FloatLike = 0.0,
    tax: TaxRegime | None = None,
    operating_expenses: FloatLike | None = None,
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
    tax_rate : float, array_like or pandas object, optional
        Marginal tax rate of the owner, in [0, 1]. Losses are assumed to
        save taxes elsewhere. Give either this or ``tax``.
    net_borrowing : float, array_like or pandas object, default 0.0
        New debt less principal repaid (zero for an interest-only loan).
    tax : TaxRegime, optional
        A tax regime of :mod:`investval.tax` instead of one rate. The tax
        subtracted is the regime's
        :attr:`~investval.tax.TaxBreakdownResult.total` on the year's
        revenue, operating expenses, interest, depreciation and capital
        spending; each regime decides what it deducts.
    operating_expenses : float, array_like or pandas object, optional
        Operating expenses behind ``net_operating_income``, so that revenue
        is their sum. Required with a regime that taxes revenue
        (``tax.needs_revenue``); zero otherwise.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(NOI - \text{interest} - Dep)(1 - t) + Dep - CapEx +
        \text{net borrowing}`, or :math:`NOI - \text{interest} - T -
        CapEx + \text{net borrowing}` with the regime's tax :math:`T`.

    Raises
    ------
    ValueError
        If not exactly one of ``tax_rate`` and ``tax`` is given, if
        ``operating_expenses`` is missing for a regime on revenue, or if
        ``tax_rate`` lies outside [0, 1] and the ``invalid`` option is
        ``"raise"``.
    TypeError
        If ``tax`` is not a :class:`~investval.tax.TaxRegime`.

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
    noi, i, dep, cap, nb = prepare(
        net_operating_income, interest_expense, depreciation, capex, net_borrowing
    )
    taxes, mask = _owner_tax(noi, i, dep, cap, tax_rate, tax, operating_expenses)
    result = noi - i - taxes - cap + nb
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
    r"""Outcome of :func:`comparable_property_value`.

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
    value_size_adjusted : float, ndarray or pandas object
        Average of the comparables' prices, each scaled to the property's
        area with the price-to-area elasticity: :math:`\overline{P_i
        (S / S_i)^\beta}`; ``nan`` without ``area_elasticity``.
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
    price_per_scaled_area : float
        Average of :math:`P_i / S_i^\beta`, the price per unit of area
        raised to the elasticity (the price per unit of area when
        :math:`\beta = 1`); ``nan`` without ``area_elasticity``.
    area_elasticity : float or None
        The elasticity used, or None.
    comparables : pandas.DataFrame
        The comparables with the columns ``price_per_area``,
        ``price_to_income`` and ``price_to_gross_income`` added (``nan``
        where the multiple is not meaningful or the data are missing), and
        ``price_per_scaled_area`` with ``area_elasticity``.
    """

    value_from_area: Any
    value_occupancy_adjusted: Any
    value_from_income: Any
    value_from_gross_income: Any
    value_size_adjusted: Any
    price_per_area: float
    mean_occupancy: float
    price_to_income: float
    price_to_gross_income: float
    price_per_scaled_area: float
    area_elasticity: float | None
    comparables: pd.DataFrame


def comparable_property_value(
    comparables: pd.DataFrame,
    area: FloatLike,
    *,
    occupancy: FloatLike | None = None,
    net_operating_income: FloatLike | None = None,
    gross_income: FloatLike | None = None,
    area_elasticity: float | None = None,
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
    area_elasticity : float, optional
        Elasticity :math:`\beta` of price with respect to area
        (:func:`price_area_elasticity`), for the size-adjusted value: each
        comparable's price is scaled to the property's area by
        :math:`(S / S_i)^\beta` before averaging. An addition to the book.
        ``nan`` propagates to the size-adjusted value.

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
    price_area_elasticity : Estimate the elasticity for ``area_elasticity``.
    comparable_median_value : The median comparable and its stability.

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

    The price per unit of area assumes that price is proportional to area.
    When it grows more slowly (an elasticity :math:`\beta < 1`, common for
    small units such as parking spaces or studio flats), dividing by area
    overvalues properties larger than their comparables and undervalues
    smaller ones. The size-adjusted value scales each comparable by
    :math:`(S / S_i)^\beta`: :math:`\beta = 1` gives ``value_from_area``,
    :math:`\beta = 0` the average price.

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

    With price rising a little more slowly than area (an elasticity of
    0.9), each comparable is scaled to 528,357 square feet first:

    >>> res = comparable_property_value(comps, 528_357, area_elasticity=0.9)
    >>> round(res.value_size_adjusted / 1e6, 3)
    112.495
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
    if area_elasticity is not None and not np.isscalar(area_elasticity):
        raise TypeError("area_elasticity must be a number")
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
        per_scaled = float("nan")
        value_size = np.nan * a
        if area_elasticity is not None:
            beta = float(area_elasticity)
            table["price_per_scaled_area"] = (price / comp_area**beta).where(
                ~(comp_area <= 0.0)
            )
            if comparable_mask is None:
                per_scaled = _mean(table["price_per_scaled_area"])
            value_size = a**beta * per_scaled
    return ComparablePropertyResult(
        value_from_area=finalize(apply_mask(value_area, area_mask)),
        value_occupancy_adjusted=finalize(apply_mask(value_occ, area_mask)),
        value_from_income=finalize(value_income),
        value_from_gross_income=finalize(value_gross),
        value_size_adjusted=finalize(apply_mask(value_size, area_mask)),
        price_per_area=per_area,
        mean_occupancy=float(mean_occ),
        price_to_income=to_income,
        price_to_gross_income=to_gross,
        price_per_scaled_area=per_scaled,
        area_elasticity=None if area_elasticity is None else float(area_elasticity),
        comparables=table,
    )


@dataclass(frozen=True, repr=False)
class PriceAreaElasticityResult(Result):
    r"""Outcome of :func:`price_area_elasticity`.

    Attributes
    ----------
    elasticity : float
        Slope :math:`\beta` of the log price on the log area: the
        percentage change in price for a 1 % larger area.
    standard_error : float
        Standard error of the slope (ordinary least squares).
    intercept : float
        Intercept of the regression, the log price of a unit of area.
    r2 : float
        Share of the variance of the log price explained.
    n_observations : int
        Number of observations used (with a positive, finite price and
        area).
    """

    elasticity: float
    standard_error: float
    intercept: float
    r2: float
    n_observations: int


def price_area_elasticity(price: Any, area: Any) -> PriceAreaElasticityResult:
    r"""Elasticity of price with respect to area: the slope of log price on log area.

    Comparing properties by price per unit of area assumes that price is
    proportional to area. Small units often break that rule: a parking
    space twice as large does not sell for twice as much. The regression

    .. math::

        \ln P_i = \alpha + \beta \ln S_i + \varepsilon_i

    measures by how much: :math:`\beta = 1` means price proportional to
    area (compare per unit of area), :math:`\beta = 0` means area does not
    matter (compare whole units), and markets fall in between. Pass the
    estimate to ``area_elasticity`` of :func:`comparable_property_value`
    or :func:`comparable_median_value`. An addition to the book: the
    log-linear hedonic regression of Rosen [2]_ with area as the only
    characteristic.

    Parameters
    ----------
    price : array_like or pandas.Series of shape (n,)
        Prices of properties of one type (sales or asking prices; rents
        work the same way).
    area : array_like or pandas.Series of shape (n,)
        Their areas. Two Series are matched by label.

    Returns
    -------
    PriceAreaElasticityResult
        The elasticity, its standard error, the intercept, :math:`R^2` and
        the number of observations.

    Raises
    ------
    ValueError
        If the inputs are not one-dimensional or differ in length, fewer
        than three observations remain, the areas are all equal, or (under
        the default ``invalid`` option) a price or an area is zero or
        negative. Under ``"warn"`` and ``"nan"`` such observations are left
        out; missing values (``nan``) are always left out.

    See Also
    --------
    HedonicPriceRegression : Prices on several characteristics.
    comparable_property_value : Use the elasticity to compare by size.

    Notes
    -----
    Estimate the elasticity on many observations of one property type and
    keep it as a property of the type: on a handful of comparables the
    slope is set by the two extreme areas. Check the standard error, and
    distrust an estimate below 0 or above 1, which points at mixed
    property types or listings priced mechanically per unit of area rather
    than at a market fact. Listings priced at a fixed rate per unit of area
    (for example a seller's whole building at one rate) pull the estimate
    towards 1; remove them first.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Relative valuation".
    .. [2] S. Rosen, "Hedonic Prices and Implicit Markets: Product
       Differentiation in Pure Competition", *Journal of Political
       Economy* 82(1), 1974, pp. 34-55, https://doi.org/10.1086/260169.

    Examples
    --------
    Prices that grow with the square root of the area:

    >>> import numpy as np
    >>> from investval.real_estate import price_area_elasticity
    >>> area = np.array([10.0, 12.0, 14.0, 18.0, 25.0])
    >>> res = price_area_elasticity(1e6 * np.sqrt(area / 14.0), area)
    >>> round(res.elasticity, 3), res.n_observations
    (0.5, 5)
    """
    price, area = align_pandas(price, area)
    p = np.asarray(price, dtype=np.float64)
    s = np.asarray(area, dtype=np.float64)
    if p.ndim != 1 or s.ndim != 1:
        raise ValueError("price and area must be one-dimensional")
    if p.shape != s.shape:
        raise ValueError(
            f"price and area must have the same length; got {p.size} and {s.size}"
        )
    known = np.isfinite(p) & np.isfinite(s)
    domain_check(known & ((p <= 0.0) | (s <= 0.0)), "price and area must be positive")
    keep = known & (p > 0.0) & (s > 0.0)
    n = int(keep.sum())
    if n < 3:
        raise ValueError(
            f"need at least 3 observations with a positive price and area; got {n}"
        )
    x, y = np.log(s[keep]), np.log(p[keep])
    if np.ptp(x) == 0.0:
        raise ValueError("the observations must have different areas")
    ols = FactorRegression().fit(x, y)
    return PriceAreaElasticityResult(
        elasticity=float(ols.coef_[0]),
        standard_error=float(ols.coef_standard_error_[0]),
        intercept=float(ols.intercept_),
        r2=float(ols.r2_),
        n_observations=n,
    )


def _lower_weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Smallest value at which the cumulative weight reaches half the total."""
    return weighted_median(values, weights)


@dataclass(frozen=True, repr=False)
class ComparableMedianResult(Result):
    r"""Outcome of :func:`comparable_median_value`.

    Attributes
    ----------
    value : float, ndarray or pandas object
        The value of the property: :math:`\tilde P \, (S / \tilde S)^\beta`
        under ``unit_price="median_price"``, :math:`\widetilde{P/S^\beta}\,
        S^\beta` under ``"median_ratio"``.
    median_price : float
        Weighted median price of the comparables, :math:`\tilde P`.
    median_area : float
        Weighted median area of the comparables, :math:`\tilde S`.
    area_elasticity : float
        The elasticity :math:`\beta` used.
    unit_price : str
        How the comparables were combined: ``"median_price"`` or
        ``"median_ratio"``.
    median_unit_price : float
        Weighted median of :math:`P_i / S_i^\beta`, the price per scaled
        area; the value is this times :math:`S^\beta` under
        ``"median_ratio"``. Reported under both rules.
    jackknife_shift : float
        Largest relative change of the value when one comparable is
        dropped; ``nan`` with fewer than two comparables. It does not
        depend on the property's area.
    stable : bool
        True where ``jackknife_shift`` does not exceed ``max_shift``; False
        otherwise, including when the shift cannot be computed.
    shifts : pandas.Series
        The relative change of the value when each comparable is dropped,
        indexed like the comparables used: the comparables the value
        depends on most come first in ``shifts.sort_values()``.
    """

    value: Any
    median_price: float
    median_area: float
    area_elasticity: float
    unit_price: str
    median_unit_price: float
    jackknife_shift: float
    stable: bool
    shifts: pd.Series


def comparable_median_value(
    comparables: pd.DataFrame,
    area: FloatLike,
    *,
    area_elasticity: float = 1.0,
    weights: Any = None,
    max_shift: float = 0.20,
    unit_price: str = "median_price",
) -> ComparableMedianResult:
    r"""Value a property from the median comparable, and test that the median is stable.

    The median of the comparables' prices resists outliers better than
    their average, which is why it is used with asking prices and other
    noisy samples. Its weakness is a sample made of two groups at
    different price levels (two buildings, two kinds of units): the median
    then sits at the edge of one group and jumps to the other when a single
    comparable is added or removed. The value is

    .. math::

        V = \tilde P \left(\frac{S}{\tilde S}\right)^\beta ,

    the weighted median price :math:`\tilde P` scaled from the weighted
    median area :math:`\tilde S` to the property's area :math:`S` with the
    price-to-area elasticity :math:`\beta` (:func:`price_area_elasticity`).
    Its stability is measured with the jackknife [2]_: the value is
    recomputed with each comparable left out in turn, and the largest
    relative change is compared with ``max_shift``. An addition to the
    book.

    Parameters
    ----------
    comparables : pandas.DataFrame
        One row per comparable with the columns ``price`` and ``area``.
        Rows with a missing price or area (or weight) are left out. When
        ``area_elasticity`` is 0 the ``area`` column is optional and a
        missing area does not leave a comparable out.
    area : float, array_like or pandas object
        Area of the property to value; positive. Ignored (and may be
        ``nan``) when ``area_elasticity`` is 0; the value then has the
        shape, kind and labels of ``area``.
    area_elasticity : float, default 1.0
        Elasticity :math:`\beta` of price with respect to area; 1 scales
        the median price per unit of area, 0 takes the median price as it
        is (a rent per parking space, for example).
    weights : array_like or pandas.Series, optional
        Non-negative weight of each comparable (for example a weight that
        falls with distance); a Series is matched to the rows by label, an
        array by position. Equal weights by default.
    max_shift : float, default 0.20
        Largest relative change from dropping one comparable for which the
        value counts as stable. The default is the maintainers' choice, not
        a published standard: it equals the :math:`\pm 20\,\%` band in
        which a backtest of median-of-comparables estimates of parking
        spaces counted an estimate as accurate, was fixed before the test,
        and estimates beyond it fell inside the band markedly less often.
        Set it to the accuracy band of your own backtest.
    unit_price : {"median_price", "median_ratio"}, default "median_price"
        How to combine the comparables. ``"median_price"`` scales the
        median price from the median area,
        :math:`V = \tilde P\,(S/\tilde S)^\beta`. ``"median_ratio"``
        takes the median of each comparable's price per scaled area,
        :math:`V = \operatorname{med}(P_i / S_i^\beta)\, S^\beta` (with
        :math:`\beta = 1` the median price per unit of area times the area).
        The two agree when :math:`\beta = 0` or all areas are equal; when
        price and area vary together the second keeps each comparable's own
        price level per unit of area. Which is more accurate is an empirical
        question: compare them with :func:`comparable_backtest`.

    Returns
    -------
    ComparableMedianResult
        The value, the medians, the largest shift, the stability flag and
        the shift for each comparable.

    Raises
    ------
    TypeError
        If ``comparables`` is not a DataFrame.
    ValueError
        If ``price`` or ``area`` is missing, ``weights`` does not match
        the rows, no comparable has a price and an area, or (under the
        default ``invalid`` option) the property's area is not positive, a
        comparable's price or area is not positive, a weight is negative
        or ``max_shift`` is negative. Under ``"warn"`` and ``"nan"``
        invalid comparables are left out and an invalid area blanks only
        its value.

    See Also
    --------
    comparable_property_value : Averages of standardized prices.
    price_area_elasticity : The elasticity for ``area_elasticity``.

    Notes
    -----
    The median is the lower weighted median: the smallest price at which
    the cumulative weight of the sorted comparables reaches half the total.
    It is always an observed price; with equal weights and an even number
    of comparables it is the lower of the two middle prices, not their
    average. Under ``"median_price"`` the medians of price and of area are
    taken separately, so the value scales the typical comparable rather
    than adjusting each one; ``"median_ratio"`` adjusts each one first.

    The jackknife is known to estimate the variance of a median badly [2]_;
    the shift here is not a variance but a sensitivity check, the
    leave-one-out influence of the most influential comparable. A large
    shift says the value rests on one comparable, or on the boundary
    between two groups; inspect ``shifts`` and the comparables before
    using the value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Relative valuation".
    .. [2] B. Efron, *The Jackknife, the Bootstrap and Other Resampling
       Plans* (SIAM, 1982), ch. 2-3, https://doi.org/10.1137/1.9781611970319.

    Examples
    --------
    Three spaces offered at about 1 million and three at about 2 million:
    leaving out one of the cheaper ones moves the median to the other
    group.

    >>> import pandas as pd
    >>> from investval.real_estate import comparable_median_value
    >>> comps = pd.DataFrame(
    ...     {
    ...         "price": [1.0e6, 1.05e6, 1.1e6, 2.0e6, 2.1e6, 2.2e6],
    ...         "area": [13.0, 14.0, 14.0, 14.0, 15.0, 16.0],
    ...     }
    ... )
    >>> res = comparable_median_value(comps, 21.0, area_elasticity=0.4)
    >>> round(res.value), round(res.jackknife_shift, 3), res.stable
    (1293687, 0.818, False)

    The median price per square metre times the area instead:

    >>> per_m2 = comparable_median_value(comps, 21.0, unit_price="median_ratio")
    >>> round(per_m2.median_unit_price), round(per_m2.value)
    (78571, 1650000)
    """
    if not isinstance(comparables, pd.DataFrame):
        raise TypeError(
            f"comparables must be a pandas DataFrame; got {type(comparables).__name__}"
        )
    if not np.isscalar(area_elasticity) or not np.isscalar(max_shift):
        raise TypeError("area_elasticity and max_shift must be numbers")
    check_option(unit_price, "unit_price", ("median_price", "median_ratio"))
    beta = float(area_elasticity)
    needs_area = beta != 0.0
    for column in ("price", "area") if needs_area else ("price",):
        if column not in comparables.columns:
            raise ValueError(f"comparables needs a {column!r} column")
    price = comparables["price"].to_numpy(dtype=np.float64, na_value=np.nan)
    comp_area = (
        comparables["area"].to_numpy(dtype=np.float64, na_value=np.nan)
        if "area" in comparables.columns
        else np.full(price.size, np.nan)
    )
    if weights is None:
        w = np.ones(price.size)
    elif isinstance(weights, pd.Series):
        w = weights.reindex(comparables.index).to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != price.shape:
            raise ValueError(
                f"weights must have one value per comparable ({price.size}); "
                f"got shape {w.shape}"
            )
    area_ok = np.isfinite(comp_area) & (comp_area > 0.0)
    if needs_area:
        known = np.isfinite(price) & np.isfinite(comp_area) & np.isfinite(w)
        domain_check(
            known & ((price <= 0.0) | (comp_area <= 0.0)),
            "the comparables' price and area must be positive",
        )
    else:
        known = np.isfinite(price) & np.isfinite(w)
        domain_check(known & (price <= 0.0), "the comparables' price must be positive")
    domain_check(known & (w < 0.0), "weights must be non-negative")
    shift_mask = domain_check(max_shift < 0.0, "max_shift must be non-negative")
    keep = known & (price > 0.0) & (w >= 0.0) & (area_ok | (not needs_area))
    if not keep.any() or w[keep].sum() <= 0.0:
        raise ValueError(
            "no comparable with a price, an area and a positive weight"
            if needs_area
            else "no comparable with a price and a positive weight"
        )
    price, comp_area, w = price[keep], comp_area[keep], w[keep]
    # Without an elasticity only the price counts; an unusable area is
    # blanked so that the median area is taken over the known areas only.
    comp_area = np.where(area_ok[keep], comp_area, np.nan)
    labels = comparables.index[keep]
    per_scaled_area = price / comp_area**beta if needs_area else price
    by_ratio = unit_price == "median_ratio"

    def _value(rows: np.ndarray, s: Any) -> Any:
        # The value at area s from the comparables in rows; the old
        # median-price arithmetic is kept so that its results do not move.
        if not needs_area:
            return _lower_weighted_median(price[rows], w[rows])
        if by_ratio:
            return _lower_weighted_median(per_scaled_area[rows], w[rows]) * s**beta
        return (
            _lower_weighted_median(price[rows], w[rows])
            * (s / _lower_weighted_median(comp_area[rows], w[rows])) ** beta
        )

    everything = np.ones(price.size, dtype=bool)
    median_price = _lower_weighted_median(price, w)
    median_area = _lower_weighted_median(comp_area, w)
    median_unit_price = _lower_weighted_median(per_scaled_area, w)
    shift_values = np.full(price.size, np.nan)
    for j in range(price.size):
        rest = everything.copy()
        rest[j] = False
        if rest.any() and w[rest].sum() > 0.0:
            # V_-j / V, the same for any area S.
            ratio = (
                _value(rest, 1.0) / median_unit_price
                if by_ratio or not needs_area
                else _lower_weighted_median(price[rest], w[rest])
                / median_price
                * (median_area / _lower_weighted_median(comp_area[rest], w[rest]))
                ** beta
            )
            shift_values[j] = abs(ratio - 1.0)
    shifts = pd.Series(shift_values, index=labels, name="shift")
    largest = (
        float(np.nanmax(shift_values))
        if price.size > 1 and np.isfinite(shift_values).any()
        else float("nan")
    )
    stable = bool(largest <= max_shift) if shift_mask is None else False

    a = prepare(area)[0]
    if needs_area:
        area_mask = domain_check(a <= 0.0, "area must be positive")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            value = finalize(apply_mask(_value(everything, a), area_mask))
    else:
        value = _constant_like(a, median_price)
    return ComparableMedianResult(
        value=value,
        median_price=median_price,
        median_area=median_area,
        area_elasticity=beta,
        unit_price=unit_price,
        median_unit_price=median_unit_price,
        jackknife_shift=largest,
        stable=stable,
        shifts=shifts,
    )


#: The bases of a comparable valuation, from the most to the least specific.
_COMPARABLE_BASES = ("same_building", "radius", "insufficient")

#: Mean radius of the Earth in metres, :math:`R_1` of the Geodetic Reference
#: System 1980 (H. Moritz, "Geodetic Reference System 1980", *Journal of
#: Geodesy* 74, 2000, pp. 128-133, https://doi.org/10.1007/s001900050278).
_EARTH_RADIUS = 6_371_008.8


@dataclass(frozen=True, repr=False)
class ComparableSelectionResult(Result):
    r"""Outcome of :func:`select_comparables`.

    Attributes
    ----------
    comparables : pandas.DataFrame
        The rows of the candidates chosen, in their original order and with
        their labels.
    basis : str
        How they were chosen: ``"same_building"`` (enough candidates in the
        subject's building), ``"radius"`` (enough within ``radius``) or
        ``"insufficient"`` (fewer than ``min_comparables`` within the largest
        radius searched; ``comparables`` holds those found, possibly none).
    radius : float
        The radius at which the search stopped; ``nan`` for
        ``"same_building"``, where no radius was used.
    n_comparables : int
        Number of rows in ``comparables``.
    """

    comparables: pd.DataFrame
    basis: str
    radius: float
    n_comparables: int


def _constant_like(x: Any, constant: float) -> Any:
    """``constant`` in the shape, kind and labels of ``x``."""
    if isinstance(x, pd.Series):
        return pd.Series(constant, index=x.index, name=x.name, dtype=np.float64)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(
            constant, index=x.index, columns=x.columns, dtype=np.float64
        )
    return finalize(np.full(np.shape(x), constant, dtype=np.float64))


def _check_frame(frame: Any, name: str, columns: list[str]) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(
            f"{name} must be a pandas DataFrame; got {type(frame).__name__}"
        )
    for column in columns:
        if column not in frame.columns:
            raise ValueError(f"{name} needs a {column!r} column")


def _check_search(
    initial_radius: Any,
    radius_multiplier: Any,
    min_comparables: Any,
    min_same_building: Any,
    max_radius: Any,
) -> None:
    """Raise unless the parameters describe a search that ends."""
    for name, number in (
        ("initial_radius", initial_radius),
        ("radius_multiplier", radius_multiplier),
    ):
        if not isinstance(number, (int, float, np.integer, np.floating)) or isinstance(
            number, bool
        ):
            raise TypeError(f"{name} must be a number; got {type(number).__name__}")
    if not (np.isfinite(initial_radius) and initial_radius > 0.0):
        raise ValueError(f"initial_radius must be positive; got {initial_radius!r}")
    if not (np.isfinite(radius_multiplier) and radius_multiplier > 1.0):
        raise ValueError(
            f"radius_multiplier must be greater than 1; got {radius_multiplier!r}"
        )
    for name, count in (
        ("min_comparables", min_comparables),
        ("min_same_building", min_same_building),
    ):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool):
            raise TypeError(f"{name} must be an integer; got {type(count).__name__}")
        if count < 1:
            raise ValueError(f"{name} must be at least 1; got {count}")
    if max_radius is not None and not max_radius >= initial_radius:
        raise ValueError(
            f"max_radius must be at least initial_radius ({initial_radius!r}); "
            f"got {max_radius!r}"
        )


def _search(
    distance: np.ndarray,
    same: np.ndarray | None,
    initial_radius: float,
    radius_multiplier: float,
    min_comparables: int,
    min_same_building: int,
    max_radius: float | None,
) -> tuple[np.ndarray, str, float]:
    """Rows chosen, basis and final radius; ``distance`` is clean (nan = unknown)."""
    if same is not None and int(same.sum()) >= min_same_building:
        return same.copy(), "same_building", float("nan")
    known = np.isfinite(distance)
    reach = float(distance[known].max()) if known.any() else -np.inf
    radius = float(initial_radius)
    while True:
        inside = known & (distance <= radius)
        if int(inside.sum()) >= min_comparables:
            return inside, "radius", radius
        last = radius >= max_radius if max_radius is not None else radius >= reach
        if last:
            return inside, "insufficient", radius
        radius *= radius_multiplier
        if max_radius is not None:
            radius = min(radius, float(max_radius))


def _clean_distance(frame: pd.DataFrame, column: str) -> np.ndarray:
    d = frame[column].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    negative = np.isfinite(d) & (d < 0.0)
    domain_check(negative, "distance must be non-negative")
    d[negative] = np.nan
    return d


def _same_flags(frame: pd.DataFrame, column: str | None) -> np.ndarray | None:
    if column is None:
        return None
    if column not in frame.columns:
        raise ValueError(
            f"candidates needs a {column!r} column; pass same_building=None to "
            "skip the same-building step"
        )
    return frame[column].to_numpy(dtype=bool, na_value=False)


def select_comparables(
    candidates: pd.DataFrame,
    *,
    initial_radius: float,
    distance: str = "distance",
    same_building: str | None = "same_building",
    min_same_building: int = 3,
    radius_multiplier: float = 1.5,
    min_comparables: int = 5,
    max_radius: float | None = None,
) -> ComparableSelectionResult:
    r"""Choose comparables: the subject's own building first, then an expanding radius.

    The closer a comparable, the more of the subject's location it shares.
    Appraisal guidelines therefore prefer comparables from the subject's own
    project and ask for an explanation when the search goes beyond it [1]_.
    This function applies that rule mechanically and records the outcome:

    1. if at least ``min_same_building`` candidates are in the subject's
       building, they are the comparables (basis ``"same_building"``);
    2. otherwise the candidates within ``initial_radius`` of the subject are
       taken, and the radius is multiplied by ``radius_multiplier`` (up to
       ``max_radius``) until it holds ``min_comparables`` of them (basis
       ``"radius"``);
    3. if even the largest radius holds fewer, those found are returned
       with the basis ``"insufficient"``.

    The basis travels with the value so that a user can tell an estimate
    from the subject's building from one from its neighbourhood, whose
    accuracy usually differs (:func:`comparable_backtest` measures it). An
    addition to the book.

    Parameters
    ----------
    candidates : pandas.DataFrame
        One row per candidate comparable (listings or sales already
        filtered by type, size and date), with its distance to the subject
        and a same-building flag.
    initial_radius : float
        First search radius, in the units of the distance column. There is
        no default: a sensible start depends on the density of the market,
        a few hundred metres in a city and kilometres in the country.
    distance : str, default "distance"
        Column with the distance to the subject. Rows with a missing
        distance never fall within a radius but may still count as the
        same building.
    same_building : str or None, default "same_building"
        Column of booleans, True for candidates in the subject's building
        (for example ``candidates["building"] == subject_building``);
        missing values count as False. ``None`` skips the same-building
        step.
    min_same_building : int, default 3
        Fewest candidates in the subject's building to use them alone. The
        default is the minimum number of comparables an appraisal must
        report under the Fannie Mae Selling Guide [1]_.
    radius_multiplier : float, default 1.5
        Factor by which the radius grows at each step; above 1. The default
        is the maintainers' choice, not a standard: each step multiplies
        the area searched by 2.25.
    min_comparables : int, default 5
        Fewest candidates within the radius to stop the search. The default
        is the maintainers' choice: more than the three of the same
        building, because a neighbourhood is less homogeneous than a
        building.
    max_radius : float, optional
        Largest radius to search. Without it the search widens until it
        holds every candidate with a known distance.

    Returns
    -------
    ComparableSelectionResult
        The comparables, the basis, the final radius and the number of
        comparables.

    Raises
    ------
    TypeError
        If ``candidates`` is not a DataFrame or a parameter has the wrong
        type.
    ValueError
        If a column is missing, ``initial_radius`` is not positive,
        ``radius_multiplier`` is not above 1, a minimum is below 1,
        ``max_radius`` is below ``initial_radius``, or (under the default
        ``invalid`` option) a distance is negative. Under ``"warn"`` and
        ``"nan"`` a negative distance counts as unknown.

    See Also
    --------
    adaptive_comparable_value : Select and value in one step.
    gaussian_distance_weights : Weights that fall with distance.

    Notes
    -----
    The radius stops at the first step :math:`r_k = \min(r_0 m^k, r_{\max})`
    with at least ``min_comparables`` candidates within :math:`r_k`. The
    same-building candidates are chosen before any radius, whatever their
    recorded distance.

    References
    ----------
    .. [1] Fannie Mae, *Selling Guide*, B4-1.3-08, "Comparable Sales": "A
       minimum of three closed comparables must be reported", and comparables
       from the same market area, "including subdivision or project", should
       be used when possible,
       https://selling-guide.fanniemae.com/sel/b4-1.3-08/comparable-sales.

    Examples
    --------
    Two listings in the subject's building are too few, so the search goes
    by radius: 500 m holds two candidates, 750 m three, 1,125 m five.

    >>> import pandas as pd
    >>> from investval.real_estate import select_comparables
    >>> candidates = pd.DataFrame(
    ...     {
    ...         "distance": [0.0, 0.0, 600.0, 900.0, 1100.0, 4000.0],
    ...         "same_building": [True, True, False, False, False, False],
    ...     }
    ... )
    >>> res = select_comparables(candidates, initial_radius=500.0)
    >>> res.basis, res.radius, res.n_comparables
    ('radius', 1125.0, 5)
    """
    _check_frame(candidates, "candidates", [distance])
    _check_search(
        initial_radius,
        radius_multiplier,
        min_comparables,
        min_same_building,
        max_radius,
    )
    same = _same_flags(candidates, same_building)
    d = _clean_distance(candidates, distance)
    rows, basis, radius = _search(
        d,
        same,
        float(initial_radius),
        float(radius_multiplier),
        int(min_comparables),
        int(min_same_building),
        None if max_radius is None else float(max_radius),
    )
    chosen = candidates[rows]
    return ComparableSelectionResult(
        comparables=chosen, basis=basis, radius=radius, n_comparables=len(chosen)
    )


def gaussian_distance_weights(distance: FloatLike, bandwidth: FloatLike) -> Any:
    r"""Gaussian kernel weights that fall with the distance to the subject.

    .. math::

        w = \exp\left(-\frac{d^2}{2 h^2}\right)

    A comparable at the subject weighs 1, one at the bandwidth :math:`h`
    weighs :math:`e^{-1/2} \approx 0.61`, one at :math:`2h` about 0.14. It
    is the kernel of geographically weighted regression [1]_, used here to
    weigh comparables in :func:`comparable_median_value`. An addition to
    the book.

    Parameters
    ----------
    distance : float, array_like or pandas object
        Distance of each comparable to the subject; non-negative.
    bandwidth : float, array_like or pandas object
        Kernel bandwidth :math:`h`, in the units of ``distance``; positive.

    Returns
    -------
    float, ndarray or pandas object
        Weights in :math:`(0, 1]`, of the kind of the inputs.

    Raises
    ------
    ValueError
        Under the default ``invalid`` option, if a distance is negative or
        a bandwidth is not positive. Under ``"warn"`` and ``"nan"`` those
        weights are ``nan``.

    See Also
    --------
    adaptive_comparable_value : Applies the kernel with a bandwidth tied to
        the search radius.

    Notes
    -----
    The weight depends on the distance only through :math:`d / h`. A
    kernel whose bandwidth grows with the search radius (an *adaptive*
    kernel in the language of geographically weighted regression [2]_)
    keeps a sparse neighbourhood from resting on its single nearest
    comparable.

    References
    ----------
    .. [1] C. Brunsdon, A. S. Fotheringham and M. E. Charlton,
       "Geographically Weighted Regression: A Method for Exploring Spatial
       Nonstationarity", *Geographical Analysis* 28(4), 1996, pp. 281-298,
       https://doi.org/10.1111/j.1538-4632.1996.tb00936.x.
    .. [2] A. S. Fotheringham, C. Brunsdon and M. Charlton, *Geographically
       Weighted Regression: The Analysis of Spatially Varying
       Relationships* (Wiley, 2002), ch. 2.

    Examples
    --------
    >>> from investval.real_estate import gaussian_distance_weights
    >>> gaussian_distance_weights([0.0, 250.0, 500.0], 250.0).round(3).tolist()
    [1.0, 0.607, 0.135]
    """
    d, h = prepare(distance, bandwidth)
    mask = combine_masks(
        domain_check(d < 0.0, "distance must be non-negative"),
        domain_check(h <= 0.0, "bandwidth must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        w = np.exp(-0.5 * (d / h) ** 2)
    return finalize(apply_mask(w, mask))


@dataclass(frozen=True, repr=False)
class AdaptiveComparableResult(Result):
    r"""Outcome of :func:`adaptive_comparable_value`.

    Attributes
    ----------
    value : float, ndarray or pandas object
        The (weighted) median comparable scaled to the subject's area, as
        in :func:`comparable_median_value`; ``nan`` when no comparable was
        found.
    basis : str
        ``"same_building"``, ``"radius"`` or ``"insufficient"``
        (:func:`select_comparables`).
    radius : float
        Radius at which the search stopped; ``nan`` for
        ``"same_building"``.
    n_comparables : int
        Number of comparables the value rests on.
    jackknife_shift : float
        Largest relative change of the value when one comparable is
        dropped; ``nan`` with fewer than two.
    stable : bool
        True where ``jackknife_shift`` does not exceed ``max_shift``.
    comparables : pandas.DataFrame
        The comparables used, with their labels and a ``weight`` column (1
        without distance weighting).
    """

    value: Any
    basis: str
    radius: float
    n_comparables: int
    jackknife_shift: float
    stable: bool
    comparables: pd.DataFrame


def adaptive_comparable_value(
    candidates: pd.DataFrame,
    area: FloatLike,
    *,
    initial_radius: float,
    distance: str = "distance",
    same_building: str | None = "same_building",
    min_same_building: int = 3,
    radius_multiplier: float = 1.5,
    min_comparables: int = 5,
    max_radius: float | None = None,
    area_elasticity: float = 1.0,
    distance_weighting: bool = False,
    bandwidth_ratio: float = 0.5,
    max_shift: float = 0.20,
    unit_price: str = "median_price",
) -> AdaptiveComparableResult:
    r"""Value a property from comparables chosen by building, then by an expanding radius.

    Combines three steps: :func:`select_comparables` chooses the
    comparables (the subject's building if it has enough, otherwise the
    smallest radius that holds enough), optional
    :func:`gaussian_distance_weights` weigh them by distance, and
    :func:`comparable_median_value` takes the weighted median scaled to the
    subject's area and checks its stability with the jackknife. The result
    keeps the basis next to the value. An addition to the book.

    Parameters
    ----------
    candidates : pandas.DataFrame
        One row per candidate with the columns ``price``, ``area`` (not
        needed when ``area_elasticity`` is 0), the distance column and the
        same-building column. Rows with a missing price, or a missing area
        when the area is needed, are left out before the search.
    area : float, array_like or pandas object
        Area of the property to value. Ignored (and may be ``nan``) when
        ``area_elasticity`` is 0.
    initial_radius : float
        First search radius, in the units of the distance column; see
        :func:`select_comparables`.
    distance, same_building, min_same_building, radius_multiplier, min_comparables, max_radius
        The search, as in :func:`select_comparables`.
    area_elasticity : float, default 1.0
        Elasticity of price with respect to area
        (:func:`price_area_elasticity`); 0 compares whole units (a rent per
        parking space), 1 compares per unit of area.
    distance_weighting : bool, default False
        Weigh the comparables of a radius search with the Gaussian kernel,
        bandwidth ``bandwidth_ratio * radius``. Comparables of the
        same building are never weighted. Off by default: in a backtest of
        asking prices the weighting reduced the tendency of neighbourhood
        estimates to undervalue expensive and overvalue cheap properties
        for sale prices but did not measurably help for rents. Turn it on
        after a backtest of your own (:func:`comparable_backtest`).
    bandwidth_ratio : float, default 0.5
        Kernel bandwidth as a share of the final radius; positive. With
        the default, a comparable at the edge of the circle weighs
        :math:`e^{-2} \approx 0.14`. The maintainers' choice, fixed before
        any test and not fitted.
    max_shift : float, default 0.20
        Stability threshold of :func:`comparable_median_value`.
    unit_price : {"median_price", "median_ratio"}, default "median_price"
        How the comparables are combined; see :func:`comparable_median_value`.

    Returns
    -------
    AdaptiveComparableResult
        The value, the basis, the radius, the number of comparables, the
        jackknife shift, the stability flag and the comparables used.

    Raises
    ------
    TypeError
        If ``candidates`` is not a DataFrame or a parameter has the wrong
        type.
    ValueError
        If a column is missing, a search parameter is invalid,
        ``bandwidth_ratio`` is not positive, or (under the default
        ``invalid`` option) a candidate's price or area is not positive, a
        distance is negative or the subject's area is not positive. Under
        ``"warn"`` and ``"nan"`` invalid candidates are left out.

    See Also
    --------
    comparable_backtest : Measure the accuracy of these values by basis.

    Notes
    -----
    Only the search radius enters the bandwidth: as the circle widens in a
    sparse area, the kernel widens with it, so a value never rests on a
    single near comparable. With ``area_elasticity`` 0 the areas of the
    comparables are not used at all.

    Examples
    --------
    Three listings in the subject's building are enough; the cheaper
    neighbourhood does not enter.

    >>> import pandas as pd
    >>> from investval.real_estate import adaptive_comparable_value
    >>> candidates = pd.DataFrame(
    ...     {
    ...         "price": [1.2e6, 1.3e6, 1.4e6, 0.9e6, 0.9e6, 0.9e6],
    ...         "area": [14.0, 14.0, 14.0, 14.0, 14.0, 14.0],
    ...         "distance": [0.0, 0.0, 0.0, 300.0, 400.0, 500.0],
    ...         "same_building": [True, True, True, False, False, False],
    ...     }
    ... )
    >>> res = adaptive_comparable_value(candidates, 14.0, initial_radius=500.0)
    >>> res.value, res.basis, res.n_comparables
    (1300000.0, 'same_building', 3)
    """
    check_option(unit_price, "unit_price", ("median_price", "median_ratio"))
    _check_frame(candidates, "candidates", ["price"])
    if not np.isscalar(area_elasticity) or isinstance(area_elasticity, (str, bool)):
        raise TypeError("area_elasticity must be a number")
    if not isinstance(bandwidth_ratio, (int, float, np.integer, np.floating)) or not (
        np.isfinite(bandwidth_ratio) and bandwidth_ratio > 0.0
    ):
        raise ValueError(f"bandwidth_ratio must be positive; got {bandwidth_ratio!r}")
    beta = float(area_elasticity)
    needs_area = beta != 0.0
    if needs_area:
        _check_frame(candidates, "candidates", ["area"])
    price = candidates["price"].to_numpy(dtype=np.float64, na_value=np.nan)
    if needs_area:
        comp_area = candidates["area"].to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        comp_area = np.ones(price.size)
    known = np.isfinite(price) & np.isfinite(comp_area)
    bad = known & ((price <= 0.0) | (comp_area <= 0.0))
    domain_check(bad, "the candidates' price and area must be positive")
    pool = candidates[known & ~bad]
    selection = select_comparables(
        pool,
        initial_radius=initial_radius,
        distance=distance,
        same_building=same_building,
        min_same_building=min_same_building,
        radius_multiplier=radius_multiplier,
        min_comparables=min_comparables,
        max_radius=max_radius,
    )
    comps = selection.comparables
    if distance_weighting and selection.basis != "same_building":
        weights = gaussian_distance_weights(
            comps[distance].astype(np.float64), bandwidth_ratio * selection.radius
        )
    else:
        weights = pd.Series(1.0, index=comps.index)
    used = comps.assign(weight=weights)
    if selection.n_comparables == 0:
        a = prepare(area)[0]
        return AdaptiveComparableResult(
            value=finalize(a * np.nan),
            basis=selection.basis,
            radius=selection.radius,
            n_comparables=0,
            jackknife_shift=float("nan"),
            stable=False,
            comparables=used,
        )
    frame = pd.DataFrame(
        {
            "price": comps["price"],
            "area": comps["area"] if needs_area else 1.0,
        },
        index=comps.index,
    )
    median = comparable_median_value(
        frame,
        area if needs_area else 1.0,
        area_elasticity=beta,
        weights=weights,
        max_shift=max_shift,
        unit_price=unit_price,
    )
    value = median.value
    if not needs_area:
        # With no elasticity the value is the median price whatever the area
        # (even a missing one); keep the kind and the labels of ``area``.
        value = _constant_like(prepare(area)[0], median.median_price)
    return AdaptiveComparableResult(
        value=value,
        basis=selection.basis,
        radius=selection.radius,
        n_comparables=selection.n_comparables,
        jackknife_shift=median.jackknife_shift,
        stable=median.stable,
        comparables=used,
    )


@dataclass(frozen=True, repr=False)
class ComparableBacktestResult(Result):
    r"""Outcome of :func:`comparable_backtest`.

    Attributes
    ----------
    estimates : pandas.DataFrame
        One row per removed listing that could be valued, indexed like the
        listings, with the columns ``estimate``, ``actual`` (its last
        price), ``ratio`` (estimate over actual), ``basis``,
        ``n_comparables``, ``radius``, ``jackknife_shift``, ``stable`` and
        ``within_tolerance``.
    hit_share : pandas.Series
        Share of estimates within ``tolerance`` of the actual price, by
        basis (``"same_building"``, ``"radius"``, ``"insufficient"``);
        ``nan`` for a basis with no estimate.
    n_estimates : pandas.Series
        Number of estimates by basis.
    n_unvalued : int
        Removed listings left without an estimate: no comparable was live
        at the time, or the listing lacked the area the valuation needs.
    tolerance : float
        The tolerance used.
    """

    estimates: pd.DataFrame
    hit_share: pd.Series
    n_estimates: pd.Series
    n_unvalued: int
    tolerance: float


def _check_share(value: Any, name: str) -> float:
    if (
        not isinstance(value, (int, float, np.integer, np.floating))
        or isinstance(value, bool)
        or not (np.isfinite(value) and value >= 0.0)
    ):
        raise ValueError(f"{name} must be non-negative; got {value!r}")
    return float(value)


def comparable_backtest(
    listings: pd.DataFrame,
    *,
    initial_radius: float,
    price: str = "price",
    area: str = "area",
    start: str = "start",
    end: str = "end",
    removed: str = "removed",
    coordinates: tuple[str, str] = ("x", "y"),
    geographic: bool = False,
    building: str | None = "building",
    min_same_building: int = 3,
    radius_multiplier: float = 1.5,
    min_comparables: int = 5,
    max_radius: float | None = None,
    area_elasticity: float = 1.0,
    area_tolerance: float | None = None,
    exclude_relistings: bool = True,
    distance_weighting: bool = False,
    bandwidth_ratio: float = 0.5,
    max_shift: float = 0.20,
    tolerance: float = 0.20,
    unit_price: str = "median_price",
) -> ComparableBacktestResult:
    r"""Backtest comparable valuation in time order: value each removed listing from those live with it.

    A listing that leaves the market is a test case with a known answer,
    its last price. Each one is valued with
    :func:`adaptive_comparable_value` from the other listings that were on
    the market at some time while it was (a listing that appeared after it
    was removed is never used: the estimate must not see the future), and
    the estimate is compared with the last price. The result is the share
    of estimates within ``tolerance`` *by basis*: an estimate from the
    subject's building and one from its neighbourhood usually differ in
    accuracy, and an average over both describes neither. This is
    cross-validation that respects time order, as forecast evaluation
    requires [2]_; the share within a band is the dispersion figure the
    European standards for automated valuation models quote most often
    [1]_. An addition to the book.

    Parameters
    ----------
    listings : pandas.DataFrame
        One row per listing of one property type and one kind of deal
        (sales or rents), with the columns named below. Rows with a missing
        price are left out.
    initial_radius : float
        First search radius, in metres when ``geographic`` is True,
        otherwise in the units of the coordinates; see
        :func:`select_comparables`.
    price, area, start, end, removed : str
        Column names: the last price, the area (needed when
        ``area_elasticity`` is not 0 or ``area_tolerance`` is given), the
        time the listing appeared and the time it was last seen or removed
        (timestamps or numbers; a missing end means still on the market),
        and a flag, True for listings that were removed and so are valued.
    coordinates : tuple of two str, default ("x", "y")
        Columns with the position: planar coordinates, or latitude and
        longitude in degrees when ``geographic`` is True. A listing with a
        missing position can still be a same-building comparable.
    geographic : bool, default False
        Measure distances on the sphere with the equirectangular
        approximation at the subject's latitude, in metres; accurate to a
        fraction of a percent over the few kilometres of a search.
    building : str or None, default "building"
        Column with a building key (an address normalized to street and
        number, a cadastral number); ``None`` skips the same-building step.
    min_same_building, radius_multiplier, min_comparables, max_radius
        The search, as in :func:`select_comparables`.
    area_elasticity, distance_weighting, bandwidth_ratio, max_shift, unit_price
        The valuation, as in :func:`adaptive_comparable_value`.
    area_tolerance : float, optional
        Use as comparables only listings whose area is within this share
        of the subject's (0.4 keeps 60 % to 140 %); applied when the
        subject's area is known. No restriction by default.
    exclude_relistings : bool, default True
        Leave out comparables in the same building with the same price and
        area as the subject: they are usually the same unit listed again
        and would give the answer away.
    tolerance : float, default 0.20
        Half-width of the band of a hit, :math:`|\hat V / P - 1| \le`
        ``tolerance``. The default :math:`\pm 20\,\%` is the wider of the
        two bands (10 % and 20 %) of the European standards [1]_, as in
        :func:`investval.ratio_study.ratio_study`.

    Returns
    -------
    ComparableBacktestResult
        The estimate of each removed listing and the hit share and number
        of estimates by basis.

    Raises
    ------
    TypeError
        If ``listings`` is not a DataFrame or a parameter has the wrong
        type.
    ValueError
        If a column is missing, ``coordinates`` does not name two columns,
        a listing has no start time, a removed listing has no end time, a
        search parameter is invalid, ``tolerance`` or ``area_tolerance`` is
        negative, or (under the default ``invalid`` option) a price or a
        needed area is not positive. Under ``"warn"`` and ``"nan"`` such
        listings are left out.

    See Also
    --------
    adaptive_comparable_value : The valuation tested.
    investval.ratio_study.ratio_study : IAAO measures of the same
        estimates (``estimates["estimate"]`` against ``estimates["actual"]``).

    Notes
    -----
    The fact is the last asking price, not a transaction price: the
    backtest measures how well the method reproduces the market's asking
    prices. Two listings are live together when their periods on the
    market overlap; the comparable's last price is used as it is.

    References
    ----------
    .. [1] European AVM Alliance, *European Standards for Statistical
       Valuation Methods*, 3rd ed. (effective 1 March 2022), section 5.2,
       "Accuracy",
       https://www.europeanavmalliance.org/files/eaa/Downloads/EAA_Standards_3rd_Edition.pdf.
    .. [2] R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles
       and Practice*, 3rd ed. (OTexts, 2021), sec. 5.10, "Time series
       cross-validation", https://otexts.com/fpp3/tscv.html.

    Examples
    --------
    One removed listing and three others in its building, on the market at
    the same time:

    >>> import pandas as pd
    >>> from investval.real_estate import comparable_backtest
    >>> listings = pd.DataFrame(
    ...     {
    ...         "price": [10_000.0, 12_000.0, 12_100.0, 12_200.0],
    ...         "building": ["1 Main Street"] * 4,
    ...         "x": [0.0] * 4,
    ...         "y": [0.0] * 4,
    ...         "start": pd.to_datetime(["2026-09-01"] * 4),
    ...         "end": pd.to_datetime(["2026-09-20"] * 4),
    ...         "removed": [True, False, False, False],
    ...     }
    ... )
    >>> res = comparable_backtest(listings, initial_radius=500.0, area_elasticity=0.0)
    >>> first = res.estimates.loc[0]
    >>> float(first["estimate"]), first["basis"]
    (12100.0, 'same_building')
    >>> float(res.hit_share["same_building"])
    0.0
    """
    check_option(unit_price, "unit_price", ("median_price", "median_ratio"))
    if not isinstance(listings, pd.DataFrame):
        raise TypeError(
            f"listings must be a pandas DataFrame; got {type(listings).__name__}"
        )
    if (
        not isinstance(coordinates, (tuple, list))
        or len(coordinates) != 2
        or not all(isinstance(c, str) for c in coordinates)
    ):
        raise ValueError(f"coordinates must name two columns; got {coordinates!r}")
    if not np.isscalar(area_elasticity) or isinstance(area_elasticity, (str, bool)):
        raise TypeError("area_elasticity must be a number")
    tol = _check_share(tolerance, "tolerance")
    corridor = (
        None
        if area_tolerance is None
        else _check_share(area_tolerance, "area_tolerance")
    )
    _check_search(
        initial_radius,
        radius_multiplier,
        min_comparables,
        min_same_building,
        max_radius,
    )
    beta = float(area_elasticity)
    needs_area = beta != 0.0
    uses_area = needs_area or corridor is not None
    columns = [price, start, end, removed, *coordinates]
    if uses_area:
        columns.append(area)
    if building is not None:
        columns.append(building)
    _check_frame(listings, "listings", columns)

    p = listings[price].to_numpy(dtype=np.float64, na_value=np.nan)
    # The area also identifies relistings, so it is read whenever it exists.
    s = (
        listings[area].to_numpy(dtype=np.float64, na_value=np.nan)
        if area in listings.columns
        else np.full(p.size, np.nan)
    )
    domain_check(np.isfinite(p) & (p <= 0.0), "listing prices must be positive")
    bad_area = np.isfinite(s) & (s <= 0.0) if uses_area else np.zeros(p.size, bool)
    domain_check(bad_area, "listing areas must be positive")
    keep = np.isfinite(p) & (p > 0.0) & ~bad_area
    frame = listings[keep]
    p, s = p[keep], s[keep]
    t0 = frame[start].to_numpy()
    t1 = frame[end].to_numpy()
    if pd.isna(t0).any():
        raise ValueError("every listing needs a start time")
    open_ended = pd.isna(t1)
    is_removed = frame[removed].to_numpy(dtype=bool, na_value=False)
    if (is_removed & open_ended).any():
        raise ValueError("removed listings need an end time")
    c0 = frame[coordinates[0]].to_numpy(dtype=np.float64, na_value=np.nan)
    c1 = frame[coordinates[1]].to_numpy(dtype=np.float64, na_value=np.nan)
    keys = frame[building].to_numpy(dtype=object) if building is not None else None

    records = []
    labels = []
    unvalued = 0
    for i in np.flatnonzero(is_removed):
        live = (t0 <= t1[i]) & (open_ended | (t1 >= t0[i]))
        live[i] = False
        if needs_area and not np.isfinite(s[i]):
            unvalued += 1
            continue
        if corridor is not None and np.isfinite(s[i]):
            live &= (s >= s[i] * (1.0 - corridor)) & (s <= s[i] * (1.0 + corridor))
        if keys is not None and not pd.isna(keys[i]):
            same = np.asarray(keys == keys[i], dtype=bool)
        else:
            same = np.zeros(p.size, dtype=bool)
        if exclude_relistings:
            live &= ~(same & (p == p[i]) & (s == s[i]))
        if geographic:
            dlat = np.radians(c0 - c0[i])
            dlon = np.radians(c1 - c1[i]) * np.cos(np.radians(c0[i]))
            d = _EARTH_RADIUS * np.hypot(dlat, dlon)
        else:
            d = np.hypot(c0 - c0[i], c1 - c1[i])
        candidates = pd.DataFrame(
            {
                "price": p[live],
                "area": s[live],
                "distance": d[live],
                "same_building": same[live],
            },
            index=frame.index[live],
        )
        res = adaptive_comparable_value(
            candidates,
            float(s[i]) if needs_area else 1.0,
            initial_radius=initial_radius,
            same_building=None if keys is None else "same_building",
            min_same_building=min_same_building,
            radius_multiplier=radius_multiplier,
            min_comparables=min_comparables,
            max_radius=max_radius,
            area_elasticity=beta,
            distance_weighting=distance_weighting,
            bandwidth_ratio=bandwidth_ratio,
            max_shift=max_shift,
            unit_price=unit_price,
        )
        if res.n_comparables == 0:
            unvalued += 1
            continue
        labels.append(frame.index[int(i)])
        records.append(
            (
                float(res.value),
                float(p[i]),
                res.basis,
                res.n_comparables,
                res.radius,
                res.jackknife_shift,
                res.stable,
            )
        )
    estimates = pd.DataFrame(
        records,
        columns=[
            "estimate",
            "actual",
            "basis",
            "n_comparables",
            "radius",
            "jackknife_shift",
            "stable",
        ],
        index=pd.Index(labels, name=listings.index.name),
    ).astype(
        {
            "estimate": np.float64,
            "actual": np.float64,
            "basis": object,
            "n_comparables": np.int64,
            "radius": np.float64,
            "jackknife_shift": np.float64,
            "stable": bool,
        }
    )
    estimates.insert(2, "ratio", estimates["estimate"] / estimates["actual"])
    estimates["within_tolerance"] = (estimates["ratio"] - 1.0).abs() <= tol
    by_basis = estimates.groupby("basis")["within_tolerance"]
    bases = pd.Index(_COMPARABLE_BASES, name="basis")
    n_estimates = by_basis.size().reindex(bases, fill_value=0).astype(np.int64)
    hit_share = by_basis.mean().reindex(bases).astype(np.float64)
    return ComparableBacktestResult(
        estimates=estimates,
        hit_share=hit_share.rename("hit_share"),
        n_estimates=n_estimates.rename("n_estimates"),
        n_unvalued=unvalued,
        tolerance=tol,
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
# Reservation price and break-even appreciation (an addition to the book)
# ---------------------------------------------------------------------------


def _holding_masks(
    base_cash_flow: Any, discount_rate: Any, n_years: Any, income_growth: Any
) -> list[Any]:
    """Domain checks shared by the reservation price and its inverse."""
    return [
        domain_check(base_cash_flow < 0.0, "base_cash_flow must be non-negative"),
        domain_check(n_years <= 0.0, "n_years must be positive"),
        domain_check(
            discount_rate <= -1.0, "discount_rate must be greater than -1 (-100 %)"
        ),
        domain_check(
            income_growth <= -1.0, "income_growth must be greater than -1 (-100 %)"
        ),
    ]


def _income_value(
    base_cash_flow: Any, discount_rate: Any, n_years: Any, income_growth: Any
) -> Any:
    """Present value of ``base_cash_flow`` grown for years 1, ..., n."""
    # The rates were checked by the caller; nan stands in for the invalid
    # ones so that the annuity does not report them a second time.
    r = _nan_where(discount_rate, discount_rate <= -1.0)
    g = _nan_where(income_growth, income_growth <= -1.0)
    return tvm.growing_annuity_present_value(base_cash_flow * (1.0 + g), r, g, n_years)


def reservation_price(
    base_cash_flow: FloatLike,
    discount_rate: FloatLike,
    appreciation: FloatLike,
    n_years: FloatLike,
    *,
    income_growth: FloatLike = 0.0,
) -> Any:
    r"""Highest price at which buying a property earns a required return.

    An investor pays :math:`P`, receives the property's cash flow for
    :math:`n` years and resells it at :math:`P (1 + g)^n`. The reservation
    price is the :math:`P` at which the internal rate of return of that
    investment equals the investor's required return :math:`r`; paying more
    earns less. It is the investment value (worth) of IVS 104 [2]_: it
    depends on the investor's required return and beliefs about growth, so
    two investors have different ones, and it is not a market value.

    An addition to the book: it is the discounted cash flow value of
    :func:`property_dcf` (ch. 26) [1]_ with the resale value tied to the
    purchase price, solved for the price.

    Parameters
    ----------
    base_cash_flow : float, array_like or pandas object
        Cash flow of the current year, after operating expenses, capital
        maintenance and taxes, before debt payments; non-negative. Year
        :math:`t` brings :math:`A (1 + g_A)^t`. Income before taxes
        overstates the price.
    discount_rate : float, array_like or pandas object
        The investor's required return.
    appreciation : float, array_like or pandas object
        Annual growth of the property's price until the resale; must be
        below ``discount_rate``.
    n_years : float, array_like or pandas object
        Holding period in years; positive.
    income_growth : float, array_like or pandas object, default 0.0
        Annual growth of the cash flow :math:`g_A`. Zero errs on the side of
        paying less.

    Returns
    -------
    float, ndarray or pandas object
        :math:`P = A \, a(r, n, g_A) \,/\, \left(1 - \left(\frac{1 + g}{1 +
        r}\right)^n\right)`.

    Raises
    ------
    ValueError
        Under the default ``invalid`` option, if ``appreciation`` is not
        below ``discount_rate``, ``base_cash_flow`` is negative,
        ``n_years`` is not positive, or a rate is not above -1. Under
        ``"nan"`` such a case gives ``nan``: no price earns the return
        (appreciation at or above the required return would justify any
        price, a sign that the growth assumption is unrealistic).

    See Also
    --------
    breakeven_appreciation : The inverse problem, for a given price.
    property_dcf : Value from explicit cash flows and a terminal value.
    investval.tvm.irr : The return earned at a given price.

    Notes
    -----
    The price solves :math:`P = A \, a(r, n, g_A) + P \left(\frac{1 + g}{1 +
    r}\right)^n`, where

    .. math::

        a(r, n, g_A) = \sum_{t=1}^{n} \frac{(1 + g_A)^t}{(1 + r)^t}
        = \frac{1 + g_A}{r - g_A} \left(1 - \left(\frac{1 + g_A}{1 +
        r}\right)^n\right),

    equal to :math:`n` when :math:`g_A = r`. Flat income and a flat price
    give :math:`A / r` for any horizon; income and price growing alike give
    the growing perpetuity :math:`A (1 + g) / (r - g)`. The denominator is
    computed as :math:`-\operatorname{expm1}(n \log(1 + (g - r)/(1 + r)))`,
    exact when the appreciation is close to the required return.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Discounted cash flow valuation".
    .. [2] International Valuation Standards Council, *International
       Valuation Standards*, IVS 104 "Bases of Value", "Investment
       Value/Worth", https://www.ivsc.org/standards/.

    Examples
    --------
    A property bringing 10,000 a year after expenses and taxes, held for
    ten years by an investor who requires 10 % and expects prices to rise
    3 % a year:

    >>> from investval.real_estate import reservation_price
    >>> round(reservation_price(10_000.0, 0.10, 0.03, 10))
    127517

    Without appreciation the price is the perpetuity :math:`A / r`:

    >>> round(reservation_price(10_000.0, 0.10, 0.0, 10))
    100000
    """
    a, r, g, n, ga = prepare(
        base_cash_flow, discount_rate, appreciation, n_years, income_growth
    )
    mask = combine_masks(
        *_holding_masks(a, r, n, ga),
        domain_check(g <= -1.0, "appreciation must be greater than -1 (-100 %)"),
        # Only for valid rates, so that one bad input gives one message.
        domain_check(
            (g >= r) & (r > -1.0) & (g > -1.0),
            "appreciation must be below discount_rate: otherwise any price "
            "earns the required return",
        ),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        income = _income_value(a, r, n, ga)
        # 1 - ((1 + g)/(1 + r))^n, exact when g is close to r.
        reversion = -np.expm1(n * np.log1p((g - r) / (1.0 + r)))
        result = income / reversion
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class BreakevenAppreciationResult(Result):
    """Outcome of :func:`breakeven_appreciation`.

    Attributes
    ----------
    appreciation : float, ndarray or pandas object
        Annual price growth at which the price paid earns the required
        return; ``nan`` where the income covers the return on its own
        (``income_covers``) or the inputs are invalid.
    income_covers : bool, ndarray or pandas object
        True where the present value of the cash flows reaches the price:
        no appreciation is needed (a resale for nothing still earns the
        required return). False where an appreciation is needed and where
        the inputs are invalid, so ``nan`` with ``income_covers`` False
        means "no answer", not "no growth needed".
    pv_cash_flows : float, ndarray or pandas object
        Present value of the cash flows of the holding period.
    breakeven_resale_value : float, ndarray or pandas object
        Resale price in year *n* that earns exactly the required return:
        :math:`(P - PV) (1 + r)^n`; zero or negative where the income
        covers the return.
    """

    appreciation: Any
    income_covers: Any
    pv_cash_flows: Any
    breakeven_resale_value: Any


def breakeven_appreciation(
    price: FloatLike,
    base_cash_flow: FloatLike,
    discount_rate: FloatLike,
    n_years: FloatLike,
    *,
    income_growth: FloatLike = 0.0,
) -> BreakevenAppreciationResult:
    r"""Price growth at which buying a property at a given price breaks even.

    The inverse of :func:`reservation_price`: how fast the price must rise
    for a purchase at ``price`` to earn the required return. It is a
    threshold, not a forecast - buy if you believe the price will rise
    faster - and needs no assumption about future prices. An addition to
    the book (see :func:`reservation_price`).

    Parameters
    ----------
    price : float, array_like or pandas object
        Price paid today; positive.
    base_cash_flow : float, array_like or pandas object
        Cash flow of the current year, after expenses and taxes;
        non-negative. Year :math:`t` brings :math:`A (1 + g_A)^t`.
    discount_rate : float, array_like or pandas object
        The investor's required return.
    n_years : float, array_like or pandas object
        Holding period in years; positive.
    income_growth : float, array_like or pandas object, default 0.0
        Annual growth of the cash flow.

    Returns
    -------
    BreakevenAppreciationResult
        The break-even appreciation, whether the income covers the return
        on its own, the present value of the cash flows and the break-even
        resale price.

    Raises
    ------
    ValueError
        Under the default ``invalid`` option, if ``price`` is not positive,
        ``base_cash_flow`` is negative, ``n_years`` is not positive, or a
        rate is not above -1.

    See Also
    --------
    reservation_price : The price for a given appreciation.
    land_breakeven_appreciation : Land that pays no income.

    Notes
    -----
    With :math:`PV = A \, a(r, n, g_A)` (see :func:`reservation_price`),

    .. math::

        g^* = (1 + r) \left(\frac{P - PV}{P}\right)^{1/n} - 1
        \quad \text{when } PV < P .

    Without income :math:`g^* = r`: the price alone must earn the return.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 26, "Discounted cash flow valuation".

    Examples
    --------
    The property of :func:`reservation_price` bought for 150,000 needs
    prices to rise 4.35 % a year to earn 10 % over ten years:

    >>> from investval.real_estate import breakeven_appreciation
    >>> res = breakeven_appreciation(150_000.0, 10_000.0, 0.10, 10)
    >>> round(res.appreciation, 4), res.income_covers
    (0.0435, False)
    """
    p, a, r, n, ga = prepare(
        price, base_cash_flow, discount_rate, n_years, income_growth
    )
    mask = combine_masks(
        domain_check(p <= 0.0, "price must be positive"),
        *_holding_masks(a, r, n, ga),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        income = apply_mask(_income_value(a, r, n, ga), mask)
        remainder = apply_mask(p - income, mask)
        covers = remainder <= 0.0
        growth = (1.0 + r) * (remainder / p) ** (1.0 / n) - 1.0
        growth = _nan_where(growth, covers)
        resale = remainder * (1.0 + r) ** n
    if not isinstance(covers, (pd.Series, pd.DataFrame)):
        covers = np.asarray(covers, dtype=bool)
    return BreakevenAppreciationResult(
        appreciation=finalize(apply_mask(growth, mask)),
        income_covers=finalize(covers),
        pv_cash_flows=finalize(income),
        breakeven_resale_value=finalize(apply_mask(resale, mask)),
    )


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
