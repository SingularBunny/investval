r"""Valuing private firms (book chapter 24).

A private firm is worth the present value of its expected cash flows, as a
public firm is, but every input takes a different route. There are no stock
prices to regress on the market, the owner is often the only investor and
holds most of his wealth in the firm, the accounts mix the owner's salary
with dividends and personal with business expenses, and a stake cannot be
sold quickly. What the firm is worth also depends on who buys it: an
undiversified individual, a public firm, the stock market in an initial
public offering (IPO) or a venture capitalist (book table 24.2,
:func:`private_firm_valuation_inputs`) [1]_.

Discount rates:

* :func:`fundamental_beta` - the book's cross-sectional regression of
  betas on the return on equity, the share of fixed assets, leverage,
  growth and the tax rate. (An *accounting beta* is a
  :class:`~investval.cost_of_capital.RegressionBeta` fitted on changes in
  earnings; *bottom-up betas* come from
  :func:`~investval.cost_of_capital.comparables_unlevered_beta` and
  :func:`~investval.cost_of_capital.lever_beta`.)
* :func:`total_beta` - the market beta divided by the correlation with
  the market, for an owner who bears all the risk of the firm, or with
  the correlation of a venture capitalist's portfolio;
* :func:`private_firm_cost_of_capital` - the cost of capital with a total
  beta at an industry-average or target debt ratio, and
  :func:`consistent_cost_of_capital` - at the debt ratio consistent with
  the firm's estimated value (successive approximation);
* :func:`after_personal_tax_cost_of_equity` - the discount rate for cash
  flows measured after the owner's personal taxes.

Cash flows: :func:`adjust_private_firm_earnings` charges a market salary
for the owner, adds back personal expenses run through the business and
capitalises operating leases; :func:`key_person_discount` measures the
loss of value when key people leave.

Illiquidity: fixed discounts from studies of restricted stock
(:func:`load_restricted_stock_studies`), Silber's restricted stock
regression (:func:`illiquidity_discount_restricted_stock`) and a base
discount adjusted for revenue and profitability
(:func:`illiquidity_discount_revenue_adjusted`, book figure 24.1), the
synthetic bid-ask spread (:func:`illiquidity_discount_bid_ask`) and two
option-based discounts (:func:`illiquidity_discount_put`,
:func:`illiquidity_discount_lookback`).

Valuations, which build on :func:`investval.dcf.discount_cash_flows`:
:func:`private_firm_finite_life` (a private sale of a business that closes
after a fixed number of years), :func:`private_firm_going_concern` (an IPO:
high growth, a transition and stable growth, options and value per share)
and :func:`private_firm_staged` (a cost of equity that falls as venture
capitalists and then the market replace the owner). Control and private
equity: :func:`stake_value`, :func:`control_premium`,
:func:`voting_share_values` (the function of chapter 16,
:func:`investval.dcf.voting_share_values`, re-exported here) and
:func:`private_equity_ownership`. Relative
valuation: :func:`private_firm_multiple` and
:func:`adjust_transaction_multiple`.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 24,
   "Valuing private firms".
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import pandas as pd
from scipy import special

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
    is_pandas,
    prepare,
)
from .accounting import capitalize_operating_leases, debt_to_capital_from_debt_to_equity
from .cost_of_capital import (
    after_tax_cost_of_debt,
    capm_cost_of_equity,
    lever_beta,
    wacc,
)
from .dcf import (
    DCFResult,
    discount_cash_flows,
    distress_adjusted_value,
    voting_share_values,
)
from .exceptions import ConvergenceError
from .growth import transition_path
from .options import black_scholes_put

__all__ = [
    "ConsistentCostOfCapitalResult",
    "GoingConcernResult",
    "PrivateEquityOwnershipResult",
    "PrivateFirmCostOfCapitalResult",
    "PrivateFirmEarningsResult",
    "PrivateFirmResult",
    "StagedValueResult",
    "adjust_private_firm_earnings",
    "adjust_transaction_multiple",
    "after_personal_tax_cost_of_equity",
    "consistent_cost_of_capital",
    "control_premium",
    "fundamental_beta",
    "illiquidity_discount_bid_ask",
    "illiquidity_discount_lookback",
    "illiquidity_discount_put",
    "illiquidity_discount_restricted_stock",
    "illiquidity_discount_revenue_adjusted",
    "key_person_discount",
    "load_restricted_stock_studies",
    "private_equity_ownership",
    "private_firm_cost_of_capital",
    "private_firm_finite_life",
    "private_firm_going_concern",
    "private_firm_multiple",
    "private_firm_staged",
    "private_firm_valuation_inputs",
    "stake_value",
    "total_beta",
    "voting_share_values",
]

_RESTRICTED_STOCK_SOURCE = (
    "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), ch. 24, "
    "'Empirical evidence and current practice' (p. 936 of the Russian ed., "
    "Alpina Publisher, 2025); studies: Maher (1976), Moroney (1973), "
    "Silber (1991)"
)

# Book table 24.2 (p. 941 of the Russian ed.): how the motive of the
# valuation changes its inputs. A sale to a public firm and an IPO share a
# column.
_VALUATION_INPUTS = {
    "private_sale": {
        "cost_of_equity": (
            "Based on the total beta, with a correlation that reflects the "
            "diversification of the potential buyer"
        ),
        "cost_of_debt": (
            "May include an additional spread because the firm is private"
        ),
        "tax_rate": "Tax rate of the private (individual) buyer",
        "life": "Finite life, or liquidation value as the terminal value",
        "illiquidity_discount": "An illiquidity discount applies",
    },
    "public_sale": {
        "cost_of_equity": (
            "Based on the market beta, because the marginal investor is diversified"
        ),
        "cost_of_debt": "Based on a synthetic rating estimated from public firms",
        "tax_rate": "Marginal corporate tax rate",
        "life": "Infinite life in the terminal value",
        "illiquidity_discount": "No illiquidity discount",
    },
}
_MOTIVES = ("private_sale", "public_sale", "ipo")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _nan_where(x: Any, invalid: Any) -> Any:
    """Replace the flagged elements of ``x`` with ``nan``, keeping labels.

    Used to pass inputs that already failed a domain check to a library
    function without triggering its own check (and a second warning).
    """
    if is_pandas(x):
        return x.mask(invalid)
    return np.where(invalid, np.nan, x)


def _scalar(value: Any, name: str) -> float:
    """Convert a scalar input of a model; arrays are a structural error."""
    if is_pandas(value) or np.ndim(value) != 0:
        raise TypeError(f"{name} must be a scalar in a private firm valuation model")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number; got {value!r}") from exc


def _count(value: Any, name: str, *, minimum: int = 0) -> int:
    """Validate a number of years (structural check)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {value!r}")
    return int(value)


def _between(x: Any, low: float, high: float) -> Any:
    """True where ``x`` lies outside ``[low, high]`` (``nan`` is not flagged)."""
    return (x < low) | (x > high)


def _checked_tax_rate(tax_rate: Any) -> float:
    """A scalar tax rate of a model; ``nan`` once reported outside [0, 1]."""
    t = _scalar(tax_rate, "tax_rate")
    if domain_check(t < 0.0 or t > 1.0, "tax_rate must be between 0 and 1"):
        return float("nan")
    return t


def _checked_cost_of_capital(value: Any, name: str) -> float:
    """A scalar discount rate of a model; ``nan`` once reported not above -1."""
    rate = _scalar(value, name)
    if domain_check(rate <= -1.0, f"{name} must be greater than -1"):
        return float("nan")
    return rate


def _fcff_projection(
    base_ebit: float,
    tax_rate: float,
    growth: np.ndarray,
    reinvestment: np.ndarray,
    rates: np.ndarray,
    terminal_value: float,
) -> DCFResult:
    """Project and discount free cash flows to the firm.

    Operating income grows year by year, is taxed, and the reinvestment
    rate gives the free cash flow to the firm. Generic FCFF projections are
    the area of the FCFF models (book chapter 15); this helper serves the
    private firm models until those exist.
    """
    ebit = base_ebit * np.cumprod(1.0 + growth)
    after_tax = ebit * (1.0 - tax_rate)
    reinvested = after_tax * reinvestment
    fcff = after_tax - reinvested
    columns = {
        "growth": growth,
        "ebit": ebit,
        "after_tax_ebit": after_tax,
        "reinvestment_rate": reinvestment,
        "reinvestment": reinvested,
        "fcff": fcff,
    }
    finite = bool(np.isfinite(terminal_value))
    result = discount_cash_flows(
        fcff, rates, terminal_value=terminal_value if finite else 0.0, columns=columns
    )
    if finite:
        return result
    nan = float("nan")
    return DCFResult(
        value=nan,
        pv_cash_flows=result.pv_cash_flows,
        terminal_value=nan,
        pv_terminal_value=nan,
        projection=result.projection,
    )


def _fcff_three_stage(
    base_ebit: float,
    tax_rate: float,
    high_growth: float,
    n_years: int,
    n_transition_years: int,
    cost_of_capital: float,
    stable_growth: float,
    reinvestment_rate: float,
    stable_reinvestment_rate: float,
    stable_cost_of_capital: float,
) -> tuple[DCFResult, float]:
    """Three-stage FCFF model with a linear transition (book ch. 15 and 24).

    High growth for ``n_years``; growth, the reinvestment rate and the cost
    of capital then move in equal steps to their stable values over
    ``n_transition_years``; stable growth forever after. Returns the
    discounted projection and the free cash flow of the first stable year.
    """

    def path(high: float, stable: float) -> np.ndarray:
        transition = (
            np.atleast_1d(transition_path(high, stable, n_transition_years))
            if n_transition_years
            else np.empty(0)
        )
        return np.concatenate((np.full(n_years, high), transition))

    growth = path(high_growth, stable_growth)
    reinvestment = path(reinvestment_rate, stable_reinvestment_rate)
    rates = path(cost_of_capital, stable_cost_of_capital)
    ebit_last = base_ebit * float(np.prod(1.0 + growth))
    terminal_fcff = (
        ebit_last
        * (1.0 - tax_rate)
        * (1.0 + stable_growth)
        * (1.0 - stable_reinvestment_rate)
    )
    mask = domain_check(
        stable_cost_of_capital <= stable_growth,
        "stable_cost_of_capital must be greater than stable_growth",
    )
    terminal = (
        float("nan")
        if mask is not None
        else terminal_fcff / (stable_cost_of_capital - stable_growth)
    )
    projection = _fcff_projection(
        base_ebit, tax_rate, growth, reinvestment, rates, terminal
    )
    return projection, terminal_fcff


def _equity_claims(
    value: float,
    cash: Any,
    debt: Any,
    options_value: Any,
    shares_outstanding: Any,
    illiquidity_discount: Any,
) -> dict[str, float]:
    """From the value of the operating assets to the value per share."""
    c = _scalar(cash, "cash")
    d = _scalar(debt, "debt")
    options = _scalar(options_value, "options_value")
    discount = _scalar(illiquidity_discount, "illiquidity_discount")
    nan = float("nan")
    shares = (
        nan
        if shares_outstanding is None
        else _scalar(shares_outstanding, "shares_outstanding")
    )
    discount_mask = domain_check(
        discount < 0.0 or discount > 1.0,
        "illiquidity_discount must be between 0 and 1",
    )
    shares_mask = domain_check(
        shares_outstanding is not None and shares <= 0.0,
        "shares_outstanding must be positive",
    )
    equity = value + c - d
    common = nan if discount_mask is not None else (equity - options) * (1.0 - discount)
    per_share = nan if shares_mask is not None else common / shares
    return {
        "cash": c,
        "debt": d,
        "equity_value": equity,
        "options_value": options,
        "illiquidity_discount": discount,
        "common_equity_value": common,
        "value_per_share": per_share,
    }


def _silber_discount(
    revenue: Any,
    block_size: Any,
    profitable: Any,
    customer_relationship: Any,
    coefficients: tuple[float, float, float, float, float],
) -> Any:
    """``1 - RPRS / 100`` from Silber's regression of ln(RPRS)."""
    a, b, c, d, e = coefficients
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_ratio = (
            a
            + b * np.log(revenue)
            + c * np.log(100.0 * block_size)
            + d * profitable
            + e * customer_relationship
        )
        return 1.0 - np.exp(log_ratio) / 100.0


def _per_year(x: Any, n: int, name: str) -> np.ndarray:
    """A scalar or one value per forecast year, as a float array of length n."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.ndim != 1 or arr.size != n:
        raise ValueError(
            f"{name} must be a scalar or have one value per year (length {n}); "
            f"got shape {arr.shape}"
        )
    return arr


def _align_years(**inputs: Any) -> tuple[dict[str, Any], pd.Index | None]:
    """Align the per-year Series among ``inputs`` on their labels.

    Series are aligned with :func:`investval._validation.align_pandas`, as
    pandas arithmetic does (the same labels in another order are matched,
    never paired by position). Series whose labels differ, not only in
    order, describe different years: a structural error. Returns the
    inputs and the labels of the years (``None`` without a Series).
    """
    aligned = dict(zip(inputs, align_pandas(*inputs.values()), strict=True))
    series = [name for name, value in inputs.items() if isinstance(value, pd.Series)]
    if any(len(aligned[name]) != len(inputs[name]) for name in series):
        labels = "; ".join(f"{name} {list(inputs[name].index)}" for name in series)
        raise ValueError(f"the per-year Series must have the same labels; got {labels}")
    index = aligned[series[0]].index if series else None
    return aligned, index


# ---------------------------------------------------------------------------
# Betas and discount rates
# ---------------------------------------------------------------------------


def fundamental_beta(
    roe: FloatLike,
    fixed_assets_to_total_assets: FloatLike,
    book_debt_to_capital: FloatLike,
    growth: FloatLike,
    effective_tax_rate: FloatLike,
    *,
    intercept: float = 0.93,
    roe_coefficient: float = -0.04,
    fixed_assets_coefficient: float = 0.167,
    debt_coefficient: float = 0.17,
    growth_coefficient: float = 0.74,
    tax_coefficient: float = -0.31,
) -> Any:
    r"""Beta predicted from fundamentals by the book's cross-sectional regression.

    Researchers since Beaver, Kettler and Scholes (1970) have related the
    betas of public firms to variables that can be observed without stock
    prices. The book's update of that regression, on 2,239 US firms in
    January 2011, needs only accounting data and a growth forecast, so it
    gives a beta for a private firm:

    .. math::

        \beta = 0.93 - 0.04\,ROE + 0.167\,\frac{FA}{TA} + 0.17\,DC
                + 0.74\,g - 0.31\,t.

    Firms with more debt and faster growth have higher betas; firms with
    higher returns on equity and higher effective tax rates lower ones.

    Parameters
    ----------
    roe : float, array_like or pandas object
        Return on equity, as a decimal.
    fixed_assets_to_total_assets : float, array_like or pandas object
        Fixed (non-current) assets over total assets.
    book_debt_to_capital : float, array_like or pandas object
        Book value of debt over book debt plus book equity.
    growth : float, array_like or pandas object
        Expected annual growth in net income over the next five years.
    effective_tax_rate : float, array_like or pandas object
        Effective tax rate.
    intercept : float, default 0.93
        Intercept of the regression (book, ch. 24, p. 917 of the Russian
        ed.; 2,239 US firms, January 2011; t-statistic 42.37).
    roe_coefficient : float, default -0.04
        Coefficient of the return on equity (same source; t = 5.65).
    fixed_assets_coefficient : float, default 0.167
        Coefficient of fixed over total assets (same source; t = 6.50).
    debt_coefficient : float, default 0.17
        Coefficient of the book debt ratio (same source; t = 5.85).
    growth_coefficient : float, default 0.74
        Coefficient of expected growth (same source; t = 9.57).
    tax_coefficient : float, default -0.31
        Coefficient of the effective tax rate (same source; t = 6.31).

    Returns
    -------
    float, ndarray or pandas object
        Predicted levered (equity) beta.

    See Also
    --------
    total_beta : Scale a market beta up for an undiversified owner.
    investval.cost_of_capital.RegressionBeta : An accounting beta from
        earnings changes.
    investval.cost_of_capital.comparables_unlevered_beta : A bottom-up beta.

    Notes
    -----
    The regression explains only 9.3 % of the variation in betas, so its
    predictions carry a large standard error: 0.21 for InfoSoft, a range of
    1.09 to 1.51 at 67 % confidence around 1.30. The book prefers bottom-up
    betas, which average the betas of many comparable firms.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Fundamental betas".
    .. [2] W. Beaver, P. Kettler and M. Scholes, "The association between
       market determined and accounting determined risk measures",
       *The Accounting Review* 45(4), 1970.

    Examples
    --------
    InfoSoft (book illustration 24.2): ROE 18 %, fixed assets 40 % of total
    assets, no debt, 50 % expected growth, 20 % effective tax rate:

    >>> from investval.private_firms import fundamental_beta
    >>> round(fundamental_beta(0.18, 0.40, 0.0, 0.50, 0.20), 2)
    1.3
    """
    r, fa, dc, g, t = prepare(
        roe,
        fixed_assets_to_total_assets,
        book_debt_to_capital,
        growth,
        effective_tax_rate,
    )
    result = (
        intercept
        + roe_coefficient * r
        + fixed_assets_coefficient * fa
        + debt_coefficient * dc
        + growth_coefficient * g
        + tax_coefficient * t
    )
    return finalize(result)


def total_beta(beta: FloatLike, correlation: FloatLike) -> Any:
    r"""Total beta: a market beta scaled up to all the risk of the firm.

    A beta measures only the risk an investment adds to a diversified
    portfolio. The owner of a private firm with all his wealth in it bears
    all its risk. Since the market beta is
    :math:`\rho_{jm} \sigma_j / \sigma_m`, dividing it by the correlation
    with the market gives the relative standard deviation
    :math:`\sigma_j / \sigma_m`, the *total beta*:

    .. math::

        \beta_{total} = \frac{\beta_{market}}{\rho_{jm}}.

    The same formula with the correlation of a venture capitalist's or a
    private equity investor's portfolio with the market gives the beta of a
    partially diversified investor; a fully diversified investor (the stock
    market in an IPO, a public acquirer) has a correlation of one and uses
    the market beta.

    Parameters
    ----------
    beta : float, array_like or pandas object
        Market beta, levered or unlevered (the total beta is of the same
        kind), typically the average of public comparable firms.
    correlation : float, array_like or pandas object
        Correlation with the market: of the comparable firms, for a buyer
        with all his wealth in the firm; of the investor's portfolio, for a
        partially diversified buyer. Must be in (0, 1].

    Returns
    -------
    float, ndarray or pandas object
        Total beta.

    Raises
    ------
    ValueError
        If the correlation is not in (0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    private_firm_cost_of_capital : Cost of capital with a total beta.
    private_firm_staged : Correlations that rise as investors diversify.
    investval.cost_of_capital.lever_beta : Lever a total unlevered beta.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Adjusting for non-diversification" and "Valuing venture
       capital and private equity stakes".

    Examples
    --------
    Chez Pierre (book illustration 24.4): restaurants have an unlevered beta
    of 1.21 and a correlation of 48.41 % with the market; levered at a
    debt-to-equity ratio of 22.08 % and a 40 % tax rate:

    >>> from investval.cost_of_capital import lever_beta
    >>> from investval.private_firms import total_beta
    >>> unlevered = total_beta(1.21, 0.4841)
    >>> round(unlevered, 2), round(lever_beta(unlevered, 0.2208, 0.40), 2)
    (2.5, 2.83)

    The owner, a venture capitalist and the stock market (book, ch. 24):

    >>> total_beta(1.0, [0.25, 0.5, 1.0])
    array([4., 2., 1.])
    """
    b, rho = prepare(beta, correlation)
    mask = domain_check(_bad_correlation(rho), "correlation must be in (0, 1]")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = b / rho
    return finalize(apply_mask(result, mask))


def _bad_correlation(rho: Any) -> Any:
    """True where a correlation is outside (0, 1]."""
    return (rho <= 0.0) | (rho > 1.0)


@dataclass(frozen=True, repr=False)
class PrivateFirmCostOfCapitalResult(Result):
    """Outcome of :func:`private_firm_cost_of_capital`.

    Attributes
    ----------
    unlevered_beta : float, ndarray or pandas object
        Market unlevered beta of the business (the input).
    correlation : float, ndarray or pandas object
        Correlation with the market used to scale it (1 for a diversified
        buyer).
    total_unlevered_beta : float, ndarray or pandas object
        ``unlevered_beta / correlation``.
    levered_beta : float, ndarray or pandas object
        Total beta levered at ``debt_to_equity``: the beta of the cost of
        equity.
    cost_of_equity : float, ndarray or pandas object
        CAPM cost of equity with ``levered_beta``.
    cost_of_debt : float, ndarray or pandas object
        Pre-tax cost of debt (the input).
    after_tax_cost_of_debt : float, ndarray or pandas object
        ``cost_of_debt * (1 - tax_rate)``.
    debt_to_equity : float, ndarray or pandas object
        Debt-to-equity ratio used to lever the beta.
    debt_to_capital : float, ndarray or pandas object
        The same leverage as a weight, ``D/E / (1 + D/E)``.
    cost_of_capital : float, ndarray or pandas object
        Weighted average cost of capital.
    """

    unlevered_beta: Any
    correlation: Any
    total_unlevered_beta: Any
    levered_beta: Any
    cost_of_equity: Any
    cost_of_debt: Any
    after_tax_cost_of_debt: Any
    debt_to_equity: Any
    debt_to_capital: Any
    cost_of_capital: Any


def private_firm_cost_of_capital(
    unlevered_beta: FloatLike,
    debt_to_equity: FloatLike,
    tax_rate: FloatLike,
    riskfree_rate: FloatLike,
    equity_risk_premium: FloatLike,
    cost_of_debt: FloatLike,
    *,
    correlation: FloatLike = 1.0,
) -> PrivateFirmCostOfCapitalResult:
    r"""Cost of capital of a private firm, with a total beta for an undiversified buyer.

    Chains the steps of the book's illustrations 24.3-24.6: the unlevered
    beta of public comparables is divided by their correlation with the
    market (:func:`total_beta`), levered at the debt-to-equity ratio the
    private firm is assumed to keep (the industry average or a target; the
    book insists on using the same ratio for the beta and for the weights),
    turned into a CAPM cost of equity and weighted with the after-tax cost of
    debt:

    .. math::

        \beta_L = \frac{\beta_U}{\rho} \left[1 + (1 - t) \frac{D}{E}\right],
        \quad
        k_c = (r_f + \beta_L \, ERP) \frac{E}{D + E}
              + k_d (1 - t) \frac{D}{D + E}.

    Parameters
    ----------
    unlevered_beta : float, array_like or pandas object
        Market unlevered beta of the business, from public comparables.
    debt_to_equity : float, array_like or pandas object
        Market debt-to-equity ratio the firm is assumed to keep (industry
        average or target); non-negative.
    tax_rate : float, array_like or pandas object
        Marginal tax rate of the buyer (corporate rate for a public buyer
        or an IPO, the individual's rate for a private buyer); between 0
        and 1.
    riskfree_rate : float, array_like or pandas object
        Risk-free rate.
    equity_risk_premium : float, array_like or pandas object
        Equity risk premium.
    cost_of_debt : float, array_like or pandas object
        Pre-tax cost of debt, for example from a synthetic rating
        (:func:`~investval.cost_of_capital.synthetic_default_spread` with the
        small-firm table) plus any extra spread banks charge private firms.
    correlation : float, array_like or pandas object, default 1.0
        Correlation that scales the beta: 1 for a diversified buyer (an IPO
        or a sale to a public firm, the default), the comparables'
        correlation with the market for an owner with all his wealth in the
        firm, the correlation of the investor's portfolio in between.

    Returns
    -------
    PrivateFirmCostOfCapitalResult
        Betas, costs of equity and debt, weights and the cost of capital.

    Raises
    ------
    ValueError
        If the correlation is not in (0, 1], the debt-to-equity ratio is
        negative or the tax rate is outside [0, 1] and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    total_beta : The scaling step.
    consistent_cost_of_capital : Weights from the firm's estimated value.
    investval.cost_of_capital.cost_of_capital : The public-firm version
        from market values.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Discount rates" ("Cost of equity", "From cost of equity to
       cost of capital").

    Examples
    --------
    Chez Pierre valued for a sale to an undiversified individual (book
    illustration 24.6): restaurant betas of 1.21, a correlation of 48.41 %,
    the industry debt-to-equity ratio of 22.08 %, a 40 % tax rate, a 3.5 %
    risk-free rate, a 5 % premium and a 7.5 % pre-tax cost of debt:

    >>> from investval.private_firms import private_firm_cost_of_capital
    >>> res = private_firm_cost_of_capital(
    ...     1.21, 0.2208, 0.40, 0.035, 0.05, 0.075, correlation=0.4841
    ... )
    >>> round(res.levered_beta, 2), round(res.cost_of_equity, 4)
    (2.83, 0.1765)
    >>> round(res.debt_to_capital, 4), round(res.cost_of_capital, 4)
    (0.1809, 0.1527)

    InfoSoft, valued for an IPO, keeps its market beta of 1.60 and has no
    debt:

    >>> private_firm_cost_of_capital(1.60, 0.0, 0.40, 0.035, 0.05, 0.05).cost_of_capital
    0.115
    """
    bu, de, t, rf, erp, kd, rho = prepare(
        unlevered_beta,
        debt_to_equity,
        tax_rate,
        riskfree_rate,
        equity_risk_premium,
        cost_of_debt,
        correlation,
    )
    bad_rho = _bad_correlation(rho)
    bad_de = de < 0.0
    bad_t = _between(t, 0.0, 1.0)
    mask = combine_masks(
        domain_check(bad_rho, "correlation must be in (0, 1]"),
        domain_check(bad_de, "debt_to_equity must be non-negative"),
        domain_check(bad_t, "tax_rate must be between 0 and 1"),
    )
    if mask is not None:
        rho = _nan_where(rho, bad_rho)
        de = _nan_where(de, bad_de)
        t = _nan_where(t, bad_t)
    total = total_beta(bu, rho)
    levered = lever_beta(total, de, t)
    ke = capm_cost_of_equity(rf, levered, erp)
    dc = debt_to_capital_from_debt_to_equity(de)
    kc = wacc(ke, kd, t, dc)

    def out(x: Any) -> Any:
        return finalize(apply_mask(x, mask))

    return PrivateFirmCostOfCapitalResult(
        unlevered_beta=finalize(bu),
        correlation=finalize(rho),
        total_unlevered_beta=out(total),
        levered_beta=out(levered),
        cost_of_equity=out(ke),
        cost_of_debt=finalize(kd),
        after_tax_cost_of_debt=after_tax_cost_of_debt(kd, t),
        debt_to_equity=finalize(de),
        debt_to_capital=out(dc),
        cost_of_capital=out(kc),
    )


@dataclass(frozen=True, repr=False)
class ConsistentCostOfCapitalResult(PrivateFirmCostOfCapitalResult):
    """Outcome of :func:`consistent_cost_of_capital`.

    Attributes
    ----------
    unlevered_beta, correlation, total_unlevered_beta, levered_beta : float
        Betas, as in :class:`PrivateFirmCostOfCapitalResult`.
    cost_of_equity, cost_of_debt, after_tax_cost_of_debt : float
        Costs of the components of capital.
    debt_to_equity : float
        Debt over the estimated value of equity at the fixed point.
    debt_to_capital : float
        Debt over the estimated value of the firm.
    cost_of_capital : float
        Cost of capital consistent with the estimated values.
    firm_value : float
        Value of the firm at that cost of capital.
    equity_value : float
        ``firm_value`` minus debt.
    n_iterations : int
        Number of valuations until the debt-to-equity ratio settled.
    """

    firm_value: float
    equity_value: float
    n_iterations: int


def consistent_cost_of_capital(
    firm_value: Callable[[float], float],
    debt: float,
    unlevered_beta: float,
    tax_rate: float,
    riskfree_rate: float,
    equity_risk_premium: float,
    cost_of_debt: float,
    *,
    debt_to_equity: float,
    correlation: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> ConsistentCostOfCapitalResult:
    r"""Cost of capital whose weights match the firm's own estimated value.

    A private firm has no market values to weight debt and equity with, and
    using estimated values is circular: the value needs the cost of capital
    and the cost of capital needs the value. The book's way out is
    successive approximation: start from the book debt ratio, value the
    firm, recompute the debt ratio from the estimated values, and repeat
    until the weights used in the cost of capital match the estimated
    values. Each step levers the (total) beta at the current ratio, as in
    :func:`private_firm_cost_of_capital`.

    Parameters
    ----------
    firm_value : callable
        Function of the cost of capital returning the value of the firm
        (debt plus equity), for example a lambda around
        :func:`private_firm_finite_life` or :func:`private_firm_going_concern`
        that returns ``.value`` plus cash.
    debt : float
        Debt of the firm (including the debt value of operating leases).
    unlevered_beta : float
        Market unlevered beta of the business.
    tax_rate : float
        Marginal tax rate.
    riskfree_rate : float
        Risk-free rate.
    equity_risk_premium : float
        Equity risk premium.
    cost_of_debt : float
        Pre-tax cost of debt.
    debt_to_equity : float
        Starting debt-to-equity ratio; the book starts from book values.
    correlation : float, default 1.0
        Correlation that scales the beta; see :func:`total_beta`.
    tol : float, default 1e-10
        Stop when the debt-to-equity ratio changes by less than ``tol``
        (relative to the ratio when it exceeds 1).
    max_iter : int, default 100
        Maximum number of valuations.

    Returns
    -------
    ConsistentCostOfCapitalResult
        The consistent cost of capital, its components, the firm and equity
        values and the number of iterations.

    Raises
    ------
    TypeError
        If ``firm_value`` is not callable or another input is not a scalar.
    ValueError
        If ``tol`` or ``max_iter`` is not positive, or, under the default
        ``invalid`` option, the estimated firm value does not exceed the
        debt (no positive equity to weight).
    ConvergenceError
        If the ratio has not settled after ``max_iter`` valuations.

    See Also
    --------
    private_firm_cost_of_capital : One step of the iteration.

    Notes
    -----
    The book notes that the values always converge. The fixed point
    satisfies :math:`D/E = D / (V(k_c) - D)` with
    :math:`k_c = k_c(D/E)`; it does not depend on the starting ratio when
    the iteration converges.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Debt ratios" (successive approximation).

    Examples
    --------
    A firm whose operating assets produce 100 a year growing 2 % forever,
    with debt of 400:

    >>> from investval.private_firms import consistent_cost_of_capital
    >>> res = consistent_cost_of_capital(
    ...     lambda rate: 100.0 / (rate - 0.02),
    ...     400.0,
    ...     1.0,
    ...     0.40,
    ...     0.04,
    ...     0.05,
    ...     0.06,
    ...     debt_to_equity=0.5,
    ... )
    >>> round(res.debt_to_capital, 4), round(res.cost_of_capital, 4)
    (0.2555, 0.0839)
    >>> round(res.debt_to_equity - 400.0 / res.equity_value, 10)
    0.0
    """
    if not callable(firm_value):
        raise TypeError("firm_value must be a callable of the cost of capital")
    d = _scalar(debt, "debt")
    inputs = (
        _scalar(unlevered_beta, "unlevered_beta"),
        _scalar(tax_rate, "tax_rate"),
        _scalar(riskfree_rate, "riskfree_rate"),
        _scalar(equity_risk_premium, "equity_risk_premium"),
        _scalar(cost_of_debt, "cost_of_debt"),
    )
    rho = _scalar(correlation, "correlation")
    ratio = _scalar(debt_to_equity, "debt_to_equity")
    if not tol > 0:
        raise ValueError(f"tol must be positive; got {tol!r}")
    max_iter = _count(max_iter, "max_iter", minimum=1)

    def step(de: float) -> PrivateFirmCostOfCapitalResult:
        bu, t, rf, erp, kd = inputs
        return private_firm_cost_of_capital(bu, de, t, rf, erp, kd, correlation=rho)

    def failed(result: PrivateFirmCostOfCapitalResult, n: int) -> Any:
        nan = float("nan")
        values = {f.name: getattr(result, f.name) for f in fields(result)}
        for name in ("total_unlevered_beta", "levered_beta", "cost_of_equity"):
            values[name] = nan
        values.update(debt_to_equity=nan, debt_to_capital=nan, cost_of_capital=nan)
        return ConsistentCostOfCapitalResult(
            **values, firm_value=nan, equity_value=nan, n_iterations=n
        )

    for n in range(1, max_iter + 1):
        current = step(ratio)
        if not np.isfinite(current.cost_of_capital):
            return failed(current, n)
        value = float(firm_value(current.cost_of_capital))
        if np.isnan(value):  # a missing value propagates, without a report
            return failed(current, n)
        equity = value - d
        if equity <= 0.0:
            message = (
                f"firm value must exceed debt to weight equity; got firm value "
                f"{value!r} and debt {d!r}"
            )
            domain_check(True, message)
            return failed(current, n)
        new_ratio = d / equity
        if abs(new_ratio - ratio) <= tol * max(1.0, abs(ratio)):
            final = step(new_ratio)
            value = float(firm_value(final.cost_of_capital))
            values = {f.name: getattr(final, f.name) for f in fields(final)}
            return ConsistentCostOfCapitalResult(
                **values, firm_value=value, equity_value=value - d, n_iterations=n
            )
        ratio = new_ratio
    raise ConvergenceError(
        f"the debt-to-equity ratio did not settle in {max_iter} valuations"
    )


def after_personal_tax_cost_of_equity(
    cost_of_equity: FloatLike, personal_tax_rate: FloatLike
) -> Any:
    r"""Cost of equity after the investor's personal taxes.

    Risk and return models give a required return after corporate taxes
    but before the investor's personal taxes. When the cash flows of a
    private business are measured after its owner's personal taxes (a sole
    proprietorship, a partnership, an S corporation valued after the
    shareholders' taxes), the discount rate must be after personal taxes
    too:

    .. math::

        k_{e, \text{after personal tax}} = k_e (1 - t_{personal}).

    Parameters
    ----------
    cost_of_equity : float, array_like or pandas object
        Cost of equity before personal taxes, for example from the CAPM.
    personal_tax_rate : float, array_like or pandas object
        Tax rate the investor pays on the full return (dividends and capital
        gains); between 0 and 1.

    Returns
    -------
    float, ndarray or pandas object
        Cost of equity after personal taxes.

    Raises
    ------
    ValueError
        If the tax rate is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    adjust_private_firm_earnings : Earnings at the buyer's tax rate.

    Notes
    -----
    The alternative the book gives for an S corporation is to discount
    pre-tax cash flows at a pre-tax rate; the key is to match the discount
    rate to the cash flows.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, box "Pre-tax or post-tax?" (section "The tax effect").

    Examples
    --------
    A cost of equity of about 8 % for public firms in June 2011 and a 15 %
    tax on dividends and capital gains (book, ch. 24):

    >>> from investval.private_firms import after_personal_tax_cost_of_equity
    >>> round(after_personal_tax_cost_of_equity(0.08, 0.15), 4)
    0.068
    """
    ke, tp = prepare(cost_of_equity, personal_tax_rate)
    mask = domain_check(
        _between(tp, 0.0, 1.0), "personal_tax_rate must be between 0 and 1"
    )
    return finalize(apply_mask(ke * (1.0 - tp), mask))


# ---------------------------------------------------------------------------
# Cash flows
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class PrivateFirmEarningsResult(Result):
    """Outcome of :func:`adjust_private_firm_earnings`.

    Attributes
    ----------
    reported_ebit : float, ndarray or pandas object
        Operating income as reported by the firm.
    owner_salary : float, ndarray or pandas object
        Salary charged for the owner's services (subtracted).
    personal_expenses : float, ndarray or pandas object
        Personal expenses run through the business (added back).
    lease_debt : float
        Present value of the lease commitments at the pre-tax cost of debt
        (0 without leases); add it to the firm's debt.
    imputed_interest : float
        ``lease_debt`` times the pre-tax cost of debt.
    imputed_depreciation : float
        Lease expense of the year minus the imputed interest: the part of
        the lease payment that pays down the leased asset.
    adjusted_ebit : float, ndarray or pandas object
        Reported operating income minus the owner's salary plus personal
        expenses plus the imputed interest (the lease expense is replaced
        by the imputed depreciation).
    after_tax_ebit : float, ndarray or pandas object
        ``adjusted_ebit * (1 - tax_rate)``: the starting point of the
        free cash flow to the firm.
    adjusted_interest_expense : float, ndarray or pandas object
        Actual interest expense plus the imputed interest on leases.
    taxable_income : float, ndarray or pandas object
        ``adjusted_ebit - adjusted_interest_expense``.
    taxes : float, ndarray or pandas object
        ``tax_rate * taxable_income`` (negative for a loss: a tax saving
        for an owner with other income).
    net_income : float, ndarray or pandas object
        ``taxable_income - taxes``.
    reported_net_income : float, ndarray or pandas object
        Net income from the reported operating income and interest at the
        same tax rate.
    """

    reported_ebit: Any
    owner_salary: Any
    personal_expenses: Any
    lease_debt: float
    imputed_interest: float
    imputed_depreciation: float
    adjusted_ebit: Any
    after_tax_ebit: Any
    adjusted_interest_expense: Any
    taxable_income: Any
    taxes: Any
    net_income: Any
    reported_net_income: Any


def adjust_private_firm_earnings(
    ebit: FloatLike,
    tax_rate: FloatLike,
    *,
    owner_salary: FloatLike = 0.0,
    personal_expenses: FloatLike = 0.0,
    interest_expense: FloatLike = 0.0,
    lease_commitments: Any = None,
    lease_expense: float | None = None,
    cost_of_debt: float | None = None,
) -> PrivateFirmEarningsResult:
    r"""Operating and net income of a private firm after the book's adjustments.

    Three problems distort the reported earnings of a private firm. Many
    owners draw no salary, or one unrelated to their work, because salary
    and dividends are taxed alike: the services of the owner (or of the
    people who would replace him) are an operating expense to charge.
    Personal expenses run through the business overstate expenses: add them
    back. And the tax rate depends on the buyer: the corporate rate for a
    public buyer or an IPO, an individual's rate for a private buyer. The
    book's illustration also capitalises operating leases, replacing the
    lease expense by the imputed depreciation of the leased asset:

    .. math::

        EBIT_{adj} = EBIT - \text{owner salary} + \text{personal expenses}
                     + k_d D_{lease},

    because the imputed depreciation is the lease payment minus the imputed
    interest :math:`k_d D_{lease}`.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Reported operating income (after the reported lease expense and
        salaries).
    tax_rate : float, array_like or pandas object
        Tax rate of the buyer; between 0 and 1.
    owner_salary : float, array_like or pandas object, default 0.0
        Market cost of the owner's services not charged in the accounts:
        what it would cost to hire people to do the owner's jobs, minus any
        salary he already draws (negative when he pays himself more than
        the market rate).
    personal_expenses : float, array_like or pandas object, default 0.0
        Personal expenses of the owner charged to the business (a home
        office, cars, relatives in nonexistent jobs).
    interest_expense : float, array_like or pandas object, default 0.0
        Interest expense on the firm's debt.
    lease_commitments : array_like or pandas.Series, optional
        Operating lease commitments for the coming years, to be capitalised
        with :func:`investval.accounting.capitalize_operating_leases`.
    lease_expense : float, optional
        Operating lease expense of the current year; defaults to the first
        commitment. Requires ``lease_commitments``.
    cost_of_debt : float, optional
        Pre-tax cost of debt that discounts the commitments; required with
        ``lease_commitments``.

    Returns
    -------
    PrivateFirmEarningsResult
        Adjusted operating income, the lease adjustments, taxable income,
        taxes and net income, next to the reported figures.

    Raises
    ------
    ValueError
        If ``lease_commitments`` is given without ``cost_of_debt`` or
        ``lease_expense`` without ``lease_commitments``, or the tax rate is
        outside [0, 1] and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.accounting.capitalize_operating_leases : The lease
        conversion.
    investval.cashflows.taxes_with_nol : Taxes with loss carryforwards.
    key_person_discount : What the firm loses without its owner.

    Notes
    -----
    Capitalising leases changes operating income but not taxable income:
    the imputed depreciation and interest add up to the lease payment.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Cash flows" ("Owner salaries and cash flows to equity",
       "Intermingling of personal and business expenses", "The tax
       effect").

    Examples
    --------
    Chez Pierre (book illustration 24.7), $ thousands: operating income of
    400, no salary for the chef-owner (a new chef costs 150), a lease of 120
    a year for 12 more years and a 7.5 % pre-tax cost of debt:

    >>> from investval.private_firms import adjust_private_firm_earnings
    >>> res = adjust_private_firm_earnings(
    ...     400.0,
    ...     0.40,
    ...     owner_salary=150.0,
    ...     lease_commitments=[120.0] * 12,
    ...     cost_of_debt=0.075,
    ... )
    >>> round(res.lease_debt, 2), round(res.imputed_interest, 2)
    (928.23, 69.62)
    >>> round(res.adjusted_ebit, 2), round(res.after_tax_ebit, 2)
    (319.62, 191.77)
    >>> round(res.net_income, 2)
    150.0

    The book prints a net income of 180.23: its taxable income forgets the
    imputed depreciation.
    """
    e, t, salary, personal, interest = prepare(
        ebit, tax_rate, owner_salary, personal_expenses, interest_expense
    )
    if lease_commitments is None:
        if lease_expense is not None:
            raise ValueError("lease_expense requires lease_commitments")
        lease_debt = imputed = depreciation = 0.0
    else:
        if cost_of_debt is None:
            raise ValueError("cost_of_debt is required to capitalise lease_commitments")
        leases = capitalize_operating_leases(lease_commitments, cost_of_debt)
        commitments, _ = as_1d(lease_commitments, "lease_commitments")
        expense = (
            float(commitments[0])
            if lease_expense is None
            else _scalar(lease_expense, "lease_expense")
        )
        lease_debt = float(leases.debt_value)
        imputed = float(leases.imputed_interest)
        depreciation = expense - imputed
    mask = domain_check(_between(t, 0.0, 1.0), "tax_rate must be between 0 and 1")
    adjusted = e - salary + personal + imputed
    total_interest = interest + imputed
    taxable = adjusted - total_interest
    taxes = t * taxable

    def out(x: Any) -> Any:
        return finalize(apply_mask(x, mask))

    return PrivateFirmEarningsResult(
        reported_ebit=finalize(e),
        owner_salary=finalize(salary),
        personal_expenses=finalize(personal),
        lease_debt=lease_debt,
        imputed_interest=imputed,
        imputed_depreciation=depreciation,
        adjusted_ebit=out(adjusted),
        after_tax_ebit=out(adjusted * (1.0 - t)),
        adjusted_interest_expense=out(total_interest),
        taxable_income=out(taxable),
        taxes=out(taxes),
        net_income=out(taxable - taxes),
        reported_net_income=out((e - interest) * (1.0 - t)),
    )


def key_person_discount(value: FloatLike, value_without_key_person: FloatLike) -> Any:
    r"""Discount for the loss of a key person: the share of value that leaves with him.

    The success of young firms, especially in services, often rests on the
    owner or a few key people. Value the firm as it is, value it again with
    the revenues, earnings and cash flows expected without them, and
    measure the loss:

    .. math::

        \text{discount} = \frac{V_{\text{as is}} - V_{\text{without key person}}}
                               {V_{\text{as is}}}.

    No formula gives the loss of cash flow; it varies from firm to firm and
    from person to person, and it is larger if the person may open a
    competing business. A non-compete agreement or a transition period
    reduces it.

    Parameters
    ----------
    value : float, array_like or pandas object
        Value of the firm as it is, with the key people; positive.
    value_without_key_person : float, array_like or pandas object
        Value after the loss of the key people.

    Returns
    -------
    float, ndarray or pandas object
        Discount as a share of the value as it is.

    Raises
    ------
    ValueError
        If ``value`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    investval.tvm.growing_perpetuity_present_value : The values of the
        book's example.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Key person valuation".

    Examples
    --------
    A restaurant with $1 million of after-tax cash flow growing 2 % at a
    12 % cost of capital is worth $10.2 million; without its famous chef the
    cash flow falls 20 % and the value to $8.16 million (book, ch. 24):

    >>> from investval.private_firms import key_person_discount
    >>> round(key_person_discount(10.2, 8.16), 4)
    0.2
    """
    v, without = prepare(value, value_without_key_person)
    mask = domain_check(v <= 0.0, "value must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (v - without) / v
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Illiquidity discounts
# ---------------------------------------------------------------------------


def load_restricted_stock_studies() -> pd.DataFrame:
    """Average discounts on restricted stock, the basis of fixed illiquidity discounts.

    Restricted securities are issued by public firms but not registered
    with the SEC: they can be placed privately but not resold in the market
    for two years, and only in limited amounts afterwards. They sell well
    below the price of the firm's traded shares, and the gap has served as
    the measure of the discount for illiquidity. Practice built on these
    averages applies a fixed discount of 20 to 30 % to the value of private
    firms, almost regardless of the firm.

    Returns
    -------
    pandas.DataFrame
        One row per study, indexed by ``study``, with the columns
        ``period`` (of the data), ``sample``, ``statistic`` (``"mean"`` or
        ``"median"``) and ``discount`` (decimal). ``attrs["source"]`` and
        ``attrs["as_of"]`` document the origin of the numbers.

    See Also
    --------
    illiquidity_discount_restricted_stock : A firm-specific discount from
        Silber's regression.
    illiquidity_discount_bid_ask : A discount from bid-ask spreads.

    Notes
    -----
    The book argues that a fixed discount ignores what makes discounts
    differ (the liquidity of the firm's assets, its financial health, the
    chance of an IPO, its size and the buyer's own need for liquidity) and
    prefers firm-specific estimates.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Empirical evidence and current practice".
    .. [2] J. M. Maher, "Discounts for lack of marketability for closely
       held business interests", *Taxes* 54, 1976.
    .. [3] R. E. Moroney, "Most courts overvalue closely held stocks",
       *Taxes* 51, 1973.
    .. [4] W. L. Silber, "Discounts on restricted stock: the impact of
       illiquidity on stock prices", *Financial Analysts Journal* 47(4),
       1991.

    Examples
    --------
    >>> from investval.private_firms import load_restricted_stock_studies
    >>> load_restricted_stock_studies()["discount"]
    study
    Maher (1976)      0.3543
    Moroney (1973)    0.3500
    Silber (1991)     0.3375
    Name: discount, dtype: float64
    """
    frame = pd.DataFrame(
        {
            "period": ["1969-1973", "from 1970", "1984-1989"],
            "sample": [
                "restricted stock bought by four mutual funds",
                "146 issues bought by 10 investment companies",
                "private placements of restricted stock",
            ],
            "statistic": ["mean", "mean", "median"],
            "discount": [0.3543, 0.35, 0.3375],
        },
        index=pd.Index(
            ["Maher (1976)", "Moroney (1973)", "Silber (1991)"], name="study"
        ),
    )
    frame.attrs["source"] = _RESTRICTED_STOCK_SOURCE
    frame.attrs["as_of"] = "1969-1989"
    return frame


def illiquidity_discount_restricted_stock(
    revenue: FloatLike,
    *,
    block_size: FloatLike = 1.0,
    profitable: Any = True,
    customer_relationship: Any = False,
    intercept: float = 4.33,
    revenue_coefficient: float = 0.036,
    block_coefficient: float = -0.142,
    earnings_coefficient: float = 0.174,
    customer_coefficient: float = 0.332,
) -> Any:
    r"""Illiquidity discount from Silber's regression on restricted stock.

    Silber (1991) related the discounts on restricted stock issues of
    1984-1989 to characteristics of the issuers:

    .. math::

        \ln(RPRS) = 4.33 + 0.036 \ln(REV) - 0.142 \ln(RBRT)
                    + 0.174\,DERN + 0.332\,DCUST,

    where :math:`RPRS` is the restricted over the unrestricted price in
    percent (100 minus the discount), :math:`REV` revenue in millions of
    dollars, :math:`RBRT` the restricted block as a percentage of the
    common stock, :math:`DERN` one for positive earnings and :math:`DCUST`
    one when the investor has a customer relationship with the firm.
    Discounts are smaller for larger and profitable firms and for smaller
    blocks. The book uses the regression for *differences* in discounts
    (:func:`illiquidity_discount_revenue_adjusted`): its sample is small and
    its levels are those of restricted stock.

    Parameters
    ----------
    revenue : float, array_like or pandas object
        Revenue in **millions of dollars**, the unit of the regression;
        positive.
    block_size : float, array_like or pandas object, default 1.0
        Stake sold as a fraction of the equity, in (0, 1]; the function
        converts it to the percentage the regression uses. The book values
        the whole firm (1.0, a block of 100 %).
    profitable : bool or array_like of bool, default True
        Whether the firm has positive earnings (:math:`DERN`).
    customer_relationship : bool or array_like of bool, default False
        Whether the investor is a customer of the firm (:math:`DCUST`).
    intercept : float, default 4.33
        Intercept of the regression (Silber 1991, restricted stock issues of
        1984-1989, as printed in ch. 24, p. 936 of the Russian ed.).
    revenue_coefficient : float, default 0.036
        Coefficient of :math:`\ln(REV)` (same source).
    block_coefficient : float, default -0.142
        Coefficient of :math:`\ln(RBRT)` (same source).
    earnings_coefficient : float, default 0.174
        Coefficient of :math:`DERN` (same source).
    customer_coefficient : float, default 0.332
        Coefficient of :math:`DCUST` (same source).

    Returns
    -------
    float, ndarray or pandas object
        :math:`1 - RPRS / 100`, the discount as a decimal.

    Raises
    ------
    ValueError
        If ``revenue`` is not positive or ``block_size`` is outside (0, 1]
        and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    illiquidity_discount_revenue_adjusted : A base discount adjusted with
        this regression.
    load_restricted_stock_studies : The average discounts.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Empirical evidence and current practice" and "Estimating
       firm-specific illiquidity discounts".
    .. [2] W. L. Silber, "Discounts on restricted stock: the impact of
       illiquidity on stock prices", *Financial Analysts Journal* 47(4),
       1991.

    Examples
    --------
    Book illustration 24.10: a profitable firm with $10 million of revenue,
    and Chez Pierre with $1.2 million:

    >>> from investval.private_firms import illiquidity_discount_restricted_stock
    >>> round(illiquidity_discount_restricted_stock(10.0), 4)
    0.4894
    >>> round(illiquidity_discount_restricted_stock(1.2), 4)
    0.5269
    """
    rev, block, dern, dcust = prepare(
        revenue, block_size, profitable, customer_relationship
    )
    mask = combine_masks(
        domain_check(rev <= 0.0, "revenue must be positive"),
        domain_check((block <= 0.0) | (block > 1.0), "block_size must be in (0, 1]"),
    )
    coefficients = (
        intercept,
        revenue_coefficient,
        block_coefficient,
        earnings_coefficient,
        customer_coefficient,
    )
    discount = _silber_discount(rev, block, dern, dcust, coefficients)
    return finalize(apply_mask(discount, mask))


def illiquidity_discount_revenue_adjusted(
    revenue: FloatLike,
    *,
    profitable: Any = True,
    base_discount: FloatLike = 0.25,
    base_revenue: FloatLike = 10.0,
    block_size: FloatLike = 1.0,
    intercept: float = 4.33,
    revenue_coefficient: float = 0.036,
    block_coefficient: float = -0.142,
    earnings_coefficient: float = 0.174,
) -> Any:
    r"""Base illiquidity discount adjusted for revenue and profitability.

    The book's practical use of Silber's regression: set a base discount
    for a profitable firm of a reference size and move it by the difference
    the regression predicts between that firm and the one being valued:

    .. math::

        D = D_{base} + D_{Silber}(REV, DERN) - D_{Silber}(REV_{base}, 1).

    Smaller and loss-making firms get larger discounts (book figure 24.1).

    Parameters
    ----------
    revenue : float, array_like or pandas object
        Revenue of the firm in **millions of dollars**; positive.
    profitable : bool or array_like of bool, default True
        Whether the firm has positive earnings.
    base_discount : float, array_like or pandas object, default 0.25
        Discount for a profitable firm with ``base_revenue``; the book's 25 %
        (figure 24.1 and illustration 24.10), within the 20-30 % of common
        practice.
    base_revenue : float, array_like or pandas object, default 10.0
        Revenue of the reference firm in millions of dollars (the book's
        $10 million).
    block_size : float, array_like or pandas object, default 1.0
        Stake sold as a fraction of the equity, the same for both firms.
    intercept : float, default 4.33
        Intercept of Silber's regression; see
        :func:`illiquidity_discount_restricted_stock`.
    revenue_coefficient : float, default 0.036
        Coefficient of log revenue (same source).
    block_coefficient : float, default -0.142
        Coefficient of the log block size (same source).
    earnings_coefficient : float, default 0.174
        Coefficient of the positive-earnings dummy (same source).

    Returns
    -------
    float, ndarray or pandas object
        Illiquidity discount as a decimal.

    Raises
    ------
    ValueError
        If ``revenue`` or ``base_revenue`` is not positive, ``base_discount``
        is outside [0, 1] or ``block_size`` outside (0, 1] and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    illiquidity_discount_restricted_stock : The regression itself.
    illiquidity_discount_bid_ask : The alternative from bid-ask spreads.

    Notes
    -----
    The book warns that the regression rests on a small sample of
    restricted stock; it gives the direction and rough size of the
    adjustment rather than a precise number.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Estimating firm-specific illiquidity discounts" ("Adjusted
       discount factors"), figure 24.1 and illustration 24.10.

    Examples
    --------
    Chez Pierre, with revenue of $1.2 million (book illustration 24.10):
    25 % + 52.69 % - 48.94 % = 28.75 %:

    >>> from investval.private_firms import illiquidity_discount_revenue_adjusted
    >>> round(illiquidity_discount_revenue_adjusted(1.2), 4)
    0.2875

    Figure 24.1, profitable and loss-making firms with $100 million of
    revenue:

    >>> round(illiquidity_discount_revenue_adjusted(100.0), 4)
    0.2059
    >>> round(illiquidity_discount_revenue_adjusted(100.0, profitable=False), 4)
    0.2945
    """
    rev, dern, base, base_rev, block = prepare(
        revenue, profitable, base_discount, base_revenue, block_size
    )
    mask = combine_masks(
        domain_check(rev <= 0.0, "revenue must be positive"),
        domain_check(base_rev <= 0.0, "base_revenue must be positive"),
        domain_check(_between(base, 0.0, 1.0), "base_discount must be between 0 and 1"),
        domain_check((block <= 0.0) | (block > 1.0), "block_size must be in (0, 1]"),
    )
    coefficients = (
        intercept,
        revenue_coefficient,
        block_coefficient,
        earnings_coefficient,
        0.0,
    )
    firm = _silber_discount(rev, block, dern, 0.0, coefficients)
    reference = _silber_discount(base_rev, block, 1.0, 0.0, coefficients)
    return finalize(apply_mask(base + firm - reference, mask))


def illiquidity_discount_bid_ask(
    revenue: FloatLike,
    *,
    profitable: Any = True,
    cash_to_value: FloatLike = 0.0,
    volume_to_value: FloatLike = 0.0,
    intercept: float = 0.145,
    revenue_coefficient: float = -0.0022,
    earnings_coefficient: float = -0.015,
    cash_coefficient: float = -0.016,
    volume_coefficient: float = -0.11,
) -> Any:
    r"""Illiquidity discount as the synthetic bid-ask spread of an untraded stock.

    The bid-ask spread of a traded stock is the cost of instant liquidity:
    a buyer who changes his mind and sells at once loses it. Equity in a
    private firm is like stock that never trades, so a regression of
    spreads on variables that can be measured for a private firm, with
    trading volume set to zero, gives its discount. The book's regression on
    Nasdaq stocks at the end of 2000:

    .. math::

        \text{spread} = 0.145 - 0.0022 \ln(\text{revenue}) - 0.015\,DERN
                        - 0.016 \frac{\text{cash}}{V}
                        - 0.11 \frac{\text{monthly volume}}{V}.

    Parameters
    ----------
    revenue : float, array_like or pandas object
        Annual revenue in **millions of dollars**; positive.
    profitable : bool or array_like of bool, default True
        Whether the firm has positive earnings (:math:`DERN`).
    cash_to_value : float, array_like or pandas object, default 0.0
        Cash as a fraction of firm value.
    volume_to_value : float, array_like or pandas object, default 0.0
        Monthly trading volume in dollars over firm value; zero for a
        private firm.
    intercept : float, default 0.145
        Intercept of the regression (Nasdaq stocks, end of 2000; ch. 24,
        p. 939 of the Russian ed.).
    revenue_coefficient : float, default -0.0022
        Coefficient of log revenue (same source).
    earnings_coefficient : float, default -0.015
        Coefficient of the positive-earnings dummy (same source).
    cash_coefficient : float, default -0.016
        Coefficient of cash over firm value (same source).
    volume_coefficient : float, default -0.11
        Coefficient of monthly volume over firm value (same source).

    Returns
    -------
    float, ndarray or pandas object
        Predicted spread, used as the illiquidity discount (a decimal).

    Raises
    ------
    ValueError
        If ``revenue`` is not positive and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    illiquidity_discount_revenue_adjusted : The restricted stock approach.
    investval.efficiency.roll_spread : A spread estimated from prices.

    Notes
    -----
    The sample of traded stocks is much larger than the samples of
    restricted stock, but the spread measures the cost of instant
    liquidity, and private firms are extrapolated to zero trading volume.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Estimating firm-specific illiquidity discounts"
       ("Synthetic bid-ask spread").

    Examples
    --------
    Chez Pierre (book illustration 24.10): revenue of $1.2 million,
    positive earnings, cash of 1 % of value:

    >>> from investval.private_firms import illiquidity_discount_bid_ask
    >>> round(illiquidity_discount_bid_ask(1.2, cash_to_value=0.01), 4)
    0.1294
    """
    rev, dern, cash, volume = prepare(
        revenue, profitable, cash_to_value, volume_to_value
    )
    mask = domain_check(rev <= 0.0, "revenue must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = (
            intercept
            + revenue_coefficient * np.log(rev)
            + earnings_coefficient * dern
            + cash_coefficient * cash
            + volume_coefficient * volume
        )
    return finalize(apply_mask(spread, mask))


def illiquidity_discount_put(
    volatility: FloatLike,
    maturity: FloatLike,
    riskfree_rate: FloatLike,
    *,
    dividend_yield: FloatLike = 0.0,
) -> Any:
    r"""Illiquidity discount as an at-the-money put on the stake.

    An investor who cannot sell for a while could buy protection: a put
    struck at today's value that expires when the restriction ends. Its
    price, as a fraction of the value, is a measure of what illiquidity
    costs (Chaffe 1993):

    .. math::

        D = \frac{P(S = 1, K = 1, T, \sigma, r)}{1}.

    Parameters
    ----------
    volatility : float, array_like or pandas object
        Annualised standard deviation of the value of the equity;
        non-negative.
    maturity : float, array_like or pandas object
        Years before the stake can be sold (the restriction period);
        non-negative.
    riskfree_rate : float, array_like or pandas object
        Continuously compounded risk-free rate for that period.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous yield paid by the equity.

    Returns
    -------
    float, ndarray or pandas object
        Discount as a fraction of the value of the stake.

    Raises
    ------
    ValueError
        If the volatility or the maturity is negative and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    illiquidity_discount_lookback : Longstaff's upper bound.
    investval.options.black_scholes_put : The option price.

    Notes
    -----
    The third edition's chapter estimates illiquidity discounts from
    restricted stock and bid-ask spreads only; the option-based measures
    follow the original papers and Damodaran's later work on illiquidity.
    The put ignores that the investor also loses the chance to sell at a
    higher price than today's; the lookback bound includes it.

    References
    ----------
    .. [1] D. B. H. Chaffe, "Option pricing as a proxy for discount for lack
       of marketability in private company valuations", *Business
       Valuation Review* 12(4), 1993.
    .. [2] A. Damodaran, "Marketability and value: measuring the
       illiquidity discount", working paper, Stern School of Business,
       2005.
    .. [3] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Illiquidity discounts".

    Examples
    --------
    A two-year restriction on a stake with 30 % volatility, a 3.5 % rate:

    >>> from investval.private_firms import illiquidity_discount_put
    >>> round(illiquidity_discount_put(0.30, 2.0, 0.035), 4)
    0.1307
    """
    sigma, t, r, q = prepare(volatility, maturity, riskfree_rate, dividend_yield)
    bad_sigma = sigma < 0.0
    bad_t = t < 0.0
    mask = combine_masks(
        domain_check(bad_sigma, "volatility must be non-negative"),
        domain_check(bad_t, "maturity must be non-negative"),
    )
    if mask is not None:
        # Reported once here; the option pricer then sees missing values.
        sigma = _nan_where(sigma, bad_sigma)
        t = _nan_where(t, bad_t)
    return finalize(apply_mask(black_scholes_put(1.0, 1.0, t, sigma, r, q), mask))


def illiquidity_discount_lookback(volatility: FloatLike, maturity: FloatLike) -> Any:
    r"""Upper bound on the illiquidity discount: the value of selling at the best price.

    Longstaff (1995) bounds what illiquidity can cost by what an investor
    with perfect timing loses when he cannot sell for :math:`T` years: the
    chance to sell at the highest price over the period instead of the
    price at its end. That is a lookback option; with no drift its value,
    as a fraction of today's value, is

    .. math::

        D = \left(2 + \frac{\sigma^2 T}{2}\right)
            N\!\left(\frac{\sigma\sqrt{T}}{2}\right)
            + \sigma \sqrt{\frac{T}{2\pi}}\, e^{-\sigma^2 T / 8} - 1.

    Parameters
    ----------
    volatility : float, array_like or pandas object
        Annualised standard deviation of the value of the equity;
        non-negative.
    maturity : float, array_like or pandas object
        Years before the stake can be sold; non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Upper bound on the discount as a fraction of value. It can exceed
        one for long restrictions on volatile stakes, where the bound is no
        longer informative.

    Raises
    ------
    ValueError
        If the volatility or the maturity is negative and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    illiquidity_discount_put : The at-the-money put approach.

    Notes
    -----
    The third edition's chapter does not present option-based discounts
    (see :func:`illiquidity_discount_put`). The bound always exceeds the
    at-the-money put of the same maturity at a zero rate.

    References
    ----------
    .. [1] F. A. Longstaff, "How much can marketability affect security
       values?", *Journal of Finance* 50(5), 1995.
    .. [2] A. Damodaran, "Marketability and value: measuring the
       illiquidity discount", working paper, Stern School of Business,
       2005.
    .. [3] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Illiquidity discounts".

    Examples
    --------
    >>> from investval.private_firms import illiquidity_discount_lookback
    >>> round(illiquidity_discount_lookback(0.30, 2.0), 4)
    0.386
    """
    sigma, t = prepare(volatility, maturity)
    mask = combine_masks(
        domain_check(sigma < 0.0, "volatility must be non-negative"),
        domain_check(t < 0.0, "maturity must be non-negative"),
    )
    with np.errstate(invalid="ignore"):
        variance = sigma**2 * t
        root = np.sqrt(variance)
        result = (
            (2.0 + variance / 2.0) * special.ndtr(root / 2.0)
            + root / np.sqrt(2.0 * np.pi) * np.exp(-variance / 8.0)
            - 1.0
        )
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Valuation by motive
# ---------------------------------------------------------------------------


def private_firm_valuation_inputs(motive: str) -> pd.Series:
    """How the motive for valuing a private firm shapes the inputs (book table 24.2).

    A private firm sold to an undiversified individual is worth less than
    the same firm sold to a public firm or to the stock market, because the
    individual bears all its risk, may borrow at a higher rate, pays a
    different tax rate, may not keep the firm going forever and cannot sell
    his stake quickly. Owners selling a private firm therefore gain by
    looking for public buyers, whose synergies may also raise the price.

    Parameters
    ----------
    motive : {"private_sale", "public_sale", "ipo"}
        Sale to a private (undiversified) buyer, sale to a public firm, or
        an initial public offering (the last two share the book's column).

    Returns
    -------
    pandas.Series
        The book's recommendation for ``cost_of_equity``, ``cost_of_debt``,
        ``tax_rate``, ``life`` and ``illiquidity_discount``, named after the
        motive.

    Raises
    ------
    ValueError
        If ``motive`` is not one of the allowed strings.

    See Also
    --------
    private_firm_cost_of_capital : Its ``correlation`` reflects the buyer.
    private_firm_finite_life : The private-sale valuation.
    private_firm_going_concern : The IPO valuation.

    Notes
    -----
    Venture capitalists and private equity investors sit between the two
    columns: more diversified than an owner, less than the market. The book
    replaces the correlation of the firm with that of their portfolio
    (:func:`total_beta`, :func:`private_firm_staged`).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Valuation motive and value", table 24.2.

    Examples
    --------
    >>> from investval.private_firms import private_firm_valuation_inputs
    >>> private_firm_valuation_inputs("ipo")["illiquidity_discount"]
    'No illiquidity discount'
    """
    check_option(motive, "motive", _MOTIVES)
    column = "private_sale" if motive == "private_sale" else "public_sale"
    return pd.Series(_VALUATION_INPUTS[column], name=motive, dtype=object)


@dataclass(frozen=True, repr=False)
class PrivateFirmResult(DCFResult):
    """Outcome of a private firm valuation from free cash flows to the firm.

    Attributes
    ----------
    value : float
        Value of the operating assets: present value of the forecast free
        cash flows to the firm and of the terminal value.
    pv_cash_flows : float
        Present value of the forecast free cash flows to the firm.
    terminal_value : float
        Value at the end of the forecast, undiscounted: the liquidation
        proceeds (:func:`private_firm_finite_life`) or the stable-growth
        value (:func:`private_firm_going_concern`).
    pv_terminal_value : float
        ``terminal_value`` discounted to today.
    projection : pandas.DataFrame
        One row per forecast year: ``growth``, ``ebit``, ``after_tax_ebit``,
        ``reinvestment_rate``, ``reinvestment``, ``fcff``, then
        ``cash_flow``, ``discount_rate`` (the cost of capital),
        ``discount_factor`` and ``present_value``.
    cash : float
        Cash and marketable securities added to the value.
    debt : float
        Debt subtracted, including the debt value of operating leases.
    equity_value : float
        ``value + cash - debt``.
    options_value : float
        Value of the options on the equity (to managers and venture
        capitalists), subtracted before the value per share.
    illiquidity_discount : float
        Discount applied to the common equity.
    common_equity_value : float
        ``(equity_value - options_value) * (1 - illiquidity_discount)``.
    value_per_share : float
        ``common_equity_value`` over the shares outstanding; ``nan`` when
        the number of shares is not given.
    """

    cash: float
    debt: float
    equity_value: float
    options_value: float
    illiquidity_discount: float
    common_equity_value: float
    value_per_share: float


@dataclass(frozen=True, repr=False)
class GoingConcernResult(PrivateFirmResult):
    """Outcome of :func:`private_firm_going_concern`.

    Attributes
    ----------
    value, pv_cash_flows, terminal_value, pv_terminal_value : float
        Value of the operating assets and its components, as in
        :class:`PrivateFirmResult`; ``terminal_value`` is
        :math:`FCFF_{n+1} / (k_{c,st} - g_n)`.
    projection : pandas.DataFrame
        One row per year of high growth and transition, as in
        :class:`PrivateFirmResult`.
    cash, debt, equity_value, options_value : float
        From the operating assets to the equity, as in
        :class:`PrivateFirmResult`.
    illiquidity_discount, common_equity_value, value_per_share : float
        Discount, common equity and value per share, as in
        :class:`PrivateFirmResult`.
    stable_growth : float
        Growth rate after the forecast.
    stable_reinvestment_rate : float
        Reinvestment rate in stable growth.
    stable_cost_of_capital : float
        Cost of capital in stable growth.
    terminal_fcff : float
        Free cash flow to the firm of the first stable year,
        :math:`FCFF_{n+1}`.
    """

    stable_growth: float
    stable_reinvestment_rate: float
    stable_cost_of_capital: float
    terminal_fcff: float


def private_firm_finite_life(
    base_ebit: float,
    tax_rate: float,
    growth: float,
    n_years: int,
    cost_of_capital: float,
    *,
    reinvestment_rate: float = 0.0,
    liquidation_value: float = 0.0,
    cash: float = 0.0,
    debt: float = 0.0,
    options_value: float = 0.0,
    shares_outstanding: float | None = None,
    illiquidity_discount: float = 0.0,
) -> PrivateFirmResult:
    r"""Value of a private business that closes after a fixed number of years.

    A public firm is usually valued as a going concern. Many private
    businesses are not: they depend on an owner who will retire, or on a
    lease that will run out. The book then forecasts cash flows only to that
    date and closes with the liquidation value of the assets:

    .. math::

        V = \sum_{t=1}^{n} \frac{EBIT_0 (1 + g)^t (1 - t_c)(1 - RR)}
                               {(1 + k_c)^t}
            + \frac{LV_n}{(1 + k_c)^n}.

    For a private sale the cost of capital should rest on a total beta
    (:func:`private_firm_cost_of_capital`) and the equity value bears an
    illiquidity discount.

    Parameters
    ----------
    base_ebit : float
        Operating income of the current year, after the adjustments of
        :func:`adjust_private_firm_earnings`.
    tax_rate : float
        Tax rate of the buyer.
    growth : float
        Annual growth rate of operating income until closure.
    n_years : int
        Years until the business closes; at least 1.
    cost_of_capital : float
        Cost of capital for the buyer.
    reinvestment_rate : float, default 0.0
        Share of after-tax operating income reinvested; the book uses zero
        for a business with a finite life and no real growth.
    liquidation_value : float, default 0.0
        Proceeds from liquidating the assets at the end of year ``n_years``.
    cash : float, default 0.0
        Cash and marketable securities, added to get the equity value.
    debt : float, default 0.0
        Debt, including the debt value of operating leases, subtracted.
    options_value : float, default 0.0
        Value of options on the equity, subtracted from the common equity.
    shares_outstanding : float, optional
        Number of shares, for the value per share.
    illiquidity_discount : float, default 0.0
        Discount applied to the common equity, between 0 and 1, for example
        from :func:`illiquidity_discount_revenue_adjusted`.

    Returns
    -------
    PrivateFirmResult
        Value of the operating assets, its components, the equity value
        before and after the illiquidity discount and the projection.

    Raises
    ------
    TypeError
        If ``n_years`` is not an integer or another input is not a scalar.
    ValueError
        If ``n_years`` is below 1, or, under the default ``invalid``
        option, the tax rate or the illiquidity discount is outside [0, 1],
        the cost of capital is not above -1, the liquidation value is
        infinite or the number of shares is not positive.

    See Also
    --------
    private_firm_going_concern : The infinite-life valuation for an IPO.
    investval.dcf.liquidation_value_book : Estimate the liquidation value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Growth" ("Sustainability of growth"), illustrations 24.9 and
       24.11.

    Examples
    --------
    Chez Pierre valued for a private sale (book illustration 24.11), $
    thousands: operating income of 319.62 at 40 % tax, growing 2 % a year
    until the lease ends in 12 years, no reinvestment, a 15.27 % cost of
    capital, liquidation for 500 and lease debt of 928.23:

    >>> from investval.private_firms import private_firm_finite_life
    >>> res = private_firm_finite_life(
    ...     319.62,
    ...     0.40,
    ...     0.02,
    ...     12,
    ...     0.1527,
    ...     liquidation_value=500.0,
    ...     debt=928.23,
    ...     illiquidity_discount=0.2875,
    ... )
    >>> round(res.pv_cash_flows, 1), round(res.pv_terminal_value, 1)
    (1134.3, 90.9)
    >>> round(res.equity_value, 1), round(res.common_equity_value, 1)
    (297.0, 211.6)

    The book's $296,709 uses the unrounded cost of capital and operating
    income; it stops before the illiquidity discount of illustration 24.10.
    """
    n = _count(n_years, "n_years", minimum=1)
    ebit0 = _scalar(base_ebit, "base_ebit")
    t = _checked_tax_rate(tax_rate)
    g = _scalar(growth, "growth")
    kc = _checked_cost_of_capital(cost_of_capital, "cost_of_capital")
    rr = _scalar(reinvestment_rate, "reinvestment_rate")
    liquidation = _scalar(liquidation_value, "liquidation_value")
    if domain_check(np.isinf(liquidation), "liquidation_value must be finite"):
        liquidation = float("nan")
    base = _fcff_projection(
        ebit0, t, np.full(n, g), np.full(n, rr), np.full(n, kc), liquidation
    )
    return PrivateFirmResult(
        value=base.value,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=base.terminal_value,
        pv_terminal_value=base.pv_terminal_value,
        projection=base.projection,
        **_equity_claims(
            base.value,
            cash,
            debt,
            options_value,
            shares_outstanding,
            illiquidity_discount,
        ),
    )


def private_firm_going_concern(
    base_ebit: float,
    tax_rate: float,
    high_growth: float,
    n_years: int,
    n_transition_years: int,
    cost_of_capital: float,
    stable_growth: float,
    *,
    reinvestment_rate: float,
    stable_reinvestment_rate: float | None = None,
    stable_roc: float | None = None,
    stable_cost_of_capital: float | None = None,
    cash: float = 0.0,
    debt: float = 0.0,
    options_value: float = 0.0,
    shares_outstanding: float | None = None,
    illiquidity_discount: float = 0.0,
) -> GoingConcernResult:
    r"""Value of a private firm as a going concern, as for an IPO.

    A private firm that goes public, or is bought by a public firm, is
    valued like a public one: a market beta, a synthetic rating, the
    corporate tax rate, an infinite life and no illiquidity discount (book
    table 24.2). The book's InfoSoft valuation has three stages: high growth
    with a constant reinvestment rate and cost of capital; a transition in
    which growth, the reinvestment rate and the cost of capital move in
    equal steps to their stable values; stable growth forever, with
    :math:`TV_n = EBIT_n (1 - t)(1 + g_n)(1 - RR_{st}) / (k_{c,st} - g_n)`.
    Cash is added, debt and the value of options subtracted, and the rest
    divided by the shares outstanding.

    Parameters
    ----------
    base_ebit : float
        Operating income of the current year.
    tax_rate : float
        Marginal tax rate.
    high_growth : float
        Growth rate of operating income in the high-growth period, for
        example reinvestment rate times return on capital
        (:func:`investval.growth.fundamental_growth_ebit`).
    n_years : int
        Length of the high-growth period.
    n_transition_years : int
        Length of the transition (0 for a two-stage model).
    cost_of_capital : float
        Cost of capital in the high-growth period.
    stable_growth : float
        Growth rate reached at the end of the transition.
    reinvestment_rate : float
        Reinvestment rate in the high-growth period.
    stable_reinvestment_rate : float, optional
        Reinvestment rate in stable growth. Give this or ``stable_roc``.
    stable_roc : float, optional
        Return on capital in stable growth; the reinvestment rate is then
        :math:`g_n / ROC`.
    stable_cost_of_capital : float, optional
        Cost of capital in stable growth; defaults to ``cost_of_capital``.
    cash : float, default 0.0
        Cash and marketable securities.
    debt : float, default 0.0
        Debt subtracted to get the equity value.
    options_value : float, default 0.0
        Value of the options granted to managers and venture capitalists.
    shares_outstanding : float, optional
        Number of shares, for the value per share.
    illiquidity_discount : float, default 0.0
        Discount applied to the common equity; zero for an IPO.

    Returns
    -------
    GoingConcernResult
        Value of the operating assets, its components, the equity value,
        the value per share, the stable-growth inputs and the projection.

    Raises
    ------
    TypeError
        If a length is not an integer or another input is not a scalar.
    ValueError
        If not exactly one of ``stable_reinvestment_rate`` and
        ``stable_roc`` is given, a length is negative, or, under the default
        ``invalid`` option, the tax rate is outside [0, 1], the cost of
        capital is not above -1, the stable cost of capital does not exceed
        the stable growth rate or the stable return on capital is not
        positive.

    See Also
    --------
    private_firm_finite_life : The finite-life valuation for a private
        sale.
    private_firm_cost_of_capital : The costs of capital.
    voting_share_values : Split the equity into voting and non-voting
        shares.

    Notes
    -----
    The free cash flow to the firm is after-tax operating income times one
    minus the reinvestment rate. The changing cost of capital is compounded
    year by year.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Valuation motive and value", illustration 24.12; ch. 15 for
       the free cash flow to the firm model.

    Examples
    --------
    InfoSoft valued for an IPO (book illustration 24.12), $ thousands:
    operating income of 1,500 at 40 %, 18 % growth with 90 % reinvested at an
    11.5 % cost of capital for five years, a five-year transition to 3 %
    growth, a 12 % return on capital and an 8.85 % cost of capital, cash of
    500, options worth 1,161 and one million shares:

    >>> from investval.private_firms import private_firm_going_concern
    >>> res = private_firm_going_concern(
    ...     1500.0,
    ...     0.40,
    ...     0.18,
    ...     5,
    ...     5,
    ...     0.115,
    ...     0.03,
    ...     reinvestment_rate=0.90,
    ...     stable_roc=0.12,
    ...     stable_cost_of_capital=0.0885,
    ...     cash=500.0,
    ...     options_value=1161.0,
    ...     shares_outstanding=1000.0,
    ... )
    >>> round(res.pv_cash_flows), round(res.terminal_value), round(res.equity_value)
    (3487, 41675, 19066)
    >>> round(res.value_per_share, 2)
    17.9
    """
    n1 = _count(n_years, "n_years")
    n2 = _count(n_transition_years, "n_transition_years")
    ebit0 = _scalar(base_ebit, "base_ebit")
    t = _checked_tax_rate(tax_rate)
    g = _scalar(high_growth, "high_growth")
    kc = _checked_cost_of_capital(cost_of_capital, "cost_of_capital")
    gn = _scalar(stable_growth, "stable_growth")
    rr = _scalar(reinvestment_rate, "reinvestment_rate")
    kc_st = (
        kc
        if stable_cost_of_capital is None
        else _scalar(stable_cost_of_capital, "stable_cost_of_capital")
    )
    if (stable_reinvestment_rate is None) == (stable_roc is None):
        raise ValueError("give exactly one of stable_reinvestment_rate and stable_roc")
    if stable_reinvestment_rate is not None:
        rr_st = _scalar(stable_reinvestment_rate, "stable_reinvestment_rate")
    else:
        roc = _scalar(stable_roc, "stable_roc")
        roc_mask = domain_check(roc <= 0.0, "stable_roc must be positive")
        rr_st = float("nan") if roc_mask is not None else gn / roc
    base, terminal_fcff = _fcff_three_stage(
        ebit0, t, g, n1, n2, kc, gn, rr, rr_st, kc_st
    )
    return GoingConcernResult(
        value=base.value,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=base.terminal_value,
        pv_terminal_value=base.pv_terminal_value,
        projection=base.projection,
        **_equity_claims(
            base.value,
            cash,
            debt,
            options_value,
            shares_outstanding,
            illiquidity_discount,
        ),
        stable_growth=gn,
        stable_reinvestment_rate=rr_st,
        stable_cost_of_capital=kc_st,
        terminal_fcff=terminal_fcff,
    )


# ---------------------------------------------------------------------------
# Control and voting rights
# ---------------------------------------------------------------------------


def stake_value(
    share: FloatLike,
    status_quo_value: FloatLike,
    optimal_value: FloatLike,
    *,
    controlling: bool | None = None,
) -> Any:
    r"""Value of a stake in a private firm, with or without control.

    A controlling stake lets its owner run the firm optimally, so it is
    worth its share of the optimal value; a minority stake is worth its
    share of the value under the existing management:

    .. math::

        V_{stake} = s \times
        \begin{cases}
            V_{optimal} & \text{controlling stake,} \\
            V_{status\ quo} & \text{minority stake.}
        \end{cases}

    The value of control is largest for badly managed firms and close to
    zero for well-managed ones.

    Parameters
    ----------
    share : float, array_like or pandas object
        Fraction of the equity in the stake, between 0 and 1.
    status_quo_value : float, array_like or pandas object
        Value of the equity with the existing management.
    optimal_value : float, array_like or pandas object
        Value of the equity run optimally.
    controlling : bool, optional
        Whether the stake carries control. By default a stake carries
        control when it is a majority (more than half of the shares), as
        the book's 51 % versus 49 %.

    Returns
    -------
    float, ndarray or pandas object
        Value of the stake.

    Raises
    ------
    ValueError
        If ``share`` is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    control_premium : The premium per share of a controlling stake.
    voting_share_values : Voting and non-voting shares.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Control issues" (ch. 25 discusses the value of control in
       detail).

    Examples
    --------
    A firm worth $100 million as run and $150 million run optimally (book,
    ch. 24):

    >>> from investval.private_firms import stake_value
    >>> round(stake_value(0.51, 100.0, 150.0), 2)
    76.5
    >>> round(stake_value(0.49, 100.0, 150.0), 2)
    49.0
    """
    s, status_quo, optimal = prepare(share, status_quo_value, optimal_value)
    mask = domain_check(_between(s, 0.0, 1.0), "share must be between 0 and 1")
    control = (s > 0.5) if controlling is None else float(bool(controlling))
    result = s * status_quo + control * s * (optimal - status_quo)
    return finalize(apply_mask(result, mask))


def control_premium(status_quo_value: FloatLike, optimal_value: FloatLike) -> Any:
    r"""Premium per share of a controlling stake over a minority stake.

    With the value of control measured as the gap between the optimal and
    the status quo value, a share in a controlling block is worth the
    optimal value per share and a minority share the status quo value per
    share:

    .. math::

        \text{premium} = \frac{V_{optimal} - V_{status\ quo}}{V_{status\ quo}}.

    Parameters
    ----------
    status_quo_value : float, array_like or pandas object
        Value of the equity with the existing management; positive.
    optimal_value : float, array_like or pandas object
        Value of the equity run optimally.

    Returns
    -------
    float, ndarray or pandas object
        Premium as a fraction of the minority value per share.

    Raises
    ------
    ValueError
        If ``status_quo_value`` is not positive and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    stake_value : The values of the two stakes.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Control issues".

    Examples
    --------
    $100 million as run, $150 million run optimally (book, ch. 24):

    >>> from investval.private_firms import control_premium
    >>> control_premium(100.0, 150.0)
    0.5
    """
    status_quo, optimal = prepare(status_quo_value, optimal_value)
    mask = domain_check(status_quo <= 0.0, "status_quo_value must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = optimal / status_quo - 1.0
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Venture capital and private equity
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class StagedValueResult(DCFResult):
    """Outcome of :func:`private_firm_staged`.

    Attributes
    ----------
    value : float
        Value of the equity: present value of the forecast cash flows and of
        the terminal value.
    pv_cash_flows : float
        Present value of the forecast cash flows.
    terminal_value : float
        Value at the end of the forecast, at the cost of equity of the
        terminal period.
    pv_terminal_value : float
        ``terminal_value`` discounted with the cumulative stage-by-stage
        cost of equity.
    projection : pandas.DataFrame
        One row per forecast year: ``beta`` (market), ``correlation``,
        ``total_beta``, then ``cash_flow``, ``discount_rate`` (the cost of
        equity), ``discount_factor`` and ``present_value``.
    stable_growth : float
        Growth rate after the forecast.
    terminal_beta : float
        Beta of the terminal period: the last market beta over
        ``terminal_correlation``.
    terminal_cost_of_equity : float
        Cost of equity of the terminal period.
    terminal_cash_flow : float
        Cash flow of the first year after the forecast.
    """

    stable_growth: float
    terminal_beta: float
    terminal_cost_of_equity: float
    terminal_cash_flow: float


def private_firm_staged(
    cash_flows: Any,
    beta: Any,
    correlations: Any,
    riskfree_rate: float,
    equity_risk_premium: float,
    *,
    stable_growth: float,
    terminal_cash_flow: float | None = None,
    terminal_correlation: float = 1.0,
) -> StagedValueResult:
    r"""Value of a private firm whose investors diversify stage by stage.

    A young firm is first owned by one undiversified owner, then financed by
    venture capitalists who hold a few dozen similar firms, and finally sold
    to diversified investors in an IPO or to a public firm. Each stage has
    its own beta, the market beta over the correlation of the marginal
    investor's portfolio with the market (:func:`total_beta`), and so its
    own cost of equity, :math:`k_t = r_f + (\beta_t / \rho_t)\,ERP`. The
    cash flows are discounted with the compounded stage-by-stage costs,
    and the terminal value uses the cost of equity after the exit:

    .. math::

        V = \sum_{t=1}^{n} \frac{CF_t}{\prod_{s=1}^{t} (1 + k_s)}
            + \frac{CF_{n+1} / (k_{n+1} - g)}{\prod_{s=1}^{n} (1 + k_s)}.

    Parameters
    ----------
    cash_flows : array_like or pandas.Series of shape (n,)
        Expected cash flows to equity of years 1 to n (a Series keeps its
        index in the projection).
    beta : float or array_like of shape (n,)
        Market beta of the firm, constant or one per year.
    correlations : float or array_like of shape (n,)
        Correlation of the marginal investor with the market in each year,
        in (0, 1]: of the firm for an undiversified owner, of the investor's
        portfolio for a venture capitalist. Per-year Series among
        ``cash_flows``, ``beta`` and ``correlations`` are aligned on their
        labels as in pandas arithmetic (never paired by position) and label
        the projection; Series with different labels raise ``ValueError``.
    riskfree_rate : float
        Risk-free rate.
    equity_risk_premium : float
        Equity risk premium.
    stable_growth : float
        Growth rate after the forecast.
    terminal_cash_flow : float, optional
        Cash flow of year n + 1; defaults to the last cash flow grown at
        ``stable_growth``.
    terminal_correlation : float, default 1.0
        Correlation after the forecast; 1 after an IPO or a sale to a
        public firm.

    Returns
    -------
    StagedValueResult
        Value of the equity, its components and the projection with the
        betas and costs of equity of each year.

    Raises
    ------
    ValueError
        If ``beta`` or ``correlations`` does not have one value per year,
        per-year Series have different labels, ``cash_flows`` is empty, or,
        under the default ``invalid`` option, a correlation is outside
        (0, 1] or the terminal cost of equity does not exceed
        ``stable_growth``.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    total_beta : The beta of each stage.
    private_equity_ownership : The stake to ask for an investment.

    Notes
    -----
    Using the owner's cost of equity throughout understates the value, and
    using the market's overstates it: the book's example is worth $1,502,
    against $1,221 with the owner's 24 % and $2,165 with the market's 9 % in
    every forecast year (the terminal value at 9 % in both cases).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Valuing venture capital and private equity stakes".

    Examples
    --------
    The book's example: two years with the owner (correlation 0.25), three
    with a specialised venture capitalist (0.5), then an IPO; market beta 1,
    a 4 % risk-free rate, a 5 % premium and 2 % growth after year 5:

    >>> from investval.private_firms import private_firm_staged
    >>> res = private_firm_staged(
    ...     [100.0, 125.0, 150.0, 165.0, 170.0],
    ...     1.0,
    ...     [0.25, 0.25, 0.5, 0.5, 0.5],
    ...     0.04,
    ...     0.05,
    ...     stable_growth=0.02,
    ...     terminal_cash_flow=175.0,
    ... )
    >>> res.projection["discount_rate"].round(2).tolist()
    [0.24, 0.24, 0.14, 0.14, 0.14]
    >>> round(res.terminal_value), round(res.value)
    (2500, 1502)
    """
    years, index = _align_years(
        cash_flows=cash_flows, beta=beta, correlations=correlations
    )
    flows, _ = as_1d(years["cash_flows"], "cash_flows")
    n = flows.size
    if n == 0:
        raise ValueError("cash_flows must contain at least one year")
    betas = _per_year(years["beta"], n, "beta")
    rhos = _per_year(years["correlations"], n, "correlations")
    rf = _scalar(riskfree_rate, "riskfree_rate")
    erp = _scalar(equity_risk_premium, "equity_risk_premium")
    gn = _scalar(stable_growth, "stable_growth")
    rho_n = _scalar(terminal_correlation, "terminal_correlation")
    bad = _bad_correlation(rhos)
    bad_terminal = bool(_bad_correlation(rho_n))
    mask = combine_masks(
        domain_check(bad, "correlations must be in (0, 1]"),
        domain_check(bad_terminal, "terminal_correlation must be in (0, 1]"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        total = betas / np.where(bad, np.nan, rhos)
    rates = rf + total * erp
    nan = float("nan")
    beta_n = nan if bad_terminal else float(betas[-1]) / rho_n
    k_n = rf + beta_n * erp
    cf_n = (
        float(flows[-1]) * (1.0 + gn)
        if terminal_cash_flow is None
        else _scalar(terminal_cash_flow, "terminal_cash_flow")
    )
    tv_mask = domain_check(
        k_n <= gn, "terminal cost of equity must be greater than stable_growth"
    )
    terminal = nan if (tv_mask is not None or mask is not None) else cf_n / (k_n - gn)
    finite = bool(np.isfinite(terminal))
    series = flows if index is None else pd.Series(flows, index=index)
    result = discount_cash_flows(
        series,
        rates,
        terminal_value=terminal if finite else 0.0,
        columns={"beta": betas, "correlation": rhos, "total_beta": total},
    )
    return StagedValueResult(
        value=result.value if finite else nan,
        pv_cash_flows=result.pv_cash_flows,
        terminal_value=terminal,
        pv_terminal_value=result.pv_terminal_value if finite else nan,
        projection=result.projection,
        stable_growth=gn,
        terminal_beta=beta_n,
        terminal_cost_of_equity=k_n,
        terminal_cash_flow=cf_n,
    )


@dataclass(frozen=True, repr=False)
class PrivateEquityOwnershipResult(Result):
    """Outcome of :func:`private_equity_ownership`.

    Attributes
    ----------
    minimum_ownership : float, ndarray or pandas object
        Investment over the post-cash value: the least the investor should
        accept.
    maximum_ownership : float, ndarray or pandas object
        Investment over the pre-cash value plus the investment: the most
        the investor can ask for.
    """

    minimum_ownership: Any
    maximum_ownership: Any


def private_equity_ownership(
    investment: FloatLike, pre_cash_value: FloatLike, post_cash_value: FloatLike
) -> PrivateEquityOwnershipResult:
    r"""Share of a private firm to ask for a private equity investment.

    Value the firm twice: without the new money (the *pre-cash* value) and
    with it, the present value of the equity cash flows the money makes
    possible plus the cash itself (the *post-cash* value). The investor
    should ask for at least his share of the post-cash value and can, with a
    strong bargaining position (as the only investor interested), ask for a
    share of the pre-cash value plus his money:

    .. math::

        \frac{I}{V_{post}} \le \text{ownership} \le \frac{I}{V_{pre} + I}.

    Parameters
    ----------
    investment : float, array_like or pandas object
        Money invested; positive.
    pre_cash_value : float, array_like or pandas object
        Value of the equity without the investment.
    post_cash_value : float, array_like or pandas object
        Value of the equity with the investment, including the cash
        invested; positive.

    Returns
    -------
    PrivateEquityOwnershipResult
        The minimum and maximum ownership shares.

    Raises
    ------
    ValueError
        If the investment or the post-cash value is not positive, or the
        pre-cash value plus the investment is not positive, and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    private_firm_staged : Discount rates for venture capital stakes.

    Notes
    -----
    The two values differ because a firm short of capital invests and grows
    less (which costs value when it earns more than its cost of capital) and
    because surplus cash raised adds to value. Money that the existing
    owners take out of the firm should not be counted. For the value per
    share in an IPO, use the post-cash value, since the shareholders hold
    their shares after the cash comes in.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Valuing venture capital and private equity stakes",
       illustration 24.14 and box "Pre-cash and post-cash valuations".

    Examples
    --------
    $10 million into a firm worth $30 million without it and $50 million
    plus the cash with it (book illustration 24.14):

    >>> from investval.private_firms import private_equity_ownership
    >>> res = private_equity_ownership(10.0, 30.0, 60.0)
    >>> round(res.minimum_ownership, 4), round(res.maximum_ownership, 4)
    (0.1667, 0.25)
    """
    i, pre, post = prepare(investment, pre_cash_value, post_cash_value)
    mask = combine_masks(
        domain_check(i <= 0.0, "investment must be positive"),
        domain_check(post <= 0.0, "post_cash_value must be positive"),
        domain_check(pre + i <= 0.0, "pre_cash_value + investment must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        minimum = i / post
        maximum = i / (pre + i)
    return PrivateEquityOwnershipResult(
        minimum_ownership=finalize(apply_mask(minimum, mask)),
        maximum_ownership=finalize(apply_mask(maximum, mask)),
    )


# ---------------------------------------------------------------------------
# Relative valuation
# ---------------------------------------------------------------------------


def private_firm_multiple(
    multiple: FloatLike,
    *,
    illiquidity_discount: FloatLike = 0.0,
    probability_of_distress: FloatLike = 0.0,
    distress_sale_ratio: FloatLike = 0.0,
    discount_rate: FloatLike | None = None,
    private_discount_rate: FloatLike | None = None,
    stable_growth: FloatLike | None = None,
) -> Any:
    r"""A multiple of public firms adjusted for a private firm.

    Multiples of public firms overstate what a private firm is worth: public
    firms are survivors, held by diversified investors, and liquid. The book
    asks for three adjustments, applied here as factors:

    * survival: weight the multiple with the proceeds of a distress sale,
      :math:`(1 - p) + p \times \text{distress sale ratio}`, as
      :func:`investval.dcf.distress_adjusted_value` weights a value;
    * diversification: an undiversified buyer's higher discount rate (from
      a total beta) lowers a stable-growth multiple in proportion to
      :math:`(r - g) / (r_{private} - g)`;
    * illiquidity: multiply by :math:`1 - D`, with a discount from this
      module.

    Parameters
    ----------
    multiple : float, array_like or pandas object
        Multiple of comparable public firms (PE, EV/EBITDA, ...).
    illiquidity_discount : float, array_like or pandas object, default 0.0
        Illiquidity discount, between 0 and 1.
    probability_of_distress : float, array_like or pandas object, default 0.0
        Probability that the private firm fails, between 0 and 1.
    distress_sale_ratio : float, array_like or pandas object, default 0.0
        Proceeds of a distress sale as a fraction of the going-concern
        value; non-negative.
    discount_rate : float, array_like or pandas object, optional
        Discount rate of the public comparables (cost of equity for equity
        multiples, cost of capital for firm multiples).
    private_discount_rate : float, array_like or pandas object, optional
        The same rate for the private buyer, for example with a total beta.
        Give both rates or neither.
    stable_growth : float, array_like or pandas object, optional
        Stable growth rate behind the multiple; required with the discount
        rates, below both of them.

    Returns
    -------
    float, ndarray or pandas object
        Adjusted multiple.

    Raises
    ------
    ValueError
        If only one of the discount rates is given or they come without
        ``stable_growth``, or, under the default ``invalid`` option, a
        discount or probability is out of range or a discount rate does not
        exceed the growth rate.

    See Also
    --------
    adjust_transaction_multiple : Multiples of private transactions.
    illiquidity_discount_revenue_adjusted : An illiquidity discount.
    total_beta : The private buyer's beta.

    Notes
    -----
    The chapter states the three adjustments without formulas. The survival
    factor applies the distress adjustment of chapters 12 and 22 to the
    multiple, and the diversification factor is the ratio of two
    stable-growth multiples, :math:`\text{payout}(1 + g)/(r - g)`, that
    differ only in the discount rate (ch. 18). The approach suits private
    firms that aim to go public or be bought by a public firm: it values
    what they want to become.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Relative valuation of private firms" ("Public firm
       multiples").

    Examples
    --------
    A PE ratio of 12 for public restaurants, applied to Chez Pierre with the
    28.75 % illiquidity discount of book illustration 24.10:

    >>> from investval.private_firms import private_firm_multiple
    >>> round(private_firm_multiple(12.0, illiquidity_discount=0.2875), 2)
    8.55

    and with a 17.65 % cost of equity for the owner instead of the market's
    9 %, at 2 % stable growth:

    >>> round(
    ...     private_firm_multiple(
    ...         12.0,
    ...         illiquidity_discount=0.2875,
    ...         discount_rate=0.09,
    ...         private_discount_rate=0.1765,
    ...         stable_growth=0.02,
    ...     ),
    ...     2,
    ... )
    3.82
    """
    if (discount_rate is None) != (private_discount_rate is None):
        raise ValueError(
            "give both discount_rate and private_discount_rate, or neither"
        )
    if discount_rate is not None and stable_growth is None:
        raise ValueError("stable_growth is required with the discount rates")
    m, d, p, ratio, r, r_private, g = prepare(
        multiple,
        illiquidity_discount,
        probability_of_distress,
        distress_sale_ratio,
        discount_rate,
        private_discount_rate,
        stable_growth,
    )
    checks = [
        domain_check(
            _between(d, 0.0, 1.0), "illiquidity_discount must be between 0 and 1"
        ),
        domain_check(ratio < 0.0, "distress_sale_ratio must be non-negative"),
    ]
    adjusted = distress_adjusted_value(m, m * ratio, p) * (1.0 - d)
    if r is not None:
        checks.append(
            domain_check(r <= g, "discount_rate must be greater than stable_growth")
        )
        checks.append(
            domain_check(
                r_private <= g,
                "private_discount_rate must be greater than stable_growth",
            )
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            adjusted = adjusted * (r - g) / (r_private - g)
    return finalize(apply_mask(adjusted, combine_masks(*checks)))


def adjust_transaction_multiple(multiple: FloatLike, market_change: FloatLike) -> Any:
    r"""Bring the multiple of an older private transaction to today's market.

    Private transactions are rare and spread over time, unlike the prices of
    public firms, which all date from the same day. A multiple paid before a
    large market move should be scaled by the change in the market since
    the transaction:

    .. math::

        M_{today} = M_{transaction} (1 + \Delta_{market}).

    Parameters
    ----------
    multiple : float, array_like or pandas object
        Multiple paid in the transaction.
    market_change : float, array_like or pandas object
        Change in a comparable market index (for example a small-cap index)
        from the transaction date to the valuation date, as a decimal;
        greater than -1.

    Returns
    -------
    float, ndarray or pandas object
        Multiple at today's market level.

    Raises
    ------
    ValueError
        If ``market_change`` is not greater than -1 and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    private_firm_multiple : Adjust multiples of public firms instead.

    Notes
    -----
    The book's other rules for transaction multiples: scale by variables
    that are hard to manipulate (revenue rather than earnings), value the
    firm rather than the equity, start from a broad sample and screen out
    deals that were not at arm's length, and control for differences in
    growth, cash flows and risk.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 24, "Relative valuation of private firms" ("Private transaction
       multiples").

    Examples
    --------
    A deal struck at ten times earnings in mid-2008, before small-cap
    stocks fell about 40 % (book, ch. 24):

    >>> from investval.private_firms import adjust_transaction_multiple
    >>> round(adjust_transaction_multiple(10.0, -0.40), 2)
    6.0
    """
    m, change = prepare(multiple, market_change)
    mask = domain_check(change <= -1.0, "market_change must be greater than -1")
    return finalize(apply_mask(m * (1.0 + change), mask))
