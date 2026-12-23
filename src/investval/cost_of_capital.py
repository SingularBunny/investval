"""Cost of equity, cost of debt and cost of capital (book chapter 8).

The discount rate of a valuation is the cost of the financing behind the
cash flows: the cost of equity for cash flows to equity, the weighted
average cost of capital (WACC) for cash flows to the whole firm.

Core building blocks:

* :func:`capm_cost_of_equity` - expected return from the capital asset
  pricing model;
* :func:`lever_beta` and :func:`unlever_beta` - the relationship between
  the beta of a firm's equity, the beta of its business and its financial
  leverage (Hamada);
* :func:`synthetic_rating` and :func:`synthetic_default_spread` - a bond
  rating and a default spread estimated from the interest coverage ratio;
* :func:`wacc` - the weighted average cost of capital.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._typing import FloatLike
from ._validation import apply_mask, domain_check, finalize, prepare

__all__ = [
    "after_tax_cost_of_debt",
    "capm_cost_of_equity",
    "debt_to_capital_ratio",
    "debt_to_equity_ratio",
    "interest_coverage_ratio",
    "lever_beta",
    "synthetic_default_spread",
    "synthetic_rating",
    "unlever_beta",
    "wacc",
]


def capm_cost_of_equity(
    riskfree_rate: FloatLike, beta: FloatLike, equity_risk_premium: FloatLike
) -> Any:
    r"""Cost of equity from the capital asset pricing model.

    Parameters
    ----------
    riskfree_rate : float, array_like or pandas object
        Risk-free rate in the currency of the cash flows, as a decimal.
    beta : float, array_like or pandas object
        Levered (equity) beta.
    equity_risk_premium : float, array_like or pandas object
        Expected return of the market portfolio over the risk-free rate.

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_e = r_f + \beta \times ERP`.

    See Also
    --------
    lever_beta : Beta of equity for a given financial leverage.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 4 (the CAPM) and ch. 8 ("Cost of equity").

    Examples
    --------
    Consolidated Edison (book, illustration 13.1): a beta of 0.80, a
    risk-free rate of 3.5 % and an equity risk premium of 5 %:

    >>> from investval.cost_of_capital import capm_cost_of_equity
    >>> capm_cost_of_equity(0.035, beta=0.80, equity_risk_premium=0.05)
    0.075

    A Series of betas gives a Series of costs of equity:

    >>> import pandas as pd
    >>> betas = pd.Series({"KO": 0.6, "PEP": 0.55})
    >>> capm_cost_of_equity(0.035, betas, 0.05)
    KO     0.0650
    PEP    0.0625
    dtype: float64
    """
    rf, b, erp = prepare(riskfree_rate, beta, equity_risk_premium)
    return finalize(rf + b * erp)


def lever_beta(
    unlevered_beta: FloatLike, debt_to_equity: FloatLike, tax_rate: FloatLike
) -> Any:
    r"""Levered (equity) beta from the beta of the business (Hamada).

    Parameters
    ----------
    unlevered_beta : float, array_like or pandas object
        Beta of the firm's operating assets, as if it had no debt.
    debt_to_equity : float, array_like or pandas object
        Market value of debt divided by market value of equity.
    tax_rate : float, array_like or pandas object
        Marginal tax rate, as a decimal.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_L = \beta_U \, [1 + (1 - t) D/E]`.

    See Also
    --------
    unlever_beta : The inverse operation.

    Notes
    -----
    The formula assumes that debt bears no market risk (a debt beta of
    zero) and that the tax benefit of debt is certain.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Determinants of betas: financial leverage".
    .. [2] R. S. Hamada, "The effect of the firm's capital structure on the
       systematic risk of common stocks", *Journal of Finance* 27(2), 1972.

    Examples
    --------
    >>> from investval.cost_of_capital import lever_beta
    >>> round(lever_beta(1.0, debt_to_equity=0.5, tax_rate=0.40), 4)
    1.3
    """
    bu, de, t = prepare(unlevered_beta, debt_to_equity, tax_rate)
    return finalize(bu * (1.0 + (1.0 - t) * de))


def unlever_beta(
    levered_beta: FloatLike, debt_to_equity: FloatLike, tax_rate: FloatLike
) -> Any:
    r"""Unlevered beta (beta of the business) from an equity beta (Hamada).

    Parameters
    ----------
    levered_beta : float, array_like or pandas object
        Beta of the firm's equity, for example a regression beta.
    debt_to_equity : float, array_like or pandas object
        Market value of debt divided by market value of equity.
    tax_rate : float, array_like or pandas object
        Marginal tax rate, as a decimal.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\beta_U = \beta_L / [1 + (1 - t) D/E]`.

    See Also
    --------
    lever_beta : The inverse operation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Determinants of betas: financial leverage".

    Examples
    --------
    >>> from investval.cost_of_capital import unlever_beta
    >>> round(unlever_beta(1.3, debt_to_equity=0.5, tax_rate=0.40), 4)
    1.0
    """
    bl, de, t = prepare(levered_beta, debt_to_equity, tax_rate)
    denominator = 1.0 + (1.0 - t) * de
    mask = domain_check(
        denominator <= 0.0, "1 + (1 - tax_rate) * debt_to_equity must be positive"
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = bl / denominator
    return finalize(apply_mask(result, mask))


def after_tax_cost_of_debt(cost_of_debt: FloatLike, tax_rate: FloatLike) -> Any:
    """After-tax cost of debt.

    Parameters
    ----------
    cost_of_debt : float, array_like or pandas object
        Pre-tax cost of borrowing, typically the risk-free rate plus a
        default spread.
    tax_rate : float, array_like or pandas object
        Marginal tax rate: interest saves taxes at the margin.

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_d (1 - t)`.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Cost of debt".

    Examples
    --------
    >>> from investval.cost_of_capital import after_tax_cost_of_debt
    >>> round(after_tax_cost_of_debt(0.05, tax_rate=0.40), 4)
    0.03
    """
    kd, t = prepare(cost_of_debt, tax_rate)
    return finalize(kd * (1.0 - t))


def wacc(
    cost_of_equity: FloatLike,
    cost_of_debt: FloatLike,
    tax_rate: FloatLike,
    debt_to_capital: FloatLike,
    *,
    preferred_to_capital: FloatLike = 0.0,
    cost_of_preferred: FloatLike = 0.0,
) -> Any:
    r"""Weighted average cost of capital.

    Parameters
    ----------
    cost_of_equity : float, array_like or pandas object
        Cost of equity, as a decimal.
    cost_of_debt : float, array_like or pandas object
        **Pre-tax** cost of debt; the tax benefit is applied inside.
    tax_rate : float, array_like or pandas object
        Marginal tax rate.
    debt_to_capital : float, array_like or pandas object
        Market value of debt over market value of debt plus equity (plus
        preferred stock, if any).
    preferred_to_capital : float, array_like or pandas object, default 0.0
        Weight of preferred stock in capital.
    cost_of_preferred : float, array_like or pandas object, default 0.0
        Cost of preferred stock (preferred dividend over preferred price).

    Returns
    -------
    float, ndarray or pandas object
        :math:`k_e \frac{E}{V} + k_d (1 - t) \frac{D}{V} + k_{ps} \frac{PS}{V}`.

    See Also
    --------
    capm_cost_of_equity : Cost of equity.
    after_tax_cost_of_debt : Cost of debt after taxes.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "From cost of equity to cost of capital".

    Examples
    --------
    >>> from investval.cost_of_capital import wacc
    >>> round(wacc(0.10, cost_of_debt=0.06, tax_rate=0.40, debt_to_capital=0.30), 4)
    0.0808
    """
    ke, kd, t, dc, pc, kp = prepare(
        cost_of_equity,
        cost_of_debt,
        tax_rate,
        debt_to_capital,
        preferred_to_capital,
        cost_of_preferred,
    )
    equity_weight = 1.0 - dc - pc
    mask = domain_check(
        (equity_weight < 0.0) | (dc < 0.0) | (pc < 0.0),
        "capital weights must be non-negative and sum to at most 1",
    )
    result = ke * equity_weight + kd * (1.0 - t) * dc + kp * pc
    return finalize(apply_mask(result, mask))


def debt_to_capital_ratio(debt: FloatLike, equity: FloatLike) -> Any:
    """Debt over debt plus equity.

    Parameters
    ----------
    debt : float, array_like or pandas object
        Market value of debt (including the debt value of operating leases,
        ch. 8-9).
    equity : float, array_like or pandas object
        Market value of equity.

    Returns
    -------
    float, ndarray or pandas object
        :math:`D / (D + E)`.

    Examples
    --------
    >>> from investval.cost_of_capital import debt_to_capital_ratio
    >>> debt_to_capital_ratio(30.0, 70.0)
    0.3
    """
    d, e = prepare(debt, equity)
    mask = domain_check((d + e) <= 0.0, "debt + equity must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = d / (d + e)
    return finalize(apply_mask(result, mask))


def debt_to_equity_ratio(debt: FloatLike, equity: FloatLike) -> Any:
    """Debt over equity.

    Parameters
    ----------
    debt : float, array_like or pandas object
        Market value of debt.
    equity : float, array_like or pandas object
        Market value of equity; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`D / E`.

    Examples
    --------
    >>> from investval.cost_of_capital import debt_to_equity_ratio
    >>> round(debt_to_equity_ratio(30.0, 70.0), 4)
    0.4286
    """
    d, e = prepare(debt, equity)
    mask = domain_check(e <= 0.0, "equity must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = d / e
    return finalize(apply_mask(result, mask))


def interest_coverage_ratio(ebit: FloatLike, interest_expense: FloatLike) -> Any:
    r"""Interest coverage ratio: operating income over interest expense.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Earnings before interest and taxes (operating income).
    interest_expense : float, array_like or pandas object
        Interest expense. Zero interest gives an infinite coverage ratio.

    Returns
    -------
    float, ndarray or pandas object
        :math:`EBIT / \text{interest expense}`.

    See Also
    --------
    synthetic_rating : Rating implied by the coverage ratio.

    Examples
    --------
    >>> from investval.cost_of_capital import interest_coverage_ratio
    >>> interest_coverage_ratio(615.0, 100.0)
    6.15
    """
    e, i = prepare(ebit, interest_expense)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = e / i
    return finalize(result)


def _rating_table(table: str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        required = {"min_coverage", "rating", "default_spread"}
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"rating table lacks columns {sorted(missing)}")
        return table.sort_values("min_coverage", ascending=False, ignore_index=True)
    from .datasets import load_rating_table

    return load_rating_table(table)


def _lookup(interest_coverage: Any, table: str | pd.DataFrame, column: str) -> Any:
    frame = _rating_table(table)
    lower = frame["min_coverage"].to_numpy(dtype=np.float64)[::-1]  # ascending
    values = frame[column].to_numpy()[::-1]
    cov = np.asarray(interest_coverage, dtype=np.float64)
    positions = np.searchsorted(lower, cov, side="right") - 1
    positions = np.clip(positions, 0, len(values) - 1)
    out = values[positions]
    nan = np.isnan(cov)
    if column == "rating":
        out = np.array(out, dtype=object, ndmin=1)
        out[np.atleast_1d(nan)] = None
        out = out.reshape(np.shape(cov))
    else:
        out = np.where(nan, np.nan, out.astype(np.float64))
    if isinstance(interest_coverage, pd.Series):
        return pd.Series(out, index=interest_coverage.index, name=column)
    if np.ndim(out) == 0:
        return out.item() if hasattr(out, "item") else out
    return out


def synthetic_rating(
    interest_coverage: FloatLike, *, table: str | pd.DataFrame = "small"
) -> Any:
    """Bond rating implied by the interest coverage ratio.

    A firm without a bond rating can be given a *synthetic* rating by
    finding the rating class whose firms have similar interest coverage
    ratios (ch. 8).

    Parameters
    ----------
    interest_coverage : float, array_like or pandas.Series
        EBIT divided by interest expense.
    table : {"small", "large"} or pandas.DataFrame, default "small"
        Mapping from coverage ratios to ratings. ``"small"`` and ``"large"``
        are tables 8.1 and 8.2 of the book (non-financial firms with market
        capitalisation below and above $5 billion, S&P ratings at the start
        of 2011); see :func:`investval.datasets.load_rating_table`. A
        DataFrame must have columns ``min_coverage``, ``rating`` and
        ``default_spread``; a firm gets the rating of the row with the
        highest ``min_coverage`` not above its coverage ratio.

    Returns
    -------
    str, ndarray of str or pandas.Series
        Rating such as ``"A"`` or ``"BB"``; missing coverage gives a missing
        rating (``None`` in arrays, ``NaN`` in a pandas Series).

    See Also
    --------
    synthetic_default_spread : Default spread for the same rating.
    investval.datasets.load_rating_table : The default tables.

    Notes
    -----
    The 2011 spreads are those printed in the book. Default spreads move
    with markets; pass a current table (Damodaran publishes one every
    January at https://pages.stern.nyu.edu/~adamodar/) for live work.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, "Estimating synthetic ratings", tables 8.1 and 8.2.

    Examples
    --------
    A small firm with an interest coverage ratio of 6.15 is rated A (book,
    ch. 8):

    >>> from investval.cost_of_capital import synthetic_rating
    >>> synthetic_rating(6.15)
    'A'
    >>> synthetic_rating([15.0, 2.2, -1.0], table="large")
    array(['AAA', 'BB', 'D'], dtype=object)
    """
    return _lookup(interest_coverage, table, "rating")


def synthetic_default_spread(
    interest_coverage: FloatLike, *, table: str | pd.DataFrame = "small"
) -> Any:
    """Default spread implied by the interest coverage ratio.

    Adding the spread to the risk-free rate gives the pre-tax cost of debt
    of a firm without a bond rating.

    Parameters
    ----------
    interest_coverage : float, array_like or pandas.Series
        EBIT divided by interest expense.
    table : {"small", "large"} or pandas.DataFrame, default "small"
        See :func:`synthetic_rating`.

    Returns
    -------
    float, ndarray or pandas.Series
        Default spread as a decimal.

    See Also
    --------
    synthetic_rating : The rating behind the spread.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, tables 8.1 and 8.2.

    Examples
    --------
    >>> from investval.cost_of_capital import synthetic_default_spread
    >>> synthetic_default_spread(6.15)
    0.01
    """
    return _lookup(interest_coverage, table, "default_spread")
