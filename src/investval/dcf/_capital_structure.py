r"""Financial leverage and the optimal capital structure (book chapter 15).

Both the cost of capital and the adjusted present value (APV) approaches
make firm value a function of leverage, so some mix of debt and equity
maximises it. Chapter 15 finds it two ways.

**Cost of capital approach** (:func:`optimal_capital_structure`). Hold
operating income and the market value of the firm fixed and, for each debt
ratio :math:`D/(D+E)`:

1. relever the beta, :math:`\beta_L = \beta_U [1 + (1 - t) D/E]`
   (optionally less a debt beta, :func:`debt_beta_from_spread`), and get
   the cost of equity from the CAPM;
2. compute the dollar debt, the interest expense and the interest
   coverage ratio, read the synthetic rating and default spread, and
   iterate until the rate used for the interest matches the rating it
   produces (:func:`synthetic_cost_of_debt`); cap the tax benefit when
   interest exceeds operating income (:func:`interest_tax_rate`);
3. weight the costs of equity and debt into the cost of capital, and value
   the firm in stable growth with the growth rate implied by today's market
   value.

The debt ratio with the lowest cost of capital (or, when operating income
also changes with the rating, the highest firm value) is the optimum;
:func:`recapitalization` measures what moving there is worth per share.

**APV approach** (:func:`apv_capital_structure`). Back the unlevered firm
value out of the market value, then add at each debt level the tax benefits
:math:`t D` and subtract the expected bankruptcy cost, the probability of
default of the synthetic rating times the cost of bankruptcy.

:func:`load_rating_table_2009` holds the early-2009 coverage table for large
firms that the book's Disney illustrations use.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 15,
   "Effect of leverage on firm value".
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
    is_pandas,
    prepare,
    wrap_like,
)
from ..cost_of_capital import (
    capm_cost_of_equity,
    lever_beta,
    synthetic_default_spread,
    synthetic_rating,
)
from ..growth import _per_period
from ._apv import (
    expected_bankruptcy_cost,
    rating_default_probability,
    unlevered_firm_value,
)
from ._ddm import _scalar

__all__ = [
    "APVCapitalStructureResult",
    "CapitalStructureResult",
    "RecapitalizationResult",
    "SyntheticDebtResult",
    "apv_capital_structure",
    "debt_beta_from_spread",
    "interest_tax_rate",
    "load_rating_table_2009",
    "optimal_capital_structure",
    "recapitalization",
    "synthetic_cost_of_debt",
]

# Interest coverage ratios, ratings and typical default spreads at the start
# of 2009 for firms with a market capitalisation above $5 billion: book table
# in illustration 15.7, ch. 15, p. 566 of the Russian edition (source:
# Capital IQ, BondsOnline.com).
_RATING_ROWS_2009 = (
    (8.5, np.inf, "AAA", 0.0125),
    (6.5, 8.5, "AA", 0.0175),
    (5.5, 6.5, "A+", 0.0225),
    (4.25, 5.5, "A", 0.0250),
    (3.0, 4.25, "A-", 0.0300),
    (2.5, 3.0, "BBB", 0.0350),
    (2.25, 2.5, "BB+", 0.0425),
    (2.0, 2.25, "BB", 0.0500),
    (1.75, 2.0, "B+", 0.0600),
    (1.5, 1.75, "B", 0.0725),
    (1.25, 1.5, "B-", 0.0850),
    (0.8, 1.25, "CCC", 0.1000),
    (0.65, 0.8, "CC", 0.1200),
    (0.2, 0.65, "C", 0.1500),
    (-np.inf, 0.2, "D", 0.2000),
)

#: Share of the default spread that is market risk, used to infer a debt
#: beta from the spread (ch. 15, footnote to illustration 15.7, p. 571 of
#: the Russian edition: chosen so that the beta of D-rated debt, 0.83, is
#: close to an unlevered equity beta).
DEBT_MARKET_RISK_SHARE = 0.25

_DEFAULT_GRID = np.round(np.arange(0.0, 1.0, 0.1), 10)


@dataclass(frozen=True, repr=False)
class SyntheticDebtResult(Result):
    """Outcome of :func:`synthetic_cost_of_debt`.

    Attributes
    ----------
    rating : str, ndarray or pandas.Series
        Synthetic rating consistent with the interest it implies.
    default_spread : float, ndarray or pandas object
        Default spread of the rating.
    cost_of_debt : float, ndarray or pandas object
        Pre-tax cost of debt, risk-free rate plus spread.
    interest_expense : float, ndarray or pandas object
        Debt times the cost of debt.
    interest_coverage : float, ndarray or pandas object
        Operating income over interest expense (infinite without debt).
    n_iterations : int, ndarray or pandas object
        Passes needed until the rating stopped changing (1 when the first
        guess, the top rating, was right).
    """

    rating: Any
    default_spread: Any
    cost_of_debt: Any
    interest_expense: Any
    interest_coverage: Any
    n_iterations: Any


@dataclass(frozen=True, repr=False)
class CapitalStructureResult(Result):
    """Outcome of :func:`optimal_capital_structure`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per debt ratio (index ``debt_to_capital``) with the columns
        ``debt_to_equity``, ``debt``, ``levered_beta`` (``debt_beta`` when
        debt bears market risk), ``cost_of_equity``, ``interest_expense``,
        ``interest_coverage``, ``rating``, ``cost_of_debt`` (pre-tax),
        ``tax_rate`` (after the cap on the tax benefit),
        ``after_tax_cost_of_debt``, ``cost_of_capital`` and, when cash
        flows are given, ``firm_value``.
    optimal_debt_to_capital : float
        Debt ratio with the highest firm value, or the lowest cost of
        capital when firm values are not computed.
    optimal_cost_of_capital : float
        Cost of capital at that debt ratio.
    optimal_firm_value : float
        Firm value at that debt ratio; ``nan`` without cash flows.
    stable_growth : float
        Growth rate used for the firm values (given or implied by the
        current market value); ``nan`` without cash flows.
    """

    table: pd.DataFrame
    optimal_debt_to_capital: float
    optimal_cost_of_capital: float
    optimal_firm_value: float
    stable_growth: float


@dataclass(frozen=True, repr=False)
class APVCapitalStructureResult(Result):
    """Outcome of :func:`apv_capital_structure`.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per debt ratio (index ``debt_to_capital``) with the columns
        ``debt``, ``interest_expense``, ``interest_coverage``, ``rating``,
        ``tax_rate``, ``tax_benefits``, ``probability_of_default``,
        ``expected_bankruptcy_cost`` and ``firm_value``.
    unlevered_firm_value : float
        Value of the firm without debt, backed out of the current value.
    optimal_debt_to_capital : float
        Debt ratio with the highest levered firm value.
    optimal_firm_value : float
        Levered firm value at that debt ratio.
    """

    table: pd.DataFrame
    unlevered_firm_value: float
    optimal_debt_to_capital: float
    optimal_firm_value: float


@dataclass(frozen=True, repr=False)
class RecapitalizationResult(Result):
    """Outcome of :func:`recapitalization`.

    Attributes
    ----------
    annual_savings : float
        Next year's saving in the cost of financing the firm,
        ``firm_value * (cost_of_capital - new_cost_of_capital)``.
    firm_value_change : float
        Present value of the savings growing at the stable rate.
    new_firm_value : float
        Firm value after the recapitalization.
    value_per_share_change : float
        Gain per share for the shareholders who keep their shares; ``nan``
        without shares.
    new_value_per_share : float
        Value per share after the recapitalization; ``nan`` without shares.
    shares_after_buyback : float
        Shares left after buying back stock with the new debt; ``nan``
        without a debt increase.
    """

    annual_savings: float
    firm_value_change: float
    new_firm_value: float
    value_per_share_change: float
    new_value_per_share: float
    shares_after_buyback: float


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_rating_table_2009() -> pd.DataFrame:
    """Coverage ratios, ratings and default spreads at the start of 2009.

    The table the book uses for Disney's optimal capital structure (firms
    with a market capitalisation above $5 billion). Spreads were much wider
    at the start of 2009 than in the 2011 tables of chapter 8
    (:func:`investval.datasets.load_rating_table`), and the table has a
    BB+ class.

    Returns
    -------
    pandas.DataFrame
        Columns ``min_coverage`` and ``max_coverage`` (the interval
        ``[min, max)`` of EBIT / interest expense), ``rating`` and
        ``default_spread`` (decimal), from AAA to D, in the format the
        ``table`` argument of :func:`investval.cost_of_capital.synthetic_rating`
        accepts. ``attrs["source"]`` and ``attrs["as_of"]`` document the
        origin. A new copy on every call.

    See Also
    --------
    synthetic_cost_of_debt : Uses the table.
    investval.datasets.load_rating_table : The 2011 tables of chapter 8.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, illustration "Capital structure analysis of Disney, May
       2009", table of coverage ratios and default spreads.

    Examples
    --------
    >>> from investval.dcf import load_rating_table_2009
    >>> table = load_rating_table_2009()
    >>> table.head(3)
       min_coverage  max_coverage rating  default_spread
    0           8.5           inf    AAA          0.0125
    1           6.5           8.5     AA          0.0175
    2           5.5           6.5     A+          0.0225
    """
    frame = pd.DataFrame(
        _RATING_ROWS_2009,
        columns=["min_coverage", "max_coverage", "rating", "default_spread"],
    )
    frame.attrs["source"] = (
        "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), ch. 15, "
        "illustration 15.7 (Disney): large firms, start of 2009; underlying "
        "data Capital IQ, BondsOnline.com"
    )
    frame.attrs["as_of"] = "2009-01"
    return frame


def _resolve_table(table: str | pd.DataFrame) -> pd.DataFrame:
    """Load a named rating table once, so lookups inside loops are cheap."""
    if isinstance(table, pd.DataFrame):
        return table
    from ..datasets import load_rating_table

    return load_rating_table(table)


def _broadcast_like_pandas(*args: Any) -> tuple[Any, list[np.ndarray]]:
    """Broadcast inputs as pandas arithmetic would and return raw arrays.

    Returns a zero-filled template with the labels and shape of the result
    (a Series next to a DataFrame labels its columns; a label missing from
    one input gives ``nan`` in that input) and every input as a float array
    of that shape, for computations that need ``np.where`` or loops.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        template = args[0] * 0.0
        for x in args[1:]:
            template = template + x * 0.0
    if is_pandas(template):
        template = template.fillna(0.0)
    else:
        template = np.zeros(np.shape(template))
    arrays = [np.asarray(x + template, dtype=np.float64) for x in args]
    return template, arrays


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def debt_beta_from_spread(
    default_spread: FloatLike,
    equity_risk_premium: FloatLike,
    *,
    market_risk_share: FloatLike = DEBT_MARKET_RISK_SHARE,
) -> Any:
    r"""Beta of risky debt inferred from its default spread.

    At high debt ratios lenders bear some of the market risk. The book
    infers a debt beta from the default spread, assuming a fixed share of
    the default risk is market risk:

    .. math::

        \beta_D = s \, \frac{\text{default spread}}{\text{ERP}}.

    Parameters
    ----------
    default_spread : float, array_like or pandas object
        Default spread of the (synthetic) rating.
    equity_risk_premium : float, array_like or pandas object
        Equity risk premium; must be positive.
    market_risk_share : float, array_like or pandas object, default 0.25
        Share :math:`s` of default risk that is market risk, in [0, 1]. The
        default is the book's assumption (ch. 15, footnote to the Disney
        illustration), chosen so that the beta of D-rated debt (0.83) is
        close to an unlevered equity beta.

    Returns
    -------
    float, ndarray or pandas object
        Debt beta, to pass as ``debt_beta`` to
        :func:`investval.cost_of_capital.lever_beta`.

    Raises
    ------
    ValueError
        If the premium is not positive or the share lies outside [0, 1] and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.cost_of_capital.lever_beta : Levered beta with a debt beta.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Cost of capital and optimal leverage" (illustration 15.7).

    Examples
    --------
    An A- spread of 3 % with a 6 % equity risk premium (book, ch. 15):

    >>> from investval.dcf import debt_beta_from_spread
    >>> debt_beta_from_spread(0.03, 0.06)
    0.125
    """
    s, erp, share = prepare(default_spread, equity_risk_premium, market_risk_share)
    mask = combine_masks(
        domain_check(erp <= 0.0, "equity_risk_premium must be positive"),
        domain_check(
            (share < 0.0) | (share > 1.0), "market_risk_share must be in [0, 1]"
        ),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = share * s / erp
    return finalize(apply_mask(result, mask))


def interest_tax_rate(
    ebit: FloatLike, interest_expense: FloatLike, tax_rate: FloatLike
) -> Any:
    r"""Tax rate at which interest saves taxes, capped by operating income.

    Interest saves taxes only up to the operating income it is deducted
    from. When interest exceeds EBIT the benefit is capped at
    :math:`EBIT \times t`, which as a share of the interest is

    .. math::

        t_{adj} = t \times \min\left(1, \frac{\max(EBIT, 0)}{\text{interest}}
        \right).

    The book's conservative choice: losses could be carried forward, but a
    permanent shift in leverage warrants caution.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Operating income.
    interest_expense : float, array_like or pandas object
        Interest expense; zero gives the full rate.
    tax_rate : float, array_like or pandas object
        Marginal tax rate.

    Returns
    -------
    float, ndarray or pandas object
        Effective tax rate on interest, for the after-tax cost of debt and
        for relevering the beta; ``nan`` where an input is missing. Pandas
        inputs align as in pandas arithmetic (a Series next to a DataFrame
        labels its columns).

    See Also
    --------
    optimal_capital_structure : Applies the cap at each debt ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, illustration 15.7 (Disney at a 90 % debt ratio).

    Examples
    --------
    Disney at a 90 % debt ratio: interest $7518 million, EBIT $6829
    million, 38 % tax rate:

    >>> from investval.dcf import interest_tax_rate
    >>> round(interest_tax_rate(6829.0, 7518.0, 0.38), 4)
    0.3452
    """
    e, i, t = prepare(ebit, interest_expense, tax_rate)
    template, (ea, ia, ta) = _broadcast_like_pandas(e, i, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ia > 0.0, np.maximum(ea, 0.0) / ia, 1.0)
        result = ta * np.minimum(ratio, 1.0)
    # A missing input gives a missing rate (np.where reads nan > 0 as False).
    result = np.where(np.isnan(ea) | np.isnan(ia) | np.isnan(ta), np.nan, result)
    return wrap_like(result, template)


def synthetic_cost_of_debt(
    ebit: FloatLike,
    debt: FloatLike,
    riskfree_rate: FloatLike,
    *,
    table: str | pd.DataFrame = "small",
    max_iterations: int = 50,
) -> SyntheticDebtResult:
    r"""Synthetic rating and cost of debt consistent with the interest they imply.

    The interest coverage ratio needs an interest rate, and the interest
    rate needs the rating the coverage ratio gives: a circularity. The book
    breaks it by starting from the top rating's rate, computing the interest
    and the coverage, reading the rating and repeating until the rating no
    longer changes. Starting from the top makes the rate rise monotonically,
    so the iteration always ends.

    Parameters
    ----------
    ebit : float, array_like or pandas object
        Operating income (with the imputed interest on operating leases if
        leases are treated as debt).
    debt : float, array_like or pandas object
        Dollar debt; non-negative. Existing debt is assumed refinanced at
        the new rate.
    riskfree_rate : float, array_like or pandas object
        Risk-free rate.
    table : {"small", "large"} or pandas.DataFrame, default "small"
        Coverage-to-rating table, as in
        :func:`investval.cost_of_capital.synthetic_rating`; the book's
        Disney example uses :func:`load_rating_table_2009`.
    max_iterations : int, default 50
        Upper bound on the passes (more than the number of ratings is never
        needed).

    Returns
    -------
    SyntheticDebtResult
        Rating, spread, pre-tax cost of debt, interest expense, coverage
        ratio and the number of passes, each of the kind of the inputs
        (pandas inputs align as in pandas arithmetic). A missing input gives
        a missing (``None``) rating and ``nan`` amounts.

    Raises
    ------
    ValueError
        If ``max_iterations`` is not a positive integer, or the debt is
        negative and the ``invalid`` option is ``"raise"``.
    ConvergenceError
        If the rating still changes after ``max_iterations`` passes (only
        possible with fewer passes than ratings in the table).

    See Also
    --------
    investval.cost_of_capital.synthetic_rating : One lookup.
    optimal_capital_structure : Uses the iteration at each debt ratio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Steps in the cost of capital approach" (illustration 15.7).

    Examples
    --------
    Disney at a 30 % debt ratio (book illustration 15.7): $18 563 million
    of debt, EBIT $6829 million, a 3.5 % risk-free rate. The AAA rate gives
    a coverage of 7.74, an AA rating; at the AA rate, 5.25 %, coverage is
    7.01, still AA:

    >>> from investval.dcf import (
    ...     load_rating_table_2009,
    ...     synthetic_cost_of_debt,
    ... )
    >>> res = synthetic_cost_of_debt(
    ...     6829.0, 18_562.5, 0.035, table=load_rating_table_2009()
    ... )
    >>> res.rating, round(res.cost_of_debt, 4), round(res.interest_coverage, 2)
    ('AA', 0.0525, 7.01)
    """
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError(
            f"max_iterations must be a positive integer; got {max_iterations!r}"
        )
    frame = _resolve_table(table)
    e, d, rf = prepare(ebit, debt, riskfree_rate)
    template, (ea, da, ra) = _broadcast_like_pandas(e, d, rf)
    mask = domain_check(da < 0.0, "debt must be non-negative")
    shape = ea.shape
    ea, da, ra = ea.ravel(), da.ravel(), ra.ravel()
    bad: np.ndarray = np.zeros(ea.shape, dtype=bool) if mask is None else np.ravel(mask)
    bad = bad | ~np.isfinite(ea) | ~np.isfinite(da) | ~np.isfinite(ra)
    top = float(synthetic_default_spread(np.inf, table=frame))
    spread = np.where(bad, np.nan, top)
    n_iter = np.zeros(ea.shape, dtype=np.int64)
    done = bad.copy()

    def coverage_of(s: np.ndarray) -> np.ndarray:
        interest = da * (ra + s)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(interest > 0.0, ea / interest, np.inf)

    for _ in range(max_iterations):
        if done.all():
            break
        n_iter[~done] += 1
        new = np.asarray(
            synthetic_default_spread(coverage_of(spread), table=frame), dtype=np.float64
        )
        new = np.where(bad, np.nan, new)
        stable = (new == spread) | bad
        done |= stable
        spread = new
    else:
        # From the top the rate only rises, so this needs fewer passes than
        # ratings: it happens only with a small max_iterations.
        if not done.all():
            from ..exceptions import ConvergenceError

            raise ConvergenceError(
                f"the synthetic rating did not converge in {max_iterations} passes"
            )
    coverage = np.where(bad, np.nan, coverage_of(spread))
    cost = ra + spread
    interest = np.where(bad, np.nan, da * cost)
    rating = np.array(synthetic_rating(coverage, table=frame), dtype=object)
    rating[bad] = None

    def out(values: np.ndarray, kind: type = float) -> Any:
        arr = values.reshape(shape)
        if is_pandas(template):
            return wrap_like(arr, template)
        if arr.ndim == 0:
            item = arr.item()
            return item if kind is object or item is None else kind(item)
        return arr

    return SyntheticDebtResult(
        rating=out(rating, object),
        default_spread=out(spread),
        cost_of_debt=out(cost),
        interest_expense=out(interest),
        interest_coverage=out(coverage),
        n_iterations=out(n_iter, int),
    )


# ---------------------------------------------------------------------------
# Optimal capital structure
# ---------------------------------------------------------------------------


def _check_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool; got {value!r}")
    return bool(value)


def _grid(debt_to_capital: Any) -> tuple[np.ndarray, Any]:
    if debt_to_capital is None:
        grid = _DEFAULT_GRID.copy()
    else:
        grid, _ = as_1d(debt_to_capital, "debt_to_capital")
    mask = domain_check(
        (grid < 0.0) | (grid >= 1.0), "debt_to_capital must be in [0, 1)"
    )
    return grid, mask


def _optimum(values: np.ndarray, *, maximise: bool) -> int | None:
    finite = np.isfinite(values)
    if not finite.any():
        return None
    filled = np.where(finite, values, -np.inf if maximise else np.inf)
    return int(np.argmax(filled) if maximise else np.argmin(filled))


def optimal_capital_structure(
    ebit: Any,
    firm_value: float,
    unlevered_beta: float,
    riskfree_rate: float,
    equity_risk_premium: float,
    tax_rate: float,
    *,
    debt_to_capital: Any = None,
    table: str | pd.DataFrame = "small",
    debt_market_risk_share: float | None = None,
    fcff: Any = None,
    stable_growth: float | None = None,
    current_cost_of_capital: float | None = None,
    adjust_tax_rate: bool = True,
    max_iterations: int = 50,
) -> CapitalStructureResult:
    r"""Cost of capital and firm value over a range of debt ratios.

    For each debt ratio :math:`w = D / (D + E)` the firm keeps its operating
    assets and its current market value :math:`V` and swaps equity for
    debt (a recapitalization):

    * debt :math:`D = w V`; the synthetic rating, cost of debt and
      interest come from :func:`synthetic_cost_of_debt`; the tax rate on
      interest is capped by :func:`interest_tax_rate`;
    * :math:`\beta_L = \beta_U [1 + (1 - t) D/E] - \beta_D (1 - t) D/E`
      (:math:`\beta_D = 0` unless ``debt_market_risk_share`` is given), and
      :math:`k_e = r_f + \beta_L \, ERP`;
    * :math:`WACC = k_e (1 - w) + k_d (1 - t) w`;
    * with cash flows, the firm value
      :math:`FCFF_0 (1 + g) / (WACC - g)`, where :math:`g` is given or
      implied by today's value and cost of capital,
      :math:`g = (V \, WACC_0 - FCFF_0) / (V + FCFF_0)`.

    The optimum is the highest firm value (the lowest cost of capital when
    cash flows are not given; the two agree when the cash flows do not
    depend on leverage).

    Parameters
    ----------
    ebit : float, array_like or pandas.Series
        Operating income (with leases treated as debt, if they are); an
        array gives one value per debt ratio, for operating income that
        falls as the rating drops (indirect bankruptcy costs). A Series is
        matched by label with a Series ``debt_to_capital`` and by position
        with a list or array, as in pandas arithmetic.
    firm_value : float
        Current market value of the firm (equity plus debt), held fixed.
    unlevered_beta : float
        Beta of the business.
    riskfree_rate : float
        Risk-free rate.
    equity_risk_premium : float
        Equity risk premium.
    tax_rate : float
        Marginal tax rate.
    debt_to_capital : array_like or pandas.Series, optional
        Debt ratios to evaluate, in [0, 1); defaults to 0, 10 %, ..., 90 %.
        They index the result table.
    table : {"small", "large"} or pandas.DataFrame, default "small"
        Coverage-to-rating table (:func:`load_rating_table_2009` for the
        book's Disney example).
    debt_market_risk_share : float, optional
        Share of default risk that is market risk; gives debt a beta of
        :func:`debt_beta_from_spread` (the book's variant uses 0.25).
        ``None``: debt bears no market risk.
    fcff : float, array_like or pandas.Series, optional
        Current free cash flow to the firm (per debt ratio if operating
        income varies, matched like ``ebit``); adds the ``firm_value``
        column.
    stable_growth : float, optional
        Perpetual growth of the cash flows; if omitted it is implied by
        ``firm_value``, ``fcff`` and ``current_cost_of_capital``.
    current_cost_of_capital : float, optional
        Today's cost of capital, for the implied growth rate.
    adjust_tax_rate : bool, default True
        Cap the tax benefit of interest at operating income.
    max_iterations : int, default 50
        Bound on the rating iteration.

    Returns
    -------
    CapitalStructureResult
        The table over debt ratios and the optimum.

    Raises
    ------
    ValueError
        If the inputs are inconsistent (lengths, a missing current cost of
        capital), or (``invalid`` option ``"raise"``) a debt ratio lies
        outside [0, 1) or a cost of capital is not above the growth rate.
    TypeError
        If a scalar input is an array or ``adjust_tax_rate`` is not a bool.

    See Also
    --------
    apv_capital_structure : The APV approach to the same question.
    recapitalization : Value of moving to the optimum.

    Notes
    -----
    The approach holds the dollar value of the firm fixed to size the debt,
    refinances existing debt at the new rate (no wealth transfer from old
    lenders) and assumes operating income does not depend on the rating
    unless an array is given. Stepping by 10 % can miss the optimum: the
    rating steps make the cost of capital saw-toothed, so refine the grid
    where it is flat.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Cost of capital and optimal leverage" (illustration 15.7).

    Examples
    --------
    Disney in May 2009 (book illustration 15.7): EBIT $6829 million, firm
    value $61 875 million, unlevered beta 0.7333, 3.5 % risk-free rate, 6 %
    equity risk premium, 38 % tax rate. The cost of capital falls from
    7.90 % without debt to 7.32 % at 40 %:

    >>> from investval.dcf import (
    ...     load_rating_table_2009,
    ...     optimal_capital_structure,
    ... )
    >>> res = optimal_capital_structure(
    ...     6829.0, 61_875.0, 0.7333, 0.035, 0.06, 0.38, table=load_rating_table_2009()
    ... )
    >>> res.optimal_debt_to_capital, round(res.optimal_cost_of_capital, 4)
    (0.4, 0.0732)
    >>> res.table["rating"].tolist()
    ['AAA', 'AAA', 'AAA', 'AA', 'A', 'A-', 'BBB', 'B-', 'CCC', 'CCC']
    """
    v = _scalar(firm_value, "firm_value")
    bu = _scalar(unlevered_beta, "unlevered_beta")
    rf = _scalar(riskfree_rate, "riskfree_rate")
    erp = _scalar(equity_risk_premium, "equity_risk_premium")
    t = _scalar(tax_rate, "tax_rate")
    adjust_tax_rate = _check_bool(adjust_tax_rate, "adjust_tax_rate")
    # Per-ratio Series are paired with a Series of ratios by label.
    debt_to_capital, ebit, fcff = align_pandas(debt_to_capital, ebit, fcff)
    grid, mask = _grid(debt_to_capital)
    n = grid.size
    e = _per_period(ebit, n, "ebit")
    w = np.where(mask if mask is not None else False, np.nan, grid)
    debt = w * v
    syn = synthetic_cost_of_debt(
        e, debt, rf, table=_resolve_table(table), max_iterations=max_iterations
    )
    interest = np.asarray(syn.interest_expense, dtype=np.float64)
    tax = interest_tax_rate(e, interest, t) if adjust_tax_rate else np.full(n, t)
    tax = np.where(np.isnan(w), np.nan, tax)
    with np.errstate(divide="ignore", invalid="ignore"):
        de = w / (1.0 - w)
    columns: dict[str, Any] = {"debt_to_equity": de, "debt": debt}
    if debt_market_risk_share is None:
        beta = lever_beta(bu, de, tax)
    else:
        bd = debt_beta_from_spread(
            np.asarray(syn.default_spread, dtype=np.float64),
            erp,
            market_risk_share=_scalar(debt_market_risk_share, "debt_market_risk_share"),
        )
        beta = lever_beta(bu, de, tax, debt_beta=bd)
        columns["debt_beta"] = bd
    ke = capm_cost_of_equity(rf, beta, erp)
    kd = np.asarray(syn.cost_of_debt, dtype=np.float64)
    kd_after = kd * (1.0 - tax)
    kc = ke * (1.0 - w) + kd_after * w
    columns.update(
        levered_beta=beta,
        cost_of_equity=ke,
        interest_expense=interest,
        interest_coverage=np.asarray(syn.interest_coverage, dtype=np.float64),
        rating=np.asarray(syn.rating, dtype=object),
        cost_of_debt=kd,
        tax_rate=tax,
        after_tax_cost_of_debt=kd_after,
        cost_of_capital=kc,
    )
    order = ["debt_to_equity", "debt", "levered_beta"]
    if "debt_beta" in columns:
        order.append("debt_beta")
    order += [
        "cost_of_equity",
        "interest_expense",
        "interest_coverage",
        "rating",
        "cost_of_debt",
        "tax_rate",
        "after_tax_cost_of_debt",
        "cost_of_capital",
    ]
    g = float("nan")
    values = None
    if fcff is not None:
        flows = _per_period(fcff, n, "fcff")
        if stable_growth is not None:
            g = _scalar(stable_growth, "stable_growth")
        else:
            if current_cost_of_capital is None:
                raise ValueError(
                    "current_cost_of_capital (or stable_growth) is required to "
                    "value the firm"
                )
            if np.ndim(fcff) != 0:
                raise ValueError(
                    "stable_growth is required when fcff varies with the debt ratio"
                )
            f0 = float(flows[0])
            kc0 = _scalar(current_cost_of_capital, "current_cost_of_capital")
            g = (v * kc0 - f0) / (v + f0)
        valid = np.isfinite(kc)
        growth_mask = domain_check(
            bool(np.any(valid & (kc <= g))),
            "cost_of_capital must be greater than stable_growth",
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            values = flows * (1.0 + g) / (kc - g)
        if growth_mask is not None:
            values = np.where(kc <= g, np.nan, values)
        columns["firm_value"] = values
        order.append("firm_value")
    frame = pd.DataFrame(
        {name: columns[name] for name in order},
        index=pd.Index(grid, name="debt_to_capital"),
    )
    best = (
        _optimum(values, maximise=True)
        if values is not None
        else _optimum(kc, maximise=False)
    )
    nan = float("nan")
    return CapitalStructureResult(
        table=frame,
        optimal_debt_to_capital=nan if best is None else float(grid[best]),
        optimal_cost_of_capital=nan if best is None else float(kc[best]),
        optimal_firm_value=nan
        if best is None or values is None
        else float(values[best]),
        stable_growth=g,
    )


def apv_capital_structure(
    ebit: Any,
    firm_value: float,
    debt: float,
    tax_rate: float,
    riskfree_rate: float,
    *,
    bankruptcy_cost: float,
    debt_to_capital: Any = None,
    current_probability_of_default: float | None = None,
    ratings: Any = None,
    probability_of_default: Any = None,
    default_probabilities: Mapping[str, float] | pd.Series | None = None,
    table: str | pd.DataFrame = "small",
    bankruptcy_cost_base: str = "levered",
    adjust_tax_rate: bool = True,
    max_iterations: int = 50,
) -> APVCapitalStructureResult:
    r"""Levered firm value over a range of debt ratios by the APV approach.

    1. Back the unlevered value out of the current value:
       :math:`V_U = V - t D_0 + \pi_0 \, c \, V`
       (:func:`investval.dcf.unlevered_firm_value`).
    2. At each debt ratio :math:`w`, dollar debt :math:`D = w V` and tax
       benefits :math:`t D` (permanent debt; the rate capped by
       :func:`interest_tax_rate` when interest exceeds operating income).
    3. The synthetic rating, interest rate and interest expense as in the
       cost of capital approach (:func:`synthetic_cost_of_debt`).
    4. The probability of default of the rating
       (:func:`investval.dcf.rating_default_probability`, table 15.2).
    5. The expected bankruptcy cost, probability times the cost share of
       firm value, and :math:`V_L = V_U + t D - \pi \, c \, B`.

    Parameters
    ----------
    ebit : float, array_like or pandas.Series
        Operating income (one value per debt ratio allowed). Per-ratio
        Series (``ebit``, ``ratings``, ``probability_of_default``) are
        matched by label with a Series ``debt_to_capital`` and by position
        with a list or array, as in pandas arithmetic.
    firm_value : float
        Current market value of the firm.
    debt : float
        Current debt.
    tax_rate : float
        Marginal tax rate.
    riskfree_rate : float
        Risk-free rate, for the synthetic cost of debt.
    bankruptcy_cost : float
        Direct and indirect costs of bankruptcy as a share of firm value.
    debt_to_capital : array_like, optional
        Debt ratios in [0, 1); defaults to 0, 10 %, ..., 90 %.
    current_probability_of_default : float, optional
        Probability of default at the current (actual) rating; defaults to
        that of the synthetic rating of the current debt.
    ratings : sequence of str, optional
        Ratings to use at each debt ratio instead of the synthetic ones.
    probability_of_default : array_like, optional
        Probabilities of default at each debt ratio, for example from a
        statistical (probit) model, instead of the ratings'.
    default_probabilities : mapping or pandas.Series, optional
        Rating to probability; defaults to the book's table 15.2.
    table : {"small", "large"} or pandas.DataFrame, default "small"
        Coverage-to-rating table.
    bankruptcy_cost_base : {"levered", "unlevered"}, default "levered"
        Value on which the bankruptcy costs are levied: unlevered value
        plus tax benefits (the book's illustrations) or unlevered value.
    adjust_tax_rate : bool, default True
        Cap the tax benefit of interest at operating income.
    max_iterations : int, default 50
        Bound on the rating iteration.

    Returns
    -------
    APVCapitalStructureResult
        The table over debt ratios, the unlevered value and the optimum.

    Raises
    ------
    ValueError
        If both ``ratings`` and ``probability_of_default`` are given, a
        per-ratio input has the wrong length, an option is unknown, or
        (``invalid`` option ``"raise"``) a debt ratio lies outside [0, 1).
    TypeError
        If a scalar input is an array or ``adjust_tax_rate`` is not a bool.

    See Also
    --------
    optimal_capital_structure : The cost of capital approach.
    investval.dcf.apv : APV at one level of debt.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Adjusted present value and financial leverage"
       (illustration 15.8).

    Examples
    --------
    Disney in 2009 (book illustration 15.8): value $61 875 million, debt
    $16 682 million, a 38 % tax rate, a 0.66 % default probability at its A
    rating, bankruptcy costs of 25 % of value; the book's APV table rates
    the debt levels as below:

    >>> from investval.dcf import (
    ...     apv_capital_structure,
    ...     load_rating_table_2009,
    ... )
    >>> res = apv_capital_structure(
    ...     6829.0,
    ...     61_875.0,
    ...     16_682.0,
    ...     0.38,
    ...     0.035,
    ...     bankruptcy_cost=0.25,
    ...     current_probability_of_default=0.0066,
    ...     ratings=["AAA"] * 3 + ["A+", "A", "A-", "B"] + ["CCC"] * 3,
    ...     table=load_rating_table_2009(),
    ... )
    >>> round(res.unlevered_firm_value), res.optimal_debt_to_capital
    (55638, 0.5)
    >>> round(res.optimal_firm_value)
    66973
    """
    v = _scalar(firm_value, "firm_value")
    d0 = _scalar(debt, "debt")
    t = _scalar(tax_rate, "tax_rate")
    rf = _scalar(riskfree_rate, "riskfree_rate")
    c = _scalar(bankruptcy_cost, "bankruptcy_cost")
    check_option(bankruptcy_cost_base, "bankruptcy_cost_base", ("levered", "unlevered"))
    adjust_tax_rate = _check_bool(adjust_tax_rate, "adjust_tax_rate")
    if ratings is not None and probability_of_default is not None:
        raise ValueError("give ratings or probability_of_default, not both")
    frame = _resolve_table(table)
    # Per-ratio Series are paired with a Series of ratios by label.
    debt_to_capital, ebit, ratings, probability_of_default = align_pandas(
        debt_to_capital, ebit, ratings, probability_of_default
    )
    grid, mask = _grid(debt_to_capital)
    n = grid.size
    e = _per_period(ebit, n, "ebit")
    if current_probability_of_default is None:
        current = synthetic_cost_of_debt(
            float(e[0]) if np.ndim(ebit) else _scalar(ebit, "ebit"),
            d0,
            rf,
            table=frame,
            max_iterations=max_iterations,
        )
        p0 = rating_default_probability(current.rating, table=default_probabilities)
    else:
        p0 = _scalar(current_probability_of_default, "current_probability_of_default")
    vu = unlevered_firm_value(v, d0, t, probability_of_default=p0, bankruptcy_cost=c)
    w = np.where(mask if mask is not None else False, np.nan, grid)
    dollars = w * v
    syn = synthetic_cost_of_debt(
        e, dollars, rf, table=frame, max_iterations=max_iterations
    )
    interest = np.asarray(syn.interest_expense, dtype=np.float64)
    tax = interest_tax_rate(e, interest, t) if adjust_tax_rate else np.full(n, t)
    tax = np.where(np.isnan(w), np.nan, tax)
    benefits = tax * dollars
    if ratings is not None:
        rated = np.asarray(ratings, dtype=object)
        if rated.shape != (n,):
            raise ValueError(f"ratings must have one entry per debt ratio ({n})")
    else:
        rated = np.asarray(syn.rating, dtype=object)
    if probability_of_default is not None:
        prob = _per_period(probability_of_default, n, "probability_of_default")
    else:
        prob = np.asarray(
            rating_default_probability(rated, table=default_probabilities),
            dtype=np.float64,
        )
    base = vu + benefits if bankruptcy_cost_base == "levered" else np.full(n, vu)
    ebc = expected_bankruptcy_cost(prob, c, base)
    levered = vu + benefits - ebc
    frame_out = pd.DataFrame(
        {
            "debt": dollars,
            "interest_expense": interest,
            "interest_coverage": np.asarray(syn.interest_coverage, dtype=np.float64),
            "rating": rated,
            "tax_rate": tax,
            "tax_benefits": benefits,
            "probability_of_default": prob,
            "expected_bankruptcy_cost": ebc,
            "firm_value": levered,
        },
        index=pd.Index(grid, name="debt_to_capital"),
    )
    best = _optimum(np.asarray(levered, dtype=np.float64), maximise=True)
    nan = float("nan")
    return APVCapitalStructureResult(
        table=frame_out,
        unlevered_firm_value=float(vu),
        optimal_debt_to_capital=nan if best is None else float(grid[best]),
        optimal_firm_value=nan if best is None else float(levered[best]),
    )


def recapitalization(
    firm_value: float,
    cost_of_capital: float,
    new_cost_of_capital: float,
    stable_growth: float,
    *,
    shares_outstanding: float | None = None,
    price: float | None = None,
    debt_increase: float | None = None,
    buyback_price: float | None = None,
) -> RecapitalizationResult:
    r"""Value created by moving to a lower cost of capital.

    A lower cost of capital saves :math:`V (WACC_0 - WACC_1)` next year; the
    saving grows with the firm, so its present value is

    .. math::

        \Delta V = \frac{V (WACC_0 - WACC_1)}{WACC_1 - g},

    which equals the change in a stable-growth value
    :math:`V (WACC_0 - g) / (WACC_1 - g) - V` when :math:`g` is the growth
    rate implied by today's value. The whole gain goes to the stockholders.
    If the new debt buys back shares at :math:`p_b`, the value per remaining
    share is

    .. math::

        \frac{P n + \Delta V - \Delta D}{n - \Delta D / p_b};

    buying back at the post-recapitalization value :math:`P + \Delta V / n`
    spreads the gain evenly between sellers and holders, while buying back
    below it gives the holders more.

    Parameters
    ----------
    firm_value : float
        Current value of the firm.
    cost_of_capital : float
        Current cost of capital.
    new_cost_of_capital : float
        Cost of capital at the new debt ratio; must exceed the growth rate.
    stable_growth : float
        Growth rate of the savings (the growth implied by the market value,
        for example).
    shares_outstanding : float, optional
        Shares before the buyback; must be positive.
    price : float, optional
        Current price per share; required with ``shares_outstanding``; must
        be non-negative.
    debt_increase : float, optional
        New debt used to buy back shares; requires ``shares_outstanding``.
        It must leave some shares outstanding.
    buyback_price : float, optional
        Price paid in the buyback; defaults to the new value per share;
        must be positive.

    Returns
    -------
    RecapitalizationResult
        Savings, change and new value of the firm, and per-share effects.
        An invalid share input (under the ``"nan"`` and ``"warn"`` policies)
        leaves the firm-level fields and gives ``nan`` per share.

    Raises
    ------
    ValueError
        If ``price`` is missing with shares or ``shares_outstanding`` is
        missing with a debt increase or a buyback price, or (``invalid``
        option ``"raise"``) the new cost of capital is not above the growth
        rate, the share count or the buyback price is not positive, the
        price is negative or the buyback would retire every share.
    TypeError
        If an input is not a scalar.

    See Also
    --------
    optimal_capital_structure : Finds the new cost of capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 15, "Firm value and cost of capital" (illustration 15.7).

    Examples
    --------
    Disney moving from a 7.51 % to a 7.32 % cost of capital with 0.68 %
    implied growth (book illustration 15.7); 1856.732 million shares at
    $24.34; $8068 million of new debt:

    >>> from investval.dcf import recapitalization
    >>> res = recapitalization(
    ...     61_875.0,
    ...     0.0751,
    ...     0.0732,
    ...     0.0068,
    ...     shares_outstanding=1856.732,
    ...     price=24.34,
    ...     debt_increase=8068.0,
    ... )
    >>> round(res.firm_value_change), round(res.new_value_per_share, 2)
    (1771, 25.29)
    >>> round(res.shares_after_buyback, 1)
    1537.8
    """
    v = _scalar(firm_value, "firm_value")
    k0 = _scalar(cost_of_capital, "cost_of_capital")
    k1 = _scalar(new_cost_of_capital, "new_cost_of_capital")
    g = _scalar(stable_growth, "stable_growth")
    nan = float("nan")
    savings = v * (k0 - k1)
    if domain_check(k1 <= g, "new_cost_of_capital must be greater than stable_growth"):
        change = nan
    else:
        change = savings / (k1 - g)
    per_share_change = new_price = shares_after = nan
    if shares_outstanding is None and (
        debt_increase is not None or buyback_price is not None
    ):
        raise ValueError(
            "shares_outstanding and price are required with debt_increase or "
            "buyback_price"
        )
    if shares_outstanding is not None:
        if price is None:
            raise ValueError("price is required with shares_outstanding")
        n = _scalar(shares_outstanding, "shares_outstanding")
        p = _scalar(price, "price")
        bad_shares = combine_masks(
            domain_check(n <= 0.0, "shares_outstanding must be positive"),
            domain_check(p < 0.0, "price must be non-negative"),
        )
        if bad_shares is None:
            new_price = p + change / n
            per_share_change = change / n
        if bad_shares is None and debt_increase is not None:
            dd = _scalar(debt_increase, "debt_increase")
            pb = (
                new_price
                if buyback_price is None
                else _scalar(buyback_price, "buyback_price")
            )
            per_share_change = new_price = nan
            if domain_check(pb <= 0.0, "buyback_price must be positive") is None:
                left = n - dd / pb
                if (
                    domain_check(
                        left <= 0.0,
                        "debt_increase must leave shares outstanding after the buyback",
                    )
                    is None
                ):
                    shares_after = left
                    new_price = (p * n + change - dd) / shares_after
                    per_share_change = new_price - p
    return RecapitalizationResult(
        annual_savings=savings,
        firm_value_change=change,
        new_firm_value=v + change,
        value_per_share_change=per_share_change,
        new_value_per_share=new_price,
        shares_after_buyback=shares_after,
    )
