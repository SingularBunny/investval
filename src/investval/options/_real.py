r"""Real options: delay, expansion, abandonment, flexibility (book ch. 28-29).

Discounted cash flow valuation treats a project's expected cash flows as
fixed. Many investments carry rights that let the owner react to what
happens later, and those rights have the payoff of an option on the
present value of the project's cash flows:

* the **option to delay** a project the firm has exclusive rights to (a
  patent, an undeveloped oil reserve, undeveloped land) is a call with the
  investment as strike and the life of the rights as maturity; the cash
  flows lost by waiting act as a dividend yield (ch. 28);
* the **option to expand** into a follow-on project is a call on that
  project (ch. 29), and a firm's financial flexibility is a call on
  unexpected reinvestment needs;
* the **option to abandon** a project for its salvage value is a put
  (ch. 29).

Each valuation function returns a :class:`RealOptionResult` with the
option-pricing inputs it used, so the mapping from the project to the
option is visible. Black-Scholes is the default; ``method="binomial"``
values the same option in a tree, with early exercise if wanted.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._typing import FloatLike
from .._validation import (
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
from ..dcf import DCFResult, discount_cash_flows
from ..tvm import annuity_present_value
from ._binomial import _check_n_steps, _prepare_lattice_inputs, _run
from ._pricing import _align_pandas, black_scholes, black_scholes_call, capped_call

__all__ = [
    "ExerciseScheduleResult",
    "FinancialFlexibilityInputsResult",
    "FinancialFlexibilityResult",
    "PatentFirmResult",
    "RealOptionResult",
    "ResourceFirmResult",
    "cash_flow_yield",
    "cost_of_delay",
    "delay_exercise_schedule",
    "financial_flexibility_inputs",
    "financial_flexibility_value",
    "firm_value_with_patents",
    "future_research_value",
    "natural_resource_firm_value",
    "option_to_abandon",
    "option_to_delay",
    "option_to_expand",
    "patent_value",
    "product_volatility",
    "reserve_life",
    "undeveloped_reserve_value",
    "value_per_dollar_invested",
]

_METHODS = ("black-scholes", "binomial")

_REFERENCE_28 = (
    "A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 28, "
    '"The option to delay and valuation implications".'
)


@dataclass(frozen=True, repr=False)
class RealOptionResult(Result):
    r"""A real option valued with an option pricing model, and its inputs.

    Fields are floats for scalar inputs and arrays or pandas objects (with
    the labels of the inputs) otherwise.

    Attributes
    ----------
    value : float, ndarray or pandas object
        Value of the option.
    underlying : float, ndarray or pandas object
        Value of the underlying asset, :math:`S`: the present value of the
        expected cash flows from taking the project today.
    strike : float, ndarray or pandas object
        Exercise price, :math:`K`: the investment needed to take the project
        (calls) or the salvage value received on abandonment (puts).
    maturity : float, ndarray or pandas object
        Life of the option in years, :math:`t`.
    volatility : float, ndarray or pandas object
        Standard deviation of the log value of the underlying,
        :math:`\sigma`.
    riskfree_rate : float, ndarray or pandas object
        Riskless rate for the life of the option, :math:`r`.
    dividend_yield : float, ndarray or pandas object
        Cost of delay or other leakage of value, :math:`y`.
    exercise_value : float, ndarray or pandas object
        Value of exercising today: the net present value of the project,
        :math:`S - K`, for calls (with a cap, :math:`\min(S, cap) - K`);
        :math:`K - S` for puts.
    time_premium : float, ndarray or pandas object
        ``value - max(exercise_value, 0)``: what waiting adds. Where it is
        positive the right is worth more alive than exercised.
    d1, d2, n_d1, n_d2 : float, ndarray or pandas object
        :math:`d_1, d_2, N(d_1), N(d_2)` of the Black-Scholes model (``nan``
        for the binomial method). The book calls :math:`N(d_1)` the delta
        and :math:`N(d_2)` the risk-neutral probability that the project
        will be viable at expiration.
    kind : str
        ``"call"`` or ``"put"``.
    method : str
        ``"black-scholes"`` or ``"binomial"``.
    """

    value: Any
    underlying: Any
    strike: Any
    maturity: Any
    volatility: Any
    riskfree_rate: Any
    dividend_yield: Any
    exercise_value: Any
    time_premium: Any
    d1: Any
    d2: Any
    n_d1: Any
    n_d2: Any
    kind: str
    method: str


def _real_option(
    underlying: Any,
    strike: Any,
    maturity: Any,
    volatility: Any,
    riskfree_rate: Any,
    dividend_yield: Any,
    *,
    kind: str,
    method: str,
    n_steps: int | None,
    style: str,
    tree: str,
    compounding: str,
    cap: Any = None,
) -> RealOptionResult:
    check_option(method, "method", _METHODS)
    (
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        cap,
    ) = _align_pandas(
        underlying, strike, maturity, volatility, riskfree_rate, dividend_yield, cap
    )
    if method == "black-scholes":
        if n_steps is not None:
            raise ValueError("n_steps applies only to method='binomial'")
        if style != "european":
            raise ValueError(
                "style='american' needs method='binomial'; Black-Scholes values "
                "European options"
            )
        if tree != "jarrow-rudd" or compounding != "continuous":
            raise ValueError("tree and compounding apply only to method='binomial'")
        details = black_scholes(
            underlying,
            strike,
            maturity,
            volatility,
            riskfree_rate,
            dividend_yield,
            kind=kind,
        )
        value = details.value
        if cap is not None:
            value = capped_call(
                underlying,
                strike,
                cap,
                maturity,
                volatility,
                riskfree_rate,
                dividend_yield,
            )
        d1, d2, n_d1, n_d2 = details.d1, details.d2, details.n_d1, details.n_d2
    else:
        if n_steps is None:
            raise ValueError("method='binomial' needs n_steps")
        n = _check_n_steps(n_steps)
        inputs, mask, schedule = _prepare_lattice_inputs(
            underlying,
            strike,
            maturity,
            volatility,
            riskfree_rate,
            dividend_yield,
            kind=kind,
            style=style,
            tree=tree,
            compounding=compounding,
            dividends=None,
            dividend_times=None,
        )
        cap_prepared = None
        if cap is not None:
            (cap_prepared,) = prepare(cap)
            mask = combine_masks(
                mask,
                domain_check(
                    cap_prepared < inputs[1], "cap must not be below the strike"
                ),
            )
        lattice, mask, shape = _run(
            inputs,
            mask,
            n,
            schedule,
            kind=kind,
            style=style,
            tree=tree,
            compounding=compounding,
            cap=cap_prepared,
        )
        labelled = (*inputs, cap_prepared) if cap is not None else inputs
        value = finalize(
            apply_mask(wrap_like(lattice.values.reshape(shape), *labelled), mask)
        )
        d1 = d2 = n_d1 = n_d2 = finalize(value * np.nan)
    s, k, t, sigma, r, y = prepare(
        underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
    )
    with np.errstate(invalid="ignore"):
        if kind == "call":
            capped = s if cap is None else np.minimum(s, prepare(cap)[0])
            exercise = capped - k
        else:
            exercise = k - s
        premium = value - np.maximum(exercise, 0.0)
    return RealOptionResult(
        value=value,
        underlying=finalize(s),
        strike=finalize(k),
        maturity=finalize(t),
        volatility=finalize(sigma),
        riskfree_rate=finalize(r),
        dividend_yield=finalize(y),
        exercise_value=finalize(exercise),
        time_premium=finalize(premium),
        d1=d1,
        d2=d2,
        n_d1=n_d1,
        n_d2=n_d2,
        kind=kind,
        method=method,
    )


# ---------------------------------------------------------------------------
# Cost of delay
# ---------------------------------------------------------------------------


def cost_of_delay(n_years: FloatLike) -> Any:
    r"""Annual cost of delay when value-creating cash flows are spread evenly.

    Rights to a project expire after :math:`n` years, and the excess returns
    that make the project valuable vanish with them; each year of waiting
    gives up one year of those cash flows (ch. 28):

    .. math::

        y = \frac{1}{n}.

    It rises as the rights age: :math:`1/19` in the second year of a
    20-year right, :math:`1/18` in the third, and so on.

    Parameters
    ----------
    n_years : float, array_like or pandas object
        Remaining life of the rights (or of the project) in years.

    Returns
    -------
    float, ndarray or pandas object
        Cost of delay, used as the dividend yield of the option.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if ``n_years`` is not
        positive.

    See Also
    --------
    cash_flow_yield : The cost of delay for uneven cash flows.
    option_to_delay : Uses ``1 / maturity`` by default.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Cost of delay".

    Examples
    --------
    >>> from investval.options import cost_of_delay
    >>> cost_of_delay(20)
    0.05
    """
    (n,) = prepare(n_years)
    mask = domain_check(n <= 0.0, "n_years must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 1.0 / n
    return finalize(apply_mask(result, mask))


def cash_flow_yield(next_cash_flow: FloatLike, present_value: FloatLike) -> Any:
    r"""Next period's cash flow as a fraction of today's present value.

    The general cost of delay when cash flows are uneven (ch. 28): the cash
    flow given up by waiting one more period, divided by the present value
    of all the cash flows today. The same ratio is the dividend yield of an
    undeveloped natural resource reserve (net production revenue over the
    value of the reserve).

    Parameters
    ----------
    next_cash_flow : float, array_like or pandas object
        Cash flow expected in the next period if the project is taken now.
    present_value : float, array_like or pandas object
        Present value of the project's cash flows today; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        :math:`CF_{next} / PV_{today}`.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if ``present_value``
        is not positive.

    See Also
    --------
    cost_of_delay : The special case of evenly spread cash flows.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Cost of delay" and "Inputs for valuing natural resource
       options".

    Examples
    --------
    >>> from investval.options import cash_flow_yield
    >>> cash_flow_yield(5.0, 100.0)
    0.05
    """
    cf, pv = prepare(next_cash_flow, present_value)
    mask = domain_check(pv <= 0.0, "present_value must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = cf / pv
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Option to delay, patents
# ---------------------------------------------------------------------------


def _default_delay_cost(maturity: Any) -> Any:
    (t,) = prepare(maturity)
    mask = domain_check(t <= 0.0, "maturity must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 1.0 / t
    return finalize(apply_mask(y, mask))


def option_to_delay(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike | None = None,
    *,
    method: str = "black-scholes",
    n_steps: int | None = None,
    style: str = "european",
    tree: str = "jarrow-rudd",
    compounding: str = "continuous",
) -> RealOptionResult:
    r"""Value of the exclusive right to delay a project, as a call option.

    If a firm alone can take a project during the next :math:`n` years, it
    invests only when the present value of the cash flows :math:`V` exceeds
    the investment :math:`X`; the payoff :math:`\max(V - X, 0)` is that of a
    call (ch. 28). Inputs: :math:`S` = present value of the expected cash
    flows from taking the project today; :math:`K` = the investment;
    :math:`t` = life of the rights; :math:`\sigma` = standard deviation of
    the present value (from simulation, past projects or firms in the
    business); :math:`y` = cost of delay.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Present value of the project's expected cash flows today, :math:`S`.
    strike : float, array_like or pandas object
        Investment needed to take the project today, :math:`K`.
    maturity : float, array_like or pandas object
        Life of the exclusive rights in years, :math:`t`.
    volatility : float, array_like or pandas object
        Standard deviation of the log present value, :math:`\sigma`.
    riskfree_rate : float, array_like or pandas object
        Riskless rate matching the life of the option.
    dividend_yield : float, array_like or pandas object, optional
        Annual cost of delay. ``None`` (default) uses the book's convention
        for cash flows spread evenly over the life of the rights,
        :math:`1/t`; pass :func:`cash_flow_yield` for uneven cash flows.
    method : {"black-scholes", "binomial"}, default "black-scholes"
        Option pricing model.
    n_steps : int, optional
        Number of periods of the binomial tree (required for
        ``method="binomial"``).
    style : {"european", "american"}, default "european"
        With the binomial method, ``"american"`` allows investing at any
        node (real options are often exercised early).
    tree : {"jarrow-rudd", "cox-ross-rubinstein"}, default "jarrow-rudd"
        Binomial moves (see :func:`binomial_moves`).
    compounding : {"continuous", "discrete"}, default "continuous"
        Compounding of the riskless rate in the binomial tree.

    Returns
    -------
    RealOptionResult
        Value, the inputs used, the NPV of investing today
        (``exercise_value``) and the time premium.

    Raises
    ------
    ValueError
        For unknown option strings or options that do not apply to the
        method, and, under the default ``invalid="raise"`` policy, for a
        non-positive maturity or the domain errors of the pricing model.

    See Also
    --------
    patent_value : The option to delay for a patent.
    undeveloped_reserve_value : The option to delay for a natural resource.
    delay_exercise_schedule : When to stop waiting.

    Notes
    -----
    The book's model assumes the investment is fixed in present value
    terms, so all uncertainty sits in :math:`S`; when the investment is
    uncertain as well, :func:`exchange_option` values the right to swap
    one for the other.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Valuing the option to delay a project".

    Examples
    --------
    Exclusive rights to a new product (book illustration 28.1): the
    product would generate $10 million a year for five years, worth $33.5
    million at 15 %, against an investment of $50 million (NPV -$16.5
    million); the standard deviation of the present value is 42 %, the
    rights last five years and the riskless rate is 5 %:

    >>> from investval import tvm
    >>> from investval.options import option_to_delay
    >>> pv = tvm.annuity_present_value(10.0, 0.15, 5)
    >>> res = option_to_delay(pv, 50.0, 5.0, 0.42, 0.05)
    >>> round(res.value, 3), round(res.dividend_yield, 2), round(res.n_d2, 4)
    (1.019, 0.2, 0.0451)
    """
    if dividend_yield is None:
        dividend_yield = _default_delay_cost(maturity)
    return _real_option(
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        kind="call",
        method=method,
        n_steps=n_steps,
        style=style,
        tree=tree,
        compounding=compounding,
    )


def patent_value(
    underlying: FloatLike,
    strike: FloatLike,
    patent_life: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    *,
    method: str = "black-scholes",
    n_steps: int | None = None,
    style: str = "european",
    tree: str = "jarrow-rudd",
    compounding: str = "continuous",
) -> RealOptionResult:
    r"""Value of a product patent as an option to delay development.

    A patent gives the exclusive right to develop and sell a product: the
    firm develops it when the present value of the cash flows :math:`V`
    exceeds the cost of development :math:`I`, so the patent pays
    :math:`\max(V - I, 0)` (ch. 28). Excess returns are assumed to end with
    the patent, so each year of delay costs one year of protected cash
    flows: :math:`y = 1/\text{patent life}`.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Present value of the cash flows from introducing the product today.
    strike : float, array_like or pandas object
        Present value of the cost of developing the product for commercial
        use today.
    patent_life : float, array_like or pandas object
        Remaining life of the patent in years.
    volatility : float, array_like or pandas object
        Standard deviation of the log present value; the book uses the
        average standard deviation of firm value in the industry.
    riskfree_rate : float, array_like or pandas object
        Riskless rate for the life of the patent.
    method : {"black-scholes", "binomial"}, default "black-scholes"
        Option pricing model.
    n_steps : int, optional
        Binomial periods (required for ``method="binomial"``).
    style : {"european", "american"}, default "european"
        Binomial exercise style.
    tree : {"jarrow-rudd", "cox-ross-rubinstein"}, default "jarrow-rudd"
        Binomial moves.
    compounding : {"continuous", "discrete"}, default "continuous"
        Binomial compounding of the riskless rate.

    Returns
    -------
    RealOptionResult
        Value of the patent, the inputs, its NPV if developed today and the
        time premium.

    Raises
    ------
    ValueError
        As for :func:`option_to_delay`.

    See Also
    --------
    option_to_delay : The general option to delay.
    delay_exercise_schedule : Patent value against NPV as the patent ages.
    firm_value_with_patents : Adds patents to the value of a firm.

    Notes
    -----
    Competition shortens the effective life: if a rival product is expected
    sooner than the patent expires, use the time to its approval as the
    patent life (ch. 28, box "Competitive pressure and option value").

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Valuing a patent".

    Examples
    --------
    Biogen's patent on Avonex in 1997 (book illustration 28.2): PV of the
    cash flows $3,422 million, development cost $2,875 million, 17 years of
    patent life, variance 0.224, Treasury bond rate 6.7 %:

    >>> import math
    >>> from investval.options import patent_value
    >>> res = patent_value(3422.0, 2875.0, 17.0, math.sqrt(0.224), 0.067)
    >>> round(res.value), round(res.exercise_value), round(res.time_premium)
    (907, 547, 360)
    """
    return option_to_delay(
        underlying,
        strike,
        patent_life,
        volatility,
        riskfree_rate,
        None,
        method=method,
        n_steps=n_steps,
        style=style,
        tree=tree,
        compounding=compounding,
    )


@dataclass(frozen=True, repr=False)
class ExerciseScheduleResult(Result):
    """Value of an option to delay against its NPV as the rights age.

    Attributes
    ----------
    exercise_time : float
        Remaining life, in years, at which the option to wait is first worth
        no more than investing (the NPV): the time to develop the product.
        ``nan`` if waiting stays more valuable until the rights expire.
    schedule : pandas.DataFrame
        One row per remaining life (index ``years_remaining``) with the
        columns ``option_value``, ``exercise_value`` (NPV of investing) and
        ``cost_of_delay`` (``1 / years_remaining``).
    """

    exercise_time: float
    schedule: pd.DataFrame


def delay_exercise_schedule(
    underlying: float,
    strike: float,
    maturity: float,
    volatility: float,
    riskfree_rate: float,
) -> ExerciseScheduleResult:
    r"""Option value against NPV as the rights to a project run out.

    Keeping everything but the remaining life constant, the cost of delay
    :math:`1/n` rises and the option to wait loses value each year; once it
    falls below the NPV of investing, the right should be exercised (the
    book's figure 28.4 for the Avonex patent).

    Parameters
    ----------
    underlying : float
        Present value of the project's cash flows today.
    strike : float
        Investment needed to take the project.
    maturity : float
        Current remaining life of the rights in years; the schedule steps
        down one year at a time.
    volatility : float
        Standard deviation of the log present value.
    riskfree_rate : float
        Riskless rate.

    Returns
    -------
    ExerciseScheduleResult
        The year in which to invest and the table behind it.

    Raises
    ------
    ValueError
        If an input is not a scalar, and, under the default
        ``invalid="raise"`` policy, for the domain errors of the
        Black-Scholes model or a non-positive maturity.

    See Also
    --------
    patent_value : The value at the current remaining life.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Valuing a patent", figure 28.4.

    Examples
    --------
    >>> import math
    >>> from investval.options import delay_exercise_schedule
    >>> res = delay_exercise_schedule(3422.0, 2875.0, 17.0, math.sqrt(0.224), 0.067)
    >>> res.exercise_time
    8.0
    >>> res.schedule.loc[[17, 9, 8], "option_value"].round(1)
    years_remaining
    17.0    906.9
    9.0     590.0
    8.0     533.3
    Name: option_value, dtype: float64
    """
    for name, x in (
        ("underlying", underlying),
        ("strike", strike),
        ("maturity", maturity),
        ("volatility", volatility),
        ("riskfree_rate", riskfree_rate),
    ):
        if is_pandas(x) or np.ndim(x) != 0:
            raise ValueError(
                f"delay_exercise_schedule takes scalar inputs; {name} is not"
            )
    t = float(maturity)
    domain_check(t <= 0.0, "maturity must be positive")
    years = np.arange(t, 0.0, -1.0) if t > 0.0 else np.array([np.nan])
    with np.errstate(divide="ignore", invalid="ignore"):
        delay = 1.0 / years
    values = np.asarray(
        black_scholes_call(underlying, strike, years, volatility, riskfree_rate, delay),
        dtype=np.float64,
    )
    npv = float(underlying) - float(strike)
    schedule = pd.DataFrame(
        {
            "option_value": values,
            "exercise_value": np.full(years.shape, npv),
            "cost_of_delay": delay,
        },
        index=pd.Index(years, name="years_remaining"),
    )
    exercise = np.flatnonzero(values <= npv)
    when = float(years[exercise[0]]) if exercise.size else float("nan")
    return ExerciseScheduleResult(exercise_time=when, schedule=schedule)


# ---------------------------------------------------------------------------
# Firms with patents
# ---------------------------------------------------------------------------


def value_per_dollar_invested(roc: FloatLike, cost_of_capital: FloatLike) -> Any:
    r"""Value created by each dollar invested at a perpetual excess return.

    A dollar earning a return on capital above the cost of capital forever
    is worth (ch. 28, footnote to illustration 28.3)

    .. math::

        1 + \frac{ROC - k_c}{k_c},

    the book's way of anchoring the value of patents generated per dollar
    of research.

    Parameters
    ----------
    roc : float, array_like or pandas object
        Return on capital earned on the investments.
    cost_of_capital : float, array_like or pandas object
        Cost of capital in perpetuity; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Value per dollar invested.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, if the cost of capital
        is not positive.

    See Also
    --------
    future_research_value : Uses the value per dollar of research.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Valuing a firm with patents", illustration 28.3, footnote.

    Examples
    --------
    >>> from investval.options import value_per_dollar_invested
    >>> round(value_per_dollar_invested(0.15, 0.10), 2)
    1.5
    """
    roc_, kc = prepare(roc, cost_of_capital)
    mask = domain_check(kc <= 0.0, "cost_of_capital must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 1.0 + (roc_ - kc) / kc
    return finalize(apply_mask(result, mask))


def future_research_value(
    base_research_spending: float,
    growth: float,
    value_per_dollar: float,
    discount_rate: float,
    *,
    n_years: int,
) -> DCFResult:
    r"""Present value of the excess value created by future research.

    A firm that keeps spending on research creates patents; if each dollar
    of research creates more than a dollar of patent value (valued as
    options), research adds value (ch. 28):

    .. math::

        \sum_{t=1}^{n} \frac{\text{patent value}_t - \text{R\&D}_t}{(1+r)^t},
        \qquad \text{R\&D}_t = \text{R\&D}_0 (1 + g)^t,
        \qquad \text{patent value}_t = v \cdot \text{R\&D}_t.

    After ``n_years`` research is assumed to break even (one dollar of
    patents per dollar spent) and adds nothing.

    Parameters
    ----------
    base_research_spending : float
        Research spending of the last year, :math:`\text{R\&D}_0`.
    growth : float
        Annual growth of research spending over the next ``n_years``.
    value_per_dollar : float
        Patent value created per dollar of research, :math:`v` (see
        :func:`value_per_dollar_invested`).
    discount_rate : float
        Cost of capital for this risky component.
    n_years : int
        Years during which research creates excess value.

    Returns
    -------
    DCFResult
        ``value`` is the present value of the excess value; the projection
        has the columns ``research_spending``, ``patent_value`` and
        ``excess_value`` before the discounting columns.

    Raises
    ------
    TypeError
        If ``n_years`` is not an integer.
    ValueError
        If ``n_years`` is not positive, and, under the default
        ``invalid="raise"`` policy, if the discount rate is not above -100 %.

    See Also
    --------
    firm_value_with_patents : Combines this with the other components.
    investval.dcf.discount_cash_flows : The discounting engine.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Valuing a firm with patents", illustration 28.3.

    Examples
    --------
    Biogen (book illustration 28.3): $100 million of R&D growing 20 % a
    year for ten years, $1.25 of patents per dollar, a 15 % cost of
    capital:

    >>> from investval.options import future_research_value
    >>> res = future_research_value(100.0, 0.20, 1.25, 0.15, n_years=10)
    >>> round(res.value, 2)
    318.3
    """
    if isinstance(n_years, bool) or not isinstance(n_years, numbers.Integral):
        raise TypeError(f"n_years must be an integer; got {n_years!r}")
    if n_years < 1:
        raise ValueError(f"n_years must be at least 1; got {n_years}")
    rate = float(discount_rate)
    mask = domain_check(rate <= -1.0, "discount_rate must be greater than -1 (-100 %)")
    years = np.arange(1, n_years + 1)
    spending = float(base_research_spending) * (1.0 + float(growth)) ** years
    patents = float(value_per_dollar) * spending
    excess = patents - spending
    if mask is not None:
        rate = float("nan")
    return discount_cash_flows(
        excess,
        rate,
        columns={
            "research_spending": spending,
            "patent_value": patents,
            "excess_value": excess,
        },
    )


@dataclass(frozen=True, repr=False)
class PatentFirmResult(Result):
    """Value of a firm whose value comes from patents.

    Attributes
    ----------
    value : float, ndarray or pandas object
        Value of the firm: commercial products + existing patents + excess
        value of future research.
    commercial_value : float, ndarray or pandas object
        Discounted cash flow value of the products already commercialised.
    patents_value : float, ndarray or pandas object
        Value of the patents not yet commercialised, as options.
    research_value : float, ndarray or pandas object
        Value of the patents future research will create, net of its cost.
    equity_value : float, ndarray or pandas object
        ``value - debt + cash``.
    value_per_share : float, ndarray or pandas object
        Equity value per share; ``nan`` without ``shares_outstanding``.
    """

    value: Any
    commercial_value: Any
    patents_value: Any
    research_value: Any
    equity_value: Any
    value_per_share: Any


def firm_value_with_patents(
    commercial_value: FloatLike,
    patents_value: FloatLike,
    research_value: FloatLike,
    *,
    debt: FloatLike = 0.0,
    cash: FloatLike = 0.0,
    shares_outstanding: FloatLike | None = None,
) -> PatentFirmResult:
    r"""Value of a firm as products in use, patents as options and future research.

    The book splits a patent-based firm into three components (ch. 28):

    .. math::

        V = \text{commercial products} + \text{existing patents}
        + (\text{new patents} - \text{cost of obtaining them}).

    Parameters
    ----------
    commercial_value : float, array_like or pandas object
        Discounted cash flow value of the products already commercialised.
    patents_value : float, array_like or pandas object
        Value of the existing patents, each valued as an option (sum
        several :func:`patent_value` results).
    research_value : float, array_like or pandas object
        Excess value of future research (:func:`future_research_value`);
        zero when research only breaks even.
    debt : float, array_like or pandas object, default 0.0
        Debt outstanding, subtracted to get equity.
    cash : float, array_like or pandas object, default 0.0
        Cash and marketable securities, added to get equity.
    shares_outstanding : float, array_like or pandas object, optional
        Shares outstanding for the value per share.

    Returns
    -------
    PatentFirmResult
        Firm value, its components, equity and value per share.

    See Also
    --------
    patent_value : Value of one patent.
    future_research_value : Value of future research.

    Notes
    -----
    The approach needs patent-level information usually available only to
    insiders; the book recommends it for small firms with one or two
    patents and few assets in place, and a DCF valuation for large firms
    with dozens of patents.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Valuing a firm with patents".

    Examples
    --------
    Biogen in 1997 (book illustration 28.3): licence income worth $397.13
    million, Avonex worth $907 million, future research worth $318.30
    million, no debt, 35.5 million shares:

    >>> from investval.options import firm_value_with_patents
    >>> res = firm_value_with_patents(397.13, 907.0, 318.30, shares_outstanding=35.5)
    >>> round(res.value, 2), round(res.value_per_share, 2)
    (1622.43, 45.7)
    """
    c, p, rv, d, ch = prepare(
        commercial_value, patents_value, research_value, debt, cash
    )
    value = c + p + rv
    equity = value - d + ch
    if shares_outstanding is None:
        per_share = equity * np.nan
    else:
        (n,) = prepare(shares_outstanding)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_share = equity / n
    return PatentFirmResult(
        value=finalize(value),
        commercial_value=finalize(c),
        patents_value=finalize(p),
        research_value=finalize(rv),
        equity_value=finalize(equity),
        value_per_share=finalize(per_share),
    )


# ---------------------------------------------------------------------------
# Natural resources
# ---------------------------------------------------------------------------


def reserve_life(reserves: FloatLike, annual_production: FloatLike) -> Any:
    """Years until a reserve is exhausted at the current rate of production.

    One of the book's two ways to set the life of a natural resource option
    when the rights do not expire at a fixed date (ch. 28).

    Parameters
    ----------
    reserves : float, array_like or pandas object
        Estimated reserves, in units of the resource.
    annual_production : float, array_like or pandas object
        Production per year in the same units; must be positive.

    Returns
    -------
    float, ndarray or pandas object
        ``reserves / annual_production``.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, for negative reserves
        or a non-positive production rate.

    See Also
    --------
    undeveloped_reserve_value : Uses the life as the option's maturity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Inputs for valuing natural resource options".

    Examples
    --------
    A gold mine with 3 million ounces producing 150,000 ounces a year:

    >>> from investval.options import reserve_life
    >>> reserve_life(3_000_000, 150_000)
    20.0
    """
    q, p = prepare(reserves, annual_production)
    mask = combine_masks(
        domain_check(q < 0.0, "reserves must be non-negative"),
        domain_check(p <= 0.0, "annual_production must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = q / p
    return finalize(apply_mask(result, mask))


def product_volatility(
    volatility_a: FloatLike, volatility_b: FloatLike, correlation: FloatLike
) -> Any:
    r"""Standard deviation of the log of a product of two uncertain factors.

    The value of a reserve is price times quantity; when both are
    uncertain, the book's first remedy is to combine the two variances into
    the variance of the value (ch. 28, box "Multiple sources of
    uncertainty"). For lognormal factors

    .. math::

        \sigma^2 = \sigma_a^2 + \sigma_b^2 + 2 \rho \sigma_a \sigma_b.

    Parameters
    ----------
    volatility_a, volatility_b : float, array_like or pandas object
        Standard deviations of the log of each factor (for example the
        price of oil and the size of the reserve).
    correlation : float, array_like or pandas object
        Correlation between the two log factors, in [-1, 1].

    Returns
    -------
    float, ndarray or pandas object
        Standard deviation of the log of the product.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, for a negative
        volatility or a correlation outside [-1, 1].

    See Also
    --------
    exchange_option : A rainbow option, the book's second remedy, keeps
        the sources of uncertainty apart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, box "Multiple sources of uncertainty".

    Examples
    --------
    >>> from investval.options import product_volatility
    >>> round(product_volatility(0.20, 0.10, 0.0), 4)
    0.2236
    """
    a, b, rho = prepare(volatility_a, volatility_b, correlation)
    mask = combine_masks(
        domain_check((a < 0.0) | (b < 0.0), "volatilities must be non-negative"),
        domain_check((rho < -1.0) | (rho > 1.0), "correlation must be in [-1, 1]"),
    )
    with np.errstate(invalid="ignore"):
        result = np.sqrt(a**2 + b**2 + 2.0 * rho * a * b)
    return finalize(apply_mask(result, mask))


def undeveloped_reserve_value(
    reserves: FloatLike,
    unit_value: FloatLike,
    development_cost: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike,
    *,
    development_lag: FloatLike = 0.0,
    method: str = "black-scholes",
    n_steps: int | None = None,
    style: str = "european",
    tree: str = "jarrow-rudd",
    compounding: str = "continuous",
) -> RealOptionResult:
    r"""Value of an undeveloped natural resource reserve as a call option.

    The owner develops the reserve when the value of the resource :math:`V`
    exceeds the cost of development :math:`X`, so the reserve pays
    :math:`\max(V - X, 0)` (ch. 28). The value of the reserve is the
    quantity times the marginal value per unit (price less variable cost);
    since production starts only after a development lag, the book reduces
    it by the cash flows lost during the lag:

    .. math::

        S = \frac{Q \times (P - c)}{(1 + y)^{\text{lag}}},

    where :math:`y`, the net production revenue as a fraction of the value
    of the reserve, is also the dividend yield of the option.

    Parameters
    ----------
    reserves : float, array_like or pandas object
        Estimated quantity of the resource, :math:`Q`.
    unit_value : float, array_like or pandas object
        Marginal value per unit today, :math:`P - c` (price less variable
        production cost); the book holds its present value constant over
        the life of the reserve.
    development_cost : float, array_like or pandas object
        Cost of developing the reserve today, the strike.
    maturity : float, array_like or pandas object
        Life of the rights in years, or the life of the reserve (see
        :func:`reserve_life`).
    volatility : float, array_like or pandas object
        Standard deviation of the log value of the reserve; with a known
        quantity, the volatility of the commodity price.
    riskfree_rate : float, array_like or pandas object
        Riskless rate for the life of the option.
    dividend_yield : float, array_like or pandas object
        Net production revenue as a fraction of the value of the reserve:
        the cost of delay.
    development_lag : float, array_like or pandas object, default 0.0
        Years between the decision to develop and production.
    method : {"black-scholes", "binomial"}, default "black-scholes"
        Option pricing model.
    n_steps : int, optional
        Binomial periods (required for ``method="binomial"``).
    style : {"european", "american"}, default "european"
        Binomial exercise style.
    tree : {"jarrow-rudd", "cox-ross-rubinstein"}, default "jarrow-rudd"
        Binomial moves.
    compounding : {"continuous", "discrete"}, default "continuous"
        Binomial compounding of the riskless rate.

    Returns
    -------
    RealOptionResult
        Value of the undeveloped reserve and the inputs (``underlying`` is
        the lag-adjusted value of the reserve).

    Raises
    ------
    ValueError
        As for :func:`option_to_delay`, and for negative reserves or a
        negative lag.

    See Also
    --------
    natural_resource_firm_value : Adds developed reserves and debt.
    product_volatility : Combines price and quantity uncertainty.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Valuing natural resource options".
    .. [2] D. Siegel, J. Smith and J. Paddock, "Valuing offshore oil
       properties with option pricing models", in *The New Corporate
       Finance* (McGraw-Hill, 1993).

    Examples
    --------
    An offshore oil reserve (book illustration 28.4): 50 million barrels,
    $12 of marginal value a barrel, a two-year development lag, net
    production revenue of 5 % a year, development cost $600 million, 20
    years of rights, variance of the oil price 0.03, riskless rate 8 %:

    >>> import math
    >>> from investval.options import undeveloped_reserve_value
    >>> res = undeveloped_reserve_value(
    ...     50.0, 12.0, 600.0, 20.0, math.sqrt(0.03), 0.08, 0.05, development_lag=2.0
    ... )
    >>> round(res.underlying, 2), round(res.value, 1)
    (544.22, 97.1)
    """
    q, v, lag, y = prepare(reserves, unit_value, development_lag, dividend_yield)
    mask = combine_masks(
        domain_check(q < 0.0, "reserves must be non-negative"),
        domain_check(lag < 0.0, "development_lag must be non-negative"),
    )
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        underlying = apply_mask(q * v / (1.0 + y) ** lag, mask)
    return _real_option(
        finalize(underlying),
        development_cost,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        kind="call",
        method=method,
        n_steps=n_steps,
        style=style,
        tree=tree,
        compounding=compounding,
    )


@dataclass(frozen=True, repr=False)
class ResourceFirmResult(Result):
    """Value of a natural resource firm: undeveloped plus developed reserves.

    Attributes
    ----------
    value : float, ndarray or pandas object
        Value of the firm.
    undeveloped_value : float, ndarray or pandas object
        Value of the undeveloped reserves as an option.
    developed_value : float, ndarray or pandas object
        Present value of the cash flows of the developed reserves.
    equity_value : float, ndarray or pandas object
        ``value - debt``.
    value_per_share : float, ndarray or pandas object
        Equity per share; ``nan`` without ``shares_outstanding``.
    """

    value: Any
    undeveloped_value: Any
    developed_value: Any
    equity_value: Any
    value_per_share: Any


def natural_resource_firm_value(
    undeveloped_value: FloatLike,
    developed_cash_flow: FloatLike,
    developed_life: FloatLike,
    cost_of_capital: FloatLike,
    *,
    debt: FloatLike = 0.0,
    shares_outstanding: FloatLike | None = None,
) -> ResourceFirmResult:
    r"""Value of a natural resource firm with developed and undeveloped reserves.

    The undeveloped reserves are valued together as one option (the book's
    approximation for firms with many reserves); the developed reserves
    produce a level cash flow until they run out (ch. 28):

    .. math::

        V = \text{option value of undeveloped reserves}
        + CF \, \frac{1 - (1 + k_c)^{-n}}{k_c}.

    Parameters
    ----------
    undeveloped_value : float, array_like or pandas object
        Value of the undeveloped reserves (the ``value`` of
        :func:`undeveloped_reserve_value`).
    developed_cash_flow : float, array_like or pandas object
        Annual cash flow from the developed reserves.
    developed_life : float, array_like or pandas object
        Remaining life of the developed reserves in years.
    cost_of_capital : float, array_like or pandas object
        Discount rate for the developed reserves' cash flows.
    debt : float, array_like or pandas object, default 0.0
        Debt outstanding.
    shares_outstanding : float, array_like or pandas object, optional
        Shares outstanding for the value per share.

    Returns
    -------
    ResourceFirmResult
        Firm value, its components, equity and value per share.

    See Also
    --------
    undeveloped_reserve_value : The option component.
    investval.tvm.annuity_present_value : The developed component.

    Notes
    -----
    A discounted cash flow valuation at the expected commodity price misses
    the option component, so it undervalues firms with large undeveloped
    reserves of volatile commodities (ch. 28, box "Price volatility and the
    value of natural resource companies").

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 28, "Valuing a firm with undeveloped reserves".

    Examples
    --------
    Gulf Oil in 1984 (book illustration 28.5): undeveloped reserves worth
    $13,306 million as an option; developed reserves yielding $915 million a
    year for ten years at a 12.5 % cost of capital; $9,900 million of debt;
    165.3 million shares:

    >>> from investval.options import natural_resource_firm_value
    >>> res = natural_resource_firm_value(
    ...     13306.0, 915.0, 10, 0.125, debt=9900.0, shares_outstanding=165.3
    ... )
    >>> round(res.developed_value, 2), round(res.value_per_share, 2)
    (5065.83, 51.25)
    """
    u, d = prepare(undeveloped_value, debt)
    developed = annuity_present_value(
        developed_cash_flow, cost_of_capital, developed_life
    )
    value = u + developed
    equity = value - d
    if shares_outstanding is None:
        per_share = equity * np.nan
    else:
        (n,) = prepare(shares_outstanding)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_share = equity / n
    return ResourceFirmResult(
        value=finalize(value),
        undeveloped_value=finalize(u),
        developed_value=finalize(developed),
        equity_value=finalize(equity),
        value_per_share=finalize(per_share),
    )


# ---------------------------------------------------------------------------
# Option to expand, financial flexibility
# ---------------------------------------------------------------------------


def option_to_expand(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    cap: FloatLike | None = None,
    method: str = "black-scholes",
    n_steps: int | None = None,
    style: str = "european",
    tree: str = "jarrow-rudd",
    compounding: str = "continuous",
) -> RealOptionResult:
    r"""Value of the option to expand into a follow-on project, as a call.

    A first investment, even one with a negative NPV, may give the right to
    a later expansion that is undertaken only if its present value then
    exceeds its cost (ch. 29). The expansion is the underlying asset:
    :math:`S` = present value of its cash flows if taken today, :math:`K` =
    its cost, :math:`t` = the window in which the firm must decide, often a
    constraint the firm sets itself.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Present value of the expansion's cash flows if undertaken today.
    strike : float, array_like or pandas object
        Cost of the expansion today.
    maturity : float, array_like or pandas object
        Years until the expansion decision must be made.
    volatility : float, array_like or pandas object
        Standard deviation of the log present value of the expansion
        (simulation, or firms in the target business).
    riskfree_rate : float, array_like or pandas object
        Riskless rate for the life of the option.
    dividend_yield : float, array_like or pandas object, default 0.0
        Cost of waiting, if any (cash flows lost, or costs paid each year
        until the decision).
    cap : float, array_like or pandas object, optional
        Ceiling on the present value of the expansion, for example because
        competition limits the excess returns. Valued as a call spread with
        Black-Scholes and by capping the value on the tree with the
        binomial method (the book's footnote to illustration 29.1).
    method : {"black-scholes", "binomial"}, default "black-scholes"
        Option pricing model.
    n_steps : int, optional
        Binomial periods (required for ``method="binomial"``).
    style : {"european", "american"}, default "european"
        Binomial exercise style.
    tree : {"jarrow-rudd", "cox-ross-rubinstein"}, default "jarrow-rudd"
        Binomial moves.
    compounding : {"continuous", "discrete"}, default "continuous"
        Binomial compounding of the riskless rate; the book's Ambev tree
        uses ``"discrete"``.

    Returns
    -------
    RealOptionResult
        Value of the option and the inputs. Add the value to the NPV of the
        initial project, or to the DCF value of a firm that owns the option.

    Raises
    ------
    ValueError
        As for :func:`option_to_delay`, and if the cap is below the strike.

    See Also
    --------
    capped_call : The call spread behind ``cap``.
    compound_option : An expansion in several stages.

    Notes
    -----
    The book's tests for a valuable expansion option: the first investment
    must be a prerequisite for the expansion, it must give exclusivity (or
    a large competitive advantage) and that advantage must last. Adding the
    option to a DCF value that already assumes high growth counts it twice.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 29, "The option to expand" and "Valuing a firm with the option to
       expand".

    Examples
    --------
    Ambev's US expansion (book illustration 29.1): present value $750
    million, cost $1 billion, a five-year window, standard deviation 35 %,
    riskless rate 5 %; the book's binomial tree:

    >>> from investval.options import option_to_expand
    >>> res = option_to_expand(
    ...     750.0,
    ...     1000.0,
    ...     5.0,
    ...     0.35,
    ...     0.05,
    ...     method="binomial",
    ...     n_steps=5,
    ...     compounding="discrete",
    ... )
    >>> round(res.value)
    203

    Capped at a present value of $2 billion (Black-Scholes):

    >>> round(option_to_expand(750.0, 1000.0, 5.0, 0.35, 0.05, cap=2000.0).value)
    142
    """
    return _real_option(
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        kind="call",
        method=method,
        n_steps=n_steps,
        style=style,
        tree=tree,
        compounding=compounding,
        cap=cap,
    )


@dataclass(frozen=True, repr=False)
class FinancialFlexibilityInputsResult(Result):
    """Inputs for valuing financial flexibility, estimated from history.

    Attributes
    ----------
    reinvestment_needs : float
        Average reinvestment (net capital expenditure plus change in working
        capital) as a fraction of firm value: the underlying, :math:`S`.
    volatility : float
        Sample standard deviation of the log of that fraction.
    internal_funds : float
        Average internal funds as a fraction of firm value: the strike,
        :math:`K`.
    table : pandas.DataFrame
        One row per year with ``reinvestment_ratio``,
        ``log_reinvestment_ratio`` and ``internal_funds_ratio``.
    """

    reinvestment_needs: float
    volatility: float
    internal_funds: float
    table: pd.DataFrame


def financial_flexibility_inputs(
    reinvestment: Sequence[float] | pd.Series,
    firm_value: Sequence[float] | pd.Series,
    internal_funds: Sequence[float] | pd.Series,
) -> FinancialFlexibilityInputsResult:
    """Estimate the option inputs for financial flexibility from a firm's history.

    Following table 29.1 of the book: the underlying is the average of
    reinvestment needs as a fraction of firm value, the variance is that of
    the log of this fraction, and the strike is the average of the internal
    funds (what can be financed without flexibility) as a fraction of firm
    value.

    Parameters
    ----------
    reinvestment : sequence of float or pandas.Series
        Reinvestment needs per year: net capital expenditure plus change in
        non-cash working capital.
    firm_value : sequence of float or pandas.Series
        Market value of the firm in each year.
    internal_funds : sequence of float or pandas.Series
        Funds available without flexibility each year: net income -
        dividends + depreciation for a firm that does not raise external
        capital, or net income + depreciation + normal external financing
        for one that does (the book's Home Depot example uses net income +
        depreciation).

    Returns
    -------
    FinancialFlexibilityInputsResult
        ``reinvestment_needs``, ``volatility``, ``internal_funds`` and the
        yearly table (indexed like a Series input).

    Raises
    ------
    ValueError
        If the sequences differ in length or have fewer than two years, and,
        under the default ``invalid="raise"`` policy, if a reinvestment
        ratio or a firm value is not positive.

    See Also
    --------
    financial_flexibility_value : Values the option.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 29, "The value of financial flexibility", table 29.1.

    Examples
    --------
    >>> from investval.options import financial_flexibility_inputs
    >>> res = financial_flexibility_inputs(
    ...     [10.0, 12.0, 9.0], [100.0, 110.0, 120.0], [6.0, 7.0, 7.5]
    ... )
    >>> round(res.reinvestment_needs, 4), round(res.internal_funds, 4)
    (0.0947, 0.062)
    """
    reinvestment, firm_value, internal_funds = _align_pandas(
        reinvestment, firm_value, internal_funds
    )
    needs, index = as_1d(reinvestment, "reinvestment")
    value, value_index = as_1d(firm_value, "firm_value")
    funds, funds_index = as_1d(internal_funds, "internal_funds")
    if not needs.shape == value.shape == funds.shape:
        raise ValueError(
            "reinvestment, firm_value and internal_funds must have the same length"
        )
    if needs.size < 2:
        raise ValueError("at least two years of data are needed")
    index = next(
        (i for i in (index, value_index, funds_index) if i is not None),
        pd.RangeIndex(1, needs.size + 1, name="period"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = needs / value
        logs = np.log(ratio)
        funds_ratio = funds / value
    mask = combine_masks(
        domain_check(bool(np.any(value <= 0.0)), "firm_value must be positive"),
        domain_check(
            bool(np.any(ratio <= 0.0)),
            "reinvestment needs must be positive to take their logarithm",
        ),
    )
    table = pd.DataFrame(
        {
            "reinvestment_ratio": ratio,
            "log_reinvestment_ratio": logs,
            "internal_funds_ratio": funds_ratio,
        },
        index=index,
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = [
            float(ratio.mean()),
            float(logs.std(ddof=1)),
            float(funds_ratio.mean()),
        ]
    if mask is not None:
        stats = [float("nan")] * 3
    return FinancialFlexibilityInputsResult(
        reinvestment_needs=stats[0],
        volatility=stats[1],
        internal_funds=stats[2],
        table=table,
    )


@dataclass(frozen=True, repr=False)
class FinancialFlexibilityResult(Result):
    r"""Annual value of financial flexibility as a fraction of firm value.

    Attributes
    ----------
    value : float, ndarray or pandas object
        Value of flexibility per year, as a fraction of firm value:
        ``option_value * excess_return_multiple``.
    option_value : float, ndarray or pandas object
        Value of the call on reinvestment needs, as a fraction of firm
        value.
    excess_return_multiple : float, ndarray or pandas object
        ``(roc - cost_of_capital) / cost_of_capital``: the value of the
        excess returns, earned forever, per unit of reinvestment.
    reinvestment_needs, internal_funds, volatility, riskfree_rate : float, ndarray or pandas object
        The option inputs :math:`S`, :math:`K`, :math:`\sigma`, :math:`r`.
    roc, cost_of_capital, maturity : float, ndarray or pandas object
        Return on new projects, cost of capital and life of the option.
    """

    value: Any
    option_value: Any
    excess_return_multiple: Any
    reinvestment_needs: Any
    internal_funds: Any
    volatility: Any
    riskfree_rate: Any
    roc: Any
    cost_of_capital: Any
    maturity: Any


def financial_flexibility_value(
    reinvestment_needs: FloatLike,
    internal_funds: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    roc: FloatLike,
    cost_of_capital: FloatLike,
    *,
    maturity: FloatLike = 1.0,
    max_flexibility: FloatLike | None = None,
) -> FinancialFlexibilityResult:
    r"""Annual value of financial flexibility (excess debt capacity or cash).

    Spare debt capacity and cash let a firm take unexpected high-return
    projects when its reinvestment needs exceed what it can fund internally.
    The book values this as a one-year call on reinvestment needs, both as
    fractions of firm value, and converts it into value with the excess
    return the firm earns on new projects, assumed lost forever if the
    project is passed up (ch. 29):

    .. math::

        \text{value} = C(S, K, t = 1, \sigma, r)
        \times \frac{ROC - k_c}{k_c}.

    Parameters
    ----------
    reinvestment_needs : float, array_like or pandas object
        Expected reinvestment needs as a fraction of firm value, :math:`S`.
    internal_funds : float, array_like or pandas object
        Reinvestment that can be funded without flexibility, as a fraction
        of firm value, :math:`K`.
    volatility : float, array_like or pandas object
        Standard deviation of the log of reinvestment needs (as a fraction
        of firm value).
    riskfree_rate : float, array_like or pandas object
        Riskless rate.
    roc : float, array_like or pandas object
        Return on capital expected on new projects.
    cost_of_capital : float, array_like or pandas object
        Cost of capital; must be positive.
    maturity : float, array_like or pandas object, default 1.0
        Life of the option in years; the book uses one year to get an
        annual value.
    max_flexibility : float, array_like or pandas object, optional
        Ceiling on the flexibility as a fraction of firm value, for example
        the excess debt capacity (optimal less current debt ratio). The
        option becomes a call spread with strikes :math:`K` and
        :math:`K + \text{max\_flexibility}`.

    Returns
    -------
    FinancialFlexibilityResult
        Annual value, option value, multiple and inputs.

    Raises
    ------
    ValueError
        Under the default ``invalid="raise"`` policy, for a non-positive
        cost of capital, a negative ``max_flexibility`` or the domain errors
        of the Black-Scholes model.

    See Also
    --------
    financial_flexibility_inputs : Estimates the inputs from history.

    Notes
    -----
    Flexibility is worth more for firms with high excess returns on
    projects, volatile reinvestment needs, small or volatile internal funds
    and poor access to capital markets. Both assumptions behind the multiple
    (the project is lost forever, excess returns last forever) are strong
    and can overstate the value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 29, "The value of financial flexibility".

    Examples
    --------
    Home Depot in 1999 (book illustration 29.3): reinvestment needs 7.71 %
    of firm value, internal funds 5.82 %, variance 0.05, riskless rate 6 %,
    return on capital 16.37 %, cost of capital 9.51 %:

    >>> import math
    >>> from investval.options import financial_flexibility_value
    >>> res = financial_flexibility_value(
    ...     0.0771, 0.0582, math.sqrt(0.05), 0.06, 0.1637, 0.0951
    ... )
    >>> round(res.option_value, 4), round(res.value, 4)
    (0.0227, 0.0164)
    """
    s, k, sigma, r, roc_, kc, t = prepare(
        reinvestment_needs,
        internal_funds,
        volatility,
        riskfree_rate,
        roc,
        cost_of_capital,
        maturity,
    )
    mask = domain_check(kc <= 0.0, "cost_of_capital must be positive")
    if max_flexibility is None:
        option = black_scholes_call(s, k, t, sigma, r)
    else:
        (m,) = prepare(max_flexibility)
        mask = combine_masks(
            mask, domain_check(m < 0.0, "max_flexibility must be non-negative")
        )
        with np.errstate(invalid="ignore"):
            option = capped_call(s, k, k + np.maximum(m, 0.0), t, sigma, r)
    with np.errstate(divide="ignore", invalid="ignore"):
        multiple = (roc_ - kc) / kc
        value = option * multiple
    return FinancialFlexibilityResult(
        value=finalize(apply_mask(value, mask)),
        option_value=finalize(apply_mask(option, mask)),
        excess_return_multiple=finalize(apply_mask(multiple, mask)),
        reinvestment_needs=finalize(s),
        internal_funds=finalize(k),
        volatility=finalize(sigma),
        riskfree_rate=finalize(r),
        roc=finalize(roc_),
        cost_of_capital=finalize(kc),
        maturity=finalize(t),
    )


# ---------------------------------------------------------------------------
# Option to abandon
# ---------------------------------------------------------------------------


def option_to_abandon(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    method: str = "black-scholes",
    n_steps: int | None = None,
    style: str = "european",
    tree: str = "jarrow-rudd",
    compounding: str = "continuous",
) -> RealOptionResult:
    r"""Value of the option to abandon a project for its salvage value, as a put.

    If the remaining value of a project :math:`V` falls below what the firm
    gets by abandoning it, :math:`L`, the firm abandons and gains
    :math:`L - V`: the payoff of a put (ch. 29). :math:`S` = present value
    of the project's cash flows today, :math:`K` = salvage (abandonment)
    value, :math:`t` = period during which abandonment is possible; for a
    project with a finite life the present value declines as cash flows
    are used up, which the book models as a dividend yield of
    :math:`1/\text{remaining project life}` (see :func:`cost_of_delay`).

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Present value of the project's cash flows today.
    strike : float, array_like or pandas object
        Salvage value received on abandonment.
    maturity : float, array_like or pandas object
        Years during which the project can be abandoned.
    volatility : float, array_like or pandas object
        Standard deviation of the log value of the project.
    riskfree_rate : float, array_like or pandas object
        Riskless rate for the life of the option.
    dividend_yield : float, array_like or pandas object, default 0.0
        Decline of the project's value as its life runs out, typically
        ``1 / remaining project life``.
    method : {"black-scholes", "binomial"}, default "black-scholes"
        Option pricing model.
    n_steps : int, optional
        Binomial periods (required for ``method="binomial"``).
    style : {"european", "american"}, default "european"
        Binomial exercise style; abandonment is usually possible at any
        time.
    tree : {"jarrow-rudd", "cox-ross-rubinstein"}, default "jarrow-rudd"
        Binomial moves.
    compounding : {"continuous", "discrete"}, default "continuous"
        Binomial compounding of the riskless rate.

    Returns
    -------
    RealOptionResult
        Value of the put and the inputs (``exercise_value`` is ``K - S``).

    Raises
    ------
    ValueError
        As for :func:`option_to_delay`.

    See Also
    --------
    black_scholes_put : The pricing model.

    Notes
    -----
    The book warns that salvage values are rarely fixed in advance and can
    change over the project's life, and that abandonment may create costs
    (severance) instead of a salvage value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 29, "The option to abandon".

    Examples
    --------
    Airbus and Lear (book illustration 29.4): Airbus's share of the joint
    venture is worth $480 million, Lear offers to buy it for $400 million
    at any time in the next five years; standard deviation 25 %, riskless
    rate 5 %, 30-year project:

    >>> from investval.options import cost_of_delay, option_to_abandon
    >>> res = option_to_abandon(480.0, 400.0, 5.0, 0.25, 0.05, cost_of_delay(30))
    >>> round(res.value, 2)
    40.09
    """
    return _real_option(
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        kind="put",
        method=method,
        n_steps=n_steps,
        style=style,
        tree=tree,
        compounding=compounding,
    )
