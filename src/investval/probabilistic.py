r"""Probabilistic valuation: scenario analysis, decision trees and simulation (ch. 33).

A discounted cash flow valuation compresses risk into one number, a
discount rate or an expected cash flow. The probabilistic approaches of the
book's chapter 33 show instead what the asset is worth across outcomes [1]_:

* **scenario analysis** (:func:`scenario_value`) values the asset under a
  few scenarios, from best to worst case, and, when the scenarios cover all
  outcomes, weighs them by their probabilities;
* **decision trees** (:class:`ChanceNode`, :class:`DecisionNode`,
  :class:`EndNode`, :func:`decision_tree_value`) handle sequential discrete
  risk, such as a drug passing three stages of approval, and the decisions
  taken as each risk resolves; the tree is rolled back from the end nodes
  to today;
* **Monte Carlo simulation** (:func:`simulate`) draws every uncertain input
  from a distribution, possibly correlated through a Gaussian copula, and
  returns the distribution of value.

:func:`probabilistic_approach` encodes the book's table 33.1: which
approach suits which kind of risk. All three approaches work with expected
cash flows, so values are still discounted at risk-adjusted rates; using
the dispersion of the outcomes as a second measure of risk counts the same
risk twice (:func:`implied_probability_of_success` shows the same double
counting in a venture capitalist's target rate).

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 33,
   "Probabilistic approaches in valuation: scenario analysis, decision
   trees and simulations".
"""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

import numpy as np
import pandas as pd
from scipy import special

from ._results import Result
from ._typing import FloatLike, RandomStateLike
from ._validation import (
    align_pandas,
    apply_mask,
    as_1d,
    check_random_state,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from .exceptions import InvalidInputWarning

__all__ = [
    "ChanceNode",
    "DecisionNode",
    "DecisionTreeResult",
    "EndNode",
    "ScenarioResult",
    "SimulationResult",
    "decision_tree_value",
    "implied_probability_of_success",
    "probabilistic_approach",
    "scenario_value",
    "simulate",
]

_SUM_TOLERANCE = 1e-8


# ---------------------------------------------------------------------------
# Scenario analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class ScenarioResult(Result):
    """Values of an asset across scenarios.

    Attributes
    ----------
    expected_value : float
        Probability-weighted value; ``nan`` without probabilities, since an
        incomplete set of scenarios has no expected value.
    best : float
        Highest scenario value.
    worst : float
        Lowest scenario value.
    spread : float
        ``best - worst``: wider for riskier assets.
    std : float
        Probability-weighted standard deviation of the values (``nan``
        without probabilities).
    scenarios : pandas.DataFrame
        One row per scenario: ``value``, and with probabilities also
        ``probability`` and ``weighted_value``; other columns of a
        DataFrame input are kept.
    """

    expected_value: float
    best: float
    worst: float
    spread: float
    std: float
    scenarios: pd.DataFrame


def scenario_value(values: Any, probabilities: Any = None) -> ScenarioResult:
    r"""Expected value, range and dispersion of an asset's value across scenarios.

    Scenario analysis values the asset under a small number of scenarios
    built on the two or three factors that matter most. The range from
    worst to best case measures risk; when the scenarios cover every
    possible outcome and their probabilities sum to one, the
    probability-weighted average is the expected value

    .. math::

        E(V) = \sum_{s} p_s V_s.

    Parameters
    ----------
    values : array_like, pandas.Series or pandas.DataFrame
        Value of the asset in each scenario. A Series index names the
        scenarios. A DataFrame needs a ``value`` column and may carry a
        ``probability`` column and any scenario inputs (kept in the output).
    probabilities : array_like or pandas.Series, optional
        Probability of each scenario; overrides a ``probability`` column.
        Without probabilities only the range is computed.

    Returns
    -------
    ScenarioResult
        Expected value, best and worst values, their spread, the standard
        deviation and the scenario table.

    Raises
    ------
    ValueError
        If there are no scenarios, the lengths differ or a DataFrame lacks a
        ``value`` column; or, under the ``invalid`` option ``"raise"``, if a
        probability is outside [0, 1] or the probabilities do not sum to one.
        A missing (``nan``) value or probability, for example a scenario
        label found in only one of two Series, is not invalid: the expected
        value is then ``nan``.

    See Also
    --------
    decision_tree_value : Sequential risks.
    simulate : Continuous risks.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 33, "Scenario analysis".

    Examples
    --------
    A Venezuelan firm worth $94.44 million as a going concern and $50
    million (book value) if nationalized, with a 25 % chance of
    nationalization (book illustration 33.1):

    >>> import pandas as pd
    >>> from investval.probabilistic import scenario_value
    >>> res = scenario_value(
    ...     pd.Series({"going concern": 94.44, "nationalized": 50.0}), [0.75, 0.25]
    ... )
    >>> round(res.expected_value, 2), round(res.spread, 2)
    (83.33, 44.44)
    """
    if isinstance(values, pd.DataFrame):
        if "value" not in values.columns:
            raise ValueError("a DataFrame of scenarios needs a 'value' column")
        frame: pd.DataFrame | None = values.copy()
        if probabilities is None and "probability" in values.columns:
            probabilities = values["probability"]
        values = values["value"]
    else:
        frame = None
    values, probabilities = align_pandas(values, probabilities)
    v, index = as_1d(values, "values")
    if v.size == 0:
        raise ValueError("scenario_value needs at least one scenario")
    if frame is None or (
        isinstance(values, pd.Series) and not values.index.equals(frame.index)
    ):
        frame = pd.DataFrame(
            {"value": v},
            index=index
            if index is not None
            else pd.RangeIndex(v.size, name="scenario"),
        )
    else:
        frame["value"] = v
    best, worst = float(np.max(v)), float(np.min(v))
    expected = std = float("nan")
    if probabilities is not None:
        p, _ = as_1d(probabilities, "probabilities")
        if p.size != v.size:
            raise ValueError(
                f"probabilities must have the same length as values ({v.size}); "
                f"got {p.size}"
            )
        mask = combine_masks(
            domain_check(
                bool(np.any((p < 0.0) | (p > 1.0))),
                "probabilities must be between 0 and 1",
            ),
            domain_check(
                abs(float(np.sum(p)) - 1.0) > _SUM_TOLERANCE,
                "probabilities must sum to one: an expected value needs scenarios "
                "that cover every outcome",
            ),
        )
        if mask is None:
            expected = float(np.sum(p * v))
            std = float(np.sqrt(np.sum(p * (v - expected) ** 2)))
        frame["probability"] = p
        frame["weighted_value"] = p * v
    return ScenarioResult(
        expected_value=expected,
        best=best,
        worst=worst,
        spread=best - worst,
        std=std,
        scenarios=frame,
    )


# ---------------------------------------------------------------------------
# Decision trees
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EndNode:
    """End node of a decision tree: a final outcome.

    Parameters
    ----------
    name : str
        Label of the outcome; must differ from the names of its siblings.
    cash_flow : float, default 0.0
        Cash flow received (positive) or paid (negative) on reaching the
        node, or the value at that date of all later cash flows.
    time : float, optional
        Date of the node and its cash flow, in years from today; not before
        the parent's date. Defaults to the parent's date (today for a root).
    discount_rate : float, optional
        Rate of the stage that ends at this node, from the parent's date to
        its own; inherited from the parent when omitted.

    See Also
    --------
    ChanceNode, DecisionNode, decision_tree_value

    Examples
    --------
    >>> from investval.probabilistic import EndNode
    >>> EndNode("Take the money", 20.0)
    EndNode(name='Take the money', cash_flow=20.0, time=None, discount_rate=None)
    """

    name: str
    cash_flow: float = 0.0
    time: float | None = None
    discount_rate: float | None = None


@dataclass(frozen=True)
class ChanceNode:
    """Chance (event) node of a decision tree: an uncertain outcome.

    Parameters
    ----------
    name : str
        Label of the event; must differ from the names of its siblings.
    branches : sequence of (float, node)
        Pairs of probability and the node reached; the probabilities must
        sum to one.
    cash_flow : float, default 0.0
        Cash flow on reaching the node, for example the cost of the test
        whose outcome the node represents.
    time : float, optional
        Date of the node and its cash flow, in years from today; not before
        the parent's date. Defaults to the parent's date (today for a root).
    discount_rate : float, optional
        Rate of the stage that ends at this node (from the parent's date to
        its own) and, unless they set their own, of the stages below it;
        inherited from the parent when omitted.

    See Also
    --------
    DecisionNode, EndNode, decision_tree_value

    Examples
    --------
    >>> from investval.probabilistic import ChanceNode, EndNode
    >>> game = ChanceNode(
    ...     "Play", [(0.5, EndNode("Win", 50.0)), (0.5, EndNode("Lose", 10.0))]
    ... )
    >>> len(game.branches)
    2
    """

    name: str
    branches: Sequence[tuple[float, Node]]
    cash_flow: float = 0.0
    time: float | None = None
    discount_rate: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "branches", tuple(self.branches))


@dataclass(frozen=True)
class DecisionNode:
    """Decision node of a decision tree: a choice between alternatives.

    Rolling back the tree picks the alternative with the highest expected
    value.

    Parameters
    ----------
    name : str
        Label of the decision; must differ from the names of its siblings.
    choices : sequence of nodes
        The alternatives, each a node (often an :class:`EndNode` for
        abandoning).
    cash_flow : float, default 0.0
        Cash flow on reaching the node.
    time : float, optional
        Date of the node and its cash flow, in years from today; not before
        the parent's date. Defaults to the parent's date (today for a root).
    discount_rate : float, optional
        Rate of the stage that ends at this node (from the parent's date to
        its own) and, unless they set their own, of the stages below it;
        inherited from the parent when omitted.

    See Also
    --------
    ChanceNode, EndNode, decision_tree_value

    Examples
    --------
    >>> from investval.probabilistic import DecisionNode, EndNode
    >>> choice = DecisionNode("Invest?", [EndNode("Yes", 5.0), EndNode("No")])
    >>> [c.name for c in choice.choices]
    ['Yes', 'No']
    """

    name: str
    choices: Sequence[Node]
    cash_flow: float = 0.0
    time: float | None = None
    discount_rate: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "choices", tuple(self.choices))


Node = Union[ChanceNode, DecisionNode, EndNode]  # noqa: UP007
"""Any node of a decision tree."""


@dataclass(frozen=True, repr=False)
class DecisionTreeResult(Result):
    """Rolled-back decision tree.

    Attributes
    ----------
    value : float
        Expected value today of going through the tree with optimal
        decisions: the risk-adjusted value of the investment.
    decisions : pandas.Series
        For each decision node (indexed by its path), the name of the best
        alternative. Decisions off the optimal path are the contingent plan.
    nodes : pandas.DataFrame
        One row per node in depth-first order, indexed by its path
        (``"root / child / ..."``), with columns ``node``, ``kind``
        (``"decision"``, ``"chance"`` or ``"end"``), ``parent``, ``depth``,
        ``branch_probability`` (conditional, for children of chance nodes),
        ``probability`` (of reaching the node under the optimal decisions),
        ``optimal`` (whether the node lies on the optimal strategy),
        ``time`` (the node's date, its parent's when not given),
        ``cash_flow``, ``discount_rate`` (rate of the stage ending at the
        node), ``discount_factor`` (product of the stage factors from today
        to the node's date), ``pv_cash_flow``,
        ``cumulative_pv`` (present value of the cash flows on the path from
        the root to the node: the book's end-node values), ``value``
        (expected cumulative present value given that the node is reached:
        the book's rolled-back values) and ``incremental_value`` (``value``
        less the present value of the cash flows already paid on the way:
        the value of continuing from the node).
    outcomes : pandas.DataFrame
        End nodes reachable under the optimal decisions, with their
        ``probability`` and ``value``; the probabilities sum to one.
    best : float
        Highest value among the reachable outcomes.
    worst : float
        Lowest value among the reachable outcomes.
    """

    value: float
    decisions: pd.Series
    nodes: pd.DataFrame
    outcomes: pd.DataFrame
    best: float
    worst: float


@dataclass
class _Evaluated:
    node: Any
    kind: str
    time: float
    rate: float
    factor: float
    pv_cash_flow: float
    cumulative_pv: float
    value: float
    children: list[tuple[float, _Evaluated]]
    best: int | None


def _kind(node: Any) -> str:
    if isinstance(node, EndNode):
        return "end"
    if isinstance(node, ChanceNode):
        return "chance"
    if isinstance(node, DecisionNode):
        return "decision"
    raise TypeError(
        "a decision tree node must be a ChanceNode, DecisionNode or EndNode; "
        f"got {type(node).__name__}"
    )


def _check_names(children: Sequence[Any], parent: str) -> None:
    names = [getattr(child, "name", None) for child in children]
    if len(set(names)) != len(names):
        raise ValueError(f"the children of {parent!r} must have distinct names")


def _checked_rate(rate: Any, name: str) -> float:
    """A discount rate after the domain check: ``nan`` if invalid (policy)."""
    r = float(rate)
    mask = domain_check(r <= -1.0, f"{name} must be greater than -1 (-100 %)")
    return float("nan") if mask is not None else r


def _evaluate(
    node: Any, cumulative: float, rate: float, parent_time: float, parent_factor: float
) -> _Evaluated:
    """Evaluate ``node`` reached at ``parent_time`` with discount factor ``parent_factor``.

    The stage from the parent's date to the node's date is discounted at the
    node's rate (its own or the inherited one), and the factors of the
    stages multiply along the path: stage-by-stage compounding.
    """
    kind = _kind(node)
    r = (
        rate
        if node.discount_rate is None
        else _checked_rate(node.discount_rate, f"the discount rate of {node.name!r}")
    )
    time = parent_time if node.time is None else float(node.time)
    if time < parent_time:
        raise ValueError(
            f"node {node.name!r} is dated {time:g} years from today, before its "
            f"parent ({parent_time:g}): a stage cannot end before it starts"
        )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        factor = float(parent_factor * np.exp(-(time - parent_time) * np.log1p(r)))
    cash = float(node.cash_flow)
    pv = 0.0 if cash == 0.0 else cash * factor
    cum = cumulative + pv
    if kind == "end":
        return _Evaluated(node, kind, time, r, factor, pv, cum, cum, [], None)
    if kind == "chance":
        if not node.branches:
            raise ValueError(f"chance node {node.name!r} needs at least one branch")
        _check_names([child for _, child in node.branches], node.name)
        probs = np.array([float(p) for p, _ in node.branches])
        mask = combine_masks(
            domain_check(
                bool(np.any((probs < 0.0) | (probs > 1.0))),
                f"branch probabilities of {node.name!r} must be between 0 and 1",
            ),
            domain_check(
                abs(float(probs.sum()) - 1.0) > _SUM_TOLERANCE,
                f"branch probabilities of {node.name!r} must sum to one",
            ),
        )
        children = [
            (float(p), _evaluate(child, cum, r, time, factor))
            for p, child in node.branches
        ]
        value = (
            float("nan")
            if mask is not None
            else float(sum(p * child.value for p, child in children))
        )
        return _Evaluated(node, kind, time, r, factor, pv, cum, value, children, None)
    if not node.choices:
        raise ValueError(f"decision node {node.name!r} needs at least one choice")
    _check_names(node.choices, node.name)
    choices = [
        (math.nan, _evaluate(child, cum, r, time, factor)) for child in node.choices
    ]
    child_values = np.array([child.value for _, child in choices])
    if np.any(np.isnan(child_values)):
        return _Evaluated(
            node, kind, time, r, factor, pv, cum, float("nan"), choices, None
        )
    best = int(np.argmax(child_values))
    return _Evaluated(
        node, kind, time, r, factor, pv, cum, float(child_values[best]), choices, best
    )


def decision_tree_value(
    root: Node, *, discount_rate: float = 0.0
) -> DecisionTreeResult:
    r"""Roll back a decision tree: expected value today and the optimal decisions.

    Each node's cash flow is discounted to today from its date, and an end
    node is worth the present value of all cash flows on its path. The tree
    is then rolled back: a chance node is worth the probability-weighted
    average of its branches, a decision node the best of its alternatives.
    The value at the root is the expected value of the investment with the
    decisions taken optimally as each risk resolves; the end nodes give the
    range of outcomes.

    Discounting is stage by stage. The stage that ends at a node runs from
    its parent's date to its own and is discounted at the node's rate (its
    own ``discount_rate`` or the one inherited from above), and the factors
    of the stages on the path multiply:

    .. math::

        DF_{node} = DF_{parent} \, (1 + r_{node})^{-(t_{node} - t_{parent})}.

    The rate may thus change along the tree as the risk ahead changes (the
    book suggests 8 % for the cash flows of a drug that treats both types of
    diabetes and 12 % for one that treats a single type): setting
    ``discount_rate=0.08`` on the node dated year 7 below a node dated year
    3, in a tree discounted at 10 %, discounts its cash flow by
    :math:`1.10^3 \times 1.08^4`, not :math:`1.08^7`. With one rate the
    factor is :math:`(1 + r)^{-t}` for every node.

    Values compare present values today, including costs already paid on
    the way (the book's convention); ``incremental_value`` in the node table
    excludes them, which is what matters for a decision at that node.

    Parameters
    ----------
    root : ChanceNode, DecisionNode or EndNode
        Root of the tree.
    discount_rate : float, default 0.0
        Discount rate for the stages of nodes that set none and inherit
        none, starting with the stage from today to the root's date. Use a
        risk-adjusted rate: probability-weighted cash flows are expected
        values, not certainty equivalents.

    Returns
    -------
    DecisionTreeResult
        Value, optimal decisions, node table and reachable outcomes.

    Raises
    ------
    TypeError
        If the tree contains something other than a node.
    ValueError
        If a chance node has no branches, a decision node no choices,
        siblings share a name, or a node is dated before its parent; or,
        under the ``invalid`` option ``"raise"``, if branch probabilities are
        outside [0, 1] or do not sum to one, or a discount rate is at or
        below -100 %. A missing (``nan``) probability, cash flow or rate
        makes the values that depend on it ``nan``.

    See Also
    --------
    ChanceNode, DecisionNode, EndNode : The node types.
    scenario_value : Concurrent discrete risks.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 33, "Decision trees".

    Examples
    --------
    Take $20 for sure, or play a game paying $50 or $10 with equal odds
    (book figure 33.1):

    >>> from investval.probabilistic import (
    ...     ChanceNode,
    ...     DecisionNode,
    ...     EndNode,
    ...     decision_tree_value,
    ... )
    >>> tree = DecisionNode(
    ...     "Choice",
    ...     [
    ...         ChanceNode(
    ...             "Play",
    ...             [
    ...                 (0.5, EndNode("Big win", 50.0)),
    ...                 (0.5, EndNode("Small win", 10.0)),
    ...             ],
    ...         ),
    ...         EndNode("Take the money", 20.0),
    ...     ],
    ... )
    >>> res = decision_tree_value(tree)
    >>> res.value, res.decisions["Choice"]
    (30.0, 'Play')
    """
    evaluated = _evaluate(
        root, 0.0, _checked_rate(discount_rate, "discount_rate"), 0.0, 1.0
    )
    rows: list[dict[str, Any]] = []
    decisions: dict[str, str] = {}

    def walk(
        item: _Evaluated,
        path: str,
        parent: str | None,
        depth: int,
        branch_probability: float,
        probability: float,
        optimal: bool,
    ) -> None:
        node = item.node
        rows.append(
            {
                "path": path,
                "node": node.name,
                "kind": item.kind,
                "parent": parent,
                "depth": depth,
                "branch_probability": branch_probability,
                "probability": probability if optimal else 0.0,
                "optimal": optimal,
                "time": item.time,
                "cash_flow": float(node.cash_flow),
                "discount_rate": item.rate,
                "discount_factor": item.factor,
                "pv_cash_flow": item.pv_cash_flow,
                "cumulative_pv": item.cumulative_pv,
                "value": item.value,
                "incremental_value": item.value
                - (item.cumulative_pv - item.pv_cash_flow),
            }
        )
        if item.kind == "decision" and item.best is not None:
            decisions[path] = item.children[item.best][1].node.name
        for k, (p, child) in enumerate(item.children):
            if item.kind == "chance":
                walk(
                    child,
                    f"{path} / {child.node.name}",
                    path,
                    depth + 1,
                    p,
                    probability * p,
                    optimal,
                )
            else:
                walk(
                    child,
                    f"{path} / {child.node.name}",
                    path,
                    depth + 1,
                    math.nan,
                    probability,
                    optimal and item.best == k,
                )

    walk(evaluated, root.name, None, 0, math.nan, 1.0, True)
    nodes = pd.DataFrame(rows).set_index("path")
    reachable = nodes[(nodes["kind"] == "end") & (nodes["probability"] > 0.0)]
    outcomes = pd.DataFrame(
        {"probability": reachable["probability"], "value": reachable["cumulative_pv"]}
    )
    nan = float("nan")
    return DecisionTreeResult(
        value=evaluated.value,
        decisions=pd.Series(decisions, dtype=object, name="decision"),
        nodes=nodes,
        outcomes=outcomes,
        best=float(outcomes["value"].max()) if len(outcomes) else nan,
        worst=float(outcomes["value"].min()) if len(outcomes) else nan,
    )


# ---------------------------------------------------------------------------
# Risk-adjusted value and decision trees
# ---------------------------------------------------------------------------


def implied_probability_of_success(
    value: FloatLike,
    success_value: FloatLike,
    discount_rate: FloatLike,
    n_years: FloatLike,
    *,
    failure_value: FloatLike = 0.0,
) -> Any:
    r"""Probability of success implied by a value, at the right discount rate.

    A venture capitalist who discounts an exit value at a high target rate
    builds the chance of failure into the rate. Written as a two-branch
    decision tree discounted at the rate that reflects only the risk borne,

    .. math::

        V = \frac{p\,V_{success} + (1 - p)\,V_{failure}}{(1 + r)^n},

    the same value implies a probability of success *p*. Discounting the
    expected value at the target rate again counts the risk twice.

    Parameters
    ----------
    value : float, array_like or pandas object
        Value today, for example the exit value discounted at the target
        rate.
    success_value : float, array_like or pandas object
        Value after ``n_years`` if the venture succeeds.
    discount_rate : float, array_like or pandas object
        Discount rate for the risk that remains given success.
    n_years : float, array_like or pandas object
        Years until the outcome is known.
    failure_value : float, array_like or pandas object, default 0.0
        Value if the venture fails.

    Returns
    -------
    float, ndarray or pandas object
        :math:`p = (V (1 + r)^n - V_{failure}) / (V_{success} - V_{failure})`.

    Raises
    ------
    ValueError
        Under the ``invalid`` option ``"raise"``, if ``success_value`` is not
        above ``failure_value``, the discount rate is at or below -100 %, or
        the implied probability falls outside [0, 1].

    See Also
    --------
    decision_tree_value : General decision trees.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 33, "Risk-adjusted value and decision trees".

    Examples
    --------
    An exit value of $400 million in five years, worth $89.20 million today
    at a 35 % target rate; at a 15 % discount rate the implied probability
    of success is 44.85 % (book, ch. 33):

    >>> from investval.probabilistic import implied_probability_of_success
    >>> round(implied_probability_of_success(89.20, 400.0, 0.15, 5), 4)
    0.4485
    """
    v, s, r, n, f = prepare(value, success_value, discount_rate, n_years, failure_value)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        compounded = v * (1.0 + r) ** n
        outside = (compounded < f) | (compounded > s)
    mask = combine_masks(
        domain_check(s <= f, "success_value must be greater than failure_value"),
        domain_check(r <= -1.0, "discount_rate must be greater than -1 (-100 %)"),
        domain_check(
            outside,
            "the implied probability of success must be between 0 and 1: the "
            "value must lie between the discounted failure and success values",
        ),
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        result = (compounded - f) / (s - f)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class SimulationResult(Result):
    """Distribution of value from a Monte Carlo simulation.

    A draw whose value is not finite (``nan`` from a valuation that hit an
    invalid or missing input, or an infinite value) is *invalid*: it stays
    in ``values`` but every statistic, :meth:`probability_below` and
    :meth:`quantile` use only the finite draws, ``n_invalid`` counts the
    others, and :func:`simulate` warns when there are any. Dropping draws
    can bias the statistics (the invalid draws are rarely a random subset),
    so look at why they fail.

    Attributes
    ----------
    values : pandas.Series
        Value of each draw, indexed like ``draws``, invalid draws included.
    draws : pandas.DataFrame
        Inputs of each draw, one column per input.
    mean : float
        Average value over the finite draws: the expected value.
    median : float
        Median value.
    std : float
        Standard deviation of the values (sample, ``ddof=1``).
    standard_error : float
        Standard error of the mean, ``std / sqrt(n)`` with ``n`` the number
        of finite draws.
    minimum : float
        Lowest value.
    maximum : float
        Highest value.
    percentiles : pandas.Series
        Values at the requested percentiles (index: percentile, 0-100).
    n_invalid : int
        Number of draws without a finite value, left out of the statistics.
    """

    values: pd.Series
    draws: pd.DataFrame
    mean: float
    median: float
    std: float
    standard_error: float
    minimum: float
    maximum: float
    percentiles: pd.Series
    n_invalid: int

    def _finite(self) -> np.ndarray:
        values = self.values.to_numpy(dtype=np.float64)
        return values[np.isfinite(values)]

    def probability_below(self, threshold: float) -> float:
        """Share of the draws with a value below ``threshold``.

        For example the probability that a stock is overvalued at its
        current price, or that the value falls below the debt outstanding.

        Parameters
        ----------
        threshold : float
            Value to compare with.

        Returns
        -------
        float
            Fraction of the finite draws with ``value < threshold``; ``nan``
            when no draw is finite or the threshold is missing.
        """
        finite = self._finite()
        if not finite.size or math.isnan(threshold):
            return float("nan")
        return float(np.mean(finite < threshold))

    def quantile(self, q: FloatLike) -> Any:
        """Value below which a share ``q`` of the draws falls.

        With a margin of safety of 20 %, ``quantile(0.20)`` is the price
        below which a value investor would buy (book, ch. 33).

        Parameters
        ----------
        q : float or array_like
            Probability or probabilities in [0, 1].

        Returns
        -------
        float or ndarray
            Quantile(s) of the finite simulated values (``nan`` when none is
            finite).
        """
        levels = np.asarray(q, dtype=np.float64)
        finite = self._finite()
        if not finite.size:
            return finalize(np.full(levels.shape, np.nan))
        return finalize(np.quantile(finite, levels))

    def summary(self) -> str:
        """Return a plain-text report: statistics and percentiles, not the draws.

        Returns
        -------
        str
        """
        name = type(self).__name__
        scalars = {
            k: v for k, v in self.to_dict().items() if isinstance(v, (int, float))
        }
        width = max(len(k) for k in scalars)
        lines = [name, "=" * len(name)]
        lines += [f"{k:<{width}}  {v:,.6g}" for k, v in scalars.items()]
        lines += ["", "percentiles:", self.percentiles.to_string()]
        lines += ["", f"draws: {self.draws.shape[0]} x {self.draws.shape[1]} inputs"]
        return "\n".join(lines)


def _sampler_kind(name: str, spec: Any) -> str:
    if hasattr(spec, "rvs") and hasattr(spec, "ppf"):
        return "scipy"
    if callable(spec):
        return "callable"
    if isinstance(spec, numbers.Real) and not isinstance(spec, bool):
        return "constant"
    if isinstance(spec, (list, tuple, np.ndarray, pd.Series)):
        data = np.asarray(spec, dtype=np.float64)
        if data.ndim == 1 and data.size > 0:
            return "empirical"
    raise TypeError(
        f"distribution of {name!r} must be a scipy.stats distribution, a callable "
        "(rng, size), a 1-D sample of historical values or a number; "
        f"got {type(spec).__name__}"
    )


def _correlation_factor(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"correlation must be a square matrix; got shape {matrix.shape}"
        )
    if not np.allclose(matrix, matrix.T) or not np.allclose(np.diag(matrix), 1.0):
        raise ValueError("correlation must be symmetric with ones on the diagonal")
    eigenvalues, vectors = np.linalg.eigh(matrix)
    if eigenvalues.min() < -1e-10 or np.any(np.abs(matrix) > 1.0 + 1e-12):
        raise ValueError("correlation must be a positive semi-definite matrix")
    return vectors * np.sqrt(np.clip(eigenvalues, 0.0, None))


def simulate(
    valuation: Callable[..., Any],
    distributions: Mapping[str, Any],
    n_draws: int = 10_000,
    *,
    correlation: Any = None,
    random_state: RandomStateLike = None,
    vectorized: bool = True,
    percentiles: Sequence[float] = (1, 5, 10, 25, 50, 75, 90, 95, 99),
) -> SimulationResult:
    r"""Monte Carlo simulation of value: the distribution of value from distributions of inputs.

    Each draw takes one value of every uncertain input and values the asset;
    many draws give the distribution of value (book, ch. 33): its expected
    value, its dispersion and the probability of any outcome. Inputs may be
    correlated through a Gaussian copula: standard normals with the given
    correlation are mapped to uniforms and then through the inverse
    distribution function of each input, which keeps each input's own
    distribution.

    The expected value should be close to the value computed from the
    expected inputs; the gain from simulation is the distribution around it.
    Discount at risk-adjusted rates: the simulated cash flows are expected
    cash flows.

    Parameters
    ----------
    valuation : callable
        Function called with the inputs as keyword arguments that returns
        the value. With ``vectorized=True`` it receives arrays of
        ``n_draws`` values and must return one value per draw; otherwise it
        is called once per draw with floats and may return a number or a
        result with a ``value`` attribute.
    distributions : mapping
        Input name to its distribution: a frozen :mod:`scipy.stats`
        distribution (``stats.norm(0.15, 0.10)``), a callable
        ``f(rng, size)`` returning ``size`` draws from a
        :class:`numpy.random.Generator`, a 1-D sample of historical values
        (resampled with replacement, the book's "historical data"
        distributions) or a number held constant.
    n_draws : int, default 10000
        Number of draws (the book's illustration runs 10,000).
    correlation : array_like or pandas.DataFrame, optional
        Correlation matrix of the Gaussian copula: an array over all random
        inputs in the order of ``distributions``, or a DataFrame labelled
        with the names of the correlated inputs (the others are drawn
        independently). Correlated inputs must be scipy distributions or
        samples.
    random_state : int, numpy.random.Generator or None, default None
        Seed or generator, for reproducible draws.
    vectorized : bool, default True
        Call ``valuation`` once with arrays instead of once per draw.
    percentiles : sequence of float, default (1, 5, 10, 25, 50, 75, 90, 95, 99)
        Percentiles (0-100) reported in the result.

    Returns
    -------
    SimulationResult
        Draws, values and summary statistics.

    Raises
    ------
    TypeError
        If a distribution has an unsupported type, a correlated input cannot
        be inverted, or ``n_draws`` is not an integer.
    ValueError
        If ``n_draws`` is below 2, a percentile is outside [0, 100], the
        correlation matrix is invalid or names unknown inputs, or a
        vectorized valuation does not return one value per draw.

    Warns
    -----
    InvalidInputWarning
        If some draws have no finite value: the statistics then use only the
        finite draws, and ``n_invalid`` on the result counts the others.

    See Also
    --------
    scenario_value : Discrete scenarios.
    decision_tree_value : Sequential discrete risks.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 33, "Simulations".

    Examples
    --------
    Stedman Inc. (book, ch. 33, problem 8): $100 million of operating income
    next year growing 3 %, a return on new investment that is normal with
    mean 15 % and standard deviation 3 %, a cost of capital uniform between
    8 % and 12 %, debt $500 million and cash $200 million:

    >>> from scipy import stats
    >>> from investval.probabilistic import simulate
    >>> def equity(roc, cost_of_capital):
    ...     firm = 100.0 * (1 - 0.03 / roc) / (cost_of_capital - 0.03)
    ...     return firm + 200.0 - 500.0
    >>> res = simulate(
    ...     equity,
    ...     {
    ...         "roc": stats.norm(0.15, 0.03),
    ...         "cost_of_capital": stats.uniform(0.08, 0.04),
    ...     },
    ...     n_draws=10_000,
    ...     random_state=0,
    ... )
    >>> 800 < res.mean < 920, res.median < res.mean
    (True, True)
    >>> res.probability_below(0.0) < 0.01
    True
    """
    if isinstance(n_draws, bool) or not isinstance(n_draws, numbers.Integral):
        raise TypeError(f"n_draws must be an integer; got {n_draws!r}")
    n = int(n_draws)
    if n < 2:
        raise ValueError(f"n_draws must be at least 2; got {n}")
    levels = np.asarray(percentiles, dtype=np.float64)
    if np.any((levels < 0.0) | (levels > 100.0)):
        raise ValueError("percentiles must be between 0 and 100")
    kinds = {name: _sampler_kind(name, spec) for name, spec in distributions.items()}
    random_names = [name for name, kind in kinds.items() if kind != "constant"]
    if correlation is None:
        correlated: list[str] = []
        matrix = np.empty((0, 0))
    elif isinstance(correlation, pd.DataFrame):
        labels = list(correlation.index)
        if list(correlation.columns) != labels:
            raise ValueError("correlation must have the same labels on both axes")
        unknown = sorted(set(labels) - set(random_names), key=str)
        if unknown:
            raise ValueError(f"correlation names unknown random inputs {unknown}")
        correlated = labels
        matrix = correlation.to_numpy(dtype=np.float64)
    else:
        correlated = random_names
        matrix = np.asarray(correlation, dtype=np.float64)
        if matrix.shape != (len(correlated), len(correlated)):
            raise ValueError(
                f"correlation must have shape {(len(correlated), len(correlated))} "
                f"(one row per random input); got {matrix.shape}"
            )
    for name in correlated:
        if kinds[name] == "callable":
            raise TypeError(
                f"correlated input {name!r} needs an inverse distribution function: "
                "give a scipy.stats distribution or a sample instead of a callable"
            )
    rng = check_random_state(random_state)
    samples: dict[str, np.ndarray] = {}
    if correlated:
        factor = _correlation_factor(matrix)
        normals = rng.standard_normal((n, len(correlated))) @ factor.T
        uniforms = np.clip(special.ndtr(normals), 1e-16, 1.0 - 1e-16)
        for j, name in enumerate(correlated):
            spec = distributions[name]
            if kinds[name] == "scipy":
                samples[name] = np.asarray(spec.ppf(uniforms[:, j]), dtype=np.float64)
            else:
                data = np.asarray(spec, dtype=np.float64)
                samples[name] = np.quantile(data, uniforms[:, j], method="inverted_cdf")
    for name, spec in distributions.items():
        if name in samples:
            continue
        kind = kinds[name]
        if kind == "scipy":
            drawn = np.asarray(spec.rvs(size=n, random_state=rng), dtype=np.float64)
        elif kind == "callable":
            drawn = np.asarray(spec(rng, n), dtype=np.float64)
            if drawn.shape != (n,):
                raise ValueError(
                    f"the sampler of {name!r} must return {n} draws; got shape "
                    f"{drawn.shape}"
                )
        elif kind == "empirical":
            drawn = rng.choice(np.asarray(spec, dtype=np.float64), size=n, replace=True)
        else:
            drawn = np.full(n, float(spec))
        samples[name] = drawn
    draws = pd.DataFrame(
        {name: samples[name] for name in distributions},
        index=pd.RangeIndex(n, name="draw"),
    )
    if vectorized:
        outcome = valuation(**{name: samples[name] for name in distributions})
        if hasattr(outcome, "value") and not isinstance(
            outcome, (pd.Series, np.ndarray)
        ):
            outcome = outcome.value
        values = np.asarray(outcome, dtype=np.float64)
        if values.shape != (n,):
            raise ValueError(
                f"with vectorized=True the valuation must return one value per draw "
                f"(shape ({n},)); got shape {values.shape}. Use vectorized=False for "
                "a function of scalars"
            )
    else:
        columns = [draws[name].to_numpy() for name in distributions]
        names = list(distributions)
        values = np.empty(n)
        for i in range(n):
            outcome = valuation(
                **{k: float(c[i]) for k, c in zip(names, columns, strict=True)}
            )
            values[i] = float(outcome.value if hasattr(outcome, "value") else outcome)
    series = pd.Series(values, index=draws.index, name="value")
    finite = values[np.isfinite(values)]
    n_valid = int(finite.size)
    if n_valid < n:
        warnings.warn(
            f"{n - n_valid} of {n} draws have no finite value; the statistics use "
            f"the other {n_valid} draws (see SimulationResult.n_invalid)",
            InvalidInputWarning,
            stacklevel=2,
        )
    nan = float("nan")
    std = float(np.std(finite, ddof=1)) if n_valid > 1 else nan
    return SimulationResult(
        values=series,
        draws=draws,
        mean=float(np.mean(finite)) if n_valid else nan,
        median=float(np.median(finite)) if n_valid else nan,
        std=std,
        standard_error=std / math.sqrt(n_valid) if n_valid else nan,
        minimum=float(np.min(finite)) if n_valid else nan,
        maximum=float(np.max(finite)) if n_valid else nan,
        percentiles=pd.Series(
            np.percentile(finite, levels) if n_valid else np.full(levels.shape, nan),
            index=pd.Index([_level(x) for x in levels], name="percentile"),
            name="value",
        ),
        n_invalid=n - n_valid,
    )


def _level(x: float) -> float | int:
    """Percentile label: an int when whole (50, not 50.0)."""
    return int(x) if float(x).is_integer() else float(x)


# ---------------------------------------------------------------------------
# Choosing an approach
# ---------------------------------------------------------------------------


def probabilistic_approach(
    *, continuous: bool, correlated: bool, sequential: bool
) -> str:
    """Probabilistic approach suited to a type of risk (book table 33.1).

    * continuous risk: simulation, whatever the correlation or sequence;
    * discrete, independent, sequential risk: a decision tree;
    * discrete, correlated or concurrent risk: scenario analysis.

    The last rule extends the table to the combinations it leaves out, as
    the text does: scenario analysis is easier for concurrent risks, and
    correlated risks are hard to model in a decision tree.

    Parameters
    ----------
    continuous : bool
        The risk takes a continuum of values rather than a few discrete
        outcomes.
    correlated : bool
        The risks are correlated with one another.
    sequential : bool
        The risks resolve in stages (rather than concurrently).

    Returns
    -------
    str
        ``"simulation"``, ``"decision tree"`` or ``"scenario analysis"``.

    See Also
    --------
    simulate, decision_tree_value, scenario_value

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 33, "An overall assessment of probabilistic risk assessment
       approaches", table 33.1.

    Examples
    --------
    The three stages of drug approval:

    >>> from investval.probabilistic import probabilistic_approach
    >>> probabilistic_approach(continuous=False, correlated=False, sequential=True)
    'decision tree'
    """
    if continuous:
        return "simulation"
    if sequential and not correlated:
        return "decision tree"
    return "scenario analysis"
