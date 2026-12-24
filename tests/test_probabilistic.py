from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from scipy import stats

import investval as iv
from investval import probabilistic as pr
from investval import tvm
from investval.dcf import ddm_gordon
from investval.exceptions import InvalidInputWarning

# ---------------------------------------------------------------------------
# Scenario analysis
# ---------------------------------------------------------------------------


class TestScenarioValue:
    @pytest.mark.book
    def test_nationalization_illustration_33_1(self):
        # Illustration 33.1, p. 1226: going-concern value 10 (1 - 0.15) / (0.12 -
        # 0.03) = $94.44 million, book value $50 million paid on nationalization,
        # probability 25 %: expected value $83.33 million.
        going_concern = tvm.growing_perpetuity_present_value(
            10.0 * (1 - 0.15), 0.12, 0.03
        )
        assert going_concern == pytest.approx(94.44, abs=0.005)
        res = pr.scenario_value(
            pd.Series({"going concern": going_concern, "nationalized": 50.0}),
            [0.75, 0.25],
        )
        assert res.expected_value == pytest.approx(83.33, abs=0.005)
        assert res.best == pytest.approx(going_concern)
        assert res.worst == pytest.approx(50.0)
        assert res.spread == pytest.approx(44.44, abs=0.005)
        assert list(res.scenarios.index) == ["going concern", "nationalized"]

    @pytest.mark.book
    def test_wells_fargo_illustration_33_2(self):
        # Illustration 33.2, p. 1227-1228: book equity $47,628 million, stable growth
        # 3 %, three regulatory scenarios valued with the Gordon model on next
        # year's dividends BV x ROE x (1 - g / ROE).
        scenarios = pd.DataFrame(
            {
                "probability": [0.10, 0.60, 0.30],
                "roe": [0.1891, 0.15, 0.12],
                "cost_of_equity": [0.09, 0.10, 0.11],
            },
            index=["quick fix", "slow fix", "new world order"],
        )
        income = 47_628.0 * scenarios["roe"]
        assert_allclose(income, [9006.45, 7144.20, 5715.36], atol=0.005)
        dividends = income * (1 - 0.03 / scenarios["roe"])
        scenarios["value"] = ddm_gordon(dividends, scenarios["cost_of_equity"], 0.03)
        # 53,581.5 is printed as 53,582 (rounded half up).
        assert_allclose(scenarios["value"], [126_294, 81_648, 53_582], atol=0.501)
        res = pr.scenario_value(scenarios)
        assert res.expected_value == pytest.approx(77_693, abs=0.5)
        assert list(res.scenarios.columns) == [
            "probability",
            "roe",
            "cost_of_equity",
            "value",
            "weighted_value",
        ]

    def test_best_and_worst_without_probabilities(self):
        # p. 1222-1223: best and worst cases alone give a range, not an expected
        # value.
        res = pr.scenario_value([10.0, 50.0, 80.0])
        assert np.isnan(res.expected_value)
        assert np.isnan(res.std)
        assert (res.worst, res.best, res.spread) == (10.0, 80.0, 70.0)
        assert "probability" not in res.scenarios.columns

    def test_probability_weighted_std(self):
        res = pr.scenario_value([0.0, 10.0], [0.5, 0.5])
        assert res.std == pytest.approx(5.0)

    def test_probabilities_align_on_labels(self):
        values = pd.Series({"bull": 120.0, "bear": 60.0})
        probs = pd.Series({"bear": 0.25, "bull": 0.75})
        res = pr.scenario_value(values, probs)
        assert res.expected_value == pytest.approx(105.0)

    def test_missing_probability_is_missing_not_invalid(self):
        # A label found only among the values gives a missing (nan) probability:
        # the expected value is unknown, not an error (the check used to flag
        # nan as "outside [0, 1]"). The other direction already gave nan.
        values = pd.Series({"bull": 120.0, "bear": 60.0})
        res = pr.scenario_value(values, pd.Series({"bull": 1.0}))
        assert np.isnan(res.expected_value) and np.isnan(res.std)
        assert (res.best, res.worst) == (120.0, 60.0)
        assert np.isnan(res.scenarios.loc["bear", "probability"])
        other = pr.scenario_value(
            pd.Series({"bull": 120.0}), pd.Series({"bull": 0.6, "bear": 0.4})
        )
        assert np.isnan(other.expected_value)
        with pytest.raises(ValueError, match="between 0 and 1"):
            pr.scenario_value(values, pd.Series({"bull": 1.2, "bear": -0.2}))

    @given(
        st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=8),
        st.data(),
    )
    def test_expected_value_within_range(self, values, data):
        weights = data.draw(
            st.lists(st.floats(0.01, 1.0), min_size=len(values), max_size=len(values))
        )
        probs = np.asarray(weights) / np.sum(weights)
        res = pr.scenario_value(values, probs)
        tol = 1e-9 * max(1.0, max(abs(v) for v in values))
        assert res.worst - tol <= res.expected_value <= res.best + tol

    def test_probabilities_must_sum_to_one(self):
        # p. 1224: incomplete scenarios have no expected value.
        with pytest.raises(ValueError, match="sum to one"):
            pr.scenario_value([1.0, 2.0], [0.5, 0.4])
        with iv.config_context(invalid="nan"):
            res = pr.scenario_value([1.0, 2.0], [0.5, 0.4])
        assert np.isnan(res.expected_value) and res.best == 2.0
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            pr.scenario_value([1.0, 2.0], [0.5, 0.4])

    def test_probability_out_of_range(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            pr.scenario_value([1.0, 2.0], [1.5, -0.5])

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="length"):
            pr.scenario_value([1.0, 2.0], [1.0])
        with pytest.raises(ValueError, match="value"):
            pr.scenario_value(pd.DataFrame({"x": [1.0]}))
        with pytest.raises(ValueError, match="at least one"):
            pr.scenario_value([])


# ---------------------------------------------------------------------------
# Decision trees
# ---------------------------------------------------------------------------


def _drug_tree() -> pr.DecisionNode:
    # Illustration 33.3, figures 33.2-33.4, p. 1231-1233. Costs are paid when a
    # stage starts: phase 1 now, phase 2 at the end of year 1, phase 3 at the end
    # of year 3; development and the 15-year annuity of cash flows are valued at
    # the end of year 7.
    annuity = tvm.annuity_present_value(1.0, 0.10, 15)

    def phase3(name, cost, success, investment, cash_flow):
        return pr.ChanceNode(
            name,
            [
                (
                    success,
                    pr.DecisionNode(
                        "Success",
                        [
                            pr.EndNode(
                                "Develop",
                                cash_flow=-investment + cash_flow * annuity,
                                time=7,
                            ),
                            pr.EndNode("Abandon"),
                        ],
                    ),
                ),
                (1 - success, pr.EndNode("Failure")),
            ],
            cash_flow=-cost,
            time=3,
        )

    phase2 = pr.ChanceNode(
        "Phase 2",
        [
            (0.30, phase3("Type 1", 250.0, 0.80, 500.0, 300.0)),
            (0.10, phase3("Type 2", 250.0, 0.80, 500.0, 125.0)),
            (0.10, phase3("Types 1 and 2", 300.0, 0.75, 600.0, 400.0)),
            (0.50, pr.EndNode("Failure")),
        ],
        cash_flow=-100.0,
        time=1,
    )
    test = pr.ChanceNode(
        "Test",
        [(0.70, phase2), (0.30, pr.EndNode("Failure"))],
        cash_flow=-50.0,
        time=0,
    )
    return pr.DecisionNode("Drug", [test, pr.EndNode("Abandon")])


class TestDecisionTree:
    @pytest.mark.book
    def test_simple_game_figure_33_1(self):
        # Figure 33.1, p. 1229: take $20 or play for $50 / $10 at even odds.
        tree = pr.DecisionNode(
            "Choice",
            [
                pr.ChanceNode(
                    "Play",
                    [
                        (0.5, pr.EndNode("Big win", 50.0)),
                        (0.5, pr.EndNode("Small win", 10.0)),
                    ],
                ),
                pr.EndNode("Take the money", 20.0),
            ],
        )
        res = pr.decision_tree_value(tree)
        assert res.value == pytest.approx(30.0)
        assert res.decisions["Choice"] == "Play"
        assert not res.nodes.loc["Choice / Take the money", "optimal"]

    @pytest.mark.book
    def test_drug_development_illustration_33_3(self):
        # Illustration 33.3, figure 33.4, p. 1233: expected value $50.36 million.
        res = pr.decision_tree_value(_drug_tree(), discount_rate=0.10)
        assert res.value == pytest.approx(50.36, abs=0.005)
        nodes = res.nodes
        cum = nodes["cumulative_pv"]
        value = nodes["value"]
        base = "Drug / Test / Phase 2"
        # Figure 33.3 / 33.4 end-node values.
        assert cum[f"{base} / Types 1 and 2 / Success / Develop"] == pytest.approx(
            887.05, abs=0.005
        )
        assert cum[f"{base} / Types 1 and 2 / Failure"] == pytest.approx(
            -366.30, abs=0.005
        )
        assert cum[f"{base} / Type 2 / Success / Develop"] == pytest.approx(
            -97.43, abs=0.005
        )
        assert cum[f"{base} / Type 2 / Success / Abandon"] == pytest.approx(
            -328.74, abs=0.005
        )
        assert cum[f"{base} / Type 1 / Success / Develop"] == pytest.approx(
            585.62, abs=0.005
        )
        assert cum[f"{base} / Failure"] == pytest.approx(-140.91, abs=0.005)
        assert cum["Drug / Test / Failure"] == pytest.approx(-50.0)
        # Rolled-back values of figure 33.4; the figure prints "-$573.71" for
        # types 1 and 2: 0.75 x 887.05 + 0.25 x (-366.30) = +573.71, the value
        # used one level up.
        assert value[f"{base} / Types 1 and 2"] == pytest.approx(573.71, abs=0.005)
        assert value[f"{base} / Type 2"] == pytest.approx(-143.69, abs=0.005)
        assert value[f"{base} / Type 1"] == pytest.approx(402.75, abs=0.005)
        assert value[base] == pytest.approx(93.37, abs=0.005)
        assert value["Drug / Test"] == pytest.approx(50.36, abs=0.005)
        # Develop for type 2 only although its value is negative (p. 1233): the
        # alternative is worse.
        assert res.decisions[f"{base} / Type 2 / Success"] == "Develop"
        assert res.decisions["Drug"] == "Test"
        # Range of outcomes (p. 1233): worst -$366.30 million, best $887.05 million.
        assert res.worst == pytest.approx(-366.30, abs=0.005)
        assert res.best == pytest.approx(887.05, abs=0.005)
        assert res.outcomes["probability"].sum() == pytest.approx(1.0)
        assert (res.outcomes["probability"] * res.outcomes["value"]).sum() == (
            pytest.approx(res.value)
        )

    @pytest.mark.book
    def test_incremental_value_of_developing_type_2(self):
        # p. 1233: the year-7 value of developing the type-2 drug is
        # -500 + 125 x (PV annuity, 10 %, 15 years) = $451 million; costs already
        # paid are sunk.
        res = pr.decision_tree_value(_drug_tree(), discount_rate=0.10)
        node = res.nodes.loc["Drug / Test / Phase 2 / Type 2 / Success / Develop"]
        assert node["cash_flow"] == pytest.approx(451, abs=0.5)
        assert node["incremental_value"] == pytest.approx(node["cash_flow"] / 1.1**7)

    def test_probabilities_under_optimal_policy(self):
        res = pr.decision_tree_value(_drug_tree(), discount_rate=0.10)
        nodes = res.nodes
        assert nodes.loc["Drug / Abandon", "probability"] == 0.0
        reach = nodes.loc[
            "Drug / Test / Phase 2 / Type 1 / Success / Develop", "probability"
        ]
        assert reach == pytest.approx(0.7 * 0.3 * 0.8)
        assert (
            nodes.loc[
                "Drug / Test / Phase 2 / Type 1 / Success / Abandon", "probability"
            ]
            == 0
        )
        assert list(nodes.columns) == [
            "node",
            "kind",
            "parent",
            "depth",
            "branch_probability",
            "probability",
            "optimal",
            "time",
            "cash_flow",
            "discount_rate",
            "discount_factor",
            "pv_cash_flow",
            "cumulative_pv",
            "value",
            "incremental_value",
        ]
        # Undated nodes sit at their parent's date: "Success" at year 3.
        assert nodes.loc["Drug / Test / Phase 2 / Type 1 / Success", "time"] == 3.0
        assert nodes.loc["Drug / Test / Failure", "time"] == 0.0

    def test_node_discount_rate_overrides_and_inherits(self):
        tree = pr.ChanceNode(
            "root",
            [
                (0.5, pr.EndNode("safe", 108.0, time=1, discount_rate=0.08)),
                (
                    0.5,
                    pr.ChanceNode(
                        "risky",
                        [(1.0, pr.EndNode("payoff", 112.0, time=1))],
                        discount_rate=0.12,
                    ),
                ),
            ],
        )
        res = pr.decision_tree_value(tree, discount_rate=0.10)
        assert res.value == pytest.approx(100.0)
        assert res.nodes.loc["root / risky / payoff", "discount_rate"] == 0.12

    def test_discounting_is_stage_by_stage(self):
        # A rate set on the node dated year 7 covers its stage, years 3-7; the
        # first three years stay at the tree's 10 %. The cash flow used to be
        # discounted at 8 % from today: 100 / 1.08^7 = 58.35 instead of 55.22.
        tree = pr.ChanceNode(
            "root",
            [
                (
                    1.0,
                    pr.ChanceNode(
                        "year 3",
                        [(1.0, pr.EndNode("cash", 100.0, time=7, discount_rate=0.08))],
                        time=3,
                    ),
                )
            ],
        )
        res = pr.decision_tree_value(tree, discount_rate=0.10)
        assert res.value == pytest.approx(100.0 / (1.1**3 * 1.08**4))
        assert res.value == pytest.approx(55.22, abs=0.005)
        factors = res.nodes["discount_factor"]
        assert factors["root / year 3"] == pytest.approx(1.1**-3)
        assert factors["root / year 3 / cash"] == pytest.approx(res.value / 100.0)
        # The same rate on the year-3 node covers years 0-3 as well.
        tree = pr.ChanceNode(
            "root",
            [
                (
                    1.0,
                    pr.ChanceNode(
                        "year 3",
                        [(1.0, pr.EndNode("cash", 100.0, time=7))],
                        time=3,
                        discount_rate=0.08,
                    ),
                )
            ],
        )
        assert pr.decision_tree_value(tree, discount_rate=0.10).value == (
            pytest.approx(100.0 / 1.08**7)
        )

    @pytest.mark.book
    def test_rates_that_differ_across_the_tree(self):
        # p. 1237-1238: the cash flows of a drug for both types of diabetes may be
        # safer (8 %) than those of a drug for one type (12 %). Setting the rates on
        # the development nodes (year 7) discounts years 3-7 at them and the first
        # three years at the 10 % of the tree.
        def develop(investment, cash_flow, rate):
            annuity = tvm.annuity_present_value(1.0, rate, 15)
            return pr.EndNode(
                "Develop", -investment + cash_flow * annuity, time=7, discount_rate=rate
            )

        tree = pr.ChanceNode(
            "Phase 2",
            [
                (
                    0.5,
                    pr.ChanceNode("Both", [(1.0, develop(600.0, 400.0, 0.08))], time=3),
                ),
                (
                    0.5,
                    pr.ChanceNode("One", [(1.0, develop(500.0, 125.0, 0.12))], time=3),
                ),
            ],
        )
        res = pr.decision_tree_value(tree, discount_rate=0.10)
        both = (-600.0 + 400.0 * tvm.annuity_present_value(1.0, 0.08, 15)) / (
            1.1**3 * 1.08**4
        )
        one = (-500.0 + 125.0 * tvm.annuity_present_value(1.0, 0.12, 15)) / (
            1.1**3 * 1.12**4
        )
        assert res.value == pytest.approx(0.5 * both + 0.5 * one)

    def test_undated_node_sits_at_its_parent_date(self):
        # An undated child of a year-3 node used to be dated today (time 0.0).
        tree = pr.ChanceNode(
            "root", [(1.0, pr.EndNode("sell", 200.0))], cash_flow=-50.0, time=3
        )
        res = pr.decision_tree_value(tree, discount_rate=0.10)
        assert res.value == pytest.approx(150.0 / 1.1**3)
        assert res.nodes.loc["root / sell", "time"] == 3.0

    def test_node_dated_before_its_parent(self):
        tree = pr.ChanceNode("root", [(1.0, pr.EndNode("early", 1.0, time=1))], time=3)
        with pytest.raises(ValueError, match="before its parent"):
            pr.decision_tree_value(tree)
        with pytest.raises(ValueError, match="before its parent"):
            pr.decision_tree_value(pr.EndNode("past", 1.0, time=-1.0))

    def test_rate_at_or_below_minus_100_percent(self):
        # Used to give a complex number (rate -150 %, half a year) or raise
        # ZeroDivisionError (-100 %, one year).
        half_year = pr.EndNode("x", 100.0, time=0.5)
        with pytest.raises(ValueError, match="discount_rate must be greater than -1"):
            pr.decision_tree_value(half_year, discount_rate=-1.5)
        with pytest.raises(ValueError, match="greater than -1"):
            pr.decision_tree_value(pr.EndNode("x", 100.0, time=1, discount_rate=-1.0))
        with iv.config_context(invalid="nan"):
            res = pr.decision_tree_value(half_year, discount_rate=-1.5)
        assert isinstance(res.value, float) and np.isnan(res.value)
        tree = pr.ChanceNode(
            "c",
            [
                (0.5, pr.EndNode("bad", 10.0, time=1, discount_rate=-2.0)),
                (0.5, pr.EndNode("good", 11.0, time=1)),
            ],
        )
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = pr.decision_tree_value(tree, discount_rate=0.10)
        assert np.isnan(res.value)
        assert res.nodes.loc["c / good", "pv_cash_flow"] == pytest.approx(10.0)

    def test_missing_probability_propagates(self):
        tree = pr.ChanceNode(
            "c", [(float("nan"), pr.EndNode("a", 1.0)), (0.5, pr.EndNode("b", 2.0))]
        )
        assert np.isnan(pr.decision_tree_value(tree).value)

    @given(
        st.lists(
            st.tuples(st.floats(-1e3, 1e3), st.floats(0.0, 30.0)),
            min_size=1,
            max_size=6,
        ),
        st.floats(0.0, 0.3),
    )
    @settings(max_examples=50)
    def test_chain_of_certain_branches_is_a_present_value(self, flows, rate):
        flows = sorted(flows, key=lambda flow: flow[1])  # stages run forwards
        node: object = pr.EndNode("end")
        for k, (cash, time) in enumerate(reversed(flows)):
            node = pr.ChanceNode(f"n{k}", [(1.0, node)], cash_flow=cash, time=time)
        res = pr.decision_tree_value(node, discount_rate=rate)
        expected = sum(c / (1 + rate) ** t for c, t in flows)
        assert res.value == pytest.approx(expected, rel=1e-9, abs=1e-9)

    @given(
        st.lists(
            st.tuples(
                st.floats(-1e3, 1e3), st.floats(0.0, 10.0), st.floats(-0.05, 0.3)
            ),
            min_size=1,
            max_size=6,
        )
    )
    @settings(max_examples=50)
    def test_chain_with_a_rate_per_stage_compounds_the_stages(self, stages):
        # Stage k lasts d_k years at rate r_k; the k-th cash flow is discounted
        # by the product of the factors of stages 1..k.
        times = np.cumsum([d for _, d, _ in stages])
        node: object = pr.EndNode("end")
        for k in reversed(range(len(stages))):
            cash, _, r = stages[k]
            node = pr.ChanceNode(
                f"n{k}", [(1.0, node)], cash_flow=cash, time=times[k], discount_rate=r
            )
        res = pr.decision_tree_value(node)
        factor, expected = 1.0, 0.0
        for cash, d, r in stages:
            factor /= (1 + r) ** d
            expected += cash * factor
        assert res.value == pytest.approx(expected, rel=1e-9, abs=1e-9)

    def test_invalid_probabilities(self):
        tree = pr.ChanceNode(
            "c", [(0.5, pr.EndNode("a", 1.0)), (0.4, pr.EndNode("b", 2.0))]
        )
        with pytest.raises(ValueError, match="sum to one"):
            pr.decision_tree_value(tree)
        with iv.config_context(invalid="nan"):
            assert np.isnan(pr.decision_tree_value(tree).value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            pr.decision_tree_value(tree)
        bad = pr.ChanceNode("c", [(1.5, pr.EndNode("a")), (-0.5, pr.EndNode("b"))])
        with pytest.raises(ValueError, match="between 0 and 1"):
            pr.decision_tree_value(bad)

    def test_structural_errors(self):
        with pytest.raises(TypeError, match="node"):
            pr.decision_tree_value("not a node")
        with pytest.raises(ValueError, match="choice"):
            pr.decision_tree_value(pr.DecisionNode("d", []))
        with pytest.raises(ValueError, match="branch"):
            pr.decision_tree_value(pr.ChanceNode("c", []))
        twins = pr.DecisionNode("d", [pr.EndNode("x", 1.0), pr.EndNode("x", 2.0)])
        with pytest.raises(ValueError, match="distinct names"):
            pr.decision_tree_value(twins)


# ---------------------------------------------------------------------------
# Risk-adjusted value and decision trees
# ---------------------------------------------------------------------------


class TestImpliedProbability:
    @pytest.mark.book
    def test_venture_capital_target_rate(self):
        # p. 1236-1237: $10 million of earnings in five years at a PE of 40 gives
        # an exit value of $400 million, worth $89.20 million today at a 35 %
        # target rate; at a 15 % discount rate this implies a 44.85 % probability
        # of success.
        exit_value = 10.0 * 40.0
        assert tvm.present_value(exit_value, 0.35, 5) == pytest.approx(89.21, abs=0.005)
        # Printed $89.20 (truncated); the book solves for p with 89.20.
        p = pr.implied_probability_of_success(89.20, exit_value, 0.15, 5)
        assert p == pytest.approx(0.4485, abs=5e-5)

    @given(
        st.floats(0.01, 1.0),
        st.floats(1.0, 1e4),
        st.floats(0.0, 0.3),
        st.floats(0.5, 20.0),
    )
    def test_inverts_expected_present_value(self, p, success, rate, n):
        value = p * success / (1 + rate) ** n
        assert pr.implied_probability_of_success(value, success, rate, n) == (
            pytest.approx(p, rel=1e-9)
        )

    def test_failure_value_and_kinds(self):
        out = pr.implied_probability_of_success(
            pd.Series([60.0, 80.0], index=["a", "b"]),
            110.0,
            0.10,
            1,
            failure_value=44.0,
        )
        assert list(out.index) == ["a", "b"]
        assert out["b"] == pytest.approx((88.0 - 44.0) / 66.0)
        grid = pr.implied_probability_of_success(
            50.0, 400.0, np.array([[0.1], [0.2]]), [1, 5]
        )
        assert grid.shape == (2, 2)

    def test_domain(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            pr.implied_probability_of_success(100.0, 50.0, 0.1, 1)
        with pytest.raises(ValueError, match="success_value"):
            pr.implied_probability_of_success(10.0, 50.0, 0.1, 1, failure_value=60.0)
        with iv.config_context(invalid="nan"):
            out = pr.implied_probability_of_success(
                np.array([10.0, 100.0]), 50.0, 0.1, 1
            )
        assert np.isnan(out[1]) and out[0] == pytest.approx(0.22)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            pr.implied_probability_of_success(100.0, 50.0, 0.1, 1)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def _exxon_value_per_share(oil_price):
    # Illustration 33.4, p. 1244: operating income = -6395 + 911.32 x oil price,
    # 2 % stable growth, reinvestment rate g / ROC with ROC = EBIT (1 - t) /
    # $101,629 million of capital, cost of capital 8.18 %, cash $32,007 million,
    # debt $9,400 million, 4,941.63 million shares. With ROC moving with income,
    # EBIT(1 - t)(1 - g / ROC) = EBIT(1 - t) - g x capital: linear in the price.
    ebit = -6395.0 + 911.32 * oil_price
    operating_assets = 1.02 * (ebit * (1 - 0.38) - 0.02 * 101_629.0) / (0.0818 - 0.02)
    return (operating_assets + 32_007.0 - 9_400.0) / 4941.63


def _lognormal_with_mean(mean, sigma):
    return stats.lognorm(s=sigma, scale=mean * np.exp(-0.5 * sigma**2))


class TestSimulate:
    @pytest.mark.book
    def test_exxon_base_case_illustration_33_4(self):
        # p. 1244: at $45 a barrel, with ROC rounded to 21 %, $69.43 per share.
        ebit = -6395.0 + 911.32 * 45.0
        assert ebit == pytest.approx(34_614, abs=0.5)
        ops = ebit * 1.02 * (1 - 0.38) * (1 - 0.02 / 0.21) / (0.0818 - 0.02)
        assert ops == pytest.approx(320_472, rel=5e-5)
        assert (ops + 32_007 - 9_400) / 4941.63 == pytest.approx(69.43, abs=0.005)

    def test_exxon_simulation_mean_matches_value_at_mean_price(self):
        # Illustration 33.4 ran 10,000 simulations of a lognormal oil price with a
        # $45 mean (mean value $69.59). The value is linear in the price, so the
        # expected value equals the value at the expected price: test that
        # analytically rather than the printed numbers.
        res = pr.simulate(
            _exxon_value_per_share,
            {"oil_price": _lognormal_with_mean(45.0, 0.35)},
            n_draws=20_000,
            random_state=7,
        )
        expected = _exxon_value_per_share(45.0)
        assert res.mean == pytest.approx(expected, abs=4 * res.standard_error)
        # A right-skewed price gives a median below the mean.
        assert res.median < res.mean
        assert res.probability_below(res.median) == pytest.approx(0.5, abs=1e-3)
        assert res.draws.shape == (20_000, 1)
        assert res.values.shape == (20_000,)

    def test_reproducible_with_random_state(self):
        dists = {"growth": stats.norm(0.15, 0.10), "margin": stats.uniform(0.0, 0.35)}

        def value(growth, margin):
            return 100.0 * (1 + growth) * margin

        a = pr.simulate(value, dists, n_draws=500, random_state=42)
        b = pr.simulate(value, dists, n_draws=500, random_state=42)
        c = pr.simulate(value, dists, n_draws=500, random_state=43)
        pd.testing.assert_series_equal(a.values, b.values)
        assert not np.allclose(a.values, c.values)
        gen = np.random.default_rng(42)
        d = pr.simulate(value, dists, n_draws=500, random_state=gen)
        pd.testing.assert_series_equal(a.values, d.values)

    def test_vectorized_and_loop_agree(self):
        dists = {"x": stats.norm(1.0, 0.5), "y": lambda rng, n: rng.uniform(0, 1, n)}

        def value(x, y):
            return x * 2.0 + y

        a = pr.simulate(value, dists, n_draws=300, random_state=1)
        b = pr.simulate(value, dists, n_draws=300, random_state=1, vectorized=False)
        assert_allclose(a.values, b.values)

    def test_loop_accepts_result_objects(self):
        from investval.enhancement import firm_value_from_drivers

        def value(roc, cost_of_capital):
            return firm_value_from_drivers(
                100.0,
                0.3,
                0.5,
                roc,
                5,
                cost_of_capital,
                stable_growth=0.03,
                stable_roc=0.10,
            )

        res = pr.simulate(
            value,
            {
                "roc": stats.norm(0.15, 0.03),
                "cost_of_capital": stats.uniform(0.08, 0.04),
            },
            n_draws=200,
            random_state=3,
            vectorized=False,
        )
        assert np.all(np.isfinite(res.values))

    def test_linear_value_moments_with_correlation(self):
        # Gaussian copula with normal marginals: the inputs are bivariate normal,
        # so the mean and standard deviation of a + b are known in closed form.
        rho = 0.6
        dists = {"a": stats.norm(10.0, 2.0), "b": stats.norm(5.0, 1.0)}
        res = pr.simulate(
            lambda a, b: a + b,
            dists,
            n_draws=40_000,
            correlation=[[1.0, rho], [rho, 1.0]],
            random_state=11,
        )
        sd = np.sqrt(4.0 + 1.0 + 2 * rho * 2.0)
        assert res.mean == pytest.approx(15.0, abs=4 * sd / np.sqrt(40_000))
        assert res.std == pytest.approx(sd, rel=0.02)
        corr = np.corrcoef(res.draws["a"], res.draws["b"])[0, 1]
        assert corr == pytest.approx(rho, abs=0.02)

    def test_correlation_as_labelled_frame_for_a_subset(self):
        dists = {
            "rate": stats.norm(0.04, 0.01),
            "inflation": stats.norm(0.02, 0.01),
            "margin": stats.uniform(0.1, 0.1),
        }
        corr = pd.DataFrame(
            [[1.0, 0.8], [0.8, 1.0]],
            index=["inflation", "rate"],
            columns=["inflation", "rate"],
        )
        res = pr.simulate(
            lambda rate, inflation, margin: rate + inflation + margin,
            dists,
            n_draws=20_000,
            correlation=corr,
            random_state=5,
        )
        draws = res.draws
        assert np.corrcoef(draws["rate"], draws["inflation"])[0, 1] == pytest.approx(
            0.8, abs=0.02
        )
        assert abs(np.corrcoef(draws["rate"], draws["margin"])[0, 1]) < 0.03
        # Marginal distributions survive the copula.
        assert draws["margin"].between(0.1, 0.2).all()
        assert draws["rate"].mean() == pytest.approx(0.04, abs=5e-4)

    def test_empirical_and_constant_inputs(self):
        history = np.array([-0.01, 0.0, 0.005, 0.01, 0.02])
        res = pr.simulate(
            lambda change, base: base + change,
            {"change": history, "base": 0.03},
            n_draws=1_000,
            random_state=2,
        )
        assert set(np.round(res.values - 0.03, 6)) <= set(np.round(history, 6))
        assert (res.draws["base"] == 0.03).all()
        corr = [[1.0, 0.5], [0.5, 1.0]]
        res = pr.simulate(
            lambda change, other: change + other,
            {"change": history, "other": stats.norm()},
            n_draws=2_000,
            correlation=corr,
            random_state=2,
        )
        assert set(np.round(res.draws["change"], 6)) <= set(np.round(history, 6))

    def test_summary_statistics(self):
        res = pr.simulate(
            lambda x: x, {"x": stats.uniform(0.0, 1.0)}, n_draws=10_000, random_state=0
        )
        assert res.mean == pytest.approx(0.5, abs=0.01)
        assert res.std == pytest.approx(np.sqrt(1 / 12), rel=0.02)
        assert res.standard_error == pytest.approx(res.std / 100.0)
        assert res.minimum >= 0.0 and res.maximum <= 1.0
        assert list(res.percentiles.index) == [1, 5, 10, 25, 50, 75, 90, 95, 99]
        assert res.percentiles[50] == pytest.approx(res.median)
        assert res.quantile(0.2) == pytest.approx(0.2, abs=0.02)
        assert res.probability_below(0.25) == pytest.approx(0.25, abs=0.02)
        text = res.summary()
        assert "percentiles" in text and len(text.splitlines()) < 40

    def test_invalid_draws_are_left_out_of_every_statistic(self):
        # A cost of capital uniform on [0, 10 %] against 3 % growth: about 30 % of
        # the draws have no value (nan under the nan policy). Every statistic used
        # to be nan and probability_below counted the nan draws as "not below".
        def value(k):
            with iv.config_context(invalid="nan"):
                return tvm.growing_perpetuity_present_value(10.0, k, 0.03)

        with pytest.warns(InvalidInputWarning, match="draws have no finite value"):
            res = pr.simulate(
                value, {"k": stats.uniform(0.0, 0.10)}, n_draws=10_000, random_state=0
            )
        v = res.values.to_numpy()
        finite = v[np.isfinite(v)]
        assert res.n_invalid == v.size - finite.size
        assert 0.25 < res.n_invalid / v.size < 0.35
        assert res.mean == pytest.approx(finite.mean())
        assert res.median == pytest.approx(np.median(finite))
        assert res.std == pytest.approx(finite.std(ddof=1))
        assert res.standard_error == pytest.approx(res.std / np.sqrt(finite.size))
        assert (res.minimum, res.maximum) == (finite.min(), finite.max())
        assert_allclose(res.percentiles, np.percentile(finite, res.percentiles.index))
        assert res.probability_below(200.0) == pytest.approx(np.mean(finite < 200.0))
        assert res.quantile(0.2) == pytest.approx(np.quantile(finite, 0.2))
        assert "n_invalid" in res.summary()

    def test_infinite_draws_are_invalid(self):
        with pytest.warns(InvalidInputWarning, match="2 of 4"):
            res = pr.simulate(
                lambda x: np.where(x > 2.5, np.inf, x),
                {"x": lambda rng, n: np.array([1.0, 2.0, 3.0, 4.0])},
                n_draws=4,
            )
        assert res.n_invalid == 2
        assert (res.mean, res.maximum) == (1.5, 2.0)
        assert res.probability_below(np.inf) == 1.0

    def test_no_finite_draw(self):
        with pytest.warns(InvalidInputWarning):
            res = pr.simulate(
                lambda x: np.full_like(x, np.nan), {"x": stats.norm()}, n_draws=10
            )
        assert res.n_invalid == 10
        assert np.isnan(res.mean) and np.isnan(res.std) and np.isnan(res.minimum)
        assert res.percentiles.isna().all()
        assert np.isnan(res.probability_below(0.0)) and np.isnan(res.quantile(0.5))

    def test_all_finite_draws_report_none_invalid(self):
        res = pr.simulate(lambda x: x, {"x": stats.norm()}, n_draws=50, random_state=1)
        assert res.n_invalid == 0
        assert np.isnan(res.probability_below(float("nan")))

    def test_margin_of_safety_threshold(self):
        # Box on p. 1246: a 20 % margin of safety means buying below the value
        # that 20 % of the simulated outcomes fall short of.
        res = pr.simulate(
            lambda x: x, {"x": stats.norm(100.0, 10.0)}, n_draws=20_000, random_state=4
        )
        threshold = res.quantile(0.20)
        assert res.probability_below(threshold) == pytest.approx(0.20, abs=1e-3)
        assert threshold == pytest.approx(100.0 - 0.8416 * 10.0, abs=0.4)

    def test_errors(self):
        dists = {"x": stats.norm()}
        with pytest.raises(ValueError, match="n_draws"):
            pr.simulate(lambda x: x, dists, n_draws=1)
        with pytest.raises(TypeError, match="n_draws"):
            pr.simulate(lambda x: x, dists, n_draws=10.5)
        with pytest.raises(TypeError, match="distribution"):
            pr.simulate(lambda x: x, {"x": "normal"}, n_draws=10)
        with pytest.raises(ValueError, match="one value per draw"):
            pr.simulate(lambda x: 1.0, dists, n_draws=10)
        with pytest.raises(ValueError, match="positive semi-definite"):
            pr.simulate(
                lambda x, y: x + y,
                {"x": stats.norm(), "y": stats.norm()},
                n_draws=10,
                correlation=[[1.0, 1.5], [1.5, 1.0]],
            )
        with pytest.raises(ValueError, match="unknown"):
            pr.simulate(
                lambda x: x,
                dists,
                n_draws=10,
                correlation=pd.DataFrame([[1.0]], index=["z"], columns=["z"]),
            )
        with pytest.raises(TypeError, match="correlated"):
            pr.simulate(
                lambda x, y: x + y,
                {"x": stats.norm(), "y": lambda rng, n: rng.normal(size=n)},
                n_draws=10,
                correlation=[[1.0, 0.2], [0.2, 1.0]],
            )
        with pytest.raises(ValueError, match="shape"):
            pr.simulate(
                lambda x, y: x + y,
                {"x": stats.norm(), "y": stats.norm()},
                n_draws=10,
                correlation=np.eye(3),
            )
        with pytest.raises(ValueError, match="percentiles"):
            pr.simulate(lambda x: x, dists, n_draws=10, percentiles=(50, 120))


class TestProbabilisticApproach:
    def test_table_33_1(self):
        # Table 33.1, p. 1253.
        assert (
            pr.probabilistic_approach(
                continuous=False, correlated=False, sequential=True
            )
            == "decision tree"
        )
        assert (
            pr.probabilistic_approach(
                continuous=False, correlated=True, sequential=False
            )
            == "scenario analysis"
        )
        for correlated in (True, False):
            for sequential in (True, False):
                assert (
                    pr.probabilistic_approach(
                        continuous=True, correlated=correlated, sequential=sequential
                    )
                    == "simulation"
                )

    def test_combinations_outside_the_table(self):
        # Concurrent discrete risks suit scenario analysis; correlated risks are
        # hard to put in a tree (p. 1253).
        assert (
            pr.probabilistic_approach(
                continuous=False, correlated=False, sequential=False
            )
            == "scenario analysis"
        )
        assert (
            pr.probabilistic_approach(
                continuous=False, correlated=True, sequential=True
            )
            == "scenario analysis"
        )
