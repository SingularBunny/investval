from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from investval._results import Result
from investval.dcf import (
    ApproachChoiceResult,
    DCFModelChoiceResult,
    ManagementCaseResult,
    MultipleChoiceResult,
    ValuationSignalResult,
    choose_approach,
    choose_dcf_model,
    choose_management_case,
    choose_multiple,
    valuation_signal,
)
from investval.dcf._selection import APPROACHES, SECTOR_MULTIPLES


def _text(result):
    """All reasons of a result as one string."""
    return " ".join(result.reasons)


def _flat(text):
    """Collapse whitespace so wrapped lines compare equal to one line."""
    return " ".join(text.split())


# Votes read off figures 34.2-34.7, pp. 1264-1268 (Russian ed.): each answer
# points to the approaches at its end of the figure's scale.
FIGURE_VOTES = {
    # Fig. 34.2, p. 1264: separable, marketable assets (mature firms) ->
    # liquidation or replacement value; linked assets (growth firms) -> others.
    "separable_assets": {
        True: {"liquidation"},
        False: {"dcf", "relative", "option_pricing"},
    },
    # Fig. 34.3, p. 1265: cash flows now -> DCF or relative; contingent cash
    # flows -> option pricing; never -> relative.
    "cash_flows": {
        "current": {"dcf", "relative"},
        "contingent": {"option_pricing"},
        "none": {"relative"},
    },
    # Fig. 34.4, p. 1266: unique asset -> DCF or option pricing; many similar
    # priced assets -> relative.
    "unique": {True: {"dcf", "option_pricing"}, False: {"relative"}},
    # Fig. 34.5, p. 1266: very short horizon -> liquidation, then relative and
    # option pricing in the middle, long horizon -> DCF.
    "horizon": {
        "very_short": {"liquidation"},
        "short": {"relative"},
        "medium": {"relative", "option_pricing"},
        "long": {"dcf"},
    },
    # Fig. 34.6, p. 1267: market-neutral analyst -> relative; a view on the
    # market, judged on an absolute basis -> DCF and option pricing.
    "purpose": {"relative": {"relative"}, "intrinsic": {"dcf", "option_pricing"}},
    # Fig. 34.7, p. 1268: markets right on average -> relative; asset and
    # financial markets diverge -> liquidation; markets correct their
    # mistakes -> DCF and option pricing.
    "market_view": {
        "right_on_average": {"relative"},
        "assets_diverge": {"liquidation"},
        "corrects": {"dcf", "option_pricing"},
    },
}

RESULTS = [
    choose_approach(),
    choose_dcf_model(growth=0.10, economy_growth=0.04),
    choose_multiple(sector="retail"),
    choose_management_case(investor="acquirer"),
    valuation_signal(price=70.0, dcf_value=30.0, relative_value=80.0),
]


class TestResults:
    @pytest.mark.parametrize("result", RESULTS, ids=lambda r: type(r).__name__)
    def test_frozen_result_with_reasons(self, result):
        assert isinstance(result, Result)
        names = [f.name for f in dataclasses.fields(result)]
        assert not {"summary", "to_dict", "to_series"} & set(names)
        assert "reasons" in names
        assert isinstance(result.reasons, tuple)
        assert result.reasons
        assert all(isinstance(r, str) and r.endswith(".") for r in result.reasons)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.reasons = ()

    @pytest.mark.parametrize("result", RESULTS, ids=lambda r: type(r).__name__)
    def test_summary_lists_the_reasons(self, result):
        text = _flat(result.summary())
        assert text.startswith(type(result).__name__)
        assert "reasons:" in text
        for reason in result.reasons:
            assert _flat(reason) in text

    @pytest.mark.parametrize("result", RESULTS, ids=lambda r: type(r).__name__)
    def test_summary_lines_are_short_and_keep_citations_whole(self, result):
        lines = result.summary().splitlines()
        assert all(len(line) <= 79 for line in lines if " " in line.strip())
        assert not any(line.endswith(("fig.", " p.", "pp.")) for line in lines)

    def test_summary_lists_alternatives_and_functions(self):
        text = choose_approach().summary()
        assert "alternatives:\n- relative\n- option_pricing" in text
        assert "functions:\n- investval.dcf.choose_dcf_model" in text
        assert "votes:" in text

    @pytest.mark.parametrize("result", RESULTS, ids=lambda r: type(r).__name__)
    def test_html_lists_the_reasons(self, result):
        html = result._repr_html_()
        assert f"<strong>{type(result).__name__}</strong>" in html
        assert "<code>reasons</code>" in html
        assert html.count("<li>") >= len(result.reasons)

    def test_html_escapes_text(self):
        result = ManagementCaseResult(case="optimal", reasons=("a < b & c.",))
        assert "<li>a &lt; b &amp; c.</li>" in result._repr_html_()

    def test_scalar_views(self):
        series = choose_dcf_model(growth=0.30, economy_growth=0.04).to_series()
        assert series["function"] == "investval.dcf.fcfe_three_stage"
        assert "reasons" not in series.index


class TestChooseApproach:
    def test_defaults(self):
        # A firm with current cash flows, linked assets and comparables,
        # valued by a long-term investor who expects markets to correct.
        choice = choose_approach()
        assert isinstance(choice, ApproachChoiceResult)
        assert choice.approach == "dcf"
        assert choice.votes.to_dict() == {
            "dcf": 5,
            "relative": 3,
            "option_pricing": 3,
            "liquidation": 0,
        }
        assert choice.alternatives == ("relative", "option_pricing")
        assert list(choice.votes.index) == list(APPROACHES)
        assert APPROACHES == ("dcf", "relative", "option_pricing", "liquidation")

    @pytest.mark.book
    def test_votes_add_up_the_figures(self):
        # Figures 34.2-34.7, pp. 1264-1268 (Russian ed.), every combination
        # of answers.
        names = list(FIGURE_VOTES)
        for values in itertools.product(*(FIGURE_VOTES[n] for n in names)):
            answers = dict(zip(names, values, strict=True))
            choice = choose_approach(**answers)
            expected = dict.fromkeys(APPROACHES, 0)
            for name, value in answers.items():
                for approach in FIGURE_VOTES[name][value]:
                    expected[approach] += 1
            assert choice.votes.to_dict() == expected, answers
            ranked = sorted(APPROACHES, key=lambda a: -expected[a])  # stable
            if answers["cash_flows"] == "none":
                assert choice.approach == "relative"
                assert choice.alternatives == ()
            elif answers["cash_flows"] == "contingent":
                assert choice.approach == "option_pricing"
            else:
                assert choice.approach == ranked[0]
            others = [a for a in ranked if a != choice.approach and expected[a]]
            if answers["cash_flows"] != "none":
                assert choice.alternatives == tuple(others)

    @pytest.mark.book
    @pytest.mark.parametrize(
        ("factor", "figure", "page"),
        [
            ("separable_assets", "34.2", "1264"),
            ("cash_flows", "34.3", "1265"),
            ("unique", "34.4", "1266"),
            ("horizon", "34.5", "1266"),
            ("purpose", "34.6", "1267"),
            ("market_view", "34.7", "1268"),
        ],
    )
    def test_each_factor_gives_one_reason_citing_its_figure(self, factor, figure, page):
        for value in FIGURE_VOTES[factor]:
            choice = choose_approach(**{factor: value})
            cited = [r for r in choice.reasons if f"fig. {figure}" in r]
            assert len(cited) == 1, (factor, value)
            assert page in cited[0]

    @pytest.mark.book
    def test_marketable_assets_point_to_liquidation(self):
        # Fig. 34.2, p. 1264 (Russian ed.): a real estate company whose
        # properties can be sold one by one, valued by someone who expects to
        # sell them now and believes asset markets diverge from financial
        # markets (fig. 34.5, 34.7).
        choice = choose_approach(
            separable_assets=True, horizon="very_short", market_view="assets_diverge"
        )
        assert choice.approach == "liquidation"
        assert choice.votes["liquidation"] == 3
        assert choice.functions[0] == "investval.dcf.liquidation_value_book"
        assert "separable" in _text(choice)

    @pytest.mark.book
    def test_linked_assets_point_away_from_liquidation(self):
        # Fig. 34.2, p. 1264: the razors and shaving cream of Gillette cannot
        # be separated, and growth assets are hard to identify or sell.
        separable = choose_approach(separable_assets=True)
        linked = choose_approach(separable_assets=False)
        assert (linked.votes - separable.votes).to_dict() == {
            "dcf": 1,
            "relative": 1,
            "option_pricing": 1,
            "liquidation": -1,
        }

    @pytest.mark.book
    def test_contingent_cash_flows_go_to_option_pricing(self):
        # Fig. 34.3, p. 1265 (Russian ed.): patents, undeveloped reserves and
        # land produce cash flows only if a contingency occurs; value them with
        # option pricing models even when the other answers favour multiples
        # (here relative valuation has 5 votes against 2).
        choice = choose_approach(
            cash_flows="contingent",
            horizon="short",
            purpose="relative",
            market_view="right_on_average",
        )
        assert choice.votes["relative"] == 5
        assert choice.votes["option_pricing"] == 2
        assert choice.approach == "option_pricing"
        assert choice.alternatives == ("relative", "dcf")
        assert choice.functions == (
            "investval.options.option_to_delay",
            "investval.options.option_to_expand",
            "investval.options.equity_as_call",
        )
        text = _text(choice)
        assert "contingent" in text and "hard rule" in text.lower()

    @pytest.mark.book
    def test_assets_without_cash_flows_only_relative(self):
        # Fig. 34.3, p. 1265: owner-occupied homes, baseball card collections
        # and art can be valued only with relative valuation models.
        choice = choose_approach(cash_flows="none", unique=True, horizon="long")
        assert choice.approach == "relative"
        assert choice.alternatives == ()
        assert choice.votes["dcf"] > choice.votes["relative"]
        assert choice.functions == (
            "investval.dcf.choose_multiple",
            "relative valuation (chapters 17-20)",
        )
        assert "only" in _text(choice)

    @pytest.mark.book
    def test_unique_assets_favour_dcf_and_options(self):
        # Fig. 34.4, pp. 1265-1266 (Russian ed.): the more unique the firm,
        # the less reliable relative valuation.
        unique = choose_approach(unique=True)
        common = choose_approach(unique=False)
        assert (unique.votes - common.votes).to_dict() == {
            "dcf": 1,
            "relative": -1,
            "option_pricing": 1,
            "liquidation": 0,
        }
        assert "unique" in _text(unique)
        assert "similar" in _text(common)

    @pytest.mark.book
    @pytest.mark.parametrize(
        ("horizon", "approach"),
        [
            ("very_short", "dcf"),
            ("short", "dcf"),
            ("medium", "dcf"),
            ("long", "dcf"),
        ],
    )
    def test_horizon(self, horizon, approach):
        # Fig. 34.5, p. 1266 (Russian ed.): the horizon adds one vote to the
        # approaches at its point of the scale; with the other defaults DCF
        # still wins (4 or 5 votes).
        choice = choose_approach(horizon=horizon)
        assert choice.approach == approach
        base = choose_approach(horizon="long").votes - pd.Series(
            {"dcf": 1, "relative": 0, "option_pricing": 0, "liquidation": 0}
        )
        gained = {a for a, n in (choice.votes - base).items() if n}
        assert gained == FIGURE_VOTES["horizon"][horizon]

    @pytest.mark.book
    def test_short_horizon_and_relative_purpose_point_to_multiples(self):
        # Pp. 1266-1267 (Russian ed.): relative valuation is used for equity
        # research and portfolio management; a steel analyst judged against
        # other steel analysts needs multiples (fig. 34.5, 34.6).
        choice = choose_approach(
            horizon="short", purpose="relative", market_view="right_on_average"
        )
        assert choice.approach == "relative"
        assert choice.votes["relative"] == 6
        assert choice.functions[-1] == "relative valuation (chapters 17-20)"
        text = _text(choice)
        assert "market-neutral" in text and "right on average" in text

    @pytest.mark.book
    def test_intrinsic_purpose_and_corrections_favour_dcf_and_options(self):
        # Fig. 34.6, p. 1267, and fig. 34.7, pp. 1267-1268 (Russian ed.).
        intrinsic = choose_approach(purpose="intrinsic", market_view="corrects")
        relative = choose_approach(purpose="relative", market_view="right_on_average")
        assert (intrinsic.votes - relative.votes).to_dict() == {
            "dcf": 2,
            "relative": -2,
            "option_pricing": 2,
            "liquidation": 0,
        }
        assert "intrinsic" in _text(intrinsic)
        diverge = choose_approach(market_view="assets_diverge")
        assert diverge.votes["liquidation"] == 1

    def test_ties_follow_the_order_of_approaches(self):
        # dcf and relative both have 4 votes: dcf comes first.
        choice = choose_approach(horizon="short")
        assert choice.votes["dcf"] == choice.votes["relative"] == 4
        assert choice.approach == "dcf"
        assert choice.alternatives == ("relative", "option_pricing")
        # relative and liquidation both have 3 votes: relative comes first.
        choice = choose_approach(
            separable_assets=True,
            horizon="very_short",
            purpose="relative",
            market_view="assets_diverge",
        )
        assert choice.votes["relative"] == choice.votes["liquidation"] == 3
        assert choice.approach == "relative"
        assert choice.alternatives == ("liquidation", "dcf")

    def test_functions_for_dcf(self):
        functions = choose_approach().functions
        assert functions[0] == "investval.dcf.choose_dcf_model"
        for family in ("ddm", "fcfe", "fcff"):
            assert f"investval.dcf.{family}_two_stage" in functions
        for name in ("ddm_gordon", "fcfe_stable", "fcff_stable", "apv"):
            assert f"investval.dcf.{name}" in functions
        assert all(f.startswith("investval.dcf.") for f in functions)

    @pytest.mark.book
    def test_option_pricing_comes_with_the_books_cautions(self):
        # P. 1280 (Russian ed.): use options sparingly, opportunities are not
        # always options, do not count the same option twice.
        choice = choose_approach(cash_flows="contingent")
        text = _text(choice)
        assert "1280" in text
        assert "sparingly" in text and "twice" in text

    def test_reasons_explain_the_vote(self):
        text = _text(choose_approach())
        assert "most votes" in text.lower()

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("cash_flows", "sometimes"),
            ("cash_flows", None),
            ("unique", "yes"),
            ("separable_assets", None),
            ("horizon", "forever"),
            ("purpose", "fun"),
            ("market_view", "efficient"),
        ],
    )
    def test_invalid_options(self, name, value):
        with pytest.raises(ValueError, match=name):
            choose_approach(**{name: value})

    def test_keyword_only(self):
        with pytest.raises(TypeError):
            choose_approach("current")


class TestChooseDCFModel:
    # Figure 34.8, p. 1274, and pp. 1268-1273 (Russian ed.).

    def test_result(self):
        choice = choose_dcf_model(growth=0.03, economy_growth=0.04)
        assert isinstance(choice, DCFModelChoiceResult)
        assert (choice.cash_flow, choice.earnings, choice.growth_pattern) == (
            "fcfe",
            "current",
            "stable",
        )
        assert choice.function == "investval.dcf.fcfe_stable"
        assert all(("p. " in r or "pp. " in r) for r in choice.reasons)
        assert "34.8" in _text(choice)

    # --- Cash flows to discount (pp. 1268-1270) ---------------------------

    @pytest.mark.book
    def test_cash_flows_cannot_be_estimated(self):
        # P. 1270 (Russian ed.): no reliable information on debt payments and
        # reinvestment, or no clear definition of debt (financial service
        # firms, ch. 21): discount dividends ("No" branch of fig. 34.8).
        choice = choose_dcf_model(
            growth=0.03, economy_growth=0.04, cash_flows_estimable=False
        )
        assert choice.cash_flow == "dividends"
        assert choice.function == "investval.dcf.ddm_gordon"
        assert "dividend" in _text(choice) and "1270" in _text(choice)

    @pytest.mark.book
    def test_only_dividends_can_be_expected(self):
        # P. 1270: significant restrictions on buybacks and no control over
        # management leave dividends as the only cash flow to expect, whatever
        # the leverage.
        choice = choose_dcf_model(
            growth=0.08, economy_growth=0.04, dividends_only=True, stable_leverage=False
        )
        assert choice.cash_flow == "dividends"
        assert choice.function == "investval.dcf.ddm_two_stage"
        assert "buyback" in _text(choice)

    @pytest.mark.book
    def test_stable_leverage_values_equity(self):
        # Fig. 34.8 and pp. 1268-1270: with stable leverage the two approaches
        # need much the same inputs; value equity with FCFE, which may be
        # higher or lower than dividends.
        choice = choose_dcf_model(growth=0.03, economy_growth=0.04)
        assert choice.cash_flow == "fcfe"
        assert "free cash flows to equity" in _text(choice)

    @pytest.mark.book
    def test_unstable_leverage_values_the_firm(self):
        # Pp. 1268-1269 (Russian ed.): with too much or too little debt,
        # moving to a target, the firm approach is much simpler and less
        # sensitive to errors. Figure 34.8 of the Russian edition prints
        # "FCFE" under "Нестабильный рычаг" too; the text and the original
        # edition give FCFF: misprint.
        choice = choose_dcf_model(
            growth=0.03, economy_growth=0.04, stable_leverage=False
        )
        assert choice.cash_flow == "fcff"
        assert choice.function == "investval.dcf.fcff_stable"
        text = _text(choice)
        assert "free cash flows to the firm" in text and "1269" in text

    @pytest.mark.book
    def test_dollar_debt_uses_apv(self):
        # P. 1269 (Russian ed.): an analyst who prefers dollar debt to debt
        # ratios can switch to the adjusted present value approach.
        choice = choose_dcf_model(
            growth=0.30, economy_growth=0.04, stable_leverage=False, dollar_debt=True
        )
        assert choice.cash_flow == "apv"
        assert choice.function == "investval.dcf.apv"
        assert choice.growth_pattern == "three_stage"
        assert "adjusted present value" in _text(choice)

    def test_dollar_debt_matters_only_with_unstable_leverage(self):
        choice = choose_dcf_model(growth=0.03, economy_growth=0.04, dollar_debt=True)
        assert choice.cash_flow == "fcfe"
        choice = choose_dcf_model(
            growth=0.03,
            economy_growth=0.04,
            cash_flows_estimable=False,
            stable_leverage=False,
            dollar_debt=True,
        )
        assert choice.cash_flow == "dividends"

    @pytest.mark.parametrize(
        ("options", "growth", "function"),
        [
            ({"cash_flows_estimable": False}, 0.03, "investval.dcf.ddm_gordon"),
            ({"cash_flows_estimable": False}, 0.10, "investval.dcf.ddm_two_stage"),
            ({"cash_flows_estimable": False}, 0.30, "investval.dcf.ddm_three_stage"),
            ({}, 0.03, "investval.dcf.fcfe_stable"),
            ({}, 0.10, "investval.dcf.fcfe_two_stage"),
            ({}, 0.30, "investval.dcf.fcfe_three_stage"),
            ({"stable_leverage": False}, 0.03, "investval.dcf.fcff_stable"),
            ({"stable_leverage": False}, 0.10, "investval.dcf.fcff_two_stage"),
            ({"stable_leverage": False}, 0.30, "investval.dcf.fcff_three_stage"),
            (
                {"stable_leverage": False, "dollar_debt": True},
                0.03,
                "investval.dcf.apv",
            ),
            (
                {"stable_leverage": False, "dollar_debt": True},
                0.10,
                "investval.dcf.apv",
            ),
        ],
    )
    def test_function_for_each_cash_flow_and_growth_pattern(
        self, options, growth, function
    ):
        choice = choose_dcf_model(growth=growth, economy_growth=0.04, **options)
        assert choice.function == function

    # --- Earnings (pp. 1270-1272) -----------------------------------------

    @pytest.mark.book
    def test_current_earnings(self):
        # Fig. 34.8: positive and normal earnings are the base.
        choice = choose_dcf_model(growth=0.03, economy_growth=0.04)
        assert choice.earnings == "current"
        assert "current earnings" in _text(choice)

    @pytest.mark.book
    def test_temporary_problem_normalizes_earnings(self):
        # Pp. 1270-1271 (Russian ed.): cyclical firms, one-off charges and
        # restructuring: replace current earnings with normalized earnings.
        choice = choose_dcf_model(
            growth=0.02,
            economy_growth=0.04,
            earnings_positive_normal=False,
            temporary=True,
        )
        assert choice.earnings == "normalized"
        assert choice.growth_pattern == "stable"
        assert choice.function == "investval.dcf.fcfe_stable"
        assert "normalized" in _text(choice) and "cyclical" in _text(choice)

    @pytest.mark.book
    def test_likely_survivor_restores_margins(self):
        # P. 1271: a troubled firm that will probably survive: move its
        # operating margins gradually back to healthy levels.
        choice = choose_dcf_model(
            growth=0.10,
            economy_growth=0.04,
            earnings_positive_normal=False,
            temporary=False,
            survival_likely=True,
        )
        assert choice.earnings == "restore_margins"
        assert choice.growth_pattern == "two_stage"
        assert "margins" in _text(choice) and "1271" in _text(choice)

    @pytest.mark.book
    def test_doomed_firm_with_high_debt_is_an_option(self):
        # P. 1271 (Russian ed.): for a firm likely to go bankrupt only option
        # pricing models (if leverage is high) or liquidation value give
        # meaningful values. Figure 34.8 of the Russian edition prints
        # "Оцените ликвидационную стоимость" under both answers to "У фирмы
        # крупный долг?"; the text and the original edition give the option to
        # liquidate for "Да": misprint.
        choice = choose_dcf_model(
            growth=-0.05,
            economy_growth=0.04,
            earnings_positive_normal=False,
            temporary=False,
            survival_likely=False,
            high_debt=True,
        )
        assert choice.earnings == "equity_as_option"
        assert choice.growth_pattern is None
        assert choice.function == "investval.options.equity_as_call"
        assert "option to liquidate" in _text(choice)

    @pytest.mark.book
    def test_doomed_firm_with_little_debt_is_liquidated(self):
        # P. 1271 and fig. 34.8: little debt -> liquidation value.
        choice = choose_dcf_model(
            growth=-0.05,
            economy_growth=0.04,
            earnings_positive_normal=False,
            temporary=False,
            survival_likely=False,
            high_debt=False,
        )
        assert choice.earnings == "liquidation"
        assert choice.growth_pattern is None
        assert choice.function == "investval.dcf.liquidation_value_book"
        assert "liquidation value" in _text(choice)

    def test_terminal_earnings_branch_ignores_cash_flow_choice(self):
        choice = choose_dcf_model(
            growth=0.30,
            economy_growth=0.04,
            stable_leverage=False,
            dollar_debt=True,
            earnings_positive_normal=False,
            temporary=False,
            survival_likely=False,
            high_debt=True,
        )
        assert choice.cash_flow == "apv"
        assert choice.function == "investval.options.equity_as_call"

    @pytest.mark.parametrize(
        ("answers", "question"),
        [
            ({"earnings_positive_normal": False}, "temporary"),
            (
                {"earnings_positive_normal": False, "temporary": False},
                "survival_likely",
            ),
            (
                {
                    "earnings_positive_normal": False,
                    "temporary": False,
                    "survival_likely": False,
                },
                "high_debt",
            ),
        ],
    )
    def test_missing_answers(self, answers, question):
        with pytest.raises(ValueError, match=question):
            choose_dcf_model(growth=0.03, economy_growth=0.04, **answers)

    def test_answers_off_the_branch_are_not_needed(self):
        choice = choose_dcf_model(
            growth=0.03, economy_growth=0.04, temporary=None, high_debt=None
        )
        assert choice.earnings == "current"

    # --- Growth pattern (pp. 1272-1273) -----------------------------------

    @pytest.mark.book
    @pytest.mark.parametrize("growth", [0.035, 0.04, 0.0, -0.03])
    def test_growth_at_or_below_the_economy_is_stable(self, growth):
        # P. 1272 (Russian ed.): stable firms grow at or below the nominal
        # growth rate of the economy; their growth may be negative.
        choice = choose_dcf_model(
            growth=growth, economy_growth=0.04, time_limited_advantage=True
        )
        assert choice.growth_pattern == "stable"
        assert "stable growth" in _text(choice)

    @pytest.mark.book
    def test_time_limited_advantage_gives_two_stages(self):
        # Pp. 1272-1273 (Russian ed.) and fig. 34.8: growth from legal barriers
        # (patents, licences) drops abruptly to the stable rate when they
        # expire, even for a fast-growing firm.
        choice = choose_dcf_model(
            growth=0.30, economy_growth=0.04, time_limited_advantage=True
        )
        assert choice.growth_pattern == "two_stage"
        assert choice.function == "investval.dcf.fcfe_two_stage"
        assert "patent" in _text(choice) and "abruptly" in _text(choice)

    @pytest.mark.book
    def test_moderate_growth_gives_two_stages(self):
        # P. 1272 (Russian ed.): growth within 8-10 % of the economy's growth
        # is moderate; a two-stage model gives enough flexibility.
        choice = choose_dcf_model(growth=0.12, economy_growth=0.04)
        assert choice.growth_pattern == "two_stage"
        assert "moderate" in _text(choice)

    def test_moderate_growth_boundary_is_inclusive(self):
        # 0.14 - 0.04 is 0.10000000000000002 in floating point.
        choice = choose_dcf_model(growth=0.14, economy_growth=0.04)
        assert choice.growth_pattern == "two_stage"

    @pytest.mark.book
    def test_high_growth_gives_three_stages(self):
        # P. 1272: fast-growing firms need a longer transition: three-stage or
        # n-stage models.
        choice = choose_dcf_model(growth=0.25, economy_growth=0.04)
        assert choice.growth_pattern == "three_stage"
        text = _text(choice)
        assert "three-stage" in text and "investval.dcf.fcfe_n_stage" in text

    @pytest.mark.book
    def test_general_advantages_erode_gradually(self):
        # Pp. 1272-1273 and fig. 34.8 (Russian ed.): advantages without a time
        # limit (brand, economies of scale) erode gradually as competitors
        # enter; the nature of the advantage, the competence of management and
        # the ease of entry set the pace.
        choice = choose_dcf_model(
            growth=0.25, economy_growth=0.04, time_limited_advantage=False
        )
        assert choice.growth_pattern == "three_stage"
        text = _text(choice)
        assert "brand" in text and "gradually" in text
        assert "management" in text and "entry" in text

    def test_moderate_growth_without_time_limit_stays_two_stage(self):
        choice = choose_dcf_model(
            growth=0.08, economy_growth=0.04, time_limited_advantage=False
        )
        assert choice.growth_pattern == "two_stage"
        assert "gradually" in _text(choice) and "management" in _text(choice)
        # Momentum alone says nothing about the advantages.
        choice = choose_dcf_model(growth=0.08, economy_growth=0.04)
        assert "management" not in _text(choice)

    @pytest.mark.parametrize(
        ("margin", "pattern"),
        [(0.0, "three_stage"), (0.05, "three_stage"), (0.08, "two_stage")],
    )
    def test_moderate_growth_margin(self, margin, pattern):
        choice = choose_dcf_model(
            growth=0.10, economy_growth=0.04, moderate_growth_margin=margin
        )
        assert choice.growth_pattern == pattern

    @pytest.mark.parametrize(
        ("growth", "economy", "pattern"),
        [
            (np.float64(0.20), 0.04, "three_stage"),
            (0.05, np.float64(0.04), "two_stage"),
            (0, 0.04, "stable"),
        ],
    )
    def test_numeric_types(self, growth, economy, pattern):
        choice = choose_dcf_model(growth=growth, economy_growth=economy)
        assert choice.growth_pattern == pattern

    # --- The book's profiles (user guide) ---------------------------------

    @pytest.mark.book
    def test_profiles(self):
        # Fig. 34.8 (Russian ed. p. 1274) applied to typical firms.
        utility = choose_dcf_model(growth=0.03, economy_growth=0.04)
        assert utility.function == "investval.dcf.fcfe_stable"
        drug_firm = choose_dcf_model(
            growth=0.25, economy_growth=0.04, time_limited_advantage=True
        )
        assert drug_firm.function == "investval.dcf.fcfe_two_stage"
        young_brand = choose_dcf_model(
            growth=0.40,
            economy_growth=0.04,
            stable_leverage=False,
            earnings_positive_normal=False,
            temporary=False,
            survival_likely=True,
            time_limited_advantage=False,
        )
        assert young_brand.earnings == "restore_margins"
        assert young_brand.function == "investval.dcf.fcff_three_stage"
        distressed = choose_dcf_model(
            growth=-0.10,
            economy_growth=0.04,
            stable_leverage=False,
            earnings_positive_normal=False,
            temporary=False,
            survival_likely=False,
            high_debt=True,
        )
        assert distressed.function == "investval.options.equity_as_call"

    # --- Invariants and invalid inputs ------------------------------------

    @given(
        growth=st.floats(-0.5, 1.0),
        economy_growth=st.floats(-0.05, 0.15),
        cash_flows_estimable=st.booleans(),
        dividends_only=st.booleans(),
        stable_leverage=st.booleans(),
        dollar_debt=st.booleans(),
        earnings_positive_normal=st.booleans(),
        temporary=st.booleans(),
        survival_likely=st.booleans(),
        high_debt=st.booleans(),
        time_limited_advantage=st.sampled_from([True, False, None]),
        moderate_growth_margin=st.floats(0.0, 0.3),
    )
    def test_always_a_valid_combination(
        self,
        growth,
        economy_growth,
        cash_flows_estimable,
        dividends_only,
        stable_leverage,
        dollar_debt,
        earnings_positive_normal,
        temporary,
        survival_likely,
        high_debt,
        time_limited_advantage,
        moderate_growth_margin,
    ):
        choice = choose_dcf_model(
            growth=growth,
            economy_growth=economy_growth,
            cash_flows_estimable=cash_flows_estimable,
            dividends_only=dividends_only,
            stable_leverage=stable_leverage,
            dollar_debt=dollar_debt,
            earnings_positive_normal=earnings_positive_normal,
            temporary=temporary,
            survival_likely=survival_likely,
            high_debt=high_debt,
            time_limited_advantage=time_limited_advantage,
            moderate_growth_margin=moderate_growth_margin,
        )
        assert choice.cash_flow in ("dividends", "fcfe", "fcff", "apv")
        assert choice.earnings in (
            "current",
            "normalized",
            "restore_margins",
            "equity_as_option",
            "liquidation",
        )
        dividends = not cash_flows_estimable or dividends_only
        assert (choice.cash_flow == "dividends") == dividends
        if not dividends:
            expected = "fcfe" if stable_leverage else ("apv" if dollar_debt else "fcff")
            assert choice.cash_flow == expected
        terminal = choice.earnings in ("equity_as_option", "liquidation")
        assert (choice.growth_pattern is None) == terminal
        if choice.earnings == "equity_as_option":
            assert choice.function == "investval.options.equity_as_call"
        elif choice.earnings == "liquidation":
            assert choice.function == "investval.dcf.liquidation_value_book"
        else:
            assert (choice.growth_pattern == "stable") == (growth <= economy_growth)
            excess = growth - economy_growth
            if excess > 0 and time_limited_advantage is True:
                assert choice.growth_pattern == "two_stage"
            elif excess > moderate_growth_margin + 1e-9:
                assert choice.growth_pattern == "three_stage"
            elif 0 < excess < moderate_growth_margin - 1e-9:
                assert choice.growth_pattern == "two_stage"
            if choice.cash_flow == "apv":
                assert choice.function == "investval.dcf.apv"
            else:
                family = {"dividends": "ddm", "fcfe": "fcfe", "fcff": "fcff"}
                suffix = {
                    ("ddm", "stable"): "gordon",
                    ("ddm", "two_stage"): "two_stage",
                    ("ddm", "three_stage"): "three_stage",
                }
                prefix = family[choice.cash_flow]
                name = suffix.get(
                    (prefix, choice.growth_pattern), choice.growth_pattern
                )
                assert choice.function == f"investval.dcf.{prefix}_{name}"
        assert choice.reasons
        assert all(isinstance(r, str) for r in choice.reasons)

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("cash_flows_estimable", "yes"),
            ("dividends_only", None),
            ("stable_leverage", "unstable"),
            ("dollar_debt", 2),
            ("earnings_positive_normal", "no"),
            ("temporary", "maybe"),
            ("survival_likely", "perhaps"),
            ("high_debt", 0.5),
            ("time_limited_advantage", "patent"),
        ],
    )
    def test_invalid_options(self, name, value):
        answers = {
            "earnings_positive_normal": False,
            "temporary": False,
            "survival_likely": False,
            "high_debt": True,
        }
        answers[name] = value
        with pytest.raises(ValueError, match=name):
            choose_dcf_model(growth=0.30, economy_growth=0.04, **answers)

    def test_negative_margin(self):
        with pytest.raises(ValueError, match="moderate_growth_margin"):
            choose_dcf_model(
                growth=0.10, economy_growth=0.04, moderate_growth_margin=-0.01
            )

    @pytest.mark.parametrize(
        "name", ["growth", "economy_growth", "moderate_growth_margin"]
    )
    def test_nan_and_infinite_numbers(self, name):
        values = {"growth": 0.10, "economy_growth": 0.04, "moderate_growth_margin": 0.1}
        for bad in (float("nan"), float("inf")):
            values[name] = bad
            with pytest.raises(ValueError, match=name):
                choose_dcf_model(**values)

    @pytest.mark.parametrize("value", ["5%", None, [0.05], np.array(0.05), True])
    def test_growth_must_be_a_real_scalar(self, value):
        with pytest.raises(TypeError, match="growth"):
            choose_dcf_model(growth=value, economy_growth=0.04)

    def test_required_and_keyword_only(self):
        with pytest.raises(TypeError):
            choose_dcf_model(growth=0.10)  # economy_growth missing
        with pytest.raises(TypeError):
            choose_dcf_model(0.10, 0.04)


class TestChooseMultiple:
    @pytest.mark.book
    @pytest.mark.parametrize(
        ("sector", "multiple", "alternatives", "keyword"),
        [
            ("cyclical", "PE", ("relative PE",), "normalized earnings"),
            ("high_tech_growth", "PEG", (), "growth"),
            ("high_growth_negative_earnings", "PS", ("EV/Sales",), "margins"),
            ("infrastructure", "EV/EBITDA", (), "depreciation"),
            ("reit", "P/CF", (), "depreciation"),
            ("financial_services", "PBV", (), "marked to market"),
            ("retail", "PS", ("EV/Sales",), "leverage"),
        ],
    )
    def test_table_34_1(self, sector, multiple, alternatives, keyword):
        # Table 34.1, p. 1278 (Russian ed.): the most widely used multiple of
        # each sector and the book's reason for it.
        choice = choose_multiple(sector=sector)
        assert isinstance(choice, MultipleChoiceResult)
        assert choice.multiple == multiple
        assert choice.alternatives == alternatives
        assert choice.comparables == "sector"
        text = _text(choice)
        assert keyword in text
        assert "table 34.1" in text and "1278" in text

    @pytest.mark.book
    def test_retail_with_different_leverage(self):
        # Table 34.1, p. 1278: PS if leverage is similar across retailers,
        # value to sales if it differs.
        choice = choose_multiple(sector="retail", leverage_similar=False)
        assert choice.multiple == "EV/Sales"
        assert choice.alternatives == ()
        assert "differs" in _text(choice)

    def test_leverage_matters_only_for_retail(self):
        a = choose_multiple(sector="reit", leverage_similar=False)
        b = choose_multiple(sector="reit", leverage_similar=True)
        assert a.multiple == b.multiple == "P/CF"

    def test_sector_table(self):
        assert list(SECTOR_MULTIPLES.index) == [
            "cyclical",
            "high_tech_growth",
            "high_growth_negative_earnings",
            "infrastructure",
            "reit",
            "financial_services",
            "retail",
        ]
        assert list(SECTOR_MULTIPLES["multiple"]) == [
            "PE",
            "PEG",
            "PS",
            "EV/EBITDA",
            "P/CF",
            "PBV",
            "PS",
        ]
        assert {"description", "alternative", "rationale"} <= set(
            SECTOR_MULTIPLES.columns
        )

    @pytest.mark.book
    def test_statistical_approach_with_a_series(self):
        # P. 1277 (Russian ed.): regress each multiple on its fundamentals in
        # the sector and use the one with the highest R-squared.
        r_squared = pd.Series({"PE": 0.32, "PBV": 0.65, "PS": 0.18, "EV/EBITDA": 0.51})
        choice = choose_multiple(r_squared=r_squared)
        assert choice.multiple == "PBV"
        assert choice.alternatives == ("EV/EBITDA", "PE", "PS")
        text = _text(choice)
        assert "R-squared" in text and "0.65" in text and "1277" in text

    @pytest.mark.book
    def test_statistical_approach_with_a_dict(self):
        choice = choose_multiple(r_squared={"PE": 0.40, "PS": 0.15, "PEG": 0.55})
        assert choice.multiple == "PEG"
        assert choice.alternatives == ("PE", "PS")

    def test_statistical_ties_keep_the_given_order(self):
        choice = choose_multiple(r_squared={"PS": 0.5, "PE": 0.5, "PBV": 0.2})
        assert choice.multiple == "PS"
        assert choice.alternatives == ("PE", "PBV")

    @pytest.mark.book
    def test_statistics_take_precedence_over_convention(self):
        # P. 1277 (Russian ed.): in an ideal world the fundamental,
        # statistical and conventional choices agree; a conventional multiple
        # that does not reflect fundamentals (a sector in transition) is
        # likely to mislead.
        agree = choose_multiple(
            sector="financial_services", r_squared={"PBV": 0.7, "PE": 0.4}
        )
        assert agree.multiple == "PBV"
        assert "agrees" in _text(agree)
        disagree = choose_multiple(
            sector="financial_services", r_squared={"PE": 0.6, "PS": 0.3}
        )
        assert disagree.multiple == "PE"
        assert disagree.alternatives == ("PS", "PBV")
        assert "mislead" in _text(disagree)

    @pytest.mark.book
    @pytest.mark.parametrize(
        ("scope", "keyword"), [("sector", "sector"), ("market", "whole market")]
    )
    def test_sector_or_market_comparables(self, scope, keyword):
        # Pp. 1278-1279 (Russian ed.): a firm can be cheap relative to its
        # sector but expensive relative to the market if the whole sector is
        # mispriced.
        choice = choose_multiple(sector="cyclical", comparables_scope=scope)
        assert choice.comparables == scope
        cited = [r for r in choice.reasons if "1278" in r and keyword in r]
        assert cited

    def test_market_reason_mentions_mispriced_sector(self):
        choice = choose_multiple(sector="cyclical", comparables_scope="market")
        assert "mispriced" in _text(choice)

    def test_needs_sector_or_r_squared(self):
        with pytest.raises(ValueError, match="sector"):
            choose_multiple()

    @pytest.mark.parametrize(
        ("options", "name"),
        [
            ({"sector": "airlines"}, "sector"),
            ({"sector": "retail", "comparables_scope": "world"}, "comparables_scope"),
            ({"sector": "retail", "leverage_similar": "yes"}, "leverage_similar"),
        ],
    )
    def test_invalid_options(self, options, name):
        with pytest.raises(ValueError, match=name):
            choose_multiple(**options)

    @pytest.mark.parametrize(
        ("r_squared", "error"),
        [
            ({}, ValueError),
            ({"PE": float("nan"), "PS": 0.2}, ValueError),
            ({"PE": "high"}, ValueError),
            ([0.3, 0.5], TypeError),
            (0.5, TypeError),
        ],
    )
    def test_invalid_r_squared(self, r_squared, error):
        with pytest.raises(error, match="r_squared"):
            choose_multiple(r_squared=r_squared)


class TestManagementCase:
    @pytest.mark.book
    def test_acquirer_values_optimal_management(self):
        # Box "Статус-кво и оптимальное управление", p. 1275 (Russian ed.): an
        # acquirer who intends to change management values the firm under
        # optimal management.
        choice = choose_management_case(investor="acquirer")
        assert isinstance(choice, ManagementCaseResult)
        assert choice.case == "optimal"
        assert "acquir" in _text(choice) and "1275" in _text(choice)

    @pytest.mark.book
    def test_small_investor_values_status_quo(self):
        # P. 1275: a small investor cannot replace management; where removing
        # it is difficult, value the firm with existing management.
        choice = choose_management_case(investor="small_investor")
        assert choice.case == "status_quo"
        assert "existing management" in _text(choice)

    @pytest.mark.book
    def test_strong_governance_moves_value_to_optimal(self):
        # P. 1275: with strong corporate governance (hostile takeovers common,
        # bad managers replaced quickly) value moves quickly to the optimal;
        # a small investor may pay a premium for the chance of change.
        choice = choose_management_case(
            investor="small_investor", strong_governance=True
        )
        assert choice.case == "optimal"
        assert "premium" in _text(choice)

    @pytest.mark.book
    @pytest.mark.parametrize("strong", [True, False])
    def test_institutional_investor_in_between(self, strong):
        # P. 1275: an institutional investor lies between the two extremes and
        # can help bring the change about.
        choice = choose_management_case(
            investor="institutional", strong_governance=strong
        )
        assert choice.case == "between"
        assert "between" in _text(choice)

    def test_invalid(self):
        with pytest.raises(ValueError, match="investor"):
            choose_management_case(investor="raider")
        with pytest.raises(ValueError, match="strong_governance"):
            choose_management_case(investor="acquirer", strong_governance="yes")
        with pytest.raises(TypeError):
            choose_management_case()


class TestValuationSignal:
    @pytest.mark.book
    def test_amazon_march_2000(self):
        # Box "Может ли фирма одновременно быть недооцененной и
        # переоцененной?", p. 1279 (Russian ed.): in March 2000 the DCF value
        # of Amazon was $30 a share against a price of $70, yet it looked
        # cheap next to other internet firms. The book prints no relative
        # value; 80 stands for "above the price".
        signal = valuation_signal(price=70.0, dcf_value=30.0, relative_value=80.0)
        assert isinstance(signal, ValuationSignalResult)
        assert signal.dcf_signal == "overvalued"
        assert signal.relative_signal == "undervalued"
        assert signal.sector_view == "overvalued"
        assert signal.buy is False
        text = _text(signal)
        assert "March 2000" in text and "1279" in text

    @pytest.mark.book
    def test_amazon_march_2001(self):
        # P. 1279 (Russian ed.): by March 2001 the price had fallen to $15
        # while internet stocks as a whole had lost almost 90 %; DCF now said
        # undervalued, relative valuation overvalued. The book prints neither
        # value: keep the $30 DCF value and scale the relative value of 2000
        # with the sector's fall.
        relative_2001 = 80.0 * (1 - 0.90)
        signal = valuation_signal(
            price=15.0, dcf_value=30.0, relative_value=relative_2001
        )
        assert signal.dcf_signal == "undervalued"
        assert signal.relative_signal == "overvalued"
        assert signal.sector_view == "undervalued"
        assert signal.buy is False
        assert "March 2001" in _text(signal)

    @pytest.mark.book
    def test_best_buy_is_undervalued_on_both(self):
        # P. 1279: buy firms undervalued by both approaches, to gain from
        # market corrections over time and across firms.
        signal = valuation_signal(price=40.0, dcf_value=55.0, relative_value=48.0)
        assert (signal.dcf_signal, signal.relative_signal) == (
            "undervalued",
            "undervalued",
        )
        assert signal.sector_view is None
        assert signal.buy is True
        assert "both" in _text(signal)

    def test_overvalued_on_both(self):
        signal = valuation_signal(price=40.0, dcf_value=30.0, relative_value=35.0)
        assert signal.sector_view is None
        assert signal.buy is False

    def test_fairly_valued(self):
        signal = valuation_signal(price=50.0, dcf_value=50.0, relative_value=50.0)
        assert (signal.dcf_signal, signal.relative_signal) == (
            "fairly_valued",
            "fairly_valued",
        )
        assert signal.sector_view is None
        assert signal.buy is False

    @pytest.mark.parametrize(
        ("dcf_value", "relative_value", "view"),
        [
            (50.0, 60.0, "overvalued"),
            (50.0, 40.0, "undervalued"),
            (60.0, 50.0, "undervalued"),
            (40.0, 50.0, "overvalued"),
        ],
    )
    def test_one_fair_signal_still_reads_the_sector(
        self, dcf_value, relative_value, view
    ):
        # Peers priced above what fundamentals justify (relative value above
        # the DCF value) mean an overvalued sector, and vice versa.
        signal = valuation_signal(
            price=50.0, dcf_value=dcf_value, relative_value=relative_value
        )
        assert signal.sector_view == view

    @pytest.mark.parametrize("price", [0.0, -10.0])
    def test_price_must_be_positive(self, price):
        with pytest.raises(ValueError, match="price"):
            valuation_signal(price=price, dcf_value=30.0, relative_value=80.0)

    @pytest.mark.parametrize(
        ("name", "value", "error"),
        [
            ("price", float("nan"), ValueError),
            ("dcf_value", float("nan"), ValueError),
            ("relative_value", float("inf"), ValueError),
            ("price", np.array([70.0]), TypeError),
            ("dcf_value", pd.Series([30.0]), TypeError),
            ("relative_value", "80", TypeError),
        ],
    )
    def test_scalars_only(self, name, value, error):
        values = {"price": 70.0, "dcf_value": 30.0, "relative_value": 80.0}
        values[name] = value
        with pytest.raises(error, match=name):
            valuation_signal(**values)

    def test_keyword_only(self):
        with pytest.raises(TypeError):
            valuation_signal(70.0, 30.0, 80.0)


class TestReviewRegressions:
    """Defects found by an independent review of the area (R6)."""

    @pytest.mark.parametrize("value", [1, 0, 1.0, 0.0])
    def test_flags_must_be_bools(self, value):
        # ``1 in (True, False)`` is true, so numbers passed for documented
        # bool flags were accepted.
        calls = [
            (lambda: choose_approach(unique=value), "unique"),
            (lambda: choose_approach(separable_assets=value), "separable_assets"),
            (
                lambda: choose_dcf_model(
                    growth=0.2, economy_growth=0.04, stable_leverage=value
                ),
                "stable_leverage",
            ),
            (
                lambda: choose_dcf_model(
                    growth=0.2,
                    economy_growth=0.04,
                    earnings_positive_normal=False,
                    temporary=value,
                ),
                "temporary",
            ),
            (
                lambda: choose_dcf_model(
                    growth=0.2, economy_growth=0.04, time_limited_advantage=value
                ),
                "time_limited_advantage",
            ),
            (
                lambda: choose_multiple(sector="retail", leverage_similar=value),
                "leverage_similar",
            ),
            (
                lambda: choose_management_case(
                    investor="small_investor", strong_governance=value
                ),
                "strong_governance",
            ),
        ]
        for call, name in calls:
            with pytest.raises(ValueError, match=name):
                call()

    def test_numpy_bools_accepted(self):
        assert choose_approach(unique=np.True_).approach == "dcf"
        choice = choose_dcf_model(
            growth=0.08, economy_growth=0.04, time_limited_advantage=np.False_
        )
        assert choice.growth_pattern == "two_stage"
        assert (
            choose_management_case(
                investor="small_investor", strong_governance=np.True_
            ).case
            == "optimal"
        )
