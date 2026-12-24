"""Tests for leverage and the optimal capital structure (book chapter 15)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.cost_of_capital import wacc
from investval.dcf import (
    APVCapitalStructureResult,
    CapitalStructureResult,
    RecapitalizationResult,
    SyntheticDebtResult,
    apv_capital_structure,
    ddm_implied_growth,
    debt_beta_from_spread,
    fcff_stable,
    interest_tax_rate,
    load_rating_table_2009,
    optimal_capital_structure,
    recapitalization,
    synthetic_cost_of_debt,
)
from investval.exceptions import ConvergenceError, InvalidInputWarning

PCT = 5e-5
# Values printed with a trailing 5 (6187.5, 2.945 %) are rounded up in the
# book; a hair more than half a unit of slack for them.
HALF = 0.5 + 1e-9

GRID = np.round(np.arange(0.0, 1.0, 0.1), 2)

# Disney, May 2009, illustration 15.7, pp. 564-575 (Russian ed.): EBIT with
# leases $6829 million (last twelve months), market value of the firm
# 45 193 + 16 682 = $61 875 million, unlevered beta 0.7333, Treasury rate
# 3.5 %, equity risk premium 6 %, marginal tax rate 38 %, the early-2009
# coverage table for large firms (p. 566).
DISNEY = {
    "ebit": 6829.0,
    "firm_value": 45_193.0 + 16_682.0,
    "unlevered_beta": 0.7333,
    "riskfree_rate": 0.035,
    "equity_risk_premium": 0.06,
    "tax_rate": 0.38,
}


def _disney(**kwargs):
    d = DISNEY
    return optimal_capital_structure(
        d["ebit"],
        d["firm_value"],
        d["unlevered_beta"],
        d["riskfree_rate"],
        d["equity_risk_premium"],
        d["tax_rate"],
        table=load_rating_table_2009(),
        **kwargs,
    )


class TestRatingTable2009:
    @pytest.mark.book
    def test_rows(self):
        # Table "Interest coverage ratios, ratings and default spreads at the
        # start of 2009", p. 566 (Russian ed.).
        t = load_rating_table_2009()
        assert list(t["rating"]) == [
            "AAA", "AA", "A+", "A", "A-", "BBB", "BB+", "BB",
            "B+", "B", "B-", "CCC", "CC", "C", "D",
        ]  # fmt: skip
        assert t.loc[t["rating"] == "BBB", "default_spread"].item() == 0.035
        assert t.loc[t["rating"] == "D", "default_spread"].item() == 0.20
        assert t["min_coverage"].iloc[0] == 8.5
        assert t.attrs["as_of"] == "2009-01"

    @pytest.mark.book
    def test_bbb_example(self):
        # p. 567 (Russian ed.): a coverage of 2.75 is BBB at 3.50 %.
        from investval.cost_of_capital import synthetic_default_spread, synthetic_rating

        t = load_rating_table_2009()
        assert synthetic_rating(2.75, table=t) == "BBB"
        assert synthetic_default_spread(2.75, table=t) == 0.035

    def test_returns_copy(self):
        t = load_rating_table_2009()
        t.loc[0, "default_spread"] = 1.0
        assert load_rating_table_2009().loc[0, "default_spread"] == 0.0125


class TestDebtBeta:
    @pytest.mark.book
    def test_footnote_examples(self):
        # Footnote, p. 571 (Russian ed.): 25 % of default risk is market
        # risk; a 3 % spread (A-, labelled "A" in the text) with a 6 % premium
        # gives 0.125; the 20 % spread of a D rating gives 0.83.
        assert debt_beta_from_spread(0.03, 0.06) == pytest.approx(0.125)
        assert debt_beta_from_spread(0.20, 0.06) == pytest.approx(0.83, abs=0.005)

    def test_kinds(self):
        s = pd.Series([0.03, 0.06], index=["A-", "B"])
        out = debt_beta_from_spread(s, 0.06, market_risk_share=0.5)
        assert list(out.index) == ["A-", "B"]
        assert_allclose(out, [0.25, 0.5])
        assert debt_beta_from_spread(
            [0.03, 0.06], np.array([[0.05], [0.06]])
        ).shape == (
            2,
            2,
        )

    def test_invalid(self):
        with pytest.raises(ValueError, match="equity_risk_premium"):
            debt_beta_from_spread(0.03, 0.0)
        with pytest.raises(ValueError, match="market_risk_share"):
            debt_beta_from_spread(0.03, 0.06, market_risk_share=1.5)
        with iv.config_context(invalid="nan"):
            assert np.isnan(debt_beta_from_spread(0.03, -0.01))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            debt_beta_from_spread(0.03, 0.06, market_risk_share=-0.1)


class TestInterestTaxRate:
    @pytest.mark.book
    def test_disney_90_percent(self):
        # p. 570 (Russian ed.): interest $7518 million exceeds EBIT $6829
        # million; the tax benefit is capped at 6829 x 0.38 = 2595, 34.52 % of
        # the interest.
        assert interest_tax_rate(6829.0, 7518.0, 0.38) == pytest.approx(0.3452, abs=PCT)
        assert interest_tax_rate(6829.0, 6683.0, 0.38) == pytest.approx(0.38)

    def test_losses_and_kinds(self):
        out = interest_tax_rate([100.0, -10.0, 100.0], [50.0, 50.0, 0.0], 0.3)
        assert_allclose(out, [0.3, 0.0, 0.3])
        s = interest_tax_rate(pd.Series([100.0, 50.0], index=["a", "b"]), 80.0, 0.4)
        assert list(s.index) == ["a", "b"]
        assert_allclose(s, [0.4, 0.25])
        assert interest_tax_rate(100.0, [[50.0], [200.0]], [0.3, 0.4]).shape == (2, 2)


class TestSyntheticCostOfDebt:
    @pytest.mark.book
    def test_disney_iterations(self):
        # pp. 567-569 (Russian ed.): at 30 % debt ($18 563 million) the AAA
        # rate gives a coverage of 7.74 and an AA rating; at the AA rate,
        # 5.25 %, interest is $974.5 million, coverage 7.01, still AA.
        t = load_rating_table_2009()
        res = synthetic_cost_of_debt(6829.0, 0.3 * 61_875.0, 0.035, table=t)
        assert isinstance(res, SyntheticDebtResult)
        assert res.rating == "AA"
        assert res.cost_of_debt == pytest.approx(0.0525)
        assert res.interest_expense == pytest.approx(974.53, abs=0.005)
        assert res.interest_coverage == pytest.approx(7.01, abs=0.005)
        assert res.n_iterations == 2

    @pytest.mark.book
    def test_disney_grid(self):
        # Table on p. 569 (Russian ed.).
        t = load_rating_table_2009()
        res = synthetic_cost_of_debt(6829.0, GRID * 61_875.0, 0.035, table=t)
        assert list(res.rating) == [
            "AAA", "AAA", "AAA", "AA", "A", "A-", "BBB", "B-", "CCC", "CCC",
        ]  # fmt: skip
        assert_allclose(
            res.cost_of_debt,
            [0.0475] * 3 + [0.0525, 0.06, 0.065, 0.07, 0.12, 0.135, 0.135],
        )
        assert_allclose(
            res.interest_expense,
            [0, 294, 588, 975, 1485, 2011, 2599, 5198, 6683, 7518],
            atol=HALF,
        )
        assert np.isinf(res.interest_coverage[0])
        assert_allclose(
            res.interest_coverage[1:],
            [23.24, 11.62, 7.01, 4.60, 3.40, 2.63, 1.31, 1.02, 0.91],
            atol=0.005,
        )

    def test_losses_get_d_rating(self):
        res = synthetic_cost_of_debt(-10.0, 100.0, 0.03)
        assert res.rating == "D"
        assert res.cost_of_debt == pytest.approx(0.03 + 0.15)

    def test_series(self):
        debt = pd.Series([0.0, 1000.0], index=["none", "some"])
        res = synthetic_cost_of_debt(500.0, debt, 0.04)
        assert list(res.cost_of_debt.index) == ["none", "some"]
        assert list(res.rating.index) == ["none", "some"]
        assert res.rating["none"] == "AAA"

    def test_negative_debt_rejected(self):
        with pytest.raises(ValueError, match="debt"):
            synthetic_cost_of_debt(500.0, -1.0, 0.04)
        with iv.config_context(invalid="nan"):
            res = synthetic_cost_of_debt(500.0, [-1.0, 100.0], 0.04)
        assert np.isnan(res.cost_of_debt[0])
        assert res.rating[0] is None

    def test_max_iterations(self):
        with pytest.raises(ValueError, match="max_iterations"):
            synthetic_cost_of_debt(500.0, 100.0, 0.04, max_iterations=0)


class TestOptimalCapitalStructure:
    @pytest.mark.book
    def test_disney_table(self):
        # Tables on pp. 565, 569, 570 and 574-575 (Russian ed.). The summary
        # table on p. 574 labels the 40 % rating "A-"; the tables on pp. 569
        # and 570 and the 6.00 % rate show it is A: a misprint.
        res = _disney(debt_to_capital=GRID)
        assert isinstance(res, CapitalStructureResult)
        t = res.table
        assert_allclose(t.index, GRID)
        assert_allclose(
            t["debt_to_equity"],
            [0, 0.1111, 0.25, 0.4286, 0.6667, 1.0, 1.5, 2.3333, 4.0, 9.0],
            atol=PCT,
        )
        assert_allclose(
            t["debt"],
            [0, 6188, 12375, 18563, 24750, 30938, 37125, 43313, 49500, 55688],
            atol=HALF,
        )
        assert list(t["rating"]) == [
            "AAA", "AAA", "AAA", "AA", "A", "A-", "BBB", "B-", "CCC", "CCC",
        ]  # fmt: skip
        assert_allclose(t["tax_rate"], [0.38] * 9 + [0.3452], atol=PCT)
        # Levered betas: four decimals on p. 565 (the 90 % row there, 4.8251,
        # is before the tax adjustment; p. 570 prints 5.05 after it).
        assert_allclose(
            t["levered_beta"].iloc[:9],
            [0.7333, 0.7838, 0.8470, 0.9281, 1.0364, 1.1879, 1.4153, 1.7941, 2.5519],
            atol=PCT,
        )
        assert t["levered_beta"].iloc[-1] == pytest.approx(5.05, abs=0.005)
        assert_allclose(
            t["cost_of_equity"],
            [
                0.0790,
                0.0820,
                0.0858,
                0.0907,
                0.0972,
                0.1063,
                0.1199,
                0.1426,
                0.1881,
                0.3383,
            ],
            atol=PCT,
        )
        assert_allclose(
            t["after_tax_cost_of_debt"],
            [
                0.0295,
                0.0295,
                0.0295,
                0.0326,
                0.0372,
                0.0403,
                0.0434,
                0.0744,
                0.0837,
                0.0884,
            ],
            atol=PCT + 1e-12,
        )
        assert_allclose(
            t["cost_of_capital"],
            [
                0.0790,
                0.0768,
                0.0745,
                0.0732,
                0.0732,
                0.0733,
                0.0740,
                0.0949,
                0.1046,
                0.1134,
            ],
            atol=PCT,
        )
        # The cost of capital is lowest at 40 % (7.319 % against 7.325 % at
        # 30 %), as the book says on p. 570.
        assert res.optimal_debt_to_capital == pytest.approx(0.40)
        assert res.optimal_cost_of_capital == pytest.approx(0.0732, abs=PCT)
        assert np.isnan(res.optimal_firm_value)
        assert "firm_value" not in t

    @pytest.mark.book
    def test_disney_fine_grid(self):
        # p. 570 (Russian ed.): 1 % steps in the flat 30-50 % range give an
        # optimum of 43 % at 7.28 %. (Over the whole 0-99 % range the
        # sawtooth of ratings puts the minimum at 56 %, 7.26 %, the last step
        # before the downgrade to BBB.)
        fine = np.round(np.arange(0.30, 0.505, 0.01), 2)
        res = _disney(debt_to_capital=fine)
        assert res.optimal_debt_to_capital == pytest.approx(0.43)
        assert res.optimal_cost_of_capital == pytest.approx(0.0728, abs=PCT)
        whole = _disney(debt_to_capital=np.round(np.arange(0.0, 1.0, 0.01), 2))
        assert whole.optimal_debt_to_capital == pytest.approx(0.56)
        assert whole.optimal_cost_of_capital == pytest.approx(0.0726, abs=PCT)

    @pytest.mark.book
    def test_disney_debt_beta(self):
        # Table on p. 571 (Russian ed.): debt bearing market risk, a debt beta
        # of spread / 6 % x 0.25. The debt beta at 60 % is printed 0.00; the
        # BBB spread gives 0.15, and the printed equity beta (1.28) and cost
        # of equity (11.18 %) use 0.15: a misprint.
        res = _disney(debt_to_capital=GRID, debt_market_risk_share=0.25)
        t = res.table
        assert_allclose(
            t["debt_beta"],
            [0.05, 0.05, 0.05, 0.07, 0.10, 0.13, 0.15, 0.35, 0.42, 0.42],
            atol=0.005,
        )
        assert_allclose(
            t["levered_beta"],
            [0.73, 0.78, 0.84, 0.91, 0.99, 1.11, 1.28, 1.28, 1.52, 2.60],
            atol=0.005,
        )
        assert_allclose(
            t["cost_of_equity"],
            [
                0.0790,
                0.0818,
                0.0853,
                0.0895,
                0.0946,
                0.1016,
                0.1118,
                0.1119,
                0.1261,
                0.1910,
            ],
            atol=PCT,
        )
        assert_allclose(
            t["cost_of_capital"],
            [
                0.0790,
                0.0766,
                0.0742,
                0.0724,
                0.0716,
                0.0710,
                0.0708,
                0.0857,
                0.0922,
                0.0987,
            ],
            atol=PCT,
        )
        assert res.optimal_debt_to_capital == pytest.approx(0.60)

    @pytest.mark.book
    def test_disney_firm_value(self):
        # pp. 571-572 (Russian ed.): FCFF 6829 (1 - 0.38) + 1593 - 1628 = 4199;
        # growth implied by the market value at 7.51 %, 0.68 %; at the
        # optimum the firm is worth $63 665 million by the book's arithmetic
        # with the rounded 7.32 % and 0.68 % (63 668); with the unrounded
        # rates it is $63 654 million (0.02 % lower).
        fcff = 6829.0 * (1.0 - 0.38) + 1593.0 - 1628.0
        assert fcff == pytest.approx(4199.0, abs=0.5)
        g = ddm_implied_growth(61_875.0, fcff, 0.0751)
        assert g == pytest.approx(0.0068, abs=PCT)
        res = _disney(debt_to_capital=GRID, fcff=fcff, current_cost_of_capital=0.0751)
        assert res.stable_growth == pytest.approx(g)
        assert res.table.loc[0.4, "firm_value"] == pytest.approx(63_665.0, rel=5e-4)
        assert res.optimal_firm_value == pytest.approx(res.table["firm_value"].max())
        assert res.optimal_debt_to_capital == pytest.approx(0.40)
        # The book's own arithmetic with its rounded inputs.
        assert fcff_stable(4199.0 * 1.0068, 0.0732, 0.0068) == pytest.approx(
            63_665.0, rel=1e-4
        )

    def test_growth_given(self):
        res = _disney(debt_to_capital=[0.0, 0.4], fcff=4199.0, stable_growth=0.02)
        t = res.table
        assert t.loc[0.4, "firm_value"] == pytest.approx(
            fcff_stable(4199.0 * 1.02, t.loc[0.4, "cost_of_capital"], 0.02)
        )

    def test_operating_income_varies_with_rating(self):
        # Box "Default risk, operating income and optimal leverage" (p. 575):
        # when operating income falls at high debt (indirect bankruptcy
        # costs), the optimum is where firm value is highest, not where the
        # cost of capital is lowest. EBIT of 6500 at 40 % keeps the A rating
        # (coverage 4.38), so the cost of capital is still lowest there.
        ebit = np.array([6829.0, 6829.0, 6829.0, 6829.0, 6500.0])
        res = optimal_capital_structure(
            ebit,
            DISNEY["firm_value"],
            DISNEY["unlevered_beta"],
            DISNEY["riskfree_rate"],
            DISNEY["equity_risk_premium"],
            DISNEY["tax_rate"],
            debt_to_capital=[0.0, 0.1, 0.2, 0.3, 0.4],
            table=load_rating_table_2009(),
            fcff=ebit * 0.62,
            stable_growth=0.01,
        )
        assert res.table.loc[0.4, "rating"] == "A"
        assert res.table["cost_of_capital"].idxmin() == pytest.approx(0.4)
        assert res.optimal_debt_to_capital == pytest.approx(0.3)

    def test_default_grid_and_table(self):
        res = optimal_capital_structure(100.0, 1000.0, 1.0, 0.04, 0.05, 0.3)
        assert_allclose(res.table.index, GRID)
        assert res.table.index.name == "debt_to_capital"

    def test_invalid_debt_ratio(self):
        with pytest.raises(ValueError, match="debt_to_capital"):
            _disney(debt_to_capital=[0.0, 1.0])
        with iv.config_context(invalid="nan"):
            res = _disney(debt_to_capital=[0.0, 0.5, 1.0])
        assert np.isnan(res.table["cost_of_capital"].iloc[-1])
        assert res.optimal_debt_to_capital == pytest.approx(0.5)

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="debt_to_capital"):
            _disney(debt_to_capital=[[0.1, 0.2]])
        with pytest.raises(ValueError, match="current_cost_of_capital"):
            _disney(debt_to_capital=[0.1, 0.2], fcff=4199.0)
        with pytest.raises(TypeError, match="firm_value"):
            optimal_capital_structure(100.0, [1000.0, 2000.0], 1.0, 0.04, 0.05, 0.3)
        with pytest.raises(ValueError, match="ebit"):
            optimal_capital_structure(
                [100.0, 90.0],
                1000.0,
                1.0,
                0.04,
                0.05,
                0.3,
                debt_to_capital=[0.1, 0.2, 0.3],
            )

    def test_summary_shows_table(self):
        assert "cost_of_capital" in _disney(debt_to_capital=[0.0, 0.2]).summary()

    @given(
        st.floats(min_value=10.0, max_value=1e4),
        st.floats(min_value=0.3, max_value=2.0),
        st.floats(min_value=0.0, max_value=0.45),
    )
    def test_no_debt_row_is_unlevered(self, ebit, beta, tax):
        # At zero debt the cost of capital is the unlevered cost of equity.
        res = optimal_capital_structure(
            ebit, 10 * ebit, beta, 0.04, 0.05, tax, debt_to_capital=[0.0, 0.3]
        )
        assert res.table["cost_of_capital"].iloc[0] == pytest.approx(0.04 + 0.05 * beta)
        assert res.table["levered_beta"].iloc[0] == pytest.approx(beta)


class TestStrunks:
    @pytest.mark.book
    def test_firm_value_by_debt_ratio(self):
        # Illustration 15.6, pp. 561-562 (Russian ed.): costs of equity and of
        # (after-tax) debt at each debt ratio, cash flows of $200 million
        # growing 6 % (printed "0,6" in the formula). The 0 % row prints a
        # firm value of 4717; 212 / 0.045 = 4711, the value printed for the
        # same 10.50 % at 70 %: a misprint.
        d = np.round(np.arange(0.0, 1.01, 0.1), 2)
        ke = np.array(
            [10.5, 11.0, 11.6, 12.3, 13.1, 14.0, 15.0, 16.1, 17.2, 18.4, 19.7]
        )
        kd = np.array([4.8, 5.1, 5.4, 5.52, 5.7, 6.3, 7.2, 8.1, 9.0, 10.2, 11.4])
        kc = wacc(ke / 100, kd / 100, 0.0, d)
        assert_allclose(
            kc,
            np.array(
                [
                    10.50,
                    10.41,
                    10.36,
                    10.27,
                    10.14,
                    10.15,
                    10.32,
                    10.50,
                    10.64,
                    11.02,
                    11.40,
                ]
            )
            / 100,
            atol=PCT,
        )
        value = fcff_stable(200.0 * 1.06, kc, 0.06)
        assert_allclose(
            value,
            [4711, 4807, 4862, 4970, 5121, 5108, 4907, 4711, 4569, 4223, 3926],
            atol=0.5,
        )
        assert d[np.argmax(value)] == pytest.approx(0.40)


class TestApvCapitalStructure:
    BOOK_RATINGS = ("AAA", "AAA", "AAA", "A+", "A", "A-", "B", "CCC", "CCC", "CCC")

    def _run(self, **kwargs):
        d = DISNEY
        return apv_capital_structure(
            d["ebit"],
            d["firm_value"],
            16_682.0,
            d["tax_rate"],
            d["riskfree_rate"],
            bankruptcy_cost=0.25,
            current_probability_of_default=0.0066,
            table=load_rating_table_2009(),
            debt_to_capital=GRID,
            **kwargs,
        )

    @pytest.mark.book
    def test_disney(self):
        # Illustration 15.8, pp. 577-579 (Russian ed.). The ratings of the
        # APV tables (A+ at 30 %, B at 60 %, CCC at 70 %) disagree with the
        # cost of capital tables of illustration 15.7 (AA, BBB, B-) for the
        # same debt and coverage; we feed the APV table's ratings. The
        # expected bankruptcy cost at 80 % is printed 10 938; (55 638 +
        # 18 810) x 0.25 x 0.5901 = 10 983, which the printed firm value
        # 63 466 uses: a transposition. The book's spreadsheet carries the
        # unlevered value unrounded, so its rows differ from ours by up to $1
        # million.
        res = self._run(ratings=self.BOOK_RATINGS)
        assert isinstance(res, APVCapitalStructureResult)
        t = res.table
        assert res.unlevered_firm_value == pytest.approx(55_638.0, abs=0.5)
        assert_allclose(
            t["tax_benefits"],
            [0, 2351, 4703, 7054, 9405, 11756, 14108, 16459, 18810, 19223],
            atol=1.0,
        )
        assert_allclose(t["tax_rate"], [0.38] * 9 + [0.3452], atol=PCT)
        assert_allclose(
            t["probability_of_default"],
            [0.0007] * 3 + [0.006, 0.0066, 0.025, 0.368, 0.5901, 0.5901, 0.5901],
        )
        assert_allclose(
            t["expected_bankruptcy_cost"],
            [10, 10, 11, 94, 107, 421, 6417, 10_636, 10_983, 11_044],
            atol=0.5,
        )
        assert_allclose(
            t["firm_value"],
            [
                55_629,
                57_979,
                60_330,
                62_598,
                64_936,
                66_973,
                63_329,
                61_461,
                63_466,
                63_817,
            ],
            atol=1.0,
        )
        # The value is highest at 50 %, slightly above the cost of capital
        # optimum (p. 579).
        assert res.optimal_debt_to_capital == pytest.approx(0.50)
        assert res.optimal_firm_value == pytest.approx(66_973.0, abs=1.0)

    def test_computed_ratings(self):
        # Without the override the ratings come from the coverage ratios, as
        # in the cost of capital approach.
        res = self._run()
        assert list(res.table["rating"]) == [
            "AAA", "AAA", "AAA", "AA", "A", "A-", "BBB", "B-", "CCC", "CCC",
        ]  # fmt: skip
        assert res.table.loc[0.3, "probability_of_default"] == pytest.approx(0.0051)

    def test_probability_override(self):
        p = np.linspace(0.0, 0.5, 10)
        res = self._run(probability_of_default=p)
        assert_allclose(res.table["probability_of_default"], p)

    def test_unlevered_base(self):
        a = self._run(bankruptcy_cost_base="unlevered")
        assert a.table.loc[0.5, "expected_bankruptcy_cost"] == pytest.approx(
            a.unlevered_firm_value * 0.25 * 0.025
        )

    def test_current_probability_from_synthetic_rating(self):
        res = apv_capital_structure(
            6829.0,
            61_875.0,
            16_682.0,
            0.38,
            0.035,
            bankruptcy_cost=0.25,
            table=load_rating_table_2009(),
        )
        assert np.isfinite(res.unlevered_firm_value)

    def test_errors(self):
        with pytest.raises(ValueError, match="ratings"):
            self._run(ratings=["AAA"])
        with pytest.raises(ValueError, match="probability_of_default"):
            self._run(ratings=self.BOOK_RATINGS, probability_of_default=np.zeros(10))
        with pytest.raises(ValueError, match="bankruptcy_cost"):
            self._run(ratings=self.BOOK_RATINGS, bankruptcy_cost_base="firm")


class TestRecapitalization:
    @pytest.mark.book
    def test_disney(self):
        # pp. 572-574 (Russian ed.): the cost of capital falls from 7.51 % to
        # 7.32 % with 0.68 % growth. The book prints the annual saving as
        # 4646.82 - 4529.68 = 117.14, but 61 875 x 0.0732 = 4529.25, so the
        # saving is 117.56 and its present value 1770.5 (printed 1763).
        res = recapitalization(
            61_875.0,
            0.0751,
            0.0732,
            0.0068,
            shares_outstanding=1856.732,
            price=24.34,
            debt_increase=24_750.0 - 16_682.0,
        )
        assert isinstance(res, RecapitalizationResult)
        assert res.annual_savings == pytest.approx(117.5625)
        assert res.firm_value_change == pytest.approx(117.5625 / 0.0664)
        assert res.new_firm_value == pytest.approx(61_875.0 + 117.5625 / 0.0664)
        # $0.95 a share; new price $25.29; 1537.71 million shares after a
        # buyback at that price (1537.76 with the unrounded price).
        assert res.value_per_share_change == pytest.approx(0.95, abs=0.005)
        assert res.new_value_per_share == pytest.approx(25.29, abs=0.005)
        assert res.shares_after_buyback == pytest.approx(1537.713, rel=5e-5)
        # Equity after the buyback: the market value of the shares plus the
        # gain less the new debt (24.34 x 1856.732 differs from 45 193 by
        # rounding).
        equity_after = 24.34 * 1856.732 + res.firm_value_change - 8068.0
        assert equity_after / res.shares_after_buyback == pytest.approx(
            res.new_value_per_share
        )

    @pytest.mark.book
    def test_buyback_at_current_price(self):
        # Footnote, p. 574 (Russian ed.): buying back at $24.34 gives the
        # remaining shareholders 1763 / (1856.732 - 8068 / 24.34) = $1.16.
        res = recapitalization(
            61_875.0,
            0.0751,
            0.0732,
            0.0068,
            shares_outstanding=1856.732,
            price=24.34,
            debt_increase=8068.0,
            buyback_price=24.34,
        )
        assert res.value_per_share_change == pytest.approx(1.16, abs=0.005)
        assert res.shares_after_buyback == pytest.approx(1856.732 - 8068.0 / 24.34)

    def test_without_shares(self):
        res = recapitalization(1000.0, 0.10, 0.09, 0.02)
        assert res.firm_value_change == pytest.approx(1000 * 0.01 / 0.07)
        assert np.isnan(res.new_value_per_share)

    def test_invalid(self):
        with pytest.raises(ValueError, match="new_cost_of_capital"):
            recapitalization(1000.0, 0.10, 0.02, 0.02)
        with pytest.raises(ValueError, match="price"):
            recapitalization(
                1000.0, 0.10, 0.09, 0.02, shares_outstanding=10.0, debt_increase=1.0
            )
        with iv.config_context(invalid="nan"):
            res = recapitalization(1000.0, 0.10, 0.02, 0.03)
        assert np.isnan(res.new_firm_value)


class TestReviewRegressions:
    """Defects found by an independent review of the area (R6)."""

    def test_interest_tax_rate_missing_interest(self):
        # A missing interest expense is missing, not the full tax rate.
        assert np.isnan(interest_tax_rate(6829.0, np.nan, 0.38))
        out = interest_tax_rate(
            pd.Series([100.0, 200.0], index=["a", "b"]),
            pd.Series([150.0, 50.0], index=["b", "c"]),
            0.4,
        )
        assert list(out.index) == ["a", "b", "c"]
        assert np.isnan(out["a"]) and np.isnan(out["c"])
        assert out["b"] == pytest.approx(0.4)

    def test_interest_tax_rate_series_against_frame(self):
        # A Series next to a DataFrame labels its columns, as in pandas
        # arithmetic; it was paired with them by position.
        ebit = pd.DataFrame({"x": [100.0, 200.0], "y": [10.0, 20.0]})
        interest = pd.Series([150.0, 5.0], index=["y", "x"])
        out = interest_tax_rate(ebit, interest, 0.4)
        assert isinstance(out, pd.DataFrame)
        assert_allclose(out["x"], [0.4, 0.4])
        assert_allclose(out["y"], [0.4 * 10.0 / 150.0, 0.4 * 20.0 / 150.0])

    def test_synthetic_cost_of_debt_series_against_frame(self):
        t = load_rating_table_2009()
        ebit = pd.DataFrame({"x": [6829.0, 6829.0], "y": [1000.0, 1000.0]})
        debt = pd.Series([0.0, 18_562.5], index=["y", "x"])
        res = synthetic_cost_of_debt(ebit, debt, 0.035, table=t)
        assert list(res.rating["x"]) == ["AA", "AA"]
        assert list(res.rating["y"]) == ["AAA", "AAA"]
        assert np.isinf(res.interest_coverage["y"]).all()

    def test_synthetic_cost_of_debt_convergence_error_documented(self):
        # One pass is not enough when the first guess (the top rating) is
        # wrong; the error is documented.
        assert "ConvergenceError" in synthetic_cost_of_debt.__doc__
        with pytest.raises(ConvergenceError):
            synthetic_cost_of_debt(
                6829.0,
                18_562.5,
                0.035,
                table=load_rating_table_2009(),
                max_iterations=1,
            )

    def test_flags_must_be_bool(self):
        with pytest.raises(TypeError, match="adjust_tax_rate"):
            _disney(adjust_tax_rate="no")
        with pytest.raises(TypeError, match="adjust_tax_rate"):
            apv_capital_structure(
                6829.0, 61_875.0, 16_682.0, 0.38, 0.035, bankruptcy_cost=0.25,
                adjust_tax_rate=1,
            )  # fmt: skip

    def test_series_grid_and_ebit_aligned_on_labels(self):
        # Two Series are matched by label; the EBIT of each debt ratio stays
        # with that ratio.
        grid = pd.Series([0.1, 0.5], index=["low", "high"])
        ebit = pd.Series([6829.0, 3000.0], index=["high", "low"])
        d = DISNEY
        res = optimal_capital_structure(
            ebit,
            d["firm_value"],
            d["unlevered_beta"],
            d["riskfree_rate"],
            d["equity_risk_premium"],
            d["tax_rate"],
            debt_to_capital=grid,
            table=load_rating_table_2009(),
        )
        expected = optimal_capital_structure(
            [3000.0, 6829.0],
            d["firm_value"],
            d["unlevered_beta"],
            d["riskfree_rate"],
            d["equity_risk_premium"],
            d["tax_rate"],
            debt_to_capital=[0.1, 0.5],
            table=load_rating_table_2009(),
        )
        pd.testing.assert_frame_equal(
            res.table.sort_index(), expected.table.sort_index(), check_exact=False
        )
        apv_res = apv_capital_structure(
            ebit, 61_875.0, 16_682.0, 0.38, 0.035, bankruptcy_cost=0.25,
            debt_to_capital=grid, current_probability_of_default=0.0066,
            table=load_rating_table_2009(),
        )  # fmt: skip
        apv_expected = apv_capital_structure(
            [3000.0, 6829.0], 61_875.0, 16_682.0, 0.38, 0.035, bankruptcy_cost=0.25,
            debt_to_capital=[0.1, 0.5], current_probability_of_default=0.0066,
            table=load_rating_table_2009(),
        )  # fmt: skip
        pd.testing.assert_frame_equal(
            apv_res.table.sort_index(), apv_expected.table.sort_index()
        )

    def test_recapitalization_share_counts(self):
        # Zero shares, a zero buyback price or a buyback of every share raised
        # ZeroDivisionError; buying back more than all the shares gave a
        # negative share count.
        base = (100.0, 0.10, 0.09, 0.02)
        with pytest.raises(ValueError, match="shares_outstanding"):
            recapitalization(*base, shares_outstanding=0.0, price=10.0)
        with pytest.raises(ValueError, match="buyback_price"):
            recapitalization(
                *base, shares_outstanding=10.0, price=10.0, debt_increase=10.0,
                buyback_price=0.0,
            )  # fmt: skip
        for amount in (100.0, 200.0):
            with pytest.raises(ValueError, match="debt_increase"):
                recapitalization(
                    *base, shares_outstanding=10.0, price=10.0, debt_increase=amount,
                    buyback_price=10.0,
                )  # fmt: skip
        with iv.config_context(invalid="nan"):
            res = recapitalization(
                *base, shares_outstanding=10.0, price=10.0, debt_increase=200.0,
                buyback_price=10.0,
            )  # fmt: skip
        assert np.isnan(res.shares_after_buyback)
        assert np.isnan(res.new_value_per_share)
        assert res.firm_value_change == pytest.approx(100.0 * 0.01 / 0.07)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = recapitalization(*base, shares_outstanding=-1.0, price=10.0)
        assert np.isnan(res.new_value_per_share)
        with pytest.raises(ValueError, match="shares_outstanding"):
            recapitalization(*base, debt_increase=10.0)
