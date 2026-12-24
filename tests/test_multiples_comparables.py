from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.exceptions import InvalidInputWarning
from investval.growth import compound_growth_rate
from investval.multiples import (
    CrossHoldingsMultipleResult,
    adjusted_book_value_of_equity,
    companion_variable,
    enterprise_value,
    ev_to_ebitda_cross_holdings,
    is_consistent_multiple,
    pe_before_rd,
    pe_from_peg,
    peg_ratio,
    relative_multiple,
    tobins_q,
    value_from_future_multiple,
)

# Illustration 17.1 (pp. 644-645, Russian ed.): trailing PE, expected growth
# (in percent) and the printed PEG of the beverage firms, 2001.
BEVERAGE_PEG = pd.DataFrame(
    [
        ("Coca-Cola Bottling", 29.18, 9.50, 3.07),
        ("Molson Inc. Ltd. 'A'", 43.65, 15.50, 2.82),
        ("Anheuser-Busch", 24.31, 11.00, 2.21),
        ("Corby Distilleries Ltd.", 16.24, 7.50, 2.16),
        ("Chalone Wine Group Ltd.", 21.76, 14.00, 1.55),
        ("Andres Wines Ltd. 'A'", 8.96, 3.50, 2.56),
        ("Todhunter Int'l", 8.94, 3.00, 2.98),
        ("Brown-Forman 'B'", 10.07, 11.50, 0.88),
        ("Coors (Adolph) 'B'", 23.02, 10.00, 2.30),
        ("PepsiCo, Inc.", 33.00, 10.50, 3.14),
        ("Coca-Cola", 44.33, 19.00, 2.33),
        ("Boston Beer 'A'", 10.59, 17.13, 0.62),
        ("Whitman Corp.", 25.19, 11.50, 2.19),
        ("Mondavi (Robert) 'A'", 16.47, 14.00, 1.18),
        ("Coca-Cola Enterprises", 37.14, 27.00, 1.38),
        ("Hansen Natural Corp.", 9.70, 17.00, 0.57),
    ],
    columns=["firm", "pe", "growth_percent", "peg"],
).set_index("firm")


class TestPEG:
    @pytest.mark.book
    def test_beverage_pegs(self):
        # Illustration 17.1 (pp. 644-645, Russian ed.): PEG = PE / growth in
        # percent. All printed PEGs match to 0.005 except Corby Distilleries:
        # 16.24 / 7.50 = 2.1653, printed 2.16 (the book divides unrounded
        # inputs), hence abs=0.006 for the column.
        peg = peg_ratio(BEVERAGE_PEG["pe"], BEVERAGE_PEG["growth_percent"] / 100)
        assert isinstance(peg, pd.Series)
        assert list(peg.index) == list(BEVERAGE_PEG.index)
        assert_allclose(peg, BEVERAGE_PEG["peg"], atol=0.006)
        # The sector average printed as 2.00 is the mean of the firms' PEGs.
        assert peg.mean() == pytest.approx(2.00, abs=0.005)

    @pytest.mark.book
    def test_andres_wines(self):
        # Illustration 17.1 (p. 645, Russian ed.): PE = 2.00 x 3.5 = 7.00 for
        # Andres Wines, against an actual PE of 8.96: overvalued once growth
        # is taken into account.
        assert pe_from_peg(2.00, 0.035) == pytest.approx(7.00, abs=0.005)

    @given(st.floats(1.0, 100.0), st.floats(0.005, 0.5))
    def test_round_trip(self, pe, growth):
        assert pe_from_peg(peg_ratio(pe, growth), growth) == pytest.approx(pe)

    def test_kinds(self):
        out = peg_ratio(np.array([[20.0], [30.0]]), np.array([0.10, 0.20]))
        assert_allclose(out, [[2.0, 1.0], [3.0, 1.5]])
        assert type(peg_ratio(20.0, 0.1)) is float
        growth = pd.Series([0.05, 0.10], index=["a", "b"])
        assert list(pe_from_peg(1.5, growth).index) == ["a", "b"]

    def test_policies(self):
        with pytest.raises(ValueError, match="growth"):
            peg_ratio(20.0, 0.0)
        with pytest.raises(ValueError, match="growth"):
            pe_from_peg(1.5, -0.02)
        with iv.config_context(invalid="nan"):
            out = peg_ratio([20.0, 20.0], [0.1, -0.1])
        assert np.isnan(out[1])
        assert out[0] == pytest.approx(2.0)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(pe_from_peg(1.5, 0.0))


class TestRelativeMultiple:
    def test_relative_pe(self):
        assert relative_multiple(30.0, 15.0) == pytest.approx(2.0)
        series = pd.Series([10.0, 30.0], index=["x", "y"])
        out = relative_multiple(series, 20.0)
        assert out.to_dict() == {"x": 0.5, "y": 1.5}
        grid = relative_multiple(np.array([10.0, 20.0]), np.array([[10.0], [20.0]]))
        assert_allclose(grid, [[1.0, 2.0], [0.5, 1.0]])

    def test_policies(self):
        with pytest.raises(ValueError, match="benchmark"):
            relative_multiple(20.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(relative_multiple(20.0, -5.0))


class TestEnterpriseValue:
    def test_definition(self):
        assert enterprise_value(800.0, 300.0, 100.0) == 1000.0
        frame = pd.DataFrame({"equity": [100.0, 200.0], "debt": [50.0, 0.0]})
        out = enterprise_value(frame["equity"], frame["debt"], 20.0)
        assert out.tolist() == [130.0, 180.0]

    @given(st.floats(0, 1e6), st.floats(0, 1e6), st.floats(0, 1e6))
    def test_identity(self, equity, debt, cash):
        assert enterprise_value(equity, debt, cash) == pytest.approx(
            equity + debt - cash
        )


class TestConsistency:
    @pytest.mark.parametrize(
        ("numerator", "denominator", "expected"),
        [
            ("price", "eps", True),
            ("market_value_of_equity", "book_value_of_equity", True),
            ("enterprise_value", "ebitda", True),
            ("enterprise_value", "revenue", True),
            ("enterprise_value", "invested_capital", True),
            # Ch. 17, p. 635: price / EBITDA divides an equity value by an
            # operating (firm) measure.
            ("price", "ebitda", False),
            # Review question 2 of ch. 17 (p. 649): firm value over net income.
            ("enterprise_value", "net_income", False),
            ("market_value_of_equity", "revenue", False),
        ],
    )
    def test_rules(self, numerator, denominator, expected):
        assert is_consistent_multiple(numerator, denominator) is expected

    def test_unknown_measure(self):
        with pytest.raises(ValueError, match="numerator"):
            is_consistent_multiple("cash_flow", "eps")
        with pytest.raises(ValueError, match="denominator"):
            is_consistent_multiple("price", "visits")


# Illustration 18.14 (pp. 693-694, Russian ed.): Segovia owns 51 % of Seville
# Television (consolidated) and 15 % of LatinWorks (a private firm whose
# equity was valued at $370.25 million in illustration 16.6).
SEGOVIA = {
    "market_value_of_equity": 1529.0,
    "debt": 500.0,
    "cash": 0.0,
    "ebitda": 500.0,
    "majority_stake": 0.51,
    "majority_equity_value": 459.0,
    "majority_debt": 150.0,
    "majority_ebitda": 180.0,
    "minority_stake": 0.15,
    "minority_equity_value": 370.25,
    "minority_debt": 100.0,
    "minority_ebitda": 120.0,
}


class TestCrossHoldings:
    @pytest.mark.book
    def test_segovia(self):
        res = ev_to_ebitda_cross_holdings(**SEGOVIA)
        assert isinstance(res, CrossHoldingsMultipleResult)
        # (1529 + 500 - 0) / 500 = 4.06, as printed.
        assert res.consolidated == pytest.approx(4.06, abs=0.005)
        # Parent only: [(1529 - 0.51 x 459 - 0.15 x 370.25) + (500 - 150)] /
        # (500 - 180) = 1589.37 / 320 = 4.97; the book prints 5.7 for the same
        # expression (misprint).
        assert res.parent_only == pytest.approx(4.967, abs=0.0005)
        # Proportional: the book keeps 51 % of Seville's EBITDA and adds 15 %
        # of LatinWorks' (denominator 429.8, as printed) but its numerator
        # (1529 + 500 - 150) drops all of Seville's debt and none of the
        # holdings' proportional debt, giving 4.37. Consistently, 51 % of
        # Seville's and 15 % of LatinWorks' debt stay: 1970.5 / 429.8 = 4.58.
        assert res.proportional == pytest.approx(4.585, abs=0.0005)
        # Consolidated, adjusting for the minority holding: the text adds 49 %
        # of Seville's market value and subtracts the LatinWorks stake, with
        # 100 % of the consolidated debt; the printed expression
        # (1529 + 0.49 x 459 + 500 - 150) / 500 = 4.21 drops Seville's debt
        # and omits the LatinWorks stake. Following the text:
        # (1529 + 224.91 - 55.54 + 500) / 500 = 4.40.
        assert res.consolidated_adjusted == pytest.approx(4.397, abs=0.0005)
        assert res.parent_ebitda == pytest.approx(320.0)
        assert res.proportional_ebitda == pytest.approx(429.8)

    def test_without_holdings_all_measures_agree(self):
        res = ev_to_ebitda_cross_holdings(1000.0, 400.0, 100.0, 260.0)
        expected = 1300.0 / 260.0
        for value in (
            res.consolidated,
            res.parent_only,
            res.proportional,
            res.consolidated_adjusted,
        ):
            assert value == pytest.approx(expected)

    def test_kinds(self):
        equity = pd.Series([1529.0, 1600.0], index=["2010", "2011"])
        res = ev_to_ebitda_cross_holdings(
            **{**SEGOVIA, "market_value_of_equity": equity}
        )
        assert list(res.parent_only.index) == ["2010", "2011"]
        assert res.parent_only["2010"] == pytest.approx(4.967, abs=0.0005)

    def test_policies(self):
        bad = {**SEGOVIA, "majority_ebitda": 600.0}
        with pytest.raises(ValueError, match="EBITDA"):
            ev_to_ebitda_cross_holdings(**bad)
        with iv.config_context(invalid="nan"):
            res = ev_to_ebitda_cross_holdings(**bad)
        assert np.isnan(res.parent_only)
        assert res.consolidated == pytest.approx(4.058)


class TestPEGConsistency:
    @pytest.mark.book
    def test_growth_and_pe_on_the_same_basis(self):
        # Ch. 18, pp. 675-676 (Russian ed.): price $30, EPS $1.50 this year
        # and $3.00 next year, then 5 % a year: five-year growth
        # [2.00 (1.05)^4]^(1/5) - 1 = 19.44 %. The forward PEG (30 / 3) / 19.44
        # = 0.51 counts next year's growth twice; the current PEG
        # (30 / 1.50) / 19.44 = 1.03 is consistent; so is the forward PE over
        # the growth of years 2-5, (30 / 3) / 5 = 2.0.
        growth = compound_growth_rate(1.50, 3.00 * 1.05**4, 5)
        assert growth == pytest.approx(0.1944, abs=0.00005)
        assert peg_ratio(30 / 3.00, growth) == pytest.approx(0.51, abs=0.005)
        assert peg_ratio(30 / 1.50, growth) == pytest.approx(1.03, abs=0.005)
        assert peg_ratio(30 / 3.00, 0.05) == pytest.approx(2.0)


# Illustration 18.12 (p. 688, Russian ed.): automobile firms in May 2011, PE
# and PE of the home market; printed relative PE.
AUTOS = pd.DataFrame(
    [
        ("SAIC", 9.69, 20.66, 0.47),
        ("Dongfeng", 9.01, 20.66, 0.44),
        ("Renault", 3.25, 15.86, 0.21),
        ("VW", 6.71, 16.82, 0.40),
        ("Daimler", 10.37, 16.82, 0.62),
        ("BMW", 9.29, 16.82, 0.55),
        ("Porsche", 2.81, 16.82, 0.17),
        ("Audi", 10.32, 16.82, 0.61),
        ("Astra", 15.63, 21.82, 0.72),
        ("Fiat", 14.64, 15.02, 0.97),
        ("Honda", 10.55, 17.5, 0.60),
        ("Toyota", 26.10, 17.5, 1.49),
        ("Nissan", 10.63, 17.5, 0.61),
        ("Suzuki", 22.42, 17.5, 1.28),
        ("Hyundai", 8.50, 16.98, 0.50),
        ("Kia", 11.64, 16.98, 0.69),
        ("GM", 5.65, 19.16, 0.30),
        ("Ford", 7.87, 19.16, 0.41),
    ],
    columns=["firm", "pe", "market_pe", "relative_pe"],
).set_index("firm")


@pytest.mark.book
def test_relative_pe_of_automobile_firms():
    # Illustration 18.12: relative PE = PE / PE of the home market. All match
    # to 0.005 except Renault (3.25 / 15.86 = 0.2049, printed 0.21) and GM
    # (5.65 / 19.16 = 0.2949, printed 0.30), probably from unrounded PEs.
    rel = relative_multiple(AUTOS["pe"], AUTOS["market_pe"])
    printed = AUTOS["relative_pe"].copy()
    printed[["Renault", "GM"]] = [0.2049, 0.2949]
    assert_allclose(rel, printed, atol=0.005)
    assert list(rel.index) == list(AUTOS.index)


class TestCompanionVariable:
    def test_box_of_chapter_20(self):
        # Ch. 20, box on companion variables (p. 764, Russian ed.).
        assert companion_variable("pe") == "growth"
        assert companion_variable("pbv") == "roe"
        assert companion_variable("ps") == "net_margin"
        assert companion_variable("ev_to_ebitda") == "reinvestment_rate"
        assert companion_variable("ev_to_invested_capital") == "roc"
        assert companion_variable("ev_to_sales") == "after_tax_operating_margin"

    def test_unknown(self):
        with pytest.raises(ValueError, match="unknown multiple"):
            companion_variable("price_to_cash_flow")


class TestPEBeforeRD:
    @pytest.mark.book
    def test_amylin(self):
        # Illustration 18.13 (p. 691, Russian ed.): price $13.28; forward PE
        # on 2016 EPS of $1.25 is 10.62; adding R&D back to the $1.05 loss
        # gives about $0.15 a share and a PE of 88.53.
        forward_pe = 13.28 / 1.25
        assert forward_pe == pytest.approx(10.62, abs=0.005)
        assert pe_before_rd(13.28, -1.05, 1.20) == pytest.approx(88.53, abs=0.005)

    def test_amortization(self):
        assert pe_before_rd(1000.0, 40.0, 30.0, rd_amortization=20.0) == 20.0
        out = pe_before_rd(pd.Series([100.0, 200.0], index=["a", "b"]), 5.0, 5.0)
        assert out.to_dict() == {"a": 10.0, "b": 20.0}

    def test_policies(self):
        with pytest.raises(ValueError, match="positive"):
            pe_before_rd(100.0, -10.0, 5.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(pe_before_rd(100.0, -10.0, 5.0))


class TestBookValueAndQ:
    @pytest.mark.book
    def test_buyback_box(self):
        # Ch. 19, box on p. 711 (Russian ed.): market value 100 and book value
        # 50 (PBV 2); after borrowing 25 for a buyback, 75 and 25 (PBV 3).
        assert 100 / 50 == 2.0
        assert 75 / 25 == 3.0
        assert adjusted_book_value_of_equity(25.0, buybacks=25.0) == 50.0
        assert adjusted_book_value_of_equity(80.0, goodwill=30.0) == 50.0

    def test_tobins_q(self):
        assert tobins_q(1200.0, 1000.0) == pytest.approx(1.2)
        out = tobins_q(pd.Series([900.0, 1100.0], index=["x", "y"]), 1000.0)
        assert out.to_dict() == {"x": 0.9, "y": 1.1}
        with pytest.raises(ValueError, match="replacement_cost"):
            tobins_q(100.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(tobins_q(100.0, -5.0))


class TestFutureMultiple:
    @pytest.mark.book
    def test_tesla(self):
        # Ch. 20, pp. 784-785 (Russian ed.): revenue of $4,877 million in ten
        # years at the comparables' 0.82 times sales is $3,999 million; divided
        # by 2.5945 it is $1,541 million today (the book does not state the
        # cost of capital; 2.5945 = 1.10003^10). Adding cash of 196 and
        # subtracting debt of 106 and options of 152 over 94.908 million
        # shares gives $15.59 a share.
        value_in_ten_years = 4877 * 0.82
        assert value_in_ten_years == pytest.approx(3999, abs=0.5)
        rate = 2.5945**0.1 - 1
        value = value_from_future_multiple(4877.0, 0.82, rate, 10)
        assert value == pytest.approx(1541, abs=0.5)
        assert (value + 196 - 106 - 152) / 94.908 == pytest.approx(15.59, abs=0.005)

    def test_kinds_and_policies(self):
        out = value_from_future_multiple(
            pd.Series([100.0, 200.0], index=["a", "b"]), 10.0, 0.10, 2
        )
        assert out["a"] == pytest.approx(1000 / 1.21)
        grid = value_from_future_multiple(
            1.0, 10.0, np.array([0.08, 0.10]), np.array([[1], [5]])
        )
        assert grid.shape == (2, 2)
        with pytest.raises(ValueError, match="discount_rate"):
            value_from_future_multiple(1.0, 10.0, -1.0, 5)

    def test_distant_years_without_overflow_warning(self):
        # Regression: (1 + r)^n overflowed with a RuntimeWarning; the value
        # tends to zero, which is the answer.
        assert value_from_future_multiple(4877.0, 0.82, 0.10, 1e4) == 0.0
        out = value_from_future_multiple(4877.0, 0.82, 0.10, np.array([10, 1e4]))
        assert out[1] == 0.0 and out[0] > 0.0


class TestInputKinds:
    """Pandas labels and broadcasting, the rules of the whole subpackage."""

    def test_frame_and_series_pair_by_label(self):
        pe = pd.DataFrame({"X": [20.0, 30.0], "Y": [10.0, 12.0]}, index=["r1", "r2"])
        by_column = pd.Series({"Y": 0.05, "X": 0.10})
        out = peg_ratio(pe, by_column)
        assert out.loc["r1", "X"] == pytest.approx(2.0)
        assert out.loc["r1", "Y"] == pytest.approx(2.0)
        # A Series indexed by the row labels pairs with the rows.
        by_row = pd.Series({"r2": 0.06, "r1": 0.10})
        out = peg_ratio(pe, by_row)
        assert list(out.columns) == ["X", "Y"]
        assert out.loc["r2", "Y"] == pytest.approx(2.0)
        assert out.loc["r1", "X"] == pytest.approx(2.0)

    def test_series_with_a_grid_raises(self):
        equity = pd.Series([100.0, 200.0], index=["a", "b"])
        with pytest.raises(ValueError, match=r"debt has shape \(3, 1\).*equity"):
            enterprise_value(equity, np.ones((3, 1)), 0.0)
        with pytest.raises(ValueError, match="discount_rate has shape"):
            value_from_future_multiple(
                equity, 10.0, np.array([[0.08], [0.1], [0.12]]), 5
            )
        # Plain arrays give the grid.
        grid = enterprise_value(equity.to_numpy(), np.ones((3, 1)), 0.0)
        assert grid.shape == (3, 2)
