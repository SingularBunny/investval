from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import investval as iv
from investval import cost_of_capital as cc


class TestCapm:
    @pytest.mark.book
    def test_con_ed(self):
        # Book, illustration 13.1 (p. 466): 3.5 % + 0.8 x 5 % = 7.5 %.
        assert cc.capm_cost_of_equity(0.035, 0.8, 0.05) == pytest.approx(0.075)

    def test_series(self):
        betas = pd.Series({"a": 1.0, "b": 2.0})
        out = cc.capm_cost_of_equity(0.03, betas, 0.05)
        assert list(out.index) == ["a", "b"]
        assert out["b"] == pytest.approx(0.13)


class TestBetaLeverage:
    @given(
        st.floats(0.1, 3.0),
        st.floats(0.0, 5.0),
        st.floats(0.0, 0.6),
    )
    def test_round_trip(self, bu, de, t):
        bl = cc.lever_beta(bu, de, t)
        assert cc.unlever_beta(bl, de, t) == pytest.approx(bu)

    def test_values(self):
        assert cc.lever_beta(1.0, 0.5, 0.4) == pytest.approx(1.3)

    def test_array_broadcast(self):
        out = cc.lever_beta(0.8, np.array([0.0, 0.25, 1.0]), 0.3)
        assert out.shape == (3,)
        assert out[0] == pytest.approx(0.8)

    def test_unlever_invalid_denominator(self):
        with pytest.raises(ValueError, match="must be positive"):
            cc.unlever_beta(1.0, -2.0, 0.0)


class TestWacc:
    def test_basic(self):
        assert cc.wacc(0.10, 0.06, 0.40, 0.30) == pytest.approx(0.07 + 0.06 * 0.6 * 0.3)

    def test_preferred(self):
        out = cc.wacc(
            0.10, 0.06, 0.40, 0.30, preferred_to_capital=0.1, cost_of_preferred=0.08
        )
        assert out == pytest.approx(0.10 * 0.6 + 0.06 * 0.6 * 0.3 + 0.08 * 0.1)

    def test_no_debt_equals_cost_of_equity(self):
        assert cc.wacc(0.09, 0.05, 0.3, 0.0) == pytest.approx(0.09)

    def test_invalid_weights(self):
        with pytest.raises(ValueError, match="capital weights"):
            cc.wacc(0.1, 0.05, 0.3, 1.2)
        with iv.config_context(invalid="nan"):
            out = cc.wacc(0.1, 0.05, 0.3, np.array([0.3, 1.2]))
        assert np.isnan(out[1])

    def test_after_tax_cost_of_debt(self):
        assert cc.after_tax_cost_of_debt(0.05, 0.4) == pytest.approx(0.03)


class TestRatios:
    def test_ratios(self):
        assert cc.debt_to_capital_ratio(30.0, 70.0) == pytest.approx(0.3)
        assert cc.debt_to_equity_ratio(30.0, 70.0) == pytest.approx(30 / 70)
        assert cc.interest_coverage_ratio(615.0, 100.0) == pytest.approx(6.15)

    def test_ratio_domain(self):
        with pytest.raises(ValueError):
            cc.debt_to_equity_ratio(1.0, 0.0)
        with pytest.raises(ValueError):
            cc.debt_to_capital_ratio(0.0, 0.0)

    def test_zero_interest_is_infinite_coverage(self):
        assert np.isinf(cc.interest_coverage_ratio(10.0, 0.0))
        assert cc.synthetic_rating(cc.interest_coverage_ratio(10.0, 0.0)) == "AAA"


class TestSyntheticRating:
    @pytest.mark.book
    def test_book_small_firm(self):
        # Book, ch. 8 (p. 309): coverage 6.15 for a small firm -> A, spread 1.00 %.
        assert cc.synthetic_rating(6.15) == "A"
        assert cc.synthetic_default_spread(6.15) == pytest.approx(0.01)

    @pytest.mark.parametrize(
        ("coverage", "small", "large"),
        [
            (13.0, "AAA", "AAA"),
            (12.5, "AAA", "AAA"),
            (9.0, "A+", "AAA"),
            (5.0, "A-", "A"),
            (3.2, "BB", "A-"),
            (1.0, "CC", "CCC"),
            (0.3, "D", "C"),
            (-5.0, "D", "D"),
        ],
    )
    def test_table_boundaries(self, coverage, small, large):
        assert cc.synthetic_rating(coverage, table="small") == small
        assert cc.synthetic_rating(coverage, table="large") == large

    def test_vectorised_and_series(self):
        cov = pd.Series([10.0, np.nan], index=["x", "y"])
        ratings = cc.synthetic_rating(cov)
        assert ratings["x"] == "AA" and pd.isna(ratings["y"])
        spreads = cc.synthetic_default_spread(cov)
        assert spreads["x"] == pytest.approx(0.0065) and np.isnan(spreads["y"])

    def test_custom_table(self):
        table = pd.DataFrame(
            {
                "min_coverage": [-np.inf, 3.0],
                "rating": ["junk", "good"],
                "default_spread": [0.05, 0.01],
            }
        )
        assert cc.synthetic_rating(4.0, table=table) == "good"
        assert cc.synthetic_default_spread(1.0, table=table) == pytest.approx(0.05)

    def test_custom_table_missing_columns(self):
        with pytest.raises(ValueError, match="lacks columns"):
            cc.synthetic_rating(1.0, table=pd.DataFrame({"rating": ["A"]}))

    def test_unknown_table(self):
        with pytest.raises(ValueError, match="kind must be one of"):
            cc.synthetic_rating(1.0, table="medium")
