from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.exceptions import InvalidInputWarning
from investval.options import (
    BinomialTreeResult,
    binomial_moves,
    binomial_option_value,
    binomial_tree,
    binomial_tree_from_prices,
    black_scholes_call,
    black_scholes_put,
)


class TestBinomialMoves:
    @pytest.mark.book
    def test_black_scholes_to_binomial_box(self):
        # Box "From the Black-Scholes model to the binomial model", p. 160
        # (Russian ed.): sigma 40 %, r 5 %, one-year periods -> u 1.4477, d 0.6505.
        moves = binomial_moves(0.40, 0.05, dt=1.0)
        assert moves.up == pytest.approx(1.4477, abs=5e-5)
        assert moves.down == pytest.approx(0.6505, abs=5e-5)

    @pytest.mark.book
    def test_delay_option_moves(self):
        # Illustration 28.1 in binomial form, p. 1082 (Russian ed.): sigma 42 %,
        # r 5 %, cost of delay 20 % -> u 1.1994, d 0.5178.
        moves = binomial_moves(0.42, 0.05, 0.20, dt=1.0)
        assert moves.up == pytest.approx(1.1994, abs=5e-5)
        assert moves.down == pytest.approx(0.5178, abs=5e-5)

    @pytest.mark.book
    def test_ambev_moves(self):
        # Illustration 29.1, p. 1105 (Russian ed.): sigma 35 %, r 5 % ->
        # u 1.4032, d 0.6968.
        moves = binomial_moves(0.35, 0.05, dt=1.0)
        assert moves.up == pytest.approx(1.4032, abs=5e-5)
        assert moves.down == pytest.approx(0.6968, abs=5e-5)

    def test_recombination(self):
        # p. 1082: 17.345 growing by 19.94 % equals 40.179 falling by 48.22 %.
        moves = binomial_moves(0.42, 0.05, 0.20)
        assert 33.5 * moves.up * moves.down == pytest.approx(
            33.5 * moves.down * moves.up
        )

    def test_cox_ross_rubinstein(self):
        moves = binomial_moves(0.3, 0.05, dt=0.25, tree="cox-ross-rubinstein")
        assert moves.up == pytest.approx(math.exp(0.3 * 0.5))
        assert moves.up * moves.down == pytest.approx(1.0)

    def test_small_steps(self):
        moves = binomial_moves(0.40, 0.05, dt=1 / 12)
        assert moves.up == pytest.approx(math.exp(0.4 / math.sqrt(12) - 0.03 / 12))

    def test_vectorised_and_series(self):
        out = binomial_moves(np.array([[0.2], [0.4]]), np.array([0.03, 0.05, 0.07]))
        assert out.up.shape == (2, 3)
        vols = pd.Series([0.2, 0.4], index=["low", "high"])
        res = binomial_moves(vols, 0.05)
        assert list(res.up.index) == ["low", "high"]
        assert res.up["high"] > res.up["low"]

    def test_scalar_returns_float(self):
        assert type(binomial_moves(0.3, 0.05).up) is float

    def test_negative_volatility(self):
        with pytest.raises(ValueError, match="volatility"):
            binomial_moves(-0.2, 0.05)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(binomial_moves(-0.2, 0.05).up)
        with iv.config_context(invalid="nan"):
            out = binomial_moves(np.array([0.2, -0.2]), 0.05)
        assert np.isnan(out.down[1]) and out.down[0] > 0

    def test_nonpositive_dt(self):
        with pytest.raises(ValueError, match="dt"):
            binomial_moves(0.2, 0.05, dt=0.0)

    def test_unknown_tree(self):
        with pytest.raises(ValueError, match="tree"):
            binomial_moves(0.2, 0.05, tree="leisen-reimer")


class TestExplicitTree:
    PRICES = ([50.0], [70.0, 35.0], [100.0, 50.0, 25.0])

    @pytest.mark.book
    def test_illustration_5_1(self):
        # Illustration 5.1, pp. 148-149 (Russian ed.): strike 50, 11 % a period.
        res = binomial_tree_from_prices(self.PRICES, 50.0, 0.11)
        assert isinstance(res, BinomialTreeResult)
        # Step 1 (node $70): buy 1 share, borrow $45 -> call worth $25.
        assert res.delta.loc[0, 1] == pytest.approx(1.0)
        assert res.borrowing.loc[0, 1] == pytest.approx(45.0, abs=0.5)
        assert res.option_values.loc[0, 1] == pytest.approx(25.0, abs=0.5)
        # Node $35: nothing to replicate.
        assert res.delta.loc[1, 1] == 0.0
        assert res.option_values.loc[1, 1] == 0.0
        # Step 2 (t = 0): buy 5/7 share, borrow $22.50.
        assert res.delta.loc[0, 0] == pytest.approx(5 / 7, abs=5e-3)
        assert res.borrowing.loc[0, 0] == pytest.approx(22.5, abs=0.05)
        # The book's $13.21 = 5/7 x 50 - 22.5 uses the rounded $25 and $22.50;
        # unrounded replication gives 13.17 (rel. difference 3.2e-3).
        assert res.value == pytest.approx(13.21, rel=5e-3)
        assert res.value == pytest.approx(
            res.delta.loc[0, 0] * 50.0 - res.borrowing.loc[0, 0]
        )

    def test_replication_reproduces_payoffs(self):
        res = binomial_tree_from_prices(self.PRICES, 50.0, 0.11)
        delta, borrow = res.delta.loc[0, 1], res.borrowing.loc[0, 1]
        assert delta * 100.0 - 1.11 * borrow == pytest.approx(50.0)
        assert delta * 50.0 - 1.11 * borrow == pytest.approx(0.0, abs=1e-12)

    def test_american_put_is_worth_more(self):
        european = binomial_tree_from_prices(self.PRICES, 60.0, 0.11, kind="put")
        american = binomial_tree_from_prices(
            self.PRICES, 60.0, 0.11, kind="put", style="american"
        )
        assert american.value > european.value
        assert american.exercise.loc[1, 1]  # exercise at $35

    def test_tables_layout(self):
        res = binomial_tree_from_prices(self.PRICES, 50.0, 0.11)
        assert res.prices.index.name == "down_moves"
        assert res.prices.columns.name == "step"
        assert np.isnan(res.prices.loc[2, 0])
        assert math.isnan(res.up)

    def test_ragged_tree_raises(self):
        with pytest.raises(ValueError, match="level"):
            binomial_tree_from_prices(([50.0], [70.0]), 50.0, 0.1)

    def test_arbitrage_tree(self):
        prices = ([50.0], [60.0, 56.0])  # riskless 25 % beats the up move
        with pytest.raises(ValueError, match="arbitrage"):
            binomial_tree_from_prices(prices, 50.0, 0.25)
        with iv.config_context(invalid="nan"):
            assert math.isnan(binomial_tree_from_prices(prices, 50.0, 0.25).value)


class TestBinomialTree:
    @pytest.mark.book
    def test_black_scholes_to_binomial_box_prices(self):
        # Box, p. 160 (Russian ed.): $30 asset, sigma 40 %, r 5 %. (The book
        # prints "$40 (0.6505) = $19.52"; $30 is meant.)
        res = binomial_tree(30.0, 30.0, 4.0, 0.40, 0.05, n_steps=4)
        printed = {
            1: [43.43, 19.52],
            2: [62.88, 28.25, 12.69],
            3: [91.03, 40.90, 18.38, 8.26],
        }
        for step, values in printed.items():
            assert_allclose(res.prices[step].dropna(), values, atol=0.005)

    @pytest.mark.book
    def test_delay_option_tree(self):
        # Figure 28.2, p. 1083 (Russian ed.).
        res = binomial_tree(33.5, 50.0, 5.0, 0.42, 0.05, 0.20, n_steps=5)
        printed = {
            1: [40.18, 17.35],
            2: [48.19, 20.80, 8.98],
            3: [57.80, 24.95, 10.77, 4.65],
            4: [69.32, 29.93, 12.92, 5.58, 2.41],
            5: [83.14, 35.89, 15.50, 6.69, 2.89, 1.25],
        }
        for step, values in printed.items():
            assert_allclose(res.prices[step].dropna(), values, atol=0.005)

    @pytest.mark.book
    def test_ambev_expansion_option(self):
        # Illustration 29.1 and figure 29.2, pp. 1104-1105 (Russian ed.): the
        # replicating portfolio is built with (1 + r) per period, as in
        # illustration 5.1 -> $203 million.
        res = binomial_tree(
            750.0, 1000.0, 5.0, 0.35, 0.05, n_steps=5, compounding="discrete"
        )
        printed = {
            1: [1052, 523],
            2: [1477, 733, 364],
            3: [2072, 1029, 511, 254],
            4: [2908, 1444, 717, 356, 177],
            5: [4080, 2026, 1006, 500, 248, 123],
        }
        for step, values in printed.items():
            assert_allclose(res.prices[step].dropna(), values, atol=0.5)
        assert res.value == pytest.approx(203.0, abs=0.5)
        assert res.probability == pytest.approx(0.5, abs=1e-4)

    def test_replicating_portfolio_identity(self):
        res = binomial_tree(100.0, 95.0, 1.0, 0.3, 0.04, 0.02, n_steps=4)
        s = res.prices.loc[0, 0]
        assert res.value == pytest.approx(
            res.delta.loc[0, 0] * s - res.borrowing.loc[0, 0]
        )

    def test_value_matches_vectorised_function(self):
        kwargs = {"n_steps": 25, "kind": "put", "style": "american"}
        res = binomial_tree(40.0, 45.0, 0.75, 0.3, 0.05, 0.01, **kwargs)
        assert res.value == pytest.approx(
            binomial_option_value(40.0, 45.0, 0.75, 0.3, 0.05, 0.01, **kwargs)
        )
        assert res.exercise.to_numpy().any()

    def test_scalar_only(self):
        with pytest.raises(ValueError, match="scalar"):
            binomial_tree(np.array([30.0, 31.0]), 30.0, 1.0, 0.3, 0.05, n_steps=3)

    def test_summary_mentions_tables(self):
        text = binomial_tree(30.0, 30.0, 1.0, 0.3, 0.05, n_steps=2).summary()
        assert "prices:" in text and "option_values:" in text


class TestBinomialOptionValue:
    @pytest.mark.parametrize("kind", ["call", "put"])
    @pytest.mark.parametrize("tree", ["jarrow-rudd", "cox-ross-rubinstein"])
    def test_converges_to_black_scholes(self, kind, tree):
        bs = black_scholes_call if kind == "call" else black_scholes_put
        args = (100.0, 105.0, 1.5, 0.3, 0.05, 0.02)
        value = binomial_option_value(*args, n_steps=2000, kind=kind, tree=tree)
        assert value == pytest.approx(bs(*args), rel=1e-3)

    @pytest.mark.book
    def test_delay_option_fine_grid(self):
        # Illustration 28.1, p. 1083 (Russian ed.): "the binomial tree gives
        # $1.02 million, slightly above the Black-Scholes $1.019 million; the
        # difference narrows with shorter periods" (S = 33.52, the unrounded PV).
        value = binomial_option_value(
            33.5216, 50.0, 5.0, 0.42, 0.05, 0.20, n_steps=1000
        )
        assert value == pytest.approx(1.02, abs=0.005)

    @pytest.mark.book
    def test_airbus_abandonment_binomial(self):
        # Illustration 29.4, footnote p. 1123 (Russian ed.): the binomial model
        # gives $46.44 million for the abandonment put. Reproduced with annual
        # steps, early exercise and the yield as printed, 3.33 % (1/30 itself
        # gives 46.454).
        value = binomial_option_value(
            480.0,
            400.0,
            5.0,
            0.25,
            0.05,
            0.0333,
            n_steps=5,
            kind="put",
            style="american",
        )
        assert value == pytest.approx(46.44, abs=0.005)

    @given(
        st.floats(20.0, 200.0),
        st.floats(20.0, 200.0),
        st.floats(0.1, 5.0),
        st.floats(0.05, 0.8),
        st.floats(0.0, 0.10),
        st.floats(0.0, 0.08),
        st.sampled_from(["continuous", "discrete"]),
    )
    @settings(max_examples=40, deadline=None)
    def test_put_call_parity_holds_on_the_lattice(self, s, k, t, sigma, r, y, comp):
        kwargs = {"n_steps": 30, "compounding": comp}
        call = binomial_option_value(s, k, t, sigma, r, y, **kwargs)
        put = binomial_option_value(s, k, t, sigma, r, y, kind="put", **kwargs)
        if comp == "continuous":
            parity = s * math.exp(-y * t) - k * math.exp(-r * t)
        else:
            parity = s * (1 + y) ** -t - k * (1 + r) ** -t
        assert call - put == pytest.approx(parity, abs=1e-8 * max(s, k))

    @given(
        st.floats(20.0, 200.0),
        st.floats(20.0, 200.0),
        st.floats(0.1, 3.0),
        st.floats(0.05, 0.8),
        st.floats(0.0, 0.10),
        st.floats(0.0, 0.08),
        st.sampled_from(["call", "put"]),
    )
    @settings(max_examples=40, deadline=None)
    def test_american_bounds(self, s, k, t, sigma, r, y, kind):
        kwargs = {"n_steps": 40, "kind": kind}
        european = binomial_option_value(s, k, t, sigma, r, y, **kwargs)
        american = binomial_option_value(
            s, k, t, sigma, r, y, style="american", **kwargs
        )
        intrinsic = max(s - k, 0.0) if kind == "call" else max(k - s, 0.0)
        assert american >= european - 1e-9 * max(s, k)
        assert american >= intrinsic - 1e-9 * max(s, k)

    def test_american_call_without_dividends_equals_european(self):
        args = (50.0, 45.0, 2.0, 0.35, 0.06)
        assert binomial_option_value(
            *args, n_steps=200, style="american"
        ) == pytest.approx(binomial_option_value(*args, n_steps=200))

    def test_american_put_premium(self):
        args = (40.0, 45.0, 2.0, 0.3, 0.08)
        american = binomial_option_value(
            *args, n_steps=300, kind="put", style="american"
        )
        european = binomial_option_value(*args, n_steps=300, kind="put")
        assert american > european
        assert american >= 5.0  # never below the exercise value

    def test_discrete_dividends_converge_to_escrowed_black_scholes(self):
        # Escrowed-dividend model: a European option on S - PV(dividends).
        div, tau, r = 1.5, 0.4, 0.05
        value = binomial_option_value(
            60.0,
            58.0,
            1.0,
            0.25,
            r,
            n_steps=1500,
            dividends=[div],
            dividend_times=[tau],
        )
        expected = black_scholes_call(
            60.0 - div * math.exp(-r * tau), 58.0, 1.0, 0.25, r
        )
        assert value == pytest.approx(expected, rel=1e-3)

    @pytest.mark.book
    def test_illustration_5_5_binomial_early_exercise(self):
        # Illustration 5.5, p. 158 (Russian ed.): $40 stock, $35 strike, eight
        # months, variance 0.05, 4 %, three $0.80 dividends. The European
        # value with all dividends removed is the book's $4.757; approach 2
        # (binomial, exercise allowed at every node) must be worth at least
        # approach 1 (pseudo-American, $5.131), which only considers exercise
        # just before each ex-dividend date.
        args = (40.0, 35.0, 8 / 12, math.sqrt(0.05), 0.04)
        kwargs = {
            "n_steps": 480,
            "dividends": [0.8, 0.8, 0.8],
            "dividend_times": [1 / 12, 4 / 12, 7 / 12],
        }
        european = binomial_option_value(*args, **kwargs)
        american = binomial_option_value(*args, style="american", **kwargs)
        assert european == pytest.approx(4.757, rel=2e-3)
        assert american >= 5.131

    def test_dividends_after_maturity_are_ignored(self):
        base = binomial_option_value(60.0, 58.0, 1.0, 0.25, 0.05, n_steps=50)
        late = binomial_option_value(
            60.0,
            58.0,
            1.0,
            0.25,
            0.05,
            n_steps=50,
            dividends=[2.0],
            dividend_times=[1.5],
        )
        assert late == pytest.approx(base)

    def test_series_keeps_index(self):
        spots = pd.Series([90.0, 110.0], index=["low", "high"], name="spot")
        out = binomial_option_value(spots, 100.0, 1.0, 0.25, 0.04, n_steps=50)
        assert isinstance(out, pd.Series)
        assert list(out.index) == ["low", "high"]
        assert out["high"] > out["low"]

    def test_broadcasting(self):
        out = binomial_option_value(
            np.array([[90.0], [110.0]]),
            np.array([95.0, 100.0, 105.0]),
            1.0,
            0.25,
            0.04,
            n_steps=40,
            style="american",
        )
        assert out.shape == (2, 3)
        assert np.all(np.diff(out, axis=1) < 0)

    def test_scalar_returns_float(self):
        assert (
            type(binomial_option_value(30.0, 30.0, 1.0, 0.3, 0.05, n_steps=3)) is float
        )

    def test_invalid_inputs(self):
        with pytest.raises(ValueError, match="volatility"):
            binomial_option_value(30.0, 30.0, 1.0, 0.0, 0.05, n_steps=3)
        with pytest.raises(ValueError, match="maturity"):
            binomial_option_value(30.0, 30.0, 0.0, 0.3, 0.05, n_steps=3)
        with pytest.raises(ValueError, match="underlying"):
            binomial_option_value(-30.0, 30.0, 1.0, 0.3, 0.05, n_steps=3)
        with iv.config_context(invalid="nan"):
            out = binomial_option_value(
                np.array([30.0, -30.0]), 30.0, 1.0, 0.3, 0.05, n_steps=3
            )
        assert np.isnan(out[1]) and out[0] > 0
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(
                binomial_option_value(30.0, -1.0, 1.0, 0.3, 0.05, n_steps=3)
            )

    def test_probability_outside_unit_interval(self):
        # A coarse Cox-Ross-Rubinstein tree with a large drift admits arbitrage.
        kwargs = {"n_steps": 1, "tree": "cox-ross-rubinstein"}
        with pytest.raises(ValueError, match="probability"):
            binomial_option_value(30.0, 30.0, 1.0, 0.1, 0.5, **kwargs)
        with iv.config_context(invalid="nan"):
            assert math.isnan(
                binomial_option_value(30.0, 30.0, 1.0, 0.1, 0.5, **kwargs)
            )

    def test_dividends_exceeding_price(self):
        with pytest.raises(ValueError, match="dividends"):
            binomial_option_value(
                1.0,
                1.0,
                1.0,
                0.3,
                0.05,
                n_steps=3,
                dividends=[2.0],
                dividend_times=[0.5],
            )

    def test_structural_errors(self):
        with pytest.raises(TypeError, match="n_steps"):
            binomial_option_value(30.0, 30.0, 1.0, 0.3, 0.05, n_steps=2.5)
        with pytest.raises(ValueError, match="n_steps"):
            binomial_option_value(30.0, 30.0, 1.0, 0.3, 0.05, n_steps=0)
        with pytest.raises(ValueError, match="kind"):
            binomial_option_value(
                30.0, 30.0, 1.0, 0.3, 0.05, n_steps=3, kind="straddle"
            )
        with pytest.raises(ValueError, match="style"):
            binomial_option_value(
                30.0, 30.0, 1.0, 0.3, 0.05, n_steps=3, style="bermudan"
            )
        with pytest.raises(ValueError, match="compounding"):
            binomial_option_value(
                30.0, 30.0, 1.0, 0.3, 0.05, n_steps=3, compounding="annual"
            )
        with pytest.raises(ValueError, match="dividend_times"):
            binomial_option_value(
                30.0,
                30.0,
                1.0,
                0.3,
                0.05,
                n_steps=3,
                dividends=[1.0],
                dividend_times=[],
            )


class TestReviewRegressions:
    def test_series_are_paired_by_label(self):
        s = pd.Series([90.0, 110.0], index=["a", "b"])
        k = pd.Series([120.0, 80.0], index=["b", "a"])
        out = binomial_option_value(s, k, 1.0, 0.25, 0.05, n_steps=50)
        assert out["a"] == pytest.approx(
            binomial_option_value(90.0, 80.0, 1.0, 0.25, 0.05, n_steps=50)
        )

    def test_zero_underlying_with_dividends_is_flagged(self):
        kwargs = {
            "n_steps": 50,
            "kind": "put",
            "dividends": [5.0],
            "dividend_times": [0.5],
        }
        with pytest.raises(ValueError, match="dividends"):
            binomial_option_value(0.0, 10.0, 1.0, 0.3, 0.05, **kwargs)

    def test_long_fine_tree_does_not_overflow(self):
        # u**n overflows a float here; the tree works with log prices.
        kwargs = {"n_steps": 1000, "tree": "cox-ross-rubinstein"}
        value = binomial_option_value(100.0, 120.0, 25.0, 6.0, 0.05, **kwargs)
        assert math.isfinite(value)
        assert value == pytest.approx(
            black_scholes_call(100.0, 120.0, 25.0, 6.0, 0.05), rel=1e-2
        )

    def test_invalid_tree_shows_no_numbers(self):
        with iv.config_context(invalid="nan"):
            res = binomial_tree(-30.0, 30.0, 1.0, 0.3, 0.05, n_steps=2)
        assert math.isnan(res.value) and math.isnan(res.probability)
        assert res.prices.isna().all().all() and not res.exercise.to_numpy().any()

    def test_riskless_node_in_a_given_tree(self):
        res = binomial_tree_from_prices(
            [[50.0], [100.0, 0.0], [200.0, 0.0, 0.0]], 50.0, 0.0
        )
        assert res.value == pytest.approx(37.5)
        assert res.delta.loc[1, 1] == 0.0
