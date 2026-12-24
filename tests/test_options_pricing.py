from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.exceptions import InvalidInputWarning
from investval.options import (
    BlackScholesResult,
    PseudoAmericanResult,
    annualize_volatility,
    black_scholes,
    black_scholes_call,
    black_scholes_greeks,
    black_scholes_put,
    call_from_put,
    capped_call,
    continuous_rate,
    dilution_adjusted_call,
    dividend_adjusted_underlying,
    implied_volatility,
    pseudo_american_call,
    put_from_call,
)

positive = st.floats(0.5, 200.0)


class TestBlackScholes:
    def test_textbook_value(self):
        assert black_scholes_call(100.0, 100.0, 1.0, 0.2, 0.05) == pytest.approx(
            10.4506, abs=1e-4
        )
        assert black_scholes_put(100.0, 100.0, 1.0, 0.2, 0.05) == pytest.approx(
            5.5735, abs=1e-4
        )

    @given(
        positive,
        positive,
        st.floats(0.05, 10.0),
        st.floats(0.05, 1.5),
        st.floats(-0.02, 0.15),
        st.floats(0.0, 0.1),
    )
    def test_put_call_parity(self, s, k, t, sigma, r, y):
        call = black_scholes_call(s, k, t, sigma, r, y)
        put = black_scholes_put(s, k, t, sigma, r, y)
        parity = s * math.exp(-y * t) - k * math.exp(-r * t)
        assert call - put == pytest.approx(parity, abs=1e-8 * max(s, k))

    def test_zero_volatility_and_expiry_give_intrinsic_value(self):
        assert black_scholes_call(110.0, 100.0, 1.0, 0.0, 0.0) == pytest.approx(10.0)
        assert black_scholes_call(90.0, 100.0, 0.0, 0.3, 0.05) == pytest.approx(0.0)
        assert black_scholes_put(90.0, 100.0, 0.0, 0.3, 0.05) == pytest.approx(10.0)

    def test_bounds(self):
        call = black_scholes_call(50.0, np.array([0.0, 50.0, 1e6]), 2.0, 0.4, 0.03)
        assert call[0] == pytest.approx(50.0)
        assert 0.0 < call[1] < 50.0
        assert call[2] == pytest.approx(0.0, abs=1e-9)

    def test_series_keeps_index(self):
        spots = pd.Series([90.0, 110.0], index=["low", "high"])
        out = black_scholes_call(spots, 100.0, 1.0, 0.25, 0.04)
        assert list(out.index) == ["low", "high"]
        assert out["high"] > out["low"]

    def test_negative_volatility(self):
        with pytest.raises(ValueError, match="volatility"):
            black_scholes_call(100.0, 100.0, 1.0, -0.2, 0.05)
        with iv.config_context(invalid="nan"):
            assert math.isnan(black_scholes_put(100.0, 100.0, 1.0, -0.2, 0.05))


class TestDilution:
    @pytest.mark.book
    def test_avatek(self):
        # Book, illustration 5.6, p. 161 (Russian ed.): warrant value $0.12. The
        # book prints the adjusted price as 0.3544; its own formula gives
        # (0.38 x 19.637 + 0.12 x 1.8) / 21.437 = 0.3582. Both round to $0.12.
        value = dilution_adjusted_call(
            0.38,
            2.25,
            4.0,
            0.93,
            0.049,
            n_shares=19.637,
            n_options=1.8,
            option_price=0.12,
        )
        assert value == pytest.approx(0.12, abs=0.005)

    def test_fixed_point_is_consistent(self):
        w = dilution_adjusted_call(
            20.0, 15.0, 3.0, 0.4, 0.04, n_shares=100.0, n_options=20.0
        )
        adjusted = (20.0 * 100.0 + w * 20.0) / 120.0
        assert black_scholes_call(adjusted, 15.0, 3.0, 0.4, 0.04) == pytest.approx(
            w, abs=1e-9
        )

    def test_dilution_lowers_value(self):
        plain = black_scholes_call(20.0, 15.0, 3.0, 0.4, 0.04)
        diluted = dilution_adjusted_call(
            20.0, 15.0, 3.0, 0.4, 0.04, n_shares=100.0, n_options=50.0
        )
        assert diluted < plain

    def test_worthless_option(self):
        assert (
            dilution_adjusted_call(
                0.0, 15.0, 3.0, 0.4, 0.04, n_shares=1.0, n_options=1.0
            )
            == 0.0
        )

    def test_vectorised(self):
        out = dilution_adjusted_call(
            np.array([10.0, 20.0]), 15.0, 3.0, 0.4, 0.04, n_shares=100.0, n_options=20.0
        )
        assert out.shape == (2,) and out[1] > out[0]

    def test_nan_input(self):
        assert math.isnan(
            dilution_adjusted_call(
                np.nan, 15.0, 3.0, 0.4, 0.04, n_shares=1.0, n_options=1.0
            )
        )


# ---------------------------------------------------------------------------
# Chapter 5: estimating the inputs, details of the Black-Scholes model,
# dividends, early exercise, implied volatility, parity and capped calls.
# ---------------------------------------------------------------------------


class TestInputs:
    @pytest.mark.book
    def test_continuous_riskfree_rate(self):
        # Box "Estimating the inputs to the Black-Scholes model", p. 152
        # (Russian ed.): ln(1.062) = 0.06015.
        assert continuous_rate(0.062) == pytest.approx(0.06015, abs=5e-6)

    @pytest.mark.book
    def test_annualised_volatility(self):
        # Illustration 5.2, p. 152 (Russian ed.): weekly 11.23 % x sqrt(52) = 81 %.
        assert annualize_volatility(0.1123, 52) == pytest.approx(0.81, abs=0.005)

    def test_kinds(self):
        rates = pd.Series([0.05, 0.10], index=["a", "b"])
        out = continuous_rate(rates)
        assert list(out.index) == ["a", "b"]
        assert_allclose(out.to_numpy(), np.log1p([0.05, 0.10]))
        vols = annualize_volatility(np.array([[0.01], [0.02]]), np.array([12, 52, 252]))
        assert vols.shape == (2, 3)
        assert type(continuous_rate(0.05)) is float

    def test_invalid(self):
        with pytest.raises(ValueError, match="rate"):
            continuous_rate(-1.0)
        with pytest.raises(ValueError, match="periods_per_year"):
            annualize_volatility(0.1, 0)
        with pytest.raises(ValueError, match="volatility"):
            annualize_volatility(-0.1, 12)
        with iv.config_context(invalid="nan"):
            assert math.isnan(continuous_rate(-2.0))
            assert np.isnan(annualize_volatility(np.array([0.1, -0.1]), 12)[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(annualize_volatility(0.1, -12))


class TestBlackScholesDetails:
    @pytest.mark.book
    def test_cisco(self):
        # Illustration 5.2, pp. 152-153 (Russian ed.): N(d1) 0.5085,
        # N(d2) 0.3412, value $1.87.
        res = black_scholes(13.62, 15.0, 103 / 365, 0.81, 0.0463)
        assert isinstance(res, BlackScholesResult)
        assert res.n_d1 == pytest.approx(0.5085, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.3412, abs=1e-4)  # 0.34127, book rounds down
        assert res.value == pytest.approx(1.87, abs=0.005)

    @pytest.mark.book
    def test_att_short_term_option(self):
        # Illustration 5.3, p. 155 (Russian ed.): dividend $0.15 in 23 days;
        # adjusted price $20.35; d1 0.2551, N(d1) 0.6007, d2 -0.0636,
        # N(d2) 0.4745, value $2.86.
        s = dividend_adjusted_underlying(20.50, [0.15], [23 / 365], 0.0463)
        assert s == pytest.approx(20.35, abs=0.005)
        res = black_scholes(20.35, 20.0, 0.2822, 0.60, 0.0463)
        # The printed d1 is 3e-4 above the exact 0.2548 (and d2 = d1 - 0.3187
        # inherits it); N(d1) 0.6007 follows from the printed d1 (exact
        # 0.6006). N(d2) agrees. With the exact d1 the value is 2.854, which
        # the book's rounded N(d1) turns into $2.86 (rel. difference 2e-3).
        assert res.d1 == pytest.approx(0.2551, abs=5e-4)
        assert res.n_d1 == pytest.approx(0.6007, abs=2e-4)
        assert res.d2 == pytest.approx(-0.0636, abs=5e-4)
        assert res.n_d2 == pytest.approx(0.4745, abs=5e-5)
        assert res.value == pytest.approx(2.86, rel=5e-3)

    @pytest.mark.book
    def test_att_long_term_option(self):
        # Illustration 5.4, pp. 155-156 (Russian ed.): dividend yield 2.51 %,
        # N(d1) 0.6877, N(d2) 0.3733, value $6.63.
        res = black_scholes(20.50, 20.0, 1.8333, 0.60, 0.0485, 0.0251)
        assert res.n_d1 == pytest.approx(0.6877, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.3733, abs=5e-5)
        assert res.value == pytest.approx(6.63, abs=0.005)

    @pytest.mark.book
    def test_avatek_inputs(self):
        # Illustration 5.6, p. 161 (Russian ed.): with the printed adjusted
        # price 0.3544: d1 0.0418, N(d1) 0.5167, d2 -1.8182, N(d2) 0.0345.
        # The book's d1 and N(d1) are 1e-4 above the unrounded 0.04170 and
        # 0.51663 (intermediate rounding).
        res = black_scholes(0.3544, 2.25, 4.0, 0.93, 0.049)
        assert res.d1 == pytest.approx(0.0418, abs=2e-4)
        assert res.n_d1 == pytest.approx(0.5167, abs=2e-4)
        assert res.d2 == pytest.approx(-1.8182, abs=2e-4)
        assert res.n_d2 == pytest.approx(0.0345, abs=5e-5)
        assert res.value == pytest.approx(0.12, abs=0.005)

    @pytest.mark.book
    def test_delta_of_the_delay_option(self):
        # Box "Arbitrage and option pricing models", p. 1079 (Russian ed.): to
        # replicate the option of illustration 28.1 one would buy 0.225 units
        # of the project, the book's N(d1).
        res = black_scholes(33.5216, 50.0, 5.0, 0.42, 0.05, 0.20)
        assert res.n_d1 == pytest.approx(0.225, abs=5e-4)
        assert res.delta == pytest.approx(math.exp(-1.0) * res.n_d1)

    @given(
        positive,
        positive,
        st.floats(0.05, 10.0),
        st.floats(0.05, 1.5),
        st.floats(-0.02, 0.15),
        st.floats(0.0, 0.1),
        st.sampled_from(["call", "put"]),
    )
    def test_replicating_portfolio(self, s, k, t, sigma, r, y, kind):
        res = black_scholes(s, k, t, sigma, r, y, kind=kind)
        assert res.delta * s - res.borrowing == pytest.approx(
            res.value, abs=1e-9 * max(s, k)
        )
        plain = black_scholes_call if kind == "call" else black_scholes_put
        assert res.value == pytest.approx(plain(s, k, t, sigma, r, y))

    def test_put_fields(self):
        res = black_scholes(100.0, 110.0, 1.0, 0.25, 0.05, kind="put")
        assert res.delta < 0 and res.borrowing < 0  # short stock, lend
        assert res.probability_of_exercise == pytest.approx(1.0 - res.n_d2)

    def test_expiry_and_zero_volatility(self):
        res = black_scholes(110.0, 100.0, 0.0, 0.3, 0.05)
        assert res.value == pytest.approx(10.0)
        assert res.delta == pytest.approx(1.0) and res.n_d2 == 1.0
        res = black_scholes(90.0, 100.0, 1.0, 0.0, 0.0)
        assert res.value == 0.0 and res.n_d1 == 0.0

    def test_series_and_broadcasting(self):
        spots = pd.Series([90.0, 110.0], index=["low", "high"])
        res = black_scholes(spots, 100.0, 1.0, 0.25, 0.04)
        assert list(res.d1.index) == ["low", "high"]
        assert list(res.value.index) == ["low", "high"]
        grid = black_scholes(
            100.0, np.array([90.0, 100.0]), np.array([[0.5], [1.0]]), 0.2, 0.03
        )
        assert grid.delta.shape == (2, 2)

    def test_invalid(self):
        with pytest.raises(ValueError, match="kind"):
            black_scholes(100.0, 100.0, 1.0, 0.2, 0.05, kind="straddle")
        with pytest.raises(ValueError, match="volatility"):
            black_scholes(100.0, 100.0, 1.0, -0.2, 0.05)
        with iv.config_context(invalid="nan"):
            res = black_scholes(np.array([100.0, -1.0]), 100.0, 1.0, 0.2, 0.05)
        assert np.isnan(res.value[1]) and np.isnan(res.d1[1]) and res.value[0] > 0


class TestGreeks:
    @pytest.mark.book
    def test_table_5_1_directions(self):
        # Table 5.1, p. 145 (Russian ed.): effect of an increase in each
        # determinant on the value of calls and puts.
        call = black_scholes_greeks(100.0, 100.0, 1.0, 0.3, 0.05, 0.02)
        put = black_scholes_greeks(100.0, 100.0, 1.0, 0.3, 0.05, 0.02, kind="put")
        assert call.delta > 0 and put.delta < 0  # value of the underlying
        assert call.vega > 0 and put.vega > 0  # variance
        assert call.dual_delta < 0 and put.dual_delta > 0  # strike price
        assert call.psi < 0 and put.psi > 0  # dividends
        assert -call.theta > 0 and -put.theta > 0  # time to expiration
        assert call.rho > 0 and put.rho < 0  # interest rates

    @given(
        st.floats(50.0, 150.0),
        st.floats(50.0, 150.0),
        st.floats(0.25, 3.0),
        st.floats(0.1, 0.8),
        st.floats(0.0, 0.1),
        st.floats(0.0, 0.06),
        st.sampled_from(["call", "put"]),
    )
    def test_match_finite_differences(self, s, k, t, sigma, r, y, kind):
        g = black_scholes_greeks(s, k, t, sigma, r, y, kind=kind)
        price = black_scholes_call if kind == "call" else black_scholes_put
        h = 1e-5

        def diff(i):
            up = [s, k, t, sigma, r, y]
            down = list(up)
            up[i] += h
            down[i] -= h
            return (price(*up) - price(*down)) / (2 * h)

        assert g.delta == pytest.approx(diff(0), abs=1e-5)
        assert g.dual_delta == pytest.approx(diff(1), abs=1e-5)
        assert -g.theta == pytest.approx(diff(2), abs=1e-4)
        assert g.vega == pytest.approx(diff(3), abs=1e-4)
        assert g.rho == pytest.approx(diff(4), abs=1e-4)
        assert g.psi == pytest.approx(diff(5), abs=1e-4)
        bump = 1e-3 * s
        second = (
            price(s + bump, k, t, sigma, r, y)
            - 2 * price(s, k, t, sigma, r, y)
            + price(s - bump, k, t, sigma, r, y)
        ) / bump**2
        assert g.gamma == pytest.approx(second, rel=1e-3, abs=1e-6)

    def test_series(self):
        vols = pd.Series([0.2, 0.4], index=[2025, 2026])
        g = black_scholes_greeks(100.0, 100.0, 1.0, vols, 0.05)
        assert list(g.vega.index) == [2025, 2026]

    def test_invalid(self):
        with pytest.raises(ValueError, match="maturity"):
            black_scholes_greeks(100.0, 100.0, 0.0, 0.2, 0.05)
        with iv.config_context(invalid="nan"):
            g = black_scholes_greeks(100.0, 100.0, 1.0, np.array([0.2, 0.0]), 0.05)
        assert np.isnan(g.gamma[1]) and g.gamma[0] > 0
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            black_scholes_greeks(100.0, 100.0, -1.0, 0.2, 0.05)


class TestImpliedVolatility:
    @pytest.mark.book
    def test_cisco(self):
        # Box "Implied volatility", p. 154 (Russian ed.): the $2 market price of
        # the Cisco call implies a standard deviation of 85.40 %.
        assert implied_volatility(2.0, 13.62, 15.0, 0.2822, 0.0463) == pytest.approx(
            0.8540, abs=5e-5
        )

    @given(
        st.floats(20.0, 200.0),
        st.floats(20.0, 200.0),
        st.floats(0.1, 5.0),
        st.floats(0.05, 1.2),
        st.floats(0.0, 0.1),
        st.floats(0.0, 0.05),
        st.sampled_from(["call", "put"]),
    )
    def test_round_trip(self, s, k, t, sigma, r, y, kind):
        price = (black_scholes_call if kind == "call" else black_scholes_put)(
            s, k, t, sigma, r, y
        )
        # Skip prices with almost no time value, where the volatility is not
        # identified to 1e-5 in floating point.
        if black_scholes_greeks(s, k, t, sigma, r, y).vega > 1e-3 * max(s, k):
            vol = implied_volatility(price, s, k, t, r, y, kind=kind)
            assert vol == pytest.approx(sigma, rel=1e-5)

    def test_series_keeps_index(self):
        prices = pd.Series([1.5, 2.0, 2.5], index=["a", "b", "c"])
        out = implied_volatility(prices, 13.62, 15.0, 0.2822, 0.0463)
        assert list(out.index) == ["a", "b", "c"]
        assert out.is_monotonic_increasing

    def test_broadcasting(self):
        out = implied_volatility(
            np.array([[5.0], [8.0]]), 100.0, np.array([100.0, 105.0]), 1.0, 0.03
        )
        assert out.shape == (2, 2)

    def test_price_outside_bounds(self):
        with pytest.raises(ValueError, match="option_price"):
            implied_volatility(20.0, 13.62, 15.0, 0.2822, 0.0463)  # above S
        with iv.config_context(invalid="nan"):
            out = implied_volatility(np.array([2.0, 0.0]), 13.62, 15.0, 0.2822, 0.0463)
        assert np.isnan(out[1]) and out[0] > 0
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(implied_volatility(2.0, 13.62, 15.0, 0.0, 0.0463))

    def test_unknown_kind(self):
        with pytest.raises(ValueError, match="kind"):
            implied_volatility(2.0, 13.62, 15.0, 0.2822, 0.0463, kind="digital")


class TestPutCallParity:
    @pytest.mark.book
    def test_cisco_and_att(self):
        # Illustration 5.7, p. 163 (Russian ed.): Cisco put $3.06, AT&T put $5.35.
        assert put_from_call(1.87, 13.62, 15.0, 0.2822, 0.0463) == pytest.approx(
            3.06, abs=0.005
        )
        assert put_from_call(6.63, 20.5, 20.0, 1.8333, 0.0485, 0.0251) == pytest.approx(
            5.35, abs=0.005
        )

    @given(
        positive,
        positive,
        st.floats(0.0, 10.0),
        st.floats(-0.02, 0.15),
        st.floats(0.0, 0.1),
    )
    def test_round_trip(self, s, k, t, r, y):
        put = 3.0
        call = call_from_put(put, s, k, t, r, y)
        assert put_from_call(call, s, k, t, r, y) == pytest.approx(
            put, abs=1e-9 * max(s, k)
        )

    def test_consistent_with_black_scholes(self):
        call = black_scholes_call(100.0, 95.0, 2.0, 0.3, 0.04, 0.01)
        put = black_scholes_put(100.0, 95.0, 2.0, 0.3, 0.04, 0.01)
        assert put_from_call(call, 100.0, 95.0, 2.0, 0.04, 0.01) == pytest.approx(put)

    def test_kinds_and_invalid(self):
        calls = pd.Series([1.0, 2.0], index=["x", "y"])
        assert list(put_from_call(calls, 10.0, 10.0, 1.0, 0.05).index) == ["x", "y"]
        assert call_from_put(np.array([1.0, 2.0]), 10.0, 10.0, 1.0, 0.05).shape == (2,)
        with pytest.raises(ValueError, match="maturity"):
            put_from_call(1.0, 10.0, 10.0, -1.0, 0.05)
        with iv.config_context(invalid="nan"):
            assert math.isnan(call_from_put(1.0, 10.0, 10.0, -1.0, 0.05))


class TestDividends:
    @pytest.mark.book
    def test_pseudo_american_adjusted_prices(self):
        # Illustration 5.5, p. 158 (Russian ed.): $40 less the PV of $0.80
        # dividends at 1, 4 and 7 months -> $39.20, $38.41, $37.63.
        times = [1 / 12, 4 / 12, 7 / 12]
        out = [
            dividend_adjusted_underlying(40.0, [0.8] * n, times[:n], 0.04)
            for n in (1, 2, 3)
        ]
        assert_allclose(out, [39.20, 38.41, 37.63], atol=0.005)
        # An ex-dividend date on the expiration date counts.
        assert dividend_adjusted_underlying(
            40.0, [0.8] * 3, times, 0.04, maturity=4 / 12
        ) == pytest.approx(out[1])

    def test_continuous_compounding(self):
        out = dividend_adjusted_underlying(
            10.0, [1.0], [0.5], 0.1, compounding="continuous"
        )
        assert out == pytest.approx(10.0 - math.exp(-0.05))

    def test_maturity_filters_dividends(self):
        assert (
            dividend_adjusted_underlying(10.0, [1.0], [2.0], 0.1, maturity=1.0) == 10.0
        )

    def test_kinds(self):
        spots = pd.Series([20.0, 30.0], index=["a", "b"])
        out = dividend_adjusted_underlying(spots, [0.5, 0.5], [0.25, 0.75], 0.05)
        assert list(out.index) == ["a", "b"]
        grid = dividend_adjusted_underlying(
            np.array([20.0, 30.0]), [0.5], [0.5], np.array([[0.02], [0.08]])
        )
        assert grid.shape == (2, 2)

    def test_invalid(self):
        with pytest.raises(ValueError, match="dividends"):
            dividend_adjusted_underlying(1.0, [2.0], [0.5], 0.05)
        with iv.config_context(invalid="nan"):
            assert math.isnan(dividend_adjusted_underlying(1.0, [2.0], [0.5], 0.05))
        with pytest.raises(ValueError, match="same length"):
            dividend_adjusted_underlying(10.0, [1.0, 2.0], [0.5], 0.05)
        with pytest.raises(ValueError, match="compounding"):
            dividend_adjusted_underlying(
                10.0, [1.0], [0.5], 0.05, compounding="monthly"
            )


class TestPseudoAmerican:
    @pytest.mark.book
    def test_illustration_5_5(self):
        # Illustration 5.5, pp. 157-158 (Russian ed.): $5.131, $5.073, $5.128,
        # $4.757 -> pseudo-American value $5.131 (exercise before the first
        # ex-dividend date). The book computes the later values from prices
        # rounded to the cent ($39.20, $38.41, $37.63); unrounded prices give
        # 5.0755, 5.1308 and 4.7579 (rel. differences up to 5.4e-4).
        res = pseudo_american_call(
            40.0,
            35.0,
            8 / 12,
            math.sqrt(0.05),
            0.04,
            dividends=[0.8, 0.8, 0.8],
            dividend_times=[1 / 12, 4 / 12, 7 / 12],
        )
        assert isinstance(res, PseudoAmericanResult)
        assert res.value == pytest.approx(5.131, abs=5e-4)
        assert res.exercise_time == pytest.approx(1 / 12)
        assert_allclose(
            res.candidates["value"], [5.131, 5.073, 5.128, 4.757], rtol=1e-3
        )
        assert_allclose(
            res.candidates["adjusted_underlying"],
            [40.0, 39.20, 38.41, 37.63],
            atol=0.005,
        )
        # With the book's rounded prices the printed values come out exactly.
        rounded = [
            black_scholes_call(sp, 35.0, m, math.sqrt(0.05), 0.04)
            for sp, m in ((39.20, 4 / 12), (38.41, 7 / 12), (37.63, 8 / 12))
        ]
        assert_allclose(rounded, [5.073, 5.128, 4.757], atol=5e-4)

    def test_no_dividends_is_european(self):
        res = pseudo_american_call(
            40.0, 35.0, 0.5, 0.25, 0.04, dividends=[], dividend_times=[]
        )
        assert res.value == pytest.approx(
            black_scholes_call(40.0, 35.0, 0.5, 0.25, 0.04)
        )
        assert len(res.candidates) == 1

    def test_never_below_european(self):
        kwargs = {"dividends": [1.0, 1.0], "dividend_times": [0.25, 0.75]}
        res = pseudo_american_call(50.0, 45.0, 1.0, 0.3, 0.05, **kwargs)
        assert res.value >= res.candidates["value"].iloc[-1]

    def test_scalar_only(self):
        with pytest.raises(ValueError, match="scalar"):
            pseudo_american_call(
                np.array([40.0, 41.0]),
                35.0,
                1.0,
                0.2,
                0.04,
                dividends=[1.0],
                dividend_times=[0.5],
            )

    def test_invalid(self):
        with pytest.raises(ValueError, match="volatility"):
            pseudo_american_call(
                40.0, 35.0, 1.0, -0.2, 0.04, dividends=[1.0], dividend_times=[0.5]
            )
        with iv.config_context(invalid="nan"):
            res = pseudo_american_call(
                40.0, 35.0, 1.0, -0.2, 0.04, dividends=[1.0], dividend_times=[0.5]
            )
        assert math.isnan(res.value)


class TestCappedCall:
    @pytest.mark.book
    def test_ambev_with_a_cap(self):
        # Ch. 29, footnote p. 1114 (Russian ed.): $218 million with a $1,000
        # million strike less $76 million with a $2,000 million strike: the
        # expansion option capped at $2 billion is worth $142 million.
        assert black_scholes_call(750.0, 1000.0, 5.0, 0.35, 0.05) == pytest.approx(
            218.0, abs=0.6
        )
        assert black_scholes_call(750.0, 2000.0, 5.0, 0.35, 0.05) == pytest.approx(
            76.0, abs=0.5
        )
        assert capped_call(750.0, 1000.0, 2000.0, 5.0, 0.35, 0.05) == pytest.approx(
            142.0, abs=0.5
        )

    @given(
        positive,
        positive,
        st.floats(1.0, 3.0),
        st.floats(0.1, 5.0),
        st.floats(0.05, 1.0),
    )
    def test_bounds(self, s, k, ratio, t, sigma):
        capped = capped_call(s, k, k * ratio, t, sigma, 0.04)
        assert -1e-12 <= capped <= black_scholes_call(s, k, t, sigma, 0.04) + 1e-12
        assert capped <= (k * ratio - k) + 1e-9

    def test_kinds_and_invalid(self):
        caps = pd.Series([120.0, 150.0], index=["low", "high"])
        out = capped_call(100.0, 100.0, caps, 1.0, 0.3, 0.05)
        assert list(out.index) == ["low", "high"] and out["high"] > out["low"]
        with pytest.raises(ValueError, match="cap"):
            capped_call(100.0, 100.0, 90.0, 1.0, 0.3, 0.05)
        with iv.config_context(invalid="nan"):
            out = capped_call(100.0, 100.0, np.array([120.0, 90.0]), 1.0, 0.3, 0.05)
        assert np.isnan(out[1]) and out[0] > 0


class TestReviewRegressions:
    def test_series_are_paired_by_label(self):
        s = pd.Series([90.0, 110.0], index=["a", "b"])
        k = pd.Series([120.0, 80.0], index=["b", "a"])
        call = black_scholes_call(s, k, 1.0, 0.25, 0.05)
        put = black_scholes_put(s, k, 1.0, 0.25, 0.05)
        assert call["a"] == pytest.approx(
            black_scholes_call(90.0, 80.0, 1.0, 0.25, 0.05)
        )
        assert put["a"] == pytest.approx(black_scholes_put(90.0, 80.0, 1.0, 0.25, 0.05))
        assert black_scholes(s, k, 1.0, 0.25, 0.05).value["b"] == pytest.approx(
            black_scholes_call(110.0, 120.0, 1.0, 0.25, 0.05)
        )
        prices = pd.Series([2.0, 25.0], index=["b", "a"])
        vols = implied_volatility(prices, s, k, 1.0, 0.05)
        assert black_scholes_call(90.0, 80.0, 1.0, vols["a"], 0.05) == pytest.approx(
            25.0
        )

    def test_different_labels_align_like_pandas(self):
        # Element-wise formulas follow pandas arithmetic: an outer join on the
        # labels, with nan where one input lacks a label.
        s = pd.Series([90.0, 110.0], index=["a", "b"])
        k = pd.Series([120.0, 80.0], index=["b", "c"])
        out = black_scholes_call(s, k, 1.0, 0.25, 0.05)
        assert list(out.index) == ["a", "b", "c"]
        assert math.isnan(out["a"]) and math.isnan(out["c"])
        assert out["b"] == pytest.approx(
            black_scholes_call(110.0, 120.0, 1.0, 0.25, 0.05)
        )

    def test_degenerate_values(self):
        assert black_scholes_call(0.0, 0.0, 1.0, 0.3, 0.05) == 0.0
        assert black_scholes_put(0.0, 10.0, 1.0, 0.3, 0.05) == pytest.approx(
            10.0 * math.exp(-0.05)
        )
        assert black_scholes_put(40.0, 1.0, 1.0, 0.2, 0.05) >= 0.0
        assert capped_call(100.0, 100.0, np.inf, 1.0, 0.3, 0.05) == pytest.approx(
            black_scholes_call(100.0, 100.0, 1.0, 0.3, 0.05)
        )
        assert black_scholes_greeks(0.0, 100.0, 1.0, 0.3, 0.05).gamma == 0.0

    def test_dilution_domain(self):
        with iv.config_context(invalid="nan"):
            out = dilution_adjusted_call(
                20.0, 15.0, 3.0, -0.4, 0.04, n_shares=100.0, n_options=20.0
            )
        assert math.isnan(out)
        with pytest.raises(ValueError, match="n_shares"):
            dilution_adjusted_call(
                20.0, 15.0, 3.0, 0.4, 0.04, n_shares=0.0, n_options=0.0
            )

    def test_dividend_labels_and_timing(self):
        rates = pd.Series([0.03, 0.05], index=["x", "y"])
        out = dividend_adjusted_underlying(100.0, [1.0], [2.0], rates, maturity=1.0)
        assert isinstance(out, pd.Series) and list(out.index) == ["x", "y"]
        with pytest.raises(ValueError, match="positive"):
            dividend_adjusted_underlying(100.0, [1.0], [0.0], 0.05)
        with pytest.raises(ValueError, match="finite"):
            dividend_adjusted_underlying(100.0, [1.0], [np.nan], 0.05)
        # A dividend on the expiration date is out of the price at maturity.
        res = pseudo_american_call(
            40.0, 35.0, 0.5, 0.25, 0.04, dividends=[0.8], dividend_times=[0.5]
        )
        assert res.candidates["adjusted_underlying"].iloc[-1] == pytest.approx(
            40.0 - 0.8 / 1.04**0.5
        )


def test_put_reports_one_invalid_input_once():
    import warnings

    with (
        iv.config_context(invalid="warn"),
        warnings.catch_warnings(record=True) as seen,
    ):
        warnings.simplefilter("always")
        out = black_scholes_put(1.0, 1.0, 2.0, -0.3, 0.035)
    assert math.isnan(out)
    assert len(seen) == 1
