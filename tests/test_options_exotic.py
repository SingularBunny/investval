from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from scipy import integrate, special, stats
from scipy.stats import multivariate_normal

import investval as iv
from investval.exceptions import ConvergenceError, InvalidInputWarning
from investval.options import (
    barrier_option,
    black_scholes_call,
    black_scholes_put,
    compound_option,
    exchange_option,
    jump_diffusion_option,
)
from investval.options._exotic import _bivariate_normal_cdf

prices = st.floats(20.0, 200.0)
vols = st.floats(0.05, 0.8)
rates = st.floats(-0.01, 0.12)
yields = st.floats(0.0, 0.08)


def _ncdf(x):
    return float(special.ndtr(x))


def _bvn_by_quadrature(a, b, rho):
    """Reference value: integral of phi(x) N((b - rho x)/sqrt(1 - rho^2))."""
    s = math.sqrt(1.0 - rho * rho)

    def integrand(x):
        return (
            math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi) * _ncdf((b - rho * x) / s)
        )

    # Split the range where the integrand steps (x = b / rho) for accuracy.
    step = b / rho
    candidates = (-40.0, a, step - 20 * s, step - s, step, step + s, step + 20 * s)
    edges = sorted({e for e in candidates if -40.0 <= e <= a})
    return sum(
        integrate.quad(integrand, lo, hi, epsabs=1e-15, epsrel=1e-13, limit=500)[0]
        for lo, hi in itertools.pairwise(edges)
    )


class TestBivariateNormal:
    def test_matches_scipy_on_a_grid(self):
        grid = np.linspace(-4.0, 4.0, 9)
        for rho in (-0.95, -0.6, -0.2, 0.25, 0.5, 0.8, 0.97):
            dist = multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
            for a in grid:
                for b in grid:
                    expected = dist.cdf([a, b])
                    assert _bivariate_normal_cdf(a, b, rho) == pytest.approx(
                        expected, abs=1e-6
                    )

    @pytest.mark.parametrize("rho", [-0.99999, -0.999, -0.93, 0.93, 0.999, 0.99999])
    def test_matches_quadrature_near_perfect_correlation(self, rho):
        for a in (-2.5, -0.3, 0.0, 1.2, 3.0):
            for b in (-2.0, 0.0, 0.5, 2.5):
                assert _bivariate_normal_cdf(a, b, rho) == pytest.approx(
                    _bvn_by_quadrature(a, b, rho), abs=1e-12
                )

    def test_limits(self):
        a, b = 0.3, -0.8
        assert _bivariate_normal_cdf(a, b, 0.0) == pytest.approx(
            _ncdf(a) * _ncdf(b), abs=1e-15
        )
        assert _bivariate_normal_cdf(a, b, 1.0) == pytest.approx(_ncdf(b), abs=1e-15)
        assert _bivariate_normal_cdf(a, b, -1.0) == pytest.approx(
            max(0.0, _ncdf(a) + _ncdf(b) - 1.0), abs=1e-15
        )
        assert _bivariate_normal_cdf(math.inf, b, 0.4) == pytest.approx(_ncdf(b))
        assert _bivariate_normal_cdf(-math.inf, b, 0.4) == 0.0
        assert math.isnan(_bivariate_normal_cdf(math.nan, b, 0.4))

    def test_broadcasting(self):
        out = _bivariate_normal_cdf(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]), 0.5)
        assert out.shape == (2, 2)
        assert out[0, 0] == pytest.approx(1.0 / 3.0)  # 1/4 + arcsin(1/2)/(2 pi)

    @given(st.floats(-5, 5), st.floats(-5, 5), st.floats(-1.0, 1.0))
    def test_symmetry_and_complement(self, a, b, rho):
        m = _bivariate_normal_cdf(a, b, rho)
        assert m == pytest.approx(_bivariate_normal_cdf(b, a, rho), abs=1e-14)
        assert m + _bivariate_normal_cdf(a, -b, -rho) == pytest.approx(
            _ncdf(a), abs=1e-14
        )


def _compound_by_integration(s, k1, t1, k2, t2, sigma, r, y, phi_outer, phi_inner):
    """Discounted expected payoff at T1 under the lognormal density."""
    tau = t2 - t1
    inner = black_scholes_call if phi_inner > 0 else black_scholes_put
    mean = math.log(s) + (r - y - 0.5 * sigma**2) * t1
    sd = sigma * math.sqrt(t1)

    def integrand(z):
        s1 = math.exp(mean + sd * z)
        payoff = max(phi_outer * (inner(s1, k2, tau, sigma, r, y) - k1), 0.0)
        return payoff * math.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi)

    value = integrate.quad(integrand, -12.0, 12.0, epsabs=1e-12, limit=400)[0]
    return math.exp(-r * t1) * value


def _compound_by_lattice(s, k1, t1, k2, t2, sigma, r, y, phi_outer, phi_inner, n):
    """Cox-Ross-Rubinstein lattice to T1, inner option valued in closed form."""
    dt = t1 / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - y) * dt) - d) / (u - d)
    j = np.arange(n + 1)
    s1 = s * u**j * d ** (n - j)
    inner = black_scholes_call if phi_inner > 0 else black_scholes_put
    payoff = np.maximum(phi_outer * (inner(s1, k2, t2 - t1, sigma, r, y) - k1), 0.0)
    weights = stats.binom.pmf(j, n, p)
    return math.exp(-r * t1) * float(np.sum(weights * payoff))


KINDS = [("call", "call"), ("put", "call"), ("call", "put"), ("put", "put")]


class TestCompoundOption:
    @settings(deadline=None, max_examples=60)
    @given(prices, st.floats(0.5, 30.0), prices, vols, rates, yields)
    def test_parity_for_options_on_calls(self, s, k1, k2, sigma, r, y):
        t1, t2 = 0.5, 1.5
        coc = compound_option(s, k1, t1, k2, t2, sigma, r, y)
        poc = compound_option(s, k1, t1, k2, t2, sigma, r, y, kind="put")
        parity = black_scholes_call(s, k2, t2, sigma, r, y) - k1 * math.exp(-r * t1)
        assert coc - poc == pytest.approx(parity, abs=1e-9 * max(s, k2))

    @settings(deadline=None, max_examples=60)
    @given(prices, st.floats(0.5, 30.0), prices, vols, rates, yields)
    def test_parity_for_options_on_puts(self, s, k1, k2, sigma, r, y):
        t1, t2 = 0.75, 2.0
        cop = compound_option(s, k1, t1, k2, t2, sigma, r, y, inner_kind="put")
        pop = compound_option(
            s, k1, t1, k2, t2, sigma, r, y, kind="put", inner_kind="put"
        )
        parity = black_scholes_put(s, k2, t2, sigma, r, y) - k1 * math.exp(-r * t1)
        assert cop - pop == pytest.approx(parity, abs=1e-9 * max(s, k2))

    def test_zero_strike_gives_the_inner_option(self):
        args = (110.0, 0.0, 0.5, 100.0, 2.0, 0.3, 0.04, 0.01)
        assert compound_option(*args) == pytest.approx(
            black_scholes_call(110.0, 100.0, 2.0, 0.3, 0.04, 0.01), abs=1e-12
        )
        assert compound_option(*args, inner_kind="put") == pytest.approx(
            black_scholes_put(110.0, 100.0, 2.0, 0.3, 0.04, 0.01), abs=1e-12
        )
        assert compound_option(*args, kind="put") == 0.0

    def test_inner_option_expiring_with_the_compound_option(self):
        # With T2 = T1 the payoffs collapse to plain options (rho = 1 in M).
        s, k1, k2, t, sigma, r = 100.0, 8.0, 95.0, 1.0, 0.3, 0.05
        bs_c = black_scholes_call
        bs_p = black_scholes_put
        args = (s, k1, t, k2, t, sigma, r)
        assert compound_option(*args) == pytest.approx(
            bs_c(s, k1 + k2, t, sigma, r), abs=1e-10
        )
        assert compound_option(*args, kind="put") == pytest.approx(
            bs_p(s, k1 + k2, t, sigma, r) - bs_p(s, k2, t, sigma, r), abs=1e-10
        )
        assert compound_option(*args, inner_kind="put") == pytest.approx(
            bs_p(s, k2 - k1, t, sigma, r), abs=1e-10
        )
        assert compound_option(*args, kind="put", inner_kind="put") == pytest.approx(
            bs_c(s, k2 - k1, t, sigma, r) - bs_c(s, k2, t, sigma, r), abs=1e-10
        )

    @pytest.mark.parametrize(("kind", "inner_kind"), KINDS)
    def test_matches_numerical_integration(self, kind, inner_kind):
        args = (95.0, 6.0, 0.6, 100.0, 1.4, 0.35, 0.045, 0.02)
        phi_o = 1.0 if kind == "call" else -1.0
        phi_i = 1.0 if inner_kind == "call" else -1.0
        expected = _compound_by_integration(*args, phi_o, phi_i)
        value = compound_option(*args, kind=kind, inner_kind=inner_kind)
        assert value == pytest.approx(expected, rel=1e-7)

    @pytest.mark.parametrize(("kind", "inner_kind"), KINDS)
    def test_matches_binomial_lattice(self, kind, inner_kind):
        args = (100.0, 4.0, 0.5, 105.0, 1.0, 0.25, 0.05, 0.0)
        phi_o = 1.0 if kind == "call" else -1.0
        phi_i = 1.0 if inner_kind == "call" else -1.0
        lattice = _compound_by_lattice(*args, phi_o, phi_i, n=4000)
        value = compound_option(*args, kind=kind, inner_kind=inner_kind)
        assert value == pytest.approx(lattice, rel=1e-3)

    def test_strike_above_largest_put_value(self):
        # A put on the asset is worth at most K2 e^{-r tau}; paying more for it
        # is never worthwhile, while the right to sell it for more always is.
        args = (100.0, 120.0, 0.5, 100.0, 1.0, 0.3, 0.05)
        assert compound_option(*args, inner_kind="put") == 0.0
        assert compound_option(*args, kind="put", inner_kind="put") == pytest.approx(
            120.0 * math.exp(-0.05 * 0.5)
            - black_scholes_put(100.0, 100.0, 1.0, 0.3, 0.05)
        )

    def test_zero_volatility_and_expiry(self):
        # Deterministic asset path: value the inner option on the forward.
        forward = 100.0 * math.exp(0.05 * 0.5)
        inner = black_scholes_call(forward, 100.0, 0.5, 0.0, 0.05)
        expected = math.exp(-0.05 * 0.5) * max(inner - 2.0, 0.0)
        assert compound_option(100.0, 2.0, 0.5, 100.0, 1.0, 0.0, 0.05) == pytest.approx(
            expected
        )
        # At its expiry the compound call is worth its intrinsic value.
        inner_now = black_scholes_call(100.0, 100.0, 1.0, 0.3, 0.05)
        assert compound_option(100.0, 2.0, 0.0, 100.0, 1.0, 0.3, 0.05) == pytest.approx(
            inner_now - 2.0
        )

    def test_series_keeps_index(self):
        spots = pd.Series([90.0, 100.0, 110.0], index=["low", "mid", "high"])
        out = compound_option(spots, 5.0, 0.5, 100.0, 1.0, 0.25, 0.05)
        assert isinstance(out, pd.Series)
        assert list(out.index) == ["low", "mid", "high"]
        assert out["low"] < out["mid"] < out["high"]

    def test_broadcasting(self):
        out = compound_option(
            np.array([[90.0], [110.0]]),
            np.array([2.0, 5.0, 8.0]),
            0.5,
            100.0,
            1.0,
            0.25,
            0.05,
        )
        assert out.shape == (2, 3)
        assert np.all(np.diff(out, axis=1) < 0.0)  # dearer strike, lower value
        assert np.all(out[1] > out[0])

    def test_scalar_returns_python_float(self):
        assert type(compound_option(100.0, 5.0, 0.5, 100.0, 1.0, 0.25, 0.05)) is float

    def test_invalid_kind(self):
        with pytest.raises(ValueError, match="kind"):
            compound_option(100.0, 5.0, 0.5, 100.0, 1.0, 0.25, 0.05, kind="straddle")
        with pytest.raises(ValueError, match="inner_kind"):
            compound_option(100.0, 5.0, 0.5, 100.0, 1.0, 0.25, 0.05, inner_kind="x")

    @pytest.mark.parametrize(
        ("position", "value", "message"),
        [
            (5, -0.2, "volatility"),
            (4, 0.25, "inner_maturity"),
            (1, -1.0, "strike"),
            (3, -1.0, "inner_strike"),
        ],
    )
    def test_domain_checks(self, position, value, message):
        args = [100.0, 5.0, 0.5, 100.0, 1.0, 0.25, 0.05]
        args[position] = value
        with pytest.raises(ValueError, match=message):
            compound_option(*args)
        with iv.config_context(invalid="nan"):
            assert math.isnan(compound_option(*args))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(compound_option(*args))

    def test_nan_policy_keeps_valid_elements(self):
        with iv.config_context(invalid="nan"):
            out = compound_option(
                100.0, 5.0, 0.5, 100.0, 1.0, np.array([0.25, -0.1]), 0.05
            )
        assert out[0] == pytest.approx(
            compound_option(100.0, 5.0, 0.5, 100.0, 1.0, 0.25, 0.05)
        )
        assert math.isnan(out[1])


class TestExchangeOption:
    def test_riskless_strike_asset_gives_black_scholes(self):
        # Asset B with no volatility and a yield equal to the risk-free rate
        # stays at its current value: the option is a call struck at S_B.
        value = exchange_option(100.0, 95.0, 2.0, 0.3, 0.0, 0.7, 0.02, 0.05)
        assert value == pytest.approx(
            black_scholes_call(100.0, 95.0, 2.0, 0.3, 0.05, 0.02), abs=1e-12
        )

    @given(
        prices,
        prices,
        st.floats(0.1, 5.0),
        vols,
        vols,
        st.floats(-1, 1),
        yields,
        yields,
    )
    def test_parity(self, sa, sb, t, va, vb, rho, ya, yb):
        a_for_b = exchange_option(sa, sb, t, va, vb, rho, ya, yb)
        b_for_a = exchange_option(sb, sa, t, vb, va, rho, yb, ya)
        parity = sa * math.exp(-ya * t) - sb * math.exp(-yb * t)
        assert a_for_b - b_for_a == pytest.approx(parity, abs=1e-9 * max(sa, sb))

    def test_homogeneous_of_degree_one(self):
        base = exchange_option(100.0, 90.0, 1.5, 0.3, 0.2, 0.3)
        assert exchange_option(250.0, 225.0, 1.5, 0.3, 0.2, 0.3) == pytest.approx(
            2.5 * base
        )

    def test_perfectly_correlated_assets_with_equal_risk(self):
        # sigma of ln(S_A/S_B) is zero: the value is the forward difference.
        value = exchange_option(100.0, 90.0, 2.0, 0.3, 0.3, 1.0, 0.01, 0.03)
        assert value == pytest.approx(100.0 * math.exp(-0.02) - 90.0 * math.exp(-0.06))

    def test_diversification_raises_value(self):
        values = exchange_option(
            100.0, 100.0, 1.0, 0.3, 0.3, np.array([0.9, 0.0, -0.9])
        )
        assert np.all(np.diff(values) > 0.0)

    def test_series_keeps_index(self):
        costs = pd.Series([80.0, 100.0, 120.0], index=[2025, 2026, 2027])
        out = exchange_option(100.0, costs, 1.0, 0.3, 0.2, 0.5)
        assert isinstance(out, pd.Series)
        assert list(out.index) == [2025, 2026, 2027]
        assert out.is_monotonic_decreasing

    def test_broadcasting(self):
        out = exchange_option(
            np.array([[90.0], [110.0]]),
            100.0,
            1.0,
            0.3,
            0.2,
            np.array([-0.5, 0.0, 0.5]),
        )
        assert out.shape == (2, 3)

    def test_invalid_correlation(self):
        with pytest.raises(ValueError, match="correlation"):
            exchange_option(100.0, 100.0, 1.0, 0.3, 0.2, 1.5)
        with iv.config_context(invalid="nan"):
            out = exchange_option(100.0, 100.0, 1.0, 0.3, 0.2, np.array([0.5, -1.2]))
        assert np.isfinite(out[0]) and math.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(exchange_option(100.0, 100.0, 1.0, 0.3, 0.2, 1.5))

    def test_negative_strike_volatility(self):
        with pytest.raises(ValueError, match="strike_volatility"):
            exchange_option(100.0, 100.0, 1.0, 0.3, -0.2, 0.5)
        with iv.config_context(invalid="nan"):
            assert math.isnan(exchange_option(100.0, 100.0, 1.0, 0.3, -0.2, 0.5))


# Haug (2007, ch. 4), table of standard barrier option values (the 25 %
# volatility column): S = 100, T = 0.5, r = 8 %, b = 4 % (y = 4 %),
# rebate 3, volatility 25 %; (barrier type, kind, strike, barrier, value).
HAUG_TABLE_4_13 = [
    ("down-and-out", "call", 90.0, 95.0, 9.0246),
    ("down-and-out", "call", 100.0, 95.0, 6.7924),
    ("down-and-out", "call", 110.0, 95.0, 4.8759),
    ("down-and-out", "call", 90.0, 100.0, 3.0000),
    ("down-and-out", "call", 100.0, 100.0, 3.0000),
    ("down-and-out", "call", 110.0, 100.0, 3.0000),
    ("down-and-in", "call", 90.0, 95.0, 7.7627),
    ("down-and-in", "call", 100.0, 95.0, 4.0109),
    ("down-and-in", "call", 110.0, 95.0, 2.0576),
    ("down-and-in", "call", 90.0, 100.0, 13.8333),
    ("down-and-in", "call", 100.0, 100.0, 7.8494),
    ("down-and-in", "call", 110.0, 100.0, 3.9795),
    ("up-and-in", "call", 90.0, 105.0, 14.1112),
    ("up-and-in", "call", 100.0, 105.0, 8.4482),
    ("up-and-in", "call", 110.0, 105.0, 4.5910),
    ("up-and-out", "call", 90.0, 105.0, 2.6789),
    ("up-and-out", "call", 100.0, 105.0, 2.3580),
    ("up-and-out", "call", 110.0, 105.0, 2.3453),
    ("down-and-in", "put", 90.0, 95.0, 2.9586),
    ("down-and-in", "put", 100.0, 95.0, 6.5677),
    ("down-and-in", "put", 110.0, 95.0, 11.9752),
    ("down-and-in", "put", 90.0, 100.0, 2.2845),
    ("down-and-in", "put", 100.0, 100.0, 5.9085),
    ("down-and-in", "put", 110.0, 100.0, 11.6465),
    ("up-and-in", "put", 90.0, 105.0, 1.4653),
    ("up-and-in", "put", 100.0, 105.0, 3.3721),
    ("up-and-in", "put", 110.0, 105.0, 7.0846),
    ("down-and-out", "put", 90.0, 95.0, 2.2798),
    ("down-and-out", "put", 100.0, 95.0, 2.2947),
    ("down-and-out", "put", 110.0, 95.0, 2.6252),
    ("down-and-out", "put", 90.0, 100.0, 3.0000),
    ("down-and-out", "put", 100.0, 100.0, 3.0000),
    ("down-and-out", "put", 110.0, 100.0, 3.0000),
    ("up-and-out", "put", 90.0, 105.0, 3.7760),
    ("up-and-out", "put", 100.0, 105.0, 5.4932),
    ("up-and-out", "put", 110.0, 105.0, 7.5187),
]

BARRIER_PAIRS = [
    ("down", "call"),
    ("down", "put"),
    ("up", "call"),
    ("up", "put"),
]


class TestBarrierOption:
    @pytest.mark.parametrize(
        ("barrier_type", "kind", "strike", "barrier", "expected"), HAUG_TABLE_4_13
    )
    def test_haug_reference_values(self, barrier_type, kind, strike, barrier, expected):
        value = barrier_option(
            100.0,
            strike,
            barrier,
            0.5,
            0.25,
            0.08,
            0.04,
            kind=kind,
            barrier_type=barrier_type,
            rebate=3.0,
        )
        assert value == pytest.approx(expected, abs=5e-5)

    @settings(deadline=None)
    @given(
        st.sampled_from(BARRIER_PAIRS),
        st.floats(60.0, 140.0),
        st.floats(0.6, 1.4),
        st.floats(0.05, 3.0),
        vols,
        rates,
        yields,
    )
    def test_in_out_parity(self, pair, strike, barrier_ratio, t, sigma, r, y):
        direction, kind = pair
        s = 100.0
        barrier = s * (
            min(barrier_ratio, 0.99)
            if direction == "down"
            else max(barrier_ratio, 1.01)
        )
        args = (s, strike, barrier, t, sigma, r, y)
        knock_in = barrier_option(*args, kind=kind, barrier_type=f"{direction}-and-in")
        knock_out = barrier_option(
            *args, kind=kind, barrier_type=f"{direction}-and-out"
        )
        plain = (black_scholes_call if kind == "call" else black_scholes_put)(
            s, strike, t, sigma, r, y
        )
        assert knock_in + knock_out == pytest.approx(plain, abs=1e-9 * s)
        assert knock_in >= -1e-12 and knock_out >= -1e-12

    def test_distant_barrier_gives_the_plain_option(self):
        args = (100.0, 105.0)
        call = black_scholes_call(100.0, 105.0, 1.0, 0.3, 0.05, 0.01)
        put = black_scholes_put(100.0, 105.0, 1.0, 0.3, 0.05, 0.01)
        assert barrier_option(*args, 1e-6, 1.0, 0.3, 0.05, 0.01) == pytest.approx(call)
        assert barrier_option(
            *args, 1e6, 1.0, 0.3, 0.05, 0.01, kind="put", barrier_type="up-and-out"
        ) == pytest.approx(put)
        assert barrier_option(
            *args, 1e-6, 1.0, 0.3, 0.05, 0.01, barrier_type="down-and-in"
        ) == pytest.approx(0.0, abs=1e-12)

    def test_breached_barrier(self):
        plain = black_scholes_call(90.0, 100.0, 1.0, 0.3, 0.05)
        out = barrier_option(90.0, 100.0, 95.0, 1.0, 0.3, 0.05, rebate=2.0)
        knock_in = barrier_option(
            90.0, 100.0, 95.0, 1.0, 0.3, 0.05, barrier_type="down-and-in", rebate=2.0
        )
        assert out == 2.0  # knocked out today: the rebate is paid now
        assert knock_in == pytest.approx(plain)
        up_out = barrier_option(
            120.0, 100.0, 110.0, 1.0, 0.3, 0.05, kind="put", barrier_type="up-and-out"
        )
        assert up_out == 0.0

    def test_strike_at_the_barrier_is_continuous(self):
        for barrier_type in ("down-and-out", "down-and-in", "up-and-out", "up-and-in"):
            barrier = 95.0 if barrier_type.startswith("down") else 105.0
            for kind in ("call", "put"):
                values = barrier_option(
                    100.0,
                    barrier + np.array([-1e-7, 1e-7]),
                    barrier,
                    1.0,
                    0.3,
                    0.05,
                    0.02,
                    kind=kind,
                    barrier_type=barrier_type,
                    rebate=1.0,
                )
                assert values[0] == pytest.approx(values[1], abs=1e-6)

    def test_monte_carlo_down_and_out_call(self):
        # Exact simulation of a continuously monitored barrier: lognormal
        # steps plus the Brownian-bridge probability of crossing in between.
        s, k, h, t, sigma, r, y = 100.0, 100.0, 95.0, 0.5, 0.25, 0.08, 0.04
        rng = np.random.default_rng(20261224)
        n_paths, n_steps = 200_000, 50
        dt = t / n_steps
        drift = (r - y - 0.5 * sigma**2) * dt
        log_h = math.log(h)
        x = np.full(n_paths, math.log(s))
        alive = np.ones(n_paths, dtype=bool)
        for _ in range(n_steps):
            x_next = x + drift + sigma * math.sqrt(dt) * rng.standard_normal(n_paths)
            crossed = np.exp(-2.0 * (x - log_h) * (x_next - log_h) / (sigma**2 * dt))
            alive &= (x_next > log_h) & (rng.random(n_paths) > crossed)
            x = x_next
        payoff = np.where(alive, np.maximum(np.exp(x) - k, 0.0), 0.0) * math.exp(-r * t)
        estimate, se = payoff.mean(), payoff.std() / math.sqrt(n_paths)
        value = barrier_option(s, k, h, t, sigma, r, y)
        assert abs(value - estimate) < 4.0 * se

    def test_zero_volatility_follows_the_forward_path(self):
        # Falling forward path (y > r) crosses the barrier at
        # tau = ln(H/S)/(r - y): a knock-out pays the rebate then.
        tau = math.log(95.0 / 100.0) / (0.02 - 0.10)
        out = barrier_option(100.0, 90.0, 95.0, 1.0, 0.0, 0.02, 0.10, rebate=4.0)
        assert out == pytest.approx(4.0 * math.exp(-0.02 * tau))
        knock_in = barrier_option(
            100.0, 90.0, 95.0, 1.0, 0.0, 0.02, 0.10, barrier_type="down-and-in"
        )
        end = 100.0 * math.exp(-0.08)
        assert knock_in == pytest.approx(math.exp(-0.02) * max(end - 90.0, 0.0))
        # Never reached: the knock-in pays the rebate at maturity.
        never = barrier_option(
            100.0,
            90.0,
            80.0,
            1.0,
            0.0,
            0.02,
            0.10,
            barrier_type="down-and-in",
            rebate=4.0,
        )
        assert never == pytest.approx(4.0 * math.exp(-0.02))

    def test_expiry(self):
        assert barrier_option(100.0, 90.0, 95.0, 0.0, 0.3, 0.05) == pytest.approx(10.0)
        assert barrier_option(
            100.0, 90.0, 95.0, 0.0, 0.3, 0.05, barrier_type="down-and-in", rebate=1.5
        ) == pytest.approx(1.5)

    def test_series_keeps_index(self):
        barriers = pd.Series([80.0, 90.0, 95.0], index=["far", "near", "close"])
        out = barrier_option(100.0, 100.0, barriers, 1.0, 0.3, 0.05)
        assert isinstance(out, pd.Series)
        assert list(out.index) == ["far", "near", "close"]
        assert out.is_monotonic_decreasing

    def test_broadcasting(self):
        out = barrier_option(
            100.0,
            np.array([[90.0], [110.0]]),
            np.array([80.0, 90.0, 95.0]),
            1.0,
            0.3,
            0.05,
        )
        assert out.shape == (2, 3)
        assert np.all(np.diff(out, axis=1) < 0.0)

    def test_invalid_options(self):
        with pytest.raises(ValueError, match="barrier_type"):
            barrier_option(100.0, 100.0, 95.0, 1.0, 0.3, 0.05, barrier_type="double")
        with pytest.raises(ValueError, match="kind"):
            barrier_option(100.0, 100.0, 95.0, 1.0, 0.3, 0.05, kind="digital")

    @pytest.mark.parametrize(
        ("keyword", "value", "message"),
        [("barrier", 0.0, "barrier"), ("rebate", -1.0, "rebate")],
    )
    def test_domain_checks(self, keyword, value, message):
        kwargs = {"barrier": 95.0, "rebate": 0.0}
        kwargs[keyword] = value
        barrier = kwargs.pop("barrier")
        with pytest.raises(ValueError, match=message):
            barrier_option(100.0, 100.0, barrier, 1.0, 0.3, 0.05, **kwargs)
        with iv.config_context(invalid="nan"):
            assert math.isnan(
                barrier_option(100.0, 100.0, barrier, 1.0, 0.3, 0.05, **kwargs)
            )
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            barrier_option(100.0, 100.0, barrier, 1.0, 0.3, 0.05, **kwargs)

    def test_rebate_with_strongly_negative_rates(self):
        # mu**2 + 2 r / sigma**2 < 0: the closed form for a rebate paid at the
        # barrier does not exist.
        with pytest.raises(ValueError, match="rebate"):
            barrier_option(100.0, 100.0, 90.0, 1.0, 0.1, -0.05, -0.03, rebate=1.0)
        no_rebate = barrier_option(100.0, 100.0, 90.0, 1.0, 0.1, -0.05, -0.03)
        assert math.isfinite(no_rebate)


def _jump_monte_carlo(s, k, t, sigma, r, y, lam, jump, delta, n_paths, seed):
    rng = np.random.default_rng(seed)
    n_jumps = rng.poisson(lam * t, n_paths)
    jump_mean = math.log1p(jump) - 0.5 * delta**2
    jumps = n_jumps * jump_mean + np.sqrt(n_jumps) * delta * rng.standard_normal(
        n_paths
    )
    log_end = (
        math.log(s)
        + (r - y - lam * jump - 0.5 * sigma**2) * t
        + sigma * math.sqrt(t) * rng.standard_normal(n_paths)
        + jumps
    )
    payoff = np.maximum(np.exp(log_end) - k, 0.0) * math.exp(-r * t)
    return payoff.mean(), payoff.std() / math.sqrt(n_paths)


class TestJumpDiffusion:
    def test_no_jumps_gives_black_scholes(self):
        args = (100.0, 110.0, 1.5, 0.25, 0.04, 0.01)
        call = black_scholes_call(*args)
        put = black_scholes_put(*args)
        assert jump_diffusion_option(*args, jump_intensity=0.0, mean_jump=-0.2) == (
            pytest.approx(call, abs=1e-12)
        )
        assert jump_diffusion_option(
            *args, jump_intensity=0.0, mean_jump=0.3, kind="put"
        ) == pytest.approx(put, abs=1e-12)
        # Jumps of size zero change nothing either.
        assert jump_diffusion_option(*args, jump_intensity=2.0, mean_jump=0.0) == (
            pytest.approx(call, abs=1e-12)
        )

    @settings(deadline=None)
    @given(
        prices,
        prices,
        st.floats(0.1, 4.0),
        vols,
        rates,
        yields,
        st.floats(0.0, 3.0),
        st.floats(-0.5, 0.5),
        st.floats(0.0, 0.5),
    )
    def test_put_call_parity(self, s, k, t, sigma, r, y, lam, jump, delta):
        kwargs = {"jump_intensity": lam, "mean_jump": jump, "jump_volatility": delta}
        call = jump_diffusion_option(s, k, t, sigma, r, y, **kwargs)
        put = jump_diffusion_option(s, k, t, sigma, r, y, kind="put", **kwargs)
        parity = s * math.exp(-y * t) - k * math.exp(-r * t)
        assert call - put == pytest.approx(parity, abs=1e-9 * max(s, k))

    def test_value_increases_with_jump_volatility(self):
        values = jump_diffusion_option(
            100.0,
            100.0,
            1.0,
            0.2,
            0.05,
            jump_intensity=0.5,
            mean_jump=-0.1,
            jump_volatility=np.array([0.0, 0.1, 0.2, 0.4]),
        )
        assert np.all(np.diff(values) > 0.0)

    @pytest.mark.parametrize(("jump", "delta"), [(-0.1, 0.2), (0.15, 0.0)])
    def test_matches_monte_carlo(self, jump, delta):
        args = (100.0, 95.0, 1.0, 0.2, 0.05, 0.02, 1.5, jump, delta)
        estimate, se = _jump_monte_carlo(*args, n_paths=400_000, seed=7)
        value = jump_diffusion_option(
            *args[:6], jump_intensity=1.5, mean_jump=jump, jump_volatility=delta
        )
        assert abs(value - estimate) < 4.0 * se

    def test_expiry_gives_intrinsic_value(self):
        assert jump_diffusion_option(
            110.0,
            100.0,
            0.0,
            0.2,
            0.05,
            jump_intensity=1.0,
            mean_jump=-0.1,
            jump_volatility=0.1,
        ) == pytest.approx(10.0)

    def test_series_too_short(self):
        with pytest.raises(ConvergenceError, match="n_terms"):
            jump_diffusion_option(
                100.0,
                100.0,
                1.0,
                0.2,
                0.05,
                jump_intensity=200.0,
                mean_jump=0.01,
                n_terms=50,
            )

    @pytest.mark.parametrize("n_terms", [0, 2.5, True])
    def test_n_terms_must_be_a_positive_integer(self, n_terms):
        with pytest.raises(ValueError, match="n_terms"):
            jump_diffusion_option(
                100.0,
                100.0,
                1.0,
                0.2,
                0.05,
                jump_intensity=1.0,
                mean_jump=0.0,
                n_terms=n_terms,
            )

    def test_series_keeps_index(self):
        strikes = pd.Series([90.0, 100.0, 110.0], index=["itm", "atm", "otm"])
        out = jump_diffusion_option(
            100.0, strikes, 1.0, 0.2, 0.05, jump_intensity=0.5, mean_jump=-0.1
        )
        assert isinstance(out, pd.Series)
        assert list(out.index) == ["itm", "atm", "otm"]
        assert out.is_monotonic_decreasing

    def test_broadcasting(self):
        out = jump_diffusion_option(
            np.array([[90.0], [110.0]]),
            100.0,
            1.0,
            0.2,
            0.05,
            jump_intensity=np.array([0.0, 0.5, 1.0]),
            mean_jump=-0.1,
            jump_volatility=0.1,
        )
        assert out.shape == (2, 3)
        assert np.all(out[1] > out[0])

    @pytest.mark.parametrize(
        ("keyword", "value", "message"),
        [
            ("jump_intensity", -0.5, "jump_intensity"),
            ("mean_jump", -1.0, "mean_jump"),
            ("jump_volatility", -0.1, "jump_volatility"),
        ],
    )
    def test_domain_checks(self, keyword, value, message):
        kwargs = {"jump_intensity": 0.5, "mean_jump": -0.1, "jump_volatility": 0.1}
        kwargs[keyword] = value
        with pytest.raises(ValueError, match=message):
            jump_diffusion_option(100.0, 100.0, 1.0, 0.2, 0.05, **kwargs)
        with iv.config_context(invalid="nan"):
            assert math.isnan(
                jump_diffusion_option(100.0, 100.0, 1.0, 0.2, 0.05, **kwargs)
            )
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            jump_diffusion_option(100.0, 100.0, 1.0, 0.2, 0.05, **kwargs)

    def test_nan_policy_keeps_valid_elements(self):
        with iv.config_context(invalid="nan"):
            out = jump_diffusion_option(
                np.array([100.0, -5.0]),
                100.0,
                1.0,
                0.2,
                0.05,
                jump_intensity=0.5,
                mean_jump=-0.1,
            )
        assert np.isfinite(out[0]) and math.isnan(out[1])
        assert_allclose(
            out[0],
            jump_diffusion_option(
                100.0, 100.0, 1.0, 0.2, 0.05, jump_intensity=0.5, mean_jump=-0.1
            ),
        )


def test_series_are_paired_by_label():
    s = pd.Series([100.0, 110.0], index=["a", "b"])
    h = pd.Series([90.0, 95.0], index=["b", "a"])
    out = barrier_option(s, 100.0, h, 0.5, 0.25, 0.08, 0.04)
    assert out["a"] == pytest.approx(
        barrier_option(100.0, 100.0, 95.0, 0.5, 0.25, 0.08, 0.04)
    )
