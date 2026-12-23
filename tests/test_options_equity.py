from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.dcf import discount_cash_flows
from investval.exceptions import InvalidInputWarning
from investval.options import (
    EquityAsCallResult,
    debt_duration,
    equity_as_call,
    firm_value_volatility,
    implied_firm_volatility,
    merged_firm_volatility,
)

COMPUTED_FIELDS = (
    "value",
    "debt_value",
    "d1",
    "d2",
    "n_d1",
    "n_d2",
    "probability_of_default",
    "interest_rate",
    "default_spread",
)


class TestEquityAsCall:
    @pytest.mark.book
    def test_illustration_30_1(self):
        # Illustration 30.1, p. 1131 (Russian ed.): firm worth $100m with a
        # standard deviation of 40 %, ten-year zero-coupon debt with a face
        # value of $80m, ten-year Treasury rate 10 %.
        res = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
        assert isinstance(res, EquityAsCallResult)
        assert res.d1 == pytest.approx(1.5994, abs=5e-5)
        assert res.n_d1 == pytest.approx(0.9451, abs=5e-5)
        assert res.d2 == pytest.approx(0.3345, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.6310, abs=5e-5)
        assert res.value == pytest.approx(75.94, abs=0.005)
        assert res.debt_value == pytest.approx(24.06, abs=0.005)
        # Interest rate on the debt = (80 / 24.06)^(1/10) - 1 = 12.77 %,
        # default spread 2.77 %.
        assert res.interest_rate == pytest.approx(0.1277, abs=5e-5)
        assert res.default_spread == pytest.approx(0.0277, abs=5e-5)

    @pytest.mark.book
    def test_probability_of_default(self):
        # "Probability of default and default spread", p. 1134, and
        # illustration 30.4, p. 1135: risk-neutral probability of default
        # = 1 - N(d2) for the firm of illustration 30.1.
        res = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
        assert res.probability_of_default == pytest.approx(1.0 - 0.6310, abs=5e-5)

    @pytest.mark.book
    def test_illustration_30_2(self):
        # Illustration 30.2, p. 1132 (Russian ed.): the firm value falls to
        # $50m, below the $80m face value of the debt.
        res = equity_as_call(50.0, 80.0, 10.0, 0.40, 0.10)
        assert res.d1 == pytest.approx(1.0515, abs=5e-5)
        assert res.d2 == pytest.approx(-0.2135, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.4155, abs=5e-5)
        # The book prints N(d1) = 0.8534 where N(1.0515) = 0.85348, and
        # computes the equity with that rounded probability:
        # 50 (0.8534) - 80 e^(-1) (0.4155) = 30.44 (exact: 30.4459, debt
        # 19.5541). Tolerance widened to cover the book's rounding.
        assert res.n_d1 == pytest.approx(0.8534, abs=1e-4)
        assert res.value == pytest.approx(30.44, abs=0.01)
        assert res.debt_value == pytest.approx(19.56, abs=0.01)

    @pytest.mark.book
    def test_figure_30_2_equity_keeps_value_below_face_value(self):
        # Figure 30.2, p. 1133: equity value as the firm value falls from
        # $100m to $10m (face value of debt $80m); it stays positive.
        firm = np.arange(100.0, 0.0, -10.0)
        res = equity_as_call(firm, 80.0, 10.0, 0.40, 0.10)
        assert np.all(np.diff(res.value) < 0.0)
        assert np.all(res.value > 0.0)
        assert res.value[0] == pytest.approx(75.94, abs=0.005)
        assert res.value[5] == pytest.approx(30.44, abs=0.01)

    @pytest.mark.book
    def test_figures_30_3_and_30_4_risk_raises_equity_rate_and_default(self):
        # Figures 30.3 and 30.4, pp. 1134-1135: with the firm value fixed at
        # $100m, a higher standard deviation of firm value raises the value
        # of equity, the interest rate on the debt, the default spread and
        # the risk-neutral probability of default.
        sigma = np.linspace(0.05, 0.80, 16)
        res = equity_as_call(100.0, 80.0, 10.0, sigma, 0.10)
        for field in (
            "value",
            "interest_rate",
            "default_spread",
            "probability_of_default",
        ):
            assert np.all(np.diff(getattr(res, field)) > 0.0), field
        assert np.all(np.diff(res.debt_value) < 0.0)

    @pytest.mark.book
    def test_risky_negative_npv_project(self):
        # "Investing in riskier projects", pp. 1142-1143 (Russian ed.): a
        # project with NPV of -$2m raises the standard deviation of firm value
        # to 50 %; equity rises from $75.94m to $77.71m at the expense of the
        # bondholders (debt falls from $24.06m to $20.29m).
        before = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
        after = equity_as_call(98.0, 80.0, 10.0, 0.50, 0.10)
        assert after.value == pytest.approx(77.71, abs=0.005)
        assert after.debt_value == pytest.approx(20.29, abs=0.005)
        assert after.value > before.value
        assert after.debt_value < before.debt_value

    @pytest.mark.book
    def test_conglomerate_merger(self):
        # "Conglomerate mergers", pp. 1143-1145 (Russian ed.): Lube & Auto
        # (firm $100m, debt $80m, sigma 40 %) and Gianni Cosmetics (firm
        # $150m, debt $50m, sigma 50 %), ten-year zero-coupon debt,
        # correlation 0.4, ten-year rate 10 %.
        lube = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
        gianni = equity_as_call(150.0, 50.0, 10.0, 0.50, 0.10)
        assert lube.value == pytest.approx(75.94, abs=0.005)
        assert lube.debt_value == pytest.approx(24.06, abs=0.005)
        assert gianni.value == pytest.approx(134.48, abs=0.005)
        assert gianni.debt_value == pytest.approx(15.52, abs=0.005)
        assert lube.value + gianni.value == pytest.approx(210.42, abs=0.01)
        sigma = merged_firm_volatility(100.0, 150.0, 0.40, 0.50, 0.4)
        assert sigma**2 == pytest.approx(0.154, abs=5e-4)
        # The book's merged firm (equity $207.58m, debt $42.42m) is valued
        # with the merged standard deviation rounded to 40 %; with the
        # unrounded sqrt(0.154) = 39.24 % the equity is $207.22m and the debt
        # $42.78m. Either way equity loses about $3m to the bondholders.
        merged_book = equity_as_call(250.0, 130.0, 10.0, round(sigma, 1), 0.10)
        assert merged_book.value == pytest.approx(207.58, abs=0.005)
        assert merged_book.debt_value == pytest.approx(42.42, abs=0.005)
        merged = equity_as_call(250.0, 130.0, 10.0, sigma, 0.10)
        assert merged.value == pytest.approx(207.22, abs=0.005)
        assert merged.value < lube.value + gianni.value
        assert merged.debt_value > lube.debt_value + gianni.debt_value

    @pytest.mark.book
    def test_eurotunnel(self):
        # Illustration 30.5, pp. 1139-1141 (Russian ed.): Eurotunnel, 1997.
        face = [935.0, 2435.0, 3555.0, 1940.0]
        duration = debt_duration(face, [0.50, 6.7, 12.6, 18.2])
        assert sum(face) == pytest.approx(8865.0)
        assert duration == pytest.approx(10.93, abs=0.005)
        # Equity weight 15 %, debt 85 %, sigma(equity) 41 %, sigma(bonds) 17 %,
        # correlation 0.5: variance of firm value 0.0335.
        sigma = firm_value_volatility(0.41, 0.17, 0.50, 0.85)
        assert sigma**2 == pytest.approx(0.0335, abs=5e-5)
        # Firm value from the printed free cash flows: cost of capital
        # 0.0465 x 17 % + 0.9535 x 10 % x (1 - 0.35) = 6.99 % for five
        # years, terminal value 90.34 / (6.76 % - 3 %) = 2402.66. The book
        # prints the cash flows to two decimals, hence abs=0.05.
        wacc = 0.0465 * (0.06 + 2.0 * 0.055) + 0.9535 * 0.10 * (1.0 - 0.35)
        stable_wacc = 0.30 * (0.06 + 0.8 * 0.055) + 0.70 * 0.08 * (1.0 - 0.35)
        terminal_value = 90.34 / (stable_wacc - 0.03)
        assert terminal_value == pytest.approx(2402.66, abs=0.005)
        dcf = discount_cash_flows(
            [94.10, 114.31, 137.36, 163.89, 194.36],
            wacc,
            terminal_value=terminal_value,
        )
        assert dcf.value == pytest.approx(2277.73, abs=0.05)
        # The book feeds S = 2278 (the text's "S = £2312" contradicts its
        # own d1 = -0.8582), K = 8865, the rounded t = 10.93, the unrounded
        # variance and r = 6 %.
        res = equity_as_call(2278.0, 8865.0, 10.93, sigma, 0.06)
        assert res.d1 == pytest.approx(-0.8582, abs=5e-5)
        assert res.d2 == pytest.approx(-1.4637, abs=5e-5)
        # Normal-table rounding in the book: N(-0.8582) = 0.19540 and
        # N(-1.4637) = 0.07163 are printed as 0.1955 and 0.0717.
        assert res.n_d1 == pytest.approx(0.1955, abs=2e-4)
        assert res.n_d2 == pytest.approx(0.0717, abs=1e-4)
        # The book's own expression 2278 (0.1955) - 8865 e^(-0.06 x 10.93)
        # (0.0717) evaluates to £115.4m, printed as £116m (arithmetic
        # slip); the exact value is £115.5m.
        book_expression = 2278 * 0.1955 - 8865 * math.exp(-0.06 * 10.93) * 0.0717
        assert res.value == pytest.approx(book_expression, abs=0.1)
        assert res.value == pytest.approx(116.0, rel=5e-3)

    def test_zero_volatility_gives_intrinsic_value(self):
        res = equity_as_call(np.array([100.0, 20.0]), 80.0, 10.0, 0.0, 0.10)
        pv_face = 80.0 * math.exp(-1.0)
        assert_allclose(res.value, [100.0 - pv_face, 0.0])
        assert_allclose(res.debt_value, [pv_face, 20.0])
        assert_allclose(res.probability_of_default, [0.0, 1.0])

    def test_dividend_yield_lowers_equity(self):
        # Approach 3 for the face value (p. 1139): interest payments as a
        # yield on firm value reduce the value of the call.
        plain = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
        paying = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10, 0.05)
        assert paying.value < plain.value
        assert paying.debt_value == pytest.approx(100.0 - paying.value)

    def test_scalar_fields_are_python_floats(self):
        res = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
        for field in (*COMPUTED_FIELDS, "firm_value", "volatility"):
            assert type(getattr(res, field)) is float, field

    def test_result_views(self):
        res = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
        series = res.to_series()
        assert series["value"] == pytest.approx(75.943, abs=1e-3)
        assert "EquityAsCallResult" in res.summary()

    @given(
        st.floats(1.0, 1000.0),
        st.floats(1.0, 1000.0),
        st.floats(0.25, 30.0),
        st.floats(0.01, 1.5),
        st.floats(0.0, 0.15),
    )
    def test_identities(self, v, k, t, sigma, r):
        res = equity_as_call(v, k, t, sigma, r)
        pv_face = k * math.exp(-r * t)
        assert res.value + res.debt_value == pytest.approx(v, rel=1e-12)
        assert res.value >= max(v - pv_face, 0.0) - 1e-9 * v
        assert res.value <= v + 1e-9 * v
        assert res.debt_value <= pv_face * (1.0 + 1e-9) + 1e-9
        assert 0.0 <= res.probability_of_default <= 1.0

    def test_series_keeps_index(self):
        firm = pd.Series([100.0, 50.0], index=["healthy", "distressed"])
        res = equity_as_call(firm, 80.0, 10.0, 0.40, 0.10)
        for field in COMPUTED_FIELDS:
            out = getattr(res, field)
            assert isinstance(out, pd.Series), field
            assert list(out.index) == ["healthy", "distressed"], field
        assert res.value["healthy"] == pytest.approx(75.94, abs=0.005)

    def test_broadcasting(self):
        firm = np.array([[50.0], [100.0], [150.0]])
        sigma = np.array([0.2, 0.3, 0.4, 0.5])
        res = equity_as_call(firm, 80.0, 10.0, sigma, 0.10)
        for field in COMPUTED_FIELDS:
            assert np.shape(getattr(res, field)) == (3, 4), field
        assert res.value[1, 2] == pytest.approx(75.94, abs=0.005)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"firm_value": -1.0}, "firm_value"),
            ({"debt_face_value": 0.0}, "debt_face_value"),
            ({"maturity": 0.0}, "maturity"),
            ({"volatility": -0.1}, "volatility"),
        ],
    )
    def test_invalid_inputs(self, kwargs, message):
        args = {
            "firm_value": 100.0,
            "debt_face_value": 80.0,
            "maturity": 10.0,
            "volatility": 0.40,
            "riskfree_rate": 0.10,
        }
        with pytest.raises(ValueError, match=message):
            equity_as_call(**{**args, **kwargs})
        name, bad = next(iter(kwargs.items()))
        mixed = {**args, name: np.array([args[name], bad])}
        with iv.config_context(invalid="nan"):
            res = equity_as_call(**mixed)
        for field in COMPUTED_FIELDS:
            out = getattr(res, field)
            assert np.isnan(out[1]), field
            assert not np.isnan(out[0]), field
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = equity_as_call(**{**args, **kwargs})
        assert math.isnan(res.value)


class TestVolatilities:
    @pytest.mark.book
    def test_eurotunnel_firm_value_variance(self):
        # Illustration 30.5, p. 1140 (Russian ed.):
        # (0.15)^2 (0.41)^2 + (0.85)^2 (0.17)^2 + 2 (0.15)(0.85)(0.5)(0.41)(0.17)
        # = 0.0335.
        sigma = firm_value_volatility(0.41, 0.17, 0.50, 0.85)
        assert sigma**2 == pytest.approx(0.0335, abs=5e-5)

    @pytest.mark.book
    def test_merged_firm_variance(self):
        # "Conglomerate mergers", p. 1144 (Russian ed.):
        # (0.4)^2 (0.16) + (0.6)^2 (0.25) + 2 (0.4)(0.6)(0.4)(0.4)(0.5) = 0.154.
        sigma = merged_firm_volatility(100.0, 150.0, 0.40, 0.50, 0.4)
        assert sigma**2 == pytest.approx(0.154, abs=5e-4)

    def test_limits(self):
        # All equity: the firm is as volatile as its stock.
        assert firm_value_volatility(0.41, 0.17, 0.5, 0.0) == pytest.approx(0.41)
        assert firm_value_volatility(0.41, 0.17, 0.5, 1.0) == pytest.approx(0.17)
        # Perfect correlation: the volatility is the weighted average.
        assert firm_value_volatility(0.40, 0.20, 1.0, 0.5) == pytest.approx(0.30)
        # Perfect negative correlation with offsetting weights: no risk.
        assert merged_firm_volatility(1.0, 1.0, 0.3, 0.3, -1.0) == pytest.approx(
            0.0, abs=1e-12
        )

    @given(
        st.floats(0.0, 1.0),
        st.floats(0.0, 1.0),
        st.floats(-1.0, 1.0),
        st.floats(0.0, 1.0),
    )
    def test_bounded_by_weighted_average(self, se, sd, rho, wd):
        sigma = firm_value_volatility(se, sd, rho, wd)
        assert 0.0 <= sigma <= (1.0 - wd) * se + wd * sd + 1e-12

    @given(st.floats(0.1, 1e4), st.floats(0.1, 1e4))
    def test_merged_equals_firm_formula(self, va, vb):
        merged = merged_firm_volatility(va, vb, 0.3, 0.5, 0.2)
        same = firm_value_volatility(0.3, 0.5, 0.2, vb / (va + vb))
        assert merged == pytest.approx(same, rel=1e-12)

    def test_series_keeps_index(self):
        se = pd.Series([0.41, 0.60], index=["Eurotunnel", "peer"])
        out = firm_value_volatility(se, 0.17, 0.5, 0.85)
        assert isinstance(out, pd.Series)
        assert list(out.index) == ["Eurotunnel", "peer"]
        rho = pd.Series([0.4, 0.0], index=["a", "b"])
        merged = merged_firm_volatility(100.0, 150.0, 0.4, 0.5, rho)
        assert list(merged.index) == ["a", "b"]

    def test_broadcasting(self):
        out = firm_value_volatility(
            np.array([[0.3], [0.4]]), 0.17, np.array([0.0, 0.5, 1.0]), 0.85
        )
        assert out.shape == (2, 3)
        merged = merged_firm_volatility(np.array([100.0, 200.0]), 150.0, 0.4, 0.5, 0.4)
        assert merged.shape == (2,)

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            ((-0.1, 0.17, 0.5, 0.85), "equity_volatility"),
            ((0.41, -0.1, 0.5, 0.85), "debt_volatility"),
            ((0.41, 0.17, 1.5, 0.85), "correlation"),
            ((0.41, 0.17, 0.5, 1.2), "debt_to_capital"),
        ],
    )
    def test_invalid_firm_value_volatility(self, args, message):
        with pytest.raises(ValueError, match=message):
            firm_value_volatility(*args)
        with iv.config_context(invalid="nan"):
            assert math.isnan(firm_value_volatility(*args))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(firm_value_volatility(*args))

    @pytest.mark.parametrize(
        ("args", "message"),
        [
            ((-100.0, 150.0, 0.4, 0.5, 0.4), "value_a"),
            ((100.0, -150.0, 0.4, 0.5, 0.4), "value_b"),
            ((0.0, 0.0, 0.4, 0.5, 0.4), "value_a"),
            ((100.0, 150.0, -0.4, 0.5, 0.4), "volatility_a"),
            ((100.0, 150.0, 0.4, -0.5, 0.4), "volatility_b"),
            ((100.0, 150.0, 0.4, 0.5, -1.4), "correlation"),
        ],
    )
    def test_invalid_merged_firm_volatility(self, args, message):
        with pytest.raises(ValueError, match=message):
            merged_firm_volatility(*args)
        with iv.config_context(invalid="nan"):
            assert math.isnan(merged_firm_volatility(*args))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(merged_firm_volatility(*args))


class TestDebtDuration:
    @pytest.mark.book
    def test_eurotunnel(self):
        # Illustration 30.5, p. 1139 (Russian ed.): face values including
        # accrued coupons and durations of Eurotunnel's debt; total 8865,
        # weighted duration 10.93 years.
        out = debt_duration([935.0, 2435.0, 3555.0, 1940.0], [0.50, 6.7, 12.6, 18.2])
        assert out == pytest.approx(10.93, abs=0.005)
        assert type(out) is float

    def test_series_input(self):
        face = pd.Series([2.0, 4.0, 4.0], index=["1y", "2y", "5y"])
        assert debt_duration(face, [1.0, 2.0, 5.0]) == pytest.approx(3.0)

    def test_single_issue(self):
        assert debt_duration(100.0, 7.0) == pytest.approx(7.0)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            debt_duration([1.0, 2.0], [1.0, 2.0, 3.0])

    def test_two_dimensional_raises(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            debt_duration([[1.0, 2.0]], [[1.0, 2.0]])

    @pytest.mark.parametrize(
        ("face", "durations", "message"),
        [
            ([-1.0, 2.0], [1.0, 2.0], "face_values"),
            ([0.0, 0.0], [1.0, 2.0], "face_values"),
            ([1.0, 2.0], [1.0, -2.0], "durations"),
        ],
    )
    def test_invalid(self, face, durations, message):
        with pytest.raises(ValueError, match=message):
            debt_duration(face, durations)
        with iv.config_context(invalid="nan"):
            assert math.isnan(debt_duration(face, durations))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(debt_duration(face, durations))


class TestImpliedFirmVolatility:
    @pytest.mark.book
    def test_inverts_illustration_30_1(self):
        # Illustration 30.1, p. 1131 (Russian ed.): an equity value of
        # $75.94m implies the 40 % standard deviation of firm value.
        sigma = implied_firm_volatility(75.94, 100.0, 80.0, 10.0, 0.10)
        assert sigma == pytest.approx(0.40, abs=5e-4)
        assert type(sigma) is float

    @given(
        st.floats(0.3, 3.0),
        st.floats(1.0, 20.0),
        st.floats(0.05, 1.0),
        st.floats(0.0, 0.10),
        st.floats(0.0, 0.05),
    )
    def test_round_trip(self, ratio, t, sigma, r, y):
        equity = equity_as_call(100.0 * ratio, 100.0, t, sigma, r, y).value
        implied = implied_firm_volatility(equity, 100.0 * ratio, 100.0, t, r, y)
        again = equity_as_call(100.0 * ratio, 100.0, t, implied, r, y).value
        assert again == pytest.approx(equity, rel=1e-8, abs=1e-10)

    def test_zero_volatility_value(self):
        intrinsic = 100.0 - 80.0 * math.exp(-1.0)
        assert implied_firm_volatility(
            intrinsic, 100.0, 80.0, 10.0, 0.10
        ) == pytest.approx(0.0, abs=1e-12)

    def test_series_keeps_index(self):
        equity = pd.Series([75.94, 77.0], index=["base", "riskier"])
        out = implied_firm_volatility(equity, 100.0, 80.0, 10.0, 0.10)
        assert isinstance(out, pd.Series)
        assert list(out.index) == ["base", "riskier"]
        assert out["riskier"] > out["base"]

    def test_broadcasting(self):
        out = implied_firm_volatility(
            np.array([[75.94], [80.0]]), 100.0, 80.0, np.array([10.0, 12.0]), 0.10
        )
        assert out.shape == (2, 2)

    @pytest.mark.parametrize("equity", [60.0, 100.0, 120.0])
    def test_equity_outside_bounds(self, equity):
        # The zero-volatility value is 100 - 80 e^(-1) = 70.57; the call can
        # never be worth the whole firm.
        with pytest.raises(ValueError, match="equity_value"):
            implied_firm_volatility(equity, 100.0, 80.0, 10.0, 0.10)
        with iv.config_context(invalid="nan"):
            out = implied_firm_volatility(
                np.array([75.94, equity]), 100.0, 80.0, 10.0, 0.10
            )
        assert np.isnan(out[1]) and out[0] == pytest.approx(0.40, abs=5e-4)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(implied_firm_volatility(equity, 100.0, 80.0, 10.0, 0.10))

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"firm_value": 0.0}, "firm_value"),
            ({"debt_face_value": -80.0}, "debt_face_value"),
            ({"maturity": 0.0}, "maturity"),
        ],
    )
    def test_invalid_inputs(self, kwargs, message):
        args = {
            "equity_value": 75.94,
            "firm_value": 100.0,
            "debt_face_value": 80.0,
            "maturity": 10.0,
            "riskfree_rate": 0.10,
        }
        with pytest.raises(ValueError, match=message):
            implied_firm_volatility(**{**args, **kwargs})
        with iv.config_context(invalid="nan"):
            assert math.isnan(implied_firm_volatility(**{**args, **kwargs}))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(implied_firm_volatility(**{**args, **kwargs}))


def test_series_are_paired_by_label():
    firm = pd.Series([100.0, 50.0], index=["a", "b"])
    debt = pd.Series([40.0, 80.0], index=["b", "a"])
    res = equity_as_call(firm, debt, 10.0, 0.4, 0.1)
    assert res.value["a"] == pytest.approx(
        equity_as_call(100.0, 80.0, 10.0, 0.4, 0.1).value
    )
