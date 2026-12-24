from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import tvm
from investval.exceptions import InvalidInputWarning

rates = st.floats(min_value=-0.5, max_value=1.0, allow_nan=False)
growths = st.floats(min_value=-0.5, max_value=0.5, allow_nan=False)
amounts = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)
periods = st.integers(min_value=0, max_value=60)


class TestSingleAmounts:
    def test_future_and_present_value(self):
        assert tvm.future_value(100.0, 0.10, 2) == pytest.approx(121.0)
        assert tvm.present_value(121.0, 0.10, 2) == pytest.approx(100.0)

    def test_scalar_returns_python_float(self):
        assert type(tvm.present_value(1.0, 0.1, 1)) is float

    @given(amounts, rates, periods)
    def test_present_value_inverts_future_value(self, a, r, n):
        fv = tvm.future_value(a, r, n)
        assert tvm.present_value(fv, r, n) == pytest.approx(a, rel=1e-9, abs=1e-9)

    def test_broadcasting(self):
        out = tvm.discount_factor(np.array([[0.05], [0.10]]), np.array([1, 2, 3]))
        assert out.shape == (2, 3)
        assert_allclose(out[1], [1 / 1.1, 1 / 1.21, 1 / 1.331])

    def test_series_keeps_index(self):
        s = pd.Series([110.0, 121.0], index=[2025, 2026], name="cf")
        out = tvm.present_value(s, 0.10, [1, 2])
        assert isinstance(out, pd.Series)
        assert list(out.index) == [2025, 2026]
        assert_allclose(out.to_numpy(), [100.0, 100.0])

    def test_rate_below_minus_one_raises(self):
        with pytest.raises(ValueError, match="greater than -1"):
            tvm.present_value(1.0, -1.0, 1)

    def test_rate_below_minus_one_nan_policy(self):
        with iv.config_context(invalid="nan"):
            out = tvm.present_value(1.0, np.array([0.1, -1.5]), 1)
        assert np.isnan(out[1]) and out[0] == pytest.approx(1 / 1.1)

    def test_rate_below_minus_one_warn_policy(self):
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = tvm.present_value(1.0, -2.0, 1)
        assert np.isnan(out)


class TestCumulativeDiscountFactors:
    def test_constant_rate_matches_discount_factor(self):
        assert_allclose(
            tvm.cumulative_discount_factors([0.1, 0.1, 0.1]),
            tvm.discount_factor(0.1, [1, 2, 3]),
        )

    def test_changing_rates(self):
        out = tvm.cumulative_discount_factors([0.10, 0.08])
        assert_allclose(out, [1 / 1.1, 1 / (1.1 * 1.08)])

    def test_mid_year(self):
        out = tvm.cumulative_discount_factors([0.10, 0.10], mid_year=True)
        assert_allclose(out, [1.1**-0.5, 1.1**-1.5])

    def test_series_input(self):
        s = pd.Series([0.1, 0.09], index=[2026, 2027])
        out = tvm.cumulative_discount_factors(s)
        assert list(out.index) == [2026, 2027]

    def test_two_dimensional_scenarios(self):
        out = tvm.cumulative_discount_factors([[0.1, 0.1], [0.2, 0.2]])
        assert_allclose(out[1], [1 / 1.2, 1 / 1.44])


class TestAnnuities:
    def test_book_annuity_example(self):
        # Book, ch. 10: PV of $50 million a year for 4 years at 9 % = $161.99 million.
        assert tvm.annuity_present_value(50.0, 0.09, 4) == pytest.approx(
            161.99, abs=0.005
        )

    def test_zero_rate(self):
        assert tvm.annuity_present_value(10.0, 0.0, 5) == pytest.approx(50.0)
        assert tvm.annuity_future_value(10.0, 0.0, 5) == pytest.approx(50.0)

    def test_precision_near_a_zero_rate(self):
        # (1 - (1 + r)^-n) / r loses every digit when 1 + r rounds to 1.
        assert tvm.annuity_present_value(1.0, 1e-45, 5) == pytest.approx(5.0)
        assert tvm.annuity_future_value(1.0, 1e-45, 5) == pytest.approx(5.0)
        # sum (1 + r)^-t for t = 1..10 is 10 - 55 r + O(r^2).
        assert tvm.annuity_present_value(1.0, 1e-12, 10) == pytest.approx(
            10.0 - 55e-12, rel=1e-14
        )
        assert tvm.growing_annuity_present_value(
            1.0, 0.05 + 1e-14, 0.05, 10
        ) == pytest.approx(10 / 1.05, rel=1e-9)
        assert tvm.bond_price(100.0, 0.125, 1e-45, 1) == pytest.approx(112.5)

    def test_annuity_due(self):
        ordinary = tvm.annuity_present_value(100.0, 0.08, 5)
        due = tvm.annuity_present_value(100.0, 0.08, 5, due=True)
        assert due == pytest.approx(ordinary * 1.08)

    @given(st.floats(0.001, 0.5), st.integers(1, 50))
    def test_payment_inverts_present_value(self, r, n):
        pv = tvm.annuity_present_value(1.0, r, n)
        assert tvm.annuity_payment(pv, r, n) == pytest.approx(1.0)

    @given(st.floats(0.001, 0.5), st.integers(1, 50))
    def test_future_value_is_compounded_present_value(self, r, n):
        pv = tvm.annuity_present_value(1.0, r, n)
        fv = tvm.annuity_future_value(1.0, r, n)
        assert fv == pytest.approx(pv * (1 + r) ** n, rel=1e-9)

    def test_annuity_pairs_series_by_label(self):
        rate = pd.Series({"B": 0.10, "A": 0.05})
        n = pd.Series({"A": 1.0, "B": 30.0})
        out = tvm.annuity_present_value(1.0, rate, n)
        assert out["A"] == pytest.approx(1 / 1.05)
        assert out["B"] == pytest.approx(tvm.annuity_present_value(1.0, 0.10, 30))

    def test_annuity_series_rates(self):
        r = pd.Series([0.05, 0.10], index=["a", "b"])
        out = tvm.annuity_present_value(100.0, r, 3)
        assert list(out.index) == ["a", "b"]

    def test_growing_annuity_equal_rates(self):
        assert tvm.growing_annuity_present_value(1.0, 0.1, 0.1, 5) == pytest.approx(
            5 / 1.1
        )

    @given(st.floats(0.01, 0.3), st.floats(-0.2, 0.25), st.integers(1, 40))
    def test_growing_annuity_matches_explicit_sum(self, r, g, n):
        flows = (1 + g) ** np.arange(n)
        explicit = np.sum(flows / (1 + r) ** np.arange(1, n + 1))
        assert tvm.growing_annuity_present_value(1.0, r, g, n) == pytest.approx(
            explicit, rel=1e-9
        )

    def test_growing_annuity_converges_to_perpetuity(self):
        long = tvm.growing_annuity_present_value(1.0, 0.08, 0.03, 5000)
        assert long == pytest.approx(
            tvm.growing_perpetuity_present_value(1.0, 0.08, 0.03)
        )


class TestPerpetuities:
    def test_level_perpetuity(self):
        assert tvm.perpetuity_present_value(5.0, 0.10) == pytest.approx(50.0)

    def test_level_perpetuity_requires_positive_rate(self):
        with pytest.raises(ValueError, match="positive"):
            tvm.perpetuity_present_value(5.0, 0.0)

    def test_growing_perpetuity_requires_rate_above_growth(self):
        with pytest.raises(ValueError, match="greater than growth"):
            tvm.growing_perpetuity_present_value(1.0, 0.05, 0.05)

    def test_growing_perpetuity_grid_with_nan_policy(self):
        r = np.array([[0.06], [0.08]])
        g = np.array([0.02, 0.07])
        with iv.config_context(invalid="nan"):
            out = tvm.growing_perpetuity_present_value(1.0, r, g)
        assert out.shape == (2, 2)
        assert np.isnan(out[0, 1])
        assert out[1, 1] == pytest.approx(100.0)


class TestNpvIrr:
    def test_npv_first_flow_undiscounted(self):
        assert tvm.npv(0.10, [-100.0, 110.0]) == pytest.approx(0.0)

    def test_npv_vector_of_rates(self):
        out = tvm.npv(np.array([0.0, 0.1]), [-100.0, 110.0])
        assert_allclose(out, [10.0, 0.0], atol=1e-12)

    def test_npv_dataframe_scenarios(self):
        df = pd.DataFrame([[-100.0, 110.0], [-100.0, 121.0]], index=["base", "bull"])
        out = tvm.npv(0.10, df)
        assert list(out.index) == ["base", "bull"]
        assert out["bull"] == pytest.approx(10.0)

    def test_irr_zero_npv(self):
        flows = [-1000.0, 300.0, 400.0, 500.0]
        rate = tvm.irr(flows)
        assert tvm.npv(rate, flows) == pytest.approx(0.0, abs=1e-8)

    def test_irr_no_sign_change(self):
        assert np.isnan(tvm.irr([100.0, 100.0]))

    def test_irr_requires_1d(self):
        with pytest.raises(ValueError):
            tvm.irr([[1.0, -1.0]])


class TestRates:
    def test_effective_rate(self):
        assert tvm.effective_annual_rate(0.12, 12) == pytest.approx(1.01**12 - 1)
        assert tvm.effective_annual_rate(0.12, np.inf) == pytest.approx(
            np.exp(0.12) - 1
        )

    @given(st.floats(-0.05, 0.3), st.floats(-0.05, 0.5))
    def test_fisher_round_trip(self, real, inflation):
        nominal = tvm.real_to_nominal(real, inflation)
        assert tvm.nominal_to_real(nominal, inflation) == pytest.approx(real, abs=1e-12)


class TestBonds:
    def test_par_bond(self):
        assert tvm.bond_price(1000.0, 0.06, 0.06, 10) == pytest.approx(1000.0)

    def test_semiannual(self):
        price = tvm.bond_price(1000.0, 0.08, 0.06, 2, frequency=2)
        flows = np.array([40.0, 40.0, 40.0, 1040.0])
        assert price == pytest.approx(np.sum(flows / 1.03 ** np.arange(1, 5)))

    @given(st.floats(0.0, 0.15), st.floats(0.005, 0.2), st.integers(1, 30))
    def test_yield_inverts_price(self, coupon, y, n):
        price = tvm.bond_price(100.0, coupon, y, n)
        assert tvm.bond_yield(price, 100.0, coupon, n) == pytest.approx(y, abs=1e-8)

    def test_yield_vectorised(self):
        prices = pd.Series([926.40, 1000.0], index=["x", "y"])
        out = tvm.bond_yield(prices, 1000.0, [0.05, 0.06], 10)
        assert list(out.index) == ["x", "y"]
        assert out["y"] == pytest.approx(0.06)


class TestCoreReviewRegressions:
    def test_invalid_rate_invalidates_later_factors(self):
        # Each factor compounds every earlier period.
        with iv.config_context(invalid="nan"):
            out = tvm.cumulative_discount_factors([0.10, -1.5, 0.10])
        assert out[0] == pytest.approx(1 / 1.1)
        assert np.isnan(out[1]) and np.isnan(out[2])

    def test_bond_yield_of_a_deeply_distressed_bond(self):
        # A price of 0.5 % of par needs a yield above the old 1000 % bracket.
        y = tvm.bond_yield(5.0, 1000.0, 0.07625, 7)
        assert y > 10.0
        assert tvm.bond_price(1000.0, 0.07625, y, 7) == pytest.approx(5.0)

    def test_bond_yield_unreachable_price_is_nan(self):
        assert np.isnan(tvm.bond_yield(1e308, 100.0, 0.05, 2))

    def test_huge_rate_discounts_to_zero_without_warning(self):
        assert tvm.present_value(1000.0, 1e300, 8) == 0.0
