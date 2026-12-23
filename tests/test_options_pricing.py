from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import investval as iv
from investval.options import (
    black_scholes_call,
    black_scholes_put,
    dilution_adjusted_call,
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
        # Book, illustration 5.6 (p. 161): adjusted S = 0.3544, warrant value $0.12.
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
