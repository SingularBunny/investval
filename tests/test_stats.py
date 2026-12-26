from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import investval as iv
from investval.exceptions import InvalidInputWarning
from investval.stats import weighted_median


def _reference(values, weights, upper=False):
    """The definition written out with NumPy, as the library first had it."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(v, kind="stable")
    cumulative = np.cumsum(w[order])
    side = "right" if upper else "left"
    index = int(
        np.searchsorted(cumulative, cumulative[-1] / 2.0 or cumulative[-1], side=side)
    )
    return float(v[order][min(index, v.size - 1)])


class TestDefinition:
    def test_odd_sample_is_the_middle_value(self):
        assert weighted_median([5.0, 1.0, 3.0]) == 3.0
        assert weighted_median([5.0, 1.0, 3.0], kind="upper") == 3.0

    def test_even_sample_lower_and_upper(self):
        assert weighted_median([4.0, 1.0, 3.0, 2.0]) == 2.0
        assert weighted_median([4.0, 1.0, 3.0, 2.0], kind="upper") == 3.0

    def test_a_heavy_value_wins(self):
        assert weighted_median([1.0, 2.0, 3.0], [1.0, 1.0, 5.0]) == 3.0

    def test_zero_weights_do_not_count(self):
        assert weighted_median([1.0, 2.0, 100.0], [1.0, 1.0, 0.0]) == 1.0
        assert weighted_median([1.0, 2.0, 100.0], [1.0, 1.0, 0.0], kind="upper") == 2.0

    def test_single_value(self):
        assert weighted_median([7.0]) == 7.0

    def test_returns_a_python_float(self):
        assert type(weighted_median(np.array([1.0, 2.0, 3.0]))) is float
        assert type(weighted_median([1, 2, 3])) is float


class TestBothPathsAgree:
    """Short lists run in Python, long arrays in NumPy: same median."""

    @pytest.mark.parametrize("n", [1, 2, 3, 7, 20, 64, 65, 200])
    @pytest.mark.parametrize("kind", ["lower", "upper"])
    def test_against_the_reference(self, n, kind):
        rng = np.random.default_rng(n)
        for _ in range(50):
            v = rng.integers(0, 6, n).astype(float)  # many ties
            w = rng.uniform(0.0, 3.0, n)
            expected = _reference(v, w, upper=kind == "upper")
            assert weighted_median(v, w, kind=kind) == expected
            assert weighted_median(v.tolist(), w.tolist(), kind=kind) == expected

    @given(
        st.lists(
            st.tuples(
                st.floats(-1e6, 1e6, allow_nan=False),
                st.floats(0.0, 1e3, allow_nan=False),
            ),
            min_size=1,
            max_size=100,
        )
    )
    def test_property(self, pairs):
        v = [p[0] for p in pairs]
        w = [p[1] for p in pairs]
        result = weighted_median(v, w)
        if sum(w) == 0.0:
            assert math.isnan(result)
            return
        assert result in v
        assert result == _reference(v, w)
        assert result == weighted_median(np.array(v), np.array(w))
        # Scaling the weights by a power of two is exact and changes nothing.
        assert result == weighted_median(v, [4.0 * x for x in w])


class TestMissingAndInvalid:
    def test_nan_values_are_left_out_with_their_weights(self):
        assert weighted_median([1.0, math.nan, 3.0, 2.0], [1, 100, 1, 1]) == 2.0
        big = np.r_[np.arange(100.0), np.nan]
        assert weighted_median(big) == weighted_median(np.arange(100.0))

    def test_nan_weight_leaves_its_value_out(self):
        assert weighted_median([1.0, 50.0, 3.0], [1.0, math.nan, 1.0]) == 1.0

    def test_no_positive_weight_is_nan(self):
        assert math.isnan(weighted_median([1.0, 2.0], [0.0, 0.0]))
        assert math.isnan(weighted_median([math.nan]))
        assert math.isnan(weighted_median([]))
        assert math.isnan(weighted_median(np.zeros(100), np.zeros(100)))

    @pytest.mark.parametrize("bad", [-1.0, math.inf])
    @pytest.mark.parametrize("n", [3, 100])
    def test_invalid_weight_follows_the_policy(self, bad, n):
        v = np.arange(float(n))
        w = np.ones(n)
        w[1] = bad
        with pytest.raises(ValueError, match="weights"):
            weighted_median(v, w)
        with iv.config_context(invalid="nan"):
            assert math.isnan(weighted_median(v, w))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(weighted_median(v, w))

    def test_shapes_and_options(self):
        with pytest.raises(ValueError, match="one value per value"):
            weighted_median([1.0, 2.0], [1.0])
        with pytest.raises(ValueError, match="one value per value"):
            weighted_median(np.arange(100.0), np.ones(99))
        with pytest.raises(ValueError, match="one-dimensional"):
            weighted_median(np.ones((2, 2)))
        with pytest.raises(ValueError, match="one-dimensional"):
            weighted_median([[1.0, 2.0]])
        with pytest.raises(ValueError, match="kind"):
            weighted_median([1.0], kind="middle")

    def test_a_zero_weight_is_never_the_median(self):
        # Half of the smallest subnormal weight rounds to zero.
        for v in ([0.0, 1.0], np.r_[np.zeros(99), 1.0]):
            w = np.zeros(len(v))
            w[-1] = 5e-324
            assert weighted_median(v, w) == 1.0
            assert weighted_median(list(v), list(w)) == 1.0

    def test_infinite_values_are_values(self):
        assert weighted_median([-math.inf, 1.0, math.inf]) == 1.0
