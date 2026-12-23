from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.exceptions import InvalidInputWarning
from investval.multiples import (
    SubscriberBaseResult,
    subscriber_base_value,
    subscriber_value,
    value_per_unit,
)

# Illustration 20.16 (pp. 792-793, Russian ed.): social networks in 2011 -
# users (millions), enterprise value ($ million; Facebook and Twitter
# estimated from announced transactions), 2010 revenue ($ million), and the
# printed value per user ($) and EV/sales.
SOCIAL_NETWORKS = pd.DataFrame(
    [
        ("Facebook", 500, 50000, 710.00, 100.00, 70.42),
        ("Twitter", 175, 6000, 1.30, 34.29, 4615.38),
        ("Skype", 170, 8500, 860.00, 50.00, 9.88),
        ("Linkedin", 75, 10000, 243.00, 133.33, 41.15),
    ],
    columns=["company", "users", "enterprise_value", "revenue", "per_user", "ev_s"],
).set_index("company")

# Illustration 20.15 (p. 791, Russian ed.): Golive Online - value added by a
# new subscriber, acquisition cost and present value at 15 %, years 1-10.
GOLIVE = pd.DataFrame(
    {
        "value_added": [
            235.17,
            242.23,
            249.49,
            256.98,
            264.69,
            272.63,
            280.81,
            289.23,
            297.91,
            306.85,
        ],
        "acquisition_cost": [
            103.00,
            106.09,
            109.27,
            112.55,
            115.93,
            119.41,
            122.99,
            126.68,
            130.48,
            134.39,
        ],
        "present_value": [
            11493234,
            10293940,
            9219789,
            8257724,
            7396049,
            6624287,
            5933057,
            5313956,
            4759456,
            4262817,
        ],
    },
    index=pd.RangeIndex(1, 11, name="year"),
)


class TestValuePerUnit:
    @pytest.mark.book
    def test_social_networks(self):
        data = SOCIAL_NETWORKS
        per_user = value_per_unit(data["enterprise_value"], data["users"])
        assert list(per_user.index) == list(data.index)
        assert_allclose(per_user, data["per_user"], atol=0.005)
        ev_s = value_per_unit(data["enterprise_value"], data["revenue"])
        assert_allclose(ev_s, data["ev_s"], atol=0.005)

    def test_kinds_and_policies(self):
        assert value_per_unit(100.0, 4.0) == 25.0
        grid = value_per_unit(np.array([100.0, 200.0]), np.array([[1.0], [2.0]]))
        assert_allclose(grid, [[100.0, 200.0], [50.0, 100.0]])
        with pytest.raises(ValueError, match="units"):
            value_per_unit(100.0, 0.0)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(value_per_unit(100.0, -1.0))


class TestSubscriberValue:
    @pytest.mark.book
    def test_golive(self):
        # Illustration 20.15: $100 a year for three years at 15 % is worth
        # $228.32; the existing million subscribers $228.32 million.
        assert subscriber_value(100.0, 3, 0.15) == pytest.approx(228.32, abs=0.005)

    @given(st.floats(1.0, 500.0), st.integers(1, 30), st.floats(0.01, 0.3))
    def test_is_sum_of_discounted_cash_flows(self, cash_flow, years, rate):
        t = np.arange(1, years + 1)
        assert subscriber_value(cash_flow, years, rate) == pytest.approx(
            np.sum(cash_flow / (1 + rate) ** t)
        )

    def test_kinds(self):
        out = subscriber_value(
            pd.Series([100.0, 120.0], index=["base", "high"]), 3, 0.15
        )
        assert list(out.index) == ["base", "high"]
        # The $120 case mentioned after illustration 20.15 (p. 792).
        assert out["high"] == pytest.approx(273.99, abs=0.005)


class TestSubscriberBase:
    @pytest.mark.book
    def test_golive(self):
        # Illustration 20.15 (p. 791, Russian ed.): 100,000 new subscribers a
        # year for ten years, worth $228.32 growing 3 % a year, costing $100
        # growing 3 % a year, at 15 %. The table matches to the cent and the
        # dollar with the unrounded value of a subscriber; new subscribers add
        # $73,554,309 and the firm is worth $301.88 million, $301.88 a
        # subscriber (the book adds the rounded parts: $301.87).
        res = subscriber_base_value(
            1_000_000,
            subscriber_value(100.0, 3, 0.15),
            [100_000] * 10,
            100.0,
            0.15,
            value_growth=0.03,
            cost_growth=0.03,
        )
        assert isinstance(res, SubscriberBaseResult)
        table = res.projection
        assert_allclose(table["value_added"], GOLIVE["value_added"], atol=0.005)
        assert_allclose(
            table["acquisition_cost"], GOLIVE["acquisition_cost"], atol=0.005
        )
        assert_allclose(table["present_value"], GOLIVE["present_value"], atol=0.5)
        assert res.value_of_new_subscribers == pytest.approx(73554309, abs=0.5)
        assert res.value_of_existing_subscribers == pytest.approx(228.32e6, abs=5e3)
        assert res.value == pytest.approx(301.8768e6, abs=50)
        assert res.value_per_existing_subscriber == pytest.approx(301.88, abs=0.005)

    def test_competitive_market(self):
        # Acquiring a subscriber costs what it is worth: no value from growth.
        res = subscriber_base_value(1000, 250.0, [100, 200, 300], 250.0, 0.10)
        assert res.value_of_new_subscribers == pytest.approx(0.0)
        assert res.value_per_existing_subscriber == pytest.approx(250.0)

    def test_series_index_and_errors(self):
        new = pd.Series([10, 20], index=pd.Index([2012, 2013], name="year"))
        res = subscriber_base_value(100, 50.0, new, 20.0, 0.10)
        assert list(res.projection.index) == [2012, 2013]
        assert res.value_of_new_subscribers == pytest.approx(
            10 * 30 / 1.1 + 20 * 30 / 1.21
        )
        with pytest.raises(ValueError, match="n_subscribers"):
            subscriber_base_value(0, 50.0, [10], 20.0, 0.1)
        with pytest.raises(TypeError, match="cost_of_capital"):
            subscriber_base_value(100, 50.0, [10], 20.0, "10%")
        with pytest.raises(ValueError, match="cost_of_capital"):
            subscriber_base_value(100, 50.0, [10], 20.0, -1.0)
        with iv.config_context(invalid="nan"):
            res = subscriber_base_value(100, 50.0, [10], 20.0, -1.5)
        assert np.isnan(res.value)
