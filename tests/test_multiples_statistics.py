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
    MultipleStatisticsResult,
    aggregate_multiple,
    describe_multiples,
    market_multiple_statistics,
    price_of_growth_us,
)

# Illustration 17.1 (pp. 644-645, Russian ed.): beverage firms in 2001 -
# trailing PE, expected EPS growth for 2002-2006 and the standard deviation
# of stock prices (Value Line). Percentages stored as decimals.
BEVERAGES = pd.DataFrame(
    [
        ("Coca-Cola Bottling", 29.18, 9.50, 20.58),
        ("Molson Inc. Ltd. 'A'", 43.65, 15.50, 21.88),
        ("Anheuser-Busch", 24.31, 11.00, 22.92),
        ("Corby Distilleries Ltd.", 16.24, 7.50, 23.66),
        ("Chalone Wine Group Ltd.", 21.76, 14.00, 24.08),
        ("Andres Wines Ltd. 'A'", 8.96, 3.50, 24.70),
        ("Todhunter Int'l", 8.94, 3.00, 25.74),
        ("Brown-Forman 'B'", 10.07, 11.50, 29.43),
        ("Coors (Adolph) 'B'", 23.02, 10.00, 29.52),
        ("PepsiCo, Inc.", 33.00, 10.50, 31.35),
        ("Coca-Cola", 44.33, 19.00, 35.51),
        ("Boston Beer 'A'", 10.59, 17.13, 39.58),
        ("Whitman Corp.", 25.19, 11.50, 44.26),
        ("Mondavi (Robert) 'A'", 16.47, 14.00, 45.84),
        ("Coca-Cola Enterprises", 37.14, 27.00, 51.34),
        ("Hansen Natural Corp.", 9.70, 17.00, 62.45),
    ],
    columns=["firm", "pe", "growth", "standard_deviation"],
).set_index("firm")
BEVERAGES[["growth", "standard_deviation"]] /= 100.0


@pytest.mark.book
def test_beverage_averages():
    # Illustration 17.1 (pp. 644-645, Russian ed.): the averages row of the
    # beverage table - trailing PE 22.66, expected growth 12.60 %, standard
    # deviation 33.30 %.
    stats = describe_multiples(BEVERAGES)
    assert stats.mean["pe"] == pytest.approx(22.66, abs=0.005)
    assert stats.mean["growth"] == pytest.approx(0.1260, abs=0.00005)
    assert stats.mean["standard_deviation"] == pytest.approx(0.3330, abs=0.00005)
    assert (stats.n_used == 16).all()
    assert isinstance(stats.percentiles, pd.DataFrame)
    assert list(stats.percentiles.columns) == list(BEVERAGES.columns)


def test_mean_above_median_for_skewed_multiples():
    stats = describe_multiples(BEVERAGES["pe"])
    assert isinstance(stats, MultipleStatisticsResult)
    assert stats.mean > stats.median
    assert stats.skewness > 0
    assert stats.median == pytest.approx(np.median(BEVERAGES["pe"]))
    assert stats.standard_deviation == pytest.approx(BEVERAGES["pe"].std())
    assert stats.skewness == pytest.approx(BEVERAGES["pe"].skew())
    assert list(stats.percentiles.index) == [0.10, 0.25, 0.75, 0.90]
    assert stats.percentiles[0.25] == pytest.approx(BEVERAGES["pe"].quantile(0.25))
    assert (stats.minimum, stats.maximum) == (8.94, 44.33)


def test_negative_and_missing_multiples_are_excluded():
    stats = describe_multiples(pd.Series([10.0, -5.0, np.nan, 20.0, 0.0, 30.0]))
    assert (stats.n_firms, stats.n_used, stats.n_excluded) == (6, 3, 3)
    assert stats.mean == pytest.approx(20.0)
    kept = describe_multiples([-0.05, 0.02, 0.08], exclude_nonpositive=False)
    assert kept.n_used == 3
    assert kept.mean == pytest.approx(0.05 / 3)


def test_outliers_capped_or_dropped():
    pe = [12.0, 15.0, 18.0, 2000.0, 10000.0]
    capped = describe_multiples(pe, upper_limit=500)
    assert capped.n_outliers == 2
    assert capped.maximum == 500.0
    assert capped.mean == pytest.approx((12 + 15 + 18 + 500 + 500) / 5)
    dropped = describe_multiples(pe, upper_limit=500, outliers="drop")
    assert (dropped.n_used, dropped.n_outliers) == (3, 2)
    assert dropped.mean == pytest.approx(15.0)
    raw = describe_multiples(pe)
    assert raw.mean > capped.mean > dropped.mean
    # The median barely moves: why the book prefers it.
    assert raw.median == capped.median == 18.0


def test_custom_percentiles_and_small_samples():
    stats = describe_multiples([4.0, 8.0], percentiles=[0.5])
    assert stats.percentiles[0.5] == pytest.approx(6.0)
    assert np.isnan(stats.skewness)
    single = describe_multiples([7.0])
    assert single.mean == 7.0
    assert np.isnan(single.standard_deviation)
    empty = describe_multiples([-1.0, np.nan])
    assert empty.n_used == 0
    assert np.isnan(empty.mean)
    assert empty.percentiles.isna().all()


def test_describe_array_columns():
    values = np.column_stack([BEVERAGES["pe"], BEVERAGES["pe"] * 2])
    stats = describe_multiples(values)
    assert_allclose(stats.mean.to_numpy(), [22.659375, 45.31875])
    assert list(stats.mean.index) == [0, 1]


def test_describe_structural_errors():
    with pytest.raises(ValueError, match="outliers"):
        describe_multiples([1.0, 2.0], outliers="winsorize")
    with pytest.raises(ValueError, match="percentiles"):
        describe_multiples([1.0, 2.0], percentiles=[25, 75])
    with pytest.raises(ValueError, match="dimensional"):
        describe_multiples(np.ones((2, 2, 2)))
    with pytest.raises(TypeError):
        describe_multiples(["a", "b"])
    with pytest.raises(TypeError, match="upper_limit"):
        describe_multiples([1.0, 2.0], upper_limit="500")
    # Regression: a table without columns failed inside the result class
    # ("missing 10 required positional arguments"); pandas' describe raises
    # ValueError for it too.
    with pytest.raises(ValueError, match="no columns"):
        describe_multiples(pd.DataFrame(index=range(3)))


def test_summary_and_series_views():
    stats = describe_multiples(BEVERAGES["pe"])
    text = stats.summary()
    assert "median" in text
    assert "percentiles" in text
    assert stats.to_series()["n_used"] == 16


def test_aggregate_multiple_keeps_money_losers():
    # Figure 17.2 (p. 639, Russian ed.): the aggregate PE of a sector keeps
    # the firms with negative earnings that an average PE drops.
    market_cap = [1000.0, 600.0, 400.0]
    net_income = [50.0, 40.0, -10.0]
    assert aggregate_multiple(market_cap, net_income) == 25.0
    mean_pe = describe_multiples(np.divide(market_cap, net_income)).mean
    assert mean_pe == pytest.approx((20.0 + 15.0) / 2)


def test_aggregate_multiple_series_align_and_skip_missing():
    value = pd.Series({"a": 100.0, "b": 50.0, "c": 30.0})
    metric = pd.Series({"b": 5.0, "a": 10.0, "d": 4.0})
    # "c" has no metric and "d" no value: both are ignored.
    assert aggregate_multiple(value, metric) == pytest.approx(150.0 / 15.0)


def test_aggregate_multiple_frame_columns_are_groups():
    value = pd.DataFrame({"x": [10.0, 20.0], "y": [5.0, 5.0]})
    metric = pd.DataFrame({"x": [1.0, 1.0], "y": [1.0, 4.0]})
    out = aggregate_multiple(value, metric)
    assert isinstance(out, pd.Series)
    assert out.to_dict() == {"x": 15.0, "y": 2.0}
    arr = aggregate_multiple(value.to_numpy(), metric.to_numpy())
    assert_allclose(arr, [15.0, 2.0])


def test_aggregate_multiple_negative_total():
    with pytest.raises(ValueError, match="positive"):
        aggregate_multiple([100.0, 50.0], [-10.0, 5.0])
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
        assert np.isnan(aggregate_multiple([100.0, 50.0], [-10.0, 5.0]))
    with iv.config_context(invalid="nan"):
        out = aggregate_multiple(
            np.array([[100.0, 100.0], [50.0, 50.0]]),
            np.array([[-10.0, 10.0], [5.0, 5.0]]),
        )
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(10.0)


def test_aggregate_multiple_shape_mismatch():
    with pytest.raises(ValueError, match="shape"):
        aggregate_multiple([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="dimensional"):
        aggregate_multiple(1.0, 2.0)
    # A Series of firms is not broadcast against a table: the sums run over
    # the firms of each column, so the two inputs must have the same shape.
    table = pd.DataFrame({"x": [10.0, 20.0], "y": [5.0, 5.0]})
    with pytest.raises(ValueError, match="not broadcast"):
        aggregate_multiple(table, pd.Series([1.0, 2.0]))


def test_aggregate_multiple_group_without_firms_is_missing():
    # Regression: a group in which no firm has both numbers (all missing)
    # raised "the aggregated metric must be positive" under the default
    # policy; missing data give nan without a warning.
    assert np.isnan(aggregate_multiple([np.nan, 1.0], [5.0, np.nan]))
    value = pd.DataFrame({"software": [900.0, 300.0], "retail": [1.0, 2.0]})
    metric = pd.DataFrame({"software": [30.0, -10.0], "steel": [5.0, 6.0]})
    out = aggregate_multiple(value, metric)
    assert out["software"] == pytest.approx(60.0)
    assert out[["retail", "steel"]].isna().all()
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
        aggregate_multiple([1.0, np.nan], [-1.0, 2.0])


def test_aggregate_multiple_pairs_arrays_by_position():
    # Arrays carry no labels: next to a DataFrame they pair by position, as
    # in pandas arithmetic. The orders of the two calls below differ because
    # ``to_numpy`` keeps the column order of each table.
    market_cap = pd.DataFrame({"software": [900.0, 300.0], "chem": [500.0, 700.0]})
    net_income = pd.DataFrame({"chem": [40.0, 50.0], "software": [30.0, -10.0]})
    by_label = aggregate_multiple(market_cap, net_income)
    assert by_label.to_dict() == pytest.approx({"software": 60.0, "chem": 1200 / 90})
    same_order = net_income[list(market_cap.columns)]
    pd.testing.assert_series_equal(
        aggregate_multiple(market_cap, same_order.to_numpy()),
        by_label[["software", "chem"]],
    )
    pd.testing.assert_series_equal(
        aggregate_multiple(market_cap.to_numpy(), same_order),
        by_label[["software", "chem"]],
    )
    positional = aggregate_multiple(market_cap, net_income.to_numpy())
    assert positional.to_dict() == pytest.approx(
        (market_cap.sum() / net_income.to_numpy().sum(axis=0)).to_dict()
    )


@given(
    st.lists(st.floats(0.5, 100.0), min_size=1, max_size=20),
    st.lists(st.floats(0.5, 10.0), min_size=1, max_size=20),
)
def test_aggregate_multiple_is_value_weighted_harmonic_mean(values, metrics):
    n = min(len(values), len(metrics))
    v, m = np.array(values[:n]), np.array(metrics[:n])
    multiples = v / m
    harmonic = v.sum() / (v / multiples).sum()
    assert aggregate_multiple(v, m) == pytest.approx(harmonic)
    assert multiples.min() - 1e-9 <= aggregate_multiple(v, m) <= multiples.max() + 1e-9


def test_market_multiple_statistics():
    # Table 18.1 (p. 654), table 18.3 (p. 678), figure 18.14 (p. 695), ch. 19
    # (pp. 710, 737) and table 20.1 (p. 754), Russian ed.: January 2011.
    table = market_multiple_statistics().set_index(["multiple", "market"])
    assert table.loc[("pe_current", "US"), "median"] == 19.50
    assert table.loc[("pe_forward", "US"), "n_firms"] == 2310
    assert table.loc[("peg", "US technology"), "standard_deviation"] == 12.8
    assert table.loc[("ev_to_ebitda", "Japan"), "percentile_75"] == 19.04
    assert table.loc[("pbv", "US"), "mean"] == 4.59
    assert table.loc[("ev_to_sales", "US"), "percentile_25"] == 0.32
    assert np.isnan(table.loc[("pbv", "US"), "percentile_25"])
    # Means far above medians: right-skewed distributions.
    known = table.dropna(subset=["mean", "median"])
    assert (known["mean"] > known["median"]).all()
    assert market_multiple_statistics().attrs["as_of"] == "January 2011"


def test_price_of_growth():
    # Ch. 18, p. 672 (Russian ed.): from January 2000 to January 2002 the price
    # of growth fell by more than half and the premium rose by almost 80 %.
    table = price_of_growth_us()
    assert list(table.index) == list(range(2011, 1999, -1))
    change = table.loc[2002] / table.loc[2000] - 1
    assert change["pe_per_point_of_growth"] == pytest.approx(-0.524, abs=0.0005)
    assert change["implied_equity_risk_premium"] == pytest.approx(0.766, abs=0.0005)
