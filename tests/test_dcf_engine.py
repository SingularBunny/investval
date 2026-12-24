from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import investval as iv
from investval.dcf import DCFResult, discount_cash_flows


def test_constant_rate():
    res = discount_cash_flows([100.0, 110.0], 0.10, terminal_value=1500.0)
    assert isinstance(res, DCFResult)
    assert res.pv_cash_flows == pytest.approx(100 / 1.1 + 110 / 1.21)
    assert res.pv_terminal_value == pytest.approx(1500 / 1.21)
    assert res.value == pytest.approx(res.pv_cash_flows + res.pv_terminal_value)
    assert list(res.projection.columns) == [
        "cash_flow",
        "discount_rate",
        "discount_factor",
        "present_value",
    ]


def test_changing_rates_compound():
    res = discount_cash_flows([100.0, 100.0], [0.10, 0.05], terminal_value=100.0)
    df2 = 1 / (1.10 * 1.05)
    assert res.pv_terminal_value == pytest.approx(100.0 * df2)


def test_mid_year_only_for_flows():
    res = discount_cash_flows([100.0], 0.10, terminal_value=100.0, mid_year=True)
    assert res.pv_cash_flows == pytest.approx(100.0 / 1.1**0.5)
    assert res.pv_terminal_value == pytest.approx(100.0 / 1.1)


def test_series_index_and_extra_columns():
    flows = pd.Series([10.0, 11.0], index=[2026, 2027])
    res = discount_cash_flows(flows, 0.1, columns={"revenue": [100.0, 110.0]})
    assert list(res.projection.index) == [2026, 2027]
    assert res.projection.columns[0] == "revenue"


def test_extra_columns_dataframe():
    extra = pd.DataFrame({"ebit": [1.0, 2.0]})
    res = discount_cash_flows([1.0, 2.0], 0.1, columns=extra)
    assert list(res.projection.columns[:2]) == ["ebit", "cash_flow"]


def test_rate_length_mismatch():
    with pytest.raises(ValueError):
        discount_cash_flows([1.0, 2.0, 3.0], [0.1, 0.1])


def test_non_finite_terminal_value():
    with pytest.raises(ValueError, match="terminal_value"):
        discount_cash_flows([1.0], 0.1, terminal_value=np.inf)
    with iv.config_context(invalid="nan"):
        res = discount_cash_flows([1.0], 0.1, terminal_value=np.inf)
    assert np.isnan(res.value)


def test_nan_terminal_value_propagates_without_a_second_warning():
    # A model that already flagged its stable-growth inputs passes nan on;
    # the engine must not raise or warn about it again.
    res = discount_cash_flows([1.0], 0.1, terminal_value=np.nan)
    assert np.isnan(res.value) and np.isnan(res.pv_terminal_value)
    assert res.pv_cash_flows == pytest.approx(1 / 1.1)


def test_series_rates_are_matched_to_cash_flows_by_label():
    flows = pd.Series([100.0, 100.0], index=[2027, 2028])
    rates = pd.Series([0.5, 0.0], index=[2028, 2027])  # same years, other order
    res = discount_cash_flows(flows, rates)
    assert res.value == pytest.approx(100.0 + 100.0 / 1.5)
    assert list(res.projection.index) == [2027, 2028]
    assert res.projection["discount_rate"].tolist() == [0.0, 0.5]


def test_series_rates_for_other_periods_raise():
    flows = pd.Series([100.0, 100.0], index=[2027, 2028])
    with pytest.raises(ValueError, match="same periods"):
        discount_cash_flows(flows, pd.Series([0.1, 0.1], index=[2027, 2029]))
