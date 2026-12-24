from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.dcf import (
    DCFResult,
    ddm_gordon,
    ddm_three_stage,
    stable_payout_ratio,
)
from investval.exceptions import InvalidInputWarning
from investval.financial_services import (
    ExcessReturnResult,
    RegulatoryCapitalFCFEResult,
    SumOfPartsResult,
    bank_pbv_regression,
    excess_equity_return,
    excess_return_n_stage,
    excess_return_stable,
    excess_return_two_stage,
    fcfe_regulatory_capital,
    insurer_pe_regression,
    lending_capacity,
    load_european_banks,
    load_us_insurers,
    loan_portfolio_value,
    provision_adjusted_net_income,
    roe_from_payout_ratio,
    sum_of_the_parts,
)
from investval.growth import fundamental_growth_eps

rates = st.floats(0.0, 0.3)


def _ols(y, X):
    """Intercept, slopes, t-statistics and adjusted R^2 of an OLS fit."""
    X1 = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ coef
    n, k = X1.shape
    s2 = resid @ resid / (n - k)
    t = coef / np.sqrt(np.diag(s2 * np.linalg.inv(X1.T @ X1)))
    r2 = 1.0 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return coef, t, 1.0 - (1.0 - r2) * (n - 1) / (n - k)


# ---------------------------------------------------------------------------
# Dividend discount models of illustrations 21.1 and 21.2 (investval.dcf)
# ---------------------------------------------------------------------------


class TestBookDDM:
    @pytest.mark.book
    def test_hsbc_stable_growth(self):
        # Illustration 21.1, p. 810 (Russian ed.): EPS 74.8 pence, dividend 36
        # pence, cost of equity 4 % + 1.00 x 5.5 % = 9.5 %, growth 3.5 %.
        payout = 36.0 / 74.8
        assert payout == pytest.approx(0.4813, abs=5e-5)
        assert ddm_gordon(36.0 * 1.035, 0.04 + 1.0 * 0.055, 0.035) == (
            pytest.approx(621.0, abs=0.5)
        )

    @pytest.mark.book
    def test_hsbc_payout_consistent_with_roe(self):
        # Illustration 21.1, pp. 810-811 (Russian ed.): with an ROE equal to the
        # 9.5 % cost of equity the payout is 1 - 3.5 %/9.5 % = 63.16 % (the book
        # prints the expression as "(1 - 3.5 %)/9.5 %", the result is right),
        # the dividend 47.24 pence. The book prints a value of 729 pence; its own
        # expression (74.8 x 0.6316 x 1.035)/(0.095 - 0.035) gives 815 pence
        # (misprint).
        payout = stable_payout_ratio(0.035, 0.095)
        assert payout == pytest.approx(0.6316, abs=5e-5)
        assert 74.8 * payout == pytest.approx(47.24, abs=0.005)
        value = ddm_gordon(74.8 * payout * 1.035, 0.095, 0.035)
        assert value == pytest.approx(815.0, abs=0.5)

    @pytest.mark.book
    def test_state_bank_of_india(self):
        # Illustration 21.2, pp. 811-813 (Russian ed.): ROE 19.72 %, EPS 38.98
        # and DPS 2.5 rupees; growth ROE x retention for four years, then a
        # four-year linear transition to 10 % growth, an 18 % ROE (payout
        # 44.44 %) and a 17.6 % cost of equity (country risk premium falling
        # from 3 % x 2.1433 to 3 %). ddm_three_stage reproduces the tables.
        payout = 2.5 / 38.98
        growth = 0.1972 * (1.0 - payout)
        assert payout == pytest.approx(0.0641, abs=5e-5)
        assert growth == pytest.approx(0.1846, abs=5e-5)
        cost_of_equity = 0.12 + 0.8 * (0.04 + 0.03 * 2.1433)
        assert cost_of_equity == pytest.approx(0.2034, abs=5e-5)
        res = ddm_three_stage(
            38.98,
            growth,
            4,
            4,
            cost_of_equity,
            0.10,
            payout_ratio=payout,
            stable_roe=0.18,
            stable_cost_of_equity=0.12 + 0.8 * (0.04 + 0.03),
        )
        table = res.projection
        # The book rounds EPS every year before growing it (114.35 x 1.10 =
        # 125.785 -> 125.79 against 125.78 unrounded), so EPS and DPS of the
        # last years differ by up to 0.01 from the printed values.
        assert_allclose(
            table["eps"],
            [46.17, 54.70, 64.79, 76.75, 89.29, 102.0, 114.35, 125.79],
            atol=0.01,
        )
        assert_allclose(
            table["payout_ratio"],
            [0.0641, 0.0641, 0.0641, 0.0641, 0.1592, 0.2543, 0.3494, 0.4444],
            atol=5e-5,
        )
        assert_allclose(
            table["dps"],
            [2.96, 3.51, 4.16, 4.92, 14.22, 25.94, 39.95, 55.91],
            atol=0.01,
        )
        assert_allclose(
            table["discount_rate"][4:], [0.1966, 0.1897, 0.1829, 0.176], atol=5e-5
        )
        # "Cumulative cost of equity" 250.98 %, 298.6 %, 353.2 %, 415.36 %.
        assert_allclose(
            1.0 / table["discount_factor"][4:],
            [2.5098, 2.986, 3.532, 4.1536],
            atol=5e-4,
        )
        assert_allclose(
            table["present_value"],
            [2.46, 2.42, 2.38, 2.35, 5.66, 8.69, 11.31, 13.46],
            atol=0.005,
        )
        # The book computes the terminal price from EPS_8 rounded to 125.79
        # (809.18 rupees and 243.55 per share); from the unrounded EPS_8 =
        # 125.78 the price is 809.12 and the value 243.53: rel <= 1e-4.
        assert res.terminal_value == pytest.approx(809.18, rel=1e-4)
        assert res.value == pytest.approx(243.55, rel=1e-4)


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


class TestRoeFromPayoutRatio:
    @pytest.mark.book
    def test_hsbc(self):
        # Illustration 21.1, p. 810 (Russian ed.): 3.5 % growth and a 48.13 %
        # payout. The book prints an ROE of 7.27 % = 3.5 %/48.13 %, dividing by
        # the payout instead of the retention ratio; g / (1 - payout) = 6.75 %.
        assert roe_from_payout_ratio(0.035, 36.0 / 74.8) == pytest.approx(
            0.0675, abs=5e-5
        )

    @given(st.floats(-0.05, 0.3), st.floats(-0.5, 0.95))
    def test_inverse_of_fundamental_growth(self, growth, payout):
        roe = roe_from_payout_ratio(growth, payout)
        assert fundamental_growth_eps(1.0 - payout, roe) == pytest.approx(
            growth, abs=1e-12
        )

    def test_kinds(self):
        s = pd.Series([0.4, 0.6], index=["HSBC", "Barclays"])
        out = roe_from_payout_ratio(0.03, s)
        assert list(out.index) == ["HSBC", "Barclays"]
        grid = roe_from_payout_ratio(np.array([[0.02], [0.04]]), [0.2, 0.5, 0.6])
        assert grid.shape == (2, 3)
        assert type(roe_from_payout_ratio(0.03, 0.5)) is float

    def test_policies(self):
        with pytest.raises(ValueError, match="payout_ratio"):
            roe_from_payout_ratio(0.03, 1.0)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(roe_from_payout_ratio(0.03, 1.2))
        with iv.config_context(invalid="nan"):
            out = roe_from_payout_ratio(0.03, np.array([0.5, 1.0]))
        assert out[0] == pytest.approx(0.06) and np.isnan(out[1])


class TestLendingCapacity:
    @pytest.mark.book
    def test_book_example(self):
        # "Investment in regulatory capital", p. 816 (Russian ed.): net income
        # of $15 m, dividends of $5 m and a 5 % capital ratio support $200 m of
        # new loans.
        assert lending_capacity(15.0 - 5.0, 0.05) == pytest.approx(200.0)

    @given(st.floats(-1e3, 1e3), st.floats(0.01, 1.0))
    def test_capital_ratio_identity(self, retained, ratio):
        assert lending_capacity(retained, ratio) * ratio == pytest.approx(
            retained, abs=1e-9
        )

    def test_kinds(self):
        s = pd.Series([10.0, 20.0], index=[2010, 2011])
        assert list(lending_capacity(s, 0.08).index) == [2010, 2011]
        grid = lending_capacity(np.array([[10.0], [20.0]]), [0.05, 0.10])
        assert_allclose(grid, [[200.0, 100.0], [400.0, 200.0]])

    def test_policies(self):
        with pytest.raises(ValueError, match="capital_ratio"):
            lending_capacity(10.0, 0.0)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(lending_capacity(10.0, 1.5))
        with iv.config_context(invalid="nan"):
            assert np.isnan(lending_capacity(10.0, -0.05))


class TestExcessEquityReturn:
    @pytest.mark.book
    def test_goldman_sachs_first_year(self):
        # Illustration 21.4, pp. 820-821 (Russian ed.): ROE 8,354 / 71,674,
        # cost of equity 9.5 %, book equity $78,228 m: excess return $1,686 m.
        out = excess_equity_return(8354.0 / 71674.0, 0.095, 78228.0)
        assert out == pytest.approx(1686.0, abs=0.5)

    def test_kinds(self):
        bv = pd.Series([100.0, 200.0], index=["bank", "insurer"])
        out = excess_equity_return(0.12, 0.10, bv)
        assert list(out.index) == ["bank", "insurer"]
        grid = excess_equity_return(np.array([[0.08], [0.12]]), [0.09, 0.10], 100.0)
        assert_allclose(grid, [[-1.0, -2.0], [3.0, 2.0]])
        assert type(excess_equity_return(0.1, 0.1, 1.0)) is float


class TestExcessReturnStable:
    @pytest.mark.book
    def test_longlife_insurance(self):
        # End-of-chapter question 3, p. 836 (Russian ed.): 4 % growth, 11 %
        # cost of equity; the PBV of 1.4 implies an ROE of 1.4 x 7 % + 4 % =
        # 13.8 %, and an ROE equal to the cost of equity gives a PBV of 1.
        assert excess_return_stable(1.0, 0.138, 0.11, 0.04) == pytest.approx(1.4)
        assert excess_return_stable(1.0, 0.11, 0.11, 0.04) == pytest.approx(1.0)

    @given(st.floats(1.0, 1e5), st.floats(0.02, 0.3), st.floats(0.05, 0.2), rates)
    def test_equals_gordon_with_consistent_payout(self, bv, roe, ke, g):
        g = min(g, ke - 0.01, roe - 0.005)
        dividend = roe * bv * stable_payout_ratio(g, roe)
        assert excess_return_stable(bv, roe, ke, g) == pytest.approx(
            ddm_gordon(dividend, ke, g)
        )

    @given(st.floats(1.0, 1e5), st.floats(0.05, 0.2), st.floats(-0.05, 0.04))
    def test_no_excess_return_no_premium(self, bv, ke, g):
        assert excess_return_stable(bv, ke, ke, g) == pytest.approx(bv)

    def test_kinds(self):
        roe = pd.Series([0.08, 0.15], index=["low", "high"])
        out = excess_return_stable(100.0, roe, 0.10, 0.03)
        assert list(out.index) == ["low", "high"]
        grid = excess_return_stable(
            100.0, np.array([[0.10], [0.17]]), 0.10, np.array([0.0, 0.03])
        )
        assert_allclose(grid, [[100.0, 100.0], [170.0, 200.0]])
        assert type(excess_return_stable(1.0, 0.1, 0.1, 0.0)) is float

    def test_policies(self):
        with pytest.raises(ValueError, match="greater than stable_growth"):
            excess_return_stable(100.0, 0.12, 0.05, 0.05)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(excess_return_stable(100.0, 0.12, 0.05, 0.06))
        with iv.config_context(invalid="nan"):
            out = excess_return_stable(100.0, 0.12, 0.10, np.array([0.0, 0.12]))
        assert out[0] == pytest.approx(120.0) and np.isnan(out[1])


# ---------------------------------------------------------------------------
# Excess return models
# ---------------------------------------------------------------------------


def _goldman():
    # Illustration 21.4, pp. 820-821 (Russian ed.).
    return excess_return_two_stage(
        78228.0,
        8354.0 / 71674.0,
        5,
        0.035 + 1.2 * 0.05,
        0.03,
        payout_ratio=0.10,
        stable_roe=0.095,
    )


class TestExcessReturnTwoStage:
    @pytest.mark.book
    def test_goldman_sachs_table(self):
        # Illustration 21.4, pp. 820-821 (Russian ed.): ROE 8,354/71,674 =
        # 11.66 % on the book equity at the start of each year, payout 10 %,
        # cost of equity 3.5 % + 1.2 x 5 % = 9.5 %.
        roe = 8354.0 / 71674.0
        assert roe == pytest.approx(0.1166, abs=5e-5)
        table = _goldman().projection
        assert list(table.columns) == [
            "beginning_book_equity",
            "roe",
            "net_income",
            "equity_charge",
            "excess_return",
            "payout_ratio",
            "dividends",
            "retained_earnings",
            "cash_flow",
            "discount_rate",
            "discount_factor",
            "present_value",
        ]
        assert_allclose(
            table["beginning_book_equity"],
            [78228, 86434, 95501, 105519, 116588],
            atol=0.5,
        )
        assert_allclose(
            table["net_income"], [9118, 10074, 11131, 12299, 13589], atol=0.5
        )
        assert_allclose(
            table["equity_charge"], [7432, 8211, 9073, 10024, 11076], atol=0.5
        )
        assert_allclose(
            table["excess_return"], [1686, 1863, 2059, 2275, 2513], atol=0.5
        )
        assert_allclose(
            table["present_value"], [1540, 1554, 1568, 1582, 1596], atol=0.5
        )
        assert_allclose(table["dividends"], [912, 1007, 1113, 1230, 1359], atol=0.5)
        assert_allclose(
            table["retained_earnings"], [8206, 9067, 10018, 11069, 12230], atol=0.5
        )
        assert_allclose(table["cash_flow"], table["excess_return"])

    @pytest.mark.book
    def test_goldman_sachs_value(self):
        # Illustration 21.4, p. 821 (Russian ed.): after year 5 the ROE equals
        # the 9.5 % cost of equity, so the terminal value of excess returns is
        # zero; equity $86,068 m, $166.24 per share (517.735 m shares). The
        # book prints the PV of the excess returns as $7,880 m; its own column
        # (1,540 + 1,554 + 1,568 + 1,582 + 1,596) and its total (86,068 -
        # 78,228) give $7,840 m (misprint).
        res = _goldman()
        assert isinstance(res, ExcessReturnResult)
        assert isinstance(res, DCFResult)
        assert res.base_book_equity == pytest.approx(78228.0)
        assert res.pv_cash_flows == pytest.approx(7840.0, abs=0.5)
        assert res.terminal_value == pytest.approx(0.0, abs=1e-6)
        assert res.pv_terminal_value == pytest.approx(0.0, abs=1e-6)
        assert res.value == pytest.approx(86068.0, abs=0.5)
        assert res.value / 517.735 == pytest.approx(166.24, abs=0.005)
        assert res.ending_book_equity == pytest.approx(116588.1 + 12230.1, abs=0.5)
        assert res.stable_roe == pytest.approx(0.095)
        assert res.stable_cost_of_equity == pytest.approx(0.095)
        assert res.stable_growth == pytest.approx(0.03)
        assert res.terminal_excess_return == pytest.approx(0.0, abs=1e-6)

    def test_terminal_value_of_excess_returns(self):
        res = excess_return_two_stage(
            100.0,
            0.15,
            2,
            0.10,
            0.03,
            payout_ratio=0.4,
            stable_roe=0.12,
            stable_cost_of_equity=0.09,
        )
        bv_2 = 100.0 * 1.09**2
        assert res.ending_book_equity == pytest.approx(bv_2)
        assert res.terminal_excess_return == pytest.approx(0.03 * bv_2)
        assert res.terminal_value == pytest.approx(0.03 * bv_2 / 0.06)
        assert res.pv_terminal_value == pytest.approx(0.03 * bv_2 / 0.06 / 1.1**2)

    @given(st.floats(1.0, 1e5), st.floats(0.05, 0.25), st.floats(0.0, 0.04))
    def test_zero_years_is_the_stable_model(self, bv, roe, g):
        res = excess_return_two_stage(
            bv, 0.5, 0, 0.12, g, payout_ratio=0.2, stable_roe=roe
        )
        assert res.value == pytest.approx(excess_return_stable(bv, roe, 0.12, g))
        assert len(res.projection) == 0

    @given(
        st.floats(1.0, 1e5),
        st.floats(0.05, 0.2),
        st.integers(0, 8),
        st.floats(0.0, 0.9),
        st.floats(-0.02, 0.04),
    )
    def test_no_excess_return_is_worth_book_value(self, bv, ke, n, payout, g):
        res = excess_return_two_stage(
            bv, ke, n, ke, g, payout_ratio=payout, stable_roe=ke
        )
        assert res.value == pytest.approx(bv)

    def test_stable_cost_of_equity_defaults_to_cost_of_equity(self):
        res = excess_return_two_stage(
            100.0, 0.15, 3, 0.11, 0.02, payout_ratio=0.3, stable_roe=0.13
        )
        assert res.stable_cost_of_equity == pytest.approx(0.11)

    def test_structural_errors(self):
        with pytest.raises(TypeError, match="n_years"):
            excess_return_two_stage(
                100.0, 0.15, 2.5, 0.1, 0.03, payout_ratio=0.3, stable_roe=0.1
            )
        with pytest.raises(ValueError, match="n_years"):
            excess_return_two_stage(
                100.0, 0.15, -1, 0.1, 0.03, payout_ratio=0.3, stable_roe=0.1
            )
        with pytest.raises(TypeError, match="roe"):
            excess_return_two_stage(
                100.0, [0.15, 0.12], 2, 0.1, 0.03, payout_ratio=0.3, stable_roe=0.1
            )

    def test_policies(self):
        kwargs = {"payout_ratio": 0.3, "stable_roe": 0.12}
        with pytest.raises(ValueError, match="greater than stable_growth"):
            excess_return_two_stage(100.0, 0.15, 3, 0.10, 0.10, **kwargs)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = excess_return_two_stage(100.0, 0.15, 3, 0.10, 0.11, **kwargs)
        assert np.isnan(res.value) and np.isnan(res.terminal_value)
        with iv.config_context(invalid="nan"):
            res = excess_return_two_stage(100.0, 0.15, 3, 0.10, 0.12, **kwargs)
        assert np.isnan(res.value) and np.isfinite(res.pv_cash_flows)


class TestExcessReturnNStage:
    def test_year_by_year_path(self):
        res = excess_return_n_stage(
            100.0,
            [0.20, 0.15],
            [0.0, 0.5],
            [0.12, 0.10],
            0.02,
            stable_roe=0.11,
        )
        table = res.projection
        assert_allclose(table["beginning_book_equity"], [100.0, 120.0])
        assert_allclose(table["net_income"], [20.0, 18.0])
        assert_allclose(table["equity_charge"], [12.0, 12.0])
        assert_allclose(table["excess_return"], [8.0, 6.0])
        assert_allclose(table["dividends"], [0.0, 9.0])
        assert res.ending_book_equity == pytest.approx(129.0)
        # The changing cost of equity is compounded year by year and the
        # stable cost of equity defaults to that of the last year.
        assert res.stable_cost_of_equity == pytest.approx(0.10)
        assert_allclose(table["discount_factor"], [1 / 1.12, 1 / (1.12 * 1.10)])
        tv = (0.11 - 0.10) * 129.0 / (0.10 - 0.02)
        assert res.terminal_value == pytest.approx(tv)
        expected = 100.0 + 8.0 / 1.12 + (6.0 + tv) / (1.12 * 1.10)
        assert res.value == pytest.approx(expected)

    @settings(max_examples=50, deadline=None)
    @given(
        st.floats(1.0, 1e5),
        st.lists(st.floats(-0.05, 0.3), min_size=0, max_size=6),
        st.floats(0.0, 1.0),
        st.floats(0.06, 0.2),
        st.floats(0.02, 0.25),
        st.floats(-0.02, 0.04),
    )
    def test_equals_dividend_discount_model(self, bv, roes, payout, ke, roe_st, g):
        # Clean surplus (book equity grows by retained earnings): the excess
        # return model and the dividend discount model give the same value
        # when the terminal price is book equity plus the terminal value.
        res = excess_return_n_stage(
            bv,
            roes,
            payout,
            ke,
            g,
            stable_roe=roe_st,
            stable_cost_of_equity=ke + 0.005,
        )
        table = res.projection
        factor = float(table["discount_factor"].iloc[-1]) if len(table) else 1.0
        ddm_value = (
            float((table["dividends"] * table["discount_factor"]).sum())
            + (res.ending_book_equity + res.terminal_value) * factor
        )
        assert res.value == pytest.approx(ddm_value, rel=1e-9, abs=1e-6)

    def test_series_index_labels_projection(self):
        roe = pd.Series([0.12, 0.11, 0.10], index=[2012, 2013, 2014])
        res = excess_return_n_stage(100.0, roe, 0.4, 0.10, 0.03, stable_roe=0.10)
        assert list(res.projection.index) == [2012, 2013, 2014]

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="payout_ratio"):
            excess_return_n_stage(
                100.0, [0.1, 0.1], [0.3, 0.3, 0.3], 0.1, 0.02, stable_roe=0.1
            )
        with pytest.raises(TypeError, match="base_book_equity"):
            excess_return_n_stage([100.0], [0.1], 0.3, 0.1, 0.02, stable_roe=0.1)
        with pytest.raises(ValueError, match="stable_cost_of_equity"):
            excess_return_n_stage(100.0, [], 0.3, [], 0.02, stable_roe=0.1)

    def test_policies(self):
        with pytest.raises(ValueError, match="greater than stable_growth"):
            excess_return_n_stage(100.0, [0.12], 0.3, 0.08, 0.09, stable_roe=0.1)
        with iv.config_context(invalid="nan"):
            res = excess_return_n_stage(100.0, [0.12], 0.3, 0.08, 0.09, stable_roe=0.1)
        assert np.isnan(res.value) and np.isnan(res.pv_terminal_value)


# ---------------------------------------------------------------------------
# FCFE with reinvestment in regulatory capital
# ---------------------------------------------------------------------------


def _deutsche_bank(**kwargs):
    # Illustration 21.3, pp. 816-818 (Russian ed.).
    return fcfe_regulatory_capital(
        312882.0,
        0.04,
        5,
        0.10,
        0.10,
        0.036 + 1.162 * 0.06,
        0.03,
        base_capital_ratio=0.102,
        base_roe=0.094,
        stable_roe=0.096,
        stable_cost_of_equity=0.036 + 1.0 * 0.06,
        **kwargs,
    )


class TestFCFERegulatoryCapital:
    @pytest.mark.book
    def test_deutsche_bank_table(self):
        # Illustration 21.3, p. 817 (Russian ed.): assets of EUR 312,882 m
        # growing 4 % a year, the capital ratio moving from 10.20 % to 10 % and
        # the ROE from 9.40 % to 10 % in equal steps over five years; net income
        # is the ROE times the regulatory capital of the same year, FCFE is net
        # income minus the change in regulatory capital.
        res = _deutsche_bank()
        assert isinstance(res, RegulatoryCapitalFCFEResult)
        table = res.projection
        assert list(table.columns) == [
            "assets",
            "capital_ratio",
            "regulatory_capital",
            "change_in_regulatory_capital",
            "roe",
            "net_income",
            "fcfe",
            "cash_flow",
            "discount_rate",
            "discount_factor",
            "present_value",
        ]
        # The book prints assets of 325,398 and 338,414 for years 1 and 2;
        # 312,882 x 1.04^t gives 325,397.3 and 338,413.2 (last digit off by one).
        assert_allclose(
            table["assets"], [325398, 338414, 351950, 366028, 380669], atol=1.0
        )
        assert_allclose(
            table["capital_ratio"], [0.1016, 0.1012, 0.1008, 0.1004, 0.1000], atol=1e-12
        )
        assert res.base_regulatory_capital == pytest.approx(31914.0, abs=0.5)
        assert_allclose(
            table["regulatory_capital"], [33060, 34247, 35477, 36749, 38067], atol=0.5
        )
        assert_allclose(
            table["change_in_regulatory_capital"],
            [1146, 1187, 1229, 1273, 1318],
            atol=0.5,
        )
        assert_allclose(
            table["roe"], [0.0952, 0.0964, 0.0976, 0.0988, 0.10], atol=1e-12
        )
        # Net income of year 2 is printed as 3,302; 0.0964 x 34,247.4 =
        # 3,301.45 (the printed FCFE of 2,114 agrees with 3,301.45).
        assert_allclose(table["net_income"], [3147, 3302, 3463, 3631, 3807], atol=0.6)
        assert_allclose(table["fcfe"], [2001, 2114, 2233, 2358, 2489], atol=0.5)
        assert_allclose(table["discount_rate"], 0.10572)
        assert_allclose(
            table["present_value"], [1810, 1729, 1652, 1578, 1506], atol=0.5
        )

    @pytest.mark.book
    def test_deutsche_bank_value(self):
        # Illustration 21.3, pp. 817-818 (Russian ed.): stable growth 3 %, ROE
        # and cost of equity 9.6 % after year 5; PV of FCFE EUR 8,275 m,
        # terminal value EUR 39,728 m (PV 24,036), equity EUR 32,311 m, EUR 55.53
        # per share (581.85 m shares). The printed expression for the terminal
        # value, 3,807(1.03)(0.6875)/(0.096 - 0.03), gives EUR 40,846 m; the
        # printed EUR 39,728 m is the model's own rule applied to year 6:
        # 0.096 x 38,067 x 1.03 - 0.03 x 38,067 = 2,622 of FCFE.
        res = _deutsche_bank()
        assert res.pv_cash_flows == pytest.approx(8275.0, abs=0.5)
        assert res.terminal_fcfe == pytest.approx(2622.0, abs=0.5)
        assert res.terminal_net_income == pytest.approx(0.096 * 38066.9 * 1.03, abs=0.5)
        assert res.terminal_value == pytest.approx(39728.0, abs=0.5)
        assert res.pv_terminal_value == pytest.approx(24036.0, abs=0.5)
        assert res.value == pytest.approx(32311.0, abs=0.5)
        assert res.value / 581.85 == pytest.approx(55.53, abs=0.005)
        assert res.stable_growth == pytest.approx(0.03)
        assert res.stable_roe == pytest.approx(0.096)
        assert res.stable_cost_of_equity == pytest.approx(0.096)

    def test_beginning_of_year_capital(self):
        res = _deutsche_bank(roe_basis="beginning")
        table = res.projection
        capital = table["regulatory_capital"].to_numpy()
        previous = np.concatenate(([0.102 * 312882.0], capital[:-1]))
        assert_allclose(table["net_income"], table["roe"] * previous)
        tv = (0.096 - 0.03) * capital[-1] / (0.096 - 0.03)
        assert res.terminal_value == pytest.approx(tv)

    @settings(max_examples=50, deadline=None)
    @given(
        st.floats(100.0, 1e6),
        st.lists(st.floats(-0.05, 0.15), min_size=1, max_size=6),
        st.floats(0.04, 0.15),
        st.floats(0.04, 0.15),
        st.floats(0.0, 0.25),
        st.floats(0.06, 0.15),
        st.floats(0.02, 0.2),
        st.floats(-0.02, 0.04),
        st.sampled_from(["ending", "beginning"]),
    )
    def test_equals_excess_return_model(
        self, assets, growth, ratio0, ratio, roe, ke, roe_st, g, basis
    ):
        # Regulatory capital is book equity and FCFE the dividend: the same
        # value as the excess return model with the implied ROE on beginning
        # equity and payout ratio.
        n = len(growth)
        res = fcfe_regulatory_capital(
            assets,
            growth,
            n,
            ratio,
            roe,
            ke,
            g,
            base_capital_ratio=ratio0,
            base_roe=0.05,
            stable_roe=roe_st,
            roe_basis=basis,
        )
        table = res.projection
        capital = table["regulatory_capital"].to_numpy()
        beginning = np.concatenate(([res.base_regulatory_capital], capital[:-1]))
        ni = table["net_income"].to_numpy()
        if np.any(np.abs(ni) < 1e-6):
            return
        other = excess_return_n_stage(
            res.base_regulatory_capital,
            ni / beginning,
            table["fcfe"].to_numpy() / ni,
            ke,
            g,
            stable_roe=res.terminal_net_income / capital[-1],
            stable_cost_of_equity=ke,
        )
        assert res.value == pytest.approx(other.value, rel=1e-9, abs=1e-6)

    def test_per_year_inputs_and_index(self):
        growth = pd.Series([0.05, 0.04, 0.03], index=[2012, 2013, 2014])
        res = fcfe_regulatory_capital(
            1000.0,
            growth,
            3,
            [0.08, 0.09, 0.10],
            [0.12, 0.11, 0.10],
            [0.11, 0.10, 0.10],
            0.02,
            stable_roe=0.10,
        )
        table = res.projection
        assert list(table.index) == [2012, 2013, 2014]
        assert_allclose(table["assets"], 1000.0 * np.cumprod([1.05, 1.04, 1.03]))
        # Without base_capital_ratio today's ratio is the first year's.
        assert res.base_regulatory_capital == pytest.approx(80.0)
        assert res.stable_cost_of_equity == pytest.approx(0.10)

    def test_constant_inputs(self):
        res = fcfe_regulatory_capital(
            1000.0, 0.05, 2, 0.1, 0.12, 0.1, 0.02, stable_roe=0.1
        )
        table = res.projection
        assert_allclose(table["capital_ratio"], [0.1, 0.1])
        assert_allclose(table["roe"], [0.12, 0.12])
        assert res.base_regulatory_capital == pytest.approx(100.0)

    def test_structural_errors(self):
        args = (1000.0, 0.05, 2, 0.1, 0.12, 0.1, 0.02)
        with pytest.raises(ValueError, match="roe_basis"):
            fcfe_regulatory_capital(*args, stable_roe=0.1, roe_basis="average")
        with pytest.raises(ValueError, match="base_roe"):
            fcfe_regulatory_capital(
                1000.0,
                0.05,
                2,
                0.1,
                [0.12, 0.1],
                0.1,
                0.02,
                base_roe=0.1,
                stable_roe=0.1,
            )
        with pytest.raises(ValueError, match="asset_growth"):
            fcfe_regulatory_capital(
                1000.0, [0.05, 0.04, 0.03], 2, 0.1, 0.12, 0.1, 0.02, stable_roe=0.1
            )
        with pytest.raises(TypeError, match="n_years"):
            fcfe_regulatory_capital(
                1000.0, 0.05, 2.0, 0.1, 0.12, 0.1, 0.02, stable_roe=0.1
            )
        with pytest.raises(TypeError, match="base_assets"):
            fcfe_regulatory_capital(
                np.array([1000.0, 2000.0]),
                0.05,
                2,
                0.1,
                0.12,
                0.1,
                0.02,
                stable_roe=0.1,
            )

    def test_policies(self):
        args = (1000.0, 0.05, 2, 0.1, 0.12, 0.1)
        with pytest.raises(ValueError, match="capital_ratio"):
            fcfe_regulatory_capital(
                1000.0, 0.05, 2, 1.2, 0.12, 0.1, 0.02, stable_roe=0.1
            )
        with pytest.raises(ValueError, match="greater than stable_growth"):
            fcfe_regulatory_capital(*args, 0.1, stable_roe=0.1)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = fcfe_regulatory_capital(*args, 0.11, stable_roe=0.1)
        assert np.isnan(res.value) and np.isnan(res.terminal_value)
        with iv.config_context(invalid="nan"):
            res = fcfe_regulatory_capital(
                1000.0,
                0.05,
                2,
                0.1,
                0.12,
                0.1,
                0.02,
                base_capital_ratio=0.0,
                stable_roe=0.1,
            )
        assert np.isnan(res.value)


# ---------------------------------------------------------------------------
# Asset-based valuation and adjustments
# ---------------------------------------------------------------------------


class TestLoanPortfolioValue:
    @pytest.mark.book
    def test_book_example(self):
        # "Asset-based valuation", p. 822 (Russian ed.): $1,000 m of loans with
        # an average maturity of eight years earning $70 m of interest, market
        # rate 6.5 %: $1,030 m (the text's "1,0658" is 1.065^8).
        assert loan_portfolio_value(70.0, 1000.0, 8, 0.065) == pytest.approx(
            1030.0, abs=0.5
        )

    @given(st.floats(1.0, 1e4), st.floats(0.001, 0.2), st.integers(0, 30))
    def test_par_value_at_the_loan_rate(self, loans, rate, maturity):
        out = loan_portfolio_value(rate * loans, loans, maturity, rate)
        assert out == pytest.approx(loans)

    def test_kinds(self):
        rate = pd.Series([0.05, 0.08], index=["AAA", "BBB"])
        out = loan_portfolio_value(70.0, 1000.0, 8, rate)
        assert list(out.index) == ["AAA", "BBB"]
        grid = loan_portfolio_value(70.0, 1000.0, np.array([[5], [8]]), [0.06, 0.07])
        assert grid.shape == (2, 2)
        assert grid[1, 1] == pytest.approx(1000.0)
        assert type(loan_portfolio_value(70.0, 1000.0, 8, 0.065)) is float

    def test_policies(self):
        with pytest.raises(ValueError, match="maturity"):
            loan_portfolio_value(70.0, 1000.0, -1, 0.065)
        with pytest.raises(ValueError, match="rate"):
            loan_portfolio_value(70.0, 1000.0, 8, -1.0)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(loan_portfolio_value(70.0, 1000.0, -2, 0.065))
        with iv.config_context(invalid="nan"):
            out = loan_portfolio_value(70.0, 1000.0, [8, -1], 0.065)
        assert out[0] == pytest.approx(1030.44, abs=0.005) and np.isnan(out[1])


class TestProvisionAdjustedNetIncome:
    @pytest.mark.book
    def test_book_rule(self):
        # "Loss provisions", p. 831 (Russian ed.): a bank that provides 8 % of
        # its loans when actual losses run at 4 % should restate net income with
        # a 4 % provision (the book gives no amounts; taxes ignored as in the
        # text): $100 m of net income on $1,000 m of loans becomes $140 m.
        assert provision_adjusted_net_income(100.0, 1000.0, 0.08, 0.04) == (
            pytest.approx(140.0)
        )
        # Under-provisioning works the other way.
        assert provision_adjusted_net_income(100.0, 1000.0, 0.02, 0.04) == (
            pytest.approx(80.0)
        )

    def test_after_taxes(self):
        out = provision_adjusted_net_income(100.0, 1000.0, 0.08, 0.04, tax_rate=0.25)
        assert out == pytest.approx(130.0)

    @given(st.floats(-1e3, 1e3), st.floats(0.0, 1e4), st.floats(0.0, 0.2))
    def test_matching_provisions_change_nothing(self, ni, loans, rate):
        assert provision_adjusted_net_income(ni, loans, rate, rate) == pytest.approx(ni)

    def test_kinds(self):
        loans = pd.Series([1000.0, 2000.0], index=[2009, 2010])
        out = provision_adjusted_net_income(100.0, loans, 0.05, 0.04)
        assert list(out.index) == [2009, 2010]
        grid = provision_adjusted_net_income(
            100.0, 1000.0, np.array([[0.05], [0.06]]), [0.04, 0.05]
        )
        assert_allclose(grid, [[110.0, 100.0], [120.0, 110.0]])

    def test_policies(self):
        with pytest.raises(ValueError, match="tax_rate"):
            provision_adjusted_net_income(100.0, 1000.0, 0.08, 0.04, tax_rate=1.5)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(
                provision_adjusted_net_income(100.0, 1000.0, 0.08, 0.04, tax_rate=-0.1)
            )
        with iv.config_context(invalid="nan"):
            assert np.isnan(
                provision_adjusted_net_income(100.0, 1000.0, 0.08, 0.04, tax_rate=2.0)
            )


# ---------------------------------------------------------------------------
# Relative valuation
# ---------------------------------------------------------------------------

JPM_EARNINGS = pd.Series(
    {
        "investment banking": 6639.0,
        "retail financial services": 2526.0,
        "card services": 2074.0,
        "commercial banking": 2084.0,
        "treasury and securities": 1079.0,
        "asset management": 1710.0,
        "private equity": 1258.0,
    }
)
JPM_PE = pd.Series(
    {
        "investment banking": 12.15,
        "retail financial services": 14.8,
        "card services": 14.8,
        "commercial banking": 10.8,
        "treasury and securities": 10.8,
        "asset management": 15.67,
        "private equity": 8.08,
    }
)


class TestSumOfTheParts:
    @pytest.mark.book
    def test_jp_morgan(self):
        # Illustration 21.6, p. 826 (Russian ed.): 2010 net income of each
        # business times the average PE of firms in that business; total
        # $219,865 m against a market capitalisation of $168.29 bn ("30 %"
        # undervalued: 30.6 %, truncated).
        res = sum_of_the_parts(JPM_EARNINGS, JPM_PE)
        assert isinstance(res, SumOfPartsResult)
        assert_allclose(
            res.segment_values,
            [80664, 37385, 30695, 22507, 11653, 26796, 10165],
            atol=0.5,
        )
        assert list(res.segment_values.index) == list(JPM_EARNINGS.index)
        assert res.total_metric == pytest.approx(17370.0)
        assert res.value == pytest.approx(219865.0, abs=0.5)
        assert res.implied_multiple == pytest.approx(219865.0 / 17370.0, abs=1e-4)
        assert res.value / 168290.0 - 1.0 == pytest.approx(0.30, abs=0.01)

    def test_kinds(self):
        res = sum_of_the_parts([100.0, 50.0], [10.0, 8.0])
        assert_allclose(res.segment_values, [1000.0, 400.0])
        assert res.value == pytest.approx(1400.0)
        assert type(res.value) is float
        res = sum_of_the_parts(JPM_EARNINGS, 10.0)
        assert res.value == pytest.approx(173700.0)
        # Labels align, as in pandas arithmetic.
        res = sum_of_the_parts(JPM_EARNINGS, JPM_PE.iloc[::-1])
        assert res.value == pytest.approx(219865.0, abs=0.5)

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            sum_of_the_parts(np.ones((2, 2)), 10.0)


class TestInsurerPERegression:
    @pytest.mark.book
    def test_cno_and_aon(self):
        # Illustration 21.5, pp. 825-826 (Russian ed.): PE = 12.311 - 1.953 beta
        # + 9.70 payout. CNO (beta 2.91, no dividends): 6.63. Aon (beta 0.61,
        # payout 23.9 %): 13.44; the book prints Aon's expression with CNO's
        # beta 2.91 (which would give 8.95), the result is computed with 0.61.
        assert insurer_pe_regression(2.91, 0.0) == pytest.approx(6.63, abs=0.005)
        assert insurer_pe_regression(0.61, 0.239) == pytest.approx(13.44, abs=0.005)

    @pytest.mark.book
    def test_regression_from_the_table(self):
        # Illustration 21.5, p. 825 (Russian ed.): printed coefficients
        # [t-statistics] 12.311 [7.04], -1.953 [2.08] and 9.70 [3.21], R^2 =
        # 37.6 %. Without Genworth (PE 118.27) OLS on the printed table (38
        # firms) gives 12.316, -1.956 and 9.652 with the printed t-statistics;
        # the book's R^2 is the *adjusted* R^2 (37.65 %, plain 41.0 %). The
        # coefficients differ by up to 0.5 % because the book estimated them
        # from unrounded data.
        table = load_us_insurers()
        sample = table[table["pe"] < 100.0]
        assert len(sample) == 38
        coef, t, adjusted_r2 = _ols(
            sample["pe"].to_numpy(), sample[["beta", "payout_ratio"]].to_numpy()
        )
        assert_allclose(coef, [12.3161, -1.9557, 9.6524], atol=5e-5)
        assert_allclose(coef, [12.311, -1.953, 9.70], rtol=5e-3)
        assert_allclose(np.abs(t), [7.04, 2.08, 3.21], atol=0.005)
        assert adjusted_r2 == pytest.approx(0.3765, abs=5e-5)

    def test_kinds(self):
        table = load_us_insurers()
        out = insurer_pe_regression(table["beta"], table["payout_ratio"])
        assert list(out.index) == list(table.index)
        grid = insurer_pe_regression(np.array([[0.5], [1.5]]), [0.0, 0.5])
        assert grid.shape == (2, 2)
        assert type(insurer_pe_regression(1.0, 0.3)) is float

    def test_custom_coefficients(self):
        out = insurer_pe_regression(
            1.0, 0.5, intercept=10.0, beta_coefficient=-2.0, payout_coefficient=4.0
        )
        assert out == pytest.approx(10.0)


class TestBankPBVRegression:
    @pytest.mark.book
    def test_alpha_bank(self):
        # Illustration 21.7, p. 830 (Russian ed.): PBV = 0.712 + 7.20 ROE + 0.40
        # growth - 0.42 beta; Alpha Bank (ROE 2.64 %, growth -46.3 %, beta 1.30)
        # 0.17 against an actual PBV of 0.42.
        out = bank_pbv_regression(0.0264, -0.4630, 1.30)
        assert out == pytest.approx(0.17, abs=0.005)

    @pytest.mark.book
    def test_regression_from_the_table(self):
        # Illustration 21.7, p. 830 (Russian ed.): printed 0.712 [4.33] + 7.20
        # [5.51] ROE + 0.40 [1.81] growth - 0.42 [3.76] beta, R^2 = 42.7 %.
        # OLS on the printed table (54 banks; the text says 55, 37 of them below
        # book value) gives 0.712, 7.191, 0.431 and -0.415 with t-statistics
        # 4.33, 5.52, 1.81 and 3.76 and an adjusted R^2 of 42.76 % (plain
        # 46.0 %). The growth coefficient of 0.43 matches its printed
        # t-statistic of 1.81; the printed 0.40 does not (misprint).
        table = load_european_banks()
        assert len(table) == 54
        assert int((table["pbv"] < 1.0).sum()) == 37
        coef, t, adjusted_r2 = _ols(
            table["pbv"].to_numpy(), table[["roe", "growth", "beta"]].to_numpy()
        )
        assert_allclose(coef, [0.71153, 7.19052, 0.43062, -0.41488], atol=5e-6)
        assert_allclose(np.abs(t), [4.3336, 5.5205, 1.8139, 3.7641], atol=5e-5)
        assert adjusted_r2 == pytest.approx(0.42765, abs=5e-6)

    def test_kinds(self):
        table = load_european_banks()
        out = bank_pbv_regression(table["roe"], table["growth"], table["beta"])
        assert list(out.index) == list(table.index)
        grid = bank_pbv_regression(np.array([[0.05], [0.10]]), [0.0, 0.1], 1.0)
        assert grid.shape == (2, 2)
        assert type(bank_pbv_regression(0.1, 0.05, 1.0)) is float

    def test_custom_coefficients(self):
        out = bank_pbv_regression(
            0.1,
            0.05,
            1.0,
            intercept=0.5,
            roe_coefficient=10.0,
            growth_coefficient=0.0,
            beta_coefficient=-0.5,
        )
        assert out == pytest.approx(1.0)


class TestDatasets:
    def test_us_insurers(self):
        table = load_us_insurers()
        assert table.shape == (39, 6)
        assert list(table.columns) == [
            "ticker",
            "pe",
            "payout_ratio",
            "roe",
            "growth",
            "beta",
        ]
        assert table.index.name == "company"
        row = table.loc["CNO Financial Group, Inc."]
        assert row["ticker"] == "NYSE: CNO"
        assert row["pe"] == pytest.approx(6.31)
        assert row["roe"] == pytest.approx(0.0704)
        assert row["growth"] == pytest.approx(0.13)
        assert row["beta"] == pytest.approx(2.91)
        assert table.loc["Aon Corporation", "payout_ratio"] == pytest.approx(0.239)
        assert table.attrs["as_of"] == "2011-05"
        assert "21.5" in table.attrs["source"]

    def test_european_banks(self):
        table = load_european_banks()
        assert table.shape == (54, 5)
        assert list(table.columns) == ["ticker", "pbv", "roe", "growth", "beta"]
        row = table.loc["Alpha Bank SA"]
        assert row["pbv"] == pytest.approx(0.42)
        assert row["roe"] == pytest.approx(0.0264)
        assert row["growth"] == pytest.approx(-0.463)
        assert row["beta"] == pytest.approx(1.30)
        assert table.attrs["as_of"] == "2011-05"
        assert "21.7" in table.attrs["source"]

    def test_fresh_copies(self):
        table = load_european_banks()
        table.loc["Alpha Bank SA", "pbv"] = 99.0
        assert load_european_banks().loc["Alpha Bank SA", "pbv"] == pytest.approx(0.42)


# ---------------------------------------------------------------------------
# Regressions found by the independent review (R8)
# ---------------------------------------------------------------------------


class TestReviewRegressions:
    def test_per_year_series_matched_by_label(self):
        # Per-year Series are paired with the forecast years by label, never
        # by position.
        roe = pd.Series([0.20, 0.15], index=[2011, 2012])
        in_order = excess_return_n_stage(
            100.0,
            roe,
            pd.Series([0.0, 0.5], index=[2011, 2012]),
            [0.12, 0.10],
            0.02,
            stable_roe=0.11,
        )
        reordered = excess_return_n_stage(
            100.0,
            roe,
            pd.Series([0.5, 0.0], index=[2012, 2011]),
            pd.Series([0.10, 0.12], index=[2012, 2011]),
            0.02,
            stable_roe=0.11,
        )
        assert reordered.value == pytest.approx(in_order.value, rel=1e-12)
        assert in_order.value == pytest.approx(125.10146, abs=1e-5)
        assert list(reordered.projection["payout_ratio"]) == [0.0, 0.5]
        with pytest.raises(ValueError, match=r"same labels; got roe .* payout_ratio"):
            excess_return_n_stage(
                100.0,
                roe,
                pd.Series([0.0, 0.5], index=[2012, 2013]),
                0.10,
                0.02,
                stable_roe=0.11,
            )

    def test_regulatory_capital_series_matched_by_label(self):
        growth = pd.Series([0.04, 0.05], index=[2011, 2012])
        kwargs = {"stable_roe": 0.1, "base_capital_ratio": 0.1}
        in_order = fcfe_regulatory_capital(
            1000.0,
            growth,
            2,
            pd.Series([0.10, 0.11], index=[2011, 2012]),
            0.1,
            0.1,
            0.03,
            **kwargs,
        )
        reordered = fcfe_regulatory_capital(
            1000.0,
            growth,
            2,
            pd.Series([0.11, 0.10], index=[2012, 2011]),
            0.1,
            pd.Series([0.1, 0.1], index=[2012, 2011]),
            0.03,
            **kwargs,
        )
        assert reordered.value == pytest.approx(in_order.value, rel=1e-12)
        assert list(reordered.projection["capital_ratio"]) == [0.10, 0.11]
        # The first per-year Series labels the projection even when the asset
        # growth is a plain number.
        labelled = fcfe_regulatory_capital(
            1000.0,
            0.04,
            2,
            0.1,
            pd.Series([0.1, 0.12], index=[2020, 2021]),
            0.1,
            0.03,
            stable_roe=0.1,
        )
        assert list(labelled.projection.index) == [2020, 2021]

    def test_one_warning_for_an_invalid_cost_of_equity(self):
        args = (100.0, [0.2, 0.15], 0.5, [0.12, -1.5], 0.02)
        with pytest.raises(ValueError, match="cost_of_equity must be greater than -1"):
            excess_return_n_stage(*args, stable_roe=0.11)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            res = excess_return_n_stage(*args, stable_roe=0.11)
        assert [str(w.message) for w in record] == [
            "cost_of_equity must be greater than -1"
        ]
        assert np.isnan(res.value)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            fcfe_regulatory_capital(
                1000.0, 0.04, 2, 0.1, 0.1, [0.1, -2.0], 0.03, stable_roe=0.1
            )
        assert len(record) == 1

    def test_invalid_capital_ratio_masks_what_depends_on_it(self):
        with iv.config_context(invalid="nan"):
            res = fcfe_regulatory_capital(
                1000.0,
                0.04,
                3,
                [0.1, 1.5, 0.1],
                0.1,
                0.1,
                0.03,
                stable_roe=0.1,
                base_capital_ratio=0.1,
            )
        fcfe = res.projection["fcfe"].to_numpy()
        # Year 2's capital is missing, so the FCFE of years 2 and 3 (through
        # the change in capital) and the value are missing; year 1 and the
        # terminal value, which rest on valid ratios, are not.
        assert np.isfinite(fcfe[0]) and np.isnan(fcfe[1:]).all()
        assert np.isnan(res.value) and np.isnan(res.pv_cash_flows)
        assert np.isfinite(res.terminal_value)

    def test_growth_adds_no_value_at_roe_equal_to_cost_of_equity(self):
        # On beginning-of-year capital an ROE equal to the cost of equity is
        # worth exactly today's regulatory capital, whatever the growth.
        for growth in (0.0, 0.04, 0.10):
            res = fcfe_regulatory_capital(
                1000.0,
                growth,
                5,
                0.1,
                0.1,
                0.1,
                0.03,
                stable_roe=0.1,
                roe_basis="beginning",
            )
            assert res.value == pytest.approx(res.base_regulatory_capital, rel=1e-12)

    def test_loan_portfolio_value_reports_its_own_rate_once(self):
        with pytest.raises(ValueError, match="discount_rate must be greater than -1"):
            loan_portfolio_value(70.0, 1000.0, 8, -1.5)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            out = loan_portfolio_value(70.0, 1000.0, 8, [0.065, -1.5])
        assert [str(w.message) for w in record] == [
            "discount_rate must be greater than -1"
        ]
        assert out[0] == pytest.approx(1030.44, abs=0.005) and np.isnan(out[1])
        rate = pd.Series([0.065, -1.5], index=["a", "b"])
        with iv.config_context(invalid="nan"):
            labelled = loan_portfolio_value(70.0, 1000.0, 8, rate)
        assert list(labelled.index) == ["a", "b"] and np.isnan(labelled["b"])

    def test_loan_portfolio_value_extreme_inputs_do_not_warn(self):
        # warnings are errors in the test suite: overflow must not leak.
        assert loan_portfolio_value(70.0, 1000.0, 8, 1e300) == pytest.approx(
            7e-299, rel=1e-9
        )
        assert loan_portfolio_value(70.0, 1000.0, 1e6, 0.065) == pytest.approx(
            70.0 / 0.065
        )
