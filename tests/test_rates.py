from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import datasets, rates
from investval.cost_of_capital import capm_cost_of_equity
from investval.dcf import DCFResult
from investval.exceptions import InvalidInputWarning

HALF_BP = 5e-5  # half a unit of a rate printed with two decimals in percent


# ---------------------------------------------------------------------------
# Reference tables
# ---------------------------------------------------------------------------


class TestTables:
    @pytest.mark.book
    def test_us_historical_premiums_table_7_3(self):
        # Table 7.3 (p. 242, Russian ed.): the 4.31 % geometric premium of stocks
        # over T-bonds in 1928-2010 is the mature-market premium used in ch. 7.
        table = datasets.load_historical_premiums_us()
        assert list(table.index) == ["1928-2010", "1960-2010", "2000-2010"]
        assert table.loc["1928-2010", "tbonds_geometric"] == pytest.approx(0.0431)
        assert table.loc["1928-2010", "tbills_arithmetic"] == pytest.approx(0.0762)
        assert table.loc["2000-2010", "tbonds_geometric"] == pytest.approx(-0.0411)
        assert table.loc["2000-2010", "tbonds_standard_error"] == pytest.approx(0.09)
        assert table["n_years"].tolist() == [83, 51, 11]
        assert "source" in table.attrs and table.attrs["as_of"] == "2010"

    @pytest.mark.book
    def test_global_premiums_standard_errors_table_7_4(self):
        # Table 7.4 (p. 243): each standard error is the standard deviation over
        # the square root of 111 years (1900-2010; the translation prints the
        # period as 1970-2010, which the standard errors contradict).
        table = datasets.load_historical_premiums_global()
        se = rates.risk_premium_standard_error(table["standard_deviation"], 111)
        assert isinstance(se, pd.Series)
        assert list(se.index) == list(table.index)
        assert_allclose(se, table["standard_error"], atol=5e-4)  # printed to 0.1 %
        assert table.loc["Germany", "arithmetic"] == pytest.approx(0.088)
        assert table.attrs["as_of"] == "1900-2010"

    @pytest.mark.book
    def test_country_default_spreads_table_7_5(self):
        # Table 7.5 (p. 248): rating-based and CDS default spreads, January 2011.
        table = datasets.load_country_default_spreads()
        assert len(table) == 12
        assert table.loc["Brazil", "rating"] == "Baa3"
        assert table.loc["Brazil", "default_spread"] == pytest.approx(0.02)
        assert table.loc["Brazil", "cds_spread"] == pytest.approx(0.0159)
        assert table.loc["India", "default_spread"] == pytest.approx(0.024)
        assert np.isnan(table.loc["India", "cds_spread"])
        assert table.attrs["as_of"] == "2011-01"

    @pytest.mark.book
    def test_bond_default_spreads_table_7_6(self):
        # Table 7.6 (pp. 262-263): interest rate = 3.5 % T-bond rate + spread.
        table = datasets.load_bond_default_spreads()
        assert len(table) == 15
        assert table["rating"].tolist()[:7] == [
            "AAA",
            "AA",
            "A+",
            "A",
            "A-",
            "BBB",
            "BB+",
        ]
        assert_allclose(
            table["interest_rate"], 0.035 + table["default_spread"], atol=HALF_BP
        )
        assert table.attrs["riskfree_rate"] == pytest.approx(0.035)

    def test_tables_are_fresh_copies(self):
        first = datasets.load_bond_default_spreads()
        first.loc[0, "default_spread"] = 99.0
        assert datasets.load_bond_default_spreads().loc[0, "default_spread"] == 0.005


# ---------------------------------------------------------------------------
# Risk-free rates
# ---------------------------------------------------------------------------


class TestRiskfreeRates:
    @pytest.mark.book
    def test_india_government_bond_minus_default_spread(self):
        # Ch. 7 (p. 234): 8 % rupee bond yield - 2.40 % default spread = 5.60 %.
        out = rates.riskfree_rate_government_bond(0.08, 0.024)
        assert out == pytest.approx(0.056, abs=HALF_BP)
        assert type(out) is float

    @pytest.mark.book
    def test_brazil_cds_spread(self):
        # Ch. 7 (p. 235): 8.25 % real-denominated bond - 0.75 % CDS spread.
        assert rates.riskfree_rate_government_bond(0.0825, 0.0075) == pytest.approx(
            0.075
        )

    @pytest.mark.book
    def test_india_fundamentals(self):
        # Ch. 7 (p. 235): 6 % expected inflation + 1 % TIPS rate = 7 %.
        assert rates.riskfree_rate_fundamentals(0.06, 0.01) == pytest.approx(0.07)

    @pytest.mark.book
    def test_thai_baht_forward_rate(self):
        # Ch. 7 (p. 236): spot 38.10 baht/$, 10-year forward 61.36, T-bond 5 %
        # -> 10.12 %.
        out = rates.riskfree_rate_forward(38.10, 61.36, 0.05, 10)
        assert out == pytest.approx(0.1012, abs=HALF_BP)

    @pytest.mark.book
    def test_thai_baht_one_year_forward_footnote(self):
        # Ch. 7, footnote 1 (p. 236): one-year forward 39.95 baht/$ (printed as
        # "39.95 %"), one-year T-bill 4 % -> 9.04 %; adding the 5.04 % spread to
        # the 5 % T-bond rate gives 10.04 %. Exact arithmetic gives 9.0499 %,
        # which the book truncates to 9.04 %, hence rel=5e-3.
        one_year = rates.riskfree_rate_forward(38.10, 39.95, 0.04, 1)
        assert one_year == pytest.approx(0.0904, rel=5e-3)
        assert 0.05 + (one_year - 0.04) == pytest.approx(0.1004, rel=5e-3)

    @pytest.mark.book
    def test_indonesian_rupiah_conversion(self):
        # Ch. 7 (p. 236): 1.04 x 1.11 / 1.02 - 1 = 0.131764, or 13.18 %
        # (the exact value 0.1317647 is truncated in the book).
        out = rates.convert_rate_currency(0.04, inflation=0.02, target_inflation=0.11)
        assert out == pytest.approx(0.1318, abs=HALF_BP)
        assert out == pytest.approx(0.131764, abs=1e-6)

    @pytest.mark.book
    def test_petrobras_cost_of_equity_in_reais(self):
        # Ch. 7 (p. 254): 1.1177 x (1.06 / 1.02) - 1 = 16.15 %.
        out = rates.convert_rate_currency(0.1177, inflation=0.02, target_inflation=0.06)
        assert out == pytest.approx(0.1615, abs=HALF_BP)

    @given(
        st.floats(-0.05, 0.5),
        st.floats(-0.05, 0.5),
        st.floats(-0.05, 0.5),
    )
    def test_conversion_round_trip(self, rate, inflation, target):
        there = rates.convert_rate_currency(rate, inflation, target)
        back = rates.convert_rate_currency(there, target, inflation)
        assert back == pytest.approx(rate, abs=1e-12)

    @given(st.floats(0.0, 0.2), st.floats(0.5, 30.0))
    def test_flat_forward_gives_foreign_rate(self, rate, maturity):
        out = rates.riskfree_rate_forward(40.0, 40.0, rate, maturity)
        assert out == pytest.approx(rate, abs=1e-12)

    @given(st.floats(0.0, 0.2), st.floats(-0.1, 0.4), st.integers(1, 30))
    def test_forward_rate_satisfies_interest_parity(self, foreign, local, n):
        forward = 38.10 * (1 + local) ** n / (1 + foreign) ** n
        out = rates.riskfree_rate_forward(38.10, forward, foreign, n)
        assert out == pytest.approx(local, abs=1e-9)

    def test_series_keeps_index(self):
        yields = pd.Series({"India": 0.08, "Brazil": 0.0825})
        spreads = pd.Series({"India": 0.024, "Brazil": 0.0075})
        out = rates.riskfree_rate_government_bond(yields, spreads)
        assert list(out.index) == ["India", "Brazil"]
        assert out["Brazil"] == pytest.approx(0.075)

    def test_broadcasting(self):
        out = rates.convert_rate_currency(
            np.array([[0.03], [0.04]]), 0.02, np.array([0.05, 0.08, 0.11])
        )
        assert out.shape == (2, 3)
        assert out[1, 2] == pytest.approx(0.131764, abs=1e-6)
        fund = rates.riskfree_rate_fundamentals([0.02, 0.06], 0.01)
        assert_allclose(fund, [0.03, 0.07])

    @pytest.mark.parametrize(
        ("func", "args", "match"),
        [
            (rates.riskfree_rate_forward, (0.0, 61.36, 0.05, 10), "exchange rates"),
            (rates.riskfree_rate_forward, (38.1, 61.36, 0.05, 0.0), "maturity"),
            (rates.riskfree_rate_forward, (38.1, 61.36, -1.5, 10), "greater than -1"),
            (rates.convert_rate_currency, (0.04, -1.0, 0.11), "inflation"),
            (rates.riskfree_rate_government_bond, (0.08, -0.01), "default_spread"),
        ],
    )
    def test_invalid_inputs_under_policies(self, func, args, match):
        with pytest.raises(ValueError, match=match):
            func(*args)
        with iv.config_context(invalid="nan"):
            assert np.isnan(func(*args))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(func(*args))

    def test_nan_policy_masks_only_bad_elements(self):
        with iv.config_context(invalid="nan"):
            out = rates.riskfree_rate_forward(np.array([38.10, -1.0]), 61.36, 0.05, 10)
        assert out[0] == pytest.approx(0.1012, abs=HALF_BP) and np.isnan(out[1])


# ---------------------------------------------------------------------------
# Historical equity risk premiums
# ---------------------------------------------------------------------------


class TestHistoricalPremiums:
    @pytest.mark.book
    def test_standard_errors_table_7_2(self):
        # Table 7.2 (p. 240): 20 % / sqrt(n) for 5, 10, 25 and 50 years.
        out = rates.risk_premium_standard_error(0.20, [5, 10, 25, 50])
        assert_allclose(out, [0.0894, 0.0632, 0.0400, 0.0283], atol=HALF_BP)

    def test_standard_error_scalar_and_broadcast(self):
        assert rates.risk_premium_standard_error(0.30, 50) == pytest.approx(
            0.3 / np.sqrt(50)
        )
        grid = rates.risk_premium_standard_error(
            np.array([[0.2], [0.3]]), np.array([10, 40])
        )
        assert grid.shape == (2, 2)

    @pytest.mark.parametrize(
        ("args", "match"), [((-0.2, 10), "standard_deviation"), ((0.2, 0), "n_years")]
    )
    def test_standard_error_invalid(self, args, match):
        with pytest.raises(ValueError, match=match):
            rates.risk_premium_standard_error(*args)
        with iv.config_context(invalid="nan"):
            assert np.isnan(rates.risk_premium_standard_error(*args))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            rates.risk_premium_standard_error(*args)

    def test_geometric_average_footnote_formula(self):
        # Ch. 7, footnote 1 (p. 241): (value_N / value_0) ** (1 / N) - 1.
        returns = [0.10, -0.05, 0.20]
        value = np.prod(1 + np.array(returns))
        assert rates.geometric_average_return(returns) == pytest.approx(
            value ** (1 / 3) - 1
        )

    @given(st.lists(st.floats(-0.6, 1.0), min_size=1, max_size=40))
    def test_geometric_never_exceeds_arithmetic(self, returns):
        geometric = rates.geometric_average_return(returns)
        assert geometric <= np.mean(returns) + 1e-12

    @given(st.floats(-0.5, 0.5), st.integers(1, 30))
    def test_constant_returns(self, r, n):
        assert rates.geometric_average_return([r] * n) == pytest.approx(r, abs=1e-12)

    def test_geometric_average_dataframe(self):
        frame = pd.DataFrame({"stocks": [0.1, 0.2], "bonds": [0.05, 0.05]})
        out = rates.geometric_average_return(frame)
        assert list(out.index) == ["stocks", "bonds"]
        assert out["bonds"] == pytest.approx(0.05)

    def test_geometric_average_invalid(self):
        with pytest.raises(ValueError, match="-1"):
            rates.geometric_average_return([0.1, -1.5])
        with iv.config_context(invalid="nan"):
            out = rates.geometric_average_return(
                pd.DataFrame({"a": [0.1, -1.5], "b": [0.1, 0.1]})
            )
        assert np.isnan(out["a"]) and out["b"] == pytest.approx(0.1)
        with pytest.raises(ValueError, match="at least one"):
            rates.geometric_average_return([])

    def test_historical_premium_definitions(self):
        rng = np.random.default_rng(0)
        years = pd.RangeIndex(1928, 2011, name="year")
        stocks = pd.Series(rng.normal(0.11, 0.20, years.size), index=years)
        bonds = pd.Series(rng.normal(0.05, 0.08, years.size), index=years)
        res = rates.historical_equity_risk_premium(stocks, bonds)
        excess = stocks - bonds
        assert res.n_years == 83
        assert res.arithmetic_premium == pytest.approx(excess.mean())
        assert res.standard_deviation == pytest.approx(excess.std(ddof=1))
        assert res.standard_error == pytest.approx(excess.std(ddof=1) / np.sqrt(83))
        geo = rates.geometric_average_return(stocks) - rates.geometric_average_return(
            bonds
        )
        assert res.geometric_premium == pytest.approx(geo)
        assert res.arithmetic_stock_return == pytest.approx(stocks.mean())
        assert res.geometric_riskfree_return == pytest.approx(
            rates.geometric_average_return(bonds)
        )
        assert "arithmetic_premium" in res.to_series()

    def test_historical_premium_aligns_series(self):
        stocks = pd.Series([0.1, 0.2, 0.3], index=[2001, 2002, 2003])
        bills = pd.Series([0.01, 0.02], index=[2002, 2003])
        res = rates.historical_equity_risk_premium(stocks, bills)
        assert res.n_years == 2
        assert res.arithmetic_premium == pytest.approx(np.mean([0.19, 0.28]))

    def test_historical_premium_structural_errors(self):
        with pytest.raises(ValueError, match="same length"):
            rates.historical_equity_risk_premium([0.1, 0.2, 0.3], [0.01, 0.02])
        with pytest.raises(ValueError, match="at least two"):
            rates.historical_equity_risk_premium([0.1], [0.01])

    def test_historical_premium_invalid_returns(self):
        with pytest.raises(ValueError, match="-1"):
            rates.historical_equity_risk_premium([0.1, -1.2], [0.01, 0.02])
        with iv.config_context(invalid="nan"):
            res = rates.historical_equity_risk_premium([0.1, -1.2], [0.01, 0.02])
        assert np.isnan(res.arithmetic_premium) and np.isnan(res.geometric_premium)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            rates.historical_equity_risk_premium([0.1, -1.2], [0.01, 0.02])


# ---------------------------------------------------------------------------
# Implied equity risk premiums
# ---------------------------------------------------------------------------


class TestImpliedPremium:
    @pytest.mark.book
    def test_gordon_example(self):
        # Ch. 7 (p. 256): 900 = 18 / (r - 0.07) -> r = 9 %, premium 3 % over 6 %.
        out = rates.implied_equity_risk_premium_gordon(900.0, 18.0, 0.07, 0.06)
        assert out == pytest.approx(0.03)

    @pytest.mark.book
    def test_sp500_january_2011(self):
        # Ch. 7 (pp. 256-257): S&P 500 at 1257.64, 2010 cash flows 53.96, growth
        # 6.95 % for five years, then 3.29 % = T-bond rate -> r = 8.49 %,
        # implied premium 5.20 %.
        res = rates.implied_equity_risk_premium(
            1257.64, 53.96 / 1257.64, 0.0695, 0.0329
        )
        assert isinstance(res, rates.ImpliedPremiumResult)
        assert isinstance(res, DCFResult)
        assert res.cost_of_equity == pytest.approx(0.0849, abs=HALF_BP)
        assert res.equity_risk_premium == pytest.approx(0.0520, abs=HALF_BP)
        assert res.stable_growth == pytest.approx(0.0329)
        assert res.value == pytest.approx(1257.64, rel=1e-9)
        # The book prints 57.72 for 53.96 x 1.0695 = 57.709 (it used an
        # unrounded 2010 cash flow) and compounds years 2-3 from 57.72, so the
        # first three cash flows differ by 0.01: rel=2e-4.
        assert_allclose(
            res.projection["cash_flow"],
            [57.72, 61.73, 66.02, 70.60, 75.51],
            rtol=2e-4,
        )
        assert res.terminal_cash_flow == pytest.approx(77.99, abs=0.005)
        assert list(res.projection.columns) == [
            "growth",
            "cash_flow",
            "discount_rate",
            "discount_factor",
            "present_value",
        ]
        assert res.projection.index.name == "year"
        assert list(res.projection.index) == [1, 2, 3, 4, 5]

    @pytest.mark.book
    def test_bovespa_september_2009(self):
        # Ch. 7 (p. 257): Bovespa 61 172, cash yield 4.95 %, growth 6 % for five
        # years then 3.45 % = T-bond rate -> r = 9.17 %, premium 5.72 %.
        res = rates.implied_equity_risk_premium(61172.0, 0.0495, 0.06, 0.0345)
        assert res.cost_of_equity == pytest.approx(0.0917, abs=HALF_BP)
        assert res.equity_risk_premium == pytest.approx(0.0572, abs=HALF_BP)

    def test_explicit_stable_growth(self):
        # Real-terms valuation (question 11 of ch. 7): stable growth differs from
        # the risk-free rate.
        res = rates.implied_equity_risk_premium(
            15000.0, 0.05, 0.15, 0.06, stable_growth=0.05
        )
        assert res.stable_growth == pytest.approx(0.05)
        assert res.riskfree_rate == pytest.approx(0.06)
        assert res.equity_risk_premium == pytest.approx(res.cost_of_equity - 0.06)
        assert res.value == pytest.approx(15000.0, rel=1e-9)

    @given(
        st.floats(100.0, 5000.0),
        st.floats(0.005, 0.08),
        st.floats(-0.02, 0.06),
        st.floats(0.01, 0.08),
        st.integers(0, 10),
    )
    def test_two_stage_collapses_to_gordon(self, level, cash_yield, g, rf, n):
        res = rates.implied_equity_risk_premium(
            level, cash_yield, g, rf, n_years=n, stable_growth=g
        )
        gordon = rates.implied_equity_risk_premium_gordon(
            level, level * cash_yield * (1 + g), g, rf
        )
        assert res.equity_risk_premium == pytest.approx(gordon, abs=1e-9)

    @given(st.floats(0.0, 0.25), st.integers(1, 10), st.floats(0.0, 0.05))
    def test_implied_rate_reprices_the_index(self, g, n, gs):
        res = rates.implied_equity_risk_premium(
            1000.0, 0.03, g, 0.04, n_years=n, stable_growth=gs
        )
        flows = res.projection["cash_flow"].to_numpy()
        r = res.cost_of_equity
        t = np.arange(1, n + 1)
        pv = np.sum(flows / (1 + r) ** t) + res.terminal_value / (1 + r) ** n
        assert pv == pytest.approx(1000.0, rel=1e-9)
        assert res.terminal_value == pytest.approx(
            res.terminal_cash_flow / (r - gs), rel=1e-12
        )

    def test_zero_high_growth_years(self):
        res = rates.implied_equity_risk_premium(
            900.0, 0.02 / 1.07, 0.30, 0.06, n_years=0, stable_growth=0.07
        )
        assert res.cost_of_equity == pytest.approx(0.09)
        assert res.projection.empty

    def test_gordon_series_and_broadcasting(self):
        levels = pd.Series({2009: 1115.10, 2010: 1257.64})
        out = rates.implied_equity_risk_premium_gordon(levels, 50.0, 0.03, 0.03)
        assert list(out.index) == [2009, 2010]
        grid = rates.implied_equity_risk_premium_gordon(
            900.0, 18.0, np.array([[0.05], [0.07]]), np.array([0.04, 0.06])
        )
        assert grid.shape == (2, 2)
        assert grid[1, 1] == pytest.approx(0.03)

    @pytest.mark.parametrize(
        ("args", "match"),
        [((0.0, 18.0, 0.07, 0.06), "index_level"), ((900.0, 0.0, 0.07, 0.06), "next")],
    )
    def test_gordon_invalid(self, args, match):
        with pytest.raises(ValueError, match=match):
            rates.implied_equity_risk_premium_gordon(*args)
        with iv.config_context(invalid="nan"):
            assert np.isnan(rates.implied_equity_risk_premium_gordon(*args))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            rates.implied_equity_risk_premium_gordon(*args)

    @pytest.mark.parametrize(
        ("args", "match"),
        [
            ((-1.0, 0.04, 0.06, 0.03), "index_level"),
            ((1000.0, 0.0, 0.06, 0.03), "cash_yield"),
            ((1000.0, 0.04, -1.5, 0.03), "high_growth"),
        ],
    )
    def test_two_stage_invalid(self, args, match):
        with pytest.raises(ValueError, match=match):
            rates.implied_equity_risk_premium(*args)
        with iv.config_context(invalid="nan"):
            res = rates.implied_equity_risk_premium(*args)
        assert np.isnan(res.cost_of_equity) and np.isnan(res.equity_risk_premium)
        assert np.isnan(res.value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            rates.implied_equity_risk_premium(*args)

    def test_two_stage_structural_errors(self):
        with pytest.raises(TypeError, match="scalar"):
            rates.implied_equity_risk_premium([1000.0, 900.0], 0.04, 0.06, 0.03)
        with pytest.raises(ValueError, match="n_years"):
            rates.implied_equity_risk_premium(1000.0, 0.04, 0.06, 0.03, n_years=-1)
        with pytest.raises(TypeError, match="n_years"):
            rates.implied_equity_risk_premium(1000.0, 0.04, 0.06, 0.03, n_years=2.5)

    @pytest.mark.book
    def test_regression_on_tbond_rate(self):
        # Ch. 7 (pp. 259-260): implied ERP = 2.97 % + 0.2903 x T-bond rate. The
        # footnote plugs in 3.5 % with a slope of 0.149 and gets 3.49 %; the
        # printed equation gives 3.99 % - the two are inconsistent in the book.
        assert rates.implied_equity_risk_premium_regression(0.035) == pytest.approx(
            0.0297 + 0.2903 * 0.035
        )
        footnote = rates.implied_equity_risk_premium_regression(0.035, slope=0.149)
        assert footnote == pytest.approx(0.0349, abs=HALF_BP)
        series = rates.implied_equity_risk_premium_regression(
            pd.Series({"2010": 0.0329, "2011": 0.035})
        )
        assert list(series.index) == ["2010", "2011"]

    @pytest.mark.book
    @pytest.mark.parametrize(
        ("view", "expected"),
        [
            ("efficient", 0.0520),
            ("market_neutral", 0.0520),
            ("mean_reverting", 0.0431),
            ("efficient_on_average", 0.0395),
        ],
    )
    def test_recommended_premium(self, view, expected):
        # Box "Historical and implied premiums" (p. 260): the premium follows
        # the analyst's view of markets; 3.95 % is the 1960-2010 average implied
        # premium, 4.31 % the historical one.
        out = rates.recommended_equity_risk_premium(
            view, current_implied=0.0520, historical=0.0431, average_implied=0.0395
        )
        assert out == pytest.approx(expected)

    def test_recommended_premium_errors(self):
        with pytest.raises(ValueError, match="view must be one of"):
            rates.recommended_equity_risk_premium("bullish", historical=0.04)
        with pytest.raises(TypeError, match="historical"):
            rates.recommended_equity_risk_premium(
                "mean_reverting", current_implied=0.05
            )


# ---------------------------------------------------------------------------
# Country risk
# ---------------------------------------------------------------------------


class TestCountryRisk:
    @pytest.mark.book
    def test_peru_default_spread_added_to_cost_of_equity(self):
        # Ch. 7 (p. 249): 3.5 % + 1.2 x 4.31 % + 2.00 % = 10.67 %.
        out = rates.country_risk_cost_of_equity(0.035, 1.2, 0.0431, 0.02)
        assert out == pytest.approx(0.1067, abs=HALF_BP)

    @pytest.mark.book
    def test_indonesia_relative_standard_deviation(self):
        # Ch. 7 (pp. 250-251): 4.31 % x (35 % / 20 %) = 7.54 %; country risk
        # premium 7.54 % - 4.31 % = 3.23 %.
        assert rates.relative_volatility(0.35, 0.20) == pytest.approx(1.75)
        crp = rates.country_risk_premium_relative_volatility(0.0431, 0.35, 0.20)
        assert crp == pytest.approx(0.0323, abs=HALF_BP)
        total = rates.total_equity_risk_premium(0.0431, crp)
        assert total == pytest.approx(0.0754, abs=HALF_BP)

    @pytest.mark.book
    def test_brazil_combined_approach(self):
        # Ch. 7 (p. 251): 2.00 % x (17.65 % / 7.32 %) = 4.82 %, with the Baa3
        # spread of table 7.5.
        spread = datasets.load_country_default_spreads().loc["Brazil", "default_spread"]
        crp = rates.country_risk_premium_combined(spread, 0.1765, 0.0732)
        assert crp == pytest.approx(0.0482, abs=HALF_BP)

    @pytest.mark.book
    def test_petrobras_three_approaches(self):
        # Ch. 7 (pp. 253-255): beta 0.80, T-bond 3.5 %, mature premium 4.31 %,
        # Brazil country risk premium 4.82 %.
        args = (0.035, 0.80, 0.0431, 0.0482)
        same = rates.country_risk_cost_of_equity(*args)
        assert same == pytest.approx(0.1177, abs=HALF_BP)
        scaled = rates.country_risk_cost_of_equity(*args, beta_scaled=True)
        assert scaled == pytest.approx(0.1080, abs=HALF_BP)
        lam = rates.country_risk_cost_of_equity(*args, country_lambda=0.50)
        assert lam == pytest.approx(0.0936, abs=HALF_BP)

    @pytest.mark.book
    def test_petrobras_lambda_footnote(self):
        # Ch. 7, footnote 1 (p. 255): 20 % local revenues vs 80 % for the
        # average Brazilian firm -> lambda = 0.25.
        assert rates.country_risk_lambda(0.20, 0.80) == pytest.approx(0.25)

    @given(
        st.floats(0.0, 0.1),
        st.floats(0.0, 3.0),
        st.floats(0.0, 0.1),
        st.floats(0.0, 0.15),
    )
    def test_cost_of_equity_identities(self, rf, beta, erp, crp):
        base = capm_cost_of_equity(rf, beta, erp)
        assert rates.country_risk_cost_of_equity(rf, beta, erp, 0.0) == pytest.approx(
            base
        )
        assert rates.country_risk_cost_of_equity(
            rf, beta, erp, crp, country_lambda=1.0
        ) == pytest.approx(rates.country_risk_cost_of_equity(rf, beta, erp, crp))
        assert rates.country_risk_cost_of_equity(
            rf, beta, erp, crp, beta_scaled=True
        ) == pytest.approx(
            rates.country_risk_cost_of_equity(rf, beta, erp, crp, country_lambda=beta)
        )

    def test_conflicting_exposure_options(self):
        with pytest.raises(ValueError, match="not both"):
            rates.country_risk_cost_of_equity(
                0.035, 0.8, 0.0431, 0.0482, country_lambda=0.5, beta_scaled=True
            )

    def test_cost_of_equity_series_and_broadcasting(self):
        betas = pd.Series({"Petrobras": 0.8, "Vale": 1.1})
        out = rates.country_risk_cost_of_equity(0.035, betas, 0.0431, 0.0482)
        assert list(out.index) == ["Petrobras", "Vale"]
        grid = rates.country_risk_cost_of_equity(
            0.035, 0.8, 0.0431, 0.0482, country_lambda=np.array([[0.0], [0.5], [1.0]])
        )
        assert grid.shape == (3, 1)
        assert grid[1, 0] == pytest.approx(0.0936, abs=HALF_BP)

    def test_aggregate_country_risk_premium(self):
        lambdas = pd.Series({"Brazil": 0.5, "India": 0.2})
        premiums = pd.Series({"Brazil": 0.0482, "India": 0.036})
        out = rates.aggregate_country_risk_premium(lambdas, premiums)
        assert out == pytest.approx(0.5 * 0.0482 + 0.2 * 0.036)
        assert type(out) is float
        frame = pd.DataFrame(
            {"Brazil": [0.5, 1.0], "India": [0.2, 0.0]}, index=["Coca-Cola", "Ambev"]
        )
        by_firm = rates.aggregate_country_risk_premium(frame, premiums)
        assert list(by_firm.index) == ["Coca-Cola", "Ambev"]
        assert by_firm["Ambev"] == pytest.approx(0.0482)
        arr = rates.aggregate_country_risk_premium([[0.5, 0.2]], [0.0482, 0.036])
        assert arr.shape == (1,)

    @given(st.floats(0.0, 3.0), st.floats(0.0, 0.2))
    def test_single_country_aggregate(self, lam, crp):
        assert rates.aggregate_country_risk_premium([lam], [crp]) == pytest.approx(
            lam * crp
        )

    def test_country_premium_series_and_broadcasting(self):
        vols = pd.Series({"Indonesia": 0.35, "Mexico": 0.48})
        out = rates.country_risk_premium_relative_volatility(0.0431, vols, 0.20)
        assert list(out.index) == ["Indonesia", "Mexico"]
        grid = rates.country_risk_premium_combined(
            np.array([[0.01], [0.02]]), np.array([0.15, 0.1765]), 0.0732
        )
        assert grid.shape == (2, 2)
        assert grid[1, 1] == pytest.approx(0.0482, abs=HALF_BP)
        lam = rates.country_risk_lambda(np.array([0.2, 0.8]), 0.8)
        assert_allclose(lam, [0.25, 1.0])

    @given(st.floats(0.01, 0.1), st.floats(0.05, 0.6))
    def test_relative_volatility_identity(self, erp, vol):
        # A market as volatile as the mature market carries no country premium,
        # and the total premium is the mature premium times relative volatility.
        assert rates.country_risk_premium_relative_volatility(
            erp, vol, vol
        ) == pytest.approx(0.0, abs=1e-12)
        crp = rates.country_risk_premium_relative_volatility(erp, vol, 0.2)
        assert rates.total_equity_risk_premium(erp, crp) == pytest.approx(
            erp * rates.relative_volatility(vol, 0.2)
        )

    @pytest.mark.parametrize(
        ("func", "args", "match"),
        [
            (rates.relative_volatility, (0.35, 0.0), "mature_market_volatility"),
            (rates.relative_volatility, (-0.1, 0.2), "volatility"),
            (
                rates.country_risk_premium_relative_volatility,
                (0.0431, 0.35, -0.2),
                "mature_market_volatility",
            ),
            (rates.country_risk_premium_combined, (0.02, 0.1765, 0.0), "bond"),
            (rates.country_risk_premium_combined, (0.02, -0.1, 0.07), "equity"),
            (rates.country_risk_lambda, (0.2, 0.0), "average_local_revenue_share"),
            (rates.country_risk_lambda, (1.2, 0.8), "between 0 and 1"),
        ],
    )
    def test_invalid_inputs_under_policies(self, func, args, match):
        with pytest.raises(ValueError, match=match):
            func(*args)
        with iv.config_context(invalid="nan"):
            assert np.isnan(func(*args))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(func(*args))

    def test_negative_lambda_invalid(self):
        with pytest.raises(ValueError, match="country_lambda"):
            rates.country_risk_cost_of_equity(
                0.035, 0.8, 0.0431, 0.0482, country_lambda=-1
            )
        with iv.config_context(invalid="nan"):
            out = rates.country_risk_cost_of_equity(
                0.035, 0.8, 0.0431, 0.0482, country_lambda=[0.5, -1.0]
            )
        assert out[0] == pytest.approx(0.0936, abs=HALF_BP) and np.isnan(out[1])


# ---------------------------------------------------------------------------
# Default spreads on bonds
# ---------------------------------------------------------------------------


class TestDefaultSpreads:
    @pytest.mark.book
    def test_peru_dollar_bond_spread(self):
        # Ch. 7 (p. 248): Peru's dollar bond yields 5.2 %, the T-bond 3.5 %,
        # spread 1.7 %.
        assert rates.average_default_spread([0.052], 0.035) == pytest.approx(0.017)

    def test_volume_weighted_average(self):
        out = rates.average_default_spread([0.05, 0.06], 0.035, weights=[3.0, 1.0])
        assert out == pytest.approx(0.0525 - 0.035)
        series = pd.Series({"bond A": 0.05, "bond B": 0.06})
        assert rates.average_default_spread(series, 0.035) == pytest.approx(0.02)

    def test_average_spread_errors(self):
        with pytest.raises(ValueError, match="same length"):
            rates.average_default_spread([0.05, 0.06], 0.035, weights=[1.0])
        with pytest.raises(ValueError, match="at least one"):
            rates.average_default_spread([], 0.035)
        with pytest.raises(ValueError, match="weights"):
            rates.average_default_spread([0.05, 0.06], 0.035, weights=[1.0, -1.0])
        with iv.config_context(invalid="nan"):
            out = rates.average_default_spread([0.05], 0.035, weights=[0.0])
        assert np.isnan(out)

    def test_current_yield(self):
        assert rates.current_yield(50.0, 1000.0) == pytest.approx(0.05)
        out = rates.current_yield(pd.Series({"a": 60.0, "b": 40.0}), 800.0)
        assert list(out.index) == ["a", "b"]
        with pytest.raises(ValueError, match="price"):
            rates.current_yield(50.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(rates.current_yield(50.0, -10.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            rates.current_yield(50.0, 0.0)
