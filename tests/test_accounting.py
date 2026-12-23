from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import accounting as acc
from investval import cost_of_capital as cc
from investval import tvm
from investval.exceptions import InvalidInputWarning

# Amgen R&D expenses, $ million, oldest first: years -10, ..., -1 and the
# current year 2008 (book illustration 9.2 lists them newest first).
AMGEN_RD = [
    663.0,
    823.0,
    845.0,
    864.0,
    1117.0,
    1655.0,
    2028.0,
    2314.0,
    3366.0,
    3266.0,
    3030.0,
]

GAP_COMMITMENTS = [997.0, 841.0, 710.0, 602.0, 483.0]

money = st.floats(min_value=1.0, max_value=1e5, allow_nan=False)
rates = st.floats(min_value=0.0, max_value=0.5, allow_nan=False)


# ---------------------------------------------------------------------------
# Profitability (ch. 3)
# ---------------------------------------------------------------------------
class TestReturnOnCapital:
    @pytest.mark.book
    def test_boeing_home_depot(self):
        # Book, illustration 3.4 (p. 81), 1998. After-tax operating income is
        # EBIT of illustration 3.3 (1720 and 2661) at the 35 % tax rate the
        # book states on p. 84: 1720 x 0.65 = 1118.
        assert acc.return_on_capital(1720.0, 0.35, 19807.0) == pytest.approx(
            0.0564, abs=5e-5
        )
        assert acc.return_on_capital(1720.0, 0.35, 19548.0) == pytest.approx(
            0.0572, abs=5e-5
        )
        assert acc.return_on_capital(2661.0, 0.35, 8525.0) == pytest.approx(
            0.2029, abs=5e-5
        )
        assert acc.return_on_capital(2661.0, 0.35, 9423.0) == pytest.approx(
            0.1836, abs=5e-5
        )

    def test_pre_tax_with_zero_tax_rate(self):
        # Book, illustration 9.2 (p. 341): pre-tax return on capital of Amgen.
        assert acc.return_on_capital(5594.0, 0.0, 21985.0) == pytest.approx(
            0.2544, abs=5e-5
        )

    def test_invested_capital(self):
        assert acc.invested_capital(300.0, 600.0, 100.0) == pytest.approx(800.0)

    def test_return_on_assets(self):
        assert acc.return_on_assets(100.0, 0.30, 1000.0) == pytest.approx(0.07)
        assert acc.return_on_assets(100.0, 0.0, 1000.0) == pytest.approx(0.10)

    @given(money, rates, money, money)
    def test_margin_times_turnover(self, ebit, t, revenue, capital):
        # Book, ch. 3 (p. 82): ROC = after-tax operating margin x turnover.
        margin = acc.after_tax_operating_margin(ebit, t, revenue)
        turnover = acc.capital_turnover(revenue, capital)
        assert margin * turnover == pytest.approx(
            acc.return_on_capital(ebit, t, capital), rel=1e-12
        )


class TestReturnOnEquity:
    @pytest.mark.book
    def test_boeing_home_depot(self):
        # Book, illustration 3.5 (p. 83), 1998: beginning and average equity.
        assert acc.return_on_equity(1120.0, 12953.0) == pytest.approx(0.0865, abs=5e-5)
        assert acc.return_on_equity(1120.0, 12635.0) == pytest.approx(0.0886, abs=5e-5)
        assert acc.return_on_equity(1614.0, 7214.0) == pytest.approx(0.2237, abs=5e-5)
        assert acc.return_on_equity(1614.0, 7977.0) == pytest.approx(0.2023, abs=5e-5)

    @pytest.mark.book
    def test_boeing_decomposition(self):
        # Book, illustration 3.5 (p. 83), second table: ROC 5.82 %, D/E
        # 35.18 %, after-tax book interest rate i(1 - t) 4.22 %, tax rate 35 %.
        out = acc.roe_from_roc(0.0582, 0.3518, 0.0422 / 0.65, 0.35)
        assert out == pytest.approx(0.0638, abs=5e-5)

    @pytest.mark.book
    def test_home_depot_decomposition(self):
        # Book, illustration 3.5 (p. 83): 16.37 %, 48.37 %, 4.06 % -> 22.33 %.
        # The book computes from unrounded components; the printed ones give
        # 22.324 %, so the tolerance allows for that rounding.
        out = acc.roe_from_roc(0.1637, 0.4837, 0.0406 / 0.65, 0.35)
        assert out == pytest.approx(0.2233, rel=5e-4)

    @given(money, money, money, st.floats(0.0, 0.2), rates)
    def test_leverage_identity(self, ebit, debt, equity, i, t):
        # Book, ch. 3, footnote on p. 83: ROC + D/E [ROC - i(1 - t)] = NI / E
        # when ROC is measured on debt plus equity.
        roc = ebit * (1 - t) / (debt + equity)
        net_income = (ebit - i * debt) * (1 - t)
        out = acc.roe_from_roc(roc, debt / equity, i, t)
        assert out == pytest.approx(net_income / equity, rel=1e-9, abs=1e-9)

    def test_no_leverage_roe_equals_roc(self):
        assert acc.roe_from_roc(0.12, 0.0, 0.05, 0.3) == pytest.approx(0.12)


class TestDecomposeROE:
    @given(money, rates, money, money, money, st.floats(0.0, 0.2))
    def test_identities(self, ebit, t, revenue, debt, equity, i):
        res = acc.decompose_roe(ebit, t, revenue, debt, equity, i * debt)
        net_income = (ebit - i * debt) * (1 - t)
        assert res.roe == pytest.approx(net_income / equity, rel=1e-9, abs=1e-9)
        assert res.roc == pytest.approx(
            res.after_tax_operating_margin * res.capital_turnover, rel=1e-12
        )
        assert res.roe == pytest.approx(res.roc + res.leverage_effect, rel=1e-12)
        assert res.debt_to_equity == pytest.approx(debt / equity)
        assert res.after_tax_interest_rate == pytest.approx(i * (1 - t), abs=1e-12)

    def test_values(self):
        res = acc.decompose_roe(200.0, 0.25, 1000.0, 400.0, 600.0, 24.0, cash=0.0)
        assert res.after_tax_operating_margin == pytest.approx(0.15)
        assert res.capital_turnover == pytest.approx(1.0)
        assert res.roc == pytest.approx(0.15)
        assert res.after_tax_interest_rate == pytest.approx(0.045)
        assert res.leverage_effect == pytest.approx(400 / 600 * (0.15 - 0.045))
        assert res.roe == pytest.approx((200 - 24) * 0.75 / 600)

    def test_cash_reduces_invested_capital(self):
        res = acc.decompose_roe(200.0, 0.25, 1000.0, 400.0, 600.0, 24.0, cash=200.0)
        assert res.capital_turnover == pytest.approx(1000 / 800)
        assert res.roc == pytest.approx(150 / 800)

    def test_no_debt(self):
        res = acc.decompose_roe(100.0, 0.3, 500.0, 0.0, 700.0, 0.0)
        assert res.leverage_effect == 0.0
        assert res.roe == pytest.approx(res.roc)
        assert np.isnan(res.after_tax_interest_rate)

    def test_series(self):
        firms = ["a", "b"]
        res = acc.decompose_roe(
            pd.Series([100.0, 200.0], index=firms), 0.3, 1000.0, 300.0, 700.0, 15.0
        )
        assert list(res.roe.index) == firms
        assert isinstance(res.leverage_effect, pd.Series)

    def test_invalid_equity(self):
        with pytest.raises(ValueError, match="equity"):
            acc.decompose_roe(100.0, 0.3, 500.0, 100.0, 0.0, 5.0)
        with iv.config_context(invalid="nan"):
            res = acc.decompose_roe(
                100.0, 0.3, 500.0, 100.0, np.array([700.0, -1.0]), 5.0
            )
        assert np.isnan(res.roe[1]) and np.isfinite(res.roe[0])


# ---------------------------------------------------------------------------
# Liquidity, turnover and coverage (ch. 3)
# ---------------------------------------------------------------------------
class TestLiquidity:
    def test_coca_cola_review_question(self):
        # Book, ch. 3 review question 4 (pp. 95-97), Coca-Cola in December
        # 1998; the book prints no answer.
        assert acc.net_working_capital(6380.0, 8640.0) == pytest.approx(-2260.0)
        assert acc.current_ratio(6380.0, 8640.0) == pytest.approx(6380 / 8640)
        assert acc.quick_ratio(1648.0 + 1049.0, 8640.0) == pytest.approx(2697 / 8640)

    @given(money, money, st.floats(0.0, 1e4))
    def test_equal_increase_moves_ratio_towards_one(self, ca, cl, x):
        # Book, ch. 3 footnote on p. 87: equal increases in current assets and
        # current liabilities lower a current ratio above one and raise a
        # current ratio below one.
        before = acc.current_ratio(ca, cl)
        after = acc.current_ratio(ca + x, cl + x)
        assert abs(after - 1.0) <= abs(before - 1.0) + 1e-12


class TestTurnover:
    def test_values(self):
        assert acc.receivables_turnover(1000.0, 125.0) == pytest.approx(8.0)
        assert acc.inventory_turnover(600.0, 150.0) == pytest.approx(4.0)
        assert acc.payables_turnover(650.0, 100.0) == pytest.approx(6.5)
        assert acc.turnover_days(8.0) == pytest.approx(365 / 8)
        assert acc.turnover_days(8.0, days_in_year=360.0) == pytest.approx(45.0)

    def test_required_financing_period(self):
        # Book, ch. 3 (p. 88): days receivable + days inventory - days payable.
        assert acc.required_financing_period(45.0, 90.0, 30.0) == pytest.approx(105.0)

    def test_days_in_year_must_be_positive(self):
        with pytest.raises(ValueError, match="days_in_year"):
            acc.turnover_days(8.0, days_in_year=0.0)


class TestCoverage:
    @pytest.mark.book
    def test_boeing_home_depot(self):
        # Book, illustration 3.6 (p. 90), 1998. Interest coverage and the
        # fixed charges coverage ratio, (EBIT + lease) / (interest + lease),
        # are computed by investval.cost_of_capital.interest_coverage_ratio.
        assert cc.interest_coverage_ratio(1720.0, 453.0) == pytest.approx(
            3.80, abs=0.005
        )
        assert cc.interest_coverage_ratio(2661.0, 37.0) == pytest.approx(
            71.92, abs=0.005
        )
        assert cc.interest_coverage_ratio(
            1720.0, 453.0, lease_expense=215.0
        ) == pytest.approx(2.90, abs=0.005)
        assert cc.interest_coverage_ratio(
            2661.0, 37.0, lease_expense=290.0
        ) == pytest.approx(9.02, abs=0.005)
        assert acc.cash_fixed_charge_coverage_ratio(3341.0, 668.0) == pytest.approx(
            5.00, abs=0.005
        )
        assert acc.cash_fixed_charge_coverage_ratio(3034.0, 327.0) == pytest.approx(
            9.28, abs=0.005
        )
        assert acc.cash_flow_to_capex_ratio(2161.0, 1584.0) == pytest.approx(
            1.36, abs=0.005
        )
        assert acc.cash_flow_to_capex_ratio(1662.0, 2059.0) == pytest.approx(
            0.81, abs=0.005
        )

    def test_zero_denominator_gives_infinite_ratio(self):
        assert np.isinf(acc.cash_fixed_charge_coverage_ratio(10.0, 0.0))
        assert np.isinf(acc.cash_flow_to_capex_ratio(10.0, 0.0))


class TestDebtRatios:
    @pytest.mark.book
    @pytest.mark.parametrize(
        ("long_term", "short_term", "equity", "expected"),
        [
            (6103.0, 869.0, 12316.0, (0.4955, 0.3313, 0.5661, 0.3615)),
            (1566.0, 14.0, 8740.0, (0.1792, 0.1520, 0.1808, 0.1531)),
        ],
        ids=["boeing", "home_depot"],
    )
    def test_book_value_ratios(self, long_term, short_term, equity, expected):
        # Book, illustration 3.7 (p. 92): book-value debt ratios, computed with
        # the ratio functions of investval.cost_of_capital fed book values.
        debt = long_term + short_term
        assert cc.debt_to_equity_ratio(long_term, equity) == pytest.approx(
            expected[0], abs=5e-5
        )
        assert cc.debt_to_capital_ratio(long_term, equity) == pytest.approx(
            expected[1], abs=5e-5
        )
        assert cc.debt_to_equity_ratio(debt, equity) == pytest.approx(
            expected[2], abs=5e-5
        )
        assert cc.debt_to_capital_ratio(debt, equity) == pytest.approx(
            expected[3], abs=5e-5
        )
        # Book, ch. 3 (p. 91): D/E = (D/C) / (1 - D/C).
        assert acc.debt_to_equity_from_debt_to_capital(
            cc.debt_to_capital_ratio(debt, equity)
        ) == pytest.approx(cc.debt_to_equity_ratio(debt, equity))

    @given(st.floats(0.0, 0.99))
    def test_round_trip(self, debt_to_capital):
        de = acc.debt_to_equity_from_debt_to_capital(debt_to_capital)
        back = acc.debt_to_capital_from_debt_to_equity(de)
        assert back == pytest.approx(debt_to_capital, abs=1e-12)


class TestBookEquity:
    def test_seasaw_toys_review_question(self):
        # Book, ch. 3 review question 10 (pp. 98-99), no printed answer: book
        # equity of $1.5 billion, 10 million shares bought back at $40, net
        # income $150 million, dividends $50 million.
        end = acc.ending_book_equity(1500.0, 150.0, 50.0, stock_buybacks=10.0 * 40.0)
        assert end == pytest.approx(1200.0)
        assert acc.return_on_equity(150.0, 1500.0) == pytest.approx(0.10)
        assert acc.return_on_equity(150.0, (1500.0 + end) / 2) == pytest.approx(
            150.0 / 1350.0
        )

    def test_stock_issued(self):
        assert acc.ending_book_equity(
            100.0, 10.0, 4.0, stock_issued=20.0
        ) == pytest.approx(126.0)


class TestLifoToFifo:
    def test_values(self):
        assert acc.fifo_inventory(100.0, 20.0) == pytest.approx(120.0)
        assert acc.fifo_cost_of_goods_sold(500.0, 15.0, 20.0) == pytest.approx(495.0)

    @given(money, st.floats(0.0, 1e3), st.floats(0.0, 1e3))
    def test_earnings_differ_by_change_in_reserve(self, cogs, r0, r1):
        lifo_profit = 1e6 - cogs
        fifo_profit = 1e6 - acc.fifo_cost_of_goods_sold(cogs, r0, r1)
        assert fifo_profit - lifo_profit == pytest.approx(r1 - r0, abs=1e-6)


class TestIsCapitalLease:
    def test_each_criterion(self):
        # Book, ch. 3 (p. 71): any one of the four FASB conditions.
        assert acc.is_capital_lease(8.0, 10.0, 50.0, 100.0) is True  # 80 % of life
        assert acc.is_capital_lease(7.0, 10.0, 50.0, 100.0) is False
        assert acc.is_capital_lease(5.0, 10.0, 95.0, 100.0) is True  # PV > 90 %
        assert acc.is_capital_lease(5.0, 10.0, 90.0, 100.0) is False
        assert acc.is_capital_lease(1.0, 10.0, 1.0, 100.0, transfers_ownership=True)
        assert acc.is_capital_lease(1.0, 10.0, 1.0, 100.0, bargain_purchase_option=True)

    def test_custom_thresholds(self):
        assert acc.is_capital_lease(7.0, 10.0, 50.0, 100.0, term_threshold=0.6)
        assert acc.is_capital_lease(1.0, 10.0, 50.0, 100.0, value_threshold=0.4)

    def test_vectorised(self):
        out = acc.is_capital_lease(np.array([5.0, 9.0]), 10.0, 10.0, 100.0)
        assert out.dtype == bool
        assert out.tolist() == [False, True]
        s = acc.is_capital_lease(
            pd.Series([9.0, 1.0], index=["x", "y"]), 10.0, 1.0, 9.0
        )
        assert list(s.index) == ["x", "y"] and s.tolist() == [True, False]


class TestCrossHoldingCategory:
    @pytest.mark.parametrize(
        ("share", "expected"),
        [
            (0.05, "minority passive"),
            (0.1999, "minority passive"),
            (0.20, "minority active"),
            (0.50, "minority active"),
            (0.60, "majority active"),
            (1.0, "majority active"),
        ],
    )
    def test_categories(self, share, expected):
        # Book, ch. 3 (pp. 63-64): below 20 %, 20-50 % and above 50 % (firm A
        # owning 60 % of firm B consolidates it).
        assert acc.cross_holding_category(share) == expected

    def test_series_and_array(self):
        s = acc.cross_holding_category(pd.Series([0.1, 0.7], index=["x", "y"]))
        assert list(s.index) == ["x", "y"]
        assert s.tolist() == ["minority passive", "majority active"]
        arr = acc.cross_holding_category([0.1, 0.3])
        assert arr.tolist() == ["minority passive", "minority active"]

    def test_invalid_share(self):
        with pytest.raises(ValueError, match="ownership"):
            acc.cross_holding_category(1.2)
        with iv.config_context(invalid="nan"):
            out = acc.cross_holding_category([0.1, -0.1, np.nan])
        assert out[0] == "minority passive"
        assert out[1] is None and out[2] is None


# ---------------------------------------------------------------------------
# Earnings (ch. 9)
# ---------------------------------------------------------------------------
class TestTrailingTwelveMonths:
    @pytest.mark.book
    def test_apple(self):
        # Book, illustration 9.1 (p. 336): Apple, April 2011.
        items = ["revenue", "operating_income", "rd_expense", "net_income"]
        annual = pd.Series([65225.0, 18385.0, 1782.0, 14013.0], index=items)
        prior = pd.Series([29182.0, 3332.0, 824.0, 6452.0], index=items)
        current = pd.Series([51408.0, 4815.0, 1156.0, 11191.0], index=items)
        out = acc.trailing_twelve_months(annual, prior, current)
        assert list(out.index) == items
        assert_allclose(out.to_numpy(), [87451.0, 19868.0, 2114.0, 18752.0])


class TestCapitalizeExpenses:
    @pytest.mark.book
    def test_amgen(self):
        # Book, illustration 9.2 (pp. 340-341): ten-year amortizable life.
        res = acc.capitalize_rd(AMGEN_RD, 10, ebit=5594.0, net_income=4196.0)
        assert res.asset_value == pytest.approx(13283.60, abs=0.005)
        assert res.amortization == pytest.approx(1694.10, abs=0.005)
        assert res.current_expense == 3030.0
        # The book uses the amortization rounded to $1694 million.
        assert res.adjusted_ebit == pytest.approx(6930.0, abs=0.5)
        assert res.adjusted_net_income == pytest.approx(5532.0, abs=0.5)
        # Research asset at the end of 2007 (p. 341).
        assert res.prior_asset_value == pytest.approx(11948.0, abs=0.5)

    @pytest.mark.book
    def test_amgen_schedule(self):
        # Book, illustration 9.2 (pp. 340-341), table rows newest first.
        sched = acc.capitalize_rd(AMGEN_RD, 10).schedule
        assert list(sched.columns) == [
            "expense",
            "unamortized_fraction",
            "unamortized_value",
            "amortization",
        ]
        assert list(sched.index) == list(range(-10, 1))
        newest_first = sched.iloc[::-1]
        assert_allclose(
            newest_first["unamortized_fraction"], np.arange(10, -1, -1) / 10
        )
        assert_allclose(
            newest_first["unamortized_value"],
            [
                3030.0,
                2939.4,
                2692.8,
                1619.8,
                1216.8,
                827.5,
                446.8,
                259.2,
                169.0,
                82.3,
                0.0,
            ],
            atol=0.005,
        )
        assert_allclose(
            newest_first["amortization"],
            [0.0, 326.6, 336.6, 231.4, 202.8, 165.5, 111.7, 86.4, 84.5, 82.3, 66.3],
            atol=0.005,
        )

    @pytest.mark.book
    def test_amgen_returns(self):
        # Book, illustration 9.2 (p. 341): returns on book values at the end
        # of 2007, before and after adding the research asset.
        res = acc.capitalize_rd(AMGEN_RD, 10, ebit=5594.0, net_income=4196.0)
        assert acc.return_on_equity(4196.0, 17869.0) == pytest.approx(0.2348, abs=5e-5)
        assert acc.return_on_equity(
            res.adjusted_net_income, 17869.0 + res.prior_asset_value
        ) == pytest.approx(0.1855, abs=5e-5)
        assert acc.return_on_capital(5594.0, 0.0, 21985.0) == pytest.approx(
            0.2544, abs=5e-5
        )
        # The book adds $21 985 + $11 948 million and prints $33 843 million
        # (the sum is 33 933), hence its pre-tax return of 6930 / 33 843 =
        # 20.48 %. On the correct capital the return is 20.42 %.
        adjusted_capital = 21985.0 + res.prior_asset_value
        assert adjusted_capital == pytest.approx(33933.0, abs=0.5)
        assert acc.return_on_capital(
            res.adjusted_ebit, 0.0, adjusted_capital
        ) == pytest.approx(0.2042, abs=5e-5)

    @pytest.mark.book
    def test_cyber_health_consulting(self):
        # Book, illustration 9.4 (pp. 343-344): recruitment and training costs
        # amortized over four years.
        res = acc.capitalize_expenses(
            [8.30, 9.10, 10.40, 12.00, 14.00], 4, ebit=51.5, net_income=23.0
        )
        # The asset is 30.475, printed half-up as 30.48; in binary floating
        # point the sum is 30.47499..., a hair beyond half a unit, hence the
        # 1e-9 allowance.
        assert res.asset_value == pytest.approx(30.48, abs=0.005 + 1e-9)
        assert res.amortization == pytest.approx(9.95, abs=0.005)
        assert res.adjusted_ebit == pytest.approx(55.55, abs=0.005)
        assert res.adjusted_net_income == pytest.approx(27.05, abs=0.005)

    @pytest.mark.book
    def test_cisco(self):
        # Book, illustration 10.6 (p. 377): five-year life.
        res = acc.capitalize_rd([89.0, 211.0, 399.0, 698.0, 1026.0, 1594.0], 5)
        assert res.asset_value == pytest.approx(3035.40, abs=0.005)
        assert res.amortization == pytest.approx(484.60, abs=0.005)
        assert res.adjusted_ebit is None
        assert res.adjusted_net_income is None

    def test_zif_software_review_question(self):
        # Book, ch. 9 review question 4 (p. 359), no printed answer.
        rd = pd.Series([50.0, 60.0, 70.0, 80.0, 90.0, 100.0], index=range(2019, 2025))
        res = acc.capitalize_rd(rd, 5, ebit=100.0)
        assert res.asset_value == pytest.approx(100 + 72 + 48 + 28 + 12)
        assert res.amortization == pytest.approx(70.0)
        assert res.adjustment == pytest.approx(30.0)
        assert res.adjusted_ebit == pytest.approx(130.0)
        assert list(res.schedule.index) == list(range(2019, 2025))

    @given(st.integers(1, 15), money)
    def test_constant_expense_steady_state(self, life, expense):
        res = acc.capitalize_expenses([expense] * (life + 1), life, ebit=500.0)
        assert res.amortization == pytest.approx(expense)
        assert res.asset_value == pytest.approx(expense * (life + 1) / 2)
        assert res.adjusted_ebit == pytest.approx(500.0)

    @given(st.integers(1, 10), st.lists(money, min_size=11, max_size=15))
    def test_asset_rolls_forward(self, life, expenses):
        # Like a fixed asset: closing = opening + expense - amortization.
        res = acc.capitalize_expenses(expenses, life)
        assert res.asset_value == pytest.approx(
            res.prior_asset_value + res.current_expense - res.amortization
        )

    def test_longer_history_uses_last_years(self):
        long = acc.capitalize_rd([999.0, 999.0, *AMGEN_RD], 10)
        short = acc.capitalize_rd(AMGEN_RD, 10)
        assert long.asset_value == pytest.approx(short.asset_value)
        assert len(long.schedule) == 11

    def test_too_short_history(self):
        with pytest.raises(ValueError, match="at least 11"):
            acc.capitalize_rd(AMGEN_RD[1:], 10)

    @pytest.mark.parametrize("life", [0, -2])
    def test_life_must_be_positive(self, life):
        with pytest.raises(ValueError, match="amortizable_life"):
            acc.capitalize_expenses([1.0, 2.0, 3.0], life)

    def test_life_must_be_integer(self):
        with pytest.raises(TypeError, match="amortizable_life"):
            acc.capitalize_expenses([1.0, 2.0, 3.0], 2.5)

    def test_expenses_must_be_one_dimensional(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            acc.capitalize_expenses(np.ones((3, 3)), 2)

    def test_result_summary(self):
        res = acc.capitalize_rd(AMGEN_RD, 10)
        assert "asset_value" in res.summary()
        assert res.to_series()["amortization"] == pytest.approx(1694.1)


class TestOperatingLeases:
    @pytest.mark.book
    def test_gap(self):
        # Book, illustration 9.5 (pp. 345-346): Gap, 2011.
        res = acc.capitalize_operating_leases(
            GAP_COMMITMENTS, 0.055, thereafter=1483.0, lease_expense=1129.0, ebit=1968.0
        )
        # $1483 / $727 million = 2.04, rounded to two years.
        assert res.thereafter_years == 2
        # The book prints $741.40 a year but discounts $741.50 = 1483 / 2:
        # its present value of the two payments, $1047.50, requires 741.50.
        assert res.thereafter_payment == pytest.approx(741.50)
        pv = res.schedule["present_value"]
        assert_allclose(
            pv.iloc[:5], [945.02, 755.60, 604.65, 485.94, 369.56], atol=0.005
        )
        assert pv.iloc[5:].sum() == pytest.approx(1047.50, abs=0.005)
        assert res.debt_value == pytest.approx(4208.28, abs=0.005)
        # The Gap has no interest-bearing debt: adjusted debt = 0 + 4208.
        assert 0.0 + res.debt_value == pytest.approx(4208.0, abs=0.5)
        assert res.lease_life == 7
        assert res.depreciation == pytest.approx(601.0, abs=0.5)
        assert res.adjusted_ebit == pytest.approx(2496.0, abs=0.5)
        # The book multiplies $4202 million (a typo for 4208) by 5.5 %; both
        # products round to the printed $2199 million.
        assert res.imputed_interest == pytest.approx(res.debt_value * 0.055)
        assert res.adjusted_ebit_approximate == pytest.approx(2199.0, abs=0.5)

    def test_schedule_layout(self):
        res = acc.capitalize_operating_leases(GAP_COMMITMENTS, 0.055, thereafter=1483.0)
        sched = res.schedule
        assert list(sched.index) == list(range(1, 8))
        assert list(sched.columns) == ["commitment", "discount_factor", "present_value"]
        assert_allclose(sched["commitment"].iloc[5:], [741.5, 741.5])
        assert res.adjusted_ebit is None and res.adjusted_ebit_approximate is None

    def test_explicit_thereafter_years(self):
        res = acc.capitalize_operating_leases(
            GAP_COMMITMENTS, 0.055, thereafter=1483.0, thereafter_years=3
        )
        assert res.lease_life == 8
        assert res.thereafter_payment == pytest.approx(1483.0 / 3)

    def test_small_lump_sum_spread_over_one_year(self):
        res = acc.capitalize_operating_leases([100.0, 100.0], 0.05, thereafter=20.0)
        assert res.thereafter_years == 1

    def test_derra_foods_review_question(self):
        # Book, ch. 9 review question 1 (p. 358), no printed answer: years 6-10
        # at $75 million a year are equal annual payments.
        res = acc.capitalize_operating_leases(
            [90.0, 90.0, 85.0, 80.0, 80.0], 0.07, thereafter=375.0, thereafter_years=5
        )
        expected = (
            tvm.present_value(
                np.array([90.0, 90.0, 85.0, 80.0, 80.0]), 0.07, np.arange(1, 6)
            ).sum()
            + tvm.annuity_present_value(75.0, 0.07, 5) / 1.07**5
        )
        assert res.debt_value == pytest.approx(expected)

    @given(money, st.floats(0.01, 0.2), st.integers(1, 10), st.integers(0, 10))
    def test_level_commitments_are_an_annuity(self, payment, rate, n, k):
        res = acc.capitalize_operating_leases(
            [payment] * n, rate, thereafter=payment * k, thereafter_years=k or None
        )
        assert res.debt_value == pytest.approx(
            tvm.annuity_present_value(payment, rate, n + k), rel=1e-9
        )
        assert res.depreciation == pytest.approx(res.debt_value / (n + k))

    def test_series_commitments(self):
        commitments = pd.Series(GAP_COMMITMENTS, index=[2011, 2012, 2013, 2014, 2015])
        res = acc.capitalize_operating_leases(commitments, 0.055)
        assert list(res.schedule.index) == [2011, 2012, 2013, 2014, 2015]

    def test_empty_commitments(self):
        with pytest.raises(ValueError, match="commitments"):
            acc.capitalize_operating_leases([], 0.05)

    @pytest.mark.parametrize("years", [0, -1])
    def test_thereafter_years_positive(self, years):
        with pytest.raises(ValueError, match="thereafter_years"):
            acc.capitalize_operating_leases(
                [1.0], 0.05, thereafter=5.0, thereafter_years=years
            )

    def test_thereafter_years_integer(self):
        with pytest.raises(TypeError, match="thereafter_years"):
            acc.capitalize_operating_leases(
                [1.0], 0.05, thereafter=5.0, thereafter_years=1.5
            )

    def test_cannot_infer_thereafter_years(self):
        with pytest.raises(ValueError, match="thereafter_years"):
            acc.capitalize_operating_leases([0.0, 0.0], 0.05, thereafter=5.0)

    def test_negative_thereafter_policy(self):
        with pytest.raises(ValueError, match="thereafter"):
            acc.capitalize_operating_leases([1.0], 0.05, thereafter=-5.0)
        with iv.config_context(invalid="nan"):
            res = acc.capitalize_operating_leases(
                [1.0], 0.05, thereafter=-5.0, ebit=10.0, lease_expense=1.0
            )
        assert np.isnan(res.debt_value) and np.isnan(res.adjusted_ebit)
        assert res.schedule["present_value"].isna().all()

    def test_invalid_cost_of_debt(self):
        with pytest.raises(ValueError, match="cost_of_debt must be greater than -1"):
            acc.capitalize_operating_leases([1.0, 2.0], -1.0)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning, match="cost_of_debt") as record,
        ):
            res = acc.capitalize_operating_leases([1.0, 2.0], -1.5)
        assert len(record) == 1  # tvm does not warn a second time
        assert np.isnan(res.debt_value)
        with iv.config_context(invalid="nan"):
            res = acc.capitalize_operating_leases([1.0, 2.0], -1.5)
        assert np.isnan(res.debt_value)

    def test_negative_commitments(self):
        with pytest.raises(ValueError, match="commitments must be non-negative"):
            acc.capitalize_operating_leases([10.0, -5.0], 0.05)
        with iv.config_context(invalid="nan"):
            res = acc.capitalize_operating_leases([10.0, -5.0], 0.05)
        assert np.isnan(res.debt_value)

    def test_missing_or_infinite_thereafter(self):
        res = acc.capitalize_operating_leases([10.0, 10.0], 0.05, thereafter=np.nan)
        assert np.isnan(res.debt_value)
        with pytest.raises(ValueError, match="finite"):
            acc.capitalize_operating_leases([10.0], 0.05, thereafter=np.inf)
        with pytest.raises(TypeError, match="thereafter"):
            acc.capitalize_operating_leases([10.0], 0.05, thereafter=[5.0])
        with pytest.raises(TypeError, match="cost_of_debt"):
            acc.capitalize_operating_leases([10.0], [0.05, 0.06])

    def test_ebit_may_be_an_array(self):
        res = acc.capitalize_operating_leases(
            GAP_COMMITMENTS,
            0.055,
            thereafter=1483.0,
            lease_expense=1129.0,
            ebit=np.array([1968.0, 2068.0]),
        )
        assert res.adjusted_ebit.shape == (2,)
        assert res.adjusted_ebit[1] - res.adjusted_ebit[0] == pytest.approx(100.0)

    @pytest.mark.parametrize(
        ("index", "expected_tail"),
        [
            (
                pd.period_range("2011", periods=5, freq="Y"),
                list(pd.period_range("2016", periods=2, freq="Y")),
            ),
            (
                pd.date_range("2011-12-31", periods=5, freq="YE"),
                list(pd.date_range("2016-12-31", periods=2, freq="YE")),
            ),
            (pd.Index(["a", "b", "c", "d", "e"]), [6, 7]),
            (pd.Index([2015, 2014, 2013, 2012, 2011]), [6, 7]),
        ],
        ids=["period", "datetime", "strings", "descending"],
    )
    def test_schedule_labels_with_lump_sum(self, index, expected_tail):
        commitments = pd.Series(GAP_COMMITMENTS, index=index)
        res = acc.capitalize_operating_leases(commitments, 0.055, thereafter=1483.0)
        labels = list(res.schedule.index)
        assert len(labels) == 7 and len(set(labels)) == 7
        assert labels[-2:] == expected_tail


class TestNormalizedEarnings:
    @pytest.mark.book
    def test_xerox(self):
        # Book, illustration 9.6 (pp. 355-356): Xerox, 1999, 1998 and 1997.
        income = np.array([1424.0, 585.0, 1452.0])
        tax_rate = np.array([631.0, 207.0, 728.0]) / np.array([2036.0, 763.0, 2141.0])
        assert tax_rate[1] == pytest.approx(0.2713, abs=5e-5)
        other = np.array([297.0, 242.0, 98.0])
        # The book prints the three-year average as $212 million but uses the
        # unrounded 212.33 in its table.
        out = acc.normalized_earnings(
            income,
            tax_rate,
            one_time_charges=np.array([0.0, 1531.0 + 113.0, 0.0]),
            volatile_charges=other,
            normalized_charges=other.mean(),
            equity_income=np.array([68.0, 74.0, 127.0]),
            minority_interest=np.array([49.0, 45.0, 88.0]),
        )
        assert_allclose(out, [1463.0, 1776.0, 1338.0], atol=0.5)

    def test_periodic_charge_annualized(self):
        # Book, ch. 9 (p. 351): restructuring every three years averaging $1.5
        # billion reduces this year's operating income by $0.5 billion.
        out = acc.normalized_earnings(10.0, 0.0, normalized_charges=1.5 / 3)
        assert out == pytest.approx(9.5)

    def test_gain_is_a_negative_charge(self):
        out = acc.normalized_earnings(100.0, 0.4, one_time_charges=-50.0)
        assert out == pytest.approx(70.0)

    def test_no_adjustments_is_identity(self):
        assert acc.normalized_earnings(123.0, 0.3) == pytest.approx(123.0)


class TestNonOperatingIncome:
    """Book, ch. 9 (pp. 353-354): income from securities and minority holdings
    is left out of operating income and the assets valued separately. The
    arithmetic needs only investval.tvm."""

    @pytest.mark.book
    def test_marketable_securities(self):
        # $80 million of operating cash flow growing 5 % at a 10 % cost of
        # capital, plus $500 million of marketable securities.
        operating = tvm.growing_perpetuity_present_value(80.0 * 1.05, 0.10, 0.05)
        assert operating == pytest.approx(1680.0)
        assert operating + 500.0 == pytest.approx(2180.0)

    @pytest.mark.book
    def test_minority_holding(self):
        # Holding Inc.: $100 million growing 5 %, plus 10 % of Subsidiary Inc.
        # with $50 million growing 4 %, both at 10 %.
        holding = tvm.growing_perpetuity_present_value(100.0 * 1.05, 0.10, 0.05)
        subsidiary = tvm.growing_perpetuity_present_value(50.0 * 1.04, 0.10, 0.04)
        assert holding == pytest.approx(2100.0)
        assert subsidiary == pytest.approx(867.0, abs=0.5)
        assert holding + 0.10 * subsidiary == pytest.approx(2187.0, abs=0.5)
        assert acc.cross_holding_category(0.10) == "minority passive"


# ---------------------------------------------------------------------------
# Kinds: Series keep their labels, arrays broadcast, floats stay floats
# ---------------------------------------------------------------------------
FORMULAS = [
    (acc.return_on_assets, (100.0, 0.3, 1000.0)),
    (acc.return_on_capital, (100.0, 0.3, 800.0)),
    (acc.return_on_equity, (50.0, 400.0)),
    (acc.invested_capital, (300.0, 600.0, 100.0)),
    (acc.after_tax_operating_margin, (100.0, 0.3, 1000.0)),
    (acc.capital_turnover, (1000.0, 800.0)),
    (acc.roe_from_roc, (0.10, 0.5, 0.06, 0.3)),
    (acc.net_working_capital, (500.0, 300.0)),
    (acc.current_ratio, (500.0, 300.0)),
    (acc.quick_ratio, (200.0, 300.0)),
    (acc.receivables_turnover, (1000.0, 125.0)),
    (acc.inventory_turnover, (600.0, 150.0)),
    (acc.payables_turnover, (650.0, 100.0)),
    (acc.turnover_days, (8.0,)),
    (acc.required_financing_period, (45.0, 90.0, 30.0)),
    (acc.cash_fixed_charge_coverage_ratio, (3341.0, 668.0)),
    (acc.cash_flow_to_capex_ratio, (2161.0, 1584.0)),
    (acc.debt_to_equity_from_debt_to_capital, (0.3,)),
    (acc.debt_to_capital_from_debt_to_equity, (0.5,)),
    (acc.ending_book_equity, (1500.0, 150.0, 50.0)),
    (acc.fifo_inventory, (100.0, 20.0)),
    (acc.fifo_cost_of_goods_sold, (500.0, 15.0, 20.0)),
    (acc.trailing_twelve_months, (65225.0, 29182.0, 51408.0)),
    (acc.normalized_earnings, (585.0, 0.27)),
]
FORMULA_IDS = [f.__name__ for f, _ in FORMULAS]


@pytest.mark.parametrize(("func", "args"), FORMULAS, ids=FORMULA_IDS)
def test_float_in_float_out(func, args):
    assert type(func(*args)) is float


@pytest.mark.parametrize(("func", "args"), FORMULAS, ids=FORMULA_IDS)
def test_series_keeps_index(func, args):
    first = pd.Series([args[0], args[0] * 1.1], index=["x", "y"], name="item")
    out = func(first, *args[1:])
    assert isinstance(out, pd.Series)
    assert list(out.index) == ["x", "y"]
    assert out["y"] == pytest.approx(func(args[0] * 1.1, *args[1:]))


@pytest.mark.parametrize(("func", "args"), FORMULAS, ids=FORMULA_IDS)
def test_arrays_broadcast(func, args):
    first = np.array([[args[0]], [args[0] * 1.1]])
    if len(args) == 1:
        out = func(first)
        assert out.shape == (2, 1)
        assert out[1, 0] == pytest.approx(func(args[0] * 1.1))
        return
    second = np.array([args[1], args[1] * 1.1, args[1] * 1.2])
    out = func(first, second, *args[2:])
    assert out.shape == (2, 3)
    assert out[1, 2] == pytest.approx(func(args[0] * 1.1, args[1] * 1.2, *args[2:]))


# ---------------------------------------------------------------------------
# Invalid inputs: one test per domain check under each policy
# ---------------------------------------------------------------------------
DOMAIN_CHECKS = [
    (acc.return_on_assets, (100.0, 0.3, 1000.0), 2, 0.0, "total_assets"),
    (acc.return_on_capital, (100.0, 0.3, 800.0), 2, -1.0, "invested_capital"),
    (acc.return_on_equity, (50.0, 400.0), 1, 0.0, "equity"),
    (acc.after_tax_operating_margin, (100.0, 0.3, 1000.0), 2, 0.0, "revenue"),
    (acc.capital_turnover, (1000.0, 800.0), 1, 0.0, "invested_capital"),
    (acc.current_ratio, (500.0, 300.0), 1, 0.0, "current_liabilities"),
    (acc.quick_ratio, (200.0, 300.0), 1, -1.0, "current_liabilities"),
    (acc.receivables_turnover, (1000.0, 125.0), 1, 0.0, "receivables"),
    (acc.inventory_turnover, (600.0, 150.0), 1, 0.0, "inventory"),
    (acc.payables_turnover, (650.0, 100.0), 1, 0.0, "payables"),
    (acc.turnover_days, (8.0,), 0, 0.0, "turnover"),
    (acc.debt_to_equity_from_debt_to_capital, (0.3,), 0, 1.0, "debt_to_capital"),
    (acc.debt_to_equity_from_debt_to_capital, (0.3,), 0, -0.1, "debt_to_capital"),
    (acc.debt_to_capital_from_debt_to_equity, (0.5,), 0, -0.5, "debt_to_equity"),
]
CHECK_IDS = [f"{f.__name__}-{bad}" for f, _, _, bad, _ in DOMAIN_CHECKS]


def _with(args, position, value):
    out = list(args)
    out[position] = value
    return out


@pytest.mark.parametrize(
    ("func", "args", "position", "bad", "name"), DOMAIN_CHECKS, ids=CHECK_IDS
)
def test_invalid_raises(func, args, position, bad, name):
    with pytest.raises(ValueError, match=name):
        func(*_with(args, position, bad))


@pytest.mark.parametrize(
    ("func", "args", "position", "bad", "name"), DOMAIN_CHECKS, ids=CHECK_IDS
)
def test_invalid_nan_policy(func, args, position, bad, name):
    values = np.array([args[position], bad])
    with iv.config_context(invalid="nan"):
        out = func(*_with(args, position, values))
    assert out[0] == pytest.approx(func(*args))
    assert np.isnan(out[1])


@pytest.mark.parametrize(
    ("func", "args", "position", "bad", "name"), DOMAIN_CHECKS, ids=CHECK_IDS
)
def test_invalid_warn_policy(func, args, position, bad, name):
    with (
        iv.config_context(invalid="warn"),
        pytest.warns(InvalidInputWarning, match=name),
    ):
        out = func(*_with(args, position, bad))
    assert np.isnan(out)


# ---------------------------------------------------------------------------
# Labels, missing values and policies of the non-elementwise functions
# ---------------------------------------------------------------------------
class TestLabelsAndPolicies:
    def test_series_in_any_position_keeps_index_and_name(self):
        capital = pd.Series([800.0, 1000.0], index=["a", "b"], name="capital")
        out = acc.return_on_capital(100.0, 0.3, capital)
        assert list(out.index) == ["a", "b"] and out.name == "capital"
        assert out["b"] == pytest.approx(0.07)

    def test_misaligned_series_combine_by_label(self):
        ebit = pd.Series([100.0, 200.0], index=["a", "b"])
        capital = pd.Series([2000.0, 1000.0], index=["b", "a"])
        out = acc.return_on_capital(ebit, 0.0, capital)
        assert out["a"] == pytest.approx(0.1) and out["b"] == pytest.approx(0.1)

    def test_decompose_roe_fields_share_shape_and_labels(self):
        firms = ["a", "b"]
        equity = pd.Series([600.0, -1.0], index=firms)
        with iv.config_context(invalid="nan"):
            res = acc.decompose_roe(200.0, 0.25, 1000.0, 400.0, equity, 24.0)
        for value in res.to_dict().values():
            assert isinstance(value, pd.Series) and list(value.index) == firms
            assert np.isnan(value["b"])
        assert res.after_tax_operating_margin["a"] == pytest.approx(0.15)

    def test_decompose_roe_broadcasts_every_field(self):
        res = acc.decompose_roe(
            np.array([[100.0], [200.0]]),
            0.3,
            np.array([1000.0, 2000.0, 4000.0]),
            300.0,
            700.0,
            15.0,
        )
        assert {np.shape(v) for v in res.to_dict().values()} == {(2, 3)}

    def test_decompose_roe_no_debt_with_interest(self):
        res = acc.decompose_roe(100.0, 0.3, 500.0, 0.0, 700.0, 5.0)
        assert np.isnan(res.after_tax_interest_rate)

    @pytest.mark.parametrize(
        ("kwargs", "name"),
        [
            ({"revenue": 0.0}, "revenue"),
            ({"debt": 100.0, "equity": 50.0, "cash": 200.0}, "debt \\+ equity - cash"),
        ],
    )
    def test_decompose_roe_other_checks(self, kwargs, name):
        args = {
            "ebit": 100.0,
            "tax_rate": 0.3,
            "revenue": 500.0,
            "debt": 100.0,
            "equity": 700.0,
            "interest_expense": 5.0,
        }
        cash = kwargs.pop("cash", 0.0)
        args.update(kwargs)
        with pytest.raises(ValueError, match=name):
            acc.decompose_roe(**args, cash=cash)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = acc.decompose_roe(**args, cash=cash)
        assert np.isnan(res.roe)

    def test_cross_holding_category_kinds(self):
        s = acc.cross_holding_category(pd.Series([0.1, np.nan], index=["x", "y"]))
        assert s.dtype == object and s["y"] is None
        frame = pd.DataFrame({"2010": [0.1, 0.6], "2011": [0.3, 0.2]})
        out = acc.cross_holding_category(frame)
        assert isinstance(out, pd.DataFrame) and out.loc[1, "2010"] == "majority active"
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert acc.cross_holding_category(1.5) is None
        with pytest.raises(TypeError, match="ownership"):
            acc.cross_holding_category(["a lot"])

    def test_is_capital_lease_flags_align_by_label(self):
        terms = pd.Series([1.0, 1.0], index=["x", "y"])
        owns = pd.Series([True, False], index=["y", "x"])
        out = acc.is_capital_lease(terms, 10.0, 1.0, 100.0, transfers_ownership=owns)
        assert out.dtype == bool
        assert not out["x"] and out["y"]

    def test_is_capital_lease_missing_and_invalid(self):
        out = acc.is_capital_lease([8.0, np.nan], 10.0, 1.0, 100.0)
        assert out.dtype == object and out[0] is True and out[1] is None
        with pytest.raises(ValueError, match="asset_life"):
            acc.is_capital_lease(1.0, 0.0, 50.0, 100.0)
        with iv.config_context(invalid="nan"):
            out = acc.is_capital_lease(1.0, np.array([10.0, 0.0]), 50.0, 100.0)
        assert out[0] is False and out[1] is None
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert acc.is_capital_lease(1.0, 10.0, 50.0, -1.0) is None

    def test_negative_expenses(self):
        with pytest.raises(ValueError, match="expenses must be non-negative"):
            acc.capitalize_expenses([1.0, -2.0, 3.0], 2, ebit=10.0)
        with iv.config_context(invalid="nan"):
            res = acc.capitalize_expenses([1.0, -2.0, 3.0], 2, ebit=10.0)
        assert np.isnan(res.asset_value) and np.isnan(res.adjusted_ebit)
        assert res.schedule["expense"].tolist() == [1.0, -2.0, 3.0]

    def test_infinite_inputs_do_not_warn(self):
        # Warnings are errors in the test suite.
        assert np.isnan(acc.normalized_earnings(585.0, np.inf))
        res = acc.capitalize_expenses([np.inf, 2.0, 3.0], 2)
        assert np.isinf(res.prior_asset_value) or np.isnan(res.prior_asset_value)
        assert np.isnan(acc.return_on_capital(np.inf, 1.0, 100.0))
        assert np.isnan(acc.trailing_twelve_months(np.inf, np.inf, 1.0))

    def test_trailing_twelve_months_keywords(self):
        out = acc.trailing_twelve_months(
            100.0, prior_year_to_date=40.0, current_year_to_date=50.0
        )
        assert out == pytest.approx(110.0)
