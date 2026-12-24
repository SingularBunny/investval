from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.cost_of_capital import capm_cost_of_equity, wacc
from investval.dcf import (
    DCFResult,
    discount_cash_flows,
    distress_adjusted_value,
    terminal_value_from_earnings,
)
from investval.exceptions import InvalidInputWarning
from investval.growth import return_on_capital, revenue_projection, transition_path
from investval.negative_earnings import (
    DistressAdjustedResult,
    cost_of_capital_path,
    cumulative_probability_of_distress,
    delayed_transition_path,
    distress_equity_value,
    distress_sale_proceeds,
    fcff_distress_adjusted,
    load_default_probabilities,
    normalized_earnings_average,
    normalized_earnings_commodity_price,
    normalized_earnings_regression,
    normalized_earnings_scaled,
    probability_of_distress_from_bond_price,
    probability_of_distress_from_rating,
)
from investval.risk import FactorRegression

# Toyota, illustration 22.3, pp. 850-851 (Russian ed.): revenue and operating
# income in yen millions, fiscal years 1998-2008 and the 2009 estimate.
TOYOTA_REVENUE = np.array(
    [
        11_678_400,
        12_749_010,
        12_879_560,
        13_424_420,
        15_106_300,
        16_054_290,
        17_294_760,
        18_551_530,
        21_036_910,
        23_948_090,
        26_289_240,
        22_661_325,
    ],
    dtype=float,
)
TOYOTA_EBIT = np.array(
    [
        779_800,
        774_947,
        775_982,
        870_131,
        1_123_475,
        1_363_680,
        1_666_894,
        1_672_187,
        1_878_342,
        2_238_683,
        2_270_375,
        267_904,
    ],
    dtype=float,
)

# MGM Resorts, illustration 22.8, pp. 868-871 (Russian ed.).
MGM_GROWTH = [0.06, 0.20, 0.15, 0.15, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04]
MGM_REINVESTMENT_RATE = [
    -0.0591,
    0.0095,
    0.0374,
    0.0780,
    0.1295,
    0.1697,
    0.2080,
    0.2382,
    0.2552,
    0.2599,
]
# The cost of capital table as printed (p. 869): costs of equity, pre-tax
# costs of debt and debt ratios by year.
MGM_COST_OF_EQUITY = np.array([16.63] * 5 + [15.20, 13.78, 12.35, 10.93, 9.50]) / 100
MGM_COST_OF_DEBT = np.array([11.50] * 5 + [10.40, 10.13, 9.67, 8.75, 6.00]) / 100
MGM_DEBT_RATIO = np.array([59.70] * 5 + [57.00, 56.33, 55.20, 52.96, 46.21]) / 100


def _mgm_margins():
    # The margin closes a third of the gap to the 19.84 % industry average
    # every year: 10.77, 13.79, ..., 19.60 % (p. 869).
    return transition_path(0.0623, 0.1984, 10, gap_closed=1 / 3)


def _mgm_valuation(cost_of_capital, **overrides):
    kwargs = {
        "reinvestment_rate": MGM_REINVESTMENT_RATE,
        "stable_operating_margin": 0.1984,
        "stable_roc": 0.10,
        "cash": 499.0,
        "debt": 10_952.0,
        "shares_outstanding": 488.59,
        "probability_of_distress": 0.0,
        "distress_sale_value": 0.0,
    }
    kwargs.update(overrides)
    return fcff_distress_adjusted(
        6019.0, MGM_GROWTH, _mgm_margins(), 0.38, cost_of_capital, 0.03, **kwargs
    )


def _mgm_book_cost_of_capital():
    # The betas behind the printed costs of equity (3.5 % + beta x 5 %): the
    # book prints them rounded to 2.63, 2.06 and 1.49, but its costs of
    # equity 16.63 %, 13.78 % and 10.93 % imply 2.626, 2.056 and 1.486.
    beta = (MGM_COST_OF_EQUITY - 0.035) / 0.05
    return cost_of_capital_path(
        0.035, beta, 0.05, MGM_COST_OF_DEBT, 0.38, MGM_DEBT_RATIO
    )


class TestNormalizedEarningsAverage:
    @pytest.mark.book
    def test_toyota(self):
        # Illustration 22.3, p. 851 (Russian ed.): average operating income
        # 1,306,867 million yen. The text says 1998-2008, but the printed
        # average includes the 2009 estimate (twelve rows); 1998-2008 alone
        # average 1,401,318.
        assert normalized_earnings_average(TOYOTA_EBIT) == pytest.approx(
            1_306_867.0, abs=0.5
        )
        assert normalized_earnings_average(TOYOTA_EBIT[:11]) == pytest.approx(
            1_401_318.0, abs=0.5
        )

    @given(st.floats(-1e6, 1e6), st.integers(1, 12))
    def test_constant_earnings(self, value, n):
        assert normalized_earnings_average([value] * n) == pytest.approx(value)

    def test_kinds(self):
        years = pd.Series([100.0, -20.0, 40.0], index=[2008, 2009, 2010])
        out = normalized_earnings_average(years)
        assert type(out) is float and out == pytest.approx(40.0)
        panel = pd.DataFrame(
            [[100.0, -20.0, 40.0], [10.0, 20.0, 30.0]],
            index=["steel", "paper"],
            columns=[2008, 2009, 2010],
        )
        by_firm = normalized_earnings_average(panel)
        assert list(by_firm.index) == ["steel", "paper"]
        assert_allclose(by_firm, [40.0, 20.0])
        assert_allclose(
            normalized_earnings_average(np.array([[1.0, 3.0], [2.0, 6.0]])), [2.0, 4.0]
        )

    def test_empty_history_raises(self):
        with pytest.raises(ValueError, match="earnings"):
            normalized_earnings_average([])


class TestNormalizedEarningsScaled:
    @pytest.mark.book
    def test_toyota_historical_margin(self):
        # Illustration 22.3, p. 851 (Russian ed.): the average operating
        # margin, 7.33 %, applied to the 2009 revenue of 22,661 billion yen
        # gives 1660.7 billion. As for the average income, the printed 7.33 %
        # averages all twelve rows, the 2009 estimate (1.18 %) included.
        out = normalized_earnings_scaled(TOYOTA_EBIT, TOYOTA_REVENUE, 22_661_325.0)
        assert out == pytest.approx(1_660_700.0, abs=50.0)
        assert out / 22_661_325.0 == pytest.approx(0.0733, abs=5e-5)

    def test_pooled_margin(self):
        out = normalized_earnings_scaled(
            TOYOTA_EBIT, TOYOTA_REVENUE, 22_661_325.0, aggregate=True
        )
        expected = TOYOTA_EBIT.sum() / TOYOTA_REVENUE.sum() * 22_661_325.0
        assert out == pytest.approx(expected)

    def test_average_return_text_example(self):
        # P. 850 (Russian ed.): an average return on capital of 12 % and
        # $1,000 million of invested capital give normalized operating income
        # of $120 million (the two yearly returns, 9 % and 15 %, are ours).
        out = normalized_earnings_scaled([90.0, 150.0], [1000.0, 1000.0], 1000.0)
        assert out == pytest.approx(120.0)

    @given(
        st.floats(-0.5, 0.5),
        st.lists(st.floats(1.0, 1e6), min_size=1, max_size=10),
        st.floats(1.0, 1e6),
    )
    def test_constant_ratio(self, ratio, scale, current):
        earnings = [ratio * s for s in scale]
        for aggregate in (False, True):
            out = normalized_earnings_scaled(
                earnings, scale, current, aggregate=aggregate
            )
            assert out == pytest.approx(ratio * current, abs=1e-9 * current)

    def test_kinds(self):
        years = [2008, 2009, 2010]
        earnings = pd.Series([10.0, 5.0, 15.0], index=years)
        revenue = pd.Series([100.0, 100.0, 100.0], index=years)
        out = normalized_earnings_scaled(earnings, revenue, 200.0)
        assert type(out) is float and out == pytest.approx(20.0)
        panel_e = pd.DataFrame(
            [[10.0, 20.0], [5.0, 5.0]], index=["a", "b"], columns=[2009, 2010]
        )
        panel_r = pd.DataFrame(
            [[100.0, 100.0], [50.0, 50.0]], index=["a", "b"], columns=[2009, 2010]
        )
        current = pd.Series([1000.0, 1000.0], index=["a", "b"])
        by_firm = normalized_earnings_scaled(panel_e, panel_r, current)
        assert list(by_firm.index) == ["a", "b"]
        assert_allclose(by_firm, [150.0, 100.0])
        grid = normalized_earnings_scaled(
            np.array([[1.0, 3.0], [2.0, 2.0]]),
            np.array([[10.0, 10.0], [10.0, 10.0]]),
            np.array([[100.0], [200.0], [300.0]]),
        )
        assert grid.shape == (3, 2)
        assert_allclose(grid[:, 0], [20.0, 40.0, 60.0])

    def test_policies(self):
        with pytest.raises(ValueError, match="scale"):
            normalized_earnings_scaled([1.0, 2.0], [10.0, 0.0], 100.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(normalized_earnings_scaled([1.0], [-10.0], 100.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = normalized_earnings_scaled(
                np.array([[1.0], [1.0]]), np.array([[10.0], [-1.0]]), 100.0
            )
        assert out[0] == pytest.approx(10.0) and np.isnan(out[1])

    def test_empty_history_raises(self):
        with pytest.raises(ValueError, match="earnings"):
            normalized_earnings_scaled([], [], 1.0)


class TestNormalizedEarningsCommodityPrice:
    @pytest.mark.book
    def test_aracruz(self):
        # Illustration 22.4, p. 854 (Russian ed.): revenue of 1342 and
        # operating income of 666 million reais at a paper price index of
        # 109.39; the 1991-2000 average price, 102.58, gives revenue of 1258
        # and operating income of 582 million (operating expenses unchanged).
        out = normalized_earnings_commodity_price(666.0, 1342.0, 109.39, 102.58)
        assert out == pytest.approx(582.0, abs=0.5)
        restated_revenue = 1342.0 * 102.58 / 109.39
        assert restated_revenue == pytest.approx(1258.0, abs=0.5)

    @given(st.floats(-1e4, 1e4), st.floats(1.0, 1e5), st.floats(1.0, 500.0))
    def test_normal_price_equal_to_current(self, ebit, revenue, price):
        out = normalized_earnings_commodity_price(ebit, revenue, price, price)
        assert out == pytest.approx(ebit, abs=1e-9 * revenue)

    @given(st.floats(1.0, 1e5), st.floats(1.0, 500.0), st.floats(1.0, 500.0))
    def test_expenses_do_not_move(self, revenue, price, normal):
        # Restated revenue minus restated income equals the actual expenses.
        ebit = 0.3 * revenue
        restated = normalized_earnings_commodity_price(ebit, revenue, price, normal)
        expenses = revenue * normal / price - restated
        assert expenses == pytest.approx(revenue - ebit, rel=1e-9)

    def test_kinds(self):
        firms = pd.Series([666.0, 100.0], index=["aracruz", "other"])
        out = normalized_earnings_commodity_price(firms, 1342.0, 109.39, 102.58)
        assert list(out.index) == ["aracruz", "other"]
        grid = normalized_earnings_commodity_price(
            100.0, 500.0, np.array([[80.0], [100.0]]), np.array([90.0, 100.0, 110.0])
        )
        assert grid.shape == (2, 3)
        assert grid[1, 1] == pytest.approx(100.0)
        assert type(normalized_earnings_commodity_price(1.0, 2.0, 3.0, 3.0)) is float

    def test_policies(self):
        with pytest.raises(ValueError, match="commodity_price"):
            normalized_earnings_commodity_price(1.0, 10.0, 0.0, 5.0)
        with pytest.raises(ValueError, match="normal_commodity_price"):
            normalized_earnings_commodity_price(1.0, 10.0, 5.0, -5.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(normalized_earnings_commodity_price(1.0, 10.0, -1.0, 5.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = normalized_earnings_commodity_price(1.0, 10.0, [5.0, 0.0], 5.0)
        assert out[0] == pytest.approx(1.0) and np.isnan(out[1])


class TestNormalizedEarningsRegression:
    @pytest.mark.book
    def test_exxon(self):
        # Illustration 22.5, pp. 856-857 (Russian ed.): operating income =
        # -6395 + 911.32 x oil price; at $45 a barrel, $34,614 million, and
        # $9.11 billion more for every $10 on the price of a barrel.
        assert normalized_earnings_regression(45.0, -6395.0, 911.32) == (
            pytest.approx(34_614.0, abs=0.5)
        )
        gain = normalized_earnings_regression(
            55.0, -6395.0, 911.32
        ) - normalized_earnings_regression(45.0, -6395.0, 911.32)
        assert gain == pytest.approx(9113.2)

    @given(
        st.floats(-1e4, 1e4),
        st.floats(-2e3, 2e3),
        st.lists(st.floats(10.0, 150.0), min_size=3, max_size=20, unique=True),
    )
    def test_factor_regression_fits_the_coefficients(self, intercept, slope, prices):
        # The regression itself is a one-factor least-squares fit
        # (investval.risk.FactorRegression); its coefficients plug into the
        # normalization.
        prices = np.array(prices)
        if np.ptp(prices) < 1.0:
            return
        income = intercept + slope * prices
        est = FactorRegression().fit(prices, income)
        assert est.coef_[0] == pytest.approx(slope, abs=1e-6 * (1 + abs(slope)))
        normal = normalized_earnings_regression(60.0, est.intercept_, est.coef_[0])
        assert normal == pytest.approx(
            float(est.predict(np.array([60.0]))[0]), abs=1e-6 * (1 + abs(normal))
        )

    def test_kinds(self):
        prices = pd.Series([45.0, 86.55], index=["2009", "2008"])
        out = normalized_earnings_regression(prices, -6395.0, 911.32)
        assert list(out.index) == ["2009", "2008"]
        grid = normalized_earnings_regression(
            np.array([[40.0], [50.0]]), np.array([-6395.0, 0.0]), 911.32
        )
        assert grid.shape == (2, 2)
        assert type(normalized_earnings_regression(1.0, 0.0, 1.0)) is float


class TestProbabilityFromBondPrice:
    @pytest.mark.book
    def test_mgm(self):
        # Illustration 22.8, p. 870 (Russian ed.): seven-year 7.625 % bond at
        # 97.4 % of par, risk-free rate 3.5 %: annual probability of distress
        # 4.28 %, cumulative 35.42 % over ten years. The printed formula
        # 1 - (1 - 0.0342)^10 = 0.3542 transposes the digits of 0.0428:
        # 1 - (1 - 0.0342)^10 would be 0.2939.
        annual = probability_of_distress_from_bond_price(
            974.0, 1000.0, 0.07625, 0.035, 7
        )
        assert annual == pytest.approx(0.0428, abs=5e-5)
        assert cumulative_probability_of_distress(annual, 10) == pytest.approx(
            0.3542, abs=5e-5
        )

    @given(
        st.floats(0.0, 0.5),
        # Any rate, tiny ones included: the equation is solved for the
        # probability directly, without cancellation near a zero rate.
        st.floats(0.0, 0.10),
        st.floats(0.0, 0.15),
        st.integers(1, 30),
    )
    def test_round_trip_through_the_book_equation(self, pi, rf, coupon, n):
        t = np.arange(1, n + 1)
        survival = ((1 - pi) / (1 + rf)) ** t
        price = 100.0 * coupon * survival.sum() + 100.0 * survival[-1]
        out = probability_of_distress_from_bond_price(price, 100.0, coupon, rf, n)
        assert out == pytest.approx(pi, abs=1e-7)

    def test_riskless_price_gives_zero(self):
        from investval.tvm import bond_price

        price = bond_price(1000.0, 0.06, 0.04, 10)
        assert probability_of_distress_from_bond_price(
            price, 1000.0, 0.06, 0.04, 10
        ) == pytest.approx(0.0, abs=1e-10)

    def test_kinds(self):
        prices = pd.Series([974.0, 900.0], index=["mgm_2018", "mgm_2020"])
        out = probability_of_distress_from_bond_price(prices, 1000.0, 0.07625, 0.035, 7)
        assert list(out.index) == ["mgm_2018", "mgm_2020"]
        assert out["mgm_2020"] > out["mgm_2018"]
        grid = probability_of_distress_from_bond_price(
            np.array([[974.0], [900.0]]), 1000.0, 0.07625, np.array([0.03, 0.035]), 7
        )
        assert grid.shape == (2, 2)
        assert (
            type(
                probability_of_distress_from_bond_price(
                    974.0, 1000.0, 0.07625, 0.035, 7
                )
            )
            is float
        )

    def test_policies(self):
        with pytest.raises(ValueError, match="price"):
            probability_of_distress_from_bond_price(0.0, 1000.0, 0.07, 0.035, 7)
        with pytest.raises(ValueError, match="risk-free"):
            # Priced above its risk-free value: a negative probability.
            probability_of_distress_from_bond_price(1300.0, 1000.0, 0.07, 0.035, 7)
        with pytest.raises(ValueError, match="n_years"):
            probability_of_distress_from_bond_price(974.0, 1000.0, 0.07, 0.035, 0)
        with iv.config_context(invalid="nan"):
            out = probability_of_distress_from_bond_price(
                [974.0, -1.0, 1300.0], 1000.0, 0.07625, 0.035, 7
            )
        assert out[0] == pytest.approx(0.0428, abs=5e-5)
        assert np.isnan(out[1]) and np.isnan(out[2])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(
                probability_of_distress_from_bond_price(974.0, 1000.0, 0.07, -1.0, 7)
            )


class TestCumulativeProbability:
    @given(st.floats(0.0, 1.0))
    def test_one_year(self, p):
        assert cumulative_probability_of_distress(p, 1) == pytest.approx(p)

    @given(st.floats(0.0, 0.5), st.integers(0, 15), st.integers(0, 15))
    def test_periods_compound(self, p, n1, n2):
        c1 = cumulative_probability_of_distress(p, n1)
        c2 = cumulative_probability_of_distress(p, n2)
        assert cumulative_probability_of_distress(p, n1 + n2) == pytest.approx(
            1 - (1 - c1) * (1 - c2), abs=1e-12
        )

    def test_kinds(self):
        p = pd.Series([0.0428, 0.10], index=["bond", "rating"])
        out = cumulative_probability_of_distress(p, 10)
        assert list(out.index) == ["bond", "rating"]
        grid = cumulative_probability_of_distress(
            np.array([[0.01], [0.05]]), np.array([5, 10])
        )
        assert grid.shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="probability_of_distress"):
            cumulative_probability_of_distress(1.2, 10)
        with pytest.raises(ValueError, match="n_years"):
            cumulative_probability_of_distress(0.1, -1)
        with iv.config_context(invalid="nan"):
            out = cumulative_probability_of_distress([0.1, -0.1], 2)
        assert out[0] == pytest.approx(0.19) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(cumulative_probability_of_distress(0.1, -2))


class TestDefaultProbabilities:
    @pytest.mark.book
    def test_table_22_1(self):
        # Table 22.1, p. 867 (Russian ed.): cumulative default probabilities
        # by rating over 5 and 10 years, Altman (2010).
        table = load_default_probabilities()
        assert list(table.index) == ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
        assert list(table.columns) == [5, 10]
        assert_allclose(
            table[5], [0.0003, 0.0039, 0.0061, 0.0641, 0.1163, 0.2938, 0.4853]
        )
        assert_allclose(
            table[10], [0.0006, 0.0047, 0.0119, 0.0772, 0.1948, 0.3868, 0.6167]
        )
        assert "Altman" in table.attrs["source"]
        assert table.attrs["as_of"] == "2010"

    def test_fresh_copy(self):
        table = load_default_probabilities()
        table.loc["CCC", 10] = 0.0
        assert load_default_probabilities().loc["CCC", 10] == pytest.approx(0.6167)

    @pytest.mark.book
    def test_mgm_rating(self):
        # Pp. 867 and 870 (Russian ed.): a CCC rating gives a 61.67 %
        # probability of default over ten years.
        assert probability_of_distress_from_rating("CCC") == pytest.approx(0.6167)
        assert probability_of_distress_from_rating("CCC", n_years=5) == (
            pytest.approx(0.4853)
        )

    def test_notches_and_kinds(self):
        assert probability_of_distress_from_rating("BB+") == pytest.approx(0.1948)
        assert probability_of_distress_from_rating(" b- ") == pytest.approx(0.3868)
        assert_allclose(
            probability_of_distress_from_rating(["AAA", "BBB", "CCC"]),
            [0.0006, 0.0772, 0.6167],
        )
        ratings = pd.Series(["A", "B"], index=["safe", "risky"])
        out = probability_of_distress_from_rating(ratings, n_years=5)
        assert list(out.index) == ["safe", "risky"]
        assert_allclose(out, [0.0061, 0.2938])
        assert np.isnan(probability_of_distress_from_rating([None, "A"])[0])

    def test_custom_table(self):
        table = pd.DataFrame({3: [0.01, 0.2]}, index=["IG", "HY"])
        assert probability_of_distress_from_rating(
            "HY", n_years=3, table=table
        ) == pytest.approx(0.2)

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="rating"):
            probability_of_distress_from_rating("D")
        with pytest.raises(ValueError, match="n_years"):
            probability_of_distress_from_rating("CCC", n_years=7)


class TestDistressSale:
    @pytest.mark.book
    def test_mgm(self):
        # Illustration 22.8, pp. 870-871 (Russian ed.): assets with a book
        # value of $14,548 million sold at 80 % of book, liquidation costs
        # 5 % of the proceeds. The book prints $11,531 million; its own
        # inputs give 14,548 x 0.80 x 0.95 = $11,056.5 million. Either way
        # the $12,048 million of debt (book value) leaves equity nothing.
        proceeds = distress_sale_proceeds(14_548.0, 0.80, 0.05)
        assert proceeds == pytest.approx(11_056.5, abs=0.05)
        assert distress_equity_value(proceeds, 12_048.0) == 0.0
        assert distress_equity_value(11_531.0, 12_048.0) == 0.0

    def test_equity_keeps_the_surplus(self):
        assert distress_equity_value(500.0, 300.0) == pytest.approx(200.0)

    @given(st.floats(0.0, 1e6), st.floats(0.0, 2.0), st.floats(0.0, 1.0))
    def test_proportional_to_book_value(self, book, ratio, cost):
        assert distress_sale_proceeds(2 * book, ratio, cost) == pytest.approx(
            2 * distress_sale_proceeds(book, ratio, cost)
        )

    def test_kinds(self):
        books = pd.Series([14_548.0, 1000.0], index=["mgm", "other"])
        out = distress_sale_proceeds(books, 0.8, 0.05)
        assert list(out.index) == ["mgm", "other"]
        equity = distress_equity_value(
            out, pd.Series([12_048.0, 500.0], index=out.index)
        )
        assert list(equity.index) == ["mgm", "other"]
        assert equity["mgm"] == 0.0 and equity["other"] == pytest.approx(260.0)
        grid = distress_sale_proceeds(
            100.0, np.array([[0.6], [0.8]]), np.array([0.0, 0.05])
        )
        assert_allclose(grid, [[60.0, 57.0], [80.0, 76.0]])
        assert distress_equity_value(
            np.array([[100.0], [50.0]]), [60.0, 80.0]
        ).shape == (
            2,
            2,
        )

    def test_policies(self):
        with pytest.raises(ValueError, match="proceeds_to_book"):
            distress_sale_proceeds(100.0, -0.1, 0.05)
        with pytest.raises(ValueError, match="liquidation_cost_rate"):
            distress_sale_proceeds(100.0, 0.8, 1.5)
        with pytest.raises(ValueError, match="book_value"):
            distress_sale_proceeds(-100.0, 0.8, 0.05)
        with iv.config_context(invalid="nan"):
            out = distress_sale_proceeds(100.0, 0.8, [0.05, -0.05])
        assert out[0] == pytest.approx(76.0) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(distress_sale_proceeds(100.0, -1.0, 0.0))
        with pytest.raises(ValueError, match="debt"):
            distress_equity_value(100.0, -1.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(distress_equity_value(100.0, -1.0))


class TestDelayedTransitionPath:
    @pytest.mark.book
    def test_hyundai(self):
        # Illustration 22.7, p. 864 (Russian ed.): over six years beta moves
        # from 2.6 to 1 and the debt ratio from 83.85 % to 50 % in equal steps,
        # year 1 still at the current value.
        assert_allclose(
            delayed_transition_path(2.6, 1.0, 1, 5),
            [2.60, 2.28, 1.96, 1.64, 1.32, 1.00],
            atol=5e-3,
        )
        assert_allclose(
            delayed_transition_path(0.8385, 0.50, 1, 5),
            [0.8385, 0.7708, 0.7031, 0.6354, 0.5677, 0.5000],
            atol=5e-5,
        )

    @pytest.mark.book
    def test_mgm_text(self):
        # Illustration 22.8, p. 868 (Russian ed.): the debt ratio stays at
        # 59.7 % for five years, then falls linearly to 46.21 % in year 10.
        # The text's linear path gives 57.00, 54.30, 51.61, 48.91, 46.21 %; the
        # table on p. 869 prints 57.00, 56.33, 55.20, 52.96, 46.21 % (each
        # year closes 1/(11 - t) of the year-5 gap, not a linear path).
        path = delayed_transition_path(0.597, 0.4621, 5, 5)
        assert_allclose(path[:5], 0.597)
        assert_allclose(path[5:], [0.5700, 0.5430, 0.5161, 0.4891, 0.4621], atol=5e-5)

    def test_without_hold_is_transition_path(self):
        assert_allclose(
            delayed_transition_path(0.0623, 0.1984, 0, 10, gap_closed=1 / 3),
            transition_path(0.0623, 0.1984, 10, gap_closed=1 / 3),
        )

    @given(
        st.floats(-1.0, 3.0), st.floats(-1.0, 3.0), st.integers(0, 6), st.integers(1, 6)
    )
    def test_reaches_target(self, start, end, hold, n):
        path = delayed_transition_path(start, end, hold, n)
        assert path.shape == (hold + n,)
        assert_allclose(path[:hold], start)
        assert path[-1] == pytest.approx(end, abs=1e-12)

    def test_kinds(self):
        start = pd.Series([2.6, 1.5], index=["hyundai", "other"])
        out = delayed_transition_path(start, 1.0, 1, 2)
        assert isinstance(out, pd.DataFrame)
        assert list(out.index) == ["hyundai", "other"]
        assert list(out.columns) == [1, 2, 3]
        assert_allclose(out.loc["hyundai"], [2.6, 1.8, 1.0])
        grid = delayed_transition_path(np.array([2.0, 3.0]), 1.0, 2, 1)
        assert_allclose(grid, [[2.0, 2.0, 1.0], [3.0, 3.0, 1.0]])

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="n_years"):
            delayed_transition_path(1.0, 0.5, -1, 3)
        with pytest.raises(TypeError, match="n_years"):
            delayed_transition_path(1.0, 0.5, 1.5, 3)
        with pytest.raises(ValueError, match="n_transition_years"):
            delayed_transition_path(1.0, 0.5, 1, 0)

    def test_policies(self):
        with pytest.raises(ValueError, match="gap_closed"):
            delayed_transition_path(1.0, 0.5, 1, 3, gap_closed=1.5)
        with iv.config_context(invalid="nan"):
            out = delayed_transition_path(1.0, 0.5, 1, 3, gap_closed=0.0)
        assert np.isnan(out).all()


class TestCostOfCapitalPath:
    @pytest.mark.book
    def test_hyundai(self):
        # Illustration 22.7, p. 864 (Russian ed.): risk-free rate 9 %, risk
        # premium 7 %, tax rate 30 %; beta 2.6 -> 1, pre-tax cost of debt
        # 12.5 % -> 10.5 %, debt ratio 83.85 % -> 50 % over six years. The
        # row the book labels "pre-tax cost of debt" (8.75 ... 7.35 %) is the
        # after-tax cost.
        path = cost_of_capital_path(
            0.09,
            delayed_transition_path(2.6, 1.0, 1, 5),
            0.07,
            delayed_transition_path(0.125, 0.105, 1, 5),
            0.30,
            delayed_transition_path(0.8385, 0.50, 1, 5),
        )
        assert list(path.columns) == [
            "debt_to_capital",
            "beta",
            "cost_of_equity",
            "cost_of_debt",
            "after_tax_cost_of_debt",
            "cost_of_capital",
            "cumulative_cost_of_capital",
        ]
        assert list(path.index) == [1, 2, 3, 4, 5, 6]
        assert_allclose(
            path["cost_of_equity"],
            [0.2720, 0.2496, 0.2272, 0.2048, 0.1824, 0.1600],
            atol=5e-5,
        )
        assert_allclose(
            path["after_tax_cost_of_debt"],
            [0.0875, 0.0847, 0.0819, 0.0791, 0.0763, 0.0735],
            atol=5e-5,
        )
        assert_allclose(
            path["cost_of_capital"],
            [0.1173, 0.1225, 0.1250, 0.1249, 0.1222, 0.1168],
            atol=5e-5,
        )

    @pytest.mark.book
    def test_mgm_table(self):
        # Illustration 22.8, p. 869 (Russian ed.), from the printed inputs.
        # The book's spreadsheet uses unrounded debt ratios and costs of debt
        # behind the printed ones (56.3275 % and 10.125 % in year 7, 9.6667 %
        # in year 8), hence a tolerance of 1e-4: 9.67 % x 0.62 = 5.995 %
        # against the printed 5.99 %, and a cost of capital of 9.56 % in
        # year 7 against the printed 9.55 %.
        path = _mgm_book_cost_of_capital()
        assert_allclose(
            path["after_tax_cost_of_debt"],
            [0.0713] * 5 + [0.0645, 0.0628, 0.0599, 0.0543, 0.0372],
            atol=1e-4,
        )
        assert_allclose(
            path["cost_of_capital"],
            [0.1096] * 5 + [0.1021, 0.0955, 0.0884, 0.0801, 0.0683],
            atol=1e-4,
        )
        # The cumulative cost of capital compounds the same rounding.
        assert_allclose(
            path["cumulative_cost_of_capital"],
            [
                1.1096,
                1.2311,
                1.3660,
                1.5157,
                1.6818,
                1.8535,
                2.0306,
                2.2101,
                2.3872,
                2.5502,
            ],
            rtol=2e-4,
        )

    @given(
        st.floats(0.0, 0.1),
        st.floats(0.2, 2.5),
        st.floats(0.03, 0.08),
        st.floats(0.02, 0.15),
        st.floats(0.0, 0.5),
        st.floats(0.0, 0.9),
    )
    def test_constant_inputs(self, rf, beta, erp, kd, tax, dr):
        path = cost_of_capital_path(rf, [beta] * 4, erp, kd, tax, dr)
        k = wacc(capm_cost_of_equity(rf, beta, erp), kd, tax, dr)
        assert_allclose(path["cost_of_capital"], k)
        assert_allclose(
            path["cumulative_cost_of_capital"], (1 + k) ** np.arange(1, 5), rtol=1e-12
        )

    def test_kinds(self):
        years = pd.Index([2011, 2012, 2013], name="year")
        beta = pd.Series([1.5, 1.3, 1.1], index=years)
        path = cost_of_capital_path(0.035, beta, 0.05, 0.08, 0.38, [0.5, 0.45, 0.4])
        assert list(path.index) == [2011, 2012, 2013]
        assert path.index.name == "year"
        one = cost_of_capital_path(0.035, 1.2, 0.05, 0.08, 0.38, 0.3)
        assert len(one) == 1
        assert one["cost_of_capital"].iloc[0] == pytest.approx(
            wacc(0.035 + 1.2 * 0.05, 0.08, 0.38, 0.3)
        )

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="length"):
            cost_of_capital_path(0.035, [1.2, 1.1], 0.05, [0.08, 0.07, 0.06], 0.38, 0.3)
        with pytest.raises(ValueError, match="one-dimensional"):
            cost_of_capital_path(0.035, np.ones((2, 2)), 0.05, 0.08, 0.38, 0.3)

    def test_policies(self):
        with pytest.raises(ValueError, match="debt_to_capital must be between"):
            cost_of_capital_path(0.035, [1.2, 1.1], 0.05, 0.08, 0.38, [0.5, 1.2])
        with iv.config_context(invalid="nan"):
            path = cost_of_capital_path(0.035, [1.2, 1.1], 0.05, 0.08, 0.38, [0.5, 1.2])
        assert np.isfinite(path["cost_of_capital"].iloc[0])
        assert np.isnan(path["cost_of_capital"].iloc[1])
        assert np.isnan(path["cumulative_cost_of_capital"].iloc[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            cost_of_capital_path(0.035, 1.2, 0.05, 0.08, 0.38, -0.1)


class TestFcffDistressAdjusted:
    @pytest.mark.book
    def test_mgm_book_table(self):
        # Illustration 22.8, pp. 869-871 (Russian ed.), with the cost of
        # capital table and the reinvestment rates as printed.
        res = _mgm_valuation(
            _mgm_book_cost_of_capital()["cost_of_capital"],
            probability_of_distress=0.3542,
            distress_sale_value=distress_sale_proceeds(14_548.0, 0.80, 0.05),
            distress_debt=12_048.0,
        )
        assert isinstance(res, DistressAdjustedResult)
        assert isinstance(res, DCFResult)
        table = res.projection
        assert_allclose(
            table["revenue"],
            [6380, 7656, 8805, 10_125, 11_644, 13_041, 14_345, 15_493, 16_423, 17_080],
            atol=0.5,
        )
        assert_allclose(
            table["operating_margin"],
            [
                0.1077,
                0.1379,
                0.1581,
                0.1715,
                0.1805,
                0.1865,
                0.1904,
                0.1931,
                0.1949,
                0.1960,
            ],
            atol=5e-5,
        )
        assert_allclose(
            table["ebit_after_tax"],
            [426, 655, 863, 1077, 1303, 1508, 1694, 1855, 1984, 2076],
            atol=0.5,
        )
        # The FCFF use the reinvestment rates as printed, to two decimals of a
        # percent; the book's unrounded rates give 649 in year 2 and 1342 in
        # year 7 against 648.4 and 1341.5 here.
        assert_allclose(
            table["fcff"],
            [451, 649, 831, 993, 1134, 1252, 1342, 1413, 1478, 1536],
            rtol=1e-3,
        )
        # Terminal year: revenue 17,592, margin 19.84 %, after-tax income
        # 2164, reinvestment 30 % (3 % / 10 %), FCFF 1515. The printed formula
        # (p. 870) shows 17,080 (1.03)(1 - 0.38)(1 - 0.30) and omits the
        # margin; with it the value is 39,560.
        assert res.terminal_fcff == pytest.approx(1515.0, abs=0.5)
        assert res.stable_reinvestment_rate == pytest.approx(0.30)
        assert res.terminal_value == pytest.approx(39_560.0, abs=0.5)
        # Operating assets 21,580, firm value 22,079 (= 21,580 + 499 of cash),
        # equity 11,127 and $22.77 per share. The cents of the per-share
        # value hold; the totals differ by about $3 million because of the
        # rounded reinvestment rates and costs of capital above (rel 2e-4).
        assert res.value == pytest.approx(21_580.0, rel=2e-4)
        assert res.firm_value == pytest.approx(22_079.0, rel=2e-4)
        assert res.equity_value == pytest.approx(11_127.0, rel=5e-4)
        assert res.value_per_share == pytest.approx(22.77, abs=5e-3)
        # Distress: probability 35.42 % from the bond, proceeds below the debt.
        # The book prints 22.777 x 0.6458 = $14.71; 11,127 / 488.59 = 22.774
        # per share gives 14.707; ours (22.768) gives 14.704 (rel 1e-3).
        assert res.distress_equity_value == 0.0
        assert res.distress_adjusted_value_per_share == pytest.approx(14.71, rel=1e-3)
        assert res.distress_adjusted_equity_value == pytest.approx(
            distress_adjusted_value(res.equity_value, 0.0, 0.3542)
        )

    @pytest.mark.book
    def test_mgm_text_paths(self):
        # Illustration 22.8, p. 868 (Russian ed.), with the paths the text
        # describes: beta 2.63 -> 1.20, pre-tax cost of debt 11.5 % -> 6 % and
        # debt ratio 59.7 % -> 46.21 %, constant for five years and then
        # linear to year 10. The value per share is $22.96, not the printed
        # $22.77: the printed table does not follow these paths in years 7-9
        # (see TestDelayedTransitionPath.test_mgm_text) and its costs of
        # equity imply a current beta of 2.626.
        path = cost_of_capital_path(
            0.035,
            delayed_transition_path(2.63, 1.20, 5, 5),
            0.05,
            delayed_transition_path(0.115, 0.06, 5, 5),
            0.38,
            delayed_transition_path(0.597, 0.4621, 5, 5),
        )
        res = _mgm_valuation(path["cost_of_capital"])
        assert res.value_per_share == pytest.approx(22.96, abs=5e-3)

    @given(
        st.floats(0.0, 0.04),
        st.floats(0.05, 0.25),
        st.floats(0.06, 0.12),
        st.floats(0.05, 0.3),
        st.integers(1, 8),
    )
    def test_collapses_to_stable_growth(self, g, margin, k, roc, n):
        # Growth, margin, reinvestment and cost of capital at their stable
        # values from year 1: the value is the stable growth value of the
        # first year's cash flow.
        res = fcff_distress_adjusted(
            1000.0,
            [g] * n,
            margin,
            0.3,
            k,
            g,
            reinvestment_rate=g / roc,
            stable_roc=roc,
            debt=0.0,
            probability_of_distress=0.0,
            distress_sale_value=0.0,
        )
        fcff_1 = 1000.0 * (1 + g) * margin * 0.7 * (1 - g / roc)
        assert res.value == pytest.approx(fcff_1 / (k - g), rel=1e-9)

    def test_no_distress_and_certain_distress(self):
        path = _mgm_book_cost_of_capital()["cost_of_capital"]
        res = _mgm_valuation(path)
        assert res.distress_adjusted_equity_value == pytest.approx(res.equity_value)
        assert res.distress_adjusted_value_per_share == pytest.approx(
            res.value_per_share
        )
        res = _mgm_valuation(
            path, probability_of_distress=1.0, distress_sale_value=13_000.0
        )
        # Without distress_debt the going-concern debt is repaid in distress.
        assert res.distress_equity_value == pytest.approx(13_000.0 - 10_952.0)
        assert res.distress_adjusted_equity_value == pytest.approx(2048.0)

    def test_sales_to_capital_and_nol(self):
        res = fcff_distress_adjusted(
            100.0,
            [0.5, 0.4, 0.3],
            [-0.10, 0.05, 0.15],
            0.40,
            0.12,
            0.03,
            sales_to_capital=2.0,
            nol=20.0,
            stable_reinvestment_rate=0.25,
            debt=10.0,
            probability_of_distress=0.2,
            distress_sale_value=5.0,
        )
        expected = revenue_projection(
            100.0,
            [0.5, 0.4, 0.3],
            [-0.10, 0.05, 0.15],
            sales_to_capital=2.0,
            tax_rate=0.40,
            nol=20.0,
        )
        table = res.projection
        assert_allclose(table["reinvestment"], expected["reinvestment"])
        assert_allclose(table["taxes"], expected["taxes"])
        assert_allclose(table["nol"], expected["nol"])
        assert_allclose(
            table["fcff"], expected["ebit_after_tax"] - expected["reinvestment"]
        )
        assert np.isnan(res.value_per_share)
        assert res.stable_reinvestment_rate == 0.25

    def test_series_index_and_summary(self):
        growth = pd.Series([0.1, 0.08], index=pd.Index([2012, 2013], name="year"))
        res = fcff_distress_adjusted(
            500.0,
            growth,
            0.12,
            0.35,
            [0.10, 0.09],
            0.02,
            reinvestment_rate=0.3,
            stable_roc=0.12,
            cash=20.0,
            debt=100.0,
            shares_outstanding=10.0,
            probability_of_distress=0.1,
            distress_sale_value=150.0,
        )
        assert list(res.projection.index) == [2012, 2013]
        assert list(res.projection.columns)[-4:] == [
            "cash_flow",
            "discount_rate",
            "discount_factor",
            "present_value",
        ]
        assert res.firm_value == pytest.approx(res.value + 20.0)
        assert res.equity_value == pytest.approx(res.value + 20.0 - 100.0)
        assert res.distress_equity_value == pytest.approx(50.0)
        assert res.distress_adjusted_value_per_share == pytest.approx(
            (0.9 * res.equity_value + 0.1 * 50.0) / 10.0
        )
        assert "distress_adjusted_value_per_share" in res.to_series().index
        assert "projection:" in res.summary()

    def test_structural_errors(self):
        base = {"debt": 0.0, "probability_of_distress": 0.0, "distress_sale_value": 0.0}
        with pytest.raises(ValueError, match="reinvestment_rate or sales_to_capital"):
            fcff_distress_adjusted(
                100.0, [0.1], 0.1, 0.3, 0.1, 0.02, stable_roc=0.1, **base
            )
        with pytest.raises(ValueError, match="reinvestment_rate or sales_to_capital"):
            fcff_distress_adjusted(
                100.0,
                [0.1],
                0.1,
                0.3,
                0.1,
                0.02,
                reinvestment_rate=0.2,
                sales_to_capital=2.0,
                stable_roc=0.1,
                **base,
            )
        with pytest.raises(ValueError, match="stable_reinvestment_rate or stable_roc"):
            fcff_distress_adjusted(
                100.0, [0.1], 0.1, 0.3, 0.1, 0.02, reinvestment_rate=0.2, **base
            )
        with pytest.raises(ValueError, match="cost_of_capital"):
            fcff_distress_adjusted(
                100.0,
                [0.1, 0.1],
                0.1,
                0.3,
                [0.1, 0.1, 0.1],
                0.02,
                reinvestment_rate=0.2,
                stable_roc=0.1,
                **base,
            )

    def test_policies(self):
        path = _mgm_book_cost_of_capital()["cost_of_capital"]
        with pytest.raises(ValueError, match="probability_of_distress"):
            _mgm_valuation(path, probability_of_distress=1.5)
        with iv.config_context(invalid="nan"):
            res = _mgm_valuation(path, probability_of_distress=-0.1)
        assert np.isnan(res.distress_adjusted_value_per_share)
        assert res.value_per_share == pytest.approx(22.77, abs=5e-3)
        with pytest.raises(ValueError, match="stable_growth"):
            _mgm_valuation(path, stable_cost_of_capital=0.02)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = _mgm_valuation(path, stable_cost_of_capital=0.02)
        assert np.isnan(res.value) and np.isnan(res.value_per_share)


class TestIllustrations:
    """Chapter 22 valuations that run on functions of other modules."""

    @pytest.mark.book
    def test_daimler_benz(self):
        # Illustration 22.1, pp. 846-847 (Russian ed.): normalized operating
        # income DM 5693 million, invested capital 43,558, tax rate 44 %,
        # growth 5 %; beta 0.95, risk-free rate 6 %, premium 4 %, borrowing
        # rate 6.1 %, equity 50,000 and debt 26,281 at market. The printed
        # reinvestment line, 5693 (1.05)(0.6831) = 2287, omits the factor
        # (1 - 0.44); its result is right.
        roc = return_on_capital(5693.0, 0.44, 43_558.0)
        assert roc == pytest.approx(0.0732, abs=5e-5)
        assert 0.05 / roc == pytest.approx(0.6831, abs=5e-5)
        income = 5693.0 * 1.05 * (1 - 0.44)
        assert income == pytest.approx(3347.0, abs=0.5)
        assert income * (1 - 0.05 / roc) == pytest.approx(1061.0, abs=0.5)
        k = wacc(capm_cost_of_equity(0.06, 0.95, 0.04), 0.061, 0.44, 26_281 / 76_281)
        assert k == pytest.approx(0.076, abs=5e-4)
        value = terminal_value_from_earnings(income, k, 0.05, roc)
        assert value == pytest.approx(40_787.0, abs=0.5)
        assert value + 13_500.0 - 26_281.0 == pytest.approx(28_006.0, abs=0.5)

    @pytest.mark.book
    def test_dana_adjusted_growth(self):
        # Illustration 22.2, pp. 848-849 (Russian ed.): after-tax operating
        # income of $117.60 million and reinvestment of $27 million grow 15 %
        # a year for five years; then 3 % growth with a return on capital
        # equal to the stable cost of capital.
        ke = capm_cost_of_equity(0.035, 1.20, 0.05)
        assert wacc(ke, 0.0685, 0.40, 0.2632) == pytest.approx(0.0808, abs=5e-5)
        assert wacc(ke, 0.05, 0.40, 0.2632) == pytest.approx(0.0779, abs=5e-5)
        # The book discounts at the rounded 8.08 % and 7.79 % (the unrounded
        # 8.0814 % and 7.7892 % give 2668.5).
        k_high, k_stable = 0.0808, 0.0779
        years = np.arange(1, 6)
        income = 117.60 * 1.15**years
        flows = income - 27.0 * 1.15**years
        assert_allclose(flows, [104.19, 119.82, 137.79, 158.46, 182.23], atol=5e-3)
        tv = terminal_value_from_earnings(income[-1] * 1.03, k_stable, 0.03, k_stable)
        # The book rounds the stable reinvestment rate to 38.51 % (3127.69).
        assert tv == pytest.approx(3127.69, rel=1e-4)
        res = discount_cash_flows(flows, k_high, terminal_value=tv)
        # The present values printed in the table add up to 547.78; they are
        # rounded to cents (the formula on p. 849 misprints the sum as
        # $5447.78).
        assert res.pv_cash_flows == pytest.approx(547.78, abs=0.05)
        assert res.value == pytest.approx(2668.0, abs=0.5)
        assert (res.value + 1134.0 - 947.0) / 146.26 == pytest.approx(19.52, abs=5e-3)

    @pytest.mark.book
    def test_toyota_valuation(self):
        # Illustration 22.3, pp. 851-852 (Russian ed.): normalized operating
        # income 1660.7 billion yen, tax rate 40.7 %, stable growth 1.5 %,
        # return on capital = cost of capital = 5.09 %.
        ke = capm_cost_of_equity(0.015, 1.10, 0.065)
        assert ke == pytest.approx(0.0865, abs=5e-5)
        k = wacc(ke, 0.0325, 0.407, 11_862 / (11_862 + 10_551))
        assert k == pytest.approx(0.0509, abs=5e-5)
        reinvestment = 0.015 / 0.0509
        assert reinvestment == pytest.approx(0.2947, abs=5e-5)
        value = terminal_value_from_earnings(
            1660.7 * 1.015 * (1 - 0.407), 0.0509, 0.015, 0.0509
        )
        # The book prints 19,640: it truncates the reinvestment rate to
        # 29.46 % (and misprints it as 0.2046 in the formula); 0.015 / 0.0509 =
        # 29.47 % gives 19,637.9.
        assert value == pytest.approx(19_637.9, abs=0.5)
        per_share = (value + 2288 + 6845 - 11_862 - 583) / 3.448
        assert per_share == pytest.approx(4735.0, abs=0.5)

    @pytest.mark.book
    def test_aracruz(self):
        # Illustration 22.4, pp. 854-856 (Russian ed.).
        ebit = normalized_earnings_commodity_price(666.0, 1342.0, 109.39, 102.58)
        roc = return_on_capital(ebit, 0.33, 1549.0 + 2149.0)
        assert roc == pytest.approx(0.1055, abs=5e-5)
        # Reinvestment rates from the rounded 10.55 %, as printed.
        high_reinvestment, stable_reinvestment = 0.10 / 0.1055, 0.03 / 0.1055
        assert high_reinvestment == pytest.approx(0.9479, abs=5e-5)
        assert stable_reinvestment == pytest.approx(0.2844, abs=5e-5)
        debt_ratio = 1395.0 / (1395.0 + 3749.0)
        # 27.12 %, which the book truncates to 27.11 %.
        assert debt_ratio == pytest.approx(0.2711, abs=1e-4)
        # The cost of equity line prints 4 % + 0.7 (4 % + 10.4 %) = 13.97 %;
        # the country premium is 10.24 %.
        ke_high = 0.04 + 0.7 * (0.04 + 0.1024)
        ke_stable = 0.04 + 0.7 * (0.04 + 0.05)
        assert ke_high == pytest.approx(0.1397, abs=5e-5)
        k_high = wacc(ke_high, 0.075, 0.33, debt_ratio)
        k_stable = wacc(ke_stable, 0.075, 0.33, debt_ratio)
        assert k_high == pytest.approx(0.1154, abs=5e-5)
        assert k_stable == pytest.approx(0.0887, abs=5e-5)
        # The book's own table: FCFF 22, 25, 27, 30 (missing from the table,
        # used in the formula), 34 and a terminal value of 8682 give 5127; the
        # terminal value is 1063 (0.67)(1 - 0.2844) / (0.0887 - 0.03), the
        # formula printing 0.087 for 0.0887.
        book = discount_cash_flows([22, 25, 27, 30, 34], 0.1154, terminal_value=8682)
        assert book.value == pytest.approx(5127.0, abs=0.5)
        book_tv = 1063 * 0.67 * (1 - 0.2844) / (0.0887 - 0.03)
        assert book_tv == pytest.approx(8682.0, abs=0.5)
        # From the stated inputs (10 % growth for five years, then 3 %) and the
        # book's rounded intermediates (582, 10.55 %, 11.54 %, 8.87 %) the
        # operating assets are worth 4665 and equity 4119, not the printed
        # 5127 and 4581: the table grows operating income at the 10.55 % return
        # on capital in all six years (644, 712, 787, 870, 961, 1063).
        income = 582.0 * 1.10 ** np.arange(1, 6) * (1 - 0.33)
        flows = income * (1 - 0.10 / 0.1055)
        tv = terminal_value_from_earnings(income[-1] * 1.03, 0.0887, 0.03, 0.1055)
        res = discount_cash_flows(flows, 0.1154, terminal_value=tv)
        assert res.value == pytest.approx(4665.0, abs=0.5)
        assert res.value + 849.0 - 1395.0 == pytest.approx(4119.0, abs=0.5)

    @pytest.mark.book
    def test_exxon_mobil(self):
        # Illustration 22.5, p. 857 (Russian ed.): normalized operating income
        # $34,614 million, invested capital 126,044 + 9566 - 33,981 = 101,629,
        # tax rate 38 %, growth 2 %, return on capital about 21 %.
        income = normalized_earnings_regression(45.0, -6395.0, 911.32)
        roc = return_on_capital(income, 0.38, 126_044.0 + 9566.0 - 33_981.0)
        assert roc == pytest.approx(0.211, abs=5e-4)
        ke = capm_cost_of_equity(0.025, 0.90, 0.065)
        k = wacc(ke, 0.0375, 0.38, 9.4 / (9.4 + 320.4))
        assert k == pytest.approx(0.0818, abs=5e-5)
        value = terminal_value_from_earnings(34_614.0 * 1.02 * 0.62, 0.0818, 0.02, 0.21)
        assert value == pytest.approx(320_472.0, abs=0.5)
        # The book divides by 4941.63 million shares (market capitalisation
        # $320.4 billion at $64.83); "4961.63" in the text is a misprint.
        assert (value + 32_007.0 - 9400.0) / 4941.63 == pytest.approx(69.43, abs=5e-3)
        market_cap = 4941.63 * 64.83 / 1000
        assert market_cap == pytest.approx(320.4, abs=0.05)

    @pytest.mark.book
    def test_cvrd_privatization(self):
        # Illustration 22.6, p. 862 (Russian ed.): after-tax operating income
        # 717 million reais, stable real growth 3 %, real cost of capital 10 %.
        # At the current 5.33 % return on capital the book prints 4611: it
        # rounds the reinvestment rate to 56.29 % (4611.5); 3 % / 5.33 % gives
        # 4612.0. The 5.33 % itself does not follow from the stated capital:
        # 717 / 14,722 = 4.87 %.
        assert terminal_value_from_earnings(717.0 * 1.03, 0.10, 0.03, 0.0533) == (
            pytest.approx(4611.0, rel=5e-4)
        )
        assert terminal_value_from_earnings(717.0 * 1.03, 0.10, 0.03, 0.07) == (
            pytest.approx(6029.0, abs=0.5)
        )

    @pytest.mark.book
    def test_hyundai(self):
        # Illustration 22.7, pp. 864-865 (Russian ed.): operating income of
        # 89.42 billion won, capital expenditure 12, depreciation 4 and
        # working capital 341 grow 10 % a year for six years; then 8 % growth
        # with a 16 % return on capital.
        path = cost_of_capital_path(
            0.09,
            delayed_transition_path(2.6, 1.0, 1, 5),
            0.07,
            delayed_transition_path(0.125, 0.105, 1, 5),
            0.30,
            delayed_transition_path(0.8385, 0.50, 1, 5),
        )
        growth = 1.10 ** np.arange(1, 7)
        income = 89.42 * (1 - 0.30) * growth
        working_capital = 341.0 * growth
        flows = (
            income
            + 4.0 * growth
            - 12.0 * growth
            - np.diff(np.concatenate([[341.0], working_capital]))
        )
        # The book's working capital is a little above 341 (its year-2 change
        # is 37.52, not 37.51), hence the cents in years 2, 5 and 6.
        assert_allclose(flows, [25.95, 28.54, 31.40, 34.54, 37.99, 41.79], rtol=5e-4)
        k = path["cost_of_capital"].to_numpy()
        tv = terminal_value_from_earnings(income[-1] * 1.08, k[-1], 0.08, 0.16)
        # The book prints 1626, but its present value of the terminal value,
        # 819.19, implies 1629.5; the unrounded inputs give 1629.4 (its own
        # formula with the rounded 11.68 % gives 1627.2).
        assert tv == pytest.approx(1629.4, abs=0.05)
        res = discount_cash_flows(flows, k, terminal_value=tv)
        assert res.pv_cash_flows == pytest.approx(132.34, abs=0.05)
        assert res.pv_terminal_value == pytest.approx(819.19, rel=1e-4)
        # 132.36 + 819.15 = 951.51 against the printed 951.52 (rounding).
        assert res.value == pytest.approx(951.52, abs=0.01)
        assert res.value + 80.46 - 847.73 == pytest.approx(184.25, abs=0.01)


# ---------------------------------------------------------------------------
# Regressions found by the independent review (R8)
# ---------------------------------------------------------------------------


class TestReviewRegressions:
    def test_missing_prices_propagate_silently(self):
        # nan is a missing value, not an invalid one: no error, no warning.
        out = normalized_earnings_commodity_price(
            666.0, 1342.0, [109.39, np.nan], [102.58, 102.58]
        )
        assert out[0] == pytest.approx(582.45, abs=0.005) and np.isnan(out[1])
        na = pd.Series([109.39, pd.NA], dtype="Float64")
        assert np.isnan(
            normalized_earnings_commodity_price(666.0, 1342.0, na, 102.58)[1]
        )
        for args in (
            ([974.0, np.nan], 1000.0, 0.07625, 0.035, 7),
            (974.0, 1000.0, 0.07625, [0.035, np.nan], 7),
            (974.0, 1000.0, 0.07625, 0.035, [7, np.nan]),
        ):
            out = probability_of_distress_from_bond_price(*args)
            assert out[0] == pytest.approx(0.0428, abs=5e-5) and np.isnan(out[1])

    def test_deeply_distressed_bond_does_not_leak_solver_errors(self):
        # A price below about 0.77 % of par needs a yield above 1000 %; the
        # equation is solved for the probability, which tends to one.
        out = probability_of_distress_from_bond_price(1e-12, 1000.0, 0.07625, 0.035, 7)
        assert 0.999999 < out <= 1.0
        out = probability_of_distress_from_bond_price(5.0, 1000.0, 0.07625, 0.035, 7)
        assert 0.5 < out < 1.0

    def test_long_bond_does_not_warn(self):
        # warnings are errors in the test suite: overflow must not leak. A
        # very long bond prices like a perpetuity: y = 76.25 / 974.
        out = probability_of_distress_from_bond_price(
            974.0, 1000.0, 0.07625, 0.035, 1e6
        )
        y = 76.25 / 974.0
        assert out == pytest.approx(1.0 - 1.035 / (1.0 + y), rel=1e-9)

    def test_matches_the_yield_identity(self):
        from investval.tvm import bond_price, bond_yield

        price = 0.8 * float(bond_price(1000.0, 0.06, 0.04, 12))
        y = float(bond_yield(price, 1000.0, 0.06, 12))
        out = probability_of_distress_from_bond_price(price, 1000.0, 0.06, 0.04, 12)
        assert out == pytest.approx(1.0 - 1.04 / (1.0 + y), abs=1e-12)

    def test_cost_of_capital_path_checks_tax_rate_and_debt_ratio_once(self):
        with pytest.raises(ValueError, match="tax_rate must be between 0 and 1"):
            cost_of_capital_path(0.03, [1.2, 1.1], 0.05, 0.07, [0.3, 1.5], 0.4)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            path = cost_of_capital_path(
                0.03, [1.2, 1.1], 0.05, 0.07, [0.3, 1.5], [0.4, 1.2]
            )
        assert [str(w.message) for w in record] == [
            "tax_rate must be between 0 and 1",
            "debt_to_capital must be between 0 and 1",
        ]
        assert np.isfinite(path["cost_of_capital"].iloc[0])
        assert np.isnan(path["cost_of_capital"].iloc[1])
        assert np.isnan(path["after_tax_cost_of_debt"].iloc[1])

    def test_one_warning_naming_the_input(self):
        path = _mgm_book_cost_of_capital()["cost_of_capital"]
        cases = [
            ({"stable_roc": 0.0}, "stable_roc must be positive"),
            ({"distress_debt": -5.0}, "distress_debt must be non-negative"),
        ]
        for overrides, message in cases:
            with (
                iv.config_context(invalid="warn"),
                pytest.warns(InvalidInputWarning) as record,
            ):
                _mgm_valuation(path, **overrides)
            assert [str(w.message) for w in record] == [message]
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            fcff_distress_adjusted(
                6019.0,
                MGM_GROWTH,
                _mgm_margins(),
                1.5,
                path,
                0.03,
                reinvestment_rate=MGM_REINVESTMENT_RATE,
                stable_roc=0.10,
                debt=10_952.0,
                probability_of_distress=0.3,
                distress_sale_value=0.0,
            )
        assert len(record) == 1 and "tax_rate" in str(record[0].message)
        with pytest.raises(ValueError, match="cost_of_capital must be greater than -1"):
            _mgm_valuation(np.r_[path.to_numpy()[:-1], -1.5])

    def test_missing_share_count_propagates(self):
        path = _mgm_book_cost_of_capital()["cost_of_capital"]
        res = _mgm_valuation(path, shares_outstanding=float("nan"))
        assert np.isnan(res.value_per_share)
        assert res.equity_value == pytest.approx(11_127.0, abs=5.0)

    def test_reinvestment_series_matched_by_label(self):
        path = _mgm_book_cost_of_capital()["cost_of_capital"]
        years = pd.Index(range(2011, 2021), name="year")
        growth = pd.Series(MGM_GROWTH, index=years)
        rates = pd.Series(MGM_REINVESTMENT_RATE, index=years)
        in_order = _mgm_valuation(path.to_numpy(), reinvestment_rate=rates)
        reordered = fcff_distress_adjusted(
            6019.0,
            growth,
            _mgm_margins(),
            0.38,
            path.to_numpy(),
            0.03,
            reinvestment_rate=rates[::-1],
            stable_operating_margin=0.1984,
            stable_roc=0.10,
            cash=499.0,
            debt=10_952.0,
            shares_outstanding=488.59,
            probability_of_distress=0.0,
            distress_sale_value=0.0,
        )
        assert reordered.value == pytest.approx(in_order.value, rel=1e-12)
        assert_allclose(
            reordered.projection["reinvestment_rate"], MGM_REINVESTMENT_RATE
        )
