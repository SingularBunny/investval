from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import tvm
from investval.dcf import DCFResult
from investval.exceptions import InvalidInputWarning
from investval.options import (
    ExerciseScheduleResult,
    FinancialFlexibilityInputsResult,
    FinancialFlexibilityResult,
    PatentFirmResult,
    RealOptionResult,
    ResourceFirmResult,
    black_scholes_call,
    black_scholes_put,
    cash_flow_yield,
    cost_of_delay,
    delay_exercise_schedule,
    financial_flexibility_inputs,
    financial_flexibility_value,
    firm_value_with_patents,
    future_research_value,
    natural_resource_firm_value,
    option_to_abandon,
    option_to_delay,
    option_to_expand,
    patent_value,
    product_volatility,
    reserve_life,
    undeveloped_reserve_value,
    value_per_dollar_invested,
)


class TestCostOfDelay:
    @pytest.mark.book
    def test_uniform_cash_flows(self):
        # Ch. 28, "Cost of delay", p. 1076 (Russian ed.): 20-year rights cost
        # 1/20 = 5 % a year, then 1/19, 1/18, ...
        assert cost_of_delay(20) == pytest.approx(0.05)
        assert_allclose(cost_of_delay(np.array([19, 18])), [1 / 19, 1 / 18])

    def test_uneven_cash_flows(self):
        # p. 1076: next period's cash flow as a share of today's PV; the same
        # ratio is the net production yield of a reserve (p. 1091).
        assert cash_flow_yield(5.0, 100.0) == pytest.approx(0.05)

    def test_kinds_and_invalid(self):
        years = pd.Series([5.0, 10.0], index=["a", "b"])
        assert list(cost_of_delay(years).index) == ["a", "b"]
        assert type(cost_of_delay(5)) is float
        with pytest.raises(ValueError, match="n_years"):
            cost_of_delay(0)
        with pytest.raises(ValueError, match="present_value"):
            cash_flow_yield(5.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(cost_of_delay(np.array([5.0, -1.0]))[1])
            assert math.isnan(cash_flow_yield(5.0, -1.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(cost_of_delay(-2.0))


class TestOptionToDelay:
    @pytest.mark.book
    def test_illustration_28_1(self):
        # Illustration 28.1, p. 1077 (Russian ed.): $10 million a year for five
        # years at 15 % -> PV $33.5 million (NPV -$16.5 million); investment
        # $50 million, sigma 42 %, five years of rights, y = 1/5, r = 5 % ->
        # N(d1) 0.2250, N(d2) 0.0451, value $1.019 million. The book prints S
        # rounded to 33.5 but computes with the unrounded PV 33.52 (with 33.5
        # the value is 1.0175).
        pv = tvm.annuity_present_value(10.0, 0.15, 5)
        assert pv == pytest.approx(33.5, abs=0.05)
        res = option_to_delay(pv, 50.0, 5.0, 0.42, 0.05)
        assert isinstance(res, RealOptionResult)
        assert res.dividend_yield == pytest.approx(0.20)
        assert res.exercise_value == pytest.approx(-16.5, abs=0.05)
        assert res.n_d1 == pytest.approx(0.2250, abs=3e-4)  # exact 0.2252
        assert res.n_d2 == pytest.approx(0.0451, abs=5e-5)
        assert res.value == pytest.approx(1.019, abs=5e-4)
        assert res.time_premium == pytest.approx(res.value)

    @pytest.mark.book
    def test_higher_discount_rate_for_the_underlying(self):
        # Box "Arbitrage and option pricing models", p. 1079 (Russian ed.): a
        # 20 % discount rate gives a PV of "$29.1 million" - a misprint, the
        # annuity is worth $29.9 million - and a lower option value.
        pv = tvm.annuity_present_value(10.0, 0.20, 5)
        assert pv == pytest.approx(29.9, abs=0.05)
        assert option_to_delay(pv, 50.0, 5.0, 0.42, 0.05).value < 1.019

    @pytest.mark.book
    def test_binomial_version(self):
        # p. 1083 (Russian ed.): the binomial tree gives $1.02 million; the
        # gap to Black-Scholes narrows with shorter periods.
        res = option_to_delay(
            33.5216, 50.0, 5.0, 0.42, 0.05, method="binomial", n_steps=1000
        )
        assert res.value == pytest.approx(1.02, abs=0.005)
        assert res.method == "binomial" and math.isnan(res.d1)

    def test_kinds(self):
        vols = pd.Series([0.2, 0.42, 0.6], index=["low", "mid", "high"])
        res = option_to_delay(33.5, 50.0, 5.0, vols, 0.05)
        assert list(res.value.index) == ["low", "mid", "high"]
        assert res.value.is_monotonic_increasing
        grid = option_to_delay(
            np.array([[30.0], [40.0]]), 50.0, np.array([3.0, 5.0]), 0.42, 0.05
        )
        assert grid.value.shape == (2, 2)
        assert type(option_to_delay(33.5, 50.0, 5.0, 0.42, 0.05).value) is float

    def test_matches_black_scholes(self):
        res = option_to_delay(40.0, 50.0, 4.0, 0.3, 0.05, 0.1)
        assert res.value == pytest.approx(
            black_scholes_call(40.0, 50.0, 4.0, 0.3, 0.05, 0.1)
        )

    def test_american_binomial_never_below_european(self):
        kwargs = {"method": "binomial", "n_steps": 100}
        euro = option_to_delay(60.0, 50.0, 10.0, 0.3, 0.05, **kwargs)
        amer = option_to_delay(60.0, 50.0, 10.0, 0.3, 0.05, style="american", **kwargs)
        assert amer.value >= euro.value
        assert amer.value >= amer.exercise_value

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="method"):
            option_to_delay(33.5, 50.0, 5.0, 0.42, 0.05, method="monte-carlo")
        with pytest.raises(ValueError, match="n_steps"):
            option_to_delay(33.5, 50.0, 5.0, 0.42, 0.05, method="binomial")
        with pytest.raises(ValueError, match="binomial"):
            option_to_delay(33.5, 50.0, 5.0, 0.42, 0.05, style="american")
        with pytest.raises(ValueError, match="binomial"):
            option_to_delay(33.5, 50.0, 5.0, 0.42, 0.05, n_steps=10)

    def test_invalid(self):
        with pytest.raises(ValueError, match="maturity"):
            option_to_delay(33.5, 50.0, 0.0, 0.42, 0.05)
        with iv.config_context(invalid="nan"):
            res = option_to_delay(np.array([33.5, -1.0]), 50.0, 5.0, 0.42, 0.05)
        assert np.isnan(res.value[1]) and res.value[0] > 0
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert math.isnan(option_to_delay(33.5, 50.0, 5.0, -0.4, 0.05).value)


class TestPatent:
    @pytest.mark.book
    def test_avonex(self):
        # Illustration 28.2, pp. 1084-1085 (Russian ed.): PV $3,422 million,
        # cost $2,875 million, 17-year patent, variance 0.224, r 6.7 %,
        # y = 1/17 -> d1 1.1362, N(d1) 0.8720, N(d2) 0.2076, $907 million;
        # NPV $547 million. The book prints d2 = -0.8512 for -0.8152 (digit
        # transposition; d1 - sigma sqrt(t) = -0.8152) and N(d2) 0.2076 for
        # 0.2075; and the time premium "($907 - $507)" means 907 - 547 = 360.
        res = patent_value(3422.0, 2875.0, 17.0, math.sqrt(0.224), 0.067)
        # The book prints y = 1/17 as 5.89 %; it is 5.88 % (0.0588235).
        assert res.dividend_yield == pytest.approx(1 / 17)
        assert res.d1 == pytest.approx(1.1362, abs=5e-5)
        assert res.n_d1 == pytest.approx(0.8720, abs=1e-4)  # 0.87206, truncated
        assert res.d2 == pytest.approx(-0.8152, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.2076, abs=2e-4)
        assert res.value == pytest.approx(907.0, abs=0.5)
        assert res.exercise_value == pytest.approx(547.0)
        assert res.time_premium == pytest.approx(360.0, abs=0.5)

    @pytest.mark.book
    def test_binomial_footnote_is_not_reproducible(self):
        # Footnote, p. 1085: "the binomial model gives $915 million". The
        # number of steps and the dividend treatment are not stated; a
        # European tree converges to the Black-Scholes $907 million and an
        # American one is worth far more, so we only check the convergence.
        res = patent_value(
            3422.0,
            2875.0,
            17.0,
            math.sqrt(0.224),
            0.067,
            method="binomial",
            n_steps=1700,
        )
        assert res.value == pytest.approx(907.0, abs=1.0)

    @pytest.mark.book
    def test_figure_28_4_exercise_schedule(self):
        # Figure 28.4, p. 1085 (Russian ed.): option value and NPV as the
        # patent ages, all else equal (y = 1/remaining life); the option falls
        # below the $547 million NPV when eight years remain.
        res = delay_exercise_schedule(3422.0, 2875.0, 17.0, math.sqrt(0.224), 0.067)
        assert isinstance(res, ExerciseScheduleResult)
        table = res.schedule
        assert list(table.index) == list(range(17, 0, -1))
        assert table.loc[17, "option_value"] == pytest.approx(907.0, abs=0.5)
        assert table.loc[17, "cost_of_delay"] == pytest.approx(1 / 17)
        assert_allclose(table["exercise_value"], 547.0)
        assert table.loc[9, "option_value"] > 547.0 > table.loc[8, "option_value"]
        assert res.exercise_time == 8.0
        assert table["option_value"].is_monotonic_decreasing

    def test_schedule_without_exercise(self):
        res = delay_exercise_schedule(10.0, 50.0, 3.0, 0.3, 0.05)
        assert math.isnan(res.exercise_time)
        assert len(res.schedule) == 3

    def test_schedule_scalar_only(self):
        with pytest.raises(ValueError, match="scalar"):
            delay_exercise_schedule(np.array([1.0, 2.0]), 50.0, 3.0, 0.3, 0.05)


class TestPatentFirm:
    @pytest.mark.book
    def test_biogen(self):
        # Illustration 28.3, pp. 1088-1089 (Russian ed.): licence income $50
        # million a year for 12 years at 7 % = $397.13 million; R&D of $100
        # million growing 20 % a year for 10 years, $1.25 of patents per $1,
        # discounted at 15 % = $318.30 million; with Avonex ($907 million) the
        # firm is worth $1,622.43 million, $45.70 a share (35.5 million shares).
        licences = tvm.annuity_present_value(50.0, 0.07, 12)
        assert licences == pytest.approx(397.13, abs=0.005)
        research = future_research_value(100.0, 0.20, 1.25, 0.15, n_years=10)
        assert isinstance(research, DCFResult)
        assert research.value == pytest.approx(318.30, abs=0.005)
        table = research.projection
        assert_allclose(
            table["research_spending"].iloc[[0, 4, 9]],
            [120.0, 248.83, 619.17],
            atol=0.005,
        )
        assert_allclose(
            table["patent_value"].iloc[[0, 4, 9]], [150.0, 311.04, 773.97], atol=0.005
        )
        assert_allclose(table["excess_value"].iloc[[0, 9]], [30.0, 154.79], atol=0.005)
        assert_allclose(
            table["present_value"].iloc[[0, 4, 9]], [26.09, 30.93, 38.26], atol=0.005
        )
        # The book adds its rounded components (397.13 + 907 + 318.30).
        firm = firm_value_with_patents(397.13, 907.0, 318.30, shares_outstanding=35.5)
        assert isinstance(firm, PatentFirmResult)
        assert firm.value == pytest.approx(1622.43, abs=0.005)
        assert firm.value_per_share == pytest.approx(45.70, abs=0.005)

    @pytest.mark.book
    def test_value_per_dollar_footnote(self):
        # Footnote 1, p. 1088 (Russian ed.): ROC 15 %, cost of capital 10 % ->
        # each $1 invested creates $1.50.
        assert value_per_dollar_invested(0.15, 0.10) == pytest.approx(1.50)

    def test_research_value_at_break_even(self):
        res = future_research_value(100.0, 0.05, 1.0, 0.10, n_years=5)
        assert res.value == pytest.approx(0.0)

    def test_firm_value_with_debt_and_cash(self):
        firm = firm_value_with_patents(100.0, 50.0, 10.0, debt=40.0, cash=5.0)
        assert firm.equity_value == pytest.approx(125.0)
        assert math.isnan(firm.value_per_share)

    def test_research_value_invalid(self):
        with pytest.raises(ValueError, match="discount_rate"):
            future_research_value(100.0, 0.2, 1.25, -1.5, n_years=10)
        with pytest.raises(TypeError, match="n_years"):
            future_research_value(100.0, 0.2, 1.25, 0.15, n_years=2.5)
        with pytest.raises(ValueError, match="cost_of_capital"):
            value_per_dollar_invested(0.15, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(
                value_per_dollar_invested(np.array([0.15, 0.15]), np.array([0.1, 0.0]))[
                    1
                ]
            )

    def test_value_per_dollar_series(self):
        roc = pd.Series([0.12, 0.15], index=["x", "y"])
        out = value_per_dollar_invested(roc, 0.10)
        assert list(out.index) == ["x", "y"]


class TestNaturalResources:
    @pytest.mark.book
    def test_reserve_life(self):
        # p. 1091 (Russian ed.): 3 million ounces produced at 150,000 a year
        # last 20 years.
        assert reserve_life(3_000_000, 150_000) == pytest.approx(20.0)
        with pytest.raises(ValueError, match="annual_production"):
            reserve_life(100.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(reserve_life(100.0, np.array([10.0, -1.0]))[1])

    @pytest.mark.book
    def test_illustration_28_4(self):
        # Illustration 28.4, pp. 1092-1093 (Russian ed.): 50 million barrels,
        # marginal value $12 a barrel (printed "$122": the footnote mark 2 is
        # glued to the 12), two-year lag, net production revenue 5 %:
        # S = 12 x 50 / 1.05^2 = $544.22 million; development cost $600 million
        # (printed "$600,000"), 20 years, variance 0.03, r 8 % -> d1 1.0359,
        # N(d1) 0.8498, d2 0.2613, N(d2) 0.6030, value $97.08 million. The
        # book's N values are 1e-4 below the exact ones, and its value is
        # computed from them (exact 97.097).
        res = undeveloped_reserve_value(
            50.0, 12.0, 600.0, 20.0, math.sqrt(0.03), 0.08, 0.05, development_lag=2.0
        )
        assert res.underlying == pytest.approx(544.22, abs=0.005)
        assert res.d1 == pytest.approx(1.0359, abs=5e-5)
        assert res.n_d1 == pytest.approx(0.8498, abs=2e-4)
        assert res.d2 == pytest.approx(0.2613, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.6030, abs=2e-4)
        assert res.value == pytest.approx(97.08, rel=5e-4)
        assert res.exercise_value < 0  # not worth developing today

    @pytest.mark.book
    def test_gulf_oil(self):
        # Illustration 28.5, pp. 1095-1096 (Russian ed.): 3,038 million
        # barrels, $22.38 - $7 a barrel, lag 2 years, development $30,380
        # million, 12 years, variance 0.03, r 9 %, y 5 % -> S $42,380.44
        # million; d1 1.6548, N(d1) 0.9510, d2 1.0548, N(d2) 0.8542, value
        # $13,306 million; developed reserves $915 million a year for 10 years
        # at 12.5 % = $5,065.83 million; firm $18,372 million, less $9,900
        # million of debt = $8,472 million, $51.25 a share (165.3 million).
        res = undeveloped_reserve_value(
            3038.0,
            22.38 - 7.0,
            30380.0,
            12.0,
            math.sqrt(0.03),
            0.09,
            0.05,
            development_lag=2.0,
        )
        assert res.underlying == pytest.approx(42380.44, abs=0.005)
        assert res.d1 == pytest.approx(1.6548, abs=5e-5)
        assert res.n_d1 == pytest.approx(0.9510, abs=5e-5)
        assert res.d2 == pytest.approx(1.0548, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.8542, abs=1e-4)
        assert res.value == pytest.approx(13306.0, abs=0.5)
        assert res.exercise_value == pytest.approx(12000.0, abs=0.5)
        firm = natural_resource_firm_value(
            res.value, 915.0, 10, 0.125, debt=9900.0, shares_outstanding=165.3
        )
        assert isinstance(firm, ResourceFirmResult)
        assert firm.developed_value == pytest.approx(5065.83, abs=0.005)
        assert firm.value == pytest.approx(18372.0, abs=0.5)
        assert firm.equity_value == pytest.approx(8472.0, abs=0.5)
        assert firm.value_per_share == pytest.approx(51.25, abs=0.005)

    @pytest.mark.book
    def test_combined_uncertainty(self):
        # Box "Multiple sources of uncertainty", p. 1093 (Russian ed.): the
        # variance of reserves = price x quantity combines both variances.
        assert product_volatility(0.2, 0.1, 0.0) == pytest.approx(math.sqrt(0.05))
        assert product_volatility(0.2, 0.1, 1.0) == pytest.approx(0.3)

    def test_lag_reduces_value(self):
        quick = undeveloped_reserve_value(50.0, 12.0, 600.0, 20.0, 0.17, 0.08, 0.05)
        slow = undeveloped_reserve_value(
            50.0, 12.0, 600.0, 20.0, 0.17, 0.08, 0.05, development_lag=3.0
        )
        assert slow.value < quick.value

    def test_kinds_and_invalid(self):
        prices = pd.Series([10.0, 12.0, 14.0], index=[2025, 2026, 2027])
        res = undeveloped_reserve_value(50.0, prices, 600.0, 20.0, 0.17, 0.08, 0.05)
        assert list(res.value.index) == [2025, 2026, 2027]
        with pytest.raises(ValueError, match="development_lag"):
            undeveloped_reserve_value(
                50.0, 12.0, 600.0, 20.0, 0.17, 0.08, 0.05, development_lag=-1.0
            )
        with pytest.raises(ValueError, match="reserves"):
            undeveloped_reserve_value(-50.0, 12.0, 600.0, 20.0, 0.17, 0.08, 0.05)
        with iv.config_context(invalid="nan"):
            assert math.isnan(product_volatility(-0.2, 0.1, 0.0))
            assert math.isnan(product_volatility(0.2, 0.1, 1.5))
        with pytest.raises(ValueError, match="correlation"):
            product_volatility(0.2, 0.1, -1.5)


class TestOptionToExpand:
    @pytest.mark.book
    def test_ambev(self):
        # Illustration 29.1, pp. 1104-1105 (Russian ed.): S $750 million, K $1
        # billion, five years, sigma 35 %, r 5 %: the binomial tree with the
        # book's replicating portfolio gives $203 million; NPV of the limited
        # launch -$100 million; with the option +$103 million.
        res = option_to_expand(
            750.0,
            1000.0,
            5.0,
            0.35,
            0.05,
            method="binomial",
            n_steps=5,
            compounding="discrete",
        )
        assert res.value == pytest.approx(203.0, abs=0.5)
        assert -500.0 + 400.0 + res.value == pytest.approx(103.0, abs=0.5)

    @pytest.mark.book
    def test_ambev_black_scholes_and_cap(self):
        # Footnote, p. 1114 (Russian ed.): Black-Scholes $218 million; capped at
        # a PV of $2 billion the option is worth $218 - $76 = $142 million.
        assert option_to_expand(750.0, 1000.0, 5.0, 0.35, 0.05).value == pytest.approx(
            218.0, abs=0.6
        )
        capped = option_to_expand(750.0, 1000.0, 5.0, 0.35, 0.05, cap=2000.0)
        assert capped.value == pytest.approx(142.0, abs=0.5)
        # The binomial tree caps the value at $2 billion on the tree.
        binomial = option_to_expand(
            750.0, 1000.0, 5.0, 0.35, 0.05, cap=2000.0, method="binomial", n_steps=500
        )
        assert binomial.value == pytest.approx(capped.value, rel=1e-2)

    @pytest.mark.book
    def test_secure_mail(self):
        # Illustration 29.2, p. 1116 (Russian ed.): $40 million a year for ten
        # years at 12 % -> S $226 million; K $500 million; five years; sigma
        # 50 %; r 3 % -> N(d1) 0.4932, d2 -1.1351, N(d2) 0.1282, $56.30
        # million, added to the DCF value of $111.54 million. The book prints
        # d1 = 0.0171; it is -0.0171 (N(d1) = 0.4932 < 0.5).
        pv = tvm.annuity_present_value(40.0, 0.12, 10)
        assert pv == pytest.approx(226.0, abs=0.5)
        res = option_to_expand(226.0, 500.0, 5.0, 0.50, 0.03)
        assert res.d1 == pytest.approx(-0.0171, abs=5e-5)
        assert res.n_d1 == pytest.approx(0.4932, abs=5e-5)
        assert res.d2 == pytest.approx(-1.1351, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.1282, abs=5e-5)
        assert res.value == pytest.approx(56.30, abs=0.005)
        assert 111.54 + res.value == pytest.approx(167.84, abs=0.005)

    def test_cap_structural_and_domain(self):
        with pytest.raises(ValueError, match="cap"):
            option_to_expand(750.0, 1000.0, 5.0, 0.35, 0.05, cap=900.0)
        with iv.config_context(invalid="nan"):
            res = option_to_expand(
                750.0, 1000.0, 5.0, 0.35, 0.05, cap=np.array([2000.0, 900.0])
            )
        assert np.isnan(res.value[1]) and res.value[0] > 0

    def test_series(self):
        s = pd.Series([600.0, 750.0], index=["bear", "base"])
        res = option_to_expand(
            s, 1000.0, 5.0, 0.35, 0.05, method="binomial", n_steps=50
        )
        assert list(res.value.index) == ["bear", "base"]


class TestFinancialFlexibility:
    YEARS: tuple = tuple(range(1989, 1999))
    REINVESTMENT: tuple = (175, 374, 427, 456, 927, 1176, 1344, 1086, 1589, 1817)
    FIRM_VALUE: tuple = (
        2758,
        3815,
        5137,
        7148,
        9239,
        12477,
        15470,
        19535,
        24156,
        30219,
    )
    NET_INCOME: tuple = (112, 163, 249, 363, 457, 605, 732, 938, 1160, 1614)
    DEPRECIATION: tuple = (21, 34, 52, 70, 90, 130, 181, 232, 283, 373)

    @pytest.mark.book
    def test_home_depot_inputs(self):
        # Illustration 29.3, pp. 1118-1119 (Russian ed.): reinvestment needs
        # average 7.71 % of firm value, the standard deviation of their log is
        # 22.36 %, internal funds (net income + depreciation) average 5.82 %.
        index = pd.Index(self.YEARS, name="year")
        res = financial_flexibility_inputs(
            pd.Series(self.REINVESTMENT, index=index),
            pd.Series(self.FIRM_VALUE, index=index),
            pd.Series(self.NET_INCOME, index=index)
            + pd.Series(self.DEPRECIATION, index=index),
        )
        assert isinstance(res, FinancialFlexibilityInputsResult)
        assert res.reinvestment_needs == pytest.approx(0.0771, abs=5e-5)
        # The text says 22.36 %; the exact sample value is 0.22370, the
        # "0.2237" of the book's variance formula on p. 1119.
        assert res.volatility == pytest.approx(0.2237, abs=5e-5)
        assert res.internal_funds == pytest.approx(0.0582, abs=5e-5)
        assert list(res.table.index) == list(self.YEARS)
        assert_allclose(
            res.table["log_reinvestment_ratio"].iloc[[0, 9]],
            [-2.7574751, -2.8112841],
            atol=5e-8,
        )
        assert_allclose(
            res.table["internal_funds_ratio"].iloc[[0, 9]], [0.0482, 0.0658], atol=5e-5
        )

    @pytest.mark.book
    def test_home_depot_value(self):
        # Illustration 29.3, p. 1119 (Russian ed.): S 7.71 %, K 5.82 %, t 1,
        # variance 0.05 (printed "(0.02237)^2" for 0.2237^2), r 6 % -> option
        # 0.02277; x (16.37 % - 9.51 %) / 9.51 % = 1.6425 % of firm value a
        # year. The book's option value comes from the unrounded inputs
        # (7.714 %, 5.815 %, 0.2237 -> 0.022764); the rounded ones give
        # 0.022689 (rel. difference 3.6e-3).
        exact = financial_flexibility_inputs(
            self.REINVESTMENT,
            self.FIRM_VALUE,
            np.add(self.NET_INCOME, self.DEPRECIATION),
        )
        res = financial_flexibility_value(
            exact.reinvestment_needs,
            exact.internal_funds,
            exact.volatility,
            0.06,
            0.1637,
            0.0951,
        )
        assert isinstance(res, FinancialFlexibilityResult)
        assert res.option_value == pytest.approx(0.02277, abs=1e-5)
        assert res.value == pytest.approx(0.016425, rel=5e-4)
        rounded = financial_flexibility_value(
            0.0771, 0.0582, math.sqrt(0.05), 0.06, 0.1637, 0.0951
        )
        assert rounded.option_value == pytest.approx(0.02277, rel=5e-3)
        # Ceiling: excess debt capacity 15.45 % -> strike 21.27 %; negligible.
        capped = financial_flexibility_value(
            0.0771,
            0.0582,
            math.sqrt(0.05),
            0.06,
            0.1637,
            0.0951,
            max_flexibility=0.1545,
        )
        assert capped.option_value == pytest.approx(rounded.option_value, rel=1e-4)
        assert capped.option_value <= rounded.option_value

    def test_kinds_and_invalid(self):
        res = financial_flexibility_value(
            np.array([0.06, 0.08]), 0.0582, 0.22, 0.06, 0.1637, 0.0951
        )
        assert res.value.shape == (2,) and res.value[1] > res.value[0]
        with pytest.raises(ValueError, match="cost_of_capital"):
            financial_flexibility_value(0.0771, 0.0582, 0.22, 0.06, 0.1637, 0.0)
        with pytest.raises(ValueError, match="max_flexibility"):
            financial_flexibility_value(
                0.0771, 0.0582, 0.22, 0.06, 0.1637, 0.0951, max_flexibility=-0.1
            )
        with iv.config_context(invalid="nan"):
            assert math.isnan(
                financial_flexibility_value(
                    0.0771, 0.0582, -0.2, 0.06, 0.16, 0.09
                ).value
            )

    def test_inputs_validation(self):
        with pytest.raises(ValueError, match="same length"):
            financial_flexibility_inputs([1.0, 2.0], [10.0], [0.5, 0.6])
        with pytest.raises(ValueError, match="two"):
            financial_flexibility_inputs([1.0], [10.0], [0.5])
        with pytest.raises(ValueError, match="reinvestment"):
            financial_flexibility_inputs([1.0, -2.0], [10.0, 10.0], [0.5, 0.6])
        with iv.config_context(invalid="nan"):
            res = financial_flexibility_inputs([1.0, -2.0], [10.0, 10.0], [0.5, 0.6])
        assert math.isnan(res.volatility)


class TestOptionToAbandon:
    @pytest.mark.book
    def test_airbus(self):
        # Illustration 29.4, pp. 1122-1123 (Russian ed.): S $480 million,
        # salvage $400 million, five years, sigma 25 %, r 5 %, y = 1/30 ->
        # N(d1) 0.7748, N(d2) 0.5776, put $40.09 million.
        res = option_to_abandon(480.0, 400.0, 5.0, 0.25, 0.05, cost_of_delay(30))
        assert res.kind == "put"
        assert res.n_d1 == pytest.approx(0.7748, abs=5e-5)
        assert res.n_d2 == pytest.approx(0.5776, abs=5e-5)
        assert res.value == pytest.approx(40.09, abs=0.005)
        assert res.exercise_value == pytest.approx(-80.0)
        # Airbus's NPV with the option: 480 - 500 + 40.09 > 0.
        assert 480.0 - 500.0 + res.value > 0

    @pytest.mark.book
    def test_airbus_binomial(self):
        # Footnote, p. 1123 (Russian ed.): the binomial model gives $46.44
        # million (American put, annual steps, y as printed: 3.33 %).
        res = option_to_abandon(
            480.0,
            400.0,
            5.0,
            0.25,
            0.05,
            0.0333,
            method="binomial",
            n_steps=5,
            style="american",
        )
        assert res.value == pytest.approx(46.44, abs=0.005)

    @given(
        st.floats(50.0, 500.0),
        st.floats(50.0, 500.0),
        st.floats(0.5, 10.0),
        st.floats(0.1, 0.6),
        st.floats(0.0, 0.1),
        st.floats(0.0, 0.1),
    )
    @settings(max_examples=30)
    def test_matches_black_scholes_put(self, s, k, t, sigma, r, y):
        res = option_to_abandon(s, k, t, sigma, r, y)
        assert res.value == pytest.approx(
            black_scholes_put(s, k, t, sigma, r, y), rel=1e-9, abs=1e-9
        )
        assert res.time_premium == pytest.approx(res.value - max(k - s, 0.0))

    def test_series(self):
        salvage = pd.Series([350.0, 400.0], index=["low", "high"])
        res = option_to_abandon(480.0, salvage, 5.0, 0.25, 0.05, 1 / 30)
        assert list(res.value.index) == ["low", "high"]
        assert res.value["high"] > res.value["low"]

    def test_cap_is_for_calls(self):
        res = option_to_abandon(480.0, 400.0, 5.0, 0.25, 0.05)
        assert res.method == "black-scholes"


class TestReviewRegressions:
    def test_series_are_paired_by_label(self):
        s = pd.Series([90.0, 110.0], index=["a", "b"])
        k = pd.Series([120.0, 80.0], index=["b", "a"])
        res = option_to_delay(s, k, 1.0, 0.25, 0.05, 0.0)
        assert res.value["a"] == pytest.approx(
            black_scholes_call(90.0, 80.0, 1.0, 0.25, 0.05)
        )
        assert res.time_premium["a"] >= 0.0
        binomial = option_to_expand(
            s, k, 1.0, 0.25, 0.05, method="binomial", n_steps=20
        )
        assert binomial.value["a"] == pytest.approx(
            option_to_expand(
                90.0, 80.0, 1.0, 0.25, 0.05, method="binomial", n_steps=20
            ).value
        )

    def test_flexibility_inputs_by_label(self):
        years = [2001, 2002, 2003]
        needs = pd.Series([10.0, 12.0, 9.0], index=years)
        value = pd.Series([120.0, 110.0, 100.0], index=years[::-1])  # newest first
        funds = pd.Series([6.0, 7.0, 7.5], index=years)
        res = financial_flexibility_inputs(needs, value, funds)
        assert res.table.loc[2001, "reinvestment_ratio"] == pytest.approx(0.10)

    def test_zero_reinvestment_under_nan_policy(self):
        with iv.config_context(invalid="nan"):
            res = financial_flexibility_inputs([0.0, 1.0], [10.0, 10.0], [0.5, 0.6])
        assert math.isnan(res.volatility)
