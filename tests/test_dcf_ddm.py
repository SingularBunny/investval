from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.cost_of_capital import capm_cost_of_equity
from investval.dcf import (
    DCFResult,
    DDMResult,
    HModelResult,
    ValueOfGrowthResult,
    ddm_gordon,
    ddm_h_model,
    ddm_implied_growth,
    ddm_implied_roe,
    ddm_n_stage,
    ddm_three_stage,
    ddm_two_stage,
    ddm_value_of_growth,
    modified_payout_ratio,
    stable_payout_ratio,
)
from investval.exceptions import InvalidInputWarning
from investval.growth import fundamental_growth_eps

PCT = 5e-5


class TestGordon:
    @pytest.mark.book
    def test_sensitivity_example(self):
        # Ch. 13, "Limitations of the model", p. 464 (Russian ed.).
        assert ddm_gordon(2.50, 0.15, 0.05) == pytest.approx(25.0)

    @pytest.mark.book
    def test_consolidated_edison(self):
        # Illustration 13.1, pp. 465-466 (Russian ed.).
        ke = capm_cost_of_equity(0.035, 0.80, 0.05)
        assert ke == pytest.approx(0.075)
        value = ddm_gordon(2.22 * 1.035, ke, 0.035)
        # The book prints $57.46; 2.22 x 1.035 / 0.04 = $57.44: the book's
        # dividend is unrounded (about $2.2208), hence rel=5e-3.
        assert value == pytest.approx(57.46, rel=5e-3)
        retention = 1 - 2.22 / 3.47
        assert retention == pytest.approx(0.36, abs=0.005)
        assert fundamental_growth_eps(0.36, 0.0979) == pytest.approx(0.0352, abs=PCT)

    @pytest.mark.book
    def test_consolidated_edison_implied_growth_and_roe(self):
        # Box "Implied growth rate", p. 466 (Russian ed.). The price is printed
        # once as $53.57 and once as $53.47; only $53.47 gives 3.21 %.
        g = ddm_implied_growth(53.47, 2.22, 0.075)
        assert g == pytest.approx(0.0321, abs=PCT)
        assert ddm_implied_roe(53.47, 2.22, 0.075, 0.36) == pytest.approx(
            0.0893, abs=PCT
        )
        # At the implied growth rate the model value equals the price
        # (break-even point of figure 13.2).
        assert ddm_gordon(2.22 * (1 + g), 0.075, g) == pytest.approx(53.47)

    @pytest.mark.book
    def test_total(self):
        # Illustration 13.2, pp. 467-468 (Russian ed.): average dividends of
        # 2007-2010, beta 0.90, euro risk-free rate 3.25 %, premium 5.5 %.
        dividends = np.array([4959.0, 5408.0, 5354.0, 5357.0])
        net_income = np.array([13181.0, 10590.0, 8447.0, 10571.0])
        ke = capm_cost_of_equity(0.0325, 0.90, 0.055)
        assert ke == pytest.approx(0.0820, abs=PCT)
        value = ddm_gordon(dividends.mean() * 1.02, ke, 0.02)
        # The book's formula prints "(0.082 - 0.2)" for 0.082 - 0.02.
        assert value == pytest.approx(86692.0, abs=0.5)
        assert 97286.0 / value - 1 == pytest.approx(0.122, abs=5e-4)
        # Payout of the averages: 49.26 % (the book prints 49.28 %).
        assert dividends.mean() / net_income.mean() == pytest.approx(0.4928, rel=5e-3)

    @pytest.mark.book
    def test_index_valuation(self):
        # Ch. 13, p. 476 (Russian ed.): index at 700, dividend yield 5 %,
        # growth 4 %, cost of equity 5.4 % + 4 %.
        assert ddm_gordon(0.05 * 700 * 1.04, 0.054 + 0.04, 0.04) == pytest.approx(
            674.0, abs=0.5
        )

    def test_kinds(self):
        growth = pd.Series([0.02, 0.03], index=["low", "high"])
        out = ddm_gordon(1.0, 0.08, growth)
        assert list(out.index) == ["low", "high"]
        grid = ddm_gordon(1.0, np.array([[0.08], [0.10]]), np.array([0.02, 0.04]))
        assert_allclose(grid, [[1 / 0.06, 1 / 0.04], [1 / 0.08, 1 / 0.06]])
        assert type(ddm_gordon(1.0, 0.1, 0.0)) is float

    def test_policies(self):
        with pytest.raises(ValueError, match="greater than growth"):
            ddm_gordon(1.0, 0.05, 0.05)
        with iv.config_context(invalid="nan"):
            out = ddm_gordon(1.0, 0.08, np.array([0.03, 0.08]))
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(ddm_gordon(1.0, 0.05, 0.06))


class TestImpliedGrowth:
    @given(st.floats(0.5, 10.0), st.floats(0.04, 0.2), st.floats(-0.05, 0.035))
    def test_inverts_gordon(self, d0, ke, g):
        price = ddm_gordon(d0 * (1 + g), ke, g)
        assert ddm_implied_growth(price, d0, ke) == pytest.approx(g, abs=1e-10)

    def test_kinds(self):
        prices = pd.Series([50.0, 60.0], index=["a", "b"])
        out = ddm_implied_growth(prices, 2.0, 0.08)
        assert list(out.index) == ["a", "b"]
        grid = ddm_implied_roe(
            np.array([[50.0], [60.0]]), 2.0, 0.08, np.array([0.4, 0.5])
        )
        assert grid.shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="price"):
            ddm_implied_growth(0.0, 1.0, 0.08)
        with iv.config_context(invalid="nan"):
            assert np.isnan(ddm_implied_growth(50.0, -1.0, 0.08))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(ddm_implied_roe(50.0, 2.0, 0.08, 0.0))


class TestStablePayout:
    @pytest.mark.book
    def test_examples(self):
        # P. 469 (Russian ed.): 5 % growth, 15 % ROE -> 66.67 %; P&G 3 % and
        # 12 % -> 75 % (illustration 13.3); Coca-Cola 3 % and 15 % -> 80 %.
        out = stable_payout_ratio(np.array([0.05, 0.03, 0.03]), [0.15, 0.12, 0.15])
        assert_allclose(out, [0.6667, 0.75, 0.80], atol=PCT)

    def test_series_and_policy(self):
        s = pd.Series([0.12, 0.15], index=["a", "b"])
        assert list(stable_payout_ratio(0.03, s).index) == ["a", "b"]
        with pytest.raises(ValueError, match="roe"):
            stable_payout_ratio(0.03, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(stable_payout_ratio(0.03, -0.1))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            stable_payout_ratio(0.03, 0.0)


class TestModifiedPayout:
    @pytest.mark.book
    def test_coca_cola(self):
        # Illustration 13.4, p. 475 (Russian ed.).
        years = [2006, 2007, 2008, 2009, 2010]
        net_income = pd.Series([5080.0, 5981.0, 5807.0, 6824.0, 11809.0], index=years)
        dividends = pd.Series([2911.0, 3149.0, 3521.0, 3800.0, 4068.0], index=years)
        buybacks = pd.Series([2268.0, 219.0, 493.0, 856.0, 1295.0], index=years)
        regular = modified_payout_ratio(dividends, 0.0, net_income)
        assert_allclose(regular, [0.5730, 0.5265, 0.6063, 0.5569, 0.3445], atol=PCT)
        modified = modified_payout_ratio(dividends, buybacks, net_income)
        assert list(modified.index) == years
        assert_allclose(modified, [1.0195, 0.5631, 0.6912, 0.6823, 0.4541], atol=PCT)
        total = modified_payout_ratio(dividends, buybacks, net_income, aggregate=True)
        assert total == pytest.approx(0.6360, abs=PCT)
        assert modified_payout_ratio(
            dividends, 0.0, net_income, aggregate=True
        ) == pytest.approx(0.4915, abs=PCT)
        # Growth with a 25 % ROE: 9.1 % with the modified payout, more than
        # 12.5 % with the regular one.
        assert fundamental_growth_eps(1 - 0.636, 0.25) == pytest.approx(0.091)
        assert fundamental_growth_eps(1 - 0.4915, 0.25) > 0.125

    def test_net_borrowing_and_kinds(self):
        out = modified_payout_ratio(
            np.array([[10.0], [20.0]]), 5.0, 100.0, net_borrowing=np.array([0.0, 5.0])
        )
        assert_allclose(out, [[0.15, 0.10], [0.25, 0.20]])

    def test_policies(self):
        with pytest.raises(ValueError, match="net_income"):
            modified_payout_ratio(1.0, 1.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(modified_payout_ratio(1.0, 1.0, -5.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            modified_payout_ratio(1.0, 1.0, 0.0)


class TestTwoStage:
    @pytest.mark.book
    def test_procter_and_gamble(self):
        # Illustration 13.3, pp. 471-472 (Russian ed.).
        ke = capm_cost_of_equity(0.035, 0.90, 0.05)
        stable_ke = capm_cost_of_equity(0.035, 1.0, 0.05)
        assert (ke, stable_ke) == (pytest.approx(0.08), pytest.approx(0.085))
        res = ddm_two_stage(
            3.82,
            0.10,
            5,
            ke,
            0.03,
            payout_ratio=0.50,
            stable_roe=0.12,
            stable_cost_of_equity=stable_ke,
        )
        assert isinstance(res, DDMResult) and isinstance(res, DCFResult)
        table = res.projection
        assert_allclose(table["eps"], [4.20, 4.62, 5.08, 5.59, 6.15], atol=0.005)
        assert_allclose(table["dps"], [2.10, 2.31, 2.54, 2.80, 3.08], atol=0.005)
        assert_allclose(
            table["present_value"], [1.95, 1.98, 2.02, 2.06, 2.09], atol=0.005
        )
        assert res.pv_cash_flows == pytest.approx(10.09, abs=0.005)
        assert res.stable_payout_ratio == pytest.approx(0.75)
        assert res.terminal_dividend == pytest.approx(6.15 * 1.03 * 0.75, abs=0.005)
        assert res.terminal_value == pytest.approx(86.41, abs=0.005)
        assert res.value == pytest.approx(68.90, abs=0.005)
        # Illustration 13.6, p. 478: value of assets in place, of stable growth
        # and of extraordinary growth.
        assert res.value_of_assets_in_place == pytest.approx(44.94, abs=0.005)
        assert res.value_of_stable_growth == pytest.approx(8.71, abs=0.005)
        assert res.value_of_extraordinary_growth == pytest.approx(15.25, abs=0.005)
        assert list(table.columns[:4]) == ["growth", "eps", "payout_ratio", "dps"]

    @pytest.mark.book
    def test_sp500_regular_and_modified(self):
        # Illustration 13.5, pp. 476-477 (Russian ed.). The text prints the cost
        # of equity as "3.5 % + 5 % = 8.5 %" and discounts at 1.085, but the
        # printed values 560.15 and 1307.48 need 3.29 % + 5 % = 8.29 %, the
        # risk-free rate the text names. The dividends of the table are
        # rounded (26.44 for 23.12 x 1.0695^2 = 26.45), hence rel=5e-3.
        kwargs = {"payout_ratio": 1.0, "stable_payout_ratio": 1.0}
        res = ddm_two_stage(23.12, 0.0695, 5, 0.0329 + 0.05, 0.0329, **kwargs)
        assert_allclose(
            res.projection["dps"], [24.73, 26.44, 28.28, 30.25, 32.35], rtol=5e-3
        )
        assert res.value == pytest.approx(560.15, rel=5e-3)
        assert res.value < 1257.64  # overvalued
        modified = ddm_two_stage(53.96, 0.0695, 5, 0.0329 + 0.05, 0.0329, **kwargs)
        assert modified.value == pytest.approx(1307.48, rel=5e-3)
        assert modified.value / 1257.64 - 1 == pytest.approx(0.04, abs=0.005)

    @given(
        st.floats(0.5, 10.0),
        st.floats(0.2, 1.0),
        st.floats(0.05, 0.15),
        st.floats(-0.02, 0.04),
        st.integers(0, 15),
    )
    def test_collapses_to_gordon(self, eps, payout, ke, g, n):
        res = ddm_two_stage(
            eps, g, n, ke, g, payout_ratio=payout, stable_payout_ratio=payout
        )
        expected = ddm_gordon(eps * payout * (1 + g), ke, g)
        assert res.value == pytest.approx(expected, rel=1e-10)
        assert res.value_of_extraordinary_growth == pytest.approx(0.0, abs=1e-9)

    def test_value_components_add_up(self):
        res = ddm_two_stage(
            2.0, 0.15, 7, 0.10, 0.03, payout_ratio=0.2, stable_payout_ratio=0.6
        )
        total = (
            res.value_of_assets_in_place
            + res.value_of_stable_growth
            + res.value_of_extraordinary_growth
        )
        assert total == pytest.approx(res.value)
        assert res.pv_cash_flows + res.pv_terminal_value == pytest.approx(res.value)

    def test_structural_errors(self):
        kwargs = {"payout_ratio": 0.5}
        with pytest.raises(ValueError, match="exactly one"):
            ddm_two_stage(1.0, 0.1, 5, 0.08, 0.03, **kwargs)
        with pytest.raises(ValueError, match="exactly one"):
            ddm_two_stage(
                1.0,
                0.1,
                5,
                0.08,
                0.03,
                stable_payout_ratio=0.6,
                stable_roe=0.1,
                **kwargs,
            )
        with pytest.raises(ValueError, match="n_years"):
            ddm_two_stage(1.0, 0.1, -1, 0.08, 0.03, stable_payout_ratio=0.6, **kwargs)
        with pytest.raises(TypeError, match="n_years"):
            ddm_two_stage(1.0, 0.1, 2.5, 0.08, 0.03, stable_payout_ratio=0.6, **kwargs)
        with pytest.raises(TypeError, match="scalar"):
            ddm_two_stage(
                [1.0, 2.0], 0.1, 5, 0.08, 0.03, stable_payout_ratio=0.6, **kwargs
            )

    def test_policies(self):
        kwargs = {"payout_ratio": 0.5, "stable_payout_ratio": 0.6}
        with pytest.raises(ValueError, match="stable_cost_of_equity"):
            ddm_two_stage(1.0, 0.1, 5, 0.08, 0.09, **kwargs)
        with iv.config_context(invalid="nan"):
            res = ddm_two_stage(1.0, 0.1, 5, 0.08, 0.09, **kwargs)
        assert np.isnan(res.value) and np.isnan(res.terminal_value)
        assert np.isfinite(res.pv_cash_flows)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = ddm_two_stage(1.0, 0.1, 5, 0.08, 0.09, **kwargs)
        assert np.isnan(res.value)
        with pytest.raises(ValueError, match="stable_roe"):
            ddm_two_stage(1.0, 0.1, 5, 0.08, 0.03, payout_ratio=0.5, stable_roe=0.0)


class TestThreeStage:
    @pytest.mark.book
    def test_coca_cola(self):
        # Illustration 13.8, pp. 482-484 (Russian ed.).
        ke = capm_cost_of_equity(0.035, 0.90, 0.055)
        assert ke == pytest.approx(0.0845)
        growth = fundamental_growth_eps(0.364, 0.25)
        assert growth == pytest.approx(0.0910, abs=PCT)
        res = ddm_three_stage(
            3.56,
            growth,
            5,
            5,
            ke,
            0.03,
            payout_ratio=0.636,
            stable_roe=0.15,
            stable_cost_of_equity=0.09,
        )
        t = res.projection
        assert_allclose(
            t["growth"],
            [0.091] * 5 + [0.0788, 0.0666, 0.0544, 0.0422, 0.03],
            atol=PCT,
        )
        assert_allclose(
            t["eps"],
            [3.88, 4.24, 4.62, 5.04, 5.50, 5.94, 6.33, 6.68, 6.96, 7.17],
            atol=0.005,
        )
        assert_allclose(
            t["payout_ratio"],
            [0.636] * 5 + [0.6688, 0.7016, 0.7344, 0.7672, 0.80],
            atol=PCT,
        )
        assert_allclose(
            t["dps"],
            [2.47, 2.69, 2.94, 3.21, 3.50, 3.97, 4.44, 4.90, 5.34, 5.73],
            atol=0.005,
        )
        assert_allclose(
            t["discount_rate"].iloc[5:], [0.0856, 0.0867, 0.0878, 0.0889, 0.09]
        )
        # Cumulative cost of equity (the inverse of the discount factor).
        assert_allclose(
            1 / t["discount_factor"].iloc[5:],
            [1.6286, 1.7698, 1.9252, 2.0964, 2.2850],
            atol=5e-5,
        )
        assert_allclose(
            t["present_value"],
            [2.28, 2.29, 2.31, 2.32, 2.33, 2.44, 2.51, 2.55, 2.55, 2.51],
            atol=0.005,
        )
        assert res.terminal_value == pytest.approx(98.42, abs=0.005)
        assert res.value == pytest.approx(67.15, abs=0.005)
        # The book prints the present value of the dividends as $20.89, but
        # its own table sums to $24.08, which is what $67.15 requires.
        assert res.pv_cash_flows == pytest.approx(24.08, abs=0.005)

    @given(
        st.floats(0.5, 10.0),
        st.floats(0.0, 0.3),
        st.integers(0, 8),
        st.floats(0.08, 0.14),
        st.floats(0.0, 0.03),
    )
    def test_without_transition_equals_two_stage(self, eps, g, n, ke, gn):
        kwargs = {"payout_ratio": 0.3, "stable_payout_ratio": 0.7}
        three = ddm_three_stage(eps, g, n, 0, ke, gn, **kwargs)
        two = ddm_two_stage(eps, g, n, ke, gn, **kwargs)
        assert three.value == pytest.approx(two.value, rel=1e-12)

    def test_stable_values_reached_in_last_year(self):
        res = ddm_three_stage(
            1.0,
            0.2,
            3,
            4,
            0.12,
            0.03,
            payout_ratio=0.1,
            stable_payout_ratio=0.6,
            stable_cost_of_equity=0.09,
        )
        last = res.projection.iloc[-1]
        assert last["growth"] == pytest.approx(0.03)
        assert last["payout_ratio"] == pytest.approx(0.6)
        assert last["discount_rate"] == pytest.approx(0.09)
        assert len(res.projection) == 7

    def test_transition_errors(self):
        with pytest.raises(ValueError, match="n_transition_years"):
            ddm_three_stage(
                1.0, 0.2, 3, -1, 0.12, 0.03, payout_ratio=0.1, stable_payout_ratio=0.6
            )


class TestNStage:
    def test_series_growth_keeps_years(self):
        growth = pd.Series([0.2, 0.15, 0.1], index=[2026, 2027, 2028])
        res = ddm_n_stage(
            2.0, growth, [0.2, 0.3, 0.4], 0.10, 0.03, stable_payout_ratio=0.6
        )
        assert list(res.projection.index) == [2026, 2027, 2028]
        eps = 2.0 * np.cumprod([1.2, 1.15, 1.1])
        assert_allclose(res.projection["dps"], eps * [0.2, 0.3, 0.4])
        assert res.terminal_dividend == pytest.approx(eps[-1] * 1.03 * 0.6)
        assert res.stable_cost_of_equity == pytest.approx(0.10)

    def test_changing_cost_of_equity_is_compounded(self):
        res = ddm_n_stage(
            1.0, [0.0, 0.0], 1.0, [0.10, 0.05], 0.0, stable_payout_ratio=1.0
        )
        expected = 1 / 1.1 + 1 / (1.1 * 1.05) + (1 / 0.05) / (1.1 * 1.05)
        assert res.value == pytest.approx(expected)
        assert res.stable_cost_of_equity == pytest.approx(0.05)

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="payout_ratio"):
            ddm_n_stage(1.0, [0.1, 0.1], [0.5], 0.1, 0.03, stable_payout_ratio=0.5)


class TestHModel:
    @pytest.mark.book
    def test_vodafone(self):
        # Illustration 13.7, p. 480 (Russian ed.). The text gives a 2010
        # dividend of 16.1 pence, but the computation uses 9.8 pence; growth
        # falls linearly from 6 % to 3 % over five years (H = 2.5).
        ke = capm_cost_of_equity(0.04, 1.0, 0.05)
        res = ddm_h_model(9.8, 0.06, 5, ke, 0.03)
        assert isinstance(res, HModelResult)
        assert res.value_of_stable_growth == pytest.approx(168.0, abs=0.5)
        assert res.value_of_extraordinary_growth == pytest.approx(12.0, abs=0.5)
        assert res.value == pytest.approx(180.0, abs=0.5)
        assert res.value > 173.3  # slightly undervalued

    @given(
        st.floats(0.5, 20.0),
        st.floats(0.05, 0.15),
        st.floats(-0.02, 0.04),
        st.integers(0, 20),
    )
    def test_collapses_to_gordon(self, d0, ke, g, n):
        res = ddm_h_model(d0, g, n, ke, g)
        assert res.value == pytest.approx(ddm_gordon(d0 * (1 + g), ke, g))

    def test_kinds(self):
        growth = pd.Series([0.10, 0.20], index=["a", "b"])
        res = ddm_h_model(1.0, growth, 6, 0.10, 0.03)
        assert list(res.value.index) == ["a", "b"]
        grid = ddm_h_model(1.0, np.array([[0.1], [0.2]]), np.array([4, 8]), 0.10, 0.03)
        assert grid.value.shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="greater than stable_growth"):
            ddm_h_model(1.0, 0.1, 5, 0.03, 0.03)
        with iv.config_context(invalid="nan"):
            assert np.isnan(ddm_h_model(1.0, 0.1, 5, 0.03, 0.04).value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(ddm_h_model(1.0, 0.1, -5, 0.08, 0.03).value)


class TestValueOfGrowth:
    @pytest.mark.book
    def test_procter_and_gamble(self):
        # Illustration 13.6, p. 478 (Russian ed.).
        res = ddm_value_of_growth(68.90, 3.82, 0.085, 0.03, 0.75)
        assert isinstance(res, ValueOfGrowthResult)
        assert res.value_of_assets_in_place == pytest.approx(44.94, abs=0.005)
        assert res.value_of_stable_growth == pytest.approx(8.71, abs=0.005)
        assert res.value_of_extraordinary_growth == pytest.approx(15.25, abs=0.005)

    def test_kinds_and_policy(self):
        prices = pd.Series([60.0, 70.0], index=["a", "b"])
        res = ddm_value_of_growth(prices, 3.82, 0.085, 0.03, 0.75)
        assert list(res.value_of_extraordinary_growth.index) == ["a", "b"]
        grid = ddm_value_of_growth(
            np.array([[60.0], [70.0]]), 3.82, 0.085, np.array([0.02, 0.03]), 0.75
        )
        assert grid.value_of_stable_growth.shape == (2,)
        assert grid.value_of_extraordinary_growth.shape == (2, 2)
        with pytest.raises(ValueError, match="greater than stable_growth"):
            ddm_value_of_growth(60.0, 3.82, 0.03, 0.03, 0.75)
        with iv.config_context(invalid="nan"):
            assert np.isnan(
                ddm_value_of_growth(
                    60.0, 3.82, 0.0, -0.01, 0.75
                ).value_of_assets_in_place
            )
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            ddm_value_of_growth(60.0, 3.82, 0.02, 0.03, 0.75)


def test_n_stage_inputs_matched_by_year_label():
    growth = pd.Series([0.20, 0.10], index=[2026, 2027])
    payout = pd.Series([0.6, 0.2], index=[2027, 2026])  # same years, other order
    by_label = ddm_n_stage(2.0, growth, payout, 0.10, 0.03, stable_payout_ratio=0.6)
    by_position = ddm_n_stage(
        2.0, [0.20, 0.10], [0.2, 0.6], 0.10, 0.03, stable_payout_ratio=0.6
    )
    assert by_label.value == pytest.approx(by_position.value)
    with pytest.raises(ValueError, match="same periods"):
        ddm_n_stage(
            2.0,
            growth,
            pd.Series([0.2, 0.6], index=[2026, 2030]),
            0.10,
            0.03,
            stable_payout_ratio=0.6,
        )
