from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.cost_of_capital import capm_cost_of_equity, wacc
from investval.dcf import ddm_gordon, ddm_two_stage, stable_reinvestment_rate
from investval.exceptions import InvalidInputWarning
from investval.growth import fundamental_growth_ebit, fundamental_growth_eps
from investval.multiples import (
    brand_value,
    ev_to_after_tax_ebit_stable,
    ev_to_ebit_stable,
    ev_to_ebitda_stable,
    ev_to_fcff_stable,
    ev_to_invested_capital_stable,
    ev_to_invested_capital_two_stage,
    ev_to_sales_stable,
    ev_to_sales_two_stage,
    pbv_stable,
    pbv_two_stage,
    pe_stable,
    pe_two_stage,
    peg_ratio,
    peg_stable,
    peg_two_stage,
    ps_stable,
    ps_two_stage,
)

growths = st.floats(-0.02, 0.06)
spreads = st.floats(0.01, 0.10)
payouts = st.floats(0.05, 1.0)
high_growths = st.floats(-0.05, 0.40)
years = st.integers(0, 15)


class TestPEStable:
    @pytest.mark.book
    def test_formula_of_chapter_17(self):
        # Ch. 17, p. 640 (Russian ed.): PE = payout (1 + g) / (ke - g);
        # ch. 18, p. 655: forward PE = payout / (ke - g).
        assert pe_stable(0.5, 0.10, 0.04) == pytest.approx(0.5 * 1.04 / 0.06)
        assert pe_stable(0.5, 0.10, 0.04, forward=True) == pytest.approx(0.5 / 0.06)

    @given(st.floats(0.5, 10.0), payouts, growths, spreads)
    def test_equals_gordon_value_over_earnings(self, eps, payout, g, spread):
        ke = g + spread
        value = ddm_gordon(eps * payout * (1 + g), ke, g)
        assert pe_stable(payout, ke, g) * eps == pytest.approx(value)
        assert pe_stable(payout, ke, g, forward=True) * eps * (1 + g) == pytest.approx(
            value
        )

    def test_kinds(self):
        growth = pd.Series([0.02, 0.03], index=["low", "high"])
        out = pe_stable(0.6, 0.08, growth)
        assert list(out.index) == ["low", "high"]
        grid = pe_stable(0.5, np.array([[0.08], [0.10]]), np.array([0.02, 0.04]))
        assert grid.shape == (2, 2)
        assert grid[0, 0] == pytest.approx(0.5 * 1.02 / 0.06)
        assert type(pe_stable(0.5, 0.1, 0.0)) is float

    def test_policies(self):
        with pytest.raises(ValueError, match="cost_of_equity"):
            pe_stable(0.5, 0.05, 0.05)
        with iv.config_context(invalid="nan"):
            out = pe_stable(0.5, 0.08, np.array([0.03, 0.09]))
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(pe_stable(0.5, 0.05, 0.06))


class TestPETwoStage:
    @pytest.mark.book
    def test_high_growth_firm(self):
        # Illustration 18.1 (p. 657, Russian ed.): 25 % growth and a 20 %
        # payout for five years, then 8 % growth and a 50 % payout; beta 1,
        # risk-free rate 6 %, premium 5.5 %: PE = 28.75.
        ke = capm_cost_of_equity(0.06, 1.0, 0.055)
        assert ke == pytest.approx(0.115)
        pe = pe_two_stage(
            0.25, 5, ke, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
        )
        assert pe == pytest.approx(28.75, abs=0.005)
        # Implied returns on equity: 0.25 / 0.8 = 31.25 % and 0.08 / 0.5 = 16 %.
        assert fundamental_growth_eps(0.80, 0.3125) == pytest.approx(0.25)
        assert fundamental_growth_eps(0.50, 0.16) == pytest.approx(0.08)

    @pytest.mark.book
    def test_procter_and_gamble(self):
        # Illustration 18.2 (pp. 657-658, Russian ed.): P&G in May 2011 - 10 %
        # growth, 50 % payout and an 8 % cost of equity for five years; then
        # 3 % growth, a 12 % ROE (75 % payout) and 8.5 %: PE = 18.04, and
        # 18.04 x $3.82 = $68.90, the value of the DDM of chapter 13.
        pe = pe_two_stage(
            0.10,
            5,
            0.08,
            0.03,
            payout_ratio=0.50,
            stable_roe=0.12,
            stable_cost_of_equity=0.085,
        )
        assert pe == pytest.approx(18.04, abs=0.005)
        assert pe * 3.82 == pytest.approx(68.90, abs=0.005)
        same = pe_two_stage(
            0.10,
            5,
            0.08,
            0.03,
            payout_ratio=0.50,
            stable_payout_ratio=0.75,
            stable_cost_of_equity=0.085,
        )
        assert same == pytest.approx(pe)

    @pytest.mark.book
    def test_growth_sensitivity(self):
        # Figure 18.2 (pp. 658-659, Russian ed.): the PE of illustration 18.1
        # rises with expected growth (28.75 at 25 %).
        growth = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
        pe = pe_two_stage(
            growth, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
        )
        assert np.all(np.diff(pe) > 0)
        assert pe[4] == pytest.approx(28.75, abs=0.005)

    @settings(deadline=None)
    @given(
        st.floats(0.5, 10.0),
        high_growths,
        years,
        st.floats(0.06, 0.15),
        payouts,
        payouts,
        growths,
        spreads,
    )
    def test_equals_two_stage_ddm(self, eps, g, n, ke, payout, payout_n, gn, spread):
        ke_st = gn + spread
        pe = pe_two_stage(
            g,
            n,
            ke,
            gn,
            payout_ratio=payout,
            stable_payout_ratio=payout_n,
            stable_cost_of_equity=ke_st,
        )
        ddm = ddm_two_stage(
            eps,
            g,
            n,
            ke,
            gn,
            payout_ratio=payout,
            stable_payout_ratio=payout_n,
            stable_cost_of_equity=ke_st,
        )
        assert pe * eps == pytest.approx(ddm.value, rel=1e-9)

    @given(payouts, growths, spreads, years)
    def test_collapses_to_stable(self, payout, g, spread, n):
        ke = g + spread
        stable = pe_stable(payout, ke, g)
        same_rates = pe_two_stage(
            g, n, ke, g, payout_ratio=payout, stable_payout_ratio=payout
        )
        assert same_rates == pytest.approx(stable, rel=1e-9)
        no_high_growth = pe_two_stage(
            0.30,
            0,
            0.2,
            g,
            payout_ratio=0.1,
            stable_payout_ratio=payout,
            stable_cost_of_equity=ke,
        )
        assert no_high_growth == pytest.approx(stable, rel=1e-9)

    def test_growth_equal_to_cost_of_equity(self):
        # The annuity factor tends to n / (1 + ke) times (1 + g): no 0 / 0.
        at = pe_two_stage(
            0.10, 5, 0.10, 0.03, payout_ratio=0.4, stable_payout_ratio=0.6
        )
        near = pe_two_stage(
            0.10 + 1e-7, 5, 0.10, 0.03, payout_ratio=0.4, stable_payout_ratio=0.6
        )
        assert np.isfinite(at)
        assert at == pytest.approx(near, rel=1e-6)
        assert at == pytest.approx(0.4 * 5 + 0.6 * 1.03 / 0.07, rel=1e-12)

    def test_kinds(self):
        growth = pd.Series([0.15, 0.25], index=["slow", "fast"])
        out = pe_two_stage(
            growth, 5, 0.115, 0.08, payout_ratio=0.2, stable_payout_ratio=0.5
        )
        assert isinstance(out, pd.Series)
        assert list(out.index) == ["slow", "fast"]
        assert out["fast"] == pytest.approx(28.75, abs=0.005)
        # Figure 18.3: PE against growth at several risk-free rates.
        riskfree = np.array([0.04, 0.06, 0.08, 0.10])[:, None]
        grid = pe_two_stage(
            np.array([0.05, 0.25, 0.45]),
            5,
            riskfree + 0.055,
            0.08,
            payout_ratio=0.2,
            stable_payout_ratio=0.5,
            stable_cost_of_equity=riskfree + 0.055 + 0.0,
        )
        assert grid.shape == (4, 3)
        assert grid[1, 1] == pytest.approx(28.75, abs=0.005)
        assert np.all(np.diff(grid, axis=0) < 0)
        years_grid = pe_two_stage(
            0.25,
            np.array([0, 5, 10]),
            0.115,
            0.08,
            payout_ratio=0.2,
            stable_payout_ratio=0.5,
        )
        assert years_grid.shape == (3,)
        assert (
            type(
                pe_two_stage(
                    0.1, 5, 0.08, 0.03, payout_ratio=0.5, stable_payout_ratio=0.75
                )
            )
            is float
        )

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="stable_payout_ratio"):
            pe_two_stage(0.1, 5, 0.08, 0.03, payout_ratio=0.5)
        with pytest.raises(ValueError, match="stable_payout_ratio"):
            pe_two_stage(
                0.1,
                5,
                0.08,
                0.03,
                payout_ratio=0.5,
                stable_payout_ratio=0.7,
                stable_roe=0.12,
            )

    def test_policies(self):
        kwargs = {"payout_ratio": 0.5, "stable_payout_ratio": 0.75}
        with pytest.raises(ValueError, match="stable_cost_of_equity"):
            pe_two_stage(0.1, 5, 0.08, 0.09, **kwargs)
        with pytest.raises(ValueError, match="n_years"):
            pe_two_stage(0.1, -1, 0.08, 0.03, **kwargs)
        with iv.config_context(invalid="nan"):
            out = pe_two_stage(0.1, 5, 0.08, np.array([0.03, 0.09]), **kwargs)
        assert np.isnan(out[1])
        assert np.isfinite(out[0])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(pe_two_stage(-1.5, 5, 0.08, 0.03, **kwargs))


class TestPEG:
    @pytest.mark.book
    def test_high_growth_firm(self):
        # Illustration 18.10 (p. 679, Russian ed.): the firm of illustration
        # 18.1 has a fundamental PEG of 28.75 / 25 = 1.15.
        peg = peg_two_stage(
            0.25, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
        )
        assert peg == pytest.approx(1.15, abs=0.005)

    @pytest.mark.book
    def test_u_shaped_in_growth(self):
        # Figure 18.8 (p. 680, Russian ed.): as growth rises the PEG first
        # falls and then rises.
        growth = np.linspace(0.05, 0.50, 10)
        peg = peg_two_stage(
            growth, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
        )
        lowest = int(np.argmin(peg))
        assert 0 < lowest < len(growth) - 1
        assert np.all(np.diff(peg[: lowest + 1]) < 0)
        assert np.all(np.diff(peg[lowest:]) > 0)

    @given(payouts, high_growths.filter(lambda g: g > 0.001), years, payouts)
    def test_equals_pe_over_growth(self, payout, g, n, payout_n):
        kwargs = {"payout_ratio": payout, "stable_payout_ratio": payout_n}
        pe = pe_two_stage(g, n, 0.12, 0.03, **kwargs)
        assert peg_two_stage(g, n, 0.12, 0.03, **kwargs) == pytest.approx(
            peg_ratio(pe, g)
        )

    def test_stable(self):
        assert peg_stable(0.6, 0.08, 0.03) == pytest.approx(
            pe_stable(0.6, 0.08, 0.03) / 3.0
        )
        out = peg_stable(0.6, 0.08, pd.Series([0.02, 0.03], index=["a", "b"]))
        assert list(out.index) == ["a", "b"]

    def test_policies(self):
        kwargs = {"payout_ratio": 0.2, "stable_payout_ratio": 0.5}
        with pytest.raises(ValueError, match="growth must be positive"):
            peg_two_stage(0.0, 5, 0.115, 0.08, **kwargs)
        with pytest.raises(ValueError, match="growth must be positive"):
            peg_stable(0.6, 0.08, -0.01)
        with iv.config_context(invalid="nan"):
            out = peg_two_stage(np.array([-0.05, 0.25]), 5, 0.115, 0.08, **kwargs)
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(1.15, abs=0.005)


class TestPEIllustrations:
    @pytest.mark.book
    def test_pe_over_time(self):
        # Illustration 18.3 (p. 662, Russian ed.): payout 50 %, growth =
        # inflation + real GNP growth, cost of equity = T-bond rate + 5.5 %.
        assert pe_stable(0.5, 0.11 + 0.055, 0.05 + 0.03) == pytest.approx(
            6.35, abs=0.005
        )
        assert pe_stable(0.5, 0.06 + 0.055, 0.04 + 0.025) == pytest.approx(
            10.65, abs=0.005
        )

    @pytest.mark.book
    def test_pe_across_markets(self):
        # Illustration 18.5 (pp. 664-665, Russian ed.).
        assert pe_stable(0.5, 0.10 + 0.04, 0.04 + 0.02) == pytest.approx(
            6.625, abs=0.0005
        )
        assert pe_stable(0.5, 0.05 + 0.055, 0.04 + 0.03) == pytest.approx(
            15.29, abs=0.005
        )

    @pytest.mark.book
    def test_higher_beta(self):
        # Ch. 18, p. 660 (Russian ed.): the firm of illustration 18.1 with a
        # beta of 1.5 (cost of equity 14.25 %) has a PE of 14.87.
        ke = capm_cost_of_equity(0.06, 1.5, 0.055)
        pe = pe_two_stage(0.25, 5, ke, 0.08, payout_ratio=0.2, stable_payout_ratio=0.5)
        assert pe == pytest.approx(14.87, abs=0.005)


class TestPBV:
    @pytest.mark.book
    def test_vodafone(self):
        # Illustration 19.1 (pp. 713-714, Russian ed.): ROE = 7968 / 90810 =
        # 8.77 %, payout 55.82 %, growth 3.88 %, cost of equity 9 %; both forms
        # of the formula give 0.96. (The book prints the payout as
        # 4468 / 7968 = 55.82 %, but 4468 / 7968 = 56.07 %; the printed growth
        # 3.88 % follows from 55.82 %.)
        roe = 7968 / 90810
        assert roe == pytest.approx(0.0877, abs=0.00005)
        printed_payout = 4468 / 7968
        assert printed_payout == pytest.approx(0.5607, abs=0.00005)
        growth = fundamental_growth_eps(1 - 0.5582, roe)
        assert growth == pytest.approx(0.0388, abs=0.00005)
        ke = capm_cost_of_equity(0.04, 1.0, 0.05)
        assert pbv_stable(0.0877, ke, 0.0388, payout_ratio=0.5582) == pytest.approx(
            0.96, abs=0.005
        )
        assert pbv_stable(0.0877, ke, 0.0388) == pytest.approx(0.96, abs=0.005)

    @pytest.mark.book
    def test_jenapharm(self):
        # Illustration 19.2 (p. 714, Russian ed.): ROE = 9 / 58 = 15.52 %,
        # cost of equity 7 % + 1.25 x 3.5 % = 11.375 %, growth 5 %: PBV 1.65
        # and a value of equity of 58 x 1.65 = DM 95.7 million.
        ke = capm_cost_of_equity(0.07, 1.25, 0.035)
        assert ke == pytest.approx(0.11375)
        pbv = pbv_stable(9 / 58, ke, 0.05)
        assert pbv == pytest.approx(1.65, abs=0.005)
        assert 58 * pbv == pytest.approx(95.7, abs=0.05)

    @pytest.mark.book
    def test_high_growth_firm(self):
        # Illustration 19.3 (p. 717, Russian ed.): ROE 25 %, growth 20 % (so a
        # 20 % payout) for five years, then 8 % and a 68 % payout: PBV 7.89.
        pbv = pbv_two_stage(0.25, 0.20, 5, 0.115, 0.08, stable_payout_ratio=0.68)
        assert pbv == pytest.approx(7.89, abs=0.005)
        explicit = pbv_two_stage(
            0.25, 0.20, 5, 0.115, 0.08, payout_ratio=0.2, stable_payout_ratio=0.68
        )
        assert explicit == pytest.approx(pbv)

    @pytest.mark.book
    def test_nestle_potential_payout(self):
        # Illustration 19.4 (pp. 717-718, Russian ed.): ROE 21.35 %, potential
        # payout (FCFE / net income) 62.83 %, growth 7.94 % for five years at a
        # 6.9 % cost of equity; then 2.5 % growth and a 10 % ROE: PBV 4.61. The
        # book uses the rounded growth 7.94 % (0.2135 x 0.3717 = 7.9358 %
        # gives 4.60).
        pbv = pbv_two_stage(
            0.2135, 0.0794, 5, 0.069, 0.025, payout_ratio=0.6283, stable_roe=0.10
        )
        assert pbv == pytest.approx(4.61, abs=0.005)

    @pytest.mark.book
    def test_lower_roe(self):
        # Illustration 19.5 (pp. 718-719, Russian ed.): ROE 12 %, growth
        # 0.8 x 12 % = 9.6 %, stable payout 1 - 8 / 12 = 33.33 %: PBV 1.25.
        growth = fundamental_growth_eps(0.8, 0.12)
        assert growth == pytest.approx(0.096)
        pbv = pbv_two_stage(0.12, growth, 5, 0.115, 0.08, stable_roe=0.12)
        assert pbv == pytest.approx(1.25, abs=0.005)
        # Keeping the 68 % stable payout instead would give 2.42.
        assert pbv_two_stage(
            0.12, growth, 5, 0.115, 0.08, stable_payout_ratio=0.68
        ) == pytest.approx(2.42, abs=0.005)

    @pytest.mark.book
    def test_spread_drives_pbv(self):
        # Figure 19.2 (p. 719, Russian ed.): PBV against ROE - ke from 13.5 %
        # to -3.5 % for the firm of illustrations 19.3 and 19.5.
        spread = np.arange(0.135, -0.0351, -0.01)
        roe = 0.115 + spread
        pbv = pbv_two_stage(roe, 0.8 * roe, 5, 0.115, 0.08, stable_roe=roe)
        assert np.all(np.diff(pbv) < 0)
        assert pbv[0] == pytest.approx(7.89, abs=0.005)
        assert pbv[13] == pytest.approx(1.25, abs=0.005)
        assert pbv[-1] == pytest.approx(0.070, abs=0.0005)

    @given(st.floats(0.05, 0.4), payouts, growths, spreads)
    def test_identities(self, roe, payout, g, spread):
        ke = g + spread
        assert pbv_stable(
            roe, ke, g, payout_ratio=payout, forward=False
        ) == pytest.approx(roe * pe_stable(payout, ke, g))
        assert pbv_two_stage(
            roe, 0.12, 5, ke, g, payout_ratio=payout, stable_payout_ratio=payout
        ) == pytest.approx(
            roe
            * pe_two_stage(
                0.12, 5, ke, g, payout_ratio=payout, stable_payout_ratio=payout
            )
        )
        # Stable growth with the fundamental payout: (ROE - g) / (ke - g).
        assert pbv_stable(roe, ke, g) == pytest.approx((roe - g) / (ke - g))
        # Price equals book value when ROE equals the cost of equity.
        assume(ke > 0.001)
        assert pbv_stable(ke, ke, g) == pytest.approx(1.0)

    def test_two_stage_without_high_growth(self):
        out = pbv_two_stage(0.15, 0.2, 0, 0.10, 0.03, stable_roe=0.12)
        expected = pbv_stable(0.15, 0.10, 0.03, payout_ratio=0.75, forward=False)
        assert out == pytest.approx(expected)

    def test_kinds(self):
        roe = pd.Series([0.08, 0.12, 0.16], index=["a", "b", "c"])
        out = pbv_stable(roe, 0.09, 0.03)
        assert list(out.index) == ["a", "b", "c"]
        assert out["b"] == pytest.approx(1.5)
        grid = pbv_two_stage(
            np.array([0.10, 0.20]),
            0.10,
            5,
            np.array([[0.09], [0.11]]),
            0.03,
            stable_roe=0.12,
        )
        assert grid.shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="cost_of_equity"):
            pbv_stable(0.10, 0.05, 0.06)
        with pytest.raises(ValueError, match="roe must be positive"):
            pbv_stable(-0.05, 0.09, 0.03)
        with iv.config_context(invalid="nan"):
            out = pbv_stable(np.array([0.10, -0.05]), 0.09, 0.03)
        assert np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(pbv_two_stage(0.15, 0.1, 5, 0.09, 0.10, stable_roe=0.12))


class TestPS:
    @pytest.mark.book
    def test_high_growth_firm(self):
        # Illustration 20.1 (p. 757, Russian ed.): net margin 10 %, otherwise
        # the inputs of illustration 18.1 with 20 % growth: PS 2.35.
        ps = ps_two_stage(
            0.10, 0.20, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
        )
        assert ps == pytest.approx(2.35, abs=0.005)

    @pytest.mark.book
    def test_whole_foods(self):
        # Illustration 20.2 (p. 758, Russian ed.): net margin 246 / 9006 =
        # 2.73 %, ROE 246 / 1628 = 15.11 %, payout 1 - 10 % / 15.11 % = 33.82 %
        # for ten years at 8.5 %; then 3 % growth, a 10 % ROE and 8 %: PS 0.55
        # (actual 1.11). The printed formula discounts the terminal value at
        # 1.10^10 instead of 1.085^10 (which gives 0.49); the printed result
        # uses 1.085^10.
        margin, roe = 246 / 9006, 246 / 1628
        assert (margin, roe) == (
            pytest.approx(0.0273, abs=0.00005),
            pytest.approx(0.1511, abs=0.00005),
        )
        payout = 1 - 0.10 / roe
        assert payout == pytest.approx(0.3382, abs=0.00005)
        ke = capm_cost_of_equity(0.035, 1.0, 0.05)
        ke_stable = capm_cost_of_equity(0.035, 0.9, 0.05)
        ps = ps_two_stage(
            margin,
            0.10,
            10,
            ke,
            0.03,
            payout_ratio=payout,
            stable_roe=0.10,
            stable_cost_of_equity=ke_stable,
        )
        assert ps == pytest.approx(0.55, abs=0.005)
        # Illustration 20.6 (p. 766): value of equity at the current premium
        # pricing, 4967.36.
        assert ps * 9006 == pytest.approx(4967.36, abs=0.005)

    @pytest.mark.book
    def test_whole_foods_lower_prices(self):
        # Illustration 20.6 (p. 766, Russian ed.): a 10 % price cut lowers the
        # net margin to 2.5 % and raises sales to book equity by 15 % to
        # 6.36 (5.53 x 1.15), so ROE = 15.90 % and the payout 37.10 %, with
        # revenue of 10,356.90. Following illustration 20.2 this gives PS 0.514
        # and a value of 5,320; the book prints 0.56 and 5,812.63, which come
        # from multiplying by the old margin of 2.73 % (its printed formula
        # also has the wrong rates and stable payout).
        roe = 0.025 * 5.53 * 1.15
        assert roe == pytest.approx(0.1590, abs=0.00005)
        payout = 1 - 0.10 / roe
        assert payout == pytest.approx(0.3710, abs=0.00005)
        ps = ps_two_stage(
            0.025,
            0.10,
            10,
            0.085,
            0.03,
            payout_ratio=payout,
            stable_roe=0.10,
            stable_cost_of_equity=0.08,
        )
        assert ps == pytest.approx(0.5137, abs=0.00005)
        assert ps * 9006 * 1.15 == pytest.approx(5319.98, abs=0.005)

    @pytest.mark.book
    def test_margin_falls(self):
        # Illustration 20.4 (pp. 762-763, Russian ed.): the margin halves to 5 %,
        # so growth falls to 0.8 x 0.05 x 2.5 = 10 %: PS 0.77. (The printed
        # formula has 1.03 for 1.08 in the stable term.)
        growth = fundamental_growth_eps(0.8, 0.05 * 2.5)
        assert growth == pytest.approx(0.10)
        ps = ps_two_stage(
            0.05, growth, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
        )
        assert ps == pytest.approx(0.77, abs=0.005)

    @pytest.mark.book
    def test_margin_sensitivity(self):
        # Figure 20.2 (p. 763, Russian ed.): PS against the net margin, sales
        # over book value held at 2.5 so growth is 2 x margin.
        margin = np.linspace(0.10, 0.0, 11)
        ps = ps_two_stage(
            margin,
            2 * margin,
            5,
            0.115,
            0.08,
            payout_ratio=0.20,
            stable_payout_ratio=0.50,
        )
        assert np.all(np.diff(ps) < 0)
        assert ps[0] == pytest.approx(2.35, abs=0.005)
        assert ps[5] == pytest.approx(0.77, abs=0.005)
        assert ps[-1] == 0.0

    @pytest.mark.book
    def test_pricing_strategies(self):
        # Illustration 20.5 (p. 765, Russian ed.): high margin (10 %, sales /
        # book value 2.5, growth 20 %) against low margin (5 %, 4.0, growth
        # 16 %), book value $10 a share. Price = PS x sales/BV x BV.
        high = ps_two_stage(
            0.10, 0.20, 5, 0.115, 0.08, payout_ratio=0.2, stable_payout_ratio=0.5
        )
        assert high * 2.5 * 10 == pytest.approx(58.83, abs=0.005)
        growth_low = fundamental_growth_eps(0.8, 0.05 * 4.0)
        assert growth_low == pytest.approx(0.16)
        low = ps_two_stage(
            0.05, growth_low, 5, 0.115, 0.08, payout_ratio=0.2, stable_payout_ratio=0.5
        )
        # The printed formula shows a stable payout of 0.05 for 0.50.
        assert low == pytest.approx(0.9966, abs=0.00005)
        assert low * 4.0 * 10 == pytest.approx(39.86, abs=0.005)

    @given(st.floats(0.01, 0.3), payouts, growths, spreads)
    def test_identities(self, margin, payout, g, spread):
        ke = g + spread
        assert ps_stable(margin, payout, ke, g) == pytest.approx(
            margin * pe_stable(payout, ke, g)
        )
        assert ps_stable(margin, payout, ke, g, forward=True) * (
            1 + g
        ) == pytest.approx(ps_stable(margin, payout, ke, g))
        assert ps_two_stage(
            margin,
            0.2,
            0,
            0.3,
            g,
            payout_ratio=0.1,
            stable_payout_ratio=payout,
            stable_cost_of_equity=ke,
        ) == pytest.approx(ps_stable(margin, payout, ke, g))

    def test_kinds_and_policies(self):
        margin = pd.Series([0.05, 0.10], index=["lo", "hi"])
        out = ps_two_stage(
            margin, 0.2, 5, 0.115, 0.08, payout_ratio=0.2, stable_payout_ratio=0.5
        )
        assert list(out.index) == ["lo", "hi"]
        with pytest.raises(ValueError, match="cost_of_equity"):
            ps_stable(0.1, 0.5, 0.05, 0.05)
        with iv.config_context(invalid="nan"):
            assert np.isnan(ps_stable(0.1, 0.5, 0.05, 0.06))


class TestEVToSales:
    @pytest.mark.book
    def test_coca_cola(self):
        # Illustration 20.3 (pp. 760-761, Russian ed.): after-tax operating
        # margin 14.43 %, reinvestment rate 60 % and growth 9.60 % for ten
        # years at a cost of capital of 8.03 %; then 3.5 % growth, a 12 %
        # return on capital (reinvestment 29.17 %) and 7.74 %: EV/S = 3.51.
        # (The printed formula's first denominator reads "0.09 - 0.10" for
        # 0.0803 - 0.096.)
        kc = wacc(capm_cost_of_equity(0.035, 0.9, 0.055), 0.045, 0.40, 0.0723)
        assert kc == pytest.approx(0.0803, abs=0.00005)
        kc_stable = wacc(capm_cost_of_equity(0.035, 1.0, 0.055), 0.045, 0.40, 0.20)
        assert kc_stable == pytest.approx(0.0774, abs=0.00005)
        assert stable_reinvestment_rate(0.035, 0.12) == pytest.approx(0.2917, abs=5e-5)
        assert fundamental_growth_ebit(0.60, 0.16) == pytest.approx(0.096)
        ev_s = ev_to_sales_two_stage(
            0.1443,
            0.096,
            10,
            0.0803,
            0.035,
            reinvestment_rate=0.60,
            stable_reinvestment_rate=0.2917,
            stable_cost_of_capital=0.0774,
        )
        assert ev_s == pytest.approx(3.51, abs=0.005)
        # Value 35,119 x 3.508 = 123,197 against an enterprise value of
        # 152,200 + 11,859 - 4,979 = 159,080: overvalued by 23 %.
        value = 35119 * ev_s
        assert (159080 - value) / 159080 == pytest.approx(0.23, abs=0.005)

    @pytest.mark.book
    def test_coca_cola_unrounded(self):
        # Illustration 20.8 (p. 771, Russian ed.) repeats the valuation with
        # unrounded inputs: $123,199 million (illustration 20.3 prints 123,197,
        # i.e. 35,119 x 3.508). Margin 8449 x 0.6 / 35119, sales to capital
        # 35119 / 31679, debt ratio 11859 / (152200 + 11859).
        margin = 8449 * 0.6 / 35119
        roc = margin * 35119 / 31679
        kc = wacc(0.0845, 0.045, 0.40, 11859 / (152200 + 11859))
        value = 35119 * ev_to_sales_two_stage(
            margin,
            0.6 * roc,
            10,
            kc,
            0.035,
            reinvestment_rate=0.6,
            stable_roc=0.12,
            stable_cost_of_capital=0.0774,
        )
        assert value == pytest.approx(123199, abs=0.5)

    @given(st.floats(0.02, 0.3), st.floats(0.0, 0.9), growths, spreads)
    def test_identities(self, margin, rir, g, spread):
        kc = g + spread
        stable = ev_to_sales_stable(margin, rir, kc, g, forward=False)
        assert ev_to_sales_two_stage(
            margin, g, 7, kc, g, reinvestment_rate=rir, stable_reinvestment_rate=rir
        ) == pytest.approx(stable)
        assert ev_to_sales_stable(margin, rir, kc, g) * (1 + g) == pytest.approx(stable)
        assert ev_to_sales_stable(margin, rir, kc, g) == pytest.approx(
            margin * ev_to_after_tax_ebit_stable(rir, kc, g)
        )

    def test_kinds_and_policies(self):
        margin = pd.Series([0.05, 0.10], index=["x", "y"])
        out = ev_to_sales_stable(margin, 0.3, 0.09, 0.03)
        assert list(out.index) == ["x", "y"]
        grid = ev_to_sales_two_stage(
            np.array([0.05, 0.10]),
            np.array([[0.05], [0.10]]),
            5,
            0.09,
            0.03,
            reinvestment_rate=0.5,
            stable_roc=0.10,
        )
        assert grid.shape == (2, 2)
        with pytest.raises(ValueError, match="stable_reinvestment_rate"):
            ev_to_sales_two_stage(0.1, 0.1, 5, 0.09, 0.03, reinvestment_rate=0.5)
        with pytest.raises(ValueError, match="cost_of_capital"):
            ev_to_sales_stable(0.1, 0.3, 0.03, 0.04)
        with iv.config_context(invalid="nan"):
            assert np.isnan(
                ev_to_sales_two_stage(
                    0.1, 0.1, 5, 0.09, 0.03, reinvestment_rate=0.5, stable_roc=-0.1
                )
            )


class TestBrandValue:
    @pytest.mark.book
    def test_famous_and_nofrills(self):
        # Illustration 20.7 (pp. 768-769, Russian ed.): after-tax operating
        # margins of 10 % and 5 % with sales to capital of 2.5 and an 80 %
        # reinvestment rate give growth of 20 % and 10 %; EV/S 2.35 and 0.77.
        # The printed formulas use 8 % stable growth (the text says 6 %).
        # Brand = (2.3530 - 0.7689) x $2.5 billion = $3.96 billion; the book
        # prints $3.95 billion from the rounded multiples.
        famous_growth = fundamental_growth_ebit(0.8, 0.10 * 2.5)
        generic_growth = fundamental_growth_ebit(0.8, 0.05 * 2.5)
        assert (famous_growth, generic_growth) == (
            pytest.approx(0.20),
            pytest.approx(0.10),
        )
        kwargs = {"reinvestment_rate": 0.8, "stable_reinvestment_rate": 0.5}
        famous = ev_to_sales_two_stage(0.10, famous_growth, 5, 0.115, 0.08, **kwargs)
        generic = ev_to_sales_two_stage(0.05, generic_growth, 5, 0.115, 0.08, **kwargs)
        assert famous == pytest.approx(2.35, abs=0.005)
        assert generic == pytest.approx(0.77, abs=0.005)
        assert brand_value(2.5, famous, generic) == pytest.approx(3.960, abs=0.0005)
        assert brand_value(2.5, 2.35, 0.77) == pytest.approx(3.95)

    @pytest.mark.book
    def test_coca_cola_brand(self):
        # Illustration 20.8 (pp. 769-772, Russian ed.): Coca-Cola valued with
        # a generic firm's (Cott's) returns. Unrounded inputs, as the book's
        # tables need: Coca-Cola margin 8449 x 0.6 / 35119, invested capital
        # 31,679; Cott margin 99 x 0.6 / 1803, sales to capital 1803 / 626.
        # All cases: 60 % reinvestment for ten years, 3.5 % stable growth at a
        # 7.74 % cost of capital; without the brand the stable return on
        # capital equals the cost of capital.
        revenue, capital = 35119, 31679
        coke_margin = 8449 * 0.6 / revenue
        coke_roc = coke_margin * revenue / capital
        cott_margin = 99 * 0.6 / 1803
        cott_roc = cott_margin * 1803 / 626
        assert (coke_roc, cott_roc) == (
            pytest.approx(0.1600, abs=0.00005),
            pytest.approx(0.0949, abs=0.00005),
        )
        kc = wacc(0.0845, 0.045, 0.40, 11859 / (152200 + 11859))
        kc_cott = wacc(capm_cost_of_equity(0.035, 1.25, 0.055), 0.06, 0.40, 345 / 1154)
        assert (kc, kc_cott) == (
            pytest.approx(0.0803, abs=0.00005),
            pytest.approx(0.0835, abs=0.00005),
        )
        common = {"reinvestment_rate": 0.6, "stable_cost_of_capital": 0.0774}
        branded = revenue * ev_to_sales_two_stage(
            coke_margin, 0.6 * coke_roc, 10, kc, 0.035, stable_roc=0.12, **common
        )
        assert branded == pytest.approx(123199, abs=0.5)
        # 1. Cott's margin with Coca-Cola's sales to capital: EV 12,325.
        roc_1 = cott_margin * revenue / capital
        generic_1 = revenue * ev_to_sales_two_stage(
            cott_margin, 0.6 * roc_1, 10, kc, 0.035, stable_roc=0.0774, **common
        )
        assert generic_1 == pytest.approx(12325, abs=0.5)
        assert brand_value(revenue, branded / revenue, generic_1 / revenue) == (
            pytest.approx(110874, abs=0.5)
        )
        # 2. Cott's return on capital on Coca-Cola's invested capital: 42,968.
        generic_2 = capital * ev_to_invested_capital_two_stage(
            cott_roc, 0.6 * cott_roc, 10, kc, 0.035, stable_roc=0.0774, **common
        )
        assert generic_2 == pytest.approx(42968, abs=0.5)
        assert branded - generic_2 == pytest.approx(80231, abs=0.5)
        # 3. A return on capital equal to the cost of capital: 33,819.
        generic_3 = capital * ev_to_invested_capital_two_stage(
            kc, 0.6 * kc, 10, kc, 0.035, stable_roc=0.0774, **common
        )
        assert generic_3 == pytest.approx(33819, abs=0.5)
        assert branded - generic_3 == pytest.approx(89380, abs=0.5)

    def test_kinds(self):
        out = brand_value(pd.Series([100.0, 200.0], index=["a", "b"]), 2.0, 1.5)
        assert out.to_dict() == {"a": 50.0, "b": 100.0}


class TestEVToInvestedCapital:
    @given(st.floats(0.03, 0.4), growths, spreads)
    def test_stable_identities(self, roc, g, spread):
        kc = g + spread
        assert ev_to_invested_capital_stable(roc, kc, g) == pytest.approx(
            (roc - g) / (kc - g)
        )
        two_stage = ev_to_invested_capital_two_stage(
            roc, g, 4, kc, g, reinvestment_rate=0.3, stable_reinvestment_rate=0.3
        )
        assert two_stage == pytest.approx(
            ev_to_invested_capital_stable(
                roc, kc, g, reinvestment_rate=0.3, forward=False
            )
        )
        # Value equals invested capital when ROC equals the cost of capital.
        assume(kc > 0.001)
        assert ev_to_invested_capital_stable(kc, kc, g) == pytest.approx(1.0)

    def test_review_question_zapata(self):
        # Review question 9 of ch. 19 (p. 749, Russian ed.; no printed answer):
        # after-tax ROC 15 % and growth 12 % for ten years at 10 %, then 4 %
        # growth, a 12 % ROC and 9 %.
        out = ev_to_invested_capital_two_stage(
            0.15, 0.12, 10, 0.10, 0.04, stable_roc=0.12, stable_cost_of_capital=0.09
        )
        assert out == pytest.approx(2.822, abs=0.0005)

    def test_kinds_and_policies(self):
        roc = pd.Series([0.08, 0.15], index=["a", "b"])
        out = ev_to_invested_capital_stable(roc, 0.09, 0.03)
        assert list(out.index) == ["a", "b"]
        with pytest.raises(ValueError, match="roc must be positive"):
            ev_to_invested_capital_stable(-0.02, 0.09, 0.03)
        with iv.config_context(invalid="nan"):
            out = ev_to_invested_capital_two_stage(
                np.array([0.15, -0.1]), 0.1, 5, 0.09, 0.03, stable_roc=0.1
            )
        assert np.isnan(out[1])


class TestEVToEBITDA:
    @pytest.mark.book
    def test_castillo_cable(self):
        # Illustration 18.15 (p. 697, Russian ed.): reinvestment / EBITDA =
        # 0.45 - 0.20 = 0.25, EV/EBITDA = [(1 - 0.36) - 0.2(1 - 0.36) - 0.25] /
        # (0.10 - 0.05) = 5.24; the implied return on capital is 10.24 %.
        ev = ev_to_ebitda_stable(0.36, 0.20, 0.10, 0.05, reinvestment_to_ebitda=0.25)
        assert ev == pytest.approx(5.24, abs=0.005)
        rir = 0.25 / ((1 - 0.2) * (1 - 0.36))
        assert 0.05 / rir == pytest.approx(0.1024, abs=0.00005)
        assert ev_to_ebitda_stable(0.36, 0.20, 0.10, 0.05, roc=0.05 / rir) == (
            pytest.approx(ev)
        )

    @pytest.mark.book
    def test_figures(self):
        # Figures 18.15-18.17 (pp. 698-699, Russian ed.), values read from the
        # Castillo Cable model.
        tax = np.linspace(0.0, 0.5, 6)
        by_tax = ev_to_ebitda_stable(tax, 0.20, 0.10, 0.05, reinvestment_to_ebitda=0.25)
        assert_allclose(by_tax, [11.0, 9.4, 7.8, 6.2, 4.6, 3.0])
        net_capex = np.linspace(0.0, 0.30, 7)
        by_capex = ev_to_ebitda_stable(
            0.36, 0.20, 0.10, 0.05, reinvestment_to_ebitda=net_capex
        )
        assert_allclose(by_capex, [10.24, 9.24, 8.24, 7.24, 6.24, 5.24, 4.24])
        roc = np.array([0.06, 0.10, 0.15])
        wacc_grid = np.array([[0.10], [0.09], [0.08]])
        by_roc = ev_to_ebitda_stable(0.36, 0.20, wacc_grid, 0.05, roc=roc)
        assert_allclose(
            by_roc,
            [[1.71, 5.12, 6.83], [2.13, 6.40, 8.53], [2.84, 8.53, 11.38]],
            atol=0.005,
        )

    @given(
        st.floats(0.0, 0.5), st.floats(0.0, 0.5), st.floats(0.0, 0.9), growths, spreads
    )
    def test_variants_box(self, tax, da, rir, g, spread):
        # Box "Value multiples: variants" (p. 701, Russian ed.).
        kc = g + spread
        assert ev_to_after_tax_ebit_stable(rir, kc, g) == pytest.approx(
            (1 - rir) * ev_to_fcff_stable(kc, g)
        )
        assert ev_to_ebit_stable(tax, rir, kc, g) == pytest.approx(
            (1 - tax) * ev_to_after_tax_ebit_stable(rir, kc, g)
        )
        assert ev_to_ebitda_stable(
            tax, da, kc, g, reinvestment_to_ebitda=rir * (1 - tax) * (1 - da)
        ) == pytest.approx((1 - da) * ev_to_ebit_stable(tax, rir, kc, g), abs=1e-9)
        assert ev_to_fcff_stable(kc, g, forward=False) == pytest.approx(
            (1 + g) / (kc - g)
        )

    def test_kinds_and_policies(self):
        tax = pd.Series([0.2, 0.4], index=["low", "high"])
        out = ev_to_ebitda_stable(tax, 0.2, 0.1, 0.05, reinvestment_to_ebitda=0.25)
        assert list(out.index) == ["low", "high"]
        assert ev_to_ebitda_stable(
            0.36, 0.2, 0.1, 0.05, reinvestment_to_ebitda=0.25, forward=False
        ) == pytest.approx(5.24 * 1.05)
        with pytest.raises(ValueError, match="reinvestment_to_ebitda"):
            ev_to_ebitda_stable(0.36, 0.2, 0.1, 0.05)
        with pytest.raises(ValueError, match="cost_of_capital"):
            ev_to_fcff_stable(0.05, 0.05)
        with iv.config_context(invalid="nan"):
            assert np.isnan(ev_to_ebitda_stable(0.36, 0.2, 0.1, 0.05, roc=0.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(ev_to_ebit_stable(0.3, 0.4, 0.04, 0.05))


# Functions of the module with their positional inputs, for the kinds tests
# below; the two-stage functions with ``n_years=0`` equal the stable ones with
# ``forward=False``.
TWO_STAGE_AT_ZERO = {
    "pe": (
        lambda x, g: pe_two_stage(
            0.1, 0, 0.09, g, payout_ratio=0.3, stable_payout_ratio=x
        ),
        lambda x, g: pe_stable(x, 0.09, g),
    ),
    "pbv": (
        lambda x, g: pbv_two_stage(
            x, 0.1, 0, 0.09, g, payout_ratio=0.5, stable_payout_ratio=0.5
        ),
        lambda x, g: pbv_stable(x, 0.09, g, payout_ratio=0.5, forward=False),
    ),
    "ps": (
        lambda x, g: ps_two_stage(
            x, 0.1, 0, 0.09, g, payout_ratio=0.5, stable_payout_ratio=0.5
        ),
        lambda x, g: ps_stable(x, 0.5, 0.09, g),
    ),
    "ev_to_sales": (
        lambda x, g: ev_to_sales_two_stage(
            x, 0.1, 0, 0.09, g, reinvestment_rate=0.4, stable_reinvestment_rate=0.4
        ),
        lambda x, g: ev_to_sales_stable(x, 0.4, 0.09, g, forward=False),
    ),
    "ev_to_invested_capital": (
        lambda x, g: ev_to_invested_capital_two_stage(
            x, 0.1, 0, 0.09, g, reinvestment_rate=0.4, stable_reinvestment_rate=0.4
        ),
        lambda x, g: ev_to_invested_capital_stable(
            x, 0.09, g, reinvestment_rate=0.4, forward=False
        ),
    ),
}


class TestInputKinds:
    """Lists, nullable dtypes and pandas labels across the module."""

    def test_sequences_for_reinvestment_rates(self):
        # Regression: lists and tuples failed with "unsupported operand type(s)
        # for -: 'float' and 'list'" (arithmetic before the inputs were coerced).
        for rates in ([0.3, 0.4], (0.3, 0.4)):
            expected = ev_to_sales_stable(0.12, np.array(rates), 0.0774, 0.035)
            assert_allclose(ev_to_sales_stable(0.12, rates, 0.0774, 0.035), expected)
        assert_allclose(
            ev_to_after_tax_ebit_stable([0.4, 0.5], 0.10, 0.05), [12.0, 10.0]
        )
        assert_allclose(
            ev_to_invested_capital_stable(
                0.12, 0.10, 0.04, reinvestment_rate=[0.3, 0.4]
            ),
            [0.12 * 0.7 / 0.06, 0.12 * 0.6 / 0.06],
        )
        two_stage = {
            "high": lambda rir: ev_to_sales_two_stage(
                0.1443, 0.096, 10, 0.0803, 0.035, reinvestment_rate=rir, stable_roc=0.12
            ),
            "stable": lambda rir: ev_to_sales_two_stage(
                0.1443,
                0.096,
                10,
                0.0803,
                0.035,
                reinvestment_rate=0.6,
                stable_reinvestment_rate=rir,
            ),
            "capital": lambda rir: ev_to_invested_capital_two_stage(
                0.15, 0.12, 10, 0.10, 0.04, reinvestment_rate=rir, stable_roc=0.12
            ),
        }
        for func in two_stage.values():
            assert_allclose(func([0.6, 0.3]), [func(0.6), func(0.3)])

    @pytest.mark.parametrize("family", sorted(TWO_STAGE_AT_ZERO))
    def test_frame_and_series_pair_by_label(self, family):
        # Regression: the two-stage functions computed on raw arrays paired a
        # Series with the columns of a DataFrame by position, so a Series in
        # another order than the columns gave the numbers of the wrong column.
        two_stage, stable = TWO_STAGE_AT_ZERO[family]
        table = pd.DataFrame({"X": [0.5, 0.6], "Y": [0.4, 0.3]}, index=["r1", "r2"])
        growth = pd.Series({"Y": 0.04, "X": 0.02})
        out = two_stage(table, growth)
        assert isinstance(out, pd.DataFrame)
        assert list(out.index) == ["r1", "r2"]
        assert list(out.columns) == ["X", "Y"]
        for row in out.index:
            for column in out.columns:
                assert out.loc[row, column] == pytest.approx(
                    two_stage(table.loc[row, column], growth[column])
                )
        pd.testing.assert_frame_equal(out, stable(table, growth))

    def test_series_labelling_rows_of_a_frame(self):
        # A Series indexed by the row labels of a table pairs with its rows
        # (the rule apply_mask follows); pandas arithmetic alone would give a
        # table of nan with the union of the labels as columns.
        table = pd.DataFrame({"X": [0.5, 0.6], "Y": [0.4, 0.3]}, index=["r1", "r2"])
        growth = pd.Series({"r2": 0.04, "r1": 0.02})
        for two_stage, stable in TWO_STAGE_AT_ZERO.values():
            out = two_stage(table, growth)
            assert list(out.columns) == ["X", "Y"]
            assert out.loc["r2", "Y"] == pytest.approx(two_stage(0.3, 0.04))
            pd.testing.assert_frame_equal(out, stable(table, growth))

    def test_frame_with_series_of_other_labels(self):
        # Labels missing from one input give nan there, as in pandas.
        table = pd.DataFrame({"X": [0.5, 0.6], "Y": [0.4, 0.3]}, index=["r1", "r2"])
        growth = pd.Series({"Y": 0.04, "Z": 0.02})
        out = pe_two_stage(
            0.1, 0, 0.09, growth, payout_ratio=0.3, stable_payout_ratio=table
        )
        assert list(out.columns) == ["X", "Y", "Z"]
        assert out["X"].isna().all() and out["Z"].isna().all()
        assert out.loc["r1", "Y"] == pytest.approx(pe_stable(0.4, 0.09, 0.04))
        pd.testing.assert_frame_equal(out, pe_stable(table, 0.09, growth))

    def test_mask_of_one_column(self):
        # Only the column whose growth violates the domain becomes nan.
        table = pd.DataFrame({"X": [0.5, 0.6], "Y": [0.4, 0.3]}, index=["r1", "r2"])
        growth = pd.Series({"Y": 0.10, "X": 0.02})
        with iv.config_context(invalid="nan"):
            for two_stage, stable in TWO_STAGE_AT_ZERO.values():
                for out in (two_stage(table, growth), stable(table, growth)):
                    assert out["Y"].isna().all()
                    assert out["X"].notna().all()

    def test_nullable_dtypes(self):
        growth = pd.Series([0.03, None, 0.02], dtype="Float64", index=list("abc"))
        for out in (
            pe_stable(0.5, 0.08, growth),
            pe_two_stage(
                growth, 5, 0.08, 0.03, payout_ratio=0.5, stable_payout_ratio=0.6
            ),
            ev_to_sales_stable(0.12, growth * 10, 0.0774, 0.035),
        ):
            assert out.dtype == np.float64
            assert list(out.index) == ["a", "b", "c"]
            assert np.isnan(out["b"]) and np.isfinite(out["a"])

    def test_array_next_to_a_frame(self):
        # An array broadcasts to the shape of a table with NumPy rules and
        # takes its labels, in pandas arithmetic and raw-array formulas alike.
        table = pd.DataFrame({"X": [0.5, 0.6], "Y": [0.4, 0.3]}, index=["r1", "r2"])
        for growth in (np.array([0.02]), np.array([[0.02, 0.04]]), [0.02, 0.04]):
            for two_stage, stable in TWO_STAGE_AT_ZERO.values():
                out = two_stage(table, growth)
                assert isinstance(out, pd.DataFrame)
                pd.testing.assert_frame_equal(out, stable(table, growth))

    def test_series_with_a_grid_raises(self):
        # A Series has labels for one axis only: a 2-D grid of another shape
        # next to it is a structural error named after both parameters.
        grid = np.array([[0.10], [0.115], [0.13]])
        growth = pd.Series([0.02, 0.03], index=["a", "b"])
        with pytest.raises(
            ValueError, match=r"cost_of_equity has shape \(3, 1\).*growth"
        ):
            pe_stable(0.5, grid, growth)
        with pytest.raises(ValueError, match=r"cost_of_equity.*high_growth, a pandas"):
            pe_two_stage(
                growth, 5, grid, 0.08, payout_ratio=0.2, stable_payout_ratio=0.5
            )
        table = pd.DataFrame({"X": [0.5, 0.6], "Y": [0.4, 0.3]})
        with pytest.raises(ValueError, match="stable_payout_ratio, a pandas DataFrame"):
            pe_two_stage(
                0.1, 5, grid, 0.03, payout_ratio=0.2, stable_payout_ratio=table
            )
        with pytest.raises(ValueError, match="does not broadcast"):
            ev_to_sales_stable(growth, [0.3, 0.4, 0.5], 0.09, 0.03)
        # The same grid with plain arrays is a sensitivity table.
        assert pe_stable(0.5, grid, growth.to_numpy()).shape == (3, 2)
