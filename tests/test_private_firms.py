from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval.accounting import invested_capital, return_on_capital
from investval.cost_of_capital import (
    RegressionBeta,
    after_tax_cost_of_debt,
    capm_cost_of_equity,
    interest_coverage_ratio,
    lever_beta,
    pretax_cost_of_debt,
    synthetic_rating,
    wacc,
)
from investval.datasets import load_rating_table
from investval.dcf import VotingSharesResult, stable_reinvestment_rate
from investval.exceptions import ConvergenceError, InvalidInputWarning
from investval.growth import fundamental_growth_ebit, reinvestment_rate
from investval.options import black_scholes_put
from investval.private_firms import (
    ConsistentCostOfCapitalResult,
    GoingConcernResult,
    PrivateEquityOwnershipResult,
    PrivateFirmCostOfCapitalResult,
    PrivateFirmEarningsResult,
    PrivateFirmResult,
    StagedValueResult,
    adjust_private_firm_earnings,
    adjust_transaction_multiple,
    after_personal_tax_cost_of_equity,
    consistent_cost_of_capital,
    control_premium,
    fundamental_beta,
    illiquidity_discount_bid_ask,
    illiquidity_discount_lookback,
    illiquidity_discount_put,
    illiquidity_discount_restricted_stock,
    illiquidity_discount_revenue_adjusted,
    key_person_discount,
    load_restricted_stock_studies,
    private_equity_ownership,
    private_firm_cost_of_capital,
    private_firm_finite_life,
    private_firm_going_concern,
    private_firm_multiple,
    private_firm_staged,
    private_firm_valuation_inputs,
    stake_value,
    total_beta,
    voting_share_values,
)

PCT = 5e-5  # half a unit of the last digit of a percentage printed as 12.34 %

# Chez Pierre (illustrations 24.3-24.7, pp. 919-929 of the Russian ed.), $ thousands.
CHEZ_PIERRE_COST_OF_CAPITAL = {
    "unlevered_beta": 1.21,
    "debt_to_equity": 0.2208,
    "tax_rate": 0.40,
    "riskfree_rate": 0.035,
    "equity_risk_premium": 0.05,
    "cost_of_debt": 0.075,
    "correlation": 0.4841,
}

# InfoSoft (illustration 24.12, pp. 942-943 of the Russian ed.), $ thousands.
INFOSOFT = {
    "base_ebit": 1500.0,
    "tax_rate": 0.40,
    "high_growth": 0.18,
    "n_years": 5,
    "n_transition_years": 5,
    "cost_of_capital": 0.115,
    "stable_growth": 0.03,
    "reinvestment_rate": 0.90,
    "stable_roc": 0.12,
    "stable_cost_of_capital": 0.0885,
    "cash": 500.0,
    "options_value": 1161.0,
    "shares_outstanding": 1000.0,
}


# ---------------------------------------------------------------------------
# Betas
# ---------------------------------------------------------------------------


# Illustration 24.1, pp. 916-917 (Russian ed.): earnings of the S&P 500,
# 1992-2010, and the annual changes in the earnings of the S&P 500 and of
# InfoSoft, 1993-2010, in percent.
SP500_EARNINGS = (
    *(20.87, 26.90, 31.75, 37.70, 40.63, 44.09, 44.27, 51.68, 56.13, 38.85),
    *(46.04, 54.69, 67.68, 76.45, 87.72, 82.54, 65.39, 60.8, 83.66),
)
SP500_CHANGES = (
    *(28.89, 18.03, 18.74, 7.77, 8.52, 0.41, 16.74, 8.61, -30.79),
    *(18.51, 18.79, 23.75, 12.96, 14.75, -5.91, -20.78, -7.02, 37.60),
)
INFOSOFT_CHANGES = (
    *(80.00, 77.78, 56.25, 8.00, 18.52, 3.13, 21.21, 10.00, -31.82),
    *(86.67, 50.00, 42.86, 25.00, 20.00, -11.11, -25.00, -8.33, 63.64),
)

# The staged cost of equity example, pp. 946-947 (Russian ed.).
STAGED_CASH_FLOWS = (100.0, 125.0, 150.0, 165.0, 170.0)
STAGED_CORRELATIONS = (0.25, 0.25, 0.5, 0.5, 0.5)


class TestBetas:
    @pytest.mark.book
    def test_accounting_beta_infosoft(self):
        # Illustration 24.1, p. 917 (Russian ed.): the accounting beta is the
        # slope of the regression of earnings changes on S&P 500 earnings
        # changes: 0.10 + 1.84 x change. RegressionBeta covers it (ch. 8).
        sp = np.array(SP500_CHANGES) / 100
        firm = np.array(INFOSOFT_CHANGES) / 100
        est = RegressionBeta().fit(sp, firm)
        assert est.beta_ == pytest.approx(1.84, abs=0.005)
        assert est.alpha_ == pytest.approx(0.10, abs=0.005)

    @pytest.mark.book
    def test_printed_changes_match_levels(self):
        # The S&P 500 change of 2006 is printed as 14.75 %; the levels give
        # 87.72 / 76.45 - 1 = 14.74 % (rounding misprint). All other changes
        # agree to the printed hundredth of a percent.
        levels = np.array(SP500_EARNINGS)
        changes = 100 * np.diff(levels) / levels[:-1]
        printed = np.array(SP500_CHANGES)
        assert changes[13] == pytest.approx(14.74, abs=0.005)
        assert_allclose(np.delete(changes, 13), np.delete(printed, 13), atol=0.005)

    @pytest.mark.book
    def test_bottom_up_betas(self):
        # Illustration 24.3, p. 919 (Russian ed.): restaurants have an
        # unlevered beta of 1.21 and a market debt-to-equity ratio of 22.08 %;
        # at a 40 % tax rate Chez Pierre's levered beta is 1.37. InfoSoft uses
        # the 1.60 of small software firms and has no debt.
        assert lever_beta(1.21, 0.2208, 0.40) == pytest.approx(1.37, abs=0.005)
        assert lever_beta(1.60, 0.0, 0.40) == pytest.approx(1.60)


class TestFundamentalBeta:
    @pytest.mark.book
    def test_infosoft(self):
        # Illustration 24.2, p. 918 (Russian ed.): ROE 18 %, fixed to total
        # assets 40 %, book debt ratio 0 %, expected growth 50 %, effective tax
        # rate 20 %: beta 1.30; with a standard error of 0.21 the 67 % range is
        # 1.09 to 1.51.
        beta = fundamental_beta(0.18, 0.40, 0.0, 0.50, 0.20)
        assert beta == pytest.approx(1.30, abs=0.005)
        assert beta - 0.21 == pytest.approx(1.09, abs=0.005)
        assert beta + 0.21 == pytest.approx(1.51, abs=0.005)
        assert type(beta) is float

    def test_coefficients_are_parameters(self):
        base = fundamental_beta(0.18, 0.40, 0.0, 0.50, 0.20)
        shifted = fundamental_beta(0.18, 0.40, 0.0, 0.50, 0.20, intercept=1.0)
        assert shifted - base == pytest.approx(1.0 - 0.93)
        no_growth = fundamental_beta(0.18, 0.40, 0.0, 0.50, 0.20, growth_coefficient=0)
        assert base - no_growth == pytest.approx(0.74 * 0.50)

    @given(st.floats(-0.5, 0.5), st.floats(0.0, 1.0), st.floats(-0.2, 0.2))
    def test_linear_in_growth(self, roe, fixed, delta):
        low = fundamental_beta(roe, fixed, 0.3, 0.10, 0.25)
        high = fundamental_beta(roe, fixed, 0.3, 0.10 + delta, 0.25)
        assert high - low == pytest.approx(0.74 * delta, abs=1e-12)

    def test_kinds(self):
        roe = pd.Series([0.10, 0.20], index=["A", "B"])
        out = fundamental_beta(roe, 0.4, 0.2, 0.1, 0.3)
        assert list(out.index) == ["A", "B"]
        grid = fundamental_beta(
            0.15, np.array([[0.2], [0.6]]), 0.0, [0.1, 0.2, 0.3], 0.2
        )
        assert grid.shape == (2, 3)


class TestTotalBeta:
    @pytest.mark.book
    def test_chez_pierre(self):
        # Illustration 24.4, p. 921 (Russian ed.): unlevered beta 1.21 over the
        # average correlation of restaurants with the market, 48.41 %: total
        # unlevered beta 2.50; levered at 22.08 % and 40 %: 2.83.
        unlevered = total_beta(1.21, 0.4841)
        assert unlevered == pytest.approx(2.50, abs=0.005)
        assert lever_beta(unlevered, 0.2208, 0.40) == pytest.approx(2.83, abs=0.005)
        assert lever_beta(2.50, 0.2208, 0.40) == pytest.approx(2.83, abs=0.005)

    @pytest.mark.book
    def test_venture_capital_stages(self):
        # Pp. 946-947 (Russian ed.): market beta 1; correlation 0.25 for the
        # owner, 0.5 for the venture capitalist's portfolio, 1 for the public
        # market: betas 4, 2 and 1.
        assert_allclose(total_beta(1.0, [0.25, 0.5, 1.0]), [4.0, 2.0, 1.0])

    @given(st.floats(-3.0, 3.0), st.floats(0.01, 1.0))
    def test_identities(self, beta, rho):
        assert total_beta(beta, 1.0) == pytest.approx(beta)
        assert total_beta(beta, rho) * rho == pytest.approx(beta, abs=1e-12)
        if beta >= 0:
            assert total_beta(beta, rho) >= beta

    def test_kinds(self):
        rho = pd.Series([0.5, 0.25], index=["software", "restaurants"])
        out = total_beta(1.0, rho)
        assert list(out.index) == ["software", "restaurants"]
        assert total_beta(np.array([[1.0], [2.0]]), [0.5, 1.0]).shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="correlation"):
            total_beta(1.0, 0.0)
        with iv.config_context(invalid="nan"):
            out = total_beta(1.0, np.array([0.5, 1.2]))
        assert out[0] == pytest.approx(2.0) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(total_beta(1.0, -0.3))


# ---------------------------------------------------------------------------
# Cost of debt and cost of capital
# ---------------------------------------------------------------------------


class TestCostOfDebt:
    @pytest.mark.book
    def test_chez_pierre(self):
        # Illustration 24.5, p. 925 (Russian ed.): operating income $400,000
        # over the lease expense of $120,000 gives a coverage ratio of 3.33 and
        # a BB rating (table 24.1); 3.5 % + 4 % = 7.5 % before taxes, 4.5 %
        # after. The book takes 4 % for BB; table 8.1 (January 2011) gives
        # 3.35 %, so the spread is passed as the book's input.
        coverage = interest_coverage_ratio(400.0, 120.0)
        assert coverage == pytest.approx(3.33, abs=0.005)
        assert synthetic_rating(coverage, table="small") == "BB"
        kd = pretax_cost_of_debt(0.035, 0.04)
        assert kd == pytest.approx(0.075)
        assert after_tax_cost_of_debt(kd, 0.40) == pytest.approx(0.045)

    @pytest.mark.book
    def test_table_24_1_and_text_example(self):
        # Table 24.1, p. 924 (Russian ed.): coverage ratios and ratings of
        # smaller firms; the bands equal those of table 8.1, the "small"
        # table of investval.datasets.
        lower = [12.5, 9.5, 7.5, 6.0, 4.5, 3.5, 3.0, 2.5, 2.0, 1.5, 1.25, 0.8, 0.5]
        ratings = ["AAA", "AA", "A+", "A", "A-", "BBB", "BB", "B+", "B", "B-"]
        ratings += ["CCC", "CC", "C", "D"]
        table = load_rating_table("small")
        assert table["rating"].tolist() == ratings
        assert_allclose(table["min_coverage"].to_numpy()[:-1], lower)
        # P. 923: the text calls a coverage ratio of 5.1 an "A" rating; in
        # table 24.1 it falls in 4.50-6.00, the A- band.
        assert synthetic_rating(5.1, table="small") == "A-"


class TestPrivateFirmCostOfCapital:
    @pytest.mark.book
    def test_chez_pierre(self):
        # Illustration 24.6, pp. 925-926 (Russian ed.): total beta 2.83,
        # cost of equity 3.5 % + 2.83 x 5 % = 17.65 %, debt-to-capital
        # 22.08 / 122.08 = 18.09 %, cost of capital
        # 17.65 % x 0.8191 + 4.5 % x 0.1809 = 15.27 %.
        res = private_firm_cost_of_capital(
            1.21,
            0.2208,
            0.40,
            0.035,
            0.05,
            0.075,
            correlation=0.4841,
        )
        assert isinstance(res, PrivateFirmCostOfCapitalResult)
        assert res.total_unlevered_beta == pytest.approx(2.50, abs=0.005)
        assert res.levered_beta == pytest.approx(2.83, abs=0.005)
        assert res.cost_of_equity == pytest.approx(0.1765, abs=PCT)
        assert res.debt_to_capital == pytest.approx(0.1809, abs=PCT)
        assert res.after_tax_cost_of_debt == pytest.approx(0.045)
        assert res.cost_of_capital == pytest.approx(0.1527, abs=PCT)

    @pytest.mark.book
    def test_infosoft_ipo(self):
        # Illustration 24.6, p. 926 (Russian ed.): valued for an IPO, InfoSoft
        # keeps its market beta of 1.60 (correlation 1) and has no debt:
        # 3.5 % + 1.60 x 5 % = 11.50 % for both the cost of equity and capital.
        res = private_firm_cost_of_capital(1.60, 0.0, 0.40, 0.035, 0.05, 0.05)
        assert res.levered_beta == pytest.approx(1.60)
        assert res.cost_of_equity == pytest.approx(0.115)
        assert res.cost_of_capital == pytest.approx(0.115)

    @given(
        st.floats(0.3, 2.0),
        st.floats(0.0, 2.0),
        st.floats(0.0, 0.5),
        st.floats(0.1, 1.0),
    )
    def test_consistent_with_core_functions(self, beta, de, tax, rho):
        res = private_firm_cost_of_capital(
            beta, de, tax, 0.04, 0.05, 0.06, correlation=rho
        )
        levered = lever_beta(beta / rho, de, tax)
        ke = capm_cost_of_equity(0.04, levered, 0.05)
        assert res.cost_of_equity == pytest.approx(ke)
        assert res.cost_of_capital == pytest.approx(
            wacc(ke, 0.06, tax, de / (1.0 + de))
        )
        low = min(res.cost_of_equity, res.after_tax_cost_of_debt)
        high = max(res.cost_of_equity, res.after_tax_cost_of_debt)
        assert low - 1e-12 <= res.cost_of_capital <= high + 1e-12

    def test_kinds(self):
        rho = pd.Series([1.0, 0.4841], index=["ipo", "private_sale"])
        res = private_firm_cost_of_capital(
            1.21, 0.2208, 0.40, 0.035, 0.05, 0.075, correlation=rho
        )
        assert list(res.cost_of_capital.index) == ["ipo", "private_sale"]
        assert res.cost_of_capital["private_sale"] > res.cost_of_capital["ipo"]
        grid = private_firm_cost_of_capital(
            np.array([[1.0], [1.5]]), [0.0, 0.5], 0.4, 0.04, 0.05, 0.06
        )
        assert grid.cost_of_capital.shape == (2, 2)
        assert (
            type(
                private_firm_cost_of_capital(
                    1.0, 0.0, 0.4, 0.04, 0.05, 0.06
                ).cost_of_capital
            )
            is float
        )

    def test_policies(self):
        with pytest.raises(ValueError, match="correlation"):
            private_firm_cost_of_capital(
                1.0, 0.2, 0.4, 0.04, 0.05, 0.06, correlation=1.5
            )
        with pytest.raises(ValueError, match="debt_to_equity"):
            private_firm_cost_of_capital(1.0, -0.2, 0.4, 0.04, 0.05, 0.06)
        with iv.config_context(invalid="nan"):
            res = private_firm_cost_of_capital(
                1.0, 0.2, 0.4, 0.04, 0.05, 0.06, correlation=np.array([0.5, 0.0])
            )
        assert np.isfinite(res.cost_of_capital[0]) and np.isnan(res.cost_of_capital[1])
        assert np.isnan(res.levered_beta[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = private_firm_cost_of_capital(1.0, -0.5, 0.4, 0.04, 0.05, 0.06)
        assert np.isnan(res.cost_of_capital)


class TestConsistentCostOfCapital:
    # A firm whose operating assets generate a perpetuity of 100 growing 2 %,
    # with debt of 400; unlevered beta 1.0, 40 % tax rate, 4 % risk-free rate,
    # 5 % equity risk premium, 6 % pre-tax cost of debt.
    ARGS = (400.0, 1.0, 0.40, 0.04, 0.05, 0.06)

    @staticmethod
    def firm_value(rate):
        return 100.0 / (rate - 0.02)

    def test_fixed_point(self):
        # P. 925 (Russian ed.): start from the book debt ratio, value the firm,
        # recompute the debt ratio from the estimated values and repeat until
        # the weights match the values.
        res = consistent_cost_of_capital(
            self.firm_value, *self.ARGS, debt_to_equity=0.5
        )
        assert isinstance(res, ConsistentCostOfCapitalResult)
        assert res.firm_value == pytest.approx(self.firm_value(res.cost_of_capital))
        assert res.equity_value == pytest.approx(res.firm_value - 400.0)
        assert res.debt_to_equity == pytest.approx(400.0 / res.equity_value)
        direct = private_firm_cost_of_capital(
            1.0, res.debt_to_equity, 0.40, 0.04, 0.05, 0.06
        )
        assert res.cost_of_capital == pytest.approx(direct.cost_of_capital)
        assert res.n_iterations >= 2

    def test_starting_point_does_not_matter(self):
        a = consistent_cost_of_capital(self.firm_value, *self.ARGS, debt_to_equity=0.0)
        b = consistent_cost_of_capital(self.firm_value, *self.ARGS, debt_to_equity=2.0)
        assert a.cost_of_capital == pytest.approx(b.cost_of_capital, rel=1e-9)

    def test_total_beta(self):
        diversified = consistent_cost_of_capital(
            self.firm_value, *self.ARGS, debt_to_equity=0.5
        )
        owner = consistent_cost_of_capital(
            self.firm_value, *self.ARGS, debt_to_equity=0.5, correlation=0.5
        )
        assert owner.cost_of_capital > diversified.cost_of_capital
        assert owner.firm_value < diversified.firm_value

    def test_errors(self):
        with pytest.raises(ConvergenceError):
            consistent_cost_of_capital(
                self.firm_value, *self.ARGS, debt_to_equity=0.5, max_iter=1
            )
        with pytest.raises(TypeError, match="callable"):
            consistent_cost_of_capital(1000.0, *self.ARGS, debt_to_equity=0.5)

    def test_policies(self):
        args = (5000.0, *self.ARGS[1:])  # debt above any value the firm can reach

        with pytest.raises(ValueError, match="firm value"):
            consistent_cost_of_capital(self.firm_value, *args, debt_to_equity=0.5)
        with iv.config_context(invalid="nan"):
            res = consistent_cost_of_capital(self.firm_value, *args, debt_to_equity=0.5)
        assert np.isnan(res.cost_of_capital) and np.isnan(res.firm_value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = consistent_cost_of_capital(self.firm_value, *args, debt_to_equity=0.5)
        assert np.isnan(res.debt_to_equity)


# ---------------------------------------------------------------------------
# Cash flows, taxes and growth
# ---------------------------------------------------------------------------


class TestAdjustEarnings:
    @pytest.mark.book
    def test_chez_pierre(self):
        # Illustration 24.7, p. 929 (Russian ed.), $ thousands: reported
        # operating income 400 and net income 240 on revenue of 1,200. The
        # chef-owner draws no salary (a new chef costs 150), and the lease of
        # 120 a year for 12 years is capitalised at the 7.5 % pre-tax cost of
        # debt: debt 928.23, imputed interest 69.62, imputed depreciation
        # 120 - 69.62 = 50.38, adjusted operating income 319.62.
        res = adjust_private_firm_earnings(
            400.0,
            0.40,
            owner_salary=150.0,
            lease_commitments=[120.0] * 12,
            cost_of_debt=0.075,
        )
        assert isinstance(res, PrivateFirmEarningsResult)
        assert res.lease_debt == pytest.approx(928.23, abs=0.005)
        assert res.imputed_interest == pytest.approx(69.62, abs=0.005)
        assert res.imputed_depreciation == pytest.approx(50.38, abs=0.005)
        assert res.adjusted_ebit == pytest.approx(319.62, abs=0.005)
        assert res.reported_net_income == pytest.approx(240.0)
        # The book prints taxable income 300.38, taxes 120.15 and net income
        # 180.23: it forgot the imputed depreciation
        # (1200 - 350 - 300 - 180 - 69.62 = 300.38). From its own lines,
        # 319.62 - 69.62 = 250.00, taxes 100.00, net income 150.00.
        assert res.taxable_income == pytest.approx(250.0, abs=0.005)
        assert res.taxes == pytest.approx(100.0, abs=0.005)
        assert res.net_income == pytest.approx(150.0, abs=0.005)
        # Illustration 24.11, p. 941: after-tax operating income 191.77.
        assert res.after_tax_ebit == pytest.approx(191.77, abs=0.005)

    @pytest.mark.book
    def test_infosoft(self):
        # Illustration 24.7, p. 930 (Russian ed.): InfoSoft reports like a
        # public firm; revenue 10,000 - costs 8,300 - depreciation 200 = 1,500,
        # no interest, taxes 600, net income 900.
        res = adjust_private_firm_earnings(10_000.0 - 8_300.0 - 200.0, 0.40)
        assert res.adjusted_ebit == pytest.approx(1500.0)
        assert res.taxes == pytest.approx(600.0)
        assert res.net_income == pytest.approx(900.0)
        assert res.lease_debt == 0.0

    def test_personal_expenses_and_interest(self):
        res = adjust_private_firm_earnings(
            100.0,
            0.30,
            owner_salary=40.0,
            personal_expenses=15.0,
            interest_expense=10.0,
        )
        assert res.adjusted_ebit == pytest.approx(100.0 - 40.0 + 15.0)
        assert res.taxable_income == pytest.approx(75.0 - 10.0)
        assert res.net_income == pytest.approx(65.0 * 0.7)
        assert res.reported_net_income == pytest.approx(90.0 * 0.7)

    @given(st.floats(-1e3, 1e4), st.floats(0.0, 0.6), st.floats(0.0, 500.0))
    def test_leases_do_not_change_taxable_income(self, ebit, tax, salary):
        plain = adjust_private_firm_earnings(ebit, tax, owner_salary=salary)
        leased = adjust_private_firm_earnings(
            ebit,
            tax,
            owner_salary=salary,
            lease_commitments=[50.0] * 8,
            cost_of_debt=0.06,
        )
        assert leased.taxable_income == pytest.approx(plain.taxable_income, abs=1e-9)
        assert leased.adjusted_ebit == pytest.approx(
            plain.adjusted_ebit + leased.imputed_interest
        )

    def test_kinds(self):
        ebit = pd.Series([400.0, 500.0], index=["2010", "2011"])
        res = adjust_private_firm_earnings(ebit, 0.40, owner_salary=150.0)
        assert list(res.net_income.index) == ["2010", "2011"]
        grid = adjust_private_firm_earnings(np.array([[100.0], [200.0]]), [0.2, 0.4])
        assert grid.net_income.shape == (2, 2)
        assert type(adjust_private_firm_earnings(1.0, 0.1).net_income) is float

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="cost_of_debt"):
            adjust_private_firm_earnings(400.0, 0.4, lease_commitments=[120.0] * 3)
        with pytest.raises(ValueError, match="lease_commitments"):
            adjust_private_firm_earnings(400.0, 0.4, lease_expense=120.0)

    def test_policies(self):
        with pytest.raises(ValueError, match="tax_rate"):
            adjust_private_firm_earnings(400.0, 1.2)
        with iv.config_context(invalid="nan"):
            res = adjust_private_firm_earnings(400.0, np.array([0.4, -0.1]))
        assert res.net_income[0] == pytest.approx(240.0) and np.isnan(res.net_income[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(adjust_private_firm_earnings(400.0, 1.5).adjusted_ebit)


class TestAfterPersonalTax:
    @pytest.mark.book
    def test_box_before_or_after_taxes(self):
        # Box, p. 928 (Russian ed.): a cost of equity of about 8 % for public
        # firms in June 2011 and a 15 % tax on dividends and capital gains give
        # an after-personal-tax cost of equity of 6.8 %.
        assert after_personal_tax_cost_of_equity(0.08, 0.15) == pytest.approx(0.068)

    def test_kinds(self):
        tax = pd.Series([0.15, 0.35], index=["dividends", "top bracket"])
        out = after_personal_tax_cost_of_equity(0.08, tax)
        assert list(out.index) == ["dividends", "top bracket"]
        assert after_personal_tax_cost_of_equity(
            np.array([[0.08], [0.10]]), [0.0, 0.2]
        ).shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="personal_tax_rate"):
            after_personal_tax_cost_of_equity(0.08, 1.5)
        with iv.config_context(invalid="nan"):
            assert np.isnan(after_personal_tax_cost_of_equity(0.08, -0.1))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(after_personal_tax_cost_of_equity(0.08, 2.0))


class TestGrowthInfoSoft:
    @pytest.mark.book
    def test_high_growth(self):
        # Illustration 24.8, p. 931 (Russian ed.): ROC = 1,500 (1 - 0.40) /
        # (0 + 5,000 - 500) = 20 %; reinvestment (960 - 200 + 50) / 900 = 90 %;
        # growth 20 % x 0.90 = 18 %. The book prints "(1 - 40)" for (1 - 0.40).
        roc = return_on_capital(1500.0, 0.40, invested_capital(0.0, 5000.0, 500.0))
        rr = reinvestment_rate(960.0, 200.0, 150.0 - 100.0, 1500.0, 0.40)
        assert roc == pytest.approx(0.20)
        assert rr == pytest.approx(0.90)
        assert fundamental_growth_ebit(rr, roc) == pytest.approx(0.18)

    @pytest.mark.book
    def test_stable_period(self):
        # Illustration 24.9, p. 932 (Russian ed.): growth 3 % on a 12 % ROC
        # needs 25 % reinvestment; beta 1.20 gives 9.5 %; debt at 5 % costs 3 %
        # after taxes; 10 % debt gives a cost of capital of 8.85 %.
        assert stable_reinvestment_rate(0.03, 0.12) == pytest.approx(0.25)
        ke = capm_cost_of_equity(0.035, 1.20, 0.05)
        assert ke == pytest.approx(0.095)
        assert after_tax_cost_of_debt(0.05, 0.40) == pytest.approx(0.03)
        assert wacc(ke, 0.05, 0.40, 0.10) == pytest.approx(0.0885)


class TestKeyPerson:
    @pytest.mark.book
    def test_restaurant(self):
        # P. 933 (Russian ed.): $1 million of after-tax cash flow growing 2 %
        # at a 12 % cost of capital is worth $10.2 million; losing the chef
        # cuts the cash flow by 20 % and the value to $8.16 million.
        value = 1000.0 * 1.02 / (0.12 - 0.02)
        without = 800.0 * 1.02 / (0.12 - 0.02)
        assert value == pytest.approx(10_200.0)
        assert without == pytest.approx(8_160.0)
        assert key_person_discount(value, without) == pytest.approx(0.20)

    def test_kinds(self):
        without = pd.Series([8160.0, 9000.0], index=["no contract", "non-compete"])
        out = key_person_discount(10_200.0, without)
        assert list(out.index) == ["no contract", "non-compete"]
        assert key_person_discount(
            np.array([[100.0], [200.0]]), [50.0, 80.0]
        ).shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="value"):
            key_person_discount(0.0, 10.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(key_person_discount(-1.0, 10.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(key_person_discount(-5.0, 1.0))


# ---------------------------------------------------------------------------
# Illiquidity discounts
# ---------------------------------------------------------------------------


class TestRestrictedStockStudies:
    @pytest.mark.book
    def test_studies(self):
        # P. 936 (Russian ed.): Maher (1976) 35.43 % on average, Moroney (1973)
        # 35 % on average, Silber (1991) 33.75 % median.
        studies = load_restricted_stock_studies()
        assert_allclose(studies["discount"], [0.3543, 0.35, 0.3375])
        assert studies["statistic"].tolist() == ["mean", "mean", "median"]
        assert "ch. 24" in studies.attrs["source"]
        assert studies.attrs["as_of"]

    def test_fresh_copy(self):
        first = load_restricted_stock_studies()
        first.loc[first.index[0], "discount"] = 0.0
        assert load_restricted_stock_studies()["discount"].iloc[0] == pytest.approx(
            0.3543
        )


class TestRestrictedStockRegression:
    @pytest.mark.book
    def test_chez_pierre(self):
        # Illustration 24.10, pp. 939-940 (Russian ed.): Silber's regression for
        # a profitable firm selling the whole of its equity (block 100 %) gives
        # 48.94 % at $10 million of revenue and 52.69 % at $1.2 million; the
        # difference of 3.75 % raises the 25 % base discount to 28.75 %.
        at_10 = illiquidity_discount_restricted_stock(10.0)
        at_1_2 = illiquidity_discount_restricted_stock(1.2)
        assert at_10 == pytest.approx(0.4894, abs=PCT)
        assert at_1_2 == pytest.approx(0.5269, abs=PCT)
        assert at_1_2 - at_10 == pytest.approx(0.0375, abs=PCT)
        assert illiquidity_discount_revenue_adjusted(1.2) == pytest.approx(
            0.2875, abs=PCT
        )

    @pytest.mark.book
    def test_twenty_vs_ten_million(self):
        # P. 937 (Russian ed.): "a firm with $20 million of revenue should have
        # a discount 1.19 % lower than a firm with $10 million". With the
        # inputs of illustration 24.10 the regression gives 1.29 points; 1.19 %
        # needs a price ratio of 47.1 % at $10 million (the book does not say
        # which block size it assumed).
        gap = illiquidity_discount_restricted_stock(
            10.0
        ) - illiquidity_discount_restricted_stock(20.0)
        assert gap == pytest.approx(0.0129, abs=PCT)

    @pytest.mark.book
    def test_figure_24_1(self):
        # Figure 24.1, p. 938 (Russian ed.): base discount 25 % for a profitable
        # firm with $10 million of revenue. Values read off the chart, so the
        # tolerance is half a percentage point.
        revenue = np.array([5.0, 10.0, 100.0, 1000.0])
        profitable = illiquidity_discount_revenue_adjusted(revenue)
        losing = illiquidity_discount_revenue_adjusted(revenue, profitable=False)
        assert_allclose(profitable, [0.263, 0.25, 0.206, 0.158], atol=0.005)
        assert_allclose(losing, [0.343, 0.331, 0.293, 0.254], atol=0.005)

    def test_other_variables(self):
        base = illiquidity_discount_restricted_stock(10.0)
        assert illiquidity_discount_restricted_stock(10.0, block_size=0.1) < base
        assert illiquidity_discount_restricted_stock(10.0, profitable=False) > base
        assert (
            illiquidity_discount_restricted_stock(10.0, customer_relationship=True)
            < base
        )

    @given(st.floats(0.1, 1e4), st.floats(0.1, 1e4))
    def test_bigger_firms_get_smaller_discounts(self, a, b):
        small, large = min(a, b), max(a, b)
        assert illiquidity_discount_restricted_stock(large) <= (
            illiquidity_discount_restricted_stock(small) + 1e-15
        )
        assert illiquidity_discount_revenue_adjusted(large, profitable=False) > (
            illiquidity_discount_revenue_adjusted(large)
        )

    @given(st.floats(0.0, 0.5), st.floats(0.5, 500.0))
    def test_base_firm_gets_base_discount(self, base, revenue):
        out = illiquidity_discount_revenue_adjusted(
            revenue, base_discount=base, base_revenue=revenue
        )
        assert out == pytest.approx(base, abs=1e-12)

    def test_kinds(self):
        revenue = pd.Series([1.2, 10.0], index=["Chez Pierre", "base"])
        out = illiquidity_discount_restricted_stock(revenue)
        assert list(out.index) == ["Chez Pierre", "base"]
        adjusted = illiquidity_discount_revenue_adjusted(revenue)
        assert list(adjusted.index) == ["Chez Pierre", "base"]
        grid = illiquidity_discount_revenue_adjusted(
            np.array([[1.0], [10.0], [100.0]]), profitable=[True, False]
        )
        assert grid.shape == (3, 2)
        assert type(illiquidity_discount_restricted_stock(10.0)) is float

    def test_policies(self):
        with pytest.raises(ValueError, match="revenue"):
            illiquidity_discount_restricted_stock(0.0)
        with pytest.raises(ValueError, match="block_size"):
            illiquidity_discount_restricted_stock(10.0, block_size=1.5)
        with pytest.raises(ValueError, match="base_revenue"):
            illiquidity_discount_revenue_adjusted(10.0, base_revenue=-1.0)
        with iv.config_context(invalid="nan"):
            out = illiquidity_discount_restricted_stock(np.array([10.0, -1.0]))
        assert np.isfinite(out[0]) and np.isnan(out[1])
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(
                illiquidity_discount_revenue_adjusted(10.0, base_discount=1.5)
            )


class TestBidAskSpread:
    @pytest.mark.book
    def test_chez_pierre(self):
        # Illustration 24.10, p. 940 (Russian ed.): revenue $1.2 million,
        # positive earnings, cash 1 % of value, no trading: spread 12.94 %. The
        # printed formula plugs 0.03 for cash while the text says 1 %; the
        # printed result uses 1 % (0.03 would give 12.91 %).
        spread = illiquidity_discount_bid_ask(1.2, cash_to_value=0.01)
        assert spread == pytest.approx(0.1294, abs=PCT)
        assert illiquidity_discount_bid_ask(1.2, cash_to_value=0.03) == pytest.approx(
            0.1291, abs=PCT
        )

    @pytest.mark.book
    def test_review_question_5_equation(self):
        # Review question 5, p. 957 (Russian ed.): spread = 0.14 - 0.015 ln(revenue).
        out = illiquidity_discount_bid_ask(
            20.0,
            intercept=0.14,
            revenue_coefficient=-0.015,
            earnings_coefficient=0.0,
            cash_coefficient=0.0,
            volume_coefficient=0.0,
        )
        assert out == pytest.approx(0.14 - 0.015 * np.log(20.0))

    def test_trading_lowers_the_spread(self):
        private = illiquidity_discount_bid_ask(50.0)
        traded = illiquidity_discount_bid_ask(50.0, volume_to_value=0.2)
        assert traded == pytest.approx(private - 0.11 * 0.2)
        assert illiquidity_discount_bid_ask(50.0, profitable=False) == pytest.approx(
            private + 0.015
        )

    def test_kinds(self):
        revenue = pd.Series([1.2, 100.0], index=["small", "large"])
        out = illiquidity_discount_bid_ask(revenue)
        assert list(out.index) == ["small", "large"]
        assert illiquidity_discount_bid_ask(
            np.array([[1.0], [10.0]]), cash_to_value=[0.0, 0.1]
        ).shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="revenue"):
            illiquidity_discount_bid_ask(-1.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(illiquidity_discount_bid_ask(0.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(illiquidity_discount_bid_ask(-2.0))


class TestOptionDiscounts:
    def test_put_is_an_at_the_money_put(self):
        out = illiquidity_discount_put(0.30, 2.0, 0.035)
        assert out == pytest.approx(black_scholes_put(1.0, 1.0, 2.0, 0.30, 0.035))
        assert 0.0 < out < 1.0

    def test_lookback_closed_form(self):
        # Longstaff (1995): with sigma = 30 % and a two-year restriction the
        # bound is E[max S] / S - 1 = 38.60 %, the value checked by numerical
        # integration over the distribution of the running maximum.
        assert illiquidity_discount_lookback(0.30, 2.0) == pytest.approx(
            0.386047, abs=1e-6
        )
        assert illiquidity_discount_lookback(0.0, 2.0) == 0.0
        assert illiquidity_discount_lookback(0.3, 0.0) == 0.0

    @given(st.floats(0.01, 0.8), st.floats(0.05, 5.0))
    def test_lookback_bounds_the_put(self, sigma, maturity):
        # The right to sell at the highest price is worth at least the right
        # to sell at today's price.
        put = illiquidity_discount_put(sigma, maturity, 0.0)
        assert illiquidity_discount_lookback(sigma, maturity) >= put - 1e-12

    @given(st.floats(0.01, 0.8), st.floats(0.05, 5.0))
    def test_monotone(self, sigma, maturity):
        assert illiquidity_discount_lookback(sigma * 1.1, maturity) > (
            illiquidity_discount_lookback(sigma, maturity)
        )
        assert illiquidity_discount_lookback(sigma, maturity * 1.1) > (
            illiquidity_discount_lookback(sigma, maturity)
        )

    def test_kinds(self):
        maturity = pd.Series([1.0, 2.0], index=["one year", "two years"])
        assert list(illiquidity_discount_lookback(0.3, maturity).index) == [
            "one year",
            "two years",
        ]
        assert list(illiquidity_discount_put(0.3, maturity, 0.03).index) == [
            "one year",
            "two years",
        ]
        grid = illiquidity_discount_lookback(np.array([[0.2], [0.4]]), [0.5, 1.0, 2.0])
        assert grid.shape == (2, 3)

    def test_policies(self):
        with pytest.raises(ValueError, match="volatility"):
            illiquidity_discount_lookback(-0.1, 1.0)
        with pytest.raises(ValueError, match="maturity"):
            illiquidity_discount_put(0.3, -1.0, 0.03)
        with iv.config_context(invalid="nan"):
            assert np.isnan(illiquidity_discount_lookback(0.3, -1.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(illiquidity_discount_put(-0.3, 1.0, 0.03))


# ---------------------------------------------------------------------------
# Valuation by motive
# ---------------------------------------------------------------------------


class TestValuationInputs:
    @pytest.mark.book
    def test_table_24_2(self):
        # Table 24.2, p. 941 (Russian ed.).
        private = private_firm_valuation_inputs("private_sale")
        ipo = private_firm_valuation_inputs("ipo")
        assert list(private.index) == [
            "cost_of_equity",
            "cost_of_debt",
            "tax_rate",
            "life",
            "illiquidity_discount",
        ]
        assert "total beta" in private["cost_of_equity"]
        assert "market beta" in ipo["cost_of_equity"]
        assert ipo.equals(private_firm_valuation_inputs("public_sale").rename("ipo"))
        assert "no" in ipo["illiquidity_discount"].lower()

    def test_unknown_motive(self):
        with pytest.raises(ValueError, match="motive"):
            private_firm_valuation_inputs("gift")


class TestFiniteLife:
    @pytest.mark.book
    def test_chez_pierre_with_book_inputs(self):
        # Illustration 24.11, pp. 941-942 (Russian ed.), $ thousands: FCFF of
        # 319.62 (1 - 0.40) = 191.77 growing 2 % for 12 years at 15.27 %,
        # liquidation for 500 at the end of year 12, lease debt subtracted.
        # The book's 1,134.121, 90.821 and 296.709 come from unrounded inputs
        # (operating income 319.6175, cost of capital 15.2741 %); with the
        # rounded inputs the values differ by up to 0.1 % (equity), hence the
        # relative tolerance.
        res = private_firm_finite_life(
            319.62, 0.40, 0.02, 12, 0.1527, liquidation_value=500.0, debt=928.233
        )
        assert isinstance(res, PrivateFirmResult)
        assert res.pv_cash_flows == pytest.approx(1134.121, rel=5e-4)
        assert res.pv_terminal_value == pytest.approx(90.821, rel=5e-4)
        assert res.equity_value == pytest.approx(296.709, rel=1e-3)
        assert res.terminal_value == pytest.approx(500.0)
        assert res.projection["fcff"].iloc[0] == pytest.approx(191.77 * 1.02, abs=0.01)

    @pytest.mark.book
    def test_chez_pierre_chained(self):
        # The same valuation fed with the unrounded outputs of illustrations
        # 24.6 and 24.7 reproduces the printed figures to the dollar. The book
        # prints the lease debt as 928,333 here and the imputed interest as
        # "828,233 x 0.075" in 24.7; the debt is 928,233, the value its equity
        # of 296,709 implies. It also prints 1.1527^10 for the 12-year discount
        # of the liquidation proceeds and shows 191,770 rather than
        # 191,770 x 1.02 as the first cash flow of the annuity.
        earnings = adjust_private_firm_earnings(
            400.0,
            0.40,
            owner_salary=150.0,
            lease_commitments=[120.0] * 12,
            cost_of_debt=0.075,
        )
        rate = private_firm_cost_of_capital(
            **CHEZ_PIERRE_COST_OF_CAPITAL
        ).cost_of_capital
        res = private_firm_finite_life(
            earnings.adjusted_ebit,
            0.40,
            0.02,
            12,
            rate,
            liquidation_value=500.0,
            debt=earnings.lease_debt,
            illiquidity_discount=0.2875,
        )
        assert earnings.lease_debt == pytest.approx(928.233, abs=0.0005)
        assert res.pv_cash_flows == pytest.approx(1134.121, abs=0.0005)
        assert res.pv_terminal_value == pytest.approx(90.821, abs=0.0005)
        assert res.equity_value == pytest.approx(296.709, abs=0.0005)
        # Applying the 28.75 % discount of illustration 24.10 (the book stops
        # before this step).
        assert res.common_equity_value == pytest.approx(
            296.709 * (1 - 0.2875), abs=0.001
        )

    @given(st.floats(10.0, 1e3), st.floats(0.03, 0.2), st.integers(1, 30))
    def test_liquidation_at_going_concern_value(self, cash_flow, rate, n):
        # Closing with the value of a level perpetuity gives the perpetuity.
        res = private_firm_finite_life(
            cash_flow, 0.0, 0.0, n, rate, liquidation_value=cash_flow / rate
        )
        assert res.value == pytest.approx(cash_flow / rate)

    def test_per_share_and_cash(self):
        res = private_firm_finite_life(
            100.0,
            0.25,
            0.0,
            5,
            0.10,
            cash=20.0,
            debt=50.0,
            options_value=10.0,
            shares_outstanding=4.0,
        )
        assert res.equity_value == pytest.approx(res.value + 20.0 - 50.0)
        assert res.common_equity_value == pytest.approx(res.equity_value - 10.0)
        assert res.value_per_share == pytest.approx(res.common_equity_value / 4.0)
        assert np.isnan(
            private_firm_finite_life(100.0, 0.25, 0.0, 5, 0.10).value_per_share
        )
        assert list(res.projection.columns[:6]) == [
            "growth",
            "ebit",
            "after_tax_ebit",
            "reinvestment_rate",
            "reinvestment",
            "fcff",
        ]

    def test_structural_errors(self):
        with pytest.raises(TypeError, match="n_years"):
            private_firm_finite_life(100.0, 0.4, 0.02, 2.5, 0.1)
        with pytest.raises(ValueError, match="n_years"):
            private_firm_finite_life(100.0, 0.4, 0.02, 0, 0.1)
        with pytest.raises(TypeError, match="scalar"):
            private_firm_finite_life(np.array([100.0, 200.0]), 0.4, 0.02, 5, 0.1)

    def test_policies(self):
        with pytest.raises(ValueError, match="illiquidity_discount"):
            private_firm_finite_life(100.0, 0.4, 0.02, 5, 0.1, illiquidity_discount=1.5)
        with iv.config_context(invalid="nan"):
            res = private_firm_finite_life(
                100.0, 0.4, 0.02, 5, 0.1, illiquidity_discount=-0.1
            )
        assert np.isfinite(res.value) and np.isnan(res.common_equity_value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = private_firm_finite_life(
                100.0, 0.4, 0.02, 5, 0.1, shares_outstanding=0.0
            )
        assert np.isnan(res.value_per_share)


class TestGoingConcern:
    @pytest.mark.book
    def test_infosoft(self):
        # Illustration 24.12, pp. 942-943 (Russian ed.), $ thousands.
        res = private_firm_going_concern(**INFOSOFT)
        assert isinstance(res, GoingConcernResult)
        table = res.projection
        assert_allclose(
            table["after_tax_ebit"],
            [1062, 1253, 1479, 1745, 2059, 2368, 2652, 2891, 3064, 3156],
            atol=0.5,
        )
        assert_allclose(
            table["growth"], [0.18] * 5 + [0.15, 0.12, 0.09, 0.06, 0.03], atol=PCT
        )
        assert_allclose(
            table["reinvestment_rate"],
            [0.90] * 5 + [0.77, 0.64, 0.51, 0.38, 0.25],
            atol=PCT,
        )
        assert_allclose(
            table["fcff"],
            [106, 125, 148, 174, 206, 545, 955, 1416, 1900, 2367],
            atol=0.5,
        )
        assert_allclose(
            table["discount_rate"],
            [0.115] * 5 + [0.1097, 0.1044, 0.0991, 0.0938, 0.0885],
            atol=PCT,
        )
        cumulative = [1.1150, 1.2432, 1.3862, 1.5456, 1.7234]
        cumulative += [1.9124, 2.1121, 2.3214, 2.5391, 2.7638]
        assert_allclose(1.0 / table["discount_factor"], cumulative, atol=PCT)
        assert_allclose(
            table["present_value"],
            [95, 101, 107, 113, 119, 285, 452, 610, 748, 856],
            atol=0.5,
        )
        assert res.pv_cash_flows == pytest.approx(3487.0, abs=0.5)
        # 3,156 (1.03)(1 - 0.25) / (0.0885 - 0.03) = 41,675.
        assert res.terminal_value == pytest.approx(41_675.0, abs=0.5)
        assert res.stable_reinvestment_rate == pytest.approx(0.25)
        # 3,487 + 41,675 / 2.7638 + 500 = 19,066; less options of 1,161, over
        # one million shares: $17.90 per share. Illustration 24.13 quotes the
        # equity as $17.904 million: the unrounded 17,904.6 truncated, hence
        # the relative tolerance.
        assert res.equity_value == pytest.approx(19_066.0, abs=0.5)
        assert res.common_equity_value == pytest.approx(17_904.0, rel=5e-5)
        assert res.value_per_share == pytest.approx(17.90, abs=0.005)

    def test_stable_reinvestment_given_directly(self):
        a = private_firm_going_concern(**INFOSOFT)
        inputs = dict(INFOSOFT, stable_roc=None, stable_reinvestment_rate=0.25)
        b = private_firm_going_concern(**inputs)
        assert b.value == pytest.approx(a.value)

    @given(
        st.floats(10.0, 1e3),
        st.floats(0.0, 0.4),
        st.floats(0.06, 0.15),
        st.floats(0.0, 0.04),
    )
    def test_collapses_to_stable_growth(self, ebit, tax, rate, growth):
        # High growth at the stable values for any length is the stable model.
        stable = private_firm_going_concern(
            ebit,
            tax,
            growth,
            0,
            0,
            rate,
            growth,
            reinvestment_rate=0.3,
            stable_reinvestment_rate=0.3,
        )
        expected = ebit * (1 - tax) * (1 + growth) * 0.7 / (rate - growth)
        assert stable.value == pytest.approx(expected)
        longer = private_firm_going_concern(
            ebit,
            tax,
            growth,
            4,
            3,
            rate,
            growth,
            reinvestment_rate=0.3,
            stable_reinvestment_rate=0.3,
        )
        assert longer.value == pytest.approx(expected)

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="exactly one"):
            private_firm_going_concern(**dict(INFOSOFT, stable_reinvestment_rate=0.25))
        with pytest.raises(TypeError, match="n_transition_years"):
            private_firm_going_concern(**dict(INFOSOFT, n_transition_years=1.5))
        with pytest.raises(TypeError, match="scalar"):
            private_firm_going_concern(**dict(INFOSOFT, cost_of_capital=[0.1, 0.2]))

    def test_policies(self):
        bad = dict(INFOSOFT, stable_cost_of_capital=0.03)
        with pytest.raises(ValueError, match="stable_cost_of_capital"):
            private_firm_going_concern(**bad)
        with iv.config_context(invalid="nan"):
            res = private_firm_going_concern(**bad)
        assert np.isnan(res.value) and np.isnan(res.terminal_value)
        assert np.isfinite(res.pv_cash_flows)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = private_firm_going_concern(**dict(INFOSOFT, stable_roc=0.0))
        assert np.isnan(res.value)


# ---------------------------------------------------------------------------
# Control, voting shares and private equity
# ---------------------------------------------------------------------------


class TestControl:
    @pytest.mark.book
    def test_controlling_and_minority_blocks(self):
        # P. 944 (Russian ed.): status quo value $100 million, optimal value
        # $150 million: 51 % is worth 0.51 x 150 = $76.5 million, 49 % only
        # 0.49 x 100 = $49 million.
        assert stake_value(0.51, 100.0, 150.0) == pytest.approx(76.5)
        assert stake_value(0.49, 100.0, 150.0) == pytest.approx(49.0)
        assert stake_value(0.30, 100.0, 150.0, controlling=True) == pytest.approx(45.0)
        assert control_premium(100.0, 150.0) == pytest.approx(0.5)

    def test_kinds(self):
        share = pd.Series([0.49, 0.51], index=["minority", "control"])
        out = stake_value(share, 100.0, 150.0)
        assert list(out.index) == ["minority", "control"]
        assert out["control"] == pytest.approx(76.5)
        assert stake_value(np.array([[0.2], [0.8]]), [100.0, 120.0], 150.0).shape == (
            2,
            2,
        )
        assert list(
            control_premium(pd.Series([100.0, 150.0], index=["a", "b"]), 150.0).index
        ) == ["a", "b"]

    def test_policies(self):
        with pytest.raises(ValueError, match="share"):
            stake_value(1.2, 100.0, 150.0)
        with pytest.raises(ValueError, match="status_quo_value"):
            control_premium(0.0, 150.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(stake_value(-0.1, 100.0, 150.0))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(control_premium(-1.0, 150.0))


class TestVotingShares:
    @pytest.mark.book
    def test_infosoft(self):
        # Illustration 24.13, pp. 944-945 (Russian ed.): status quo $17.904
        # million, optimal $20 million, 0.1 million voting and 0.9 million
        # non-voting shares, 25 % probability of a management change:
        # non-voting $17.90, voting $17.90 + 2.096 x 0.25 / 0.1 = $23.14.
        res = voting_share_values(
            17.904, 0.1, 0.9, optimal_value=20.0, probability_of_change=0.25
        )
        assert isinstance(res, VotingSharesResult)
        assert res.nonvoting_value == pytest.approx(17.90, abs=0.005)
        assert res.voting_value == pytest.approx(23.14, abs=0.005)
        assert res.value_of_control == pytest.approx((20.0 - 17.904) * 0.25)

    @given(
        st.floats(1.0, 1e3),
        st.floats(0.0, 500.0),
        st.floats(0.01, 10.0),
        st.floats(0.0, 10.0),
    )
    def test_identities(self, status_quo, gain, n_voting, n_nonvoting):
        none = voting_share_values(
            status_quo,
            n_voting,
            n_nonvoting,
            optimal_value=status_quo + gain,
            probability_of_change=0.0,
        )
        assert none.voting_value == pytest.approx(none.nonvoting_value)
        res = voting_share_values(
            status_quo,
            n_voting,
            n_nonvoting,
            optimal_value=status_quo + gain,
            probability_of_change=0.6,
        )
        total = res.voting_value * n_voting + res.nonvoting_value * n_nonvoting
        assert total == pytest.approx(status_quo + 0.6 * gain)

    def test_kinds(self):
        p = pd.Series([0.25, 0.5], index=["entrenched", "contestable"])
        res = voting_share_values(
            17.904, 0.1, 0.9, optimal_value=20.0, probability_of_change=p
        )
        assert list(res.voting_value.index) == ["entrenched", "contestable"]
        assert voting_share_values(
            17.904,
            0.1,
            0.9,
            optimal_value=20.0,
            probability_of_change=np.array([[0.1], [0.2]]),
        ).voting_value.shape == (2, 1)

    def test_policies(self):
        def call(n_voting=0.1, n_nonvoting=0.9, probability=0.25):
            return voting_share_values(
                17.904,
                n_voting,
                n_nonvoting,
                optimal_value=20.0,
                probability_of_change=probability,
            )

        with pytest.raises(ValueError, match="probability_of_change"):
            call(probability=1.5)
        with pytest.raises(ValueError, match="n_voting"):
            call(n_voting=0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(call(n_nonvoting=-0.9).voting_value)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(call(probability=-0.2).nonvoting_value)


class TestStaged:
    @pytest.mark.book
    def test_owner_venture_capitalist_ipo(self):
        # Pp. 946-947 (Russian ed.): market beta 1, risk-free rate 4 %, equity
        # risk premium 5 %; costs of equity 24 %, 24 %, 14 %, 14 %, 14 % and 9 %
        # after the IPO; terminal value 175 / (0.09 - 0.02) = 2,500; value 1,502.
        res = private_firm_staged(
            STAGED_CASH_FLOWS,
            1.0,
            STAGED_CORRELATIONS,
            0.04,
            0.05,
            stable_growth=0.02,
            terminal_cash_flow=175.0,
        )
        assert isinstance(res, StagedValueResult)
        table = res.projection
        assert_allclose(table["total_beta"], [4.0, 4.0, 2.0, 2.0, 2.0])
        assert_allclose(table["discount_rate"], [0.24, 0.24, 0.14, 0.14, 0.14])
        assert_allclose(
            1.0 / table["discount_factor"],
            [1.24, 1.5376, 1.7529, 1.9983, 2.2780],
            atol=PCT,
        )
        assert res.terminal_cost_of_equity == pytest.approx(0.09)
        assert res.terminal_value == pytest.approx(2500.0)
        pv = table["present_value"].to_numpy().copy()
        pv[-1] += res.pv_terminal_value  # the book adds the terminal value to year 5
        assert_allclose(pv, [80.65, 81.30, 85.57, 82.57, 1172.07], atol=0.005)
        assert res.value == pytest.approx(1502.0, abs=0.5)

    @pytest.mark.book
    def test_single_cost_of_equity_comparisons(self):
        # P. 947 (Russian ed.): the owner's 24 % in every forecast year gives
        # $1,221 and the market's 9 % gives $2,165. Both keep the terminal value
        # at 9 % (2,500); the book's "on an infinite horizon" is loose: with 24 %
        # in the terminal value too the value would be $640.
        owner = private_firm_staged(
            STAGED_CASH_FLOWS,
            1.0,
            0.25,
            0.04,
            0.05,
            stable_growth=0.02,
            terminal_cash_flow=175.0,
        )
        market = private_firm_staged(
            STAGED_CASH_FLOWS,
            1.0,
            1.0,
            0.04,
            0.05,
            stable_growth=0.02,
            terminal_cash_flow=175.0,
        )
        assert owner.value == pytest.approx(1221.0, abs=0.5)
        assert market.value == pytest.approx(2165.0, abs=0.5)
        everywhere = private_firm_staged(
            STAGED_CASH_FLOWS,
            1.0,
            0.25,
            0.04,
            0.05,
            stable_growth=0.02,
            terminal_cash_flow=175.0,
            terminal_correlation=0.25,
        )
        assert everywhere.value == pytest.approx(640.0, abs=0.5)

    def test_default_terminal_cash_flow_and_index(self):
        flows = pd.Series(
            STAGED_CASH_FLOWS, index=pd.Index(range(2012, 2017), name="year")
        )
        res = private_firm_staged(
            flows, 1.0, STAGED_CORRELATIONS, 0.04, 0.05, stable_growth=0.02
        )
        assert list(res.projection.index) == list(range(2012, 2017))
        assert res.terminal_cash_flow == pytest.approx(170.0 * 1.02)

    def test_policies(self):
        with pytest.raises(ValueError, match="correlation"):
            private_firm_staged(
                STAGED_CASH_FLOWS, 1.0, 0.0, 0.04, 0.05, stable_growth=0.02
            )
        with pytest.raises(ValueError, match="terminal"):
            private_firm_staged(
                STAGED_CASH_FLOWS, 1.0, 0.5, 0.04, 0.05, stable_growth=0.10
            )
        with iv.config_context(invalid="nan"):
            res = private_firm_staged(
                STAGED_CASH_FLOWS, 1.0, 0.5, 0.04, 0.05, stable_growth=0.10
            )
        assert np.isnan(res.value) and np.isfinite(res.pv_cash_flows)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = private_firm_staged(
                STAGED_CASH_FLOWS,
                1.0,
                [0.5, 0.5, 0.5, 0.5, 1.5],
                0.04,
                0.05,
                stable_growth=0.02,
            )
        assert np.isnan(res.value)
        with pytest.raises(ValueError, match="length"):
            private_firm_staged(
                STAGED_CASH_FLOWS, 1.0, [0.5, 0.5], 0.04, 0.05, stable_growth=0.02
            )


class TestOwnership:
    @pytest.mark.book
    def test_private_equity_stake(self):
        # Illustration 24.14, pp. 947-948 (Russian ed.): pre-cash value $30
        # million; with the $10 million the equity is worth $50 million plus the
        # cash, a post-cash value of $60 million. Ask for at least 10 / 60 and
        # at most 10 / (30 + 10) = 25 %. The book prints 16.66 % (truncated).
        res = private_equity_ownership(10.0, 30.0, 60.0)
        assert isinstance(res, PrivateEquityOwnershipResult)
        assert res.minimum_ownership == pytest.approx(0.1667, abs=PCT)
        assert res.maximum_ownership == pytest.approx(0.25)

    def test_kinds(self):
        post = pd.Series([60.0, 45.0], index=["fast growth", "slow growth"])
        res = private_equity_ownership(10.0, 30.0, post)
        assert list(res.minimum_ownership.index) == ["fast growth", "slow growth"]
        grid = private_equity_ownership(np.array([[5.0], [10.0]]), 30.0, [40.0, 60.0])
        assert grid.minimum_ownership.shape == (2, 2)

    def test_policies(self):
        with pytest.raises(ValueError, match="post_cash_value"):
            private_equity_ownership(10.0, 30.0, 0.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(
                private_equity_ownership(10.0, -20.0, 60.0).maximum_ownership
            )
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            assert np.isnan(
                private_equity_ownership(-10.0, 30.0, 60.0).minimum_ownership
            )


# ---------------------------------------------------------------------------
# Relative valuation
# ---------------------------------------------------------------------------


class TestMultiples:
    @pytest.mark.book
    def test_restaurant_pe(self):
        # P. 953 (Russian ed.): a public restaurant PE of 12 overstates what
        # Chez Pierre should trade at. Illustration: the 28.75 % illiquidity
        # discount of 24.10 and the private cost of equity of 17.65 % instead
        # of the market's 9 %, with 2 % stable growth.
        liquidity_only = private_firm_multiple(12.0, illiquidity_discount=0.2875)
        assert liquidity_only == pytest.approx(12.0 * 0.7125)
        both = private_firm_multiple(
            12.0,
            illiquidity_discount=0.2875,
            discount_rate=0.09,
            private_discount_rate=0.1765,
            stable_growth=0.02,
        )
        assert both == pytest.approx(12.0 * 0.7125 * 0.07 / 0.1565)

    def test_survival(self):
        out = private_firm_multiple(
            10.0, probability_of_distress=0.2, distress_sale_ratio=0.5
        )
        assert out == pytest.approx(10.0 * (0.8 + 0.2 * 0.5))

    @pytest.mark.book
    def test_transaction_multiple(self):
        # P. 952 (Russian ed.): deals of June-December 2008 should be marked
        # down for the fall of the market (small-cap indices lost about 40 %).
        assert adjust_transaction_multiple(10.0, -0.40) == pytest.approx(6.0)

    def test_kinds(self):
        multiples = pd.Series([12.0, 8.0], index=["PE", "EV/EBITDA"])
        out = private_firm_multiple(multiples, illiquidity_discount=0.25)
        assert list(out.index) == ["PE", "EV/EBITDA"]
        assert private_firm_multiple(
            np.array([[12.0], [8.0]]), illiquidity_discount=[0.2, 0.3]
        ).shape == (2, 2)
        assert list(adjust_transaction_multiple(multiples, -0.4).index) == [
            "PE",
            "EV/EBITDA",
        ]

    def test_structural_errors(self):
        with pytest.raises(ValueError, match="private_discount_rate"):
            private_firm_multiple(12.0, discount_rate=0.09)

    def test_policies(self):
        with pytest.raises(ValueError, match="illiquidity_discount"):
            private_firm_multiple(12.0, illiquidity_discount=1.2)
        with pytest.raises(ValueError, match="market_change"):
            adjust_transaction_multiple(10.0, -1.0)
        with iv.config_context(invalid="nan"):
            assert np.isnan(private_firm_multiple(12.0, probability_of_distress=1.5))
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            out = private_firm_multiple(
                12.0,
                discount_rate=0.09,
                private_discount_rate=0.015,
                stable_growth=0.02,
            )
        assert np.isnan(out)


# ---------------------------------------------------------------------------
# Every domain check under every policy
# ---------------------------------------------------------------------------


def _perpetuity(rate):
    return 100.0 / (rate - 0.02)


POLICY_CASES = [
    pytest.param(lambda: total_beta(1.0, 0.0), "correlation", None, id="total_beta"),
    pytest.param(
        lambda: private_firm_cost_of_capital(
            1.0, 0.2, 0.4, 0.04, 0.05, 0.06, correlation=1.5
        ),
        "correlation",
        "cost_of_capital",
        id="cost_of_capital-correlation",
    ),
    pytest.param(
        lambda: private_firm_cost_of_capital(1.0, -0.2, 0.4, 0.04, 0.05, 0.06),
        "debt_to_equity",
        "cost_of_capital",
        id="cost_of_capital-debt_to_equity",
    ),
    pytest.param(
        lambda: consistent_cost_of_capital(
            _perpetuity, 5000.0, 1.0, 0.4, 0.04, 0.05, 0.06, debt_to_equity=0.5
        ),
        "firm value",
        "cost_of_capital",
        id="consistent-debt_above_value",
    ),
    pytest.param(
        lambda: after_personal_tax_cost_of_equity(0.08, 1.5),
        "personal_tax_rate",
        None,
        id="after_personal_tax",
    ),
    pytest.param(
        lambda: adjust_private_firm_earnings(400.0, 1.2),
        "tax_rate",
        "net_income",
        id="earnings-tax_rate",
    ),
    pytest.param(lambda: key_person_discount(0.0, 1.0), "value", None, id="key_person"),
    pytest.param(
        lambda: illiquidity_discount_restricted_stock(0.0),
        "revenue",
        None,
        id="restricted-revenue",
    ),
    pytest.param(
        lambda: illiquidity_discount_restricted_stock(10.0, block_size=0.0),
        "block_size",
        None,
        id="restricted-block_size",
    ),
    pytest.param(
        lambda: illiquidity_discount_revenue_adjusted(-1.0),
        "revenue",
        None,
        id="adjusted-revenue",
    ),
    pytest.param(
        lambda: illiquidity_discount_revenue_adjusted(10.0, base_revenue=0.0),
        "base_revenue",
        None,
        id="adjusted-base_revenue",
    ),
    pytest.param(
        lambda: illiquidity_discount_revenue_adjusted(10.0, base_discount=-0.1),
        "base_discount",
        None,
        id="adjusted-base_discount",
    ),
    pytest.param(
        lambda: illiquidity_discount_revenue_adjusted(10.0, block_size=2.0),
        "block_size",
        None,
        id="adjusted-block_size",
    ),
    pytest.param(
        lambda: illiquidity_discount_bid_ask(0.0), "revenue", None, id="bid_ask"
    ),
    pytest.param(
        lambda: illiquidity_discount_put(-0.1, 1.0, 0.03),
        "volatility",
        None,
        id="put-volatility",
    ),
    pytest.param(
        lambda: illiquidity_discount_put(0.3, -1.0, 0.03),
        "maturity",
        None,
        id="put-maturity",
    ),
    pytest.param(
        lambda: illiquidity_discount_lookback(-0.1, 1.0),
        "volatility",
        None,
        id="lookback-volatility",
    ),
    pytest.param(
        lambda: illiquidity_discount_lookback(0.3, -1.0),
        "maturity",
        None,
        id="lookback-maturity",
    ),
    pytest.param(
        lambda: private_firm_finite_life(
            100.0, 0.4, 0.02, 5, 0.1, illiquidity_discount=1.5
        ),
        "illiquidity_discount",
        "common_equity_value",
        id="finite_life-discount",
    ),
    pytest.param(
        lambda: private_firm_finite_life(
            100.0, 0.4, 0.02, 5, 0.1, shares_outstanding=-1.0
        ),
        "shares_outstanding",
        "value_per_share",
        id="finite_life-shares",
    ),
    pytest.param(
        lambda: private_firm_going_concern(
            **dict(INFOSOFT, stable_cost_of_capital=0.02)
        ),
        "stable_cost_of_capital",
        "value",
        id="going_concern-stable_cost",
    ),
    pytest.param(
        lambda: private_firm_going_concern(**dict(INFOSOFT, stable_roc=-0.1)),
        "stable_roc",
        "value",
        id="going_concern-stable_roc",
    ),
    pytest.param(
        lambda: stake_value(1.5, 100.0, 150.0), "share", None, id="stake_value"
    ),
    pytest.param(
        lambda: control_premium(0.0, 150.0),
        "status_quo_value",
        None,
        id="control_premium",
    ),
    pytest.param(
        lambda: voting_share_values(
            17.9, 0.0, 0.9, optimal_value=20.0, probability_of_change=0.25
        ),
        "n_voting",
        "voting_value",
        id="voting-n_voting",
    ),
    pytest.param(
        lambda: voting_share_values(
            17.9, 0.1, -0.9, optimal_value=20.0, probability_of_change=0.25
        ),
        "n_nonvoting",
        "voting_value",
        id="voting-n_nonvoting",
    ),
    pytest.param(
        lambda: voting_share_values(
            17.9, 0.1, 0.9, optimal_value=20.0, probability_of_change=1.5
        ),
        "probability_of_change",
        "voting_value",
        id="voting-probability",
    ),
    pytest.param(
        lambda: private_firm_staged(
            STAGED_CASH_FLOWS, 1.0, 1.5, 0.04, 0.05, stable_growth=0.02
        ),
        "correlations",
        "value",
        id="staged-correlations",
    ),
    pytest.param(
        lambda: private_firm_staged(
            STAGED_CASH_FLOWS,
            1.0,
            0.5,
            0.04,
            0.05,
            stable_growth=0.02,
            terminal_correlation=0.0,
        ),
        "terminal_correlation",
        "value",
        id="staged-terminal_correlation",
    ),
    pytest.param(
        lambda: private_firm_staged(
            STAGED_CASH_FLOWS, 1.0, 0.5, 0.04, 0.05, stable_growth=0.10
        ),
        "terminal cost of equity",
        "value",
        id="staged-terminal_cost",
    ),
    pytest.param(
        lambda: private_equity_ownership(0.0, 30.0, 60.0),
        "investment",
        "minimum_ownership",
        id="ownership-investment",
    ),
    pytest.param(
        lambda: private_equity_ownership(10.0, 30.0, -1.0),
        "post_cash_value",
        "minimum_ownership",
        id="ownership-post_cash",
    ),
    pytest.param(
        lambda: private_equity_ownership(10.0, -20.0, 60.0),
        "pre_cash_value",
        "maximum_ownership",
        id="ownership-pre_cash",
    ),
    pytest.param(
        lambda: private_firm_multiple(12.0, illiquidity_discount=1.2),
        "illiquidity_discount",
        None,
        id="multiple-illiquidity",
    ),
    pytest.param(
        lambda: private_firm_multiple(12.0, distress_sale_ratio=-0.5),
        "distress_sale_ratio",
        None,
        id="multiple-distress_ratio",
    ),
    pytest.param(
        lambda: private_firm_multiple(12.0, probability_of_distress=1.5),
        "probability_of_distress",
        None,
        id="multiple-probability",
    ),
    pytest.param(
        lambda: private_firm_multiple(
            12.0, discount_rate=0.01, private_discount_rate=0.15, stable_growth=0.02
        ),
        "discount_rate must",
        None,
        id="multiple-discount_rate",
    ),
    pytest.param(
        lambda: private_firm_multiple(
            12.0, discount_rate=0.09, private_discount_rate=0.01, stable_growth=0.02
        ),
        "private_discount_rate",
        None,
        id="multiple-private_discount_rate",
    ),
    pytest.param(
        lambda: adjust_transaction_multiple(10.0, -1.5),
        "market_change",
        None,
        id="transaction_multiple",
    ),
]


@pytest.mark.parametrize(("call", "match", "field"), POLICY_CASES)
def test_invalid_input_policies(call, match, field):
    def value(result):
        return result if field is None else getattr(result, field)

    with pytest.raises(ValueError, match=match):
        call()
    with iv.config_context(invalid="nan"):
        assert np.isnan(value(call()))
    with (
        iv.config_context(invalid="warn"),
        pytest.warns(InvalidInputWarning, match=match),
    ):
        assert np.isnan(value(call()))


# ---------------------------------------------------------------------------
# Regressions found by the independent review (R8)
# ---------------------------------------------------------------------------


class TestReviewRegressions:
    def test_staged_series_matched_by_label(self):
        years = pd.Index(range(2012, 2017), name="year")
        kwargs = {"stable_growth": 0.02, "terminal_cash_flow": 175.0}
        betas = pd.Series([2.0, 1.0, 1.0, 1.0, 1.0], index=years)
        rhos = pd.Series(STAGED_CORRELATIONS, index=years)
        in_order = private_firm_staged(
            list(STAGED_CASH_FLOWS), betas, rhos, 0.04, 0.05, **kwargs
        )
        # With the cash flows a plain list, a reordered beta Series was paired
        # with the correlations by position.
        reordered = private_firm_staged(
            list(STAGED_CASH_FLOWS), betas[::-1], rhos, 0.04, 0.05, **kwargs
        )
        assert reordered.value == pytest.approx(in_order.value, rel=1e-12)
        assert list(reordered.projection.index) == list(years)
        # Labels that are not the same years raise instead of giving nan.
        with pytest.raises(ValueError, match="same labels"):
            private_firm_staged(
                pd.Series(STAGED_CASH_FLOWS, index=years),
                1.0,
                pd.Series(STAGED_CORRELATIONS),
                0.04,
                0.05,
                **kwargs,
            )

    def test_tax_rate_is_checked(self):
        with pytest.raises(ValueError, match="tax_rate must be between 0 and 1"):
            private_firm_finite_life(319.62, 1.5, 0.02, 12, 0.15)
        with pytest.raises(ValueError, match="tax_rate must be between 0 and 1"):
            private_firm_going_concern(
                1500.0,
                1.5,
                0.18,
                5,
                5,
                0.115,
                0.03,
                reinvestment_rate=0.9,
                stable_roc=0.12,
            )
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            res = private_firm_cost_of_capital(
                1.21, 0.2208, [0.40, 1.5], 0.035, 0.05, 0.075
            )
        assert [str(w.message) for w in record] == ["tax_rate must be between 0 and 1"]
        assert np.isfinite(res.cost_of_capital[0]) and np.isnan(res.cost_of_capital[1])
        assert np.isnan(res.after_tax_cost_of_debt[1])

    def test_cost_of_capital_and_liquidation_value_named(self):
        with pytest.raises(ValueError, match="cost_of_capital must be greater than -1"):
            private_firm_finite_life(319.62, 0.40, 0.02, 12, -1.5)
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            res = private_firm_going_concern(
                1500.0,
                0.40,
                0.18,
                5,
                5,
                -1.5,
                0.03,
                reinvestment_rate=0.9,
                stable_roc=0.12,
            )
        assert [str(w.message) for w in record] == [
            "cost_of_capital must be greater than -1"
        ]
        assert np.isnan(res.value)
        with pytest.raises(ValueError, match="liquidation_value must be finite"):
            private_firm_finite_life(
                319.62, 0.40, 0.02, 12, 0.15, liquidation_value=np.inf
            )

    def test_put_discount_warns_once(self):
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning) as record,
        ):
            out = illiquidity_discount_put([0.3, -1.0], 2.0, 0.035)
        assert [str(w.message) for w in record] == ["volatility must be non-negative"]
        assert out[0] == pytest.approx(0.1307, abs=5e-5) and np.isnan(out[1])
        labelled = illiquidity_discount_put(
            pd.Series([0.3, 0.4], index=["a", "b"]),
            pd.Series([1.0, 2.0], index=["b", "a"]),
            0.035,
        )
        assert labelled["a"] == pytest.approx(
            black_scholes_put(1.0, 1.0, 2.0, 0.3, 0.035)
        )

    def test_missing_firm_value_propagates(self):
        res = consistent_cost_of_capital(
            lambda rate: float("nan"),
            400.0,
            1.0,
            0.40,
            0.04,
            0.05,
            0.06,
            debt_to_equity=0.5,
        )
        assert np.isnan(res.cost_of_capital) and np.isnan(res.firm_value)
