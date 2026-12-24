from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
import investval.dcf._equity as equity_module
from investval._results import Result
from investval.cost_of_capital import capm_cost_of_equity
from investval.dcf import (
    EquityBridgeResult,
    ValuePerShareResult,
    VotingSharesResult,
    cash_value_low_return,
    cash_value_mistrusted,
    cash_value_trapped,
    closed_end_fund_premium,
    cross_holding_value,
    cross_holding_value_from_book,
    employee_options_value,
    equity_bridge,
    expected_liability,
    fcfe_stable,
    minority_interest_value,
    pension_surplus_value,
    terminal_value_from_earnings,
    value_per_share_fully_diluted,
    value_per_share_option_value,
    value_per_share_treasury_stock,
    voting_share_values,
)
from investval.exceptions import ConvergenceError, InvalidInputWarning
from investval.options import black_scholes_call, dilution_adjusted_call
from investval.risk import portfolio_beta
from investval.tvm import annuity_present_value, present_value

PCT = 5e-5  # half a unit of a percentage printed with two decimals

# Cisco, illustrations 16.8 and 16.9, pp. 616 and 620 (Russian ed.): equity
# value ($ millions), shares and options (millions), average strike, average
# maturity, volatility, risk-free rate and dividend yield. The book does not
# print the risk-free rate; the 3.5 % Treasury rate of May 2011 (used for
# Target in ch. 15) reproduces its option value of $2.96.
CISCO = (113331.0, 5528.0, 732.0, 21.39, 3.94, 0.40, 0.035, 0.0148)
CISCO_OPTION = (21.39, 3.94, 0.40, 0.035, 0.0148)  # strike ... dividend yield


def _check_policies(call, match):
    """Raise by default; nan under "nan"; warn and nan under "warn"."""
    with pytest.raises(ValueError, match=match):
        call()
    with iv.config_context(invalid="nan"):
        assert np.all(np.isnan(call()))
    with (
        iv.config_context(invalid="warn"),
        pytest.warns(InvalidInputWarning, match=match),
    ):
        out = call()
    assert np.all(np.isnan(out))


def _option_value_call(**overrides):
    kwargs = dict(
        zip(
            (
                "equity_value",
                "shares_outstanding",
                "n_options",
                "strike",
                "maturity",
                "volatility",
                "riskfree_rate",
                "dividend_yield",
            ),
            CISCO,
            strict=True,
        )
    )
    kwargs.update(overrides)
    return lambda: value_per_share_option_value(**kwargs).value_per_share


POLICY_CASES = {
    "bridge-shares": (
        lambda: equity_bridge(100.0, 0.0).value_per_share,
        "shares_outstanding",
    ),
    "low-return-required-return": (
        lambda: cash_value_low_return(200.0, 0.03, 0.0),
        "required_return",
    ),
    "low-return-cash-yield": (
        lambda: cash_value_low_return(200.0, -0.01, 0.045),
        "cash_yield",
    ),
    "mistrusted-probability": (
        lambda: cash_value_mistrusted(200.0, 1.5, 50.0),
        "change_in_probability",
    ),
    "mistrusted-overpayment": (
        lambda: cash_value_mistrusted(200.0, 0.3, -50.0),
        "expected_overpayment",
    ),
    "trapped-tax-rate": (
        lambda: cash_value_trapped(20.0, 1.2),
        "repatriation_tax_rate",
    ),
    "pension-tax-rate": (
        lambda: pension_surplus_value(1000.0, -0.1),
        "withdrawal_tax_rate",
    ),
    "liability-probability": (
        lambda: expected_liability(1.1, 1000.0),
        "probability",
    ),
    "liability-discount-rate": (
        lambda: expected_liability(0.1, 1000.0, discount_rate=-1.0, n_years=2.0),
        "discount_rate",
    ),
    "liability-n-years": (
        lambda: expected_liability(0.1, 1000.0, discount_rate=0.05, n_years=-1.0),
        "n_years",
    ),
    "fund-expected-return": (
        lambda: closed_end_fund_premium(0.10, 0.0, 4000.0),
        "expected_return",
    ),
    "fund-n-years": (
        lambda: closed_end_fund_premium(0.10, 0.12, 4000.0, n_years=-1.0),
        "n_years",
    ),
    "cross-holding-ownership": (
        lambda: cross_holding_value(900.0, 1.2),
        "ownership",
    ),
    "from-book-multiple": (
        lambda: cross_holding_value_from_book(50.0, -1.0),
        "price_to_book",
    ),
    "minority-ownership": (
        lambda: minority_interest_value(900.0, -0.1),
        "ownership",
    ),
    "fully-diluted-count": (
        lambda: value_per_share_fully_diluted(100.0, 0.0, 0.0),
        "shares_outstanding",
    ),
    "fully-diluted-options": (
        lambda: value_per_share_fully_diluted(100.0, 10.0, -1.0),
        "n_options",
    ),
    "treasury-stock-count": (
        lambda: value_per_share_treasury_stock(100.0, 0.0, 0.0, 5.0),
        "shares_outstanding",
    ),
    "treasury-stock-options": (
        lambda: value_per_share_treasury_stock(100.0, 10.0, -1.0, 5.0),
        "n_options",
    ),
    "treasury-stock-strike": (
        lambda: value_per_share_treasury_stock(100.0, 10.0, 1.0, -5.0),
        "strike",
    ),
    "employee-options-tax-rate": (
        lambda: employee_options_value(
            16.26, *CISCO_OPTION, n_shares=5528.0, n_options=732.0, tax_rate=1.5
        ),
        "tax_rate",
    ),
    "option-value-shares": (_option_value_call(shares_outstanding=0.0), "shares"),
    "option-value-options": (_option_value_call(n_options=-1.0), "n_options"),
    "option-value-tax-rate": (_option_value_call(tax_rate=-0.1), "tax_rate"),
    "option-value-price": (_option_value_call(price=-1.0), "price"),
    "option-value-equity": (_option_value_call(equity_value=-1.0), "equity_value"),
    "voting-count": (
        lambda: voting_share_values(500.0, 0.0, 25.0, voting_premium=0.1).voting_value,
        "n_voting",
    ),
    "nonvoting-count": (
        lambda: (
            voting_share_values(500.0, 25.0, -1.0, voting_premium=0.1).nonvoting_value
        ),
        "n_nonvoting",
    ),
    "voting-premium": (
        lambda: (
            voting_share_values(500.0, 25.0, 25.0, voting_premium=-1.0).voting_value
        ),
        "voting_premium",
    ),
    "voting-probability": (
        lambda: (
            voting_share_values(
                5484.0, 9.616, 6.748, optimal_value=5726.0, probability_of_change=1.3
            ).voting_value
        ),
        "probability_of_change",
    ),
    "voting-optimal-value": (
        lambda: (
            voting_share_values(
                5484.0, 9.616, 6.748, optimal_value=5000.0, probability_of_change=0.3
            ).control_premium
        ),
        "optimal_value",
    ),
}


@pytest.mark.parametrize(
    ("call", "match"), list(POLICY_CASES.values()), ids=list(POLICY_CASES)
)
def test_invalid_input_policies(call, match):
    _check_policies(call, match)


def test_all_is_sorted_and_complete():
    assert equity_module.__all__ == sorted(equity_module.__all__)
    for name in equity_module.__all__:
        assert hasattr(equity_module, name)


class TestEquityBridge:
    @pytest.mark.book
    def test_telesp(self):
        # Illustration 15.1, p. 540 (Russian ed.), BR millions: operating
        # assets 25,901 plus cash 1,557 minus debt 5,519.
        res = equity_bridge(25901.0, cash=1557.0, debt=5519.0)
        assert isinstance(res, EquityBridgeResult) and isinstance(res, Result)
        assert res.firm_value == pytest.approx(27458.0)
        assert res.equity_value == pytest.approx(21939.0, abs=0.5)
        assert res.common_equity_value == pytest.approx(21939.0, abs=0.5)
        # No share count: no value per share.
        assert res.shares_outstanding is None
        assert np.isnan(res.value_per_share)

    @pytest.mark.book
    def test_target(self):
        # Illustration 15.2, p. 544 (Russian ed.), $ millions. The value of the
        # operating assets, 57,086, is implied by the printed equity value.
        res = equity_bridge(57086.0, 689.13, cash=1712.0, debt=18162.0)
        assert res.equity_value == pytest.approx(40636.0, abs=0.5)
        assert res.value_per_share == pytest.approx(58.97, abs=0.005)

    @pytest.mark.book
    def test_gerdau(self):
        # Illustration 15.4, pp. 549-550 (Russian ed.), $ millions. The formula
        # divides by "449,82", a misprint for the 1,681.12 million shares of the
        # text (17,012 / 449.82 would be $37.82). Cash is $2,404 m in the text
        # and $2,403 m in the formula; we use the formula's 2,403 (both give
        # $10.12). Minority interests are at their estimated market value.
        res = equity_bridge(
            26996.0, 1681.12, cash=2403.0, debt=9788.0, minority_interests=2599.0
        )
        assert res.equity_value == pytest.approx(17012.0)
        assert res.value_per_share == pytest.approx(10.12, abs=0.005)
        # At R$2.252 per dollar, R$22.79 a share.
        assert res.value_per_share * 2.252 == pytest.approx(22.79, abs=0.005)

    @pytest.mark.book
    def test_cisco(self):
        # Illustration 16.9, p. 620 (Russian ed.), $ millions: the equity value
        # less the $2,165 m value of the employee options.
        res = equity_bridge(113331.0, 5528.0, options_value=2165.0)
        assert res.common_equity_value == pytest.approx(111166.0)
        assert res.value_per_share == pytest.approx(20.1096, abs=PCT)
        # The book prints 20.10: 20.1096 truncated, hence rel=5e-3.
        assert res.value_per_share == pytest.approx(20.10, rel=5e-3)

    @pytest.mark.book
    def test_tata_motors(self):
        # Illustration 16.7, p. 607 (Russian ed.), Rs millions. The listed
        # holdings are worth 13,596 at market; the text prints 13,527 for Tata
        # Steel and 24.3 for Tata Chemicals, which sum to 13,551.3 (13,596
        # needs 13,571.7 for Tata Steel: transposed digits). The other holdings
        # are at their book value of 137,875.
        holdings = 13596.0 + 137875.0
        assert holdings == pytest.approx(151471.0)
        res = equity_bridge(210832.0, cross_holdings=holdings)
        # "Almost 42 %" of the value of the firm.
        assert res.cross_holdings / res.firm_value == pytest.approx(0.42, abs=0.005)

    def test_every_claim_is_subtracted(self):
        res = equity_bridge(
            1000.0,
            10.0,
            cash=100.0,
            cross_holdings=50.0,
            other_assets=25.0,
            debt=300.0,
            minority_interests=40.0,
            preferred_stock=30.0,
            other_claims=20.0,
            options_value=15.0,
        )
        assert res.firm_value == pytest.approx(1175.0)
        assert res.equity_value == pytest.approx(785.0)
        assert res.common_equity_value == pytest.approx(770.0)
        assert res.value_per_share == pytest.approx(77.0)
        assert type(res.value_per_share) is float
        assert res.to_series()["equity_value"] == pytest.approx(785.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            res.debt = 0.0

    @given(
        st.floats(0.0, 1e6),
        st.lists(st.floats(0.0, 1e5), min_size=8, max_size=8),
        st.floats(1.0, 1e4),
    )
    def test_identities(self, operating, amounts, shares):
        cash, cross, other, debt, minority, preferred, claims, options = amounts
        res = equity_bridge(
            operating,
            shares,
            cash=cash,
            cross_holdings=cross,
            other_assets=other,
            debt=debt,
            minority_interests=minority,
            preferred_stock=preferred,
            other_claims=claims,
            options_value=options,
        )
        tol = {"rel": 1e-12, "abs": 1e-6}
        assert res.firm_value == pytest.approx(operating + cash + cross + other, **tol)
        claims_total = debt + minority + preferred + claims
        assert res.equity_value == pytest.approx(res.firm_value - claims_total, **tol)
        assert res.common_equity_value == pytest.approx(
            res.equity_value - options, **tol
        )
        assert res.value_per_share * shares == pytest.approx(
            res.common_equity_value, **tol
        )

    def test_series_keep_their_labels_and_align(self):
        operating = pd.Series([1000.0, 2000.0], index=["x", "y"])
        debt = pd.Series([500.0, 100.0], index=["y", "x"])
        res = equity_bridge(operating, 10.0, debt=debt)
        assert list(res.value_per_share.index) == ["x", "y"]
        assert res.equity_value["x"] == pytest.approx(900.0)
        assert res.equity_value["y"] == pytest.approx(1500.0)
        # Without a share count the value per share is nan with the labels.
        no_shares = equity_bridge(operating)
        assert list(no_shares.value_per_share.index) == ["x", "y"]
        assert no_shares.value_per_share.isna().all()

    def test_arrays_broadcast(self):
        res = equity_bridge(
            np.array([[1000.0], [2000.0]]), 10.0, debt=np.array([0.0, 100.0, 500.0])
        )
        assert res.equity_value.shape == (2, 3)
        assert_allclose(
            res.value_per_share, [[100.0, 90.0, 50.0], [200.0, 190.0, 150.0]]
        )
        with iv.config_context(invalid="nan"):
            masked = equity_bridge(100.0, np.array([10.0, 0.0]))
        assert masked.value_per_share[0] == pytest.approx(10.0)
        assert np.isnan(masked.value_per_share[1])

    def test_structural_error(self):
        with pytest.raises(TypeError, match="operating_asset_value"):
            equity_bridge("a lot")


class TestCash:
    @pytest.mark.book
    def test_consolidated_versus_separate_valuation(self):
        # Illustration 16.1, p. 591 (Russian ed.): $1,200 m of non-cash assets
        # with a beta of 1 earning $120 m a year forever and $200 m of cash
        # earning the 4.5 % risk-free rate; equity risk premium 5.5 %.
        beta = portfolio_beta([1200.0 / 1400.0, 200.0 / 1400.0], [1.0, 0.0])
        assert beta == pytest.approx(0.8571, abs=5e-5)
        cost_of_equity = capm_cost_of_equity(0.045, beta, 0.055)
        assert cost_of_equity == pytest.approx(0.0921, abs=PCT)
        earnings = 120.0 + 0.045 * 200.0
        assert earnings == pytest.approx(129.0)
        # 129 / 0.0921 with the rounded rate is 1,400.65; the book's $1,400 m
        # is the value at the unrounded 9.2143 %.
        consolidated = fcfe_stable(earnings, cost_of_equity, 0.0)
        assert consolidated == pytest.approx(1400.0, abs=0.5)
        operating = fcfe_stable(120.0, capm_cost_of_equity(0.045, 1.0, 0.055), 0.0)
        assert operating == pytest.approx(1200.0)
        assert equity_bridge(operating, cash=200.0).firm_value == pytest.approx(1400.0)
        # The error: the consolidated $129 m discounted at the 10 % cost of
        # equity of the operating assets gives $1,290 m; the $9 m of interest
        # is worth $90 m at 10 % instead of the $200 m of cash.
        assert fcfe_stable(earnings, 0.10, 0.0) == pytest.approx(1290.0)
        assert fcfe_stable(0.045 * 200.0, 0.10, 0.0) == pytest.approx(90.0)

    @pytest.mark.book
    def test_cash_invested_below_the_market_rate(self):
        # Illustration 16.2, p. 592 (Russian ed.): the cash earns 3 % while the
        # risk-free rate is 4.5 %.
        value = cash_value_low_return(200.0, 0.03, 0.045)
        assert value == pytest.approx(133.33, abs=0.005)
        firm = equity_bridge(1200.0, cash=value).firm_value
        assert firm == pytest.approx(1333.0, abs=0.5)
        # Paying the cash out would add 200 - 133.33 = $66.67 m to the value
        # of the firm; the Russian text says the stockholders "would receive
        # only $66.67 m" (a translation error).
        assert 200.0 - value == pytest.approx(66.67, abs=0.005)

    @pytest.mark.book
    def test_mistrust_of_managers(self):
        # Illustration 16.3, p. 593 (Russian ed.): a large cash balance raises
        # the probability of a bad acquisition from 0 to 30 %, on which the
        # firm would overpay $50 m.
        value = cash_value_mistrusted(200.0, 0.30, 50.0)
        assert value == pytest.approx(185.0)
        assert equity_bridge(1200.0, cash=value).firm_value == pytest.approx(1385.0)

    @pytest.mark.book
    def test_trapped_cash(self):
        # Pp. 593-594 (Russian ed.): $20 billion held abroad and a 20 %
        # differential tax on repatriation.
        assert cash_value_trapped(20.0, 0.20) == pytest.approx(16.0)

    @given(
        st.floats(0.0, 1e4, allow_subnormal=False),
        st.floats(0.0, 0.2),
        st.floats(0.001, 0.2),
    )
    def test_cash_earning_less_than_the_market_rate_is_worth_less(
        self, cash, cash_yield, rate
    ):
        assert cash_value_low_return(cash, rate, rate) == pytest.approx(cash)
        value = cash_value_low_return(cash, cash_yield, rate)
        if cash_yield <= rate:
            assert value <= cash * (1.0 + 1e-12)
        else:
            assert value >= cash * (1.0 - 1e-12)

    @given(
        st.floats(0.0, 1e4),
        st.floats(0.0, 1.0),
        st.floats(0.0, 1e4),
        st.floats(0.0, 1.0),
    )
    def test_discounts_never_raise_the_value(self, cash, probability, overpay, tax):
        assert cash_value_mistrusted(cash, probability, overpay) <= cash
        assert cash_value_mistrusted(cash, 0.0, overpay) == cash
        assert 0.0 <= cash_value_trapped(cash, tax) <= cash
        assert cash_value_trapped(cash, 0.0) == cash

    def test_kinds(self):
        cash = pd.Series([200.0, 300.0], index=["a", "b"])
        for out in (
            cash_value_low_return(cash, 0.03, 0.045),
            cash_value_mistrusted(cash, 0.3, 50.0),
            cash_value_trapped(cash, 0.2),
        ):
            assert list(out.index) == ["a", "b"]
        grid = cash_value_low_return(
            np.array([[100.0], [200.0]]), np.array([0.03, 0.045]), 0.045
        )
        assert_allclose(grid, [[200.0 / 3.0, 100.0], [400.0 / 3.0, 200.0]])
        grid = cash_value_mistrusted(
            np.array([[100.0], [200.0]]), np.array([0.0, 0.5]), 50.0
        )
        assert_allclose(grid, [[100.0, 75.0], [200.0, 175.0]])
        grid = cash_value_trapped(np.array([[10.0], [20.0]]), np.array([0.0, 0.5]))
        assert_allclose(grid, [[10.0, 5.0], [20.0, 10.0]])
        assert type(cash_value_trapped(20.0, 0.2)) is float
        with iv.config_context(invalid="nan"):
            out = cash_value_low_return(200.0, 0.03, np.array([0.045, -0.01]))
        assert out[0] == pytest.approx(133.333, abs=5e-4) and np.isnan(out[1])


class TestClosedEndFund:
    @pytest.mark.book
    def test_rising_asia(self):
        # Illustration 16.5, p. 600 (Russian ed.): $4 billion of Asian stocks,
        # an expected market return of 12 % and a fund that keeps lagging the
        # market by 2 %. The book prints the discount as a positive $667 m.
        premium = closed_end_fund_premium(0.10, 0.12, 4000.0)
        assert premium == pytest.approx(-667.0, abs=0.5)
        assert premium / 4000.0 == pytest.approx(-0.1667, abs=PCT)
        # If the fund is liquidated or returns to normal in 10 years the
        # discount is smaller (the book gives no number): an annuity of the
        # excess return.
        ten_years = closed_end_fund_premium(0.10, 0.12, 4000.0, n_years=10)
        assert ten_years == pytest.approx(-452.02, abs=0.005)
        assert abs(ten_years) < abs(premium)

    @given(
        st.floats(-0.1, 0.3),
        st.floats(0.01, 0.3),
        st.floats(1.0, 1e4),
        st.floats(0, 100),
    )
    def test_finite_horizon_is_an_annuity_of_the_excess_return(
        self, fund_return, expected_return, value, n
    ):
        finite = closed_end_fund_premium(fund_return, expected_return, value, n_years=n)
        annuity = annuity_present_value(
            (fund_return - expected_return) * value, expected_return, n
        )
        assert finite == pytest.approx(annuity, rel=1e-9, abs=1e-9)
        perpetuity = closed_end_fund_premium(fund_return, expected_return, value)
        assert abs(finite) <= abs(perpetuity) + 1e-9
        forever = closed_end_fund_premium(
            fund_return, expected_return, value, n_years=np.inf
        )
        assert forever == pytest.approx(perpetuity, rel=1e-12, abs=1e-12)

    def test_kinds(self):
        funds = pd.Series([0.10, 0.14], index=["Rising Asia", "Star"])
        out = closed_end_fund_premium(funds, 0.12, 4000.0)
        assert list(out.index) == ["Rising Asia", "Star"]
        assert out["Star"] == pytest.approx(666.667, abs=5e-4)
        grid = closed_end_fund_premium(
            0.10, 0.12, np.array([[1000.0], [4000.0]]), n_years=np.array([0.0, np.inf])
        )
        assert_allclose(grid, [[0.0, -1000.0 / 6.0], [0.0, -4000.0 / 6.0]])
        assert type(closed_end_fund_premium(0.10, 0.12, 4000.0)) is float


class TestCrossHoldings:
    @pytest.mark.book
    def test_private_holdings_at_a_sector_multiple(self):
        # Box, p. 604 (Russian ed.): holdings in five private biotechnology
        # firms with a book value of $50 m; biotechnology firms trade at ten
        # times book value.
        assert cross_holding_value_from_book(50.0, 10.0) == pytest.approx(500.0)

    @pytest.mark.book
    def test_segovia(self):
        # Illustration 16.6, pp. 604-606 (Russian ed.), $ millions. All three
        # firms are in stable growth, worth EBIT (1 - t)(1 + g)(1 - g / ROC) /
        # (r - g). The introduction gives LatinWorks' operating income as $80 m;
        # the valuation (and its 18 % return on capital) uses $75 m.
        segovia = terminal_value_from_earnings(
            200.0 * 0.6 * 1.05, 0.10, 0.05, 200.0 * 0.6 / 1100.0
        )
        seville = terminal_value_from_earnings(100.0 * 0.6 * 1.05, 0.09, 0.05, 0.15)
        latinworks = terminal_value_from_earnings(75.0 * 0.6 * 1.045, 0.12, 0.045, 0.18)
        assert segovia == pytest.approx(1365.0)
        assert seville == pytest.approx(1050.0)
        assert latinworks == pytest.approx(470.25)
        seville_stake = cross_holding_value(seville - 150.0, 0.51)
        assert seville_stake == pytest.approx(459.0)
        # 0.15 x 370.25 = 55.54; the book prints (and adds) $55 m.
        latinworks_stake = cross_holding_value(latinworks - 100.0, 0.15)
        assert latinworks_stake == pytest.approx(55.54, abs=0.005)
        res = equity_bridge(
            segovia, cross_holdings=seville_stake + latinworks_stake, debt=350.0
        )
        assert res.equity_value == pytest.approx(1529.54, abs=0.005)
        # The book's $1,529 m adds the truncated 55, hence rel=5e-3.
        assert res.equity_value == pytest.approx(1529.0, rel=5e-3)
        # For contrast, the consolidated valuation: all of Seville at Segovia's
        # cost of capital, the minority interest at book value (49 % of 400 -
        # 150) and LatinWorks at 15 % of its book equity. The text gives that
        # book equity as "$250 m (capital invested minus debt)"; capital minus
        # debt is 250 - 100 = 150, and 15 % of it is the $22.5 m the book adds.
        consolidated = terminal_value_from_earnings(
            300.0 * 0.6 * 1.05, 0.10, 0.05, 0.12
        )
        assert consolidated == pytest.approx(2205.0)
        minority = minority_interest_value(400.0 - 150.0, 0.51)
        assert minority == pytest.approx(122.5)
        latinworks_book = cross_holding_value(250.0 - 100.0, 0.15)
        assert latinworks_book == pytest.approx(22.5)
        wrong = equity_bridge(
            consolidated,
            cross_holdings=latinworks_book,
            debt=500.0,
            minority_interests=minority,
        )
        assert wrong.equity_value == pytest.approx(1605.0)

    @pytest.mark.book
    def test_minority_interest_at_book_and_estimated_value(self):
        # Illustration 16.6, p. 606 (Russian ed.): the accounting minority
        # interest in Seville is 49 % of its book equity of $250 m; at the
        # estimated equity value of $900 m it is $441 m.
        assert minority_interest_value(250.0, 0.51) == pytest.approx(122.5)
        assert minority_interest_value(900.0, 0.51) == pytest.approx(441.0)

    @pytest.mark.book
    def test_hyundai_heavy(self):
        # Illustration 16.7, pp. 606-607 (Russian ed.), billions of won: four
        # listed holdings at market value, three private ones at the
        # price-to-book ratio of their sector.
        public = cross_holding_value(
            pd.Series(
                {
                    "Merchant Marine": 4806.0,
                    "Motors": 17540.0,
                    "Elevator": 688.0,
                    "Corp": 602.0,
                }
            ),
            pd.Series(
                {
                    "Merchant Marine": 0.1760,
                    "Motors": 0.0346,
                    "Elevator": 0.0216,
                    "Corp": 0.0036,
                }
            ),
        )
        assert list(public.index) == ["Merchant Marine", "Motors", "Elevator", "Corp"]
        assert_allclose(public, [845.86, 606.88, 14.86, 2.17], atol=0.005)
        private = cross_holding_value_from_book(
            pd.Series({"Oil Bank": 329.80, "Samho": 1068.50, "Finance": 88.20}),
            pd.Series({"Oil Bank": 1.10, "Samho": 1.80, "Finance": 1.10}),
        )
        assert list(private.index) == ["Oil Bank", "Samho", "Finance"]
        assert_allclose(private, [362.78, 1923.30, 97.02], atol=0.005)
        assert public.sum() + private.sum() == pytest.approx(3852.87, abs=0.005)
        book_value = 380.0 + 355.0 + 9.20 + 2.00 + 329.80 + 1068.50 + 88.20
        assert book_value == pytest.approx(2232.70)

    @given(st.floats(-1e5, 1e5), st.floats(0.0, 1.0))
    def test_parent_and_minority_shares_add_up(self, value, ownership):
        parent = cross_holding_value(value, ownership)
        minority = minority_interest_value(value, ownership)
        assert parent + minority == pytest.approx(value, abs=1e-9)

    def test_kinds(self):
        values = pd.Series([900.0, 370.25], index=["Seville", "LatinWorks"])
        for out in (
            cross_holding_value(values, 0.51),
            minority_interest_value(values, 0.51),
            cross_holding_value_from_book(values, 1.2),
        ):
            assert list(out.index) == ["Seville", "LatinWorks"]
        grid = cross_holding_value(
            np.array([[100.0], [200.0]]), np.array([0.1, 0.5, 1.0])
        )
        assert_allclose(grid, [[10.0, 50.0, 100.0], [20.0, 100.0, 200.0]])
        grid = minority_interest_value(
            np.array([[100.0], [200.0]]), np.array([0.1, 1.0])
        )
        assert_allclose(grid, [[90.0, 0.0], [180.0, 0.0]])
        grid = cross_holding_value_from_book(
            np.array([[10.0], [20.0]]), np.array([1.0, 2.0])
        )
        assert_allclose(grid, [[10.0, 20.0], [20.0, 40.0]])
        assert type(cross_holding_value(900.0, 0.51)) is float


class TestOtherAssetsAndClaims:
    @pytest.mark.book
    def test_pension_surplus(self):
        # Pp. 609-610 (Russian ed.): $1 billion of overfunding and a 50 % tax
        # on withdrawals add $500 m to the value of the operating assets.
        assert pension_surplus_value(1000.0, 0.50) == pytest.approx(500.0)

    @pytest.mark.book
    def test_lawsuit(self):
        # P. 611 (Russian ed.): a 10 % chance of losing $1 billion of damages
        # reduces the value of the firm by $100 m.
        assert expected_liability(0.10, 1000.0) == pytest.approx(100.0)

    def test_payment_years_away_is_discounted(self):
        out = expected_liability(0.10, 1000.0, discount_rate=0.08, n_years=3.0)
        assert out == pytest.approx(100.0 / 1.08**3)

    @given(
        st.floats(0.0, 1.0), st.floats(0.0, 1e4), st.floats(-0.5, 0.5), st.floats(0, 30)
    )
    def test_expected_liability_is_a_present_value(self, probability, damages, r, n):
        assert expected_liability(probability, damages) == pytest.approx(
            probability * damages
        )
        out = expected_liability(probability, damages, discount_rate=r, n_years=n)
        assert out == pytest.approx(
            present_value(probability * damages, r, n), rel=1e-12, abs=1e-12
        )

    def test_kinds(self):
        surplus = pd.Series([1000.0, 500.0], index=["A", "B"])
        assert list(pension_surplus_value(surplus, 0.5).index) == ["A", "B"]
        claims = pd.Series([0.1, 0.5], index=["suit 1", "suit 2"])
        out = expected_liability(claims, 1000.0, discount_rate=0.05, n_years=2.0)
        assert list(out.index) == ["suit 1", "suit 2"]
        grid = pension_surplus_value(np.array([[100.0], [200.0]]), np.array([0.0, 0.5]))
        assert_allclose(grid, [[100.0, 50.0], [200.0, 100.0]])
        grid = expected_liability(
            np.array([[0.1], [0.2]]),
            1000.0,
            discount_rate=0.1,
            n_years=np.array([0, 1]),
        )
        assert_allclose(grid, [[100.0, 100.0 / 1.1], [200.0, 200.0 / 1.1]])
        assert type(expected_liability(0.1, 1000.0)) is float


class TestFullyDilutedAndTreasuryStock:
    @pytest.mark.book
    def test_cisco_fully_diluted(self):
        # Illustration 16.8, p. 616 (Russian ed.): 113,331 / (5,528 + 732).
        out = value_per_share_fully_diluted(113331.0, 5528.0, 732.0)
        assert out == pytest.approx(18.10, abs=0.005)

    @pytest.mark.book
    def test_cisco_treasury_stock(self):
        # Illustration 16.8, p. 616 (Russian ed.): the 208 million options "in
        # the money" at an average strike of $15.07, proceeds of $3,135 m.
        out = value_per_share_treasury_stock(113331.0, 5528.0, 208.0, 15.07)
        assert out == pytest.approx(20.30, abs=0.005)
        # 208 = 71 + 137, the first two strike buckets of the table, whose
        # average strikes of 10.62 and 17.38 give the proceeds: 71 x 10.62 +
        # 137 x 17.38 = 3,135. The second bucket's average strike is above the
        # $16.26 price, so the book's "in the money" count includes a bucket
        # that is out of the money on average.
        proceeds = 71.0 * 10.62 + 137.0 * 17.38
        assert proceeds == pytest.approx(3135.0, abs=0.5)
        assert proceeds / 208.0 == pytest.approx(15.07, abs=0.005)
        assert 17.38 > 16.26

    @given(
        st.floats(0.0, 1e6), st.floats(1.0, 1e4), st.floats(0.0, 1e4), st.floats(0, 100)
    )
    def test_treasury_stock_adds_the_exercise_proceeds(self, equity, n, m, strike):
        diluted = value_per_share_fully_diluted(equity, n, m)
        treasury = value_per_share_treasury_stock(equity, n, m, strike)
        assert treasury - diluted == pytest.approx(
            m * strike / (n + m), rel=1e-9, abs=1e-9
        )
        assert treasury - diluted >= -1e-9
        assert diluted <= equity / n * (1.0 + 1e-12)

    def test_kinds(self):
        equity = pd.Series([113331.0, 100000.0], index=["DCF", "market"])
        assert list(value_per_share_fully_diluted(equity, 5528.0, 732.0).index) == [
            "DCF",
            "market",
        ]
        out = value_per_share_treasury_stock(equity, 5528.0, 208.0, 15.07)
        assert list(out.index) == ["DCF", "market"]
        grid = value_per_share_fully_diluted(
            np.array([[1000.0], [2000.0]]), 10.0, np.array([0.0, 10.0])
        )
        assert_allclose(grid, [[100.0, 50.0], [200.0, 100.0]])
        grid = value_per_share_treasury_stock(
            1000.0, 10.0, np.array([[0.0], [10.0]]), np.array([0.0, 20.0])
        )
        assert_allclose(grid, [[100.0, 100.0], [50.0, 60.0]])
        assert type(value_per_share_fully_diluted(100.0, 10.0, 0.0)) is float


class TestEmployeeOptions:
    @pytest.mark.book
    def test_cisco(self):
        # Illustration 16.9, p. 620 (Russian ed.): $2.96 an option, $2,165 m
        # for the 732 million options, valued at the $16.26 price.
        one = dilution_adjusted_call(
            16.26, *CISCO_OPTION, n_shares=5528.0, n_options=732.0
        )
        assert one == pytest.approx(2.96, abs=0.005)
        total = employee_options_value(
            16.26, *CISCO_OPTION, n_shares=5528.0, n_options=732.0
        )
        assert total == pytest.approx(732.0 * one)
        # 732 x 2.9567 = 2,164.3; the book's $2,165 m implies an option value
        # a little above ours (its risk-free rate is not printed): rel=5e-3.
        assert total == pytest.approx(2165.0, rel=5e-3)

    @settings(max_examples=50, deadline=None)
    @given(st.floats(5.0, 40.0), st.floats(5.0, 40.0), st.floats(0.0, 1.0))
    def test_tax_and_dilution(self, price, strike, tax):
        # After-tax value = value x (1 - t) (p. 619); dilution lowers the
        # value below that of an ordinary call.
        common = {"n_shares": 5528.0, "n_options": 732.0}
        pretax = employee_options_value(price, strike, 3.94, 0.4, 0.035, **common)
        taxed = employee_options_value(
            price, strike, 3.94, 0.4, 0.035, **common, tax_rate=tax
        )
        assert taxed == pytest.approx(pretax * (1.0 - tax), rel=1e-12, abs=1e-12)
        call = black_scholes_call(price, strike, 3.94, 0.4, 0.035)
        assert pretax <= 732.0 * call + 1e-6

    def test_kinds(self):
        prices = pd.Series([16.26, 19.87], index=["price", "value"])
        out = employee_options_value(
            prices, *CISCO_OPTION, n_shares=5528.0, n_options=732.0
        )
        assert list(out.index) == ["price", "value"]
        grid = employee_options_value(
            np.array([[16.26], [19.87]]),
            np.array([15.0, 21.39, 30.0]),
            3.94,
            0.40,
            0.035,
            n_shares=5528.0,
            n_options=732.0,
        )
        assert grid.shape == (2, 3)
        assert np.all(np.diff(grid, axis=1) < 0.0)
        assert np.all(np.diff(grid, axis=0) > 0.0)
        assert (
            type(
                employee_options_value(
                    16.26, *CISCO_OPTION, n_shares=5528.0, n_options=732.0
                )
            )
            is float
        )

    def test_option_domain_checks_pass_through(self):
        with pytest.raises(ValueError, match="volatility"):
            employee_options_value(
                16.26, 21.39, 3.94, -0.4, 0.035, n_shares=5528.0, n_options=732.0
            )


class TestValuePerShareOptionValue:
    @pytest.mark.book
    def test_cisco(self):
        # Illustration 16.9, p. 620 (Russian ed.), options valued at the price.
        res = value_per_share_option_value(*CISCO, price=16.26)
        assert isinstance(res, ValuePerShareResult) and isinstance(res, Result)
        assert res.underlying == pytest.approx(16.26)
        assert res.n_iterations == 1
        assert res.option_value == pytest.approx(2.96, abs=0.005)
        # $2,164.3 m against the printed $2,165 m (see TestEmployeeOptions).
        assert res.options_value == pytest.approx(2165.0, rel=5e-3)
        # (113,331 - 2,164.3) / 5,528 = 20.1098; the book prints 20.10 (it
        # truncates 111,166 / 5,528 = 20.1096), hence rel=5e-3.
        assert res.value_per_share == pytest.approx(20.11, abs=0.005)
        assert res.value_per_share == pytest.approx(20.10, rel=5e-3)
        # Here it lies between the fully diluted (18.10) and the treasury stock
        # (20.30) values, as the book says.
        assert 18.10 < res.value_per_share < 20.30
        assert type(res.value_per_share) is float

    @pytest.mark.book
    def test_cisco_iteration(self):
        # Footnote, p. 618, and illustration 16.9, p. 620 (Russian ed.): value
        # the options at the estimated value per share and iterate. The fixed
        # point is $19.87 a share with the options worth $3,487.5 m. The book
        # says iterating raises the "after-tax" value of the options to
        # $2,637 m and lowers the value per share to $20.00; that cannot be
        # reproduced: without taxes the options are worth $3,487.5 m (the
        # printed figure implies an undisclosed tax rate), and (113,331 -
        # 2,637) / 5,528 is 20.02, not 20.00.
        res = value_per_share_option_value(*CISCO, price=16.26, iterate=True)
        assert res.value_per_share == pytest.approx(19.87, abs=0.005)
        assert res.options_value == pytest.approx(3487.5, abs=0.5)
        assert res.n_iterations > 1
        # The fixed point: options valued at the value per share leave exactly
        # that value per share.
        again = employee_options_value(
            res.value_per_share, *CISCO_OPTION, n_shares=5528.0, n_options=732.0
        )
        assert again == pytest.approx(res.options_value, rel=1e-8)
        assert res.value_per_share == pytest.approx(
            (113331.0 - again) / 5528.0, rel=1e-10
        )
        assert res.underlying == pytest.approx(res.value_per_share, rel=1e-9)
        # Starting from the treasury stock value, as the book recommends,
        # reaches the same point.
        start = value_per_share_option_value(*CISCO, iterate=True)
        assert start.value_per_share == pytest.approx(res.value_per_share, rel=1e-9)
        # The book's own iterated figures do not agree with each other.
        printed = equity_bridge(113331.0, 5528.0, options_value=2637.0)
        assert printed.value_per_share == pytest.approx(20.02, abs=0.005)

    def test_treasury_stock_value_is_the_default_price(self):
        res = value_per_share_option_value(*CISCO)
        assert res.underlying == pytest.approx(
            value_per_share_treasury_stock(113331.0, 5528.0, 732.0, 21.39)
        )
        options = employee_options_value(
            res.underlying, *CISCO_OPTION, n_shares=5528.0, n_options=732.0
        )
        assert res.options_value == pytest.approx(options)
        assert res.value_per_share == pytest.approx((113331.0 - options) / 5528.0)

    def test_tax_benefit(self):
        pretax = value_per_share_option_value(*CISCO, price=16.26)
        taxed = value_per_share_option_value(*CISCO, price=16.26, tax_rate=0.35)
        assert taxed.option_value == pytest.approx(pretax.option_value)
        assert taxed.options_value == pytest.approx(pretax.options_value * 0.65)
        assert taxed.value_per_share > pretax.value_per_share

    def test_no_options(self):
        res = value_per_share_option_value(1000.0, 10.0, 0.0, 50.0, 2.0, 0.3, 0.04)
        assert res.value_per_share == pytest.approx(100.0)
        assert res.options_value == 0.0

    @settings(max_examples=25, deadline=None)
    @given(
        st.floats(1e3, 1e5),
        st.floats(100.0, 1e4),
        st.floats(0.0, 0.3),
        st.floats(0.5, 1.5),
        st.floats(0.5, 10.0),
        st.floats(0.1, 0.6),
        st.floats(0.0, 0.4),
    )
    def test_iteration_reaches_a_fixed_point(
        self, equity, n, ratio, moneyness, maturity, volatility, tax
    ):
        m, strike = ratio * n, moneyness * equity / n
        res = value_per_share_option_value(
            equity, n, m, strike, maturity, volatility, 0.04, tax_rate=tax, iterate=True
        )
        options = employee_options_value(
            res.value_per_share,
            strike,
            maturity,
            volatility,
            0.04,
            n_shares=n,
            n_options=m,
            tax_rate=tax,
        )
        assert res.value_per_share == pytest.approx((equity - options) / n, rel=1e-8)

    def test_no_convergence(self):
        with pytest.raises(ConvergenceError):
            value_per_share_option_value(
                *CISCO, price=16.26, iterate=True, max_iterations=2
            )

    def test_invalid_inputs_give_an_empty_result(self):
        with iv.config_context(invalid="nan"):
            res = value_per_share_option_value(*CISCO, tax_rate=2.0)
        assert np.isnan(res.value_per_share) and np.isnan(res.options_value)
        assert np.isnan(res.option_value) and np.isnan(res.underlying)
        assert res.n_iterations == 0

    def test_structural_errors(self):
        with pytest.raises(TypeError, match="scalar"):
            value_per_share_option_value(np.array([113331.0, 1e5]), *CISCO[1:])
        with pytest.raises(TypeError, match="scalar"):
            value_per_share_option_value(CISCO[0], pd.Series([5528.0]), *CISCO[2:])
        with pytest.raises(TypeError, match="iterate"):
            value_per_share_option_value(*CISCO, iterate="yes")
        with pytest.raises(ValueError, match="tol"):
            value_per_share_option_value(*CISCO, tol=0.0)
        with pytest.raises(ValueError, match="max_iterations"):
            value_per_share_option_value(*CISCO, max_iterations=0)
        with pytest.raises(TypeError, match="max_iterations"):
            value_per_share_option_value(*CISCO, max_iterations=2.5)


class TestVotingShares:
    @pytest.mark.book
    def test_fixed_premium(self):
        # P. 622 (Russian ed.): $500 m of equity, 25 m voting and 25 m
        # non-voting shares, voting shares worth 10 % more: 500 / 52.5.
        res = voting_share_values(500.0, 25.0, 25.0, voting_premium=0.10)
        assert isinstance(res, VotingSharesResult) and isinstance(res, Result)
        assert res.nonvoting_value == pytest.approx(9.52, abs=0.005)
        # 9.5238 x 1.10 = 10.476; the text's "9.52 x 1.10 = 10.48" multiplies
        # the unrounded value.
        assert res.voting_value == pytest.approx(10.48, abs=0.005)
        assert res.control_premium == pytest.approx(
            res.voting_value - res.nonvoting_value
        )

    @pytest.mark.book
    def test_adris_grupa(self):
        # Illustration 16.10, p. 624 (Russian ed.), HRK millions: status quo
        # value 5,484, optimal value 5,726, a 30 % probability of a change in
        # management. The text prints "9616 млн" voting and "6748 млн"
        # non-voting shares, but its own arithmetic (5,484 / (9,616 + 6,748) =
        # 335.13 HRK a share and the premium's denominator 9.616) shows they
        # are 9.616 m and 6.748 m.
        res = voting_share_values(
            5484.0, 9.616, 6.748, optimal_value=5726.0, probability_of_change=0.30
        )
        assert res.nonvoting_value == pytest.approx(335.13, abs=0.005)
        assert res.control_premium == pytest.approx(7.55, abs=0.005)
        assert res.voting_value == pytest.approx(342.68, abs=0.005)

    @given(
        st.floats(1.0, 1e5),
        st.floats(0.1, 1e3),
        st.floats(0.0, 1e3),
        st.floats(-0.5, 1),
    )
    def test_premium_split_preserves_the_value_of_equity(self, equity, nv, nn, premium):
        res = voting_share_values(equity, nv, nn, voting_premium=premium)
        total = nv * res.voting_value + nn * res.nonvoting_value
        assert total == pytest.approx(equity, rel=1e-12)
        assert res.voting_value == pytest.approx(
            res.nonvoting_value * (1.0 + premium), rel=1e-12
        )

    @given(
        st.floats(1.0, 1e5),
        st.floats(0.0, 1e4),
        st.floats(0.1, 1e3),
        st.floats(0.0, 1e3),
        st.floats(0.0, 1.0),
    )
    def test_control_adds_its_expected_value(self, equity, gain, nv, nn, probability):
        res = voting_share_values(
            equity,
            nv,
            nn,
            optimal_value=equity + gain,
            probability_of_change=probability,
        )
        total = nv * res.voting_value + nn * res.nonvoting_value
        assert total == pytest.approx(equity + probability * gain, rel=1e-9, abs=1e-6)
        assert res.control_premium >= 0.0

    def test_exactly_one_method(self):
        with pytest.raises(ValueError, match="voting_premium"):
            voting_share_values(500.0, 25.0, 25.0)
        with pytest.raises(ValueError, match="voting_premium"):
            voting_share_values(
                500.0,
                25.0,
                25.0,
                voting_premium=0.1,
                optimal_value=600.0,
                probability_of_change=0.3,
            )
        with pytest.raises(ValueError, match="together"):
            voting_share_values(500.0, 25.0, 25.0, optimal_value=600.0)
        with pytest.raises(ValueError, match="together"):
            voting_share_values(500.0, 25.0, 25.0, probability_of_change=0.3)

    def test_kinds(self):
        equity = pd.Series([500.0, 600.0], index=["status quo", "upside"])
        res = voting_share_values(equity, 25.0, 25.0, voting_premium=0.10)
        assert list(res.voting_value.index) == ["status quo", "upside"]
        control = voting_share_values(
            5484.0,
            9.616,
            6.748,
            optimal_value=pd.Series([5726.0, 6000.0], index=["a", "b"]),
            probability_of_change=0.3,
        )
        assert list(control.control_premium.index) == ["a", "b"]
        grid = voting_share_values(
            500.0, 25.0, 25.0, voting_premium=np.array([[0.0], [0.1]])
        )
        assert grid.voting_value.shape == (2, 1)
        grid = voting_share_values(
            5484.0,
            9.616,
            6.748,
            optimal_value=np.array([[5484.0], [5726.0]]),
            probability_of_change=np.array([0.0, 0.3, 1.0]),
        )
        assert grid.control_premium.shape == (2, 3)
        assert_allclose(grid.control_premium[0], 0.0)
        scalar = voting_share_values(500.0, 25.0, 25.0, voting_premium=0.10)
        assert type(scalar.voting_value) is float


class TestReviewRegressions:
    """Defects found by an independent review of the area (R6)."""

    def test_option_value_missing_tax_rate_propagates(self):
        # nan is a missing input; the check `not 0 <= tax <= 1` flagged it.
        res = value_per_share_option_value(*CISCO, price=16.26, tax_rate=np.nan)
        assert np.isnan(res.value_per_share)
        assert np.isnan(res.options_value)

    def test_closed_end_fund_near_zero_return(self):
        # The annuity factor tends to n as the rate tends to zero; 1 - (1 +
        # k)**-n lost every digit (0.0 instead of 4000 for k = 1e-300).
        out = closed_end_fund_premium(0.10, 1e-300, 4000.0, n_years=10)
        assert out == pytest.approx(0.10 * 4000.0 * 10)
        k = 1e-9
        expected = (0.10 - k) * 4000.0 * annuity_present_value(1.0, k, 10)
        assert closed_end_fund_premium(0.10, k, 4000.0, n_years=10) == pytest.approx(
            expected, rel=1e-12
        )
        series = closed_end_fund_premium(
            0.10, pd.Series([0.12, 1e-12], index=["x", "y"]), 4000.0, n_years=10
        )
        assert list(series.index) == ["x", "y"]
        assert series["y"] == pytest.approx(4000.0 * 0.10 * 10, rel=1e-9)

    def test_value_of_control_missing_inputs_keep_nonvoting_value(self):
        # The non-voting value does not depend on the probability or the
        # optimal value; a missing one blanked it.
        res = voting_share_values(
            [5484.0, 5484.0],
            9.616,
            6.748,
            optimal_value=5726.0,
            probability_of_change=[0.3, np.nan],
        )
        assert_allclose(res.nonvoting_value, 5484.0 / (9.616 + 6.748))
        assert np.isnan(res.voting_value[1])
        assert np.isnan(res.control_premium[1])
        series = voting_share_values(
            5484.0,
            9.616,
            6.748,
            optimal_value=pd.Series([5726.0, np.nan], index=["a", "b"]),
            probability_of_change=0.3,
        )
        assert list(series.nonvoting_value.index) == ["a", "b"]
        assert series.nonvoting_value["b"] == pytest.approx(5484.0 / (9.616 + 6.748))
        assert np.isnan(series.voting_value["b"])

    @pytest.mark.parametrize(
        "call",
        [
            lambda: value_per_share_fully_diluted(113331.0, -100.0, 732.0),
            lambda: value_per_share_fully_diluted(113331.0, 0.0, 732.0),
            lambda: value_per_share_treasury_stock(113331.0, -100.0, 208.0, 15.07),
            lambda: value_per_share_treasury_stock(113331.0, 0.0, 208.0, 15.07),
        ],
    )
    def test_share_count_must_be_positive(self, call):
        # A negative or zero share count was accepted while shares + options
        # stayed positive (-100 shares gave $179.32 a share).
        _check_policies(call, "shares_outstanding")

    def test_value_of_control_total(self):
        # With the value of control the shares add up to the expected value
        # of equity, status quo plus the expected value of the change.
        res = voting_share_values(
            5484.0, 9.616, 6.748, optimal_value=5726.0, probability_of_change=0.30
        )
        total = res.voting_value * 9.616 + res.nonvoting_value * 6.748
        assert total == pytest.approx(5484.0 + 0.30 * (5726.0 - 5484.0))
        assert "add up to the expected value" in voting_share_values.__doc__
