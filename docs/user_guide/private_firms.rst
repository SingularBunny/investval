.. _ug-private-firms:

=====================
Valuing private firms
=====================

A private firm is worth the present value of the cash flows it will
generate, exactly like a public firm. What changes is how each input is
estimated. Chapter 24 of the book lists four differences: private firms
follow looser accounting standards, publish less information, have no
traded shares (so no stock prices to estimate risk from, and no quick way to
sell a stake), and are usually run by an owner who has most of his wealth in
the firm and mixes his salary with dividends and his personal expenses with
the firm's. A fifth difference runs through the whole chapter: the value
depends on *who buys*. A private firm is worth more to the stock market in an
initial public offering (IPO) or to a public acquirer than to an
undiversified individual.

The book follows two firms, and so does this page: Chez Pierre, a luxury
restaurant in New York valued for a sale to an individual, and InfoSoft, a
software firm valued for an IPO. Amounts are in thousands of dollars. The
functions live in :mod:`investval.private_firms`; the steps that private
firms share with public ones use :mod:`investval.cost_of_capital`,
:mod:`investval.accounting` and :mod:`investval.growth`.

Discount rates
==============

Betas without stock prices
--------------------------

A beta (the sensitivity of a stock to the market, 1 for the average stock)
is normally the slope of a regression of the stock's returns on market
returns. A private firm has no returns, and the book offers three
substitutes.

An **accounting beta** regresses changes in the firm's earnings on changes
in the earnings of the market. It is the same regression as a market beta, so
:class:`~investval.cost_of_capital.RegressionBeta` estimates it. InfoSoft's
net income against the S&P 500's earnings, 1993-2010 (book illustration
24.1; annual changes in percent):

.. code-block:: python

   >>> import numpy as np
   >>> import pandas as pd
   >>> from investval.cost_of_capital import RegressionBeta
   >>> sp500 = [28.89, 18.03, 18.74, 7.77, 8.52, 0.41, 16.74, 8.61, -30.79,
   ...          18.51, 18.79, 23.75, 12.96, 14.75, -5.91, -20.78, -7.02, 37.60]
   >>> infosoft = [80.00, 77.78, 56.25, 8.00, 18.52, 3.13, 21.21, 10.00, -31.82,
   ...             86.67, 50.00, 42.86, 25.00, 20.00, -11.11, -25.00, -8.33, 63.64]
   >>> est = RegressionBeta().fit(np.array(sp500) / 100, np.array(infosoft) / 100)
   >>> round(est.beta_, 2), round(est.alpha_, 2), round(est.beta_stderr_, 2)
   (1.84, 0.1, 0.27)

Net income gives the beta of the equity; operating income would give an
unlevered beta (the beta of the business without debt). The book warns that
private firms measure earnings once a year, so the regression has few
observations, and that accounting earnings are smoothed.

A **fundamental beta** predicts the beta from characteristics of the firm,
with the book's regression on 2,239 US firms in January 2011
(:func:`~investval.private_firms.fundamental_beta`). InfoSoft has a return
on equity of 18 %, fixed assets of 40 % of total assets, no debt, 50 %
expected growth in net income and a 20 % effective tax rate (illustration
24.2):

.. code-block:: python

   >>> from investval.private_firms import fundamental_beta
   >>> round(fundamental_beta(0.18, 0.40, 0.0, 0.50, 0.20), 2)
   1.3

The regression explains only 9.3 % of the differences in betas: InfoSoft's
estimate has a standard error of 0.21, a range of 1.09 to 1.51.

A **bottom-up beta** averages the unlevered betas of public firms in the same
business and levers the average at the private firm's debt-to-equity ratio,
exactly as for a public firm (see :ref:`ug-cost-of-capital`). Market values
of debt and equity do not exist, so the book uses the industry average or the
firm's target. Public restaurants have an unlevered beta of 1.21 and a
debt-to-equity ratio of 22.08 % (illustration 24.3):

.. code-block:: python

   >>> from investval.cost_of_capital import lever_beta
   >>> round(lever_beta(1.21, 0.2208, 0.40), 2)
   1.37

InfoSoft takes the 1.60 of small software firms and has no debt, so its
levered beta is 1.60.

The owner is not diversified: total beta
----------------------------------------

A beta measures only the risk a firm adds to a diversified portfolio. The
owner of Chez Pierre has everything in the restaurant and bears all its risk.
Because a market beta is :math:`\rho_{jm} \sigma_j / \sigma_m` (correlation
with the market times relative volatility), dividing it by the correlation
gives the relative volatility :math:`\sigma_j / \sigma_m`, the *total beta*
(:func:`~investval.private_firms.total_beta`). Public restaurants have a
correlation of 48.41 % with the market (illustration 24.4):

.. code-block:: python

   >>> from investval.private_firms import total_beta
   >>> total = total_beta(1.21, 0.4841)
   >>> round(total, 2), round(lever_beta(total, 0.2208, 0.40), 2)
   (2.5, 2.83)

Which correlation to use depends on the buyer. An individual who will hold
only Chez Pierre uses the restaurant's own correlation; a buyer with a
diversified portfolio moves the correlation towards 1, and the stock market
in an IPO uses the market beta itself. Venture capitalists sit in between:
the book replaces the firm's correlation by the correlation of their
portfolio with the market (see `Venture capital and private equity`_).

Cost of debt and the debt ratio
-------------------------------

Private firms rarely have bonds or ratings. If the firm borrowed recently,
its rate is its cost of debt; for an IPO, the book assumes the firm will
borrow like its peers. Otherwise a *synthetic rating* from the interest
coverage ratio gives the default spread over the risk-free rate, using the
table for smaller firms (book table 24.1, which has the bands of table 8.1,
``table="small"``). Chez Pierre's operating income of $400,000 covers its
lease payments of $120,000 3.33 times (illustration 24.5):

.. code-block:: python

   >>> from investval.cost_of_capital import (
   ...     after_tax_cost_of_debt, interest_coverage_ratio, pretax_cost_of_debt,
   ...     synthetic_rating,
   ... )
   >>> coverage = interest_coverage_ratio(400.0, 120.0)
   >>> round(coverage, 2), synthetic_rating(coverage, table="small")
   (3.33, 'BB')
   >>> kd = pretax_cost_of_debt(0.035, 0.04)
   >>> round(kd, 4), round(after_tax_cost_of_debt(kd, 0.40), 4)
   (0.075, 0.045)

The book takes a 4 % spread for BB (table 8.1 gives 3.35 %), and adds that
banks may charge a private firm an extra spread when it is sold to an
individual. Whatever debt ratio levers the beta must also weight the cost of
capital: the industry debt-to-equity ratio goes with the industry
debt-to-capital ratio, a target with a target.

The cost of capital
-------------------

:func:`~investval.private_firms.private_firm_cost_of_capital` chains these
steps. Its ``correlation`` encodes the buyer: Chez Pierre sold to an
individual against the same restaurant sold to a public firm (illustration
24.6):

.. code-block:: python

   >>> from investval.private_firms import private_firm_cost_of_capital
   >>> buyers = pd.Series({"individual": 0.4841, "public buyer": 1.0})
   >>> res = private_firm_cost_of_capital(
   ...     1.21, 0.2208, 0.40, 0.035, 0.05, 0.075, correlation=buyers
   ... )
   >>> pd.DataFrame({
   ...     "beta": res.levered_beta,
   ...     "cost_of_equity": res.cost_of_equity,
   ...     "cost_of_capital": res.cost_of_capital,
   ... }).round(4)
                   beta  cost_of_equity  cost_of_capital
   individual    2.8306          0.1765           0.1527
   public buyer  1.3703          0.1035           0.0929

The individual's cost of capital, 15.27 %, is more than five points higher:
the same cash flows are worth much less to him. InfoSoft, valued for an IPO
with its market beta and no debt, has a cost of equity and of capital of
11.50 %:

.. code-block:: python

   >>> round(private_firm_cost_of_capital(1.60, 0.0, 0.40, 0.035, 0.05, 0.05).cost_of_capital, 4)
   0.115

Instead of an industry or target ratio, the book suggests estimating the
debt ratio from the firm's own estimated values, by successive approximation:
value the firm, recompute the debt ratio, revalue, until the two agree
(:func:`~investval.private_firms.consistent_cost_of_capital`). It shows how
far the industry average can be from the firm. Chez Pierre's lease debt,
$928,000 (see below), is three times the equity the book arrives at, not 22 %
of it; at the debt ratio consistent with its own values the restaurant's cost
of capital is 13.3 %:

.. code-block:: python

   >>> from investval.private_firms import (
   ...     adjust_private_firm_earnings, consistent_cost_of_capital,
   ...     private_firm_finite_life,
   ... )
   >>> chez = adjust_private_firm_earnings(
   ...     400.0, 0.40, owner_salary=150.0,
   ...     lease_commitments=[120.0] * 12, cost_of_debt=0.075,
   ... )
   >>> def firm_value(rate):
   ...     return private_firm_finite_life(
   ...         chez.adjusted_ebit, 0.40, 0.02, 12, rate, liquidation_value=500.0
   ...     ).value
   >>> fixed_point = consistent_cost_of_capital(
   ...     firm_value, chez.lease_debt, 1.21, 0.40, 0.035, 0.05, 0.075,
   ...     debt_to_equity=0.2208, correlation=0.4841,
   ... )
   >>> round(fixed_point.debt_to_capital, 3), round(fixed_point.cost_of_capital, 4)
   (0.685, 0.1326)

If you are uneasy with total betas, the book's box lists alternatives: add
to the CAPM cost of equity a premium earned by venture capital, or a
small-cap premium plus an illiquidity premium
(:func:`investval.risk.composite_cost_of_equity` adds one premium; pass their
sum), or back out the internal rate of return of prices paid in private
transactions (:func:`investval.tvm.irr`).

Cash flows
==========

The owner's salary, personal expenses and taxes
-----------------------------------------------

The owner of Chez Pierre is its chef and pays himself nothing: replacing him
would cost $150,000 a year, an operating expense the accounts leave out.
Personal expenses run through the business (a home office, cars, relatives in
jobs that do not exist) should be added back. And the restaurant leases its
premises for $120,000 a year for twelve more years, a debt in substance.
:func:`~investval.private_firms.adjust_private_firm_earnings` makes these
adjustments (illustration 24.7):

.. code-block:: python

   >>> round(chez.lease_debt, 2), round(chez.imputed_interest, 2), round(chez.imputed_depreciation, 2)
   (928.23, 69.62, 50.38)
   >>> round(chez.reported_ebit, 2), round(chez.adjusted_ebit, 2)
   (400.0, 319.62)
   >>> round(chez.taxable_income, 2), round(chez.net_income, 2), round(chez.reported_net_income, 2)
   (250.0, 150.0, 240.0)

The lease debt is the present value of the commitments at the 7.5 % pre-tax
cost of debt; the lease payment splits into imputed interest and imputed
depreciation of the leased premises, so operating income rises by the
interest and the salary takes $150,000 off. Capitalising the lease does not
change taxable income. The book prints a taxable income of 300.38 and a net
income of 180.23: it forgot to deduct the imputed depreciation.

The tax rate depends on the buyer: the corporate rate for a public buyer or
an IPO, an individual's rate (possibly the top bracket) for a private buyer.
When cash flows are measured after the owner's personal taxes, the discount
rate must be after personal taxes too. With a cost of equity of about 8 % and
a 15 % tax on dividends and capital gains (box in the chapter):

.. code-block:: python

   >>> from investval.private_firms import after_personal_tax_cost_of_equity
   >>> round(after_personal_tax_cost_of_equity(0.08, 0.15), 4)
   0.068

Growth and closure
------------------

Without analysts' forecasts and with short, unreliable histories, the book
estimates growth from fundamentals: reinvestment rate times return on capital
(see :ref:`ug-growth`). InfoSoft earned 20 % on its capital and reinvested
90 % of its after-tax operating income (illustration 24.8):

.. code-block:: python

   >>> from investval.accounting import invested_capital, return_on_capital
   >>> from investval.growth import fundamental_growth_ebit, reinvestment_rate
   >>> roc = return_on_capital(1500.0, 0.40, invested_capital(0.0, 5000.0, 500.0))
   >>> rr = reinvestment_rate(960.0, 200.0, 50.0, 1500.0, 0.40)
   >>> round(roc, 4), round(rr, 4), round(fundamental_growth_ebit(rr, roc), 4)
   (0.2, 0.9, 0.18)

A private firm may also not live forever: an owner without a successor
retires, a lease runs out. The book then closes the valuation with the
liquidation value instead of a stable-growth terminal value. Chez Pierre
grows with inflation, 2 % a year, until its lease ends in twelve years and
then sells its assets for their book value, $500,000.

Key people
----------

A firm that depends on its owner or a few key people loses value when they
leave. Value it as it is, value it again without them, and the difference
is the *key person discount*
(:func:`~investval.private_firms.key_person_discount`). A restaurant with $1
million of cash flow growing 2 % at a 12 % cost of capital, which would lose
20 % of its cash flow with its famous chef:

.. code-block:: python

   >>> from investval.private_firms import key_person_discount
   >>> from investval.tvm import growing_perpetuity_present_value
   >>> as_is = growing_perpetuity_present_value(1.0 * 1.02, 0.12, 0.02)
   >>> without = growing_perpetuity_present_value(0.8 * 1.02, 0.12, 0.02)
   >>> round(as_is, 2), round(without, 2), round(key_person_discount(as_is, without), 4)
   (10.2, 8.16, 0.2)

No formula predicts the loss of cash flow; the discount grows if the chef
can open a competing restaurant and shrinks with a non-compete agreement or
a transition period.

Illiquidity discounts
=====================

A stake in a private firm cannot be sold quickly or cheaply, so buyers pay
less for it. The discount should be smaller for firms with liquid assets,
stable earnings, a real chance of going public and a large size, and for
buyers who do not need liquidity.

Fixed discounts
---------------

Most practice applies a fixed discount of 20 to 30 %, based on studies of
*restricted stock*: shares that public firms place privately and that cannot
be resold in the market for two years, which sell far below the traded
shares (:func:`~investval.private_firms.load_restricted_stock_studies`):

.. code-block:: python

   >>> from investval.private_firms import load_restricted_stock_studies
   >>> load_restricted_stock_studies()[["statistic", "discount"]]
                  statistic  discount
   study
   Maher (1976)        mean    0.3543
   Moroney (1973)      mean    0.3500
   Silber (1991)     median    0.3375

Firm-specific discounts from restricted stock
---------------------------------------------

Silber (1991) related the discounts to the size of the issuer, the size of
the block and whether the firm made money
(:func:`~investval.private_firms.illiquidity_discount_restricted_stock`).
The book uses his regression for differences: start from a base discount of
25 % for a profitable firm with $10 million of revenue and move it by what
the regression predicts for the firm valued
(:func:`~investval.private_firms.illiquidity_discount_revenue_adjusted`).
Chez Pierre has revenue of $1.2 million (illustration 24.10):

.. code-block:: python

   >>> from investval.private_firms import (
   ...     illiquidity_discount_restricted_stock, illiquidity_discount_revenue_adjusted,
   ... )
   >>> round(illiquidity_discount_restricted_stock(10.0), 4), round(illiquidity_discount_restricted_stock(1.2), 4)
   (0.4894, 0.5269)
   >>> round(illiquidity_discount_revenue_adjusted(1.2), 4)
   0.2875

Revenue is in millions of dollars, the unit of the regression. Smaller and
loss-making firms get larger discounts (book figure 24.1):

.. code-block:: python

   >>> revenue = pd.Series([5.0, 10.0, 50.0, 100.0, 500.0, 1000.0],
   ...                     index=[5, 10, 50, 100, 500, 1000])
   >>> pd.DataFrame({
   ...     "profitable": illiquidity_discount_revenue_adjusted(revenue),
   ...     "losing_money": illiquidity_discount_revenue_adjusted(revenue, profitable=False),
   ... }).round(4)
         profitable  losing_money
   5         0.2626        0.3421
   10        0.2500        0.3315
   50        0.2195        0.3059
   100       0.2059        0.2945
   500       0.1728        0.2667
   1000      0.1579        0.2542

The regression rests on a small sample of restricted stock: read it as the
direction and rough size of the adjustment.

The synthetic bid-ask spread
----------------------------

The spread between bid and ask prices is what a trader loses by buying and
selling at once, the cost of instant liquidity. Equity in a private firm is
like a stock that never trades, so a regression of the spreads of Nasdaq
stocks on revenue, profitability, cash and trading volume, with volume set
to zero, gives a discount
(:func:`~investval.private_firms.illiquidity_discount_bid_ask`). For Chez
Pierre, profitable and with cash of 1 % of its value:

.. code-block:: python

   >>> from investval.private_firms import illiquidity_discount_bid_ask
   >>> round(illiquidity_discount_bid_ask(1.2, cash_to_value=0.01), 4)
   0.1294

The two approaches give very different discounts for the same restaurant,
28.75 % and 12.94 %; the choice is a judgement about which sample, restricted
stock or traded stock, resembles the firm better.

Option-based discounts
----------------------

This edition of the chapter stops there. Damodaran's later work on
illiquidity, and investval, add two option-based measures. An investor who
cannot sell for :math:`T` years could buy a put struck at today's value
(:func:`~investval.private_firms.illiquidity_discount_put`); Longstaff's
upper bound values the lost chance to sell at the best price of the period,
a lookback option
(:func:`~investval.private_firms.illiquidity_discount_lookback`). For a
two-year restriction on a stake with a volatility of 30 %:

.. code-block:: python

   >>> from investval.private_firms import illiquidity_discount_lookback, illiquidity_discount_put
   >>> round(illiquidity_discount_put(0.30, 2.0, 0.035), 4), round(illiquidity_discount_lookback(0.30, 2.0), 4)
   (0.1307, 0.386)

Valuation and the motive
========================

Table 24.2 of the book sums up how the buyer changes the inputs
(:func:`~investval.private_firms.private_firm_valuation_inputs` returns its
columns):

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Input
     - Sale to an individual (private sale)
     - Sale to a public firm or IPO
   * - Cost of equity
     - Total beta, with a correlation that reflects the buyer's
       diversification
     - Market beta: the marginal investor is diversified
   * - Cost of debt
     - May include an extra spread for a private firm
     - Synthetic rating estimated from public firms
   * - Tax rate
     - The private buyer's rate
     - Marginal corporate tax rate
   * - Life of the firm
     - Finite life or liquidation value
     - Infinite life in the terminal value
   * - Illiquidity discount
     - Yes
     - No

.. code-block:: python

   >>> from investval.private_firms import private_firm_valuation_inputs
   >>> private_firm_valuation_inputs("ipo")["cost_of_equity"]
   'Based on the market beta, because the marginal investor is diversified'

A private sale: Chez Pierre
---------------------------

:func:`~investval.private_firms.private_firm_finite_life` forecasts the free
cash flow to the firm (after-tax operating income minus reinvestment) until
the business closes, adds the present value of the liquidation proceeds and
subtracts the debt. Chez Pierre's after-tax operating income of 191.77 grows
2 % a year for twelve years with no reinvestment, at the individual's 15.27 %
cost of capital; the lease debt is subtracted, and the 28.75 % illiquidity
discount applied (illustration 24.11):

.. code-block:: python

   >>> rate = res.cost_of_capital["individual"]
   >>> sale = private_firm_finite_life(
   ...     chez.adjusted_ebit, 0.40, 0.02, 12, rate,
   ...     liquidation_value=500.0, debt=chez.lease_debt, illiquidity_discount=0.2875,
   ... )
   >>> round(sale.pv_cash_flows, 3), round(sale.pv_terminal_value, 3), round(sale.equity_value, 3)
   (1134.121, 90.821, 296.709)
   >>> round(sale.common_equity_value, 1)
   211.4

The equity of the restaurant is worth $296,709 to an undiversified buyer,
$211,405 after the illiquidity discount (the book stops before this step).
``sale.projection`` shows the year-by-year forecast.

An IPO: InfoSoft
----------------

:func:`~investval.private_firms.private_firm_going_concern` values a firm
that goes on forever: high growth, a transition in which growth, the
reinvestment rate and the cost of capital move in equal steps to their stable
values, and stable growth with the reinvestment it requires (growth over the
return on capital). InfoSoft grows 18 % for five years, reinvesting 90 % at an
11.5 % cost of capital, then moves over five years to 3 % growth, a 12 %
return on capital and an 8.85 % cost of capital (beta 1.20, 10 % debt at 5 %);
it has cash of 500 and has granted options worth 1,161 on its one million
shares (illustration 24.12):

.. code-block:: python

   >>> from investval.private_firms import private_firm_going_concern
   >>> ipo = private_firm_going_concern(
   ...     1500.0, 0.40, 0.18, 5, 5, 0.115, 0.03,
   ...     reinvestment_rate=0.90, stable_roc=0.12, stable_cost_of_capital=0.0885,
   ...     cash=500.0, options_value=1161.0, shares_outstanding=1000.0,
   ... )
   >>> ipo.projection[["after_tax_ebit", "reinvestment_rate", "fcff", "discount_rate"]].round(4)
           after_tax_ebit  reinvestment_rate       fcff  discount_rate
   period
   1            1062.0000               0.90   106.2000         0.1150
   2            1253.1600               0.90   125.3160         0.1150
   3            1478.7288               0.90   147.8729         0.1150
   4            1744.9000               0.90   174.4900         0.1150
   5            2058.9820               0.90   205.8982         0.1150
   6            2367.8293               0.77   544.6007         0.1097
   7            2651.9688               0.64   954.7088         0.1044
   8            2890.6460               0.51  1416.4165         0.0991
   9            3064.0847               0.38  1899.7325         0.0938
   10           3156.0073               0.25  2367.0055         0.0885
   >>> round(ipo.pv_cash_flows), round(ipo.terminal_value), round(ipo.equity_value)
   (3487, 41675, 19066)
   >>> round(ipo.value_per_share, 2)
   17.9

There is no illiquidity discount and no total beta: the buyers are
diversified investors who can sell at any time.

Control and voting shares
=========================

Whoever controls a private firm decides how it is run. A controlling stake is
worth its share of the value of the firm run optimally, a minority stake its
share of the value under the current management
(:func:`~investval.private_firms.stake_value`,
:func:`~investval.private_firms.control_premium`). With $100 million as run
and $150 million run optimally:

.. code-block:: python

   >>> from investval.private_firms import control_premium, stake_value, voting_share_values
   >>> round(stake_value(0.51, 100.0, 150.0), 2), round(stake_value(0.49, 100.0, 150.0), 2)
   (76.5, 49.0)
   >>> control_premium(100.0, 150.0)
   0.5

Two percent of the shares make a $27.5 million difference. Control is worth
most in badly run firms and almost nothing in well-run ones.

The same logic prices voting and non-voting shares
(:func:`~investval.dcf.voting_share_values`, the function chapter 16 uses for
public firms, also available as ``investval.private_firms.voting_share_values``):
all shares share the
status quo value, only voting shares share the expected value of control.
InfoSoft is worth $20 million run optimally; its owners keep the 0.1 million
voting shares and sell 0.9 million non-voting shares in the IPO, which cuts
the probability of a management change to 25 % (illustration 24.13):

.. code-block:: python

   >>> shares = voting_share_values(
   ...     ipo.common_equity_value / 1000.0, 0.1, 0.9, optimal_value=20.0, probability_of_change=0.25
   ... )
   >>> round(shares.nonvoting_value, 2), round(shares.voting_value, 2)
   (17.9, 23.14)

Venture capital and private equity
==================================

Venture capitalists and private equity funds are more diversified than an
owner and less than the market. The book's example follows a firm through
three owners: its founder for two years (correlation with the market 0.25),
a venture capitalist specialised in technology for three (0.5), and the
market after an IPO (1). With a market beta of 1, a 4 % risk-free rate and a
5 % premium the cost of equity falls from 24 % to 14 % to 9 %
(:func:`~investval.private_firms.private_firm_staged`):

.. code-block:: python

   >>> from investval.private_firms import private_firm_staged
   >>> staged = private_firm_staged(
   ...     [100.0, 125.0, 150.0, 165.0, 170.0], 1.0, [0.25, 0.25, 0.5, 0.5, 0.5],
   ...     0.04, 0.05, stable_growth=0.02, terminal_cash_flow=175.0,
   ... )
   >>> staged.projection[["total_beta", "discount_rate", "discount_factor"]].round(4)
           total_beta  discount_rate  discount_factor
   period
   1              4.0           0.24           0.8065
   2              4.0           0.24           0.6504
   3              2.0           0.14           0.5705
   4              2.0           0.14           0.5004
   5              2.0           0.14           0.4390
   >>> round(staged.terminal_value), round(staged.value)
   (2500, 1502)

The founder's 24 % throughout would give $1,221 and the market's 9 %
$2,165: neither describes the investors the firm will actually have.

How much of the firm should a fund ask for its money? Value the firm twice:
without the investment (*pre-cash*) and with it, the value of the faster
growth the money buys plus the cash itself (*post-cash*). The fund should
accept no less than its share of the post-cash value and can ask, if it is
the only investor interested, for its share of the pre-cash value plus the
money (:func:`~investval.private_firms.private_equity_ownership`). $10
million into a firm worth $30 million without it and $60 million with it
(illustration 24.14):

.. code-block:: python

   >>> from investval.private_firms import private_equity_ownership
   >>> stake = private_equity_ownership(10.0, 30.0, 60.0)
   >>> round(stake.minimum_ownership, 4), round(stake.maximum_ownership, 4)
   (0.1667, 0.25)

The venture capital method of chapter 23 (an exit value discounted at a
target rate of return) is in :ref:`ug-young-firms`.

Relative valuation
==================

Multiples of private transactions are the natural comparison for a small
business that will stay private (a medical practice, a small shop), but
deals are rare, spread over time and not always at arm's length. The book's
rules: scale by revenue or business-specific measures rather than earnings,
value the firm rather than the equity, start from a broad sample, control
for differences in growth and risk, and correct for market moves since the
deal (:func:`~investval.private_firms.adjust_transaction_multiple`). A deal
at ten times earnings struck before small-cap stocks fell 40 %:

.. code-block:: python

   >>> from investval.private_firms import adjust_transaction_multiple, private_firm_multiple
   >>> round(adjust_transaction_multiple(10.0, -0.40), 2)
   6.0

Multiples of public firms flatter a private firm: public firms survived, are
held by diversified investors and are liquid.
:func:`~investval.private_firms.private_firm_multiple` applies the book's
three corrections: for survival, for the undiversified buyer's higher
discount rate and for illiquidity. Public restaurants trade at twelve times
earnings; with Chez Pierre's illiquidity discount alone the multiple falls to
8.55, and with the individual's cost of equity it falls much further:

.. code-block:: python

   >>> round(private_firm_multiple(12.0, illiquidity_discount=0.2875), 2)
   8.55
   >>> round(private_firm_multiple(
   ...     12.0, illiquidity_discount=0.2875,
   ...     discount_rate=0.09, private_discount_rate=0.1765, stable_growth=0.02,
   ... ), 2)
   3.82

The approach suits firms that want to go public or be bought by a public
firm: it values what they want to become, not what they are.

Differences from the printed book
=================================

The Russian edition (Альпина Паблишер, 2025) prints a few numbers that its
own inputs do not give; the functions reproduce the inputs.

* Illustration 24.7: taxable income 300.38, taxes 120.15 and net income
  180.23; the lines above give 319.62 - 69.62 = 250.00, taxes 100.00 and net
  income 150.00 (the imputed depreciation was not deducted). The imputed
  interest is printed as "828,233 x 0.075"; the lease debt is 928,233.
* Illustration 24.10: the bid-ask formula plugs a cash ratio of 0.03 while
  the text says 1 %; the printed 12.94 % uses 1 % (3 % gives 12.91 %).
* Illustration 24.11: the lease debt is printed as $928,333 (928,233, the
  figure the equity of $296,709 implies), the liquidation proceeds are
  discounted with "1.1527^10" (twelve years) and the annuity formula shows
  191,770 instead of 191,770 x 1.02 as the first cash flow; the printed
  results use the unrounded cost of capital (15.2741 %) and operating income
  (319.6175).
* Illustration 24.1: the S&P 500 change for 2006 is printed as 14.75 %; the
  levels give 14.74 %.
* P. 923: a coverage ratio of 5.1 is called an "A" rating; table 24.1 puts
  it in the A- band. Illustration 24.5 takes 4 % for a BB spread, table 8.1
  3.35 %.
* P. 937: a firm with $20 million of revenue is said to have a discount 1.19
  points below a $10 million firm; with the inputs of illustration 24.10 the
  regression gives 1.29 points.
* P. 947: the comparison values of $1,221 and $2,165 apply the single cost of
  equity to the five forecast years only; the terminal value stays at 9 %.
* Illustration 24.14 prints 10 / 60 as 16.66 % (16.67 %).

See the book, ch. 24, for the full discussion.
