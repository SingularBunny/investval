.. _ug-acquisitions:

==================================
Acquisitions and leveraged buyouts
==================================

An acquisition is a valuation with two extra layers. A buyer first has to
know what the target is worth *as it is run today* (its status quo value).
If the buyer can run it better, the gain is the *value of control*; if the
two firms together can earn more than apart, the gain is the *value of
synergy*. The three together are the most the buyer can pay; the price
decides who keeps the value created. Chapter 25 of the book works through
the steps on Compaq's 1997 acquisition of Digital Equipment and on the
leveraged buyout of Congoleum. The functions live in
:mod:`investval.acquisitions`.

Price, premium and goodwill
===========================

The *acquisition premium* is the price paid over the target's market price
before the bid. AT&T bid $80 a share for NCR, $25 over the market price of
$55, and ended up paying $110, a premium of 100 %
(:func:`investval.acquisitions.acquisition_premium`). The accountants
record the price over the restated book value of the target's assets as
*goodwill* (:func:`investval.acquisitions.goodwill`); since its impairment
is usually not tax-deductible it changes reported earnings, not cash flows
or value.

Buying an undervalued firm creates value only if the premium is smaller
than the gap between value and price. A firm worth $100 million that trades
at $75 million can be bought at a premium of at most a third of the price
(:func:`investval.acquisitions.maximum_acquisition_premium`):

.. code-block:: python

   >>> from investval.acquisitions import (
   ...     acquisition_premium, goodwill, maximum_acquisition_premium,
   ... )
   >>> acquisition_premium(80.0, 55.0), acquisition_premium(110.0, 55.0, relative=True)
   (25.0, 1.0)
   >>> goodwill(2.5, 1.5)
   1.0
   >>> round(maximum_acquisition_premium(100.0, 75.0), 4)
   0.3333

Valuing the target: status quo and control
==========================================

The status quo value uses the target's current investment, financing and
dividend policies. The chapter values every firm with the same two-stage
model of free cash flows to the firm (the cash left for all investors after
taxes and reinvestment), :func:`investval.acquisitions.acquisition_dcf`:
operating income, net capital expenditure and revenue grow at a high rate
for *n* years, working capital is a fixed share of revenue, and then the
firm grows at a stable rate, spends a fixed multiple of its depreciation on
capital and has a new cost of capital.

Digital in 1997 (book illustration 25.1) earned an operating income (EBIT)
of $391.38 million on revenue of $13,046 million, paid 36 % taxes, spent
$475 million on capital against $461 million of depreciation and needed
working capital of 15 % of revenue. It was expected to grow 6 % a year for
five years at a cost of capital of 6 % + 1.15 (5.5 %) = 12.325 % for equity
and 5 % after taxes for debt, with a 10 % debt ratio; then 5 % forever with
a beta of 1, a 4 % after-tax cost of debt and capital spending at 110 % of
depreciation:

.. code-block:: python

   >>> from investval.acquisitions import acquisition_dcf
   >>> from investval.cost_of_capital import capm_cost_of_equity, wacc
   >>> k = wacc(capm_cost_of_equity(0.06, 1.15, 0.055), 0.05, 0.0, 0.10)
   >>> k_stable = wacc(capm_cost_of_equity(0.06, 1.00, 0.055), 0.04, 0.0, 0.10)
   >>> status_quo = acquisition_dcf(
   ...     391.38, 0.36, 13_046.0, 475.0, 461.0, 0.15, 0.06, 5, k, 0.05, k_stable, 1.10
   ... )
   >>> round(k, 4), round(status_quo.value, 2)
   (0.1159, 2110.41)
   >>> status_quo.projection[["ebit_after_tax", "net_capex", "cash_flow"]].round(2)
           ebit_after_tax  net_capex  cash_flow
   period
   1               265.51      14.84     133.26
   2               281.44      15.73     141.25
   3               298.33      16.67     149.73
   4               316.23      17.67     158.71
   5               335.20      18.74     168.24

(The after-tax cost of debt is given, so the tax rate in
:func:`~investval.cost_of_capital.wacc` is zero.)

Control is worth what a better management would add: the value of the firm
run optimally minus its status quo value
(:func:`investval.acquisitions.control_value`). Compaq thought Digital was
badly run. Run well, Digital would raise its debt ratio to 20 % (beta 1.25,
after-tax cost of debt 5.25 %, cost of capital 11.35 %), its pre-tax margin
to 4 % and so its return on capital to its cost of capital, and grow 10 %
for five years (illustration 25.2):

.. code-block:: python

   >>> from investval.acquisitions import control_value
   >>> k = wacc(capm_cost_of_equity(0.06, 1.25, 0.055), 0.0525, 0.0, 0.20)
   >>> k_stable = wacc(capm_cost_of_equity(0.06, 1.00, 0.055), 0.04, 0.0, 0.20)
   >>> optimal = acquisition_dcf(
   ...     0.04 * 13_046.0, 0.36, 13_046.0, 475.0, 461.0, 0.15, 0.10, 5,
   ...     k, 0.05, k_stable, 1.10,
   ... )
   >>> round(optimal.value, 2), round(control_value(optimal.value, status_quo.value), 2)
   (4531.59, 2421.17)

The book prints $2,421.18 million, the difference of the rounded values.
When it is not certain that management will change, weight the gain by the
probability that it does (``probability_of_management_change``).

Valuing synergy
===============

Synergy is the value of the combined firm, with the synergy built into its
cash flows, growth and cost of capital, minus the values of the two firms
on their own. To avoid counting control twice, add the target's value *with*
control to the acquirer's value. Synergy has value only through the inputs
of a valuation: cost savings raise the margin, market power or new markets
raise growth, a lower cost of capital or more debt capacity lowers the
discount rate.

Compaq on its own (illustration 25.3) was worth $38,546.91 million. The
combined firm saves $100 million a year, which lifts its pre-tax margin
from 9.11 % to 9.37 % (:func:`investval.acquisitions.combined_operating_margin`;
the firms' operating income and revenue are summed first, so the savings
can be a Series of scenarios), and grows 10.5 % instead of 10 %. Its unlevered beta is the average of the
two firms' unlevered betas weighted by their values, relevered at the
combined debt-to-equity ratio of 13.64 %
(:func:`investval.cost_of_capital.bottom_up_beta`):

.. code-block:: python

   >>> from investval.acquisitions import (
   ...     combined_operating_margin, delayed_synergy_value, synergy_value,
   ... )
   >>> from investval.cost_of_capital import bottom_up_beta
   >>> margin = combined_operating_margin(
   ...     [2987.0, 522.0], [25_484.0, 13_046.0], cost_savings=100.0
   ... )
   >>> beta = bottom_up_beta([1.07, 1.17], [4.5, 38.6], 0.1364, 0.36).levered_beta
   >>> round(margin, 4), round(beta, 2)
   (0.0937, 1.26)
   >>> import pandas as pd
   >>> combined_operating_margin(
   ...     pd.Series({"Compaq": 2987.0, "Digital": 522.0}),
   ...     pd.Series({"Compaq": 25_484.0, "Digital": 13_046.0}),
   ...     cost_savings=pd.Series({"no savings": 0.0, "savings": 100.0}),
   ... ).round(4)
   no savings    0.0911
   savings       0.0937
   dtype: float64
   >>> k = wacc(0.1293, 0.05, 0.0, 0.12)
   >>> combined = acquisition_dcf(
   ...     margin * 38_530.0, 0.36, 38_530.0, 729.0 + 475.0, 545.0 + 461.0, 0.15,
   ...     0.105, 5, k, 0.05, 0.10, 1.10,
   ... )
   >>> round(combined.value, 2)
   45510.58
   >>> round(synergy_value(45_510.58, 38_546.91, 4531.59), 2)
   2432.08

The book prints the synergy as $2,422.08 million, a misprint: its own total
for Digital in illustration 25.5 ($6,964 million) adds $2,432 million. If
the synergy takes three years to appear, it is worth its present value at
the combined firm's cost of capital
(:func:`investval.acquisitions.delayed_synergy_value`):

.. code-block:: python

   >>> round(delayed_synergy_value(2432.08, 0.1198, 3), 2)
   1732.03

Financial synergy
=================

**Diversification adds no value.** When two firms in unrelated businesses
combine, the variance of their earnings falls, but their market risk - the
only risk in the cost of equity - is just the value-weighted average of
the two. Value the combined firm with a cost of capital weighted by the
firms' values at the start of each year and it is worth exactly the sum of
its parts (:func:`investval.acquisitions.combined_firm_value`). Lube & Auto
(cash flow 100 growing 20 % for five years, cost of capital 11.32 %, terminal
value 5,796.97) and Dalton Motors (200 growing 10 %, 10.37 %, 7,813.00),
book table 25.3:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.acquisitions import combined_firm_value
   >>> t = np.arange(1, 6)
   >>> flows = np.column_stack([100 * 1.2**t, 200 * 1.1**t])
   >>> merger = combined_firm_value(flows, [0.1132, 0.1037], [5796.97, 7813.00])
   >>> merger.projection["discount_rate"].round(4).tolist()
   [0.1076, 0.1076, 0.1077, 0.1077, 0.1077]
   >>> round(merger.value, 2), round(float(merger.stand_alone_values.sum()), 2)
   (9781.38, 9781.38)

The combined cost of equity and of debt are the averages weighted by the
market values of equity and of debt
(:func:`investval.acquisitions.combined_cost_of_capital`).

**Debt capacity can add value.** A firm with steadier earnings can borrow
more. If the combined firm moves to 40 % debt (beta 1.21, the same cost of
debt), its value rises from $9,781 million to about $11,428 million (book
table 25.4): value it with :func:`~investval.dcf.discount_cash_flows` at
the new cost of capital. Part of the gain goes to the existing bondholders,
whose debt has become safer.

**Tax benefits.** A profitable acquirer can use the operating losses of a
target that cannot; the value is the present value of the taxes saved,
year by year, as the acquirer's income absorbs the losses
(:func:`investval.acquisitions.nol_tax_benefit`; a cap on the annual use is
``annual_limit``). Writing up the target's assets raises depreciation and
saves taxes too (:func:`investval.acquisitions.step_up_tax_benefit`). In
Congoleum's buyout the higher depreciation saved $60.66 million of taxes
over seven years, worth $41.76 million at a 14.5 % cost of capital, about
10 % of the price (illustration 25.4):

.. code-block:: python

   >>> from investval.acquisitions import step_up_tax_benefit
   >>> before = [8.00, 8.80, 9.68, 10.65, 11.71, 12.65, 13.66, 14.75, 15.94, 17.21]
   >>> after = [35.51, 36.26, 37.07, 37.95, 21.23, 17.50, 16.00, 14.75, 15.94, 17.21]
   >>> res = step_up_tax_benefit(before, after, 0.48, 0.145)
   >>> round(res.total_tax_savings, 2), round(res.value, 2)
   (60.66, 41.76)

How much to pay, and how
========================

The value with control and synergy is a ceiling on the price, not a floor
(:func:`investval.acquisitions.maximum_acquisition_price`, table 25.2):
pay for control only when the buyer will change the way the target is run,
and for synergy only when the target is the scarce partner - synergy the
acquirer could get from any firm should not be paid for. Rival bidders
push the price towards the ceiling.

In a stock swap the *exchange ratio* - acquirer shares per target share -
should come from values per share, not market prices, or the overvalued
firm gains at the other's expense
(:func:`investval.acquisitions.exchange_ratio`). Digital with control and
synergy was worth ($6,964 - $1,006 debt) / 146.789 million shares = $40.59
a share and Compaq ($38,546.91 - $3,200) / 1,305.76 = $27.07: a ratio of
1.50. Compaq offered $30 in cash plus 0.945 shares, worth $55.58
(:func:`investval.acquisitions.offer_value_per_share`), and so overpaid by
$14.99 a share (illustration 25.5):

.. code-block:: python

   >>> from investval.acquisitions import (
   ...     exchange_ratio, maximum_acquisition_price, offer_value_per_share,
   ... )
   >>> round(maximum_acquisition_price(2110.41, 2421.18, 2432.08), 2)
   6963.67
   >>> digital = (6964.0 - 1006.0) / 146.789
   >>> compaq = (38_546.91 - 3200.0) / 1305.76
   >>> round(exchange_ratio(digital, compaq), 2)
   1.5
   >>> offer = offer_value_per_share(0.945, compaq, cash_per_share=30.0)
   >>> round(offer, 2), round(offer - digital, 2)
   (55.58, 14.99)

The market's verdict on a deal is the change in the combined market value
of the two firms when it is announced
(:func:`investval.acquisitions.market_implied_synergy`); when Aetna bid for
U.S. Healthcare the combined value fell by $1,475 million.

Leveraged buyouts
=================

A leveraged buyout borrows so much that the debt ratio, and with it the
beta, the cost of equity and the cost of capital, change every year as the
debt is paid down. :func:`investval.acquisitions.debt_schedule` pays down
the tranches; :func:`investval.acquisitions.lbo_cost_of_capital` computes
the debt ratio, beta and costs of each year (preferred stock is levered as
debt, as in the book); :func:`investval.acquisitions.lbo_valuation`
discounts each year's cash flow with the product of the one-year factors
of the years before it, not with :math:`(1 + k_t)^{-t}`.

Congoleum's managers bought the company in 1979 for $470.6 million, mostly
with debt; its cash flows for 1980-1985 and the costs of capital of those
years give a value of $820 million, so the buyout created value
(illustration 25.6):

.. code-block:: python

   >>> from investval.acquisitions import lbo_cost_of_capital, lbo_valuation
   >>> rates = lbo_cost_of_capital(
   ...     [327.10, 309.96, 285.17, 260.62, 236.04, 211.45],
   ...     [275.39, 319.40, 378.81, 441.91, 504.29, 578.48],
   ...     1.21496, 0.48, 0.095, 0.055,
   ...     [0.125625] * 5 + [0.05 / 0.52],
   ...     preferred=26.20, cost_of_preferred=0.135,
   ... )
   >>> rates.cost_of_capital.round(4).tolist()
   [0.13, 0.1329, 0.1366, 0.14, 0.1431, 0.1421]
   >>> res = lbo_valuation(
   ...     [55.79, 53.30, 56.45, 77.09, 60.11, 72.09], rates.cost_of_capital, 0.08,
   ...     debt=327.10, preferred=26.20,
   ... )
   >>> round(res.value, 2), round(res.equity_value, 2)
   (820.08, 466.78)

The book prints $820.21 million, from the costs of capital rounded to
0.01 %. The equity values in the weights are themselves values (circular);
the book's footnote suggests book equity - last year's plus net income -
as a non-circular alternative.

Once all the debt is repaid, the schedule's ``interest_rate`` (interest
over debt) is ``nan`` for want of debt;
``lbo_cost_of_capital`` accepts it, because a source of capital with no
weight adds nothing: with no debt the cost of capital is the cost of
equity. Pandas inputs are matched by label (years, or tranche names in
``debt_schedule``), so a Series of rates in another order still lines up.

Pitfalls the book warns about
=============================

* **Comparables and transaction multiples are biased.** Choosing the
  comparables, the multiple and the adjustments leaves room to justify any
  price, and multiples of past acquisitions include past premiums.
* **Match cash flows and discount rates.** Value the target at *its* cost
  of capital: neither the acquirer's cost of equity nor its cheaper debt or
  spare debt capacity belongs in the target's value, and discounting cash
  flows to equity at the cost of capital overstates equity.
* **Synergy is promised more often than it is delivered.** Studies find
  most acquisition programmes fail to earn their cost of capital, and many
  acquired firms are sold again within a few years; cost savings that are
  certain and immediate are likelier to appear than growth synergy.
* **Paying full value leaves nothing for the acquirer's stockholders.**
* **Goodwill and its impairment do not change value** unless they reduce
  taxes.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 25, "Acquisitions and takeovers".
