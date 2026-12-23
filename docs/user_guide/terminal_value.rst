.. _ug-terminal-value:

==============
Terminal value
==============

A discounted cash flow (DCF) valuation cannot forecast cash flows forever.
It forecasts them year by year for a few years and then closes with a
*terminal value*: what the firm, or its equity, is worth at the end of the
forecast. The terminal value is often most of today's value, which is why
critics say it is easy to manipulate. Chapter 12 of the book answers that it
is manipulated only when its two rules are broken: growth cannot exceed the
growth of the economy forever, and growth has to be paid for with
reinvestment. The functions below live in :mod:`investval.dcf`.

There are three ways to estimate a terminal value: assume the firm is
liquidated, apply a multiple, or assume the cash flows grow at a constant
rate forever.

Liquidation value
=================

If the firm will stop operating at the end of the forecast, its terminal
value is what buyers would pay for its assets. The simple estimate is the
book value of the assets adjusted for inflation over their average age
(:func:`~investval.dcf.liquidation_value_book`); the better one values the
cash flows the assets can still generate
(:func:`~investval.dcf.liquidation_value_cash_flows`). The book's example,
in $ millions: assets with a book value of $2,000 million and an average age
of five years, 3 % inflation; or $400 million a year for 15 years at a 10 %
cost of capital:

.. code-block:: python

   >>> from investval.dcf import liquidation_value_book, liquidation_value_cash_flows
   >>> round(liquidation_value_book(2000.0, 0.03, 5), 1)
   2318.5
   >>> round(liquidation_value_cash_flows(400.0, 0.10, 15), 1)
   3042.4

For an equity valuation pass the debt outstanding in the terminal year as
``debt=``; it is subtracted from the proceeds.

Multiples
=========

:func:`~investval.dcf.terminal_value_multiple` multiplies revenue, earnings
or book value in the terminal year by a multiple: $6 billion of revenue at
two times sales is $12 billion. It is simple, but if the multiple comes from
comparable firms the valuation is no longer a discounted cash flow valuation
but a relative one, and if it comes from fundamentals it is the stable
growth model in disguise. The book recommends liquidation value or stable
growth.

Stable growth
=============

If the cash flows after year *n* grow at a constant rate *g* forever,

.. math::

    TV_n = \frac{CF_{n+1}}{r - g}.

The cash flow and the discount rate must match what is being valued:
dividends or free cash flows to equity (cash left for stockholders after
reinvestment and debt payments) discounted at the cost of equity, or free
cash flows to the firm (cash left for all investors, before debt payments)
discounted at the cost of capital; in each case with the values of the
stable period (:func:`~investval.dcf.terminal_value_stable_growth`). Growth
can be negative; a firm whose $100 million of cash flow shrinks 5 % a year
forever is worth $633 million at a 10 % cost of capital:

.. code-block:: python

   >>> from investval.dcf import terminal_value_stable_growth
   >>> round(terminal_value_stable_growth(100.0 * 0.95, 0.10, -0.05), 1)
   633.3

How high can stable growth be?
------------------------------

No firm can grow faster than the economy it operates in forever. The
growth rate must be in the same currency and in the same terms (nominal or
real) as the cash flows and the discount rate. In the long run the
risk-free rate tends to the nominal growth rate of the economy, which gives
the book's rule of thumb: **stable growth should not exceed the risk-free
rate** of the valuation's currency. Stable growth below the growth of the
economy is perfectly reasonable for a mature firm.

Growth must be paid for
-----------------------

A firm that grows at *g* and earns a return *ROC* on its new investments
must reinvest :math:`g / ROC` of its earnings
(:func:`~investval.dcf.stable_reinvestment_rate`). The same relation gives
the retention ratio of a dividend discount model and the equity reinvestment
rate of an FCFE model, with the return on equity (ROE) in place of ROC. The
book's stable-period inputs for Procter & Gamble (3 % growth, 12 % ROE),
Coca-Cola (3 %, 15 % ROE) and Amgen (3 %, 10 % ROC):

.. code-block:: python

   >>> import numpy as np
   >>> from investval.dcf import stable_reinvestment_rate
   >>> stable_reinvestment_rate(0.03, np.array([0.12, 0.15, 0.10]))
   array([0.25, 0.2 , 0.3 ])

:func:`~investval.dcf.terminal_value_from_earnings` puts this reinvestment
into the terminal value, :math:`TV_n = E_{n+1}(1 - g / ROC) / (r - g)`.
Alloy Mills (book illustration 12.2) has $100 million of after-tax operating
income, earns 20 % on capital and reinvests half of its income, so it grows
10 % a year for five years; then growth falls to 5 % while the return on
capital stays at 20 %, so only a quarter of the income needs to be
reinvested; the cost of capital is 10 %:

.. code-block:: python

   >>> from investval.dcf import discount_cash_flows, terminal_value_from_earnings
   >>> income_5 = 100.0 * 1.10**5  # after-tax operating income of year 5
   >>> flows = 0.5 * 100.0 * 1.10 ** np.arange(1, 6)  # half of it reinvested
   >>> flows.round(2)
   array([55.  , 60.5 , 66.55, 73.21, 80.53])
   >>> tv = terminal_value_from_earnings(income_5 * 1.05, 0.10, 0.05, 0.20)
   >>> round(tv, 1)
   2536.6
   >>> round(discount_cash_flows(flows, 0.10, terminal_value=tv).value, 1)
   1825.0

This is the book's calculation, which keeps reinvesting half of the income
in year 5. The reinvestment of year 5 pays for the growth of year 6, so to
be consistent it should already drop to the stable 25 %; the book does this
in its later cases, and here it raises the value to $1,850 million.

What drives the terminal value is not growth but *excess returns*, the gap
between the return on capital and the cost of capital. If the two are
equal, the terminal value is :math:`E_{n+1} / r` whatever the growth rate:
faster growth adds earnings but takes exactly as much reinvestment. With
Alloy Mills' stable return on capital at 10 %, and the reinvestment of year 5
set to the stable rate, the value of the firm is the same for 0 %, 4 % and
5 % stable growth:

.. code-block:: python

   >>> for g in (0.0, 0.04, 0.05):
   ...     flows_g = flows.copy()
   ...     flows_g[-1] = income_5 * (1 - g / 0.10)
   ...     tv = terminal_value_from_earnings(income_5 * (1 + g), 0.10, g, 0.10)
   ...     print(round(tv, 1), round(discount_cash_flows(flows_g, 0.10, terminal_value=tv).value, 1))
   1610.5 1300.0
   1674.9 1300.0
   1691.0 1300.0

The practical lesson: be careful about assuming a return on capital well
above the cost of capital forever, and never assume growth without
reinvestment.

Characteristics of a stable firm
--------------------------------

When a firm reaches stable growth its other inputs should look like a stable
firm's: a beta (the sensitivity of the stock to the market, one for the
average stock) close to one, more debt, a return on capital close to the
industry average and the cost of capital, and a payout ratio or
reinvestment rate consistent with its growth.
:func:`~investval.dcf.stable_growth_checks` tests the inputs you give it;
here Procter & Gamble's stable period, with a 3.5 % risk-free rate and an
8.5 % cost of equity:

.. code-block:: python

   >>> from investval.dcf import stable_growth_checks
   >>> report = stable_growth_checks(
   ...     0.03, riskfree_rate=0.035, beta=1.0, payout_ratio=0.75,
   ...     roc=0.12, cost_of_capital=0.085, reinvestment_rate=0.25,
   ... )
   >>> report[["value", "passed"]]
                      value  passed
   growth             0.030    True
   beta               1.000    True
   payout_ratio       0.750    True
   excess_return      0.035    True
   reinvestment_rate  0.250    True

Each row is checked only when its inputs are given: ``beta`` against
``beta_range`` (0.8 to 1.2 by default, the book's rule of thumb),
``payout_ratio`` against ``min_payout_ratio`` (40 % by default, from the
book's troubleshooting guides), ``excess_return`` when both ``roc`` and
``cost_of_capital`` are given, and ``reinvestment_rate`` against the
:math:`g / ROC` the growth requires. The report also gives the bounds
(``lower``, ``upper``) and a readable ``rule``.

How long will high growth last?
-------------------------------

The book's answer is qualitative: small firms in large markets, firms with
strong recent growth and excess returns, and above all firms with
significant and sustainable competitive advantages (barriers to entry,
patents, brands) can sustain high growth longer. Firms with moderate growth
can drop to stable growth at once (a two-stage model); fast-growing firms
need a transition in which growth, risk, returns and reinvestment move
gradually to stable levels (a three-stage model); young firms with negative
margins are best forecast year by year. See :ref:`ug-ddm` and
:ref:`ug-fcfe` for these models.

Will the firm survive?
======================

A terminal value assumes a going concern. Young firms with negative cash
flows may not last that long. The *cash burn ratio*, cash over the absolute
value of EBITDA (earnings before interest, taxes, depreciation and
amortisation, roughly the operating cash flow), says how long the cash lasts
(:func:`~investval.dcf.cash_burn_ratio`); $1 billion of cash and EBITDA of
-$1.5 billion last eight months:

.. code-block:: python

   >>> from investval.dcf import cash_burn_ratio, distress_adjusted_value
   >>> round(cash_burn_ratio(1000.0, -1500.0) * 12, 1)
   8.0

If the expected cash flows do not already reflect the chance of failure, the
book weights the DCF value with the proceeds of a distress sale
(:func:`~investval.dcf.distress_adjusted_value`): a DCF value of $1 billion,
a distress sale value of $500 million and a 20 % probability of distress
give $900 million.

.. code-block:: python

   >>> distress_adjusted_value(1000.0, 500.0, 0.2)
   900.0

Do not apply this adjustment to a firm with substantial assets in place and
a low probability of distress, or to cash flows that already include the
bad scenarios: that counts the risk twice.

Differences from the printed book
=================================

* Illustration 12.2 prints $2,075 million for the first Alloy Mills value;
  its own expression adds up to $1,825 million.

See the book, ch. 12, for the full discussion.
