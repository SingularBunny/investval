.. _ug-cashflows:

===========================
From earnings to cash flows
===========================

A firm is worth the cash flows its assets generate, measured after taxes,
before payments to lenders and after the reinvestment the firm needs to
grow. Book chapter 10 ("From earnings to cash flows") takes the earnings
repaired in chapter 9 (see :ref:`ug-accounting`) through the two remaining
steps: how much goes to taxes, and how much is reinvested. The result is the
free cash flow to the firm,

.. math::

   FCFF = EBIT (1 - t) - (\text{capex} - \text{depreciation})
          - \Delta \text{non-cash working capital},

discounted at the cost of capital to value the firm. The functions live in
:mod:`investval.cashflows`.

.. code-block:: python

   >>> import numpy as np
   >>> from investval import accounting, cashflows, tvm
   >>> from investval.dcf import discount_cash_flows

Taxes
=====

Effective or marginal rate?
---------------------------

The effective tax rate, taxes due over taxable income
(:func:`investval.cashflows.effective_tax_rate`), is what the income
statement shows. The marginal rate is the rate on the last dollar of
income, set by the tax code (in the book, as of 2011, 35 % federal in the
US and about 40 % with state and local taxes; the federal rate has been
21 % since 2018). They differ because firms keep separate books for taxes
and for reporting, use tax credits, defer taxes and earn income abroad at
lower rates. None of these lasts forever, so the rule is: the effective
rate may be used for the first years, but the rate applied in perpetuity,
in the terminal value, must be the marginal rate.

Illustration 10.1 values Convoy Inc. three ways: operating income of $150
million and reinvestment of $30 million, both growing 10 % a year for five
years and 5 % afterwards, a 9 % cost of capital, an effective tax rate of
20 % and a marginal rate of 40 %. Convoy reports total reinvestment, passed
to :func:`investval.cashflows.fcff` as net capital expenditure:

.. code-block:: python

   >>> years = np.arange(1, 6)
   >>> ebit = 150.0 * 1.10 ** years
   >>> reinvestment = 30.0 * 1.10 ** years
   >>> def convoy(tax_rate, terminal_tax_rate):
   ...     flows = cashflows.fcff(ebit, tax_rate, reinvestment, 0.0)
   ...     terminal_fcff = cashflows.fcff(ebit[-1] * 1.05, terminal_tax_rate,
   ...                                    reinvestment[-1] * 1.05, 0.0)
   ...     terminal = tvm.growing_perpetuity_present_value(terminal_fcff, 0.09, 0.05)
   ...     return discount_cash_flows(flows, 0.09, terminal_value=terminal).value
   >>> round(convoy(0.20, 0.20), 2)  # effective rate forever
   2935.42
   >>> round(convoy(0.40, 0.40), 2)  # marginal rate forever
   1956.94
   >>> round(convoy(0.20, 0.40), 2)  # effective for five years, then marginal
   2111.12

The first value assumes the deferred taxes are never paid. Paying taxes at
20 % instead of 40 % builds up a deferred tax liability
(:func:`investval.cashflows.deferred_tax_liability`), and its payment
lowers the value (:func:`investval.cashflows.deferred_tax_present_value`).
Starting from $200 million of deferred taxes and paying the liability over
ten years from year six:

.. code-block:: python

   >>> liability = cashflows.deferred_tax_liability(ebit, 0.40, 0.20, base_liability=200.0)
   >>> liability.round(2)
   array([233.  , 269.3 , 309.23, 353.15, 401.47])
   >>> pv = cashflows.deferred_tax_present_value(liability[-1], 10, 0.09, deferral=5)
   >>> round(pv, 2), round(convoy(0.20, 0.40) - pv, 2)
   (167.45, 1943.67)

For a multinational, one option the book gives is the average of the
countries' marginal rates weighted by the income earned in each
(:func:`investval.cashflows.weighted_marginal_tax_rate`); the weights drift
as income grows at different rates in different countries. The
alternatives are the rate of the country of incorporation, or a separate
rate on each country's income.

Net operating losses
--------------------

A firm with losses carried forward pays no taxes until its income has used
them up; its tax rate then climbs to the marginal rate.
:func:`investval.cashflows.taxes_with_nol` builds the schedule year by
year. Tesla Motors entered 2011 with a net operating loss of $141 million
and the book's forecast (illustration 10.2) has losses for five more years:

.. code-block:: python

   >>> ebit = [-125.0, -147.0, -142.0, -95.0, -11.0, 93.0, 197.0, 292.0, 369.0, 421.0]
   >>> res = cashflows.taxes_with_nol(ebit, 141.0, 0.40)
   >>> res.schedule["ending_nol"].tolist()
   [266.0, 413.0, 555.0, 650.0, 661.0, 568.0, 371.0, 79.0, 0.0, 0.0]
   >>> res.schedule["taxes"].round(1).tolist()
   [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 116.0, 168.4]
   >>> res.schedule["effective_tax_rate"].round(4).tolist()[-2:]
   [0.3144, 0.4]

Feed ``res.schedule["after_tax_operating_income"]`` into the cash flows.
The common shortcut of adding the NOL times the tax rate to firm value
assumes the savings are certain and immediate, and overstates them. The
tax rate of the cost of debt should follow the same path (zero while the
losses shelter income). An acquirer may be able to use the losses sooner
than the firm itself (ch. 26), and some countries limit carryforwards.
(The operating income printed in the book's table for years 2-6, -107,
-147, -142, -95 and -10, contradicts its NOL column and its text, which has
income turning positive in year 6; the values implied by the NOL column,
-147, -142, -95, -11 and +93, are used here.)

The tax benefit of expensing R&D
--------------------------------

When R&D is capitalized (:func:`investval.accounting.capitalize_rd`), a tax
benefit must not be lost: the firm deducts all of its R&D, not just the
amortization of the research asset. The extra saving is
:math:`(R\&D - \text{amortization}) \times t`
(:func:`investval.cashflows.expensing_tax_benefit`), and after-tax operating
income becomes :math:`EBIT (1 - t) + R\&D - \text{amortization}`
(:func:`investval.cashflows.after_tax_operating_income`). Amgen
(illustration 10.3):

.. code-block:: python

   >>> round(cashflows.expensing_tax_benefit(3030.0, 1694.0, 0.35), 1)
   467.6
   >>> round(cashflows.after_tax_operating_income(
   ...     5594.0, 0.35, capitalized_expense=3030.0, capitalized_amortization=1694.0), 1)
   4972.1

(The book subtracts $1060.5 - $592.9 million and prints $468.6 million; the
final $4972 million is right.)

Reinvestment
============

Net capital expenditure
-----------------------

Depreciation pays for part of the capital expenditures; only the rest
drains cash. The book widens capital expenditures in three ways
(:func:`investval.cashflows.net_capital_expenditure`):

* **Capitalized operating expenses.** The current year's R&D joins capital
  expenditures and the amortization of the research asset joins
  depreciation.
* **Acquisitions.** Buying growth is investment, whether paid in cash or in
  stock.
* **Asset sales.** For firms that sell assets regularly, the proceeds
  after capital gains taxes reduce net capital expenditure (ch. 9).

Cisco in 1999 (illustration 10.6) reported net capital expenditure of $98
million, but spent $1594 million on R&D and $2516 million on acquisitions:

.. code-block:: python

   >>> rd = accounting.capitalize_rd([89.0, 211.0, 399.0, 698.0, 1026.0, 1594.0], 5)
   >>> round(rd.amortization, 2)
   484.6
   >>> round(cashflows.net_capital_expenditure(
   ...     584.0, 486.0, acquisitions=2516.0,
   ...     capitalized_expense=rd.current_expense,
   ...     capitalized_amortization=rd.amortization), 2)
   3723.4

Capitalizing R&D changes earnings and reinvestment but not the free cash
flow: the additions to after-tax operating income and to net capital
expenditure cancel (illustration 10.5). It changes how profitable the firm
looks and how much it reinvests, which matters for growth (ch. 11).

Capital spending is lumpy: a plant every few years, an acquisition now and
then. Average capital expenditures over enough years, but keep the current
depreciation, which is what the tax benefit reflects
(:func:`investval.cashflows.normalized_net_capital_expenditure`). Reliance
Industries, 1997-2000 (illustration 10.4):

.. code-block:: python

   >>> capex = [24077.0, 23247.0, 18223.0, 21118.0]
   >>> cashflows.normalized_net_capital_expenditure(capex, depreciation=12784.0)
   8882.25

(The book's text prints "21 166 - 12 784 = 8382"; the average capital
expenditure in its own table is 21 666.) A firm with a short or changing
history can use the industry average of capital expenditures as a multiple
of depreciation instead; acquisitions that recur, $100 million every five
years, count as $20 million a year.

Working capital
---------------

Working capital ties up cash. For valuation, measure it without cash and
marketable securities, which earn a fair return and are valued separately,
and without interest-bearing debt, which is already in the cost of capital
(:func:`investval.cashflows.non_cash_working_capital`). Marks and Spencer
in 1999 and 2000 (illustration 10.7):

.. code-block:: python

   >>> current_assets = np.array([3252.0, 3629.0])
   >>> cash = np.array([282.0 + 204.0, 301.0 + 386.0])
   >>> current_liabilities = np.array([2031.0, 2162.0])
   >>> short_term_debt = np.array([913.0, 1169.0])
   >>> accounting.net_working_capital(current_assets, current_liabilities)
   array([1221., 1467.])
   >>> cashflows.non_cash_working_capital(current_assets, cash, current_liabilities, short_term_debt)
   array([1648., 1949.])

Year-to-year changes in working capital are erratic, so forecasts tie them
to revenue (:func:`investval.cashflows.change_in_working_capital` applied
to working capital as a share of revenue). The Gap (illustration 10.8) had
non-cash working capital of $163 million on revenue of $11 635 million in
1999 and $470 million on $13 673 million in 2000. Its ratio can be the
current one, the marginal one on the last change, a historical average or
the industry average:

.. code-block:: python

   >>> wc, revenue = np.array([163.0, 470.0]), np.array([11635.0, 13673.0])
   >>> cashflows.working_capital_ratio(wc, revenue).round(4)
   array([0.014 , 0.0344])
   >>> cashflows.marginal_working_capital_ratio(wc, revenue).round(4)
   array([0.1506])
   >>> forecast = 13673.0 * 1.10 ** np.arange(6)  # revenue growing 10 % a year
   >>> cashflows.change_in_working_capital(470.0 / 13673.0 * forecast).round(2)
   array([47.  , 51.7 , 56.87, 62.56, 68.81])
   >>> cashflows.change_in_working_capital(307.0 / 2038.0 * forecast).round(2)
   array([205.97, 226.56, 249.22, 274.14, 301.56])

The marginal ratio suits a firm whose growth comes from a business with
different needs, such as a retailer growing online; the industry average
suits small firms and erratic histories.

Changes in working capital can be negative for a while, when a firm runs
its inventory and credit better, but not forever: assume they settle at a
share of revenue. The book's example lets working capital fall from 10 % to
6 % of revenue over four years:

.. code-block:: python

   >>> revenue = 1000.0 * 1.10 ** np.arange(6)
   >>> wc = np.array([0.10, 0.09, 0.08, 0.07, 0.06, 0.06]) * revenue
   >>> cashflows.change_in_working_capital(wc).round(2)
   array([-1.  , -2.2 , -3.63, -5.32,  8.78])

(The book's table prints -0.63 in year 3 and revenue of 1212 in year 2;
-3.63 and 1210 are consistent with its other figures.) Working capital
itself can be negative, financing the firm with supplier credit, but that
credit is not free and rating agencies count it as risk; do not let it grow
ever more negative in a forecast.

Putting it together
===================

Reinvestment is net capital expenditure plus the change in working capital
(:func:`investval.cashflows.reinvestment`), and the free cash flow to the
firm is what remains of after-tax operating income
(:func:`investval.cashflows.fcff`):

.. code-block:: python

   >>> net_capex = cashflows.net_capital_expenditure(30.0, 20.0)
   >>> cashflows.reinvestment(net_capex, 5.0)
   15.0
   >>> cashflows.after_tax_operating_income(80.0, 0.40)
   48.0
   >>> cashflows.fcff(80.0, 0.40, net_capex, 5.0)
   33.0

Reinvestment as a share of after-tax operating income, the reinvestment
rate (15 / 48 here), drives growth and is covered with the fundamentals of
growth (ch. 11). When R&D is capitalized, measure both with the adjusted
figures: net capital expenditure with the R&D and its amortization, and
after-tax operating income including the tax benefit of expensing.

Pitfalls the book warns about:

* using the effective tax rate in perpetuity;
* counting the tax savings of an NOL as certain and immediate;
* capitalizing R&D without adding back its tax benefit;
* leaving acquisitions out of capital expenditures while keeping the growth
  they bring (or leaving out both, consistently, if acquisitions are made at
  fair prices);
* taking last year's capital expenditures or change in working capital at
  face value when they are lumpy or erratic;
* forecasting ever more negative working capital.

References
==========

A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 10 "From
earnings to cash flows" (Russian edition: *Investitsionnaya otsenka*,
Alpina Publisher, 2025, pp. 361-388).
