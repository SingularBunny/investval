.. _ug-accounting:

==========================================
Financial statements and adjusted earnings
==========================================

Every valuation starts from the financial statements, yet accounting and
valuation ask different questions. Accountants measure the past and the
present at historical cost; a valuation needs the cash the firm will
generate and the capital it really has invested. This page covers book
chapters 3 ("Understanding financial statements") and 9 ("Measuring
earnings"), implemented in :mod:`investval.accounting`: reading
profitability and risk from the statements, then repairing the earnings
before they feed a forecast.

.. code-block:: python

   >>> from investval import accounting, cost_of_capital

All functions accept floats, NumPy arrays and pandas objects; money can be
in any currency unit as long as it is consistent.

How profitable is the firm?
===========================

Three ratios answer the question from different seats.

**Return on assets** (:func:`investval.accounting.return_on_assets`) puts
after-tax operating income over total assets:
:math:`ROA = EBIT (1 - t) / \text{total assets}`. Pass ``tax_rate=0`` for
the pre-tax version, useful when a buyer with a different tax rate values
the firm.

**Return on capital** (:func:`investval.accounting.return_on_capital`)
relates the same income to the capital invested in operations, the book
value of debt plus equity net of cash
(:func:`investval.accounting.invested_capital`):

.. math::

   ROC = \frac{EBIT (1 - t)}{BV_{debt} + BV_{equity} - \text{cash}}.

Because it is measured on capital, it can be compared with the cost of
capital to judge whether the firm's investments create value.

**Return on equity** (:func:`investval.accounting.return_on_equity`) is
net income over the book value of equity, from the stockholders' seat.
Measure net income after preferred dividends and leave preferred stock out
of equity.

The book computes all of them for Boeing and Home Depot in 1998
(illustrations 3.4 and 3.5). Capital and equity are measured either at the
beginning of the year or as the average of the beginning and the end; pass
whichever you want:

.. code-block:: python

   >>> round(accounting.return_on_capital(1720.0, 0.35, invested_capital=19807.0), 4)
   0.0564
   >>> round(accounting.return_on_capital(1720.0, 0.35, invested_capital=19548.0), 4)
   0.0572
   >>> round(accounting.return_on_equity(1614.0, 7214.0), 4)  # Home Depot
   0.2237

Boeing earned 5.6 % on its capital in a bad year; Home Depot earned 22 %
for its stockholders.

Decomposing the returns
-----------------------

A firm raises its return on capital with a higher margin or by squeezing
more sales out of each unit of capital:

.. math::

   ROC = \underbrace{\frac{EBIT (1 - t)}{\text{sales}}}_{\text{after-tax margin}}
         \times \underbrace{\frac{\text{sales}}{BV_{capital}}}_{\text{turnover}},

computed by :func:`investval.accounting.after_tax_operating_margin` and
:func:`investval.accounting.capital_turnover`. Borrowing then lifts
the return on equity above the return on capital when the firm earns more
on its projects than it pays, after taxes, on its debt:

.. math::

   ROE = ROC + \frac{D}{E} \left[ROC - i (1 - t)\right],

where :math:`i` is interest expense over the book value of debt
(:func:`investval.accounting.roe_from_roc`). With Boeing's components in
illustration 3.5:

.. code-block:: python

   >>> round(accounting.roe_from_roc(0.0582, debt_to_equity=0.3518,
   ...                               interest_rate=0.0422 / 0.65, tax_rate=0.35), 4)
   0.0638

:func:`investval.accounting.decompose_roe` does both steps from statement
items and returns every piece:

.. code-block:: python

   >>> res = accounting.decompose_roe(200.0, tax_rate=0.25, revenue=1000.0,
   ...                                debt=400.0, equity=600.0, interest_expense=24.0)
   >>> res.after_tax_operating_margin, res.capital_turnover, res.roc
   (0.15, 1.0, 0.15)
   >>> round(res.leverage_effect, 4), round(res.roe, 4)
   (0.07, 0.22)

The identity is exact when the return on capital is measured on debt plus
equity and net income is :math:`(EBIT - \text{interest})(1 - t)`. Reported
net income also reflects the effective tax rate and non-operating income,
so the book's decomposition for Boeing (6.38 %, one 35 % rate applied
throughout) differs from its net income over book equity (8.65 %).
Netting cash out of capital, as the definition of ROC does, also breaks
the identity.

How risky is the firm?
======================

Accounting measures risk as the risk of default, and statically, from one
balance sheet and one income statement. Treat the ratios as snapshots.

**Liquidity.** The current ratio
(:func:`investval.accounting.current_ratio`) compares current assets with
current liabilities; below one, the bills of the next year exceed the
assets that turn into cash within it. Traditional analysis asks for 2 or
more, but a high ratio can also mean inventory that does not sell. The
quick ratio (:func:`investval.accounting.quick_ratio`) keeps only cash and
marketable securities in the numerator.
:func:`investval.accounting.net_working_capital` is the difference of the
two balances.

**Turnover.** Receivables, inventory and payables turnover
(:func:`investval.accounting.receivables_turnover`,
:func:`investval.accounting.inventory_turnover`,
:func:`investval.accounting.payables_turnover`) become days with
:func:`investval.accounting.turnover_days` (365 divided by the turnover),
and the days combine into the period the firm must finance:

.. code-block:: python

   >>> days_receivable = accounting.turnover_days(accounting.receivables_turnover(1000.0, 125.0))
   >>> days_inventory = accounting.turnover_days(accounting.inventory_turnover(600.0, 150.0))
   >>> days_payable = accounting.turnover_days(accounting.payables_turnover(650.0, 100.0))
   >>> round(accounting.required_financing_period(days_receivable, days_inventory, days_payable), 1)
   80.7

**Coverage.** The interest coverage ratio, EBIT over interest expense, is
:func:`investval.cost_of_capital.interest_coverage_ratio` (it also drives
synthetic ratings). Widening the denominator to lease payments gives the
fixed charges coverage ratio,
:math:`(EBIT + \text{lease}) / (\text{interest} + \text{lease})`, the same
function with ``lease_expense``. The cash version
(:func:`investval.accounting.cash_fixed_charge_coverage_ratio`) puts EBITDA
over cash fixed charges; and operating cash flow over capital expenditures
(:func:`investval.accounting.cash_flow_to_capex_ratio`) shows whether the
operations pay for the investment a growing firm cannot postpone for long.
Boeing in 1998 (illustration 3.6):

.. code-block:: python

   >>> round(cost_of_capital.interest_coverage_ratio(1720.0, 453.0), 2)
   3.8
   >>> round(cost_of_capital.interest_coverage_ratio(1720.0, 453.0, lease_expense=215.0), 2)
   2.9
   >>> round(accounting.cash_fixed_charge_coverage_ratio(3341.0, 668.0), 2)
   5.0
   >>> round(accounting.cash_flow_to_capex_ratio(2161.0, 1584.0), 2)
   1.36

Operating income is volatile; an average over several years gives sturdier
coverage ratios, as the book suggests for Boeing's poor 1998.

**Debt ratios.** :func:`investval.cost_of_capital.debt_to_capital_ratio`
and :func:`investval.cost_of_capital.debt_to_equity_ratio` work on book
values as well as market values. The two ratios convert into each other
with :func:`investval.accounting.debt_to_equity_from_debt_to_capital` and
:func:`investval.accounting.debt_to_capital_from_debt_to_equity`. Boeing's
book ratios in illustration 3.7:

.. code-block:: python

   >>> dc = cost_of_capital.debt_to_capital_ratio(6103.0 + 869.0, 12316.0)
   >>> round(dc, 4), round(accounting.debt_to_equity_from_debt_to_capital(dc), 4)
   (0.3615, 0.5661)

Book values understate the borrowing capacity of firms whose market value
is far above book; the book prefers market values in valuation (ch. 8).

Accounting conventions that move the numbers
--------------------------------------------

* **Inventory.** Under LIFO, inventory sits at old prices. The LIFO
  reserve in the notes restates it and the cost of goods sold on a FIFO
  basis (:func:`investval.accounting.fifo_inventory`,
  :func:`investval.accounting.fifo_cost_of_goods_sold`), so firms using
  different methods can be compared.
* **Leases.** US GAAP as the book describes it (SFAS 13) made a lease a
  capital lease, on the balance sheet, when it met any of four tests
  (:func:`investval.accounting.is_capital_lease`); otherwise its payments
  were operating expenses. Valuation treats all leases as debt anyway,
  below.
* **Holdings in other firms.** The share owned decides the accounting:
  below 20 % only dividends show up, from 20 % to 50 % the equity method
  adds the share of net income, above 50 % the statements are consolidated
  (:func:`investval.accounting.cross_holding_category`).
* **Book equity** grows with earnings and shrinks with dividends and
  buybacks at market prices, which can make it negative
  (:func:`investval.accounting.ending_book_equity`).

Repairing earnings
==================

Reported earnings can be stale, misclassify expenses and contain items
that will not recur. Chapter 9 fixes each problem before the earnings are
used as the base of a forecast.

Updating: trailing twelve months
--------------------------------

An annual report can be months old. Adding the latest year-to-date figures
and removing those of the same months a year earlier gives the last twelve
months (:func:`investval.accounting.trailing_twelve_months`). Apple in April
2011 (illustration 9.1), with a Series so the labels follow:

.. code-block:: python

   >>> import pandas as pd
   >>> items = ["revenue", "operating income", "R&D", "net income"]
   >>> annual = pd.Series([65225.0, 18385.0, 1782.0, 14013.0], index=items)
   >>> six_months_2010 = pd.Series([29182.0, 3332.0, 824.0, 6452.0], index=items)
   >>> six_months_2011 = pd.Series([51408.0, 4815.0, 1156.0, 11191.0], index=items)
   >>> accounting.trailing_twelve_months(annual, six_months_2010, six_months_2011)
   revenue             87451.0
   operating income    19868.0
   R&D                  2114.0
   net income          18752.0
   dtype: float64

Revenue over the last twelve months was 34 % above the last annual report
(87 451 / 65 225; the book's text says 40 %).

Capitalizing R&D
----------------

Accounting standards expense R&D, so the asset research creates never
reaches the balance sheet, and research-intensive firms with high returns
look more profitable than they are (for a firm earning well below its cost
of capital, the correction can raise the returns instead). Treat R&D as a
capital expenditure:

1. choose an amortizable life, the time research takes to become products:
   about ten years for drugs (approval is slow), much less for software;
2. collect R&D for the current year and that many prior years;
3. amortize each year's R&D straight-line. The unamortized part is the
   research asset,

   .. math::

      \text{research asset} = \sum_{t=-(n-1)}^{0} R\&D_t \, \frac{n + t}{n},

   and this year's amortization is the sum of :math:`R\&D_t / n` over the
   :math:`n` prior years;
4. add the research asset to the book values of equity and capital, and
   add R&D minus amortization to operating income and to net income. R&D is
   fully tax-deductible, so the adjustment needs no tax effect.

:func:`investval.accounting.capitalize_rd` does all of it. The input runs
**oldest year first**, the current year last. Amgen, March 2009
(illustration 9.2):

.. code-block:: python

   >>> rd = [663.0, 823.0, 845.0, 864.0, 1117.0, 1655.0, 2028.0, 2314.0,
   ...       3366.0, 3266.0, 3030.0]
   >>> res = accounting.capitalize_rd(rd, 10, ebit=5594.0, net_income=4196.0)
   >>> round(res.asset_value, 1), round(res.amortization, 1)
   (13283.6, 1694.1)
   >>> round(res.adjusted_ebit), round(res.adjusted_net_income)
   (6930, 5532)

``res.schedule`` holds the year-by-year table of the book (oldest first;
``res.schedule.iloc[::-1]`` gives the book's order). Returns are measured
on beginning-of-year book values, so the research asset at the end of 2007,
``res.prior_asset_value``, is added to Amgen's 2007 book equity of $17 869
million:

.. code-block:: python

   >>> round(res.prior_asset_value)
   11948
   >>> round(accounting.return_on_equity(4196.0, 17869.0), 4)
   0.2348
   >>> round(accounting.return_on_equity(res.adjusted_net_income,
   ...                                   17869.0 + res.prior_asset_value), 4)
   0.1855

Amgen's return on equity falls from 23.5 % to 18.6 %; firms with high
returns and heavy R&D typically look less profitable once R&D is
capitalized. (The book also adjusts the pre-tax return on capital; it adds
$21 985 + $11 948 million and prints $33 843 million instead of 33 933, so
its adjusted 20.48 % should read 20.42 %.)

Capitalizing other expenses
---------------------------

The same procedure applies to any expense whose benefits last for years:
advertising that builds a brand, or recruiting and training at a consulting
firm (:func:`investval.accounting.capitalize_expenses`). Cyber Health
Consulting (illustration 9.4) spends on recruiting and training
consultants who stay four years on average:

.. code-block:: python

   >>> res = accounting.capitalize_expenses([8.30, 9.10, 10.40, 12.00, 14.00], 4,
   ...                                      ebit=51.5, net_income=23.0)
   >>> round(res.asset_value, 3), round(res.adjusted_ebit, 2), round(res.adjusted_net_income, 2)
   (30.475, 55.55, 27.05)

Be strict about when to capitalize. The book declines to capitalize
Amazon's selling and administrative expenses (illustration 9.3): online
customers are hard to keep, and as a firm grows these expenses serve the
current year more than the future.

Operating leases are debt
-------------------------

Operating lease payments are commitments the firm cannot walk away from:
financing expenses that accounting treats as operating expenses.
:func:`investval.accounting.capitalize_operating_leases` discounts the
commitments at the pre-tax cost of debt to get their debt value. Firms
disclose five years of commitments and a lump sum "thereafter"; the lump
sum is spread as an annuity over as many years as it covers at the average
annual commitment, rounded to the nearest integer. Operating income then
adds back the lease expense and subtracts straight-line depreciation of the
leased asset over the life of the lease. The Gap in 2011 (illustration
9.5):

.. code-block:: python

   >>> res = accounting.capitalize_operating_leases(
   ...     [997.0, 841.0, 710.0, 602.0, 483.0], 0.055, thereafter=1483.0,
   ...     lease_expense=1129.0, ebit=1968.0)
   >>> res.thereafter_years, res.thereafter_payment
   (2, 741.5)
   >>> round(res.debt_value, 2)
   4208.28
   >>> round(res.depreciation), round(res.adjusted_ebit)
   (601, 2496)
   >>> res.schedule["present_value"].round(2).tolist()
   [945.02, 755.6, 604.65, 485.94, 369.56, 537.77, 509.73]

The Gap carries no interest-bearing debt on its balance sheet, but $4.2
billion of lease debt. If depreciation roughly equals the principal part of
the payments, adding imputed interest, debt value times the cost of debt,
approximates the adjusted operating income:

.. code-block:: python

   >>> round(res.adjusted_ebit_approximate)
   2199

The same reasoning applies to any fixed commitment unrelated to
performance, such as a ten-year contract with a sports star: its present
value, from :func:`investval.tvm.annuity_present_value`, is debt.

Normalizing earnings
--------------------

Earnings used for forecasting should reflect continuing operations. The
book sorts unusual items into four kinds, handled by
:func:`investval.accounting.normalized_earnings`:

1. one-time charges or gains, such as a restructuring that happened once in
   ten years: remove them;
2. charges that recur every few years: charge their annual equivalent every
   year (a $1.5 billion restructuring every three years costs $0.5 billion a
   year);
3. annual but volatile charges: replace this year's charge with an average;
4. items that change sign from year to year, such as currency effects:
   ignore them.

Income from minority holdings is removed and the minority interest in
consolidated subsidiaries added back, because those holdings are valued
separately. Charges come back after taxes. Xerox, 1999, 1998 and 1997
(illustration 9.6), with the tax rate of each year computed from taxes
paid and pre-tax income:

.. code-block:: python

   >>> import numpy as np
   >>> income = np.array([1424.0, 585.0, 1452.0])
   >>> tax_rate = np.array([631.0, 207.0, 728.0]) / np.array([2036.0, 763.0, 2141.0])
   >>> other = np.array([297.0, 242.0, 98.0])
   >>> accounting.normalized_earnings(
   ...     income, tax_rate,
   ...     one_time_charges=np.array([0.0, 1531.0 + 113.0, 0.0]),
   ...     volatile_charges=other, normalized_charges=other.mean(),
   ...     equity_income=np.array([68.0, 74.0, 127.0]),
   ...     minority_interest=np.array([49.0, 45.0, 88.0]),
   ... ).round()
   array([1463., 1776., 1338.])

Telling the four kinds apart needs the firm's history, which young firms do
not have. Measure earnings before goodwill amortization and in-process R&D
write-offs, which are neither cash nor usually deductible. For regular
asset sales, leave the gains out of earnings and count the proceeds, after
capital gains taxes, against net capital expenditure
(:func:`investval.cashflows.net_capital_expenditure`).

Income from cash, securities and holdings
-----------------------------------------

Interest on marketable securities and income from minority holdings do not
belong in operating income: value the operating assets on their own cash
flows and add the market value of the securities and the holdings
separately. With $80 million of operating cash flow growing 5 % a year, a
10 % cost of capital and $500 million of securities (ch. 9):

.. code-block:: python

   >>> from investval import tvm
   >>> round(tvm.growing_perpetuity_present_value(80.0 * 1.05, rate=0.10, growth=0.05) + 500.0, 2)
   2180.0

Warning signs
-------------

Firms manage earnings to beat analysts' estimates: they time investments
and asset sales, recognize revenue early, capitalize operating expenses,
take large write-offs and draw down reserves. Look harder when earnings
grow much faster than revenue year after year, one-time charges recur,
operating expenses swing as a share of revenue, the firm beats estimates
by a cent every quarter, much revenue comes from subsidiaries, accounting
methods change often, acquisitions are followed by spectacular growth, or
working capital balloons with revenue. None of these proves manipulation;
together they call for a closer look.

References
==========

A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 3
"Understanding financial statements" and ch. 9 "Measuring earnings"
(Russian edition: *Investitsionnaya otsenka*, Alpina Publisher, 2025,
pp. 55-100 and 333-360).
