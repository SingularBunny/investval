.. _ug-negative-earnings:

========================================
Firms with negative or abnormal earnings
========================================

Most valuation models start from this year's earnings and grow them. A firm
that loses money, or earns far less than usual, breaks that starting point
in three ways. A growth rate applied to a loss makes it a bigger loss, and
the fundamentals that give growth (the return on capital and the
reinvestment rate) are computed from the same depressed earnings. Taxes no
longer follow from the tax rate, because past losses are carried forward
and shield future profits. And the firm may not survive long enough to
reach the stable growth that the terminal value assumes. Chapter 22 of the
book argues that the fix depends on *why* earnings are negative. The
functions below live in :mod:`investval.negative_earnings` unless another
module is named.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Cause of the losses
     - What to do
   * - One-time event of the firm: a strike, a lawsuit, a product recall
     - Add back the charge and its tax benefit
       (:func:`investval.accounting.normalized_earnings`)
   * - Recession hitting a cyclical firm
     - Raise near-term growth, or value the firm on normalized earnings
   * - Low commodity prices
     - Value the firm at a normal price, or from a regression of its income
       on the price
   * - Strategic or operating problems
     - Move the margins towards the industry average over time
   * - Too much debt, no imminent default
     - Lower the debt ratio over time, with a cost of capital that changes
       every year
   * - Too much debt, default likely
     - Weight the going-concern value and a distress sale by the
       probability of distress
   * - Stage of the life cycle (infrastructure, patents, young firms)
     - Forecast the cash flows through the life cycle (:ref:`ug-young-firms`)

Telling a temporary problem from a lasting one is a judgement. The book
suggests trusting managers who disclose problems early and in detail,
checking whether other firms in the sector report the same downturn, and
distrusting "one-time" restructuring charges that come back every year.

Temporary problems: normalized earnings
=======================================

When the problem is expected to go away, replace this year's earnings with
what the firm earns in a normal year.

A one-time event
----------------

If the charge of the event is reported separately, remove it, together with
the tax saving it produced (:func:`investval.accounting.normalized_earnings`),
and use the cleaned earnings both for the cash flows and for the return on
capital. In 1995 Daimler-Benz reported an operating loss of DM 2,016
million, largely from writing off its investment in Fokker; without those
charges its operating income was DM 5,693 million (book illustration 22.1).
At that level, with invested capital of DM 43,558 million, a 44 % tax rate
and 5 % growth forever, the return on capital gives the reinvestment that
growth needs, :math:`g / ROC`, and the stable growth model gives the value
of the operating assets (:func:`investval.dcf.terminal_value_from_earnings`):

.. code-block:: python

   >>> from investval.accounting import return_on_capital
   >>> from investval.cost_of_capital import capm_cost_of_equity, wacc
   >>> from investval.dcf import terminal_value_from_earnings
   >>> roc = return_on_capital(5693.0, 0.44, 43_558.0)
   >>> round(roc, 4), round(0.05 / roc, 4)
   (0.0732, 0.6831)
   >>> k = wacc(capm_cost_of_equity(0.06, 0.95, 0.04), 0.061, 0.44, 26_281 / 76_281)
   >>> round(k, 3)
   0.076
   >>> value = terminal_value_from_earnings(5693.0 * 1.05 * (1 - 0.44), k, 0.05, roc)
   >>> round(value), round(value + 13_500 - 26_281)
   (40787, 28006)

With DM 13,500 million of cash and DM 26,281 million of debt, equity is worth
DM 28,006 million, well below its market value of DM 50,000 million.

Cyclical firms
--------------

At the bottom of a recession a cyclical firm reports low earnings that will
recover with the economy. If earnings are still positive, one option is to
use high growth for the next few years: Dana, a maker of car parts, earned
an operating margin of only 3.21 % in 2010, and the book grows its
operating income 15 % a year to 2015 before stable growth (illustration
22.2, a standard FCFF valuation worth $19.52 a share). The drawback is that
the value then depends on a macroeconomic forecast.

The simpler option is to *normalize* earnings. The average of past earnings
(:func:`~investval.negative_earnings.normalized_earnings_average`) should
cover a whole cycle, five to ten years, and suits a firm whose size has not
changed. For a firm that has grown, average a ratio instead and apply it to
today's size (:func:`~investval.negative_earnings.normalized_earnings_scaled`):
the operating margin applied to current revenue, the return on capital
applied to current invested capital, or the return on equity applied to
current book equity. Toyota in March 2009 (illustration 22.3), operating
income and revenue in yen millions for fiscal 1998-2008 and the 2009
estimate:

.. code-block:: python

   >>> from investval.negative_earnings import (
   ...     normalized_earnings_average,
   ...     normalized_earnings_scaled,
   ... )
   >>> ebit = [779_800, 774_947, 775_982, 870_131, 1_123_475, 1_363_680,
   ...         1_666_894, 1_672_187, 1_878_342, 2_238_683, 2_270_375, 267_904]
   >>> revenue = [11_678_400, 12_749_010, 12_879_560, 13_424_420, 15_106_300,
   ...            16_054_290, 17_294_760, 18_551_530, 21_036_910, 23_948_090,
   ...            26_289_240, 22_661_325]
   >>> round(normalized_earnings_average(ebit))
   1306867
   >>> normal = normalized_earnings_scaled(ebit, revenue, 22_661_325)
   >>> round(normal / 1000, 1), round(normal / 22_661_325, 4)
   (1660.7, 0.0733)

Revenue more than doubled over the period, so average income (1,307 billion
yen) understates what Toyota earns today; the average margin of 7.33 %
applied to 2009 revenue gives 1,660.7 billion. The industry's 6 % margin
would give 1,360 billion, too little for one of the most profitable firms
in the sector. ``aggregate=True`` pools the years (total income over total
revenue) instead of averaging the yearly margins.

The book then values Toyota as a stable firm growing 1.5 % a year, with a
return on capital equal to its 5.09 % cost of capital:

.. code-block:: python

   >>> value = terminal_value_from_earnings(1660.7 * 1.015 * (1 - 0.407), 0.0509, 0.015, 0.0509)
   >>> round(value), round((value + 2288 + 6845 - 11_862 - 583) / 3.448)
   (19638, 4735)

That is 4,735 yen a share against a price of 3,060: on normalized earnings,
Toyota looked cheap.

Replacing this year's earnings by normalized earnings assumes the recovery
is immediate. If it takes *n* years, the book discounts the normalized value
by *n* years at the cost of capital (:func:`investval.tvm.present_value`).

Commodity firms
---------------

A commodity producer's earnings follow the price of its commodity. One fix
is to restate revenue at a normal price, the average over the last cycle,
keeping operating expenses unchanged
(:func:`~investval.negative_earnings.normalized_earnings_commodity_price`).
Aracruz Celulose, a Brazilian pulp producer, earned 666 million reais on
revenue of 1,342 million in 2000, a year of high paper prices (index
109.39, against an average of 102.58 for 1991-2000; illustration 22.4):

.. code-block:: python

   >>> from investval.negative_earnings import normalized_earnings_commodity_price
   >>> ebit = normalized_earnings_commodity_price(666.0, 1342.0, 109.39, 102.58)
   >>> round(ebit), round(return_on_capital(ebit, 0.33, 1549 + 2149), 4)
   (582, 0.1055)

The other fix is to regress operating income on the commodity price over a
long period and read the income at today's price: Exxon Mobil's operating
income over 1985-2008 gives :math:`-6395 + 911.32 \times` the average oil
price, with an R-squared of 90 % (illustration 22.5). Fit such a regression
with :class:`investval.risk.FactorRegression` (the price is a single factor)
and apply it with
:func:`~investval.negative_earnings.normalized_earnings_regression`. At $45
a barrel in March 2009, rather than the $86.55 average of 2008:

.. code-block:: python

   >>> from investval.negative_earnings import normalized_earnings_regression
   >>> income = normalized_earnings_regression(45.0, -6395.0, 911.32)
   >>> round(income, 1)
   34614.4
   >>> value = terminal_value_from_earnings(34_614.0 * 1.02 * 0.62, 0.0818, 0.02, 0.21)
   >>> round(value), round((value + 32_007 - 9400) / 4941.63, 2)
   (320472, 69.43)

Both fixes assume prices return to their average; they can stay away from
it for years. Futures prices are an alternative forecast, and the option a
producer has to produce more when prices rise is a real option (chapter 28,
:ref:`ug-real-options`). The book's box on macroeconomic views adds that the
risk of a cyclical firm can go into the discount rate (higher betas and
costs of debt) instead of into cash flows built on a recession forecast,
which would mix a view of the economy with the valuation of the firm.

Multiples need the same care: a firm whose earnings collapsed in a strike
looks expensive on its price-earnings ratio, and comparing price-to-sales
ratios assumes its margin returns to the sector's.

Long-term problems
==================

Strategic and operating problems
--------------------------------

A firm that lost its market or runs an inefficient business has a low
operating margin. If the loss is permanent, value it with lower growth and
margins. If the firm can recover, move the margin towards the industry
average over time with :func:`investval.growth.transition_path` (in equal
steps or closing a share of the gap each year). How fast depends on the
size of the firm (a 3 % margin gain means cutting $300 million of costs for
a $10 billion firm, $3 million for a $100 million firm), on the kind of
inefficiency (machines are replaced faster than a workforce is retrained),
on unions and politics, and on management. Privatized firms are the classic
case: the Brazilian government sold CVRD, a mining company earning a real
return on capital of 5.33 %, in 1995 (illustration 22.6). With 3 % real
growth and a 10 % real cost of capital:

.. code-block:: python

   >>> round(terminal_value_from_earnings(717.0 * 1.03, 0.10, 0.03, 0.0533))
   4612
   >>> round(terminal_value_from_earnings(717.0 * 1.03, 0.10, 0.03, 0.07))
   6029

At the 7 % return of US mining companies CVRD is worth 6,029 million reais,
not 4,612 million: a buyer argues for the first number, the seller for the
second.

Too much debt, no imminent default
----------------------------------

A firm with healthy operations can still lose money because of its
interest. If default is not likely, value the firm as it reduces its debt:
the debt ratio, and with it the beta and the cost of debt, move to their
targets, so the cost of capital changes every year
(:func:`~investval.negative_earnings.cost_of_capital_path`), and the cash
flows are discounted at the *cumulated* cost of capital
:math:`\prod_{i \le t} (1 + k_i)`.
:func:`~investval.negative_earnings.delayed_transition_path` builds the
paths: hold today's value for some years, then move to the target. Hyundai
at the end of 2000 (illustration 22.7): over six years the debt ratio falls
from 83.85 % to 50 %, beta from 2.6 to 1 and the pre-tax cost of debt from
12.5 % to 10.5 %; risk-free rate 9 %, risk premium 7 %, tax rate 30 %:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.dcf import discount_cash_flows
   >>> from investval.negative_earnings import cost_of_capital_path, delayed_transition_path
   >>> path = cost_of_capital_path(
   ...     0.09,
   ...     delayed_transition_path(2.6, 1.0, 1, 5),
   ...     0.07,
   ...     delayed_transition_path(0.125, 0.105, 1, 5),
   ...     0.30,
   ...     delayed_transition_path(0.8385, 0.50, 1, 5),
   ... )
   >>> path[["debt_to_capital", "beta", "cost_of_capital"]].round(4)
           debt_to_capital  beta  cost_of_capital
   period
   1                0.8385  2.60           0.1173
   2                0.7708  2.28           0.1225
   3                0.7031  1.96           0.1250
   4                0.6354  1.64           0.1249
   5                0.5677  1.32           0.1222
   6                0.5000  1.00           0.1168

Operating income of 89.42 billion won, capital expenditure of 12,
depreciation of 4 and working capital of 341 grow 10 % a year; after year 6
the firm grows 8 % a year with a 16 % return on capital:

.. code-block:: python

   >>> growth = 1.10 ** np.arange(1, 7)
   >>> income = 89.42 * (1 - 0.30) * growth
   >>> change_in_working_capital = 341.0 * (growth - growth / 1.10)
   >>> fcff = income + 4.0 * growth - 12.0 * growth - change_in_working_capital
   >>> k = path["cost_of_capital"].to_numpy()
   >>> tv = terminal_value_from_earnings(income[-1] * 1.08, k[-1], 0.08, 0.16)
   >>> res = discount_cash_flows(fcff, k, terminal_value=tv)
   >>> round(res.pv_cash_flows, 2), round(res.pv_terminal_value, 2), round(res.value, 2)
   (132.36, 819.15, 951.51)

With 80.46 billion won of cash and 847.73 billion of debt, equity is worth
184.24 billion. The alternative is adjusted present value: value the firm
without debt and add the tax benefits net of the expected bankruptcy costs
(:ref:`ug-apv`).

Too much debt, default likely
-----------------------------

A discounted cash flow value assumes a going concern. When default is
likely, the book weights that value with what equity gets in distress:

.. math::

    E = E_{\text{going concern}} (1 - p) + E_{\text{distress}} \, p.

**The probability of distress.** If the firm has traded bonds, find the
annual probability :math:`\pi` at which the expected coupons and principal,
discounted at the *risk-free* rate, equal the bond price:

.. math::

    P = \sum_{t=1}^{N} \frac{C (1 - \pi)^t}{(1 + r_f)^t}
      + \frac{F (1 - \pi)^N}{(1 + r_f)^N}

(:func:`~investval.negative_earnings.probability_of_distress_from_bond_price`),
and cumulate it over the forecast, :math:`1 - (1 - \pi)^n`
(:func:`~investval.negative_earnings.cumulative_probability_of_distress`).
MGM Resorts in May 2011 (illustration 22.8) had a seven-year 7.625 % bond
trading at 97.4 % of par, with a 3.5 % risk-free rate:

.. code-block:: python

   >>> from investval.negative_earnings import (
   ...     cumulative_probability_of_distress,
   ...     probability_of_distress_from_bond_price,
   ... )
   >>> annual = probability_of_distress_from_bond_price(974.0, 1000.0, 0.07625, 0.035, 7)
   >>> round(annual, 4), round(cumulative_probability_of_distress(annual, 10), 4)
   (0.0428, 0.3542)

A firm with a rating but no traded bonds can use the historical default
rates of its rating class, table 22.1
(:func:`~investval.negative_earnings.load_default_probabilities`,
:func:`~investval.negative_earnings.probability_of_distress_from_rating`).
MGM was rated CCC, a class in which 61.67 % of bonds defaulted within ten
years, far more than its bond price implied:

.. code-block:: python

   >>> from investval.negative_earnings import (
   ...     load_default_probabilities,
   ...     probability_of_distress_from_rating,
   ... )
   >>> load_default_probabilities()
   n_years      5       10
   rating
   AAA      0.0003  0.0006
   AA       0.0039  0.0047
   A        0.0061  0.0119
   BBB      0.0641  0.0772
   BB       0.1163  0.1948
   B        0.2938  0.3868
   CCC      0.4853  0.6167
   >>> probability_of_distress_from_rating("CCC")
   0.6167

Without bonds or a rating, the book points to statistical models such as
probits.

**The value in distress.** Distressed assets sell at a discount and the sale
has costs (:func:`~investval.negative_earnings.distress_sale_proceeds`);
equity keeps what is left after repaying the debt, usually nothing
(:func:`~investval.negative_earnings.distress_equity_value`). MGM could sell
its assets, mostly real estate with a book value of $14,548 million, at 80 %
of book, paying 5 % of the proceeds in costs, against $12,048 million of
debt:

.. code-block:: python

   >>> from investval.negative_earnings import distress_equity_value, distress_sale_proceeds
   >>> proceeds = distress_sale_proceeds(14_548.0, 0.80, 0.05)
   >>> round(proceeds), distress_equity_value(proceeds, 12_048.0)
   (11056, 0.0)

Never take the book value of the assets as their liquidation value: the
assets of a distressed firm earn less than they cost.

**The whole valuation.**
:func:`~investval.negative_earnings.fcff_distress_adjusted` chains the
going-concern forecast and the distress adjustment. The going concern is
valued with the revenue-driven model of chapter 23
(:func:`~investval.young_firms.fcff_revenue_driven`, see :ref:`ug-young-firms`);
the distress adjustment is applied to the equity, which in a distress sale
keeps only what the proceeds leave after the debt. For MGM, revenue of
$6,019 million recovers (6 % growth in 2011, 20 % in 2012, then 15 % and
slowing to 3 % after year 10), the 6.23 % operating margin closes a third of
the gap to the 19.84 % industry average every year, reinvestment follows the
book's rates, the debt ratio stays at 59.7 % for five years before falling
to 46.21 %, and in stable growth the return on capital is 10 %. The cost of
capital below comes from the book's table (its costs of equity, costs of
debt and debt ratios by year):

.. code-block:: python

   >>> from investval.growth import transition_path
   >>> from investval.negative_earnings import fcff_distress_adjusted
   >>> cost_of_equity = np.array([16.63] * 5 + [15.20, 13.78, 12.35, 10.93, 9.50]) / 100
   >>> path = cost_of_capital_path(
   ...     0.035,
   ...     (cost_of_equity - 0.035) / 0.05,
   ...     0.05,
   ...     np.array([11.50] * 5 + [10.40, 10.13, 9.67, 8.75, 6.00]) / 100,
   ...     0.38,
   ...     np.array([59.70] * 5 + [57.00, 56.33, 55.20, 52.96, 46.21]) / 100,
   ... )
   >>> res = fcff_distress_adjusted(
   ...     6019.0,
   ...     [0.06, 0.20, 0.15, 0.15, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04],
   ...     transition_path(0.0623, 0.1984, 10, gap_closed=1 / 3),
   ...     0.38,
   ...     path["cost_of_capital"],
   ...     0.03,
   ...     reinvestment_rate=[-0.0591, 0.0095, 0.0374, 0.078, 0.1295,
   ...                        0.1697, 0.208, 0.2382, 0.2552, 0.2599],
   ...     stable_operating_margin=0.1984,
   ...     stable_roc=0.10,
   ...     cash=499.0,
   ...     debt=10_952.0,
   ...     shares_outstanding=488.59,
   ...     probability_of_distress=0.3542,
   ...     distress_sale_value=proceeds,
   ...     distress_debt=12_048.0,
   ... )
   >>> res.projection[["revenue", "ebit", "ebit_after_tax", "fcff"]].head(3).round(1)
           revenue    ebit  ebit_after_tax   fcff
   period
   1        6380.1   686.9           425.9  451.1
   2        7656.2  1055.9           654.6  648.4
   3        8804.6  1391.8           862.9  830.6
   >>> round(res.terminal_value), round(res.value), round(res.firm_value)
   (39560, 21577, 22076)
   >>> round(res.value_per_share, 2), round(res.distress_adjusted_value_per_share, 2)
   (22.77, 14.7)

How to read the result: ``value`` is the operating assets as a going
concern, ``firm_value`` adds cash, ``equity_value`` and ``value_per_share``
subtract the debt; ``distress_equity_value`` is equity in distress (zero
here) and ``distress_adjusted_value_per_share`` the probability-weighted
value per share, $14.70 against a price of $15.13. The going-concern value
of $22.77 would have suggested a bargain; the distress-adjusted value says
the stock was fairly priced. ``res.projection`` holds the year-by-year
forecast and ``res.summary()`` prints everything.

Pitfalls the book warns about:

* The probability from a bond price is assumed constant, while default risk
  is usually highest in the first years; and the price also reflects what
  bondholders recover in default and the bond's liquidity.
* Do not adjust cash flows or a discount rate that already reflect the bad
  scenarios: that counts the risk twice. The adjustment is not meant for
  firms with large assets in place and a small chance of distress.
* If the value of the firm is below the value of its debt, either the
  valuation or the debt value may be wrong; if both are right, equity can
  still be worth something as an option on the firm's assets (chapter 30,
  :ref:`ug-distressed-equity`).

Losses that come with the life cycle
====================================

Firms that need large infrastructure investments, biotechnology firms
waiting for a patent to pay off and start-ups lose money because of where
they are in their life cycle. Their earnings cannot be normalized; forecast
the cash flows year by year until they turn positive (chapter 23,
:ref:`ug-young-firms`) and value product options separately, without also
raising the growth rate for them, which counts them twice (chapter 28).

Differences from the printed book
=================================

The functions follow the book's formulas; where the printed numbers
disagree with them, the tests assert the numbers computed from the book's
inputs.

* Illustration 22.1: the reinvestment line omits the factor
  :math:`(1 - t)`; its result, DM 2,287 million, is right.
* Illustration 22.2: the value of the operating assets misprints the
  present value of the cash flows, $547.78 million, as $5,447.78 million.
* Illustration 22.3: the averages labelled 1998-2008 (1,306.9 billion yen,
  7.33 %) include the 2009 estimate; over 1998-2008 alone they are 1,401.3
  billion and 7.89 %. The formula for the value prints the reinvestment
  rate as 0.2046 for 0.2946, and the book truncates :math:`0.015 / 0.0509 =
  29.47 \%` to 29.46 %, which gives 19,640 instead of 19,638 billion yen.
* Illustration 22.4: the cost of equity uses a 10.24 % country premium, not
  the 10.4 % printed in the formula; the terminal value divides by
  0.0887 - 0.03, not 0.087 - 0.03; the free cash flow of year 4 (30) is
  missing from the table; and the market value of equity is 3,749 million
  reais, not 2,149 (the book value). The table grows operating income at the
  10.55 % return on capital in all six years (644, 712, ..., 1,063) instead
  of 10 % and then 3 %: with the stated growth rates the operating assets
  are worth 4,665 million reais, not 5,127, and equity 4,119 million, not
  4,581.
* Illustration 22.5: the number of shares is 4,941.63 million (as in the
  per-share value), not 4,961.63.
* Illustration 22.6: the 5.33 % return on capital does not follow from the
  stated figures (717 / 14,722 = 4.87 %); the value at 5.33 % is 4,612
  million reais (the book rounds the reinvestment rate and prints 4,611).
* Illustration 22.7: the row labelled pre-tax cost of debt shows the
  after-tax cost, and the line labelled cost of capital is the cost of
  equity. The terminal value is 1,629.4 billion won, not 1,626 (the printed
  present value, 819.19, implies 1,629.5).
* The formula for the value of equity today (p. 868 of the Russian edition)
  multiplies the distress value by :math:`(1 - p)` instead of :math:`p`.
* Illustration 22.8: the text puts revenue growth at 15 % for four years,
  but the table uses 20 % in year 2. It describes linear paths for the debt
  ratio and the cost of debt after year 5, but the table's values for years
  7-9 (56.33 %, 55.20 %, 52.96 % and 10.13 %, 9.67 %, 8.75 %) close
  1/4, 1/3 and 1/2 of the year-5 gap; with the linear paths of the text and a
  beta of 2.63 the value is $22.96 a share, not $22.77. The terminal value
  formula omits the 19.84 % margin; the cumulative probability formula
  prints 0.0342 for 0.0428; the distress sale proceeds are $11,056 million,
  not $11,531 million (no effect: equity gets nothing either way); and the
  final formula prints $22,777 for $22.77. The firm value of $22,079 million
  in the last table is the operating assets ($21,580 million) plus cash.

See the book, ch. 22, for the full discussion.
