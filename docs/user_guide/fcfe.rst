.. _ug-fcfe:

===============================
Free cash flow to equity models
===============================

Dividend discount models (:ref:`ug-ddm`) assume that dividends are all that
stockholders get. Many firms pay out much less than they could and
accumulate cash; others pay out more and borrow or issue shares to do it.
Free cash flow to equity (FCFE) measures what a firm *could* pay its
stockholders: the cash left after reinvestment and after all payments to and
from lenders. Discounting FCFE instead of dividends is a dividend discount
model with potential dividends. Chapter 14 of the book covers the measure
and the models; the functions live in :mod:`investval.dcf`.

Measuring FCFE
==============

Start with net income, subtract the reinvestment (capital expenditure net of
depreciation, and the increase in non-cash working capital, that is, in
inventories and receivables net of payables) and add the net debt raised:

.. math::

    FCFE = NI - (\text{capex} - \text{depreciation}) - \Delta WC
    + (\text{new debt} - \text{debt repaid}).

If the firm finances a fixed share :math:`\delta` of its reinvestment with
debt, the debt flows can be replaced by that ratio:
:math:`FCFE = NI - (1 - \delta)(\text{capex} - \text{depreciation}) -
(1 - \delta)\Delta WC`. :func:`~investval.dcf.fcfe` computes both. Disney in
2002 (book illustration 14.1), $ millions, first with the actual debt flows,
then with a debt ratio of 15.96 %, Disney's net borrowing over its
reinvestment for the whole of 2001-2010:

.. code-block:: python

   >>> from investval.dcf import fcfe
   >>> fcfe(1236.0, 3176.0, 1042.0, -59.0, net_borrowing=4005.0 - 2113.0)
   1053.0
   >>> round(fcfe(1236.0, 3176.0, 1042.0, -59.0, debt_ratio=0.1596))
   -508

Because the ratio is measured over the same ten years, both versions add up
to the same $19,763 million over the period; the debt-ratio version is
smoother year by year because borrowing is lumpy, and it is the natural form
for forecasts with a target debt ratio. Preferred dividends, if any, are
subtracted with ``preferred_dividends=``.

Do firms pay out their FCFE?
----------------------------

Compare the cash actually returned, dividends plus buybacks, with FCFE
(:func:`~investval.dcf.cash_to_fcfe_ratio`). Over several years (pass them
with ``aggregate=True``) a ratio near one means the firm pays what it can;
well below one, it accumulates cash; well above one, it pays out more than
it generates. In 2010 the global median ratio of dividends to FCFE was about
60 %. Firms hold back cash to keep dividends stable, to fund future
investment, for tax reasons, as a signal, or because managers prefer a
cushion.

Growth in FCFE
==============

Growth comes from reinvestment and the return on it (:ref:`ug-growth`): the
equity reinvestment rate, :math:`1 - FCFE / NI`
(:func:`investval.growth.equity_reinvestment_rate`), times the return on
equity (ROE). Nestle in 2000 (illustration 14.4), Swiss francs million,
with the ordinary ROE, net income over book equity of 25,078:

.. code-block:: python

   >>> from investval.growth import equity_reinvestment_rate, fundamental_growth_net_income
   >>> rate = equity_reinvestment_rate(5058.0, 3330.0, 368.0, 272.0, 5763.0)
   >>> round(rate, 4), round(fundamental_growth_net_income(rate, 5763.0 / 25078.0), 4)
   (0.3165, 0.0727)

The book refines the ROE for firms with large cash balances. Because FCFE is
assumed to be paid out, no cash builds up in the firm and growth comes only
from the operating assets; the cash already on hand is valued separately
and added at the end. The return that drives growth should then exclude
cash: net income minus the after-tax income from cash, over book equity
minus cash (:func:`~investval.dcf.noncash_roe`). Coca-Cola in 2010
(illustration 14.6), $ millions:

.. code-block:: python

   >>> from investval.dcf import noncash_roe
   >>> round(noncash_roe(11809.0, 105.0, 25346.0, 7021.0), 4)
   0.6387

The stable growth model
=======================

A firm growing at a stable rate is worth :math:`FCFE_1 / (k_e - g_n)`,
with the cost of equity :math:`k_e` (:func:`~investval.dcf.fcfe_stable`).
Its reinvestment must be consistent with its growth: an equity reinvestment
rate of :math:`g_n / ROE`. Volkswagen (illustration 14.2): non-cash net
income of EUR 5,279 million, 3 % growth and a 10 % ROE (so 30 % is
reinvested), a cost of equity of 9.2 %, and EUR 18,670 million of cash:

.. code-block:: python

   >>> from investval.dcf import fcfe_stable
   >>> value = fcfe_stable(5279.0 * 1.03 * (1 - 0.30), 0.092, 0.03)
   >>> round(value), round(value + 18670.0)
   (61390, 80060)

Against a market value of EUR 53,560 million, the shares looked cheap. If a
stable firm pays out its FCFE as dividends, this model and the Gordon model
give the same value.

The two-stage model
===================

:func:`~investval.dcf.fcfe_two_stage` forecasts a period of high growth and
closes with a stable-growth terminal value. Reinvestment during high growth
can be given as an equity reinvestment rate or, as in the book's Nestle
example, as capital expenditure, depreciation and working capital growing
with earnings, a share of which is financed with debt. Nestle (illustration
14.4), Swiss francs per share: EPS 148.33, capital expenditure 130.18,
depreciation 85.71, working capital 149.74, all growing 7.27 % for ten
years, 33.92 % of reinvestment financed with debt, an 8.47 % cost of equity;
then 4 % growth and a 15 % ROE:

.. code-block:: python

   >>> from investval.dcf import fcfe_two_stage
   >>> nestle = {
   ...     "base_capex": 130.18,
   ...     "base_depreciation": 85.71,
   ...     "base_working_capital": 149.74,
   ...     "debt_ratio": 0.3392,
   ... }
   >>> res = fcfe_two_stage(148.33, 0.0727, 10, 0.0847, 0.04, stable_roe=0.15, **nestle)
   >>> res.projection[["net_income", "change_in_working_capital", "equity_reinvestment", "fcfe"]].round(2).head(3)
           net_income  change_in_working_capital  equity_reinvestment    fcfe
   period
   1           159.11                      10.89                38.72  120.40
   2           170.68                      11.68                41.53  129.15
   3           183.09                      12.53                44.55  138.54
   >>> round(res.pv_cash_flows, 2), round(res.terminal_value, 2), round(res.value, 2)
   (1056.31, 5105.51, 3320.65)

The terminal value needs care
-----------------------------

During high growth, capital expenditure is typically far above
depreciation; carrying that gap into stable growth understates the terminal
value, and assuming capital expenditure equals depreciation (no
reinvestment) overstates it. Illustration 14.3: EPS of $2.50, capital
expenditure of $2.00 and depreciation of $1.00 all grow 20 % for five years,
then 5 %. If the high-growth reinvestment rate of
:math:`(2.00 - 1.00) / 2.50 = 40 \%` of earnings continues, the FCFE of year
6 is $3.92; if capital expenditure falls to the industry's 150 % of
depreciation, $5.23; if reinvestment is set to :math:`g / ROE` with a 15 %
ROE, the consistent choice, $4.35:

.. code-block:: python

   >>> common = {"base_capex": 2.00, "base_depreciation": 1.00}
   >>> for stable in (
   ...     {"stable_equity_reinvestment_rate": 0.40},
   ...     {"stable_capex_to_depreciation": 1.5},
   ...     {"stable_roe": 0.15},
   ... ):
   ...     r = fcfe_two_stage(2.50, 0.20, 5, 0.10, 0.05, **common, **stable)
   ...     print(round(r.terminal_fcfe, 2))
   3.92
   5.23
   4.35

(The book gives no cost of equity for this example; the 10 % passed above
does not affect the cash flows.) For Nestle, assuming no reinvestment in
stable growth raises the value from Sfr 3,321 to Sfr 4,144 a share:

.. code-block:: python

   >>> lazy = fcfe_two_stage(
   ...     148.33, 0.0727, 10, 0.0847, 0.04, stable_equity_reinvestment_rate=0.0, **nestle
   ... )
   >>> round(lazy.value)
   4144

The three-stage model
=====================

:func:`~investval.dcf.fcfe_three_stage` adds a transition in which growth,
the equity reinvestment rate and the cost of equity move in equal steps to
their stable values. Coca-Cola (illustration 14.6): non-cash net income of
$11,703.68 million. The book expects the non-cash ROE of 63.87 % computed
above to fall to 30 % on future investments (higher than the 25 % ROE of
the dividend model because cash is excluded) and uses Coca-Cola's average
equity reinvestment rate of 25 %, so net income grows
:math:`0.30 \times 0.25 = 7.5 \%` for five years, at an 8.45 % cost of
equity; then a five-year transition to 3 % growth with a 15 % ROE and a 9 %
cost of equity. The value of the operating assets is increased by $8,517
million of cash and divided by 2,289.254 million shares:

.. code-block:: python

   >>> from investval.dcf import fcfe_three_stage
   >>> res = fcfe_three_stage(
   ...     11703.68, 0.30 * 0.25, 5, 5, 0.0845, 0.03,
   ...     equity_reinvestment_rate=0.25, stable_roe=0.15,
   ...     stable_cost_of_equity=0.09, cash=8517.0,
   ... )
   >>> round(res.value), round(res.equity_value), round(res.equity_value / 2289.254, 2)
   (210198, 218715, 95.54)

``value`` is the equity in the operating assets; ``equity_value`` adds the
cash.

FCFE can be negative: a firm reinvesting more than it earns must raise new
equity. Tsingtao Breweries (illustration 14.5) reinvests 150 % of its net
income during high growth, so its FCFE stays negative for seven years. No
separate adjustment for the future share issues is needed; the negative
cash flows already reduce today's value.

FCFE or dividends?
==================

The two models give the same value when the firm pays out its FCFE, or when
the cash it retains earns a fair return (zero net present value). Coca-Cola
is worth $67.15 a share with the three-stage dividend model of
:ref:`ug-ddm` but $95.54 with FCFE. Most of the gap comes from returning
more cash each year, though the two valuations also differ in growth (9.1 %
against 7.5 % in high growth) and the FCFE value adds $3.72 a share of
existing cash. The book reads the difference as the value of controlling
dividend policy: where a change of control is likely (a takeover target, an
active market for corporate control) the FCFE value is the better comparison
with the market price; where control is entrenched, the dividend value is.

The book's troubleshooting guides: if the value is too low, look for
capital expenditure far above depreciation in stable growth, working capital
that is too high a share of revenue, or a stable beta (the stock's
sensitivity to the market) well above one; if it is too high, look for
capital expenditure at or below depreciation (use reinvestment of
:math:`g / ROE`), negative working capital carried forever, stable growth
above the risk-free rate or growth periods that are too long.

Differences from the printed book
=================================

* Illustration 14.1 prints Disney's 2001 net income as 158; it is -158.
* Illustration 14.2 computes Volkswagen's 2010 reinvestment rate as
  (11,462 - 10,089 + 423) / 5,279 = 20.41 %; that expression is 34.02 %, and
  20.41 % is what remains after financing 40 % of it with debt, a step the
  text omits. It also prints the values as EUR 61,392 and 80,062 million.
* Illustration 14.5 (Tsingtao) estimates high growth as
  :math:`1.4997 \times 0.12 + [(0.12 - 0.028) / 0.028]^{1/5} - 1`,
  dropping the "1 +" of chapter 11's efficiency term; the printed
  expression gives 44.86 %, and the 44.91 % the book uses needs the
  unrounded ROE of 2.796 % and a reinvestment rate of 150 %. With the "1 +"
  the consistent rate is 51.78 %.
  The FCFE of year 7 is printed without its minus sign.
* Illustration 14.6 prints the sum of present values as $82,285 million; its
  table sums to $82,585 million, which the total of $218,715 million
  requires. It subtracts $7,021 million of cash in the non-cash ROE but adds
  $8,517 million to the value without reconciling the two.
* The formula for firms with preferred stock subtracts new preferred issues;
  as a source of financing they belong with net debt (``net_borrowing``), as
  the book itself does for the debt ratio.

See the book, ch. 14, for the full discussion.
