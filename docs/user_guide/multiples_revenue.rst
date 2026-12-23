.. _ug-multiples-revenue:

===============================================
Revenue multiples and sector-specific multiples
===============================================

Revenue multiples - the market value of equity over sales (PS) and
enterprise value over sales (EV/S) - can be computed for almost every firm,
including young firms with losses and firms whose earnings or book value
are distorted by accounting choices, and they are far less volatile than
earnings multiples. The price of that convenience is that a revenue
multiple says nothing about costs: a firm whose margins collapse can still
look cheap on revenues. Chapter 20 of the book ties revenue multiples to
margins, values a brand name with them, and discusses multiples specific to
a sector, such as value per subscriber. The functions live in
:mod:`investval.multiples`.

Definitions
===========

EV/S divides enterprise value (equity plus debt minus cash,
:func:`~investval.multiples.enterprise_value`) by revenue and is internally
consistent; PS divides an equity value by the revenue that belongs to
lenders as well as stockholders, so highly levered firms look cheap on it
(:func:`~investval.multiples.is_consistent_multiple`). Both are heavily
skewed: in January 2011 the mean PS of US firms was 36.36 and the median
1.30 (table 20.1 of the book):

.. code-block:: python

   >>> from investval.multiples import market_multiple_statistics
   >>> table = market_multiple_statistics().set_index(["multiple", "market"])
   >>> table.loc[[("ps", "US"), ("ev_to_sales", "US")],
   ...           ["n_firms", "mean", "median", "percentile_25", "percentile_75"]]
                       n_firms   mean  median  percentile_25  percentile_75
   multiple    market
   ps          US       4766.0  36.36    1.30           0.55           3.10
   ev_to_sales US       4766.0  34.45    1.48           0.32           3.29

What a PS should be
===================

With the net margin defined on current figures (EPS over sales per share),
the Gordon model divided by sales gives the PE times the margin
(:func:`~investval.multiples.ps_stable`):

.. math::

   \frac{P_0}{\text{Sales}_0} =
   \frac{\text{net margin} \times \text{payout ratio} \times (1 + g_n)}{k_e - g_n},

and a two-stage model gives the two-stage PE times the current margin
(:func:`~investval.multiples.ps_two_stage`). A firm with a 10 % margin
growing 20 % a year for five years, with the payout and risk of
illustration 18.1, should trade at 2.35 times sales (book illustration
20.1). Whole Foods in May 2011 (illustration 20.2): a net margin of 246 /
9,006 = 2.73 %, 10 % growth for ten years with the payout its 15.11 % ROE
allows, then 3 % growth with a 10 % ROE; costs of equity 8.5 % and 8 %:

.. code-block:: python

   >>> from investval.multiples import ps_two_stage
   >>> round(ps_two_stage(0.10, 0.20, 5, 0.115, 0.08, payout_ratio=0.20,
   ...                    stable_payout_ratio=0.50), 2)
   2.35
   >>> margin, roe = 246 / 9006, 246 / 1628
   >>> round(ps_two_stage(margin, 0.10, 10, 0.085, 0.03, payout_ratio=1 - 0.10 / roe,
   ...                    stable_roe=0.10, stable_cost_of_equity=0.08), 2)
   0.55

At an actual PS of 1.11, Whole Foods looks expensive. The current margin
multiplies both stages; a different stable margin matters only through the
stable payout ratio (via the stable ROE).

Margins and pricing strategy
----------------------------

The margin is the companion variable of the PS, and it works twice: a lower
margin lowers the multiple directly and through growth, since growth is the
retention ratio times the margin times sales over book value. Halving the
margin of illustration 20.1 to 5 % halves growth to 10 % and cuts the PS
from 2.35 to 0.77 (illustration 20.4). The same arithmetic compares pricing
strategies: a high-margin strategy (10 %, sales over book value 2.5) against
a low-margin one (5 %, 4.0) for a firm with $10 of book value per share
(illustration 20.5); value per share is the PS times sales over book value
times book value:

.. code-block:: python

   >>> from investval.growth import fundamental_growth_eps
   >>> kwargs = {"payout_ratio": 0.2, "stable_payout_ratio": 0.5}
   >>> high = ps_two_stage(0.10, fundamental_growth_eps(0.8, 0.10 * 2.5), 5, 0.115,
   ...                     0.08, **kwargs)
   >>> low = ps_two_stage(0.05, fundamental_growth_eps(0.8, 0.05 * 4.0), 5, 0.115,
   ...                    0.08, **kwargs)
   >>> round(high * 2.5 * 10, 2), round(low * 4.0 * 10, 2)
   (58.83, 39.86)

The price-leadership strategy is worth more here; with elastic demand the
volume strategy can win. (The book's illustration 20.6, a price cut at
Whole Foods, multiplies by the old margin and overstates the gain: the
method of 20.2 gives a PS of 0.51 and a value of $5.32 billion, not 0.56
and $5.81 billion.)

What an EV/S should be
======================

The firm valuation model divided by sales gives the after-tax operating
margin times the value of the reinvested cash flows
(:func:`~investval.multiples.ev_to_sales_stable`,
:func:`~investval.multiples.ev_to_sales_two_stage`), where growth comes
from the reinvestment rate times the return on capital, and the return on
capital is the margin times sales over invested capital. Coca-Cola
(illustration 20.3): after-tax operating margin 14.43 %, 60 % reinvestment
earning 16 % (9.6 % growth) for ten years at an 8.03 % cost of capital,
then 3.5 % growth, a 12 % return on capital and 7.74 %:

.. code-block:: python

   >>> from investval.multiples import ev_to_sales_two_stage
   >>> ev_s = ev_to_sales_two_stage(0.1443, 0.096, 10, 0.0803, 0.035,
   ...                              reinvestment_rate=0.60, stable_roc=0.12,
   ...                              stable_cost_of_capital=0.0774)
   >>> round(ev_s, 2), round(35119 * ev_s)
   (3.51, 123187)

Against an actual enterprise value of $159,080 million, Coca-Cola is about
23 % overvalued on fundamentals. The stable-growth function follows the
book's formula, enterprise value over next year's sales (``forward=True``);
the two-stage function is on current sales.

The value of a brand name
=========================

A brand shows up in higher margins. Value the firm with its own margin and
with the margin of a generic competitor, and the difference is the value of
the brand (:func:`~investval.multiples.brand_value`):

.. math::

   \text{value of brand} = \left[\left(\frac{V}{S}\right)_b
   - \left(\frac{V}{S}\right)_g\right] \times \text{Sales}.

Famous Inc. earns a 10 % after-tax operating margin and NoFrills 5 % on the
same sales to capital of 2.5; with 80 % reinvestment they grow 20 % and
10 %. On $2.5 billion of sales the brand is worth about $3.96 billion
(illustration 20.7; the book rounds the multiples and prints $3.95
billion):

.. code-block:: python

   >>> from investval.multiples import brand_value
   >>> kwargs = {"reinvestment_rate": 0.8, "stable_reinvestment_rate": 0.5}
   >>> famous = ev_to_sales_two_stage(0.10, 0.20, 5, 0.115, 0.08, **kwargs)
   >>> generic = ev_to_sales_two_stage(0.05, 0.10, 5, 0.115, 0.08, **kwargs)
   >>> round(brand_value(2.5, famous, generic), 2)
   3.96

When the brand also shows in a higher return on capital, value the generic
firm from its return on capital with
:func:`~investval.multiples.ev_to_invested_capital_two_stage` times
invested capital; the book values Coca-Cola's brand at $80 to $111 billion
this way (illustration 20.8). Do not add a brand premium to a discounted
cash flow value: the brand is already in the margins.

Comparing firms
===============

Plotting the multiple against its margin
(:func:`~investval.multiples.mismatch_quadrant`) flags firms with low
multiples and high margins; a regression of the multiple on the margin
(:class:`~investval.multiples.MultiplesRegression`) measures how much the
multiple should differ. The regressions the book prints are available by
name. Talbots in July 2000 had an after-tax operating margin of 11.22 % and
traded at 1.27 times sales against a predicted 0.80 (specialty retailers,
illustration 20.11); in May 2011 Coca-Cola traded at 4.53 times sales
against 2.68 predicted by the US market regression (illustration 20.14):

.. code-block:: python

   >>> from investval.multiples import predicted_multiple
   >>> round(predicted_multiple("ev_to_sales_specialty_retailers_2000",
   ...                          after_tax_operating_margin=0.1122), 2)
   0.8
   >>> round(predicted_multiple("ev_to_sales_us_2011", revenue_growth=0.096,
   ...                          debt_to_capital=0.0723, tax_rate=0.40,
   ...                          operating_margin=0.2406), 2)
   2.68

Revenue multiples of young firms
================================

For a firm with negligible revenue today, forecast revenue for a year in
which it will look like today's mature firms, apply their multiple and
discount back (:func:`~investval.multiples.value_from_future_multiple`).
Tesla Motors in 2011: revenue of $4,877 million expected in ten years,
comparables at 0.82 times sales, about 10 % a year:

.. code-block:: python

   >>> from investval.multiples import value_from_future_multiple
   >>> round(value_from_future_multiple(4877.0, 0.82, 0.10, 10))
   1542

Sector-specific multiples
=========================

When earnings and revenues are not yet meaningful, analysts use multiples
that exist only in a sector: value per subscriber, per customer, per user,
per barrel of reserves, per ton of capacity
(:func:`~investval.multiples.value_per_unit`). Social networks in 2011
(illustration 20.16):

.. code-block:: python

   >>> from investval.multiples import value_per_unit
   >>> value_per_unit([50_000.0, 6_000.0, 10_000.0], [500.0, 175.0, 75.0]).round(2)
   array([100.  ,  34.29, 133.33])

Such multiples cannot be compared with other sectors or the market, so a
whole sector can stay mispriced, and they are hard to tie to fundamentals.
The book's way to do that is to value a subscriber
(:func:`~investval.multiples.subscriber_value`) and the firm as its existing
subscribers plus what new subscribers add beyond their acquisition cost
(:func:`~investval.multiples.subscriber_base_value`). Golive Online
(illustration 20.15): a subscriber generates $100 a year for three years at
15 %; one million subscribers today; 100,000 new ones a year for ten years
at an acquisition cost of $100, value and cost growing 3 % a year:

.. code-block:: python

   >>> from investval.multiples import subscriber_base_value, subscriber_value
   >>> res = subscriber_base_value(1_000_000, subscriber_value(100.0, 3, 0.15),
   ...                             [100_000] * 10, 100.0, 0.15,
   ...                             value_growth=0.03, cost_growth=0.03)
   >>> round(res.value_of_new_subscribers / 1e6, 2), round(res.value_per_existing_subscriber, 2)
   (73.55, 301.88)

The value per subscriber the market should pay, $301.88, exceeds the
$228.32 a subscriber generates because new subscribers are worth more than
they cost; firms that serve or acquire subscribers more cheaply, or grow
faster, deserve higher values per subscriber.

Pitfalls
========

* A low revenue multiple may simply reflect low or falling margins; always
  look at the multiple together with the margin.
* PS ignores leverage; prefer EV/S when firms carry different debt.
* Regressions of revenue multiples on margins work well for mature sectors
  but explain little for firms with negative margins (internet retailers in
  2000).
* Sector-specific multiples need a link to cash flows - what a subscriber
  or a user is worth - or they become a way to justify any price.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 20, "Revenue multiples and sector-specific multiples".
