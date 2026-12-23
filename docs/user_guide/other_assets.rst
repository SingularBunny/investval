.. _ug-other-assets:

====================
Valuing other assets
====================

Chapter 27 of the book carries valuation beyond stocks and buildings: taxi
medallions, a dental practice, a famous restaurant, a book's copyright,
baseball cards and paintings. The models do not change; what changes is
which model fits, and the inputs are noisier. The chapter sorts assets into
three groups:

1. **Assets that generate cash flows** are valued with discounted cash
   flows, often over a finite life and without a terminal value.
2. **Assets that do not generate cash flows** - collectibles, art, rare
   coins, wine - have no intrinsic value; their prices come from comparable
   sales, driven by scarcity, utility and taste.
3. **Assets whose value depends on a future event** - work by an unknown
   artist who may become famous, a book that may become a hit, an
   off-Broadway show that may reach Broadway - have option characteristics
   and are valued with option pricing models (:mod:`investval.options`).

:func:`investval.other_assets.asset_valuation_approach` encodes the rule.
Most of the tools are elsewhere in the library; :mod:`investval.other_assets`
adds the few that are specific to the chapter.

Franchises and licences
=======================

A franchise is worth what it lets its owner earn beyond a normal return:
from a brand (a McDonald's restaurant), from exclusivity (Mickey Mouse
watches) or from a legal monopoly (the concession stands of a stadium, New
York's limited number of taxi medallions). Value its cash flows like a
firm's: after taxes, after the capital spending needed to keep it going,
and charging a fair wage for the owner's own work.

A New York taxi medallion in 1994 (book illustration 27.1): the cab works
330 days at $250 a day; the driver costs $100 a day for 365 days, fuel 25 %
of revenue, maintenance $1,500, depreciation $1,500 (and as much in
replacement capital spending), fees $1,000; taxes are 40 %. The risk of the
medallion is the risk of the city's economy, so the beta is that of New
York financial service firms, 1.25; half the price is borrowed at 10 %;
income grows with inflation, 3 % a year. Free cash flow to the firm with
:func:`investval.cashflows.fcff`, the cost of capital with
:func:`investval.cost_of_capital.wacc` and a growing perpetuity with
:func:`investval.tvm.growing_perpetuity_present_value`:

.. code-block:: python

   >>> from investval.cashflows import fcff
   >>> from investval.cost_of_capital import capm_cost_of_equity, wacc
   >>> from investval.tvm import growing_perpetuity_present_value
   >>> ebit = 330 * 250.0 - (365 * 100.0 + 0.25 * 330 * 250.0 + 1500.0 + 1500.0 + 1000.0)
   >>> cash_flow = fcff(ebit, 0.40, net_capex=0.0, change_in_working_capital=0.0)
   >>> k = wacc(capm_cost_of_equity(0.08, 1.25, 0.055), 0.10, 0.40, 0.5)
   >>> cash_flow, round(k, 6)
   (12825.0, 0.104375)
   >>> round(growing_perpetuity_present_value(cash_flow * 1.03, k, 0.03))
   177610

Businesses built around a person
================================

The value of a restaurant, a medical or dental practice or a fund may come
largely from one person. Value the business twice - with the key person
and without, with reasonable assumptions about the customers and revenue
lost - and the difference is the value of the key person
(:func:`investval.other_assets.key_person_value`). A buyer who will run the
business without the seller should pay the second value; keeping the
seller on for a transition period is worth something and may be priced in.

A dental practice (illustration 27.2) had revenue of $500,000 and expenses
of $300,000, both growing 3 % a year; taxes are 40 % and the cost of capital
10 %. Its value fades away over ten years, so it is a growing annuity with
no terminal value (:func:`investval.tvm.growing_annuity_present_value`). A
new dentist would lose 20 % of the revenue:

.. code-block:: python

   >>> from investval.other_assets import key_person_value
   >>> from investval.tvm import growing_annuity_present_value
   >>> with_dentist = (500_000.0 - 300_000.0) * 1.03 * 0.60
   >>> without = (400_000.0 - 300_000.0) * 1.03 * 0.60
   >>> v_with = growing_annuity_present_value(with_dentist, 0.10, 0.03, 10)
   >>> v_without = growing_annuity_present_value(without, 0.10, 0.03, 10)
   >>> round(v_with), round(v_without)
   (850831, 425415)
   >>> key_person_value(v_with, v_without, relative=True)
   0.5

Half the value of the practice is the dentist.

Lutèce, a five-star Manhattan restaurant sold in 1994 (illustration 27.3),
earned $553,220 after taxes; growing 6 % for three years and 3 % after, at
the buyer's cost of capital of 11.85 % (0.9) + 9 % (1 - 0.4)(0.1) =
11.205 %, it is worth about $7.5 million. Two growth phases with all the
cash flow paid out are the two-stage model of
:func:`investval.dcf.ddm_two_stage` with a payout ratio of one:

.. code-block:: python

   >>> from investval.dcf import ddm_two_stage
   >>> k = wacc(capm_cost_of_equity(0.08, 0.70, 0.055), 0.09, 0.40, 0.10)
   >>> res = ddm_two_stage(
   ...     553_220.16, 0.06, 3, k, 0.03, payout_ratio=1.0, stable_payout_ratio=1.0
   ... )
   >>> round(res.terminal_value), round(res.value)
   (8271309, 7523614)

The book prints $7,524,559, discounting at the rounded 11.2 % while its
terminal value uses 11.205 %. How much of that is the chef, André Soltner?
Lower the covers served without him and value the restaurant again.

Copyrights, trademarks and licences
===================================

Exclusive rights are worth the cash flows they make possible, but only for
the life of the right (no terminal value), and net of the cost of
enforcing them - legal and monitoring costs, and the sales lost to
infringement that cannot be stopped. Cash flows of different risk can be
split and discounted at different rates
(:func:`investval.other_assets.split_cash_flow_value`). The copyright of
the book itself (illustration 27.4): $150,000 a year for three years and
$100,000 for two, of which 40 % comes from institutions with steady orders
(discounted at 7 %) and 60 % from the public (10 %):

.. code-block:: python

   >>> from investval.other_assets import split_cash_flow_value
   >>> res = split_cash_flow_value(
   ...     [150_000.0] * 3 + [100_000.0] * 2, [0.40, 0.60], [0.07, 0.10]
   ... )
   >>> res.component_values.round().tolist(), round(res.value)
   ([216494.0, 302053.0], 518547)

A multiple of the revenue or earnings the right brings in, taken from
sales of similar rights, is the relative-valuation alternative. A right
with a small chance of a big success (the first Harry Potter book) is worth
more than either: its value includes an option.

Assets without cash flows
=========================

Collectibles and art are valued on comparable sales: assemble similar
items, standardize their prices, and adjust for the differences
(:func:`investval.other_assets.comparable_sales_value` averages the sales in
the same condition or grade). Comparables are hard to find, markets are
illiquid and private, differences are often a matter of perception, fakes
abound, and prices hang on scarcity: one more Honus Wagner card found in an
attic moves the price of all of them. Eight eBay sales of a Ken Griffey Jr.
rookie card (problem 5 of the chapter) give $483.33 for a card in good
condition:

.. code-block:: python

   >>> from investval.other_assets import comparable_sales_value
   >>> prices = [800.0, 200.0, 550.0, 500.0, 850.0, 400.0, 350.0, 650.0]
   >>> condition = ["excellent", "poor", "good", "good", "excellent", "good",
   ...              "poor", "excellent"]
   >>> round(comparable_sales_value(prices, groups=condition, group="good"), 2)
   483.33

As an investment, art has earned less than stocks
(:func:`investval.other_assets.art_returns`, book table 27.1, Mei and Moses)
and has had a low correlation with them
(:func:`investval.other_assets.art_correlations`, table 27.2), which gives it
at most a small place in a diversified portfolio - and demands expertise and
high transaction costs. Regressions on the characteristics that drive
prices can work, as Orley Ashenfelter's model of wine prices on the weather
of the vintage shows (:class:`investval.real_estate.HedonicPriceRegression`
fits such a regression). Gold, the book adds, has no intrinsic value - it
generates no cash flows - only a relative value that rises when trust in
central banks and governments falls.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 27, "Valuing other assets".
