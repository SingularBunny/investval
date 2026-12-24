.. _ug-property:

=====================
Valuing real estate
=====================

Real estate analysts have long used their own valuation methods, arguing
that property is too different from stocks for the models of finance.
Chapter 26 of the book takes the opposite view: a property, like any asset
that generates cash flows, is worth the present value of those cash flows
at a rate that reflects their risk. What differs is practice. The cash
flows are rents net of vacancies, operating expenses and capital
maintenance; the discount rate is hard to measure because single
properties rarely trade; a building wears out although its land does not;
and appraisers lean on capitalization rates and comparable sales. The
functions live in :mod:`investval.real_estate`.

The discount rate
=================

If the marginal buyer is diversified - a corporation, a real estate
investment trust (REIT), a partnership with many investors - the risk that
matters is market risk, measured by the beta of the property class:
regress an index of the class on the market, use the betas of REITs in the
same sector, or the betas of the businesses that rent the space (retailers
for a shopping centre). Lever that beta at the debt ratio of the deal and
compute the cost of equity and the cost of capital
(:func:`investval.real_estate.property_cost_of_capital`). Measure the debt
ratio on the *value* of the property, not its cost: $3 million borrowed to
build a $4 million building that will be worth $5 million is 60 % debt,
not 75 %.

For 711 Third Avenue in New York (book illustration 26.1) the unlevered
beta of office REITs is 0.62; the buyer, a corporation with a 38 % tax
rate, borrows 60 % of the value at 6.5 %; the risk-free rate is 5.4 % and
the risk premium 4 %:

.. code-block:: python

   >>> from investval.real_estate import property_cost_of_capital
   >>> rates = property_cost_of_capital(0.62, 0.60, 0.38, 0.054, 0.04, 0.065)
   >>> round(rates.levered_beta, 4), round(rates.cost_of_equity, 4)
   (1.1966, 0.1019)
   >>> round(rates.cost_of_capital, 4)
   0.0649

An investor who holds mostly real estate is not diversified and should
scale the beta up to a *total beta*, the market beta divided by the
correlation of the investor's portfolio with the market
(``correlation_with_market``): a class beta of 0.40 and a correlation of
0.5 give 0.80. Illiquidity can be handled the same way as for private
firms, with a discount on the value (ch. 24). The pre-tax cost of debt
can come from the loan's terms or from a synthetic rating based on the
property's coverage of its interest before depreciation
(:func:`investval.real_estate.property_interest_coverage` with
:func:`investval.cost_of_capital.synthetic_default_spread`).

Surveys of investors' required returns and capitalization rates are an
alternative; the book is sceptical: surveys give a range of answers without
saying whose counts, they sidestep risk rather than measure it, and they
cannot anticipate a change in leverage the way a model can.

Cash flows
==========

Revenue is rent on the space let, after losses to tenants who do not pay,
plus other income and the expenses recovered from tenants
(:func:`investval.real_estate.effective_gross_income`). Operating expenses -
property taxes, ground rent, insurance, maintenance, management - leave
net operating income (NOI). The cash flow before debt payments is NOI less
taxes on NOI after depreciation, less capital maintenance
(:func:`investval.real_estate.property_fcff`); the cash flow to the equity
investor also pays interest and principal
(:func:`investval.real_estate.property_fcfe`).

711 Third Avenue has 528,357 rentable square feet, 95 % let next year,
rising half a point a year to 97 %; last year's rent was $28.07 a foot,
growing 3 % a year; 2.5 % of rent is lost to bad tenants; a garage brings
$800,000; property taxes of $5.24 a foot grow 4 % for five years; ground
rent is $1.5 million; other costs of $6.50 a foot grow 3 % and 10 % of them
are recovered from tenants; management costs $300,000; depreciation is $2
million and capital maintenance $1.5 million growing 3 %:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.real_estate import effective_gross_income, property_fcff
   >>> sqft, t = 528_357.0, np.arange(1, 6)
   >>> occupancy = np.array([0.95, 0.955, 0.96, 0.965, 0.97])
   >>> other_costs = 6.50 * sqft * 1.03**t
   >>> revenue = effective_gross_income(
   ...     sqft, occupancy, 28.07 * 1.03**t, credit_loss_rate=0.025,
   ...     other_income=800_000.0 * 1.03**t, reimbursements=0.10 * other_costs,
   ... )
   >>> costs = 5.24 * sqft * 1.04**t + 1_500_000.0 + other_costs + 300_000.0 * 1.03**t
   >>> noi = revenue - costs
   >>> fcff = property_fcff(noi, 2_000_000.0, 1_500_000.0 * 1.03**t, 0.38)
   >>> fcff.round().tolist()
   [3617845.0, 3761185.0, 3909538.0, 4063068.0, 4221946.0]

Terminal value and the discounted cash flow value
=================================================

Three ways to close the forecast (ch. 26):

1. grow today's value at inflation (:func:`investval.tvm.future_value`:
   $10 million at 3 % for 10 years is $13.44 million) - but this assumes
   the current value is right;
2. let the last cash flow grow forever, which requires spending enough on
   maintenance to keep the building up;
3. capitalize the income at a cap rate, as appraisers do.

:func:`investval.real_estate.property_dcf` discounts the cash flows and
takes any of the last two (``stable_growth`` with an optional
``terminal_cash_flow``, or ``exit_capitalization_rate`` with
``terminal_income``), or a terminal value given directly. From year 6,
every item of 711 Third Avenue grows 3 % and maintenance equals
depreciation, so the year-6 cash flow is $4,079,682:

.. code-block:: python

   >>> from investval.real_estate import property_dcf
   >>> building = property_dcf(
   ...     fcff, rates.cost_of_capital, stable_growth=0.03, terminal_cash_flow=4_079_682.37
   ... )
   >>> round(building.terminal_value / 1e6, 2), round(building.value / 1e6, 2)
   (116.81, 101.48)
   >>> round(building.terminal_capitalization_rate, 4)
   0.0349

The building is worth $101.48 million. (The book's table prints the
terminal value as $166.81 million and the last present value as $90.93
million, both misprints: the five present values add to $101.48 million
only with $88.37 million.)

Rents arrive through the year, and ``mid_year=True`` discounts the
forecast cash flows from the middle of each year. The terminal value is
not moved: the perpetuity (or the cap rate) values the later cash flows as
end-of-year flows, and it is discounted from the end of year 5, as in
:func:`investval.dcf.discount_cash_flows`. If those later cash flows also
arrive through the year, multiply the terminal value by
:math:`(1 + r)^{1/2}` and pass it as ``terminal_value``.

To value the equity stake, discount the cash flows to equity at the cost of
equity and subtract the debt from the terminal value. With an interest-only
loan of 60 % of $101.48 million at 6.5 % the stake is worth $39.83 million
(illustration 26.2):

.. code-block:: python

   >>> from investval.real_estate import property_fcfe
   >>> debt = 0.60 * building.value
   >>> fcfe = property_fcfe(noi, 0.065 * debt, 2_000_000.0, 1_500_000.0 * 1.03**t, 0.38)
   >>> equity = property_dcf(
   ...     fcfe, rates.cost_of_equity, terminal_value=building.terminal_value - debt
   ... )
   >>> round(equity.value / 1e6, 2), round((equity.value + debt) / 1e6, 2)
   (39.83, 100.72)

The two approaches differ ($100.72 against $101.48 million) because the
constant 60 % debt ratio in the cost of capital implies borrowing more as
the building's value grows; the tax benefits of that extra debt are in the
building's value but not in cash flows to equity that keep the debt
unchanged.

Capitalization rates
====================

A cap rate is operating income divided by value
(:func:`investval.real_estate.capitalization_rate`), the inverse of a
value-to-income multiple. It can come from recent sales of similar
properties, from surveys, or from a discounted cash flow model: if income
equals cash flow and grows at *g* forever, the cap rate for this year's
income is :math:`(r - g)/(1 + g)`, and for next year's income :math:`r - g`
(:func:`investval.real_estate.implied_capitalization_rate`). At a 13 % cost
of capital and 3 % growth that is 9.71 % (printed 9.70 %) and 10 %, and
capitalizing $1.2 million of income either way gives $12.36 million
(:func:`investval.real_estate.direct_capitalization_value`):

.. code-block:: python

   >>> from investval.real_estate import (
   ...     direct_capitalization_value, implied_capitalization_rate,
   ... )
   >>> current = implied_capitalization_rate(0.13, 0.03)
   >>> round(current, 4), implied_capitalization_rate(0.13, 0.03, income="next")
   (0.0971, 0.1)
   >>> round(direct_capitalization_value(1.2, current), 2)
   12.36

The appraiser who sold 711 Third Avenue valued it at $70 million: pre-tax
cash flows, an 11.5 % discount rate from a private survey and a 9 % exit
cap rate on year-5 income. Pre-tax cash flows ignore the value of the tax
deductions of depreciation and interest, and survey rates are hard to
defend when the buyer is a corporation with diversified investors.

Comparable properties
=====================

Properties can also be priced from recent sales of similar ones, with the
price standardized by size (price per square foot), by occupancy, by
operating income or by gross income
(:func:`investval.real_estate.comparable_property_value`). This works
better for real estate than for stocks: buildings in one neighbourhood
share growth and risk more closely than firms in one industry. Eight
Manhattan office buildings sold for $211.61 a square foot on average, at
96.13 % occupancy, and four of them at 13.34 times their operating income
(illustration 26.3):

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.real_estate import comparable_property_value
   >>> comps = pd.DataFrame(
   ...     {
   ...         "price": [182e6, 95e6, 70.06e6, 154.5e6, 172e6, 118e6, 59e6, 141e6],
   ...         "area": [560_000, 456_007, 310_000, 838_680, 874_434, 507_178,
   ...                  580_000, 646_000],
   ...         "occupancy": [0.99, 0.95, 0.97, 0.96, 0.97, 0.95, 0.95, 0.95],
   ...         "noi_per_sqft": [26.98, np.nan, 17.6, np.nan, np.nan, 16.52, np.nan, 15.17],
   ...     }
   ... )
   >>> comps["net_operating_income"] = comps["noi_per_sqft"] * comps["area"]
   >>> res = comparable_property_value(
   ...     comps, sqft, occupancy=0.95, net_operating_income=6.107e6
   ... )
   >>> round(res.price_per_area, 2), round(res.price_to_income, 2)
   (211.61, 13.34)
   >>> [round(v / 1e6, 3) for v in (res.value_from_area, res.value_occupancy_adjusted,
   ...                               res.value_from_income)]
   [111.807, 110.498, 81.465]

Which value to use depends on *why* 711 Third Avenue earns less per foot
than its neighbours: weak management can be fixed by a buyer (pay closer to
$111 million), a worse location or building cannot (pay closer to $81
million).

A comparable that loses money has no meaningful price-to-income multiple.
The function leaves it out of the average (its multiple is ``nan`` in
``res.comparables``), as the book drops firms with negative earnings from
averages of multiples (ch. 17). The average then speaks for the profitable
comparables only; when many comparables lose money, the price per square
foot is the safer measure.

A regression extends the comparison to several characteristics at once
(:class:`investval.real_estate.HedonicPriceRegression`). Regressing the
price per square foot of the eight buildings on their occupancy gives
:math:`-2535.50 + 2857.86 \times \text{occupancy}` with an :math:`R^2` of
46 %, and $179.46 a foot, $94.82 million, for 711 Third Avenue
(illustration 26.4); with eight observations and occupancies so close
together, more buildings and more characteristics (age, for one) would be
needed to trust it:

.. code-block:: python

   >>> from investval.real_estate import HedonicPriceRegression
   >>> est = HedonicPriceRegression().fit(comps[["occupancy"]], comps["price"] / comps["area"])
   >>> round(est.intercept_, 2), round(float(est.coef_[0]), 2), round(est.r2_, 2)
   (-2535.5, 2857.86, 0.46)
   >>> price = est.predict(pd.DataFrame({"occupancy": [0.95]})).iloc[0]
   >>> round(float(price), 2), round(float(price) * sqft / 1e6, 2)
   (179.46, 94.82)

Undeveloped land
================

Land bought to be resold pays nothing while it is held and costs property
taxes every year, so its price has to rise by the cost of capital plus the
property tax rate just to break even: 12 % a year at a 10 % cost of capital
and a 2 % tax (:func:`investval.real_estate.land_breakeven_appreciation`,
:func:`investval.real_estate.land_holding_npv`). Land can also be valued as
an option to develop it (ch. 28, :mod:`investval.options`): when land prices
are volatile, buying can pay even when expected appreciation falls short.

Real estate businesses
======================

Firms that manage, build, develop or invest in properties are valued like
other firms, on their ability to earn excess returns. Their legal form
matters: REITs and master limited partnerships are taxed only at the
investors' level, so their valuations use a zero tax rate
(:func:`investval.real_estate.real_estate_tax_rate`) - depreciation and
interest still save taxes, but for the investors. A REIT must pay out 95 %
of its taxable income (the rule when the book was written), so without new
capital it grows slowly however well it is run: the growth from retained
earnings is 5 % of its return on equity
(:func:`investval.growth.fundamental_growth_eps`).

Reference tables
================

:func:`investval.real_estate.asset_class_returns` (book table 26.1) holds
the returns of stocks, bonds, REITs, commercial and residential real estate
and farmland; :func:`investval.real_estate.asset_class_correlations` (table
26.2) their correlations in 1947-1982. Appraisal-based indices are smoothed,
which understates their risk; REITs behave more like stocks; and as real
estate has been securitized its correlation with financial assets has risen,
so the old advice to diversify into real estate may no longer hold. As
printed, table 26.2 is not a valid correlation matrix (one eigenvalue is
negative, about -0.04): read it pair by pair, and replace it with the
nearest valid correlation matrix before computing portfolio variances.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 26, "Valuing real estate".
