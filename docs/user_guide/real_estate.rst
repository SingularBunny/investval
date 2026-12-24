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

Size: the price-to-area elasticity
----------------------------------

*An addition to the book.* The price per square foot assumes that price
is proportional to area. For small units - parking spaces, storage
units, studio flats - it usually is not: a space twice as large sells for
less than twice as much. Then dividing by area overvalues a property
larger than its comparables and undervalues a smaller one, and comparing
whole units errs the other way. The elasticity :math:`\beta`, the slope of
log price on log area (the log-linear hedonic regression of S. Rosen,
"Hedonic Prices and Implicit Markets", *Journal of Political Economy*,
1974, https://doi.org/10.1086/260169), measures where the market lies
between the two: 1 is price proportional to area, 0 is area that does not
matter (:func:`investval.real_estate.price_area_elasticity`). Estimate it
on many sales of one property type, not on a handful of comparables:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.real_estate import price_area_elasticity
   >>> rng = np.random.default_rng(7)
   >>> areas = rng.uniform(10.0, 30.0, 400)
   >>> prices = 1.5e6 * (areas / 14.0) ** 0.4 * np.exp(rng.normal(0.0, 0.15, 400))
   >>> fit = price_area_elasticity(prices, areas)
   >>> round(fit.elasticity, 2), round(fit.standard_error, 2)
   (0.4, 0.02)

``area_elasticity`` of :func:`investval.real_estate.comparable_property_value`
then scales each comparable's price to the subject's area,
:math:`P_i (S / S_i)^\beta`, before averaging. With :math:`\beta = 1` it is
the price per square foot; with 0.4 a 24 m² space compared with spaces of
12-20 m² is worth a quarter less than the price per square metre says:

.. code-block:: python

   >>> spaces = pd.DataFrame(
   ...     {"price": [1.9e6, 2.0e6, 2.1e6, 2.2e6, 2.3e6],
   ...      "area": [12.0, 13.0, 14.0, 16.0, 20.0]}
   ... )
   >>> res = comparable_property_value(spaces, 24.0, area_elasticity=0.4)
   >>> round(res.value_from_area), round(res.value_size_adjusted)
   (3430462, 2545914)

Two pitfalls. Listings priced mechanically at one rate per unit of area
(a developer's whole building, a public auction) have an elasticity of 1
and pull the estimate up: remove them before estimating. And an estimate
below 0 or above 1 points at a mixed sample (several property types, or
data errors) rather than a market fact.

The median comparable and its stability
---------------------------------------

*An addition to the book.* With asking prices and other noisy samples the
median of the comparables resists outliers better than their average.
:func:`investval.real_estate.comparable_median_value` scales the
(optionally weighted) median price from the median area to the subject's:
:math:`\tilde P (S / \tilde S)^\beta`. The median has its own failure: when
the comparables form two groups at different price levels, it sits at the
edge of one group and jumps to the other when a single comparable is
dropped. The jackknife (B. Efron, *The Jackknife, the Bootstrap and Other
Resampling Plans*, SIAM, 1982, https://doi.org/10.1137/1.9781611970319)
measures it: the value is recomputed with each comparable left out, and
the largest relative change is ``jackknife_shift``:

.. code-block:: python

   >>> from investval.real_estate import comparable_median_value
   >>> res = comparable_median_value(spaces, 24.0, area_elasticity=0.4)
   >>> round(res.value), round(res.jackknife_shift, 3), res.stable
   (2605269, 0.019, True)
   >>> two_groups = pd.DataFrame(
   ...     {"price": [1.0e6, 1.05e6, 1.1e6, 2.0e6, 2.1e6, 2.2e6], "area": [14.0] * 6}
   ... )
   >>> shaky = comparable_median_value(two_groups, 14.0)
   >>> shaky.value, round(shaky.jackknife_shift, 3), shaky.stable
   (1100000.0, 0.818, False)

Dropping one of the cheap spaces moves the median from 1.1 to 2.0
million: the value rests on the boundary between two groups, and
``shaky.shifts`` names the comparables it depends on. A value is
``stable`` when the shift does not exceed ``max_shift``. Its default,
0.20, is the maintainers' choice rather than a standard: it equals the
:math:`\pm 20\,\%` band a backtest of such estimates used to count an
estimate as accurate, it was fixed before the test, and estimates beyond
it fell within the band markedly less often. Set it to the accuracy band
of your own backtest. The shift is a sensitivity check, not a variance:
the jackknife is known to estimate the variance of a median badly.

``unit_price`` chooses how the comparables are combined. The default,
``"median_price"``, scales the median price from the median area, as
above. ``"median_ratio"`` adjusts each comparable first and takes the
median of :math:`P_i / S_i^\beta`, the price per scaled area, times
:math:`S^\beta` (with :math:`\beta = 1`, the median price per square
metre times the area). The two agree when every area is the same or
:math:`\beta = 0`; otherwise they can differ, and :func:`~investval.real_estate.comparable_backtest` with each rule
shows which reproduces your market better:

.. code-block:: python

   >>> mixed = pd.DataFrame(
   ...     {"price": [1.2e6, 2.4e6, 1.5e6, 2.0e6, 1.8e6],
   ...      "area": [10.0, 14.0, 18.0, 22.0, 30.0]}
   ... )
   >>> scaled = comparable_median_value(mixed, 24.0)
   >>> per_m2 = comparable_median_value(mixed, 24.0, unit_price="median_ratio")
   >>> round(scaled.value), round(per_m2.median_unit_price), round(per_m2.value)
   (2400000, 90909, 2181818)

The median price of 1.8 million at the median area of 18 square metres
gives 100,000 a square metre; the median of the five prices per square
metre is 90,909, the price level of the 22 m\ :sup:`2` unit.

Choosing the comparables: the building first, then a radius
-----------------------------------------------------------

*An addition to the book.* Which comparables enter the median matters as
much as how they are averaged. A neighbourhood median answers "what do
units around here cost", not "what do units in this building cost". The
two agree on average and differ exactly where the building differs from
its neighbourhood, which is where a valuation is needed most. The Fannie
Mae Selling Guide (B4-1.3-08, "Comparable Sales",
https://selling-guide.fanniemae.com/sel/b4-1.3-08/comparable-sales) asks
for at least three comparables, from the subject's own project when
possible, and for an explanation when the search goes beyond it.
:func:`investval.real_estate.select_comparables` applies that rule
mechanically:

1. at least ``min_same_building`` (default 3) candidates in the subject's
   building: they are the comparables, basis ``"same_building"``;
2. otherwise a circle of ``initial_radius``, widened by
   ``radius_multiplier`` (default 1.5) up to ``max_radius`` until it holds
   ``min_comparables`` (default 5), basis ``"radius"``;
3. fewer than that within the largest circle: basis ``"insufficient"``.

``initial_radius`` has no default, because a sensible start depends on how
dense the market is. The two in the subject's building below are too few,
so the circle grows from 500 m through 750 m to 1,125 m, the first rung
that holds five:

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.real_estate import adaptive_comparable_value, select_comparables
   >>> candidates = pd.DataFrame(
   ...     {
   ...         "price": [1.50e6, 1.55e6, 2.05e6, 2.10e6, 1.20e6, 1.25e6, 1.20e6, 1.30e6],
   ...         "area": [14.0, 15.0, 14.0, 15.0, 14.0, 15.0, 14.0, 16.0],
   ...         "distance": [0.0, 0.0, 150.0, 220.0, 900.0, 1000.0, 1050.0, 1400.0],
   ...         "same_building": [True, True] + [False] * 6,
   ...     }
   ... )
   >>> sel = select_comparables(candidates, initial_radius=500.0)
   >>> sel.basis, sel.radius, sel.n_comparables
   ('radius', 1125.0, 7)

:func:`investval.real_estate.adaptive_comparable_value` selects and values
in one step (with :func:`~investval.real_estate.comparable_median_value`)
and keeps the basis, the radius and the jackknife stability next to the
value:

.. code-block:: python

   >>> res = adaptive_comparable_value(candidates, 14.0, initial_radius=500.0)
   >>> res.value, res.basis, res.n_comparables, res.stable
   (1500000.0, 'radius', 7, True)

Store the basis with the value: a user should be able to tell an estimate
from the subject's building from an estimate from its neighbourhood.

**Weighting by distance.** In a circle, the far comparables count as much
as the near ones, so the estimate is pulled towards the middle of the
neighbourhood: expensive units are undervalued and cheap ones overvalued,
the regressivity a ratio study measures
(:func:`investval.ratio_study.ratio_study`).
``distance_weighting=True`` weighs the comparables with the Gaussian kernel
of geographically weighted regression, :math:`w = \exp(-d^2 / 2h^2)`
(C. Brunsdon, A. S. Fotheringham and M. E. Charlton, *Geographical
Analysis* 28(4), 1996, https://doi.org/10.1111/j.1538-4632.1996.tb00936.x;
:func:`investval.real_estate.gaussian_distance_weights`). The bandwidth
:math:`h` is half the radius at which the search stopped
(``bandwidth_ratio=0.5``), so the kernel widens with the circle and a
sparse area does not end up resting on its single nearest comparable:

.. code-block:: python

   >>> weighted = adaptive_comparable_value(
   ...     candidates, 14.0, initial_radius=500.0, distance_weighting=True
   ... )
   >>> weighted.value, weighted.comparables["weight"].round(2).tolist()
   (1550000.0, [1.0, 1.0, 0.97, 0.93, 0.28, 0.21, 0.18])

Weighting is off by default. In a backtest of asking prices it reduced the
regressivity of neighbourhood estimates for sale prices but did not help
measurably for rents. Turn it on only after a backtest of your own data
shows it helps. Comparables from the subject's building are never
weighted.

.. warning::

   Two refinements that look obvious did not improve the hit share in the
   backtest of a market of parking spaces these functions were first built
   for, and are deliberately not offered here:

   * **comparables of the same sub-type only** (underground, multi-level or
     surface parking): restricting the circle to the subject's sub-type did
     not help for rents or for sales, the interval of the difference covered
     zero in both, and a sub-type multiplier on the price did not help
     either;
   * **one value per building** in place of unstable medians: it lowered
     the hit share.

   Measure such a refinement with
   :func:`~investval.real_estate.comparable_backtest` on your own
   market before adopting it; the stability flag of
   :func:`~investval.real_estate.comparable_median_value` is the safer way to
   mark a shaky median.

Testing the choice: a backtest in time order
--------------------------------------------

*An addition to the book.* A listing that leaves the market is a test case
with a known answer, its last price.
:func:`investval.real_estate.comparable_backtest` values every removed
listing from the other listings that were on the market at some time
while it was. A listing that appeared after the removal is never used, so
the estimate cannot see the future: this is time-series cross-validation
(R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and
Practice*, 3rd ed., sec. 5.10, https://otexts.com/fpp3/tscv.html). The
result is the share of estimates within ``tolerance`` (default
:math:`\pm 20\,\%`, the wider of the two bands of the European AVM
Alliance standards that :func:`~investval.ratio_study.ratio_study` also
reports) **by basis**. Columns are named by arguments; ``geographic=True``
reads latitude and longitude in degrees and measures metres.

A synthetic market of 40 buildings on a 300 m grid, each with its own
price level, and 200 listings over ten months:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.real_estate import comparable_backtest
   >>> rng = np.random.default_rng(0)
   >>> n = 200
   >>> building = rng.integers(0, 40, n)
   >>> x = building % 8 * 300.0 + rng.normal(0, 20, n)
   >>> y = building // 8 * 300.0 + rng.normal(0, 20, n)
   >>> level = 1.0e6 * (1.0 + 0.5 * np.sin(building))
   >>> price = level * rng.lognormal(0.0, 0.08, n)
   >>> start = pd.Timestamp("2026-01-01") + pd.to_timedelta(
   ...     rng.integers(0, 300, n), unit="D"
   ... )
   >>> end = start + pd.to_timedelta(rng.integers(10, 90, n), unit="D")
   >>> listings = pd.DataFrame(
   ...     {
   ...         "price": price,
   ...         "building": building,
   ...         "x": x,
   ...         "y": y,
   ...         "start": start,
   ...         "end": end,
   ...         "removed": end < pd.Timestamp("2026-10-01"),
   ...     }
   ... )
   >>> res = comparable_backtest(listings, initial_radius=300.0, area_elasticity=0.0)
   >>> res.n_estimates.to_dict()
   {'same_building': 40, 'radius': 106, 'insufficient': 0}
   >>> res.hit_share.round(2).to_dict()
   {'same_building': 0.92, 'radius': 0.4, 'insufficient': nan}

The two bases differ by a factor of two, and an average over both would
describe neither. Report the accuracy of the basis a value was made on.
``res.estimates`` holds every estimate with its basis, radius and
stability. Pass ``estimates["estimate"]`` and ``estimates["actual"]`` to
:func:`~investval.ratio_study.ratio_study` for the IAAO measures. Pitfalls:

* the last asking price is not a transaction price, so the backtest
  measures how well the method reproduces asking prices;
* the same unit listed again is the answer in disguise:
  ``exclude_relistings`` (on by default) drops comparables in the same
  building with the same price and area;
* filter the listings (property type, kind of deal, plausible prices)
  before the backtest, because they define the market;
* ``area_elasticity=0`` compares whole units (a rent per parking space),
  1 compares per unit of area; ``area_tolerance`` keeps only comparables
  of similar size.

Undeveloped land
================

Land bought to be resold pays nothing while it is held and costs property
taxes every year, so its price has to rise by the cost of capital plus the
property tax rate just to break even: 12 % a year at a 10 % cost of capital
and a 2 % tax (:func:`investval.real_estate.land_breakeven_appreciation`,
:func:`investval.real_estate.land_holding_npv`). Land can also be valued as
an option to develop it (ch. 28, :mod:`investval.options`): when land prices
are volatile, buying can pay even when expected appreciation falls short.

The most to pay: reservation price and break-even appreciation
==============================================================

*An addition to the book.* A buyer at an auction needs one number: the
highest price at which the purchase still earns the return they require.
Buy at :math:`P`, receive the cash flow :math:`A` (after expenses and
taxes, growing at :math:`g_A`) for :math:`n` years, resell at
:math:`P (1 + g)^n`; the price at which this earns exactly :math:`r` is

.. math::

   P = \frac{A \, a(r, n, g_A)}{1 - \left(\frac{1 + g}{1 + r}\right)^n},
   \qquad a(r, n, g_A) = \sum_{t=1}^{n} \left(\frac{1 + g_A}{1 + r}\right)^t .

It is the book's discounted cash flow value (ch. 26) with the resale
value tied to the price paid. The International Valuation Standards call
it *investment value* or *worth* (IVS 104, "Bases of Value",
https://www.ivsc.org/standards/): the value to a particular investor, which
depends on their required return and beliefs about growth, not a market
value. Two buyers have two reservation prices, and the difference between
worth and price is the reason to trade.

A property bringing 10,000 a year, held ten years by an investor who
requires 10 % and expects prices to rise 3 % a year
(:func:`investval.real_estate.reservation_price`):

.. code-block:: python

   >>> from investval import tvm
   >>> from investval.real_estate import breakeven_appreciation, reservation_price
   >>> price = reservation_price(10_000.0, 0.10, 0.03, 10)
   >>> round(price)
   127517
   >>> flows = [-price] + [10_000.0] * 9 + [10_000.0 + price * 1.03**10]
   >>> round(tvm.irr(flows), 6)
   0.1

At that price the internal rate of return is exactly the required 10 %;
paying more earns less. With no appreciation the price is the perpetuity
:math:`A / r` = 100,000 whatever the horizon, and income and price growing
at the same rate give the growing perpetuity :math:`A (1 + g) / (r - g)`.

The inverse question needs no forecast at all: at a given price, how fast
must the price rise for the purchase to earn :math:`r`
(:func:`investval.real_estate.breakeven_appreciation`)? Bought at 150,000,
the same property needs 4.35 % a year:

.. code-block:: python

   >>> res = breakeven_appreciation(150_000.0, 10_000.0, 0.10, 10)
   >>> round(res.appreciation, 4), res.income_covers
   (0.0435, False)
   >>> round(res.breakeven_resale_value)
   229687

Read it as a threshold: buy if you believe prices will rise faster. When
the income alone earns the required return, ``income_covers`` is True and
``appreciation`` is ``nan`` - no growth is needed, which is a different
answer from invalid inputs (``nan`` with ``income_covers`` False).

Pitfalls:

* use the cash flow after expenses, maintenance and taxes; income before
  taxes promises a return that will not be earned;
* appreciation at or above the required return makes any price
  acceptable, so the function refuses it (``ValueError``, or ``nan`` with
  ``iv.set_config(invalid="nan")``): the growth assumption, not the
  arithmetic, is at fault;
* ``income_growth`` defaults to zero, which errs on the side of paying
  less;
* the horizon is a parameter with no default: a flip lasts months, a hold
  decades.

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
