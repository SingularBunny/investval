.. _ug-multiples:

==================================
Relative valuation with multiples
==================================

A discounted cash flow model values an asset from its own cash flows,
growth and risk. Relative valuation values it from the prices of similar
assets: prices are scaled by a common measure - earnings, book value,
revenue or a measure specific to a sector - and the resulting *multiples*
are compared across firms. Most equity research reports and many
acquisition valuations are built this way, because a multiple needs fewer
explicit assumptions, is easy to explain and reflects the current mood of
the market. The same features make multiples easy to misuse: the
assumptions about growth, risk and cash flows are still there, only
implicit. Chapters 17 to 20 of the book give the tests that keep multiples
honest; the functions live in :mod:`investval.multiples`.

.. toctree::
   :maxdepth: 1

   multiples_earnings
   multiples_book_value
   multiples_revenue

The book organises the use of any multiple in four steps (ch. 17):

1. **Define it consistently and uniformly** - the numerator and the
   denominator measure the same claim, and the multiple is computed the
   same way for every firm.
2. **Describe its distribution** - what is a high, a low and a typical
   value across the sector and across the market.
3. **Analyse it** - which fundamentals drive it, and how a change in each
   moves it.
4. **Apply it** - choose comparable firms and control for the differences
   that remain between them.

Defining a multiple
===================

A multiple divides a value by a measure of the asset's scale. Equity
values (price per share, market capitalisation) go with equity measures
(earnings per share, net income, book value of equity); firm values go with
operating measures (operating income, EBITDA, revenue, invested capital).
The firm value of multiples is the *enterprise value*, the market value of
equity plus debt minus cash (:func:`~investval.multiples.enterprise_value`),
since the interest income on cash is not part of operating income:

.. code-block:: python

   >>> from investval.multiples import enterprise_value, is_consistent_multiple
   >>> enterprise_value(800.0, debt=300.0, cash=100.0)
   1000.0
   >>> is_consistent_multiple("enterprise_value", "ebitda")
   True
   >>> is_consistent_multiple("price", "ebitda")
   False

Price over EBITDA fails the consistency test: an equity value over an
operating measure makes highly levered firms look cheap. Uniformity is the
second test: if one firm's PE uses trailing earnings (the last four
quarters), every firm's must; current, trailing and forward (next year's)
earnings give systematically different PE ratios when earnings grow, and an
analyst can pick whichever supports the conclusion he wants. Differences in
accounting standards across markets make earnings and book values hard to
compare; revenues are less affected.

Describing the distribution
===========================

Multiples cannot be negative and have no upper limit, so their
distributions are skewed to the right: the mean is above the median, and a
few firms whose earnings have collapsed to a few cents carry PE ratios of
500 or 10,000. :func:`~investval.multiples.describe_multiples` reports the
mean, the median, the standard deviation, the skewness and the percentiles
the book suggests (10th, 25th, 75th and 90th). Trailing PE ratios of 16
beverage firms in 2001 (book illustration 17.1, average printed as 22.66):

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.multiples import describe_multiples
   >>> beverages = pd.DataFrame(
   ...     {
   ...         "pe": [29.18, 43.65, 24.31, 16.24, 21.76, 8.96, 8.94, 10.07,
   ...                23.02, 33.00, 44.33, 10.59, 25.19, 16.47, 37.14, 9.70],
   ...         "growth": [0.095, 0.155, 0.11, 0.075, 0.14, 0.035, 0.03, 0.115,
   ...                    0.10, 0.105, 0.19, 0.1713, 0.115, 0.14, 0.27, 0.17],
   ...         "standard_deviation": [
   ...             0.2058, 0.2188, 0.2292, 0.2366, 0.2408, 0.2470, 0.2574, 0.2943,
   ...             0.2952, 0.3135, 0.3551, 0.3958, 0.4426, 0.4584, 0.5134, 0.6245],
   ...     },
   ...     index=["Coca-Cola Bottling", "Molson", "Anheuser-Busch", "Corby",
   ...            "Chalone", "Andres Wines", "Todhunter", "Brown-Forman",
   ...            "Coors", "PepsiCo", "Coca-Cola", "Boston Beer", "Whitman",
   ...            "Mondavi", "Coca-Cola Enterprises", "Hansen Natural"],
   ... )
   >>> stats = describe_multiples(beverages["pe"])
   >>> round(stats.mean, 2), round(stats.median, 2), round(stats.skewness, 2)
   (22.66, 22.39, 0.52)

Firms whose multiple is not meaningful - a PE with negative earnings - are
excluded and counted in ``n_excluded``. Data services either drop outliers
or cap them at a fixed value; ``upper_limit`` with ``outliers="cap"`` or
``"drop"`` does the same. The firms that drop out of a PE sample are the
money losers, so the statistics of the rest are biased. One fix is to
compute the multiple of the aggregated group - total market value over
total earnings, losses included
(:func:`~investval.multiples.aggregate_multiple`):

.. code-block:: python

   >>> from investval.multiples import aggregate_multiple
   >>> aggregate_multiple([1000.0, 600.0, 400.0], [50.0, 40.0, -10.0])
   25.0

A firm with a missing value or metric is left out of both sums; a group in
which no firm has both is ``nan`` (missing), while a group whose total
metric is zero or negative goes through the ``invalid`` policy, since its
multiple is not meaningful. The columns of two DataFrames are separate
groups, matched by label.

The other fixes are to correct the average for the bias, or to use the
inverse multiple (earnings yield), which is defined for every firm; pass
``exclude_nonpositive=False`` to describe a quantity that can be negative.

Controlling for differences
===========================

No two firms are alike. The book's three ways to control for the
differences between a firm and its comparables, from the crudest to the
most systematic:

Subjective adjustment
    Compare the firm's multiple with the sector average and ask whether its
    growth, risk or cash flows explain the gap. A PE of 22 against a sector
    average of 15 may be justified by higher growth.

Modified multiple
    Divide the multiple by its most important driver. The PEG ratio is the
    PE divided by the expected growth rate in percent
    (:func:`~investval.multiples.peg_ratio`). The beverage sector's average
    PEG of 2.00 applied to the 3.5 % growth of Andres Wines gives a PE of
    7.00 (:func:`~investval.multiples.pe_from_peg`), below its actual 8.96:
    once growth is accounted for, the apparently cheap stock is expensive.

    .. code-block:: python

       >>> from investval.multiples import pe_from_peg, peg_ratio
       >>> round(float(peg_ratio(beverages["pe"], beverages["growth"]).mean()), 2)
       2.0
       >>> round(pe_from_peg(2.00, 0.035), 2)
       7.0

    The comparison assumes the firms are equally risky and that the PE
    rises linearly with growth; :ref:`ug-multiples-earnings` shows that it
    does not.

Sector and market regressions
    When firms differ on several fundamentals, regress the multiple on all
    of them across firms (:class:`~investval.multiples.MultiplesRegression`).
    The beverage firms differ in risk and growth (book illustration 17.2):

    .. code-block:: python

       >>> from investval.multiples import MultiplesRegression
       >>> est = MultiplesRegression().fit(
       ...     beverages[["standard_deviation", "growth"]], beverages["pe"]
       ... )
       >>> est.summary().round(2)
                           coefficient  standard_error  t_statistic  p_value
       intercept                 20.88            6.94         3.01     0.01
       standard_deviation       -63.98           24.32        -2.63     0.02
       growth                   183.24           50.11         3.66     0.00
       >>> round(est.r2_, 2)
       0.51

    The book prints :math:`PE = 20.87 - 63.98\,\sigma + 183.24\,g` with
    t-statistics 3.01, 2.63 and 3.66 and an R-squared of 51 %. The PE
    justified for Coca-Cola, with a standard deviation of 35.51 % and
    expected growth of 19 %, is about 33, against an actual 44.33:

    .. code-block:: python

       >>> round(est.predict({"standard_deviation": 0.3551, "growth": 0.19}), 2)
       32.97
       >>> table = est.mispricing(beverages[["standard_deviation", "growth"]],
       ...                        beverages["pe"])
       >>> table.loc["Coca-Cola"].round(2)
       actual                 44.33
       predicted              32.97
       difference             11.36
       relative_difference     0.34
       Name: Coca-Cola, dtype: float64

    :meth:`~investval.multiples.MultiplesRegression.predict` and
    :meth:`~investval.multiples.MultiplesRegression.mispricing` accept the
    fundamentals in the same forms: a DataFrame (columns picked by name), a
    mapping or a row of such a table for one firm, or plain arrays (columns
    in the order of the fit). The mispricing table keeps the firm labels of
    the fundamentals, or else those of the multiples.

    Run over all firms in the market instead of one sector, the same
    regression is a *market regression*: it measures from market data how
    much higher growth or risk is worth, allows comparisons for firms in
    sectors with few peers, and tells whether a whole sector is cheap or
    expensive relative to the market.

Pitfalls the book warns about:

* a regression on a handful of firms is fragile - a few outliers move the
  coefficients;
* the fundamentals are correlated with each other (high-growth firms tend
  to be risky and pay out little), which makes individual coefficients
  unreliable;
* the relation is rarely linear; transforming a variable (the logarithm of
  growth) often gives better-behaved residuals;
* market regressions change from year to year, so published coefficients
  describe the market at their date only.

The regressions printed in chapters 17 to 20 are available by name
(:func:`~investval.multiples.published_regressions`,
:func:`~investval.multiples.published_regression`) and can be evaluated for
any firm with :func:`~investval.multiples.predicted_multiple`; each comes
with its sample, date, source page and notes on the book's misprints.

Numbers, arrays, Series and tables
==================================

Every formula of the subpackage is vectorised. Numbers give a number;
arrays broadcast against each other with NumPy rules, so a column of costs
of equity against a row of growth rates gives a sensitivity table; pandas
inputs give pandas results that keep their labels and are paired by label,
never by position:

* two Series are aligned on their index, as in pandas arithmetic;
* next to a DataFrame, a Series labels its columns (a growth rate per firm
  when the columns are firms), or its rows when it is indexed by the row
  labels of the table (a rate per scenario);
* an array next to pandas inputs must broadcast to their shape and takes
  their labels. A 2-D grid next to a Series has no labels for its second
  axis, so it raises ``ValueError`` naming both inputs: pass a DataFrame,
  or plain arrays for every input.

.. code-block:: python

   >>> import numpy as np
   >>> from investval.multiples import pe_stable
   >>> pe_stable(0.6, np.array([[0.08], [0.10]]), np.array([0.02, 0.03])).round(2)
   array([[10.2 , 12.36],
          [ 7.65,  8.83]])
   >>> payout = pd.DataFrame(
   ...     {"A": [0.5, 0.6], "B": [0.4, 0.3]}, index=["base", "bull"]
   ... )
   >>> growth = pd.Series({"B": 0.04, "A": 0.02})
   >>> pe_stable(payout, 0.09, growth).round(2)
            A     B
   base  7.29  8.32
   bull  8.74  6.24

Where the functions are
=======================

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Step
     - Functions
   * - Definitions
     - :func:`~investval.multiples.enterprise_value`,
       :func:`~investval.multiples.is_consistent_multiple`,
       :func:`~investval.multiples.ev_to_ebitda_cross_holdings`,
       :func:`~investval.multiples.adjusted_book_value_of_equity`,
       :func:`~investval.multiples.pe_before_rd`
   * - Distribution
     - :func:`~investval.multiples.describe_multiples`,
       :func:`~investval.multiples.aggregate_multiple`,
       :func:`~investval.multiples.market_multiple_statistics`,
       :func:`~investval.multiples.price_of_growth_us`
   * - Fundamentals
     - ``pe_*``, ``peg_*``, ``pbv_*``, ``ps_*``, ``ev_to_sales_*``,
       ``ev_to_invested_capital_*``, ``ev_to_ebitda_stable`` and its
       variants (:ref:`ug-multiples-earnings`,
       :ref:`ug-multiples-book-value`, :ref:`ug-multiples-revenue`),
       :func:`~investval.multiples.brand_value`,
       :func:`~investval.multiples.tobins_q`
   * - Comparing firms
     - :func:`~investval.multiples.peg_ratio`,
       :func:`~investval.multiples.pe_from_peg`,
       :func:`~investval.multiples.relative_multiple`,
       :func:`~investval.multiples.companion_variable`,
       :func:`~investval.multiples.mismatch_quadrant`,
       :class:`~investval.multiples.MultiplesRegression`,
       :func:`~investval.multiples.predicted_multiple`
   * - Special cases
     - :func:`~investval.multiples.value_from_future_multiple`,
       :func:`~investval.multiples.value_per_unit`,
       :func:`~investval.multiples.subscriber_value`,
       :func:`~investval.multiples.subscriber_base_value`

Reconciling relative and intrinsic value
========================================

The two approaches usually give different values because they make
different assumptions about markets. A discounted cash flow valuation
assumes markets make mistakes, possibly about whole sectors, and correct
them over time; relative valuation assumes the market is right on average
across the comparable firms even if it misprices individual ones. A stock
can therefore be overvalued on a discounted cash flow basis and cheap
relative to its sector, when the whole sector is overvalued.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 17, "Relative valuation: first principles".
