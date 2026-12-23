.. _ug-multiples-book-value:

=================================================
Book value multiples: PBV, EV/invested capital, Q
=================================================

The price-to-book ratio (PBV) compares the market value of equity with its
accounting value. Investors have long used it as a measure of cheapness -
Benjamin Graham bought stocks below two-thirds of book value - because
book value is stable, defined for most firms (including those with losses)
and easy to compare. Chapter 19 of the book shows that the PBV is driven by
the return on equity (ROE) more than by anything else, and extends the
analysis to the firm-value version, enterprise value over invested
capital, and to Tobin's Q. The functions live in
:mod:`investval.multiples`.

Definition
==========

PBV is the price per share over book value of equity per share, or market
value of equity over book value of equity. Book value excludes preferred
stock, and it is distorted by the firm's history: acquisitions add
goodwill, and buybacks shrink book value. A firm with a market value of 100
and a book value of 50 (PBV 2) that borrows 25 to buy back stock is left
with 75 and 25 - a PBV of 3 although nothing else changed (ch. 19).
:func:`~investval.multiples.adjusted_book_value_of_equity` removes goodwill
and adds back the buybacks:

.. code-block:: python

   >>> from investval.multiples import adjusted_book_value_of_equity
   >>> 75 / adjusted_book_value_of_equity(25.0, buybacks=25.0)
   1.5

In January 2011 the average PBV of US firms was 4.59 and the median 1.79;
843 of 5,928 firms had negative book value and no meaningful PBV.

What a PBV should be
====================

With the return on equity defined as next year's earnings over current
book value, :math:`ROE = EPS_1 / BV_0`, the Gordon model divided by book
value gives (:func:`~investval.multiples.pbv_stable`)

.. math::

   \frac{P_0}{BV_0} = \frac{ROE \times \text{payout ratio}}{k_e - g_n}
                    = \frac{ROE - g_n}{k_e - g_n},

the second form when the payout ratio is :math:`1 - g_n / ROE`, the one
stable growth allows. A firm trades above book value exactly when its ROE
exceeds its cost of equity :math:`k_e`. Vodafone in 2010 (book illustration
19.1): ROE 8.77 %, payout 55.82 %, growth 3.88 %, cost of equity 9 % - the
stock should trade a little below book. Jenapharm (illustration 19.2),
whose expected ROE of 15.5 % exceeds its 11.375 % cost of equity, should
trade at 1.65 times its DM 58 million of book value:

.. code-block:: python

   >>> from investval.multiples import pbv_stable
   >>> round(pbv_stable(0.0877, 0.09, 0.0388, payout_ratio=0.5582), 2)
   0.96
   >>> pbv = pbv_stable(9 / 58, 0.11375, 0.05)
   >>> round(pbv, 2), round(58 * pbv, 1)
   (1.65, 95.7)

The book's formula uses the ROE on next year's earnings (``forward=True``,
the default); ``forward=False`` takes the ROE on current earnings, which
adds a factor :math:`1 + g_n`.

High-growth firms
-----------------

Writing current earnings as book value times ROE in the two-stage dividend
model gives the two-stage PE times the ROE
(:func:`~investval.multiples.pbv_two_stage`); the payout ratio defaults to
:math:`1 - g / ROE`. A firm with a 25 % ROE growing 20 % a year for five
years and then 8 % with a 68 % payout, at an 11.5 % cost of equity, should
trade at 7.89 times book (illustration 19.3). If its ROE falls to 12 %,
growth falls to 9.6 %, the stable payout to :math:`1 - 8/12`, and the PBV to
1.25 (illustration 19.5): the spread between ROE and the cost of equity
drives the multiple.

.. code-block:: python

   >>> from investval.multiples import pbv_two_stage
   >>> round(pbv_two_stage(0.25, 0.20, 5, 0.115, 0.08, stable_payout_ratio=0.68), 2)
   7.89
   >>> round(pbv_two_stage(0.12, 0.096, 5, 0.115, 0.08, stable_roe=0.12), 2)
   1.25

For firms that pay out less than they can afford, replace the payout ratio
by FCFE over net income (the *potential payout*). Nestlé (illustration
19.4): ROE 21.35 %, potential payout 62.83 %, growth 7.94 % for five years
at a 6.9 % cost of equity, then 2.5 % growth with a 10 % ROE:

.. code-block:: python

   >>> round(pbv_two_stage(0.2135, 0.0794, 5, 0.069, 0.025, payout_ratio=0.6283,
   ...                     stable_roe=0.10), 2)
   4.61

Note that the current ROE multiplies both stages; the stable ROE enters
only through the stable payout ratio.

Looking for undervalued stocks
==============================

Since ROE drives the PBV, the screen that makes sense is low PBV *with* high
ROE. :func:`~investval.multiples.mismatch_quadrant` places firms in the
matrix of a multiple against its companion variable
(:func:`~investval.multiples.companion_variable`); the book draws the lines
at typical values of the group, and the cost of equity is a natural line
for the ROE:

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.multiples import mismatch_quadrant
   >>> pbv = pd.Series({"A": 0.8, "B": 3.0, "C": 2.5, "D": 1.0})
   >>> roe = pd.Series({"A": 0.18, "B": 0.06, "C": 0.20, "D": 0.05})
   >>> mismatch_quadrant(pbv, roe, multiple_cutoff=2.0, fundamental_cutoff=0.10)
   A                        undervalued
   B                         overvalued
   C    high multiple, high fundamental
   D      low multiple, low fundamental
   dtype: object

A regression of PBV on ROE across the firms of a sector
(:class:`~investval.multiples.MultiplesRegression`, see :ref:`ug-multiples`)
also says how much the multiple should differ; for 23 integrated oil
companies in September 2000 the book finds :math:`PBV = 1.04 + 10.24\,ROE`
with an R-squared of 49 % (illustration 19.6). The market regression of all
US firms in January 2011 adds payout, beta and growth; Coca-Cola, with a
30 % ROE, a 50 % payout, a beta of 0.90 and 10 % growth, should trade at
4.87 times book, close to its actual 4.83 (illustration 19.7):

.. code-block:: python

   >>> from investval.multiples import published_regression
   >>> reg = published_regression("pbv_us_2011")
   >>> reg.coefficients.round(2).to_dict()
   {'intercept': -0.06, 'roe': 11.58, 'payout_ratio': 0.61, 'beta': 0.29, 'growth': 8.85}
   >>> round(reg.predict(roe=0.30, payout_ratio=0.50, beta=0.90, growth=0.10), 3)
   4.865

The matrix and the regression both use current ROE, while the multiple
reflects expected ROE; the book suggests averaging the ROE of recent years
or moving it towards the industry average. Studies of investment
strategies (Fama and French; Capaul, Rowley and Sharpe) found that low-PBV
stocks earned higher returns, though low PBV may also proxy for risk.

Enterprise value to invested capital
====================================

The firm-value counterpart divides the market value of debt and equity
minus cash by invested capital, the book value of debt and equity minus
cash; define debt and cash the same way in both. With the return on capital
(ROC) defined as next year's after-tax operating income over invested
capital, the stable firm valuation model gives
(:func:`~investval.multiples.ev_to_invested_capital_stable`)

.. math::

   \frac{EV_0}{IC_0} = \frac{ROC \times (1 - RIR)}{k_c - g_n}
                     = \frac{ROC - g_n}{k_c - g_n},

where RIR is the reinvestment rate, :math:`g_n / ROC` in stable growth. A
firm is worth more than the capital invested in it exactly when it earns
more than its cost of capital :math:`k_c`, which is why the matrix of this
multiple against ROC minus the cost of capital (an economic value added
measure) identifies mispriced firms. A two-stage version
(:func:`~investval.multiples.ev_to_invested_capital_two_stage`) handles
high growth:

.. code-block:: python

   >>> from investval.multiples import (ev_to_invested_capital_stable,
   ...                                  ev_to_invested_capital_two_stage)
   >>> round(ev_to_invested_capital_stable(0.12, 0.10, 0.04), 4)
   1.3333
   >>> round(ev_to_invested_capital_two_stage(0.15, 0.12, 10, 0.10, 0.04,
   ...                                        stable_roc=0.12,
   ...                                        stable_cost_of_capital=0.09), 2)
   2.82

The value-to-book-capital ratio is more robust than the PBV for firms with
high or changing leverage and for firms with negative book equity. The US
market regression of January 2011 is available as
``published_regression("ev_to_invested_capital_us_2011")``.

Tobin's Q
=========

Tobin's Q divides the market value of the assets by their replacement cost
(:func:`~investval.multiples.tobins_q`). Unlike book value, replacement
cost is not distorted by inflation or by technology that makes assets
cheaper to replace, but it is hard to estimate except for mature firms
whose assets are mostly in place (book value adjusted for inflation is the
usual proxy; the book value of total assets, a common shortcut, is biased).
A Q below one means the assets earn less than their cost of capital; such
firms are more likely to be acquired and restructured.

.. code-block:: python

   >>> from investval.multiples import tobins_q
   >>> tobins_q(1200.0, 1000.0)
   1.2

Pitfalls
========

* Book value depends on accounting choices and history (acquisitions,
  buybacks, write-offs, capitalised R&D); adjust it consistently across
  firms.
* A low PBV is not cheap when the ROE is low: compare the PBV with the ROE
  (or the multiple the fundamentals justify).
* The ROE that matters is the expected one; current ROE can be temporarily
  high or low.
* The PBV is meaningless for firms with negative book value; use value to
  book capital or another multiple.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 19, "Book value multiples".
