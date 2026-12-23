.. _ug-multiples-earnings:

=========================================
Earnings multiples: PE, PEG and EV/EBITDA
=========================================

The price-earnings ratio (PE) - the price of a share divided by its
earnings per share (EPS) - is the most widely used and most widely misused
multiple. Chapter 18 of the book shows what drives it, how to compare it
across firms and markets, and how its relatives work: the PEG ratio (PE
over growth), the relative PE (PE over the market's PE) and the firm-value
multiple of operating earnings, enterprise value over EBITDA (earnings
before interest, taxes, depreciation and amortisation). The functions live
in :mod:`investval.multiples`.

Definitions
===========

The numerator is usually today's price; the denominator can be the EPS of
the last financial year (*current* PE), of the last four quarters
(*trailing* PE) or the forecast for next year (*forward* PE), on primary or
fully diluted shares. When earnings grow, current PE > trailing PE >
forward PE, so the same firm looks expensive or cheap depending on the
choice; use one definition for every firm. US firms in January 2011
(table 18.1 of the book):

.. code-block:: python

   >>> from investval.multiples import market_multiple_statistics
   >>> table = market_multiple_statistics().set_index(["multiple", "market"])
   >>> table.loc[[("pe_current", "US"), ("pe_trailing", "US"), ("pe_forward", "US")],
   ...           ["mean", "median", "percentile_25", "percentile_75"]]
                     mean  median  percentile_25  percentile_75
   multiple    market
   pe_current  US     49.82   19.50          12.38          33.44
   pe_trailing US     38.19   17.79          11.99          28.02
   pe_forward  US     21.40   16.16          12.44          22.13

Means are pulled far above medians by firms whose earnings collapsed to a
few cents; see :ref:`ug-multiples` for describing your own sample.

What a PE should be
===================

Divide a dividend discount model by EPS and the PE appears as a function of
the payout ratio, growth and the cost of equity :math:`k_e` (the return
stockholders require). For a firm in stable growth (Gordon model,
:func:`~investval.multiples.pe_stable`):

.. math::

   \frac{P_0}{EPS_0} = \frac{\text{payout ratio} \times (1 + g_n)}{k_e - g_n},
   \qquad
   \frac{P_0}{EPS_1} = \frac{\text{payout ratio}}{k_e - g_n}.

The market's PE should therefore rise when interest rates fall. With a
payout of 50 %, nominal growth of inflation plus real growth, and a cost of
equity of the Treasury bond rate plus a 5.5 % premium, a market moves from
a PE of 6.35 to 10.65 when the bond rate falls from 11 % to 6 % (book
illustration 18.3):

.. code-block:: python

   >>> from investval.multiples import pe_stable
   >>> round(pe_stable(0.5, 0.11 + 0.055, 0.05 + 0.03), 2)
   6.35
   >>> round(pe_stable(0.5, 0.06 + 0.055, 0.04 + 0.025), 2)
   10.65

Writing the payout as :math:`1 - g / ROE` shows that growth raises the PE
only when the return on equity exceeds the cost of equity.

High-growth firms
-----------------

For a firm growing at *g* for *n* years and then at :math:`g_n` forever, a
two-stage model gives (:func:`~investval.multiples.pe_two_stage`)

.. math::

   \frac{P_0}{EPS_0} =
   \frac{\Pi (1 + g)\left[1 - \frac{(1 + g)^n}{(1 + k_{e,hg})^n}\right]}{k_{e,hg} - g}
   + \frac{\Pi_n (1 + g)^n (1 + g_n)}{(k_{e,st} - g_n)(1 + k_{e,hg})^n},

with payout ratios :math:`\Pi` and :math:`\Pi_n` in the two stages. A firm
growing 25 % a year for five years with a 20 % payout, then 8 % with a 50 %
payout, at a cost of equity of 11.5 % (book illustration 18.1), and Procter
& Gamble in May 2011 (illustration 18.2), whose stable payout follows from a
12 % return on equity:

.. code-block:: python

   >>> from investval.multiples import pe_two_stage
   >>> round(pe_two_stage(0.25, 5, 0.115, 0.08, payout_ratio=0.20,
   ...                    stable_payout_ratio=0.50), 2)
   28.75
   >>> pe = pe_two_stage(0.10, 5, 0.08, 0.03, payout_ratio=0.50, stable_roe=0.12,
   ...                   stable_cost_of_equity=0.085)
   >>> round(pe, 2), round(pe * 3.82, 2)
   (18.04, 68.9)

P&G should trade at 18 times earnings, $68.90 a share, the value of the
dividend discount model of :ref:`ug-ddm`. Because the functions broadcast,
a grid of growth rates against risk-free rates reproduces the book's
figure 18.3 - PE ratios are far more sensitive to growth when interest
rates are low:

.. code-block:: python

   >>> import numpy as np
   >>> growth = np.array([0.05, 0.15, 0.25])
   >>> riskfree = np.array([[0.04], [0.06], [0.08]])
   >>> pe_two_stage(growth, 5, riskfree + 0.055, 0.08, payout_ratio=0.2,
   ...              stable_payout_ratio=0.5).round(1)
   array([[30.1, 47.2, 71.3],
          [12.3, 19.1, 28.7],
          [ 7.4, 11.5, 17.3]])

The PEG ratio
=============

The PEG ratio divides the PE by the expected growth rate *in percent*
(:func:`~investval.multiples.peg_ratio`), a growth-adjusted PE that analysts
use to compare firms with different growth. Growth and PE must be measured
consistently: a forward PE divided by growth that includes next year counts
that growth twice. A share at $30 with EPS of $1.50 this year and $3.00 next
year, then 5 % growth, grows 19.44 % a year over five years (book, ch. 18):

.. code-block:: python

   >>> from investval.growth import compound_growth_rate
   >>> from investval.multiples import peg_ratio
   >>> g = compound_growth_rate(1.50, 3.00 * 1.05**4, 5)
   >>> round(g, 4), round(peg_ratio(30 / 1.50, g), 2), round(peg_ratio(30 / 3.00, g), 2)
   (0.1944, 1.03, 0.51)

The first PEG is consistent; the second makes the stock look twice as
cheap. Dividing the two-stage PE by growth gives the PEG the fundamentals
justify (:func:`~investval.multiples.peg_two_stage`); for the firm of
illustration 18.1 it is 1.15 (illustration 18.10). Growth does not drop out:
as growth rises the PEG first falls and then rises, it falls with risk and
interest rates and rises with the payout, so a low PEG is not a sign of
cheapness unless the firms are alike in everything else.

.. code-block:: python

   >>> from investval.multiples import peg_two_stage
   >>> peg_two_stage(np.array([0.05, 0.25, 0.50]), 5, 0.115, 0.08, payout_ratio=0.20,
   ...               stable_payout_ratio=0.50).round(2)
   array([2.45, 1.15, 1.41])

Relative PE
===========

A firm's PE divided by the PE of its market
(:func:`~investval.multiples.relative_multiple`) removes the market level
and allows comparisons over time and across markets. Toyota's PE of 26.10
against the Japanese market's 17.5, and Ford's 7.87 against 19.16 for the
US (book illustration 18.12, May 2011):

.. code-block:: python

   >>> from investval.multiples import relative_multiple
   >>> relative_multiple(np.array([26.10, 7.87]), np.array([17.5, 19.16])).round(2)
   array([1.49, 0.41])

The fundamentals of the relative PE are the ratio of two two-stage PEs:
relative growth, relative risk and relative return on equity.

Comparing PE ratios across firms and markets
============================================

Comparing PE ratios directly ignores differences in growth, risk and
payout. The book's remedy is a regression across firms or markets
(:class:`~investval.multiples.MultiplesRegression`). Emerging markets at the
end of 2000 (illustration 18.7): PE against the interest rate, expected
real growth and a country risk score (0 safest, 100 riskiest):

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.multiples import MultiplesRegression
   >>> markets = pd.DataFrame(
   ...     {
   ...         "pe": [14, 21, 25, 20, 17, 15, 14, 19, 14, 15, 15, 24, 21, 21, 12, 20],
   ...         "interest_rate": [0.18, 0.14, 0.095, 0.08, 0.1148, 0.21, 0.0567, 0.115,
   ...                           0.19, 0.18, 0.17, 0.065, 0.10, 0.1275, 0.25, 0.15],
   ...         "real_growth": [0.025, 0.048, 0.055, 0.06, 0.042, 0.04, 0.03, 0.055,
   ...                         0.03, 0.049, 0.038, 0.052, 0.048, 0.055, 0.02, 0.035],
   ...         "country_risk": [45, 35, 15, 15, 25, 50, 40, 30, 45, 50, 45, 5, 25,
   ...                          25, 35, 45],
   ...     },
   ...     index=["Argentina", "Brazil", "Chile", "Hong Kong", "India", "Indonesia",
   ...            "Malaysia", "Mexico", "Pakistan", "Peru", "Philippines",
   ...            "Singapore", "South Korea", "Thailand", "Turkey", "Venezuela"],
   ... )
   >>> X = markets[["interest_rate", "real_growth", "country_risk"]]
   >>> est = MultiplesRegression().fit(X, markets["pe"])
   >>> est.coef_.round(3)
   interest_rate     -7.938
   real_growth      154.399
   country_risk      -0.112
   Name: coef, dtype: float64
   >>> round(est.r2_, 2), round(est.predict(X.loc["Turkey"]), 3)
   (0.74, 13.354)

Turkey, at a PE of 12 against a predicted 13.35, is slightly cheap. The
regressions the book prints are also available by name
(:func:`~investval.multiples.published_regressions`). The market regression
of all US firms in January 2011 gives Procter & Gamble a PE of 9.46 (beta
0.90, payout 50 %, growth 10 %):

.. code-block:: python

   >>> from investval.multiples import predicted_multiple
   >>> round(predicted_multiple("pe_us_2011", growth=0.10, beta=0.90,
   ...                          payout_ratio=0.50), 2)
   9.45

The book's illustration 18.9 prints 22.50 here, after flipping the sign of
the intercept and pairing the coefficients with the wrong variables; with
the printed regression P&G, at a PE of 18, is expensive relative to the
market. Market regressions have low R-squared for PE ratios (20 %),
coefficients that change from year to year
(:func:`~investval.multiples.price_of_growth_us`) and correlated
fundamentals; use them with care.

Other PE variants
=================

Firms with losses today can be compared on the price over earnings
expected several years out - but only with comparables measured the same
way - or valued from a multiple applied to those future earnings and
discounted back (:func:`~investval.multiples.value_from_future_multiple`).
Firms with large research expenses look expensive on reported earnings;
:func:`~investval.multiples.pe_before_rd` adds R&D back (and, for the
complete adjustment, subtracts the amortisation of capitalised R&D).
Amylin Pharmaceuticals at $13.28 in May 2011 had a forward PE of 10.62 on
its 2016 EPS of $1.25, and earned about $0.15 a share before R&D
(illustration 18.13):

.. code-block:: python

   >>> from investval.multiples import pe_before_rd
   >>> round(13.28 / 1.25, 2), round(pe_before_rd(13.28, -1.05, 1.20), 2)
   (10.62, 88.53)

Enterprise value to EBITDA
==========================

EV/EBITDA relates the market value of the operating assets - equity plus
debt minus cash (:func:`~investval.multiples.enterprise_value`) - to
operating earnings before depreciation. It can be computed for firms with
losses, is not affected by leverage or depreciation methods, and suits
capital-intensive businesses. Holdings in other firms distort it: a
consolidated subsidiary contributes 100 % of its EBITDA but only the
parent's share of its value, a minority holding the reverse.
:func:`~investval.multiples.ev_to_ebitda_cross_holdings` returns the
reported multiple and three consistent corrections. Segovia (book
illustration 18.14) owns 51 % of Seville Television and 15 % of
LatinWorks:

.. code-block:: python

   >>> from investval.multiples import ev_to_ebitda_cross_holdings
   >>> res = ev_to_ebitda_cross_holdings(
   ...     1529.0, 500.0, 0.0, 500.0,
   ...     majority_stake=0.51, majority_equity_value=459.0, majority_debt=150.0,
   ...     majority_ebitda=180.0, minority_stake=0.15, minority_equity_value=370.25,
   ...     minority_debt=100.0, minority_ebitda=120.0,
   ... )
   >>> [round(x, 2) for x in (res.consolidated, res.parent_only, res.proportional,
   ...                        res.consolidated_adjusted)]
   [4.06, 4.97, 4.58, 4.4]

Compare the parent-only multiple with the parent's sector, the proportional
one with firms holding similar stakes, the adjusted consolidated one with
the subsidiary's sector. (The book prints 5.7, 4.37 and 4.21 for the last
three; see the notes of the function for the arithmetic and consistency
errors behind them.)

What EV/EBITDA should be
------------------------

In stable growth, the free cash flow to the firm is
:math:`EBITDA (1 - t) - DA (1 - t) - \text{reinvestment}`, so
(:func:`~investval.multiples.ev_to_ebitda_stable`)

.. math::

   \frac{EV_0}{EBITDA_1} = \frac{(1 - t) - \frac{DA}{EBITDA}(1 - t)
   - \frac{\text{Reinvestment}}{EBITDA}}{k_c - g_n}:

the multiple falls with the tax rate, the share of depreciation, the
reinvestment needed for growth and the cost of capital :math:`k_c`, and
rises with growth. Castillo Cable (illustration 18.15) - tax rate 36 %,
capital expenditure 45 % and depreciation 20 % of EBITDA, 5 % growth, 10 %
cost of capital:

.. code-block:: python

   >>> from investval.multiples import ev_to_ebitda_stable
   >>> round(ev_to_ebitda_stable(0.36, 0.20, 0.10, 0.05,
   ...                           reinvestment_to_ebitda=0.45 - 0.20), 2)
   5.24
   >>> ev_to_ebitda_stable(np.array([0.0, 0.25, 0.50]), 0.20, 0.10, 0.05,
   ...                     reinvestment_to_ebitda=0.25).round(2)
   array([11.,  7.,  3.])

The book derives the multiple on next year's EBITDA (``forward=True``, the
default); pass ``forward=False`` for current EBITDA. Its variants
:func:`~investval.multiples.ev_to_ebit_stable`,
:func:`~investval.multiples.ev_to_after_tax_ebit_stable` and
:func:`~investval.multiples.ev_to_fcff_stable` depend on fewer drivers:
reinvestment does not affect EV/FCFF, and taxes affect only EV/EBIT.

Pitfalls
========

* A low PE, PEG or EV/EBITDA is not a bargain until growth, risk and cash
  flows are controlled for; compare with the multiple the fundamentals
  justify.
* Keep the PE and the growth rate on the same basis, and the same
  definition for every firm.
* Means of multiples are dominated by outliers, and samples exclude firms
  with negative earnings; prefer medians and look at the whole distribution.
* Market regressions describe the market at their date only, and their
  coefficients are imprecise when the fundamentals are correlated.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 18, "Earnings multiples".
