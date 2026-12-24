.. _ug-ratio-study:

=======================================
Ratio studies: is a valuation any good?
=======================================

.. note::

   *An addition to the book.* *Investment Valuation* values one asset at a
   time. This page and :mod:`investval.ratio_study` follow the mass
   appraisal practice of the International Association of Assessing
   Officers (IAAO), *Standard on Ratio Studies*, editions of April 2013
   and September 2026
   (https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf).

A valuation procedure - an assessor's roll, an automated valuation model,
a comparable-sales estimate
(:func:`~investval.real_estate.comparable_property_value`) - produces
numbers that look equally precise whether they are good or bad. The way to
find out is to apply the procedure to objects that later sold and compare.
A *ratio study* divides each estimate :math:`A_i` by the sale price
:math:`S_i` and studies the ratios :math:`r_i = A_i / S_i`: their level,
their spread, and whether they drift with value. The IAAO standard defines
the measures and publishes thresholds of acceptable quality, so the answer
is a verdict rather than a correlation that nobody knows how to read.

Compare with *facts*: sale prices, closed auctions, signed leases. A ratio
to asking prices measures how much two guesses agree, not how accurate
either of them is.

The measures
============

Level
   The median ratio :math:`\tilde r`. The target is 1.00; 0.90 to 1.10 is
   acceptable for every class of property. The mean ratio and the weighted
   mean ratio :math:`\sum A_i / \sum S_i` are reported beside it.

Uniformity
   The coefficient of dispersion, the average absolute deviation from the
   median in percent of the median,
   :math:`COD = 100\,\overline{|r_i - \tilde r|}/\tilde r`. What is
   acceptable depends on the market: 5-15 for residential property,
   4-10 for newer, homogeneous areas, 10-25 for commercial property
   (Table 11.1 of the 2026 edition, in
   :data:`~investval.ratio_study.COD_RANGES`). A COD *below* the range
   is a warning too: estimates that track the prices of the objects that
   sold too closely suggest sales chasing.

Vertical equity
   Are cheap and expensive objects estimated at the same level? The
   price-related differential :math:`PRD = \bar r / (\sum A_i/\sum S_i)`
   exceeds 1 when cheap objects are estimated relatively high
   (regressivity); 0.98 to 1.03 is acceptable. The coefficient of
   price-related bias (PRB) is the slope of
   :math:`(r_i - \tilde r)/\tilde r` on
   :math:`\log_2\big(\tfrac12 S_i + \tfrac12 A_i/\tilde r\big)`: by how
   much the ratio changes when value doubles. Negative is regressive,
   positive progressive; within :math:`\pm 0.05` is good.

Shares within tolerance
   The share of estimates within :math:`\pm 10\%` and :math:`\pm 20\%` of
   the price, :math:`|r_i - 1| \le tol` - measured from the price, not
   from the median. The European AVM standards quote these most often; they
   answer an owner's question (how likely is it that *my* estimate is
   close) that COD and PRB, which describe the whole sample, do not.

A worked example
================

The 2013 standard illustrates the PRB on 25 sales (Appendix D, Table D-1)
and prints a median ratio of 0.910, a COD of 7.5, a PRD of 1.027 and a PRB
of -0.120 with a 95 % interval of -0.172 to -0.067.
:func:`~investval.ratio_study.ratio_study` reproduces them (the default
minimum of 30 sales is lowered to show the published figures):

.. code-block:: python

   >>> from investval.ratio_study import ratio_study
   >>> av = [116_700, 130_300, 130_200, 145_500, 134_100, 153_900, 143_400,
   ...       156_900, 169_000, 149_200, 160_100, 191_400, 177_200, 205_500,
   ...       206_500, 243_800, 211_600, 242_500, 258_400, 265_900, 305_700,
   ...       291_600, 312_800, 352_200, 354_900]
   >>> sp = [114_500, 121_000, 133_900, 139_000, 145_000, 156_500, 161_100,
   ...       169_500, 175_000, 181_000, 188_900, 205_000, 216_150, 219_000,
   ...       235_000, 249_000, 258_900, 263_000, 305_900, 312_500, 336_000,
   ...       360_000, 399_900, 418_500, 459_000]
   >>> res = ratio_study(av, sp, min_sample=20, cod_range=(5.0, 15.0))
   >>> round(res.median_ratio, 3), round(res.cod, 1), round(res.prd, 3)
   (0.91, 7.5, 1.027)
   >>> round(res.prb, 3), round(res.prb_lower, 3), round(res.prb_upper, 3)
   (-0.12, -0.172, -0.067)
   >>> res.level_verdict, res.cod_verdict, res.prd_verdict, res.prb_verdict
   ('acceptable', 'acceptable', 'acceptable', 'watch')
   >>> res.bias_direction
   'regressive'

Reading it: the level and the uniformity pass. The PRB says that the ratio
falls by 12 % each time value doubles. Its interval lies wholly below
-0.05, so a bias above 5 % is established, but it reaches above -0.10, so
the 2013 rule does not prove the bias unacceptable: ``"watch"``. The PRD,
inside its range, does not contradict the PRB, so the side is named:
cheap objects are estimated relatively high.

Verdicts and the two editions
=============================

Every threshold is a parameter, with the published value as its default
(:func:`~investval.ratio_study.level_verdict`,
:func:`~investval.ratio_study.cod_verdict`,
:func:`~investval.ratio_study.prd_verdict`,
:func:`~investval.ratio_study.prb_verdict`). Verdicts are
``"acceptable"``, ``"watch"`` or ``"unacceptable"``. The standard asks for
statistical proof before calling a result non-compliant, so an estimate
outside its range whose confidence interval reaches back inside is
``"watch"``, not ``"unacceptable"``.

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Measure
     - 2013 edition (defaults)
     - September 2026 edition
   * - Level
     - 0.90-1.10
     - 0.90-1.10
   * - COD
     - by class
     - by class, Table 11.1 (:data:`~investval.ratio_study.COD_RANGES`)
   * - PRD
     - 0.98-1.03
     - 0.98-1.03; to be retired in the next edition
   * - PRB
     - good within :math:`\pm 0.05`; unacceptable when the 95 % interval
       lies outside :math:`\pm 0.10`
     - good within :math:`\pm 0.05`
   * - Confidence
     - 95 %
     - 90 % two-tailed

To follow the 2026 edition pass ``confidence=0.90`` and
``prb_unacceptable=0.05``. The 2026 edition also introduces the Vertical
Equity Indicator (the difference between the median ratios of the lowest
and highest value groups), now its preferred measure; it is not
implemented here.

For a class the standard does not list there is no COD range, and no COD
verdict (``cod_range=None``, the default): borrowing the range of a
similar class would pass an assumption off as a standard. Below
``min_sample`` usable sales (30 by default) :func:`ratio_study` refuses to
compute under the default ``invalid="raise"`` policy and returns ``nan``
measures under ``"nan"`` (:func:`investval.set_config`). On two dozen
sales the median and the slope rest on a handful of transactions; the
refusal means "collect more sales", not "switch to a measure that has
enough data".

Bias or noise?
==============

Vertical equity tests have a trap the standard describes in section 8.2.
The market value is unknown, and every proxy for it carries error. The
sale price is in the denominator of the ratio: an object that happened to
sell high has a high price *and* a low ratio, so regressing the ratio on
the price makes even an unbiased estimate look regressive. Regressing on
the estimate makes it look progressive. The IAAO proxy, half price and
half estimate, offsets the two only partly, and the PRD - a comparison of
the mean ratio with a price-weighted mean - leans towards regressivity.
With a noisy estimate, PRD and PRB can point in opposite directions.

An unbiased estimate with a 30 % error, compared with prices that carry a
30 % error of their own:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.ratio_study import vertical_bias
   >>> rng = np.random.default_rng(0)
   >>> value = np.exp(rng.normal(15.0, 0.5, 500))
   >>> estimate = value * np.exp(rng.normal(0.0, 0.3, 500))
   >>> price = value * np.exp(rng.normal(0.0, 0.3, 500))
   >>> res = ratio_study(estimate, price)
   >>> round(res.prd, 3), res.prd_verdict, round(res.prb, 3), res.prb_verdict
   (1.102, 'unacceptable', -0.014, 'acceptable')
   >>> vb = vertical_bias(estimate, price)
   >>> vb.slopes[["prb", "lower", "upper"]].round(3)
                prb  lower  upper
   proxy
   price    -0.205 -0.249 -0.160
   estimate  0.176  0.129  0.223
   iaao     -0.014 -0.066  0.039
   >>> vb.measures_disagree, vb.direction
   (True, 'undetermined')

The PRD fails, the slopes on price and on estimate point in opposite
directions, and the data establish only that the estimates are noisy.
:func:`~investval.ratio_study.bias_direction` applies the same reasoning to
a PRD and a PRB alone: when PRD says regressive and PRB progressive (or
the reverse), it returns ``"undetermined"`` instead of naming a side.

The way out the standard recommends is an *independent* value measure -
an earlier price of the same object, a value from a separate model -
whose error is unrelated to either side of the ratio. Here is an estimate
that really is regressive (it moves only 70 % of the way with value),
with an earlier listing price of each object as the independent measure:

.. code-block:: python

   >>> rng = np.random.default_rng(2)
   >>> log_value = rng.normal(15.0, 0.5, 600)
   >>> value = np.exp(log_value)
   >>> estimate = np.exp(15.0 + 0.7 * (log_value - 15.0) + rng.normal(0.0, 0.2, 600))
   >>> price = value * np.exp(rng.normal(0.0, 0.2, 600))
   >>> earlier = value * np.exp(rng.normal(0.0, 0.2, 600))
   >>> vb = vertical_bias(estimate, price, value=earlier)
   >>> vb.slopes[["prb", "lower", "upper"]].round(3)
                prb  lower  upper
   proxy
   price    -0.280 -0.307 -0.252
   estimate -0.038 -0.085  0.009
   iaao     -0.212 -0.251 -0.174
   value    -0.182 -0.214 -0.150
   >>> vb.direction
   'regressive'

Objects of one building, one street, one auction lot are not independent
observations, and the regression's standard error is then too small.
:func:`~investval.ratio_study.price_related_bias` with ``groups`` computes
the interval by a cluster bootstrap that resamples whole groups:

.. code-block:: python

   >>> from investval.ratio_study import price_related_bias
   >>> buildings = np.repeat(np.arange(120), 5)
   >>> pb = price_related_bias(estimate, price, value=earlier, groups=buildings,
   ...                         random_state=0)
   >>> round(pb.prb, 3), round(pb.lower, 3), round(pb.upper, 3), pb.method
   (-0.182, -0.217, -0.148, 'cluster bootstrap')

An independent measure is only as independent as its construction: a
cadastral value modelled from the same listings as the estimate may share
its errors. Check the correlation of the two residuals against the price
before trusting the direction it gives.

Pitfalls
========

* **The sample.** A ratio study measures the objects that sold. If those
  are not representative of the objects you value (only the cheap ones
  sell at auction, say), the measures describe the wrong population.
* **Asking prices are not facts.** Compare with transaction prices; a
  study against listings measures agreement, not accuracy.
* **Thresholds from your own past.** A threshold derived from an earlier
  measurement of the same procedure is a memory of what happened once, not
  a standard. Use the published ones, or say plainly that a threshold is
  your own.
* **A low COD is not automatically good.** Below the range of its class it
  points at sales chasing or overfitting.

References
==========

* International Association of Assessing Officers, *Standard on Ratio
  Studies*, approved April 2013, section 9 and Appendix D.
* International Association of Assessing Officers, *Standard on Ratio
  Studies*, approved September 2026, sections 7, 8 and 11, Appendices A,
  D-F, https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf
* R. J. Gloudemans, "The Coefficient of Price-Related Bias: A Measure of
  Vertical Equity", *Fair & Equitable* 9(8), 2011, pp. 3-8.
* J. M. Clapp, "A New Test for Equitable Real Estate Tax Assessment",
  *Journal of Real Estate Finance and Economics* 3, 1990, pp. 233-249.
* European AVM Alliance, *European Standards for Statistical Valuation
  Methods*, 3rd ed. (2022), section 5.2,
  https://www.europeanavmalliance.org/files/eaa/Downloads/EAA_Standards_3rd_Edition.pdf
