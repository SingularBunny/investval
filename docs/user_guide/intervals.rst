.. _ug-intervals:

==================================
Prediction intervals for estimates
==================================

.. note::

   *An addition to the book.* This page and :mod:`investval.intervals`
   follow split conformal prediction (V. Vovk, A. Gammerman and G.
   Shafer, *Algorithmic Learning in a Random World*, 2005,
   https://doi.org/10.1007/b106715; J. Lei et al., "Distribution-Free
   Predictive Inference for Regression", *JASA* 2018,
   https://doi.org/10.1080/01621459.2017.1307116) and the interval score
   of R. L. Winkler (*JASA* 1972,
   https://doi.org/10.1080/01621459.1972.10481224).

An estimate of a rent or a price is a point; the person who acts on it
needs a range. "80 000 a month" means one thing if the rent will almost
surely land between 75 000 and 85 000 and another if anything from 50 000
to 120 000 is plausible. A ratio study (:doc:`ratio_study`) says how good
the estimates are on average; an interval says how far *this* estimate may
be off.

The idea
========

Take a calibration set of objects whose outcome is known and that were not
used to build the estimator. Compute each one's error on the log scale,
:math:`e_i = \ln(\text{actual}_i / \text{estimate}_i)` - valuation errors
are proportional to the value, and on the log scale a +20 % and a -17 %
miss weigh the same. Sort the :math:`n` errors. With
:math:`k = \lfloor (\alpha/2)(n+1) \rfloor`, the :math:`k`-th smallest
and the :math:`k`-th largest error bound an interval

.. math::

   \big[\hat v\, e^{e_{(k)}},\ \hat v\, e^{e_{(n+1-k)}}\big]

that covers the outcome of a new object with probability at least
:math:`1 - \alpha`, whatever the distribution of the errors, provided the
new object is exchangeable with the calibration set
(:func:`~investval.intervals.conformal_quantiles`). The :math:`n + 1` is
the finite-sample correction; with fewer than :math:`2/\alpha - 1`
calibration objects no finite interval keeps the promise.

Estimates computed elsewhere
============================

When the estimates come from a procedure outside scikit-learn - the median
of comparable listings, an appraisal - pass them as ``X`` to a
:class:`~investval.intervals.ConformalRegressor` without an estimator.
Here 6 000 objects have an estimate based either on comparables in the
same building or on a wider neighbourhood, and a per-object spread of the
comparables behind the estimate; the error grows with the spread and is
larger for neighbourhood estimates. The first half calibrates, the second
half checks:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.intervals import ConformalRegressor, interval_coverage
   >>> rng = np.random.default_rng(1)
   >>> n = 6000
   >>> estimate = np.exp(rng.normal(11.0, 0.4, n))
   >>> basis = np.where(rng.random(n) < 0.4, "own building", "neighbourhood")
   >>> spread = rng.uniform(0.05, 0.6, n)
   >>> sigma = np.where(basis == "own building", 0.10, 0.25) + 0.5 * spread
   >>> actual = estimate * np.exp(rng.normal(0.0, sigma))
   >>> cal, new = slice(0, 3000), slice(3000, None)
   >>> plain = ConformalRegressor().fit(estimate[cal], actual[cal])
   >>> point, bounds = plain.predict(estimate[new], alpha=0.2)
   >>> round(point[0]), bounds[0].round()
   (73626, array([ 46841., 113447.]))
   >>> round(interval_coverage(actual[new], bounds[:, 0], bounds[:, 1]), 2)
   0.8

Without ``alpha``, ``predict`` returns the point estimate as any regressor
does; with it, a pair of the estimate and an ``(n, 2)`` array of bounds (a
DataFrame with columns ``lower`` and ``upper`` for pandas input).

Coverage per group: Mondrian intervals
======================================

The guarantee is *marginal*: 80 % over all objects. It can hide groups
that are covered far more and far less:

.. code-block:: python

   >>> interval_coverage(actual[new], bounds[:, 0], bounds[:, 1], groups=basis[new]).round(3)
   neighbourhood    0.738
   own building     0.892
   Name: coverage, dtype: float64

Calibrating each group on its own errors (Mondrian conformal prediction)
gives each group its coverage:

.. code-block:: python

   >>> mondrian = ConformalRegressor().fit(estimate[cal], actual[cal], groups=basis[cal])
   >>> _, bm = mondrian.predict(estimate[new], alpha=0.2, groups=basis[new])
   >>> interval_coverage(actual[new], bm[:, 0], bm[:, 1], groups=basis[new]).round(3)
   neighbourhood    0.816
   own building     0.790
   Name: coverage, dtype: float64

A group with fewer than ``min_samples`` (30) calibration objects, or one
not seen in calibration, gets no interval (``nan``) rather than a borrowed
one.

Width that follows the evidence: normalized intervals
=====================================================

Within a group, an estimate built on comparables that agree deserves a
narrower interval than one built on comparables that are all over the
place. With ``spread``, the errors are divided by a scale
:math:`\sigma = \max(a + b \cdot spread, \sigma_{min})`, fitted by least
squares of :math:`|e|` on the spread on a random half of each group's
calibration data; the other half gives the conformal quantiles of
:math:`e/\sigma`. The floor :math:`\sigma_{min}` (the lower quartile of
:math:`|e|` by default) keeps a small fitted scale from collapsing the
interval.

.. code-block:: python

   >>> normalized = ConformalRegressor(random_state=0).fit(
   ...     estimate[cal], actual[cal], groups=basis[cal], spread=spread[cal]
   ... )
   >>> _, bn = normalized.predict(
   ...     estimate[new], alpha=0.2, groups=basis[new], spread=spread[new]
   ... )
   >>> interval_coverage(actual[new], bn[:, 0], bn[:, 1], groups=basis[new]).round(3)
   neighbourhood    0.817
   own building     0.792
   Name: coverage, dtype: float64

Which interval is better?
=========================

Coverage alone cannot rank intervals - an infinitely wide one covers
everything. The Winkler interval score adds to the width a penalty of
:math:`2/\alpha` per unit by which the outcome misses
(:func:`~investval.intervals.winkler_score`); lower is better, and on
average it is minimised by the true quantiles. On the log scale:

.. code-block:: python

   >>> from investval.intervals import winkler_score
   >>> e = np.log(actual[new] / estimate[new])
   >>> for name, b in [("plain", bounds), ("mondrian", bm), ("normalized", bn)]:
   ...     lo, hi = np.log(b[:, 0] / estimate[new]), np.log(b[:, 1] / estimate[new])
   ...     print(name, round(winkler_score(e, lo, hi, 0.2).mean(), 3))
   plain 1.309
   mondrian 1.276
   normalized 1.214

A sound selection procedure fixes the rule before looking: an interval
qualifies if every group of interest (by basis, by tercile of the spread)
is covered within a tolerance of the target, and among the qualifying ones
the lowest Winkler score wins, a more complex variant only if its
advantage is outside the noise (a paired bootstrap of the score
difference, resampling clusters such as buildings).

Wrapping an estimator
=====================

With an investval or scikit-learn regressor, pass it as ``estimator``.
Either fit it yourself on training data and calibrate on separate data:

.. code-block:: python

   >>> from investval.base import BaseEstimator
   >>> class PricePerArea(BaseEstimator):
   ...     def fit(self, X, y):
   ...         self.price_per_area_ = float(np.median(np.asarray(y) / X[:, 0]))
   ...         return self
   ...     def predict(self, X):
   ...         return self.price_per_area_ * np.asarray(X)[:, 0]
   >>> area = rng.uniform(10.0, 30.0, (3000, 1))
   >>> price = 100.0 * area[:, 0] * np.exp(rng.normal(0.0, 0.2, 3000))
   >>> base = PricePerArea().fit(area[:1000], price[:1000])
   >>> model = ConformalRegressor(base).fit(area[1000:2000], price[1000:2000])
   >>> _, b = model.predict(area[2000:], alpha=0.1)
   >>> round(interval_coverage(price[2000:], b[:, 0], b[:, 1]), 2)
   0.9

or set ``calibration_size`` and let :meth:`~investval.intervals.ConformalRegressor.fit`
split the data, fit a clone of the estimator on one part and calibrate on
the other. That form works inside scikit-learn's cross-validation and
pipelines, which clone the wrapper and call ``fit`` on each fold.

Pitfalls
========

* **Calibrate on data the estimator has not seen.** Errors on the training
  data are too small, and so is the interval.
* **Exchangeability is the whole guarantee.** With prices that drift,
  calibrate on earlier data and check coverage on later data; if the mix of
  objects changes (more estimates from neighbourhoods, say), coverage
  changes with it. Mondrian groups protect the groups you name, not the
  ones you do not.
* **Stability of a verdict.** A variant that passes on one split of the
  data may fail on another; repeat the check over several splits and seeds
  before relying on it.
* **The interval of a biased estimate is centred on the bias.** Conformal
  quantiles of :math:`e` absorb a systematic error into the bounds, which
  stay valid but become asymmetric; fix the bias in the estimator, not in
  the interval.

References
==========

* V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random
  World* (Springer, 2005), ch. 2 and 4, https://doi.org/10.1007/b106715
* J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani and L. Wasserman,
  "Distribution-Free Predictive Inference for Regression", *Journal of the
  American Statistical Association* 113(523), 2018, pp. 1094-1111,
  https://doi.org/10.1080/01621459.2017.1307116
* H. Papadopoulos, K. Proedrou, V. Vovk and A. Gammerman, "Inductive
  Confidence Machines for Regression", *ECML 2002*,
  https://doi.org/10.1007/3-540-36755-1_29
* H. Papadopoulos, V. Vovk and A. Gammerman, "Regression Conformal
  Prediction with Nearest Neighbours", *Journal of Artificial Intelligence
  Research* 40, 2011, https://doi.org/10.1613/jair.3198
* R. L. Winkler, "A Decision-Theoretic Approach to Interval Estimation",
  *Journal of the American Statistical Association* 67(337), 1972,
  pp. 187-191, https://doi.org/10.1080/01621459.1972.10481224
* T. Gneiting and A. E. Raftery, "Strictly Proper Scoring Rules,
  Prediction, and Estimation", *Journal of the American Statistical
  Association* 102(477), 2007, https://doi.org/10.1198/016214506000001437
