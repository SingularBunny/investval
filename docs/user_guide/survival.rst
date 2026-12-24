.. _ug-survival:

==============================================
Time on the market and the cost of vacancy
==============================================

.. note::

   *An addition to the book.* *Investment Valuation* treats vacancy in
   the cash flows of real estate as an assumed rate. This page and
   :mod:`investval.survival` measure it with survival analysis:
   Kaplan and Meier (1958, https://doi.org/10.1080/01621459.1958.10501452),
   Cox (1972, https://doi.org/10.1111/j.2517-6161.1972.tb00899.x) and
   Klein and Moeschberger, *Survival Analysis*, 2nd ed. (Springer, 2003,
   https://doi.org/10.1007/b97377) for censored and truncated data. Real
   estate economics has used the same failure-time models for the
   marketing time of housing since at least Haurin (1988,
   https://doi.org/10.1111/1540-6229.00463).

How long does a vacant unit take to let, and does a lower rent make it
faster? The data are listings: each was put on the market at some date and
either was removed (the *event*) or is still there. The tempting answer -
the average age of the removed listings - is wrong in a known direction:

* Listings still on the market are left out, and they are the longest
  lived. The sample is **censored on the right**, and the average of the
  removed is optimistic.
* Listings already on the market when observation began are seen only from
  that day. The sample is **truncated on the left**, and counting their
  life from the first sighting calls a year-old listing new.

Survival analysis keeps both kinds of observation and uses each for what it
says: a censored listing lived *at least* this long; a truncated one says
nothing about the days before it was first seen.

From a listing feed to durations
================================

A portal does not report removals; a crawler sees a listing and then, one
day, does not. :func:`~investval.survival.listing_durations` takes a table
of observations - 1 seen, 0 looked and not found, ``NaN`` not looked at -
and applies the usual rule: a listing counts as removed after
:data:`~investval.survival.MISSED_OBSERVATIONS` (three) consecutive misses.
Three is a convention, not a measurement: one miss is too often a failed
request, and every extra miss delays each event.

.. code-block:: python

   >>> import numpy as np
   >>> import pandas as pd
   >>> from investval.survival import kaplan_meier, listing_durations
   >>> presence = pd.DataFrame(
   ...     [[1, 1, 0, 0, 0, 0],
   ...      [1, 1, 1, 1, 1, 1],
   ...      [1, 0, np.nan, 0, 1, 1],
   ...      [1, 1, 1, np.nan, np.nan, np.nan]],
   ...     index=["a", "b", "c", "d"],
   ...     columns=pd.date_range("2026-01-05", periods=6, freq="7D"))
   >>> res = listing_durations(presence)
   >>> res.table[["duration", "event", "entry", "interval_width"]]
      duration  event  entry  interval_width
   a      10.5   True    0.0             7.0
   b      35.0  False    0.0             NaN
   c      35.0  False    0.0             NaN
   d      14.0  False    0.0             NaN

Reading it: ``a`` was last seen on day 7 and missed from day 14; the
removal is dated in the middle (``event_time="midpoint"``), and
``interval_width`` says how precisely. ``c`` was missed twice with a gap
the crawl did not cover between the misses: two misses are not three, and
it was seen again. ``d`` dropped out of the crawl's reach; it is censored
at its last sighting, not credited with weeks nobody watched.

Pass ``listed_at`` when the portal gives the date a listing was posted:
durations then count from it, and the age at the first sighting becomes
the entry time that :func:`~investval.survival.kaplan_meier` uses for left
truncation.

The rule misfires when the feed is *truncated*: a portal that serves only
the first pages of results, or a crawl that loses part of its area for a
few nights, makes listings vanish that are still on the market. Each such
false removal shortens the estimate. Mark the cells the crawl did not
reach as ``NaN``, not 0, and watch
:attr:`~investval.survival.ListingDurationsResult.n_false_removals`: the
listings seen again after a run of misses long enough to count as removed.
A removal from the last few days cannot be told from a gap yet; drop the
latest columns until reappearances have had time to show.

The survival curve
==================

:func:`~investval.survival.kaplan_meier` multiplies, at each event time,
the share that survived it:
:math:`\hat S(t) = \prod_{t_j \le t}(1 - d_j/n_j)`, with :math:`d_j`
events and :math:`n_j` observations at risk - entered before :math:`t_j`
and still observed at it. The standard error is Greenwood's; the band is
on the log(-log) scale so that it stays within [0, 1]. The median time is
the first time the curve falls to one half, with the Brookmeyer-Crowley
interval (https://doi.org/10.2307/2530286).

The classic example, weeks in remission of leukaemia under
6-mercaptopurine (Freireich et al., 1963,
https://doi.org/10.1182/blood.V21.6.699.699), printed by Klein and
Moeschberger in Table 4.1A:

.. code-block:: python

   >>> weeks = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23,
   ...          25, 32, 32, 34, 35]
   >>> relapse = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1,
   ...            0, 0, 0, 0, 0]
   >>> km = kaplan_meier(weeks, relapse)
   >>> km.table[["at_risk", "events", "survival", "standard_error"]].round(4)
         at_risk  events  survival  standard_error
   time
   6.0        21       3    0.8571          0.0764
   7.0        17       1    0.8067          0.0869
   10.0       15       1    0.7529          0.0963
   13.0       12       1    0.6902          0.1068
   16.0       11       1    0.6275          0.1141
   22.0        7       1    0.5378          0.1282
   23.0        6       1    0.4482          0.1346
   >>> km.median, km.median_lower, km.median_upper, km.at_risk_at_median
   (23.0, 13.0, inf, 6)

Reading it: half the patients relapse by week 23; with 95 % confidence the
median is at least 13 weeks, and the data cannot bound it from above -
``inf`` means "not reached", the usual state when follow-up ends before the
band closes. Six patients were at risk at the median: a median read where
a handful remain watched is closer to a coincidence than to a
measurement, and ``at_risk_at_median`` says so without a separate
threshold. A curve that never falls to one half has no median
(``inf``); it is not extrapolated.

Expected vacancy within a horizon
=================================

A curve whose tail is censored has no mean - nobody knows how long the last
listings would have stayed. The *restricted mean*, the area under the curve
up to a horizon :math:`\tau`, is identified: the expected time on the
market counting at most :math:`\tau`
(:func:`~investval.survival.restricted_mean_survival_time`; Royston and
Parmar, https://doi.org/10.1186/1471-2288-13-152). Two synthetic bands of
a market, in months, observed for one to six months:

.. code-block:: python

   >>> from investval.survival import restricted_mean_survival_time
   >>> rng = np.random.default_rng(1)
   >>> below, at_market = rng.exponential(0.9, 400), rng.exponential(1.1, 400)
   >>> follow_up = rng.uniform(1, 6, 800)
   >>> t = np.concatenate([below, at_market])
   >>> seen = np.minimum(t, follow_up)
   >>> removed = t <= follow_up
   >>> v_below = restricted_mean_survival_time(
   ...     kaplan_meier(seen[:400], removed[:400]), 5.0)
   >>> v_market = restricted_mean_survival_time(
   ...     kaplan_meier(seen[400:], removed[400:]), 5.0)
   >>> round(v_market.mean, 3), round(v_below.mean, 3)
   (1.135, 0.869)
   >>> saved = v_market.mean - v_below.mean
   >>> round(saved, 3)
   0.266

The horizon must lie within the follow-up unless the curve has reached
zero; beyond it the curve is unknown, and
:func:`~investval.survival.restricted_mean_survival_time` refuses.

Does a rent cut pay back?
=========================

A cut :math:`\Delta` of the monthly rent :math:`R` is paid on every month
of the lease :math:`L`; a month of vacancy saved is won once. Over the
window that ends with the lease at the current rent, the cut gains
:math:`R\,(V_0 - V_1)` - the months saved, let to the next tenant at the
old rent - minus :math:`\Delta L` and the cost :math:`K` of the extra
change of tenant. It pays back when it shortens the vacancy by more than

.. math::

   V_0 - V_1 > \frac{\Delta L + K}{R}

months (:func:`~investval.survival.rent_cut_breakeven`; the derivation and
its assumptions are in the function's notes). The longer the lease, the
higher the bar, whatever the elasticity of demand:

.. code-block:: python

   >>> from investval.survival import rent_cut_breakeven, rent_cut_net_gain
   >>> rent_cut_breakeven(20_000.0, 2_000.0, [1, 11])
   array([0.1, 1.1])
   >>> rent_cut_net_gain(20_000.0, 2_000.0, [1, 11], saved).round(0)
   array([  3329., -16671.])

A cut of 2,000 that saves a quarter of a month pays on a monthly lease and
loses on an eleven-month one. The threshold is a condition the owner can
check against measured time on the market, not a guess of how much faster
the unit will let. Without a measured saving, report the threshold, not a
recommendation.

What shortens the time: the Cox model
=====================================

Comparing the average time of listings with and without photographs mixes
the photographs with everything that comes with them (owners rather than
agents, prices nearer the market). The Cox model,
:class:`~investval.survival.CoxProportionalHazards`, separates the
features: the hazard of removal is :math:`h_0(t)\,e^{x^\top\beta}`, and
:math:`e^{\beta_j}` multiplies the speed of removal per unit of feature
:math:`j` at equal other features. Censoring and delayed entry enter
through the risk sets (``fit(X, durations, events, entry=...)``). The
leukaemia trial, placebo against 6-MP, with Breslow's handling of ties as
printed by Kleinbaum and Klein, *Survival Analysis: A Self-Learning Text*,
3rd ed., ch. 3 (https://doi.org/10.1007/978-1-4419-6646-9):

.. code-block:: python

   >>> from investval.survival import CoxProportionalHazards
   >>> placebo_weeks = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12,
   ...                  12, 15, 17, 22, 23]
   >>> X = pd.DataFrame({"placebo": [0.0] * 21 + [1.0] * 21})
   >>> model = CoxProportionalHazards(ties="breslow").fit(
   ...     X, weeks + placebo_weeks, relapse + [1] * 21)
   >>> model.summary_[["coef", "hazard_ratio", "standard_error", "lower", "upper"]].round(3)
             coef  hazard_ratio  standard_error  lower   upper
   feature
   placebo  1.509         4.523            0.41  2.027  10.094

Patients on placebo relapse 4.5 times as fast. The default,
``ties="efron"``, is the approximation of R's ``coxph`` and of lifelines
(coefficient 1.572 here).

Pitfalls:

* **Proportionality is an assumption.** One hazard ratio for the whole
  time on the market exists only if the effect does not change with time.
  ``proportional_hazards_test_`` holds the Grambsch-Therneau test per
  feature (https://doi.org/10.1093/biomet/81.3.515); a small p-value says
  the factor changes with time and a single number averages it away.
* **Events per feature.** On few events the coefficients are biased and
  their intervals wider than the estimates. Ten events per feature is the
  usual rule (Peduzzi et al., 1995,
  https://doi.org/10.1016/0895-4356(95)00048-8), contested by Vittinghoff
  and McCulloch (2007, https://doi.org/10.1093/aje/kwk052), who found five
  to nine often enough; either way, fix the order of the features before
  looking at the results and drop from the end, not the ones that "did not
  work".
* **A threshold effect is not a slope.** A feature entered linearly (say,
  the log price relative to the local market) finds no effect when only
  deep discounts matter. Compare price bands with
  :func:`~investval.survival.kaplan_meier` too.
* **Features of the crawl are not features of the listing.** A flag that
  describes the page layout of the current search results (promoted,
  pinned) will show an "effect" that measures the crawl.

What the event is
=================

The event is the **removal of a listing**, not the letting of the unit: a
listing may be withdrawn unlet, or relisted under a new number (which
splits one vacancy into two short ones). Every number on this page
inherits that gap; say "time to removal" unless you can match listings to
signed leases.
