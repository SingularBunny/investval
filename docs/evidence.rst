.. _evidence:

==========================
Evidence for the additions
==========================

The methods of the book cite the book. The *additions to the book* - the
modules :mod:`~investval.ratio_study`, :mod:`~investval.intervals`,
:mod:`~investval.auctions`, :mod:`~investval.survival`,
:mod:`~investval.tax`, :mod:`~investval.stats` and the newer parts of
:mod:`~investval.real_estate` and :mod:`~investval.growth` - rest on other
sources, and every one of them has to say which. This page is the register:
for each addition, the published sources it implements, the studies of the
maintainers that chose between variants, and the numbers that have **no
source** and are the maintainers' choice.

Two rules govern the register.

* **A published source** is cited with the part of it that was used, and a
  link that worked when the entry was written. The function's docstring
  cites it too.
* **A study of the maintainers** is described by its design: the question,
  the criterion written down *before* the run, the data and the resampling,
  and the outcome. The studies were run between August and December 2026
  on a private corpus of asking prices, leases and auction results for
  parking spaces in one city; the corpus and its figures are not public,
  so the register gives the design and the direction of the result, not
  the numbers. A study whose criterion was set after seeing a first run is
  marked so: it confirms a cause, it does not test a hypothesis.

A number listed under *no source* is a convention. It is documented as such
in the parameter it sets, and it should be replaced by a measurement on
your own data when one exists.

Ratio studies (:mod:`investval.ratio_study`)
============================================

**Sources.** IAAO, *Standard on Ratio Studies*, editions of April 2013
(section 9, Table 1-3, Appendix D) and September 2026 (sections 7, 8, 11,
Appendix D; https://www.iaao.org/wp-content/uploads/Standard_on_Ratio_Studies.pdf
serves the 2026 edition, which replaces the 2013 one). R. J. Gloudemans,
"The Coefficient of Price-Related Bias", *Fair & Equitable* 9(8), 2011, for
the PRB. European AVM Alliance, *European Standards for Statistical
Valuation Methods*, 3rd ed., 2022, section 5.2, p. 15, formula 2, for the
shares within a tolerance (the standard gives 10 %, 15 % and 20 % as
examples and calls the 20 % share the most often quoted; its "hit rate",
section 5.1, is the share of objects valued, not this measure). On the
mechanism of regressivity: C. Avenancio-León and T. Howard, "The
Assessment Gap", *Quarterly Journal of Economics*, 2022,
https://doi.org/10.1093/qje/qjac009, and D. McMillen and R. Singh,
"Assessment Regressivity and Property Taxation", *Journal of Real Estate
Finance and Economics*, 2019, https://doi.org/10.1007/s11146-019-09715-x.

**Studies.**

* *Is regressivity in the estimate or in the measure?* The slope of the
  log ratio on the log price was compared with the slope on an earlier
  price of the same object, which does not share the noise of the sale.
  Both were negative and of similar size: the regressivity was a property
  of the estimates, not an artefact of the measure.
* *PRD and PRB disagree because of noise.* With the criterion written
  before the count that the PRD would return to the acceptable range once
  outliers beyond 1.5 interquartile ranges were removed, the criterion
  failed; the PRB on the price and on the estimate had opposite signs. This
  is the case :func:`~investval.ratio_study.vertical_bias` reports as
  "undetermined".
* *An independent value measure.* With the criterion set before collecting
  the data (at least 200 sales and an interval of the slope on one side of
  zero), the slope on the cadastral value was not distinguishable from
  zero. The direction of the bias stayed undetermined.

**No source.** :data:`~investval.ratio_study.MIN_SAMPLE` = 30 is not a
minimum of the standard: it is where Appendix D switches from small-sample
to large-sample intervals of the median. There is no COD range for classes
absent from Table 11.1 (parking spaces among them); a range borrowed from a
similar class is a guess and the module does not supply one.

Conformal intervals (:mod:`investval.intervals`)
================================================

**Sources.** V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in
a Random World*, 2005, chapters 2 and 4 (Mondrian conformal prediction);
J. Lei et al., *Journal of the American Statistical Association* 113,
2018, https://doi.org/10.1080/01621459.2017.1307116 (split conformal);
H. Papadopoulos et al., 2002 and 2011 (normalized scores); R. L. Winkler,
*Journal of the American Statistical Association* 67, 1972,
https://doi.org/10.1080/01621459.1972.10481224 (interval score);
T. Gneiting and A. E. Raftery, 2007 (proper scoring rules).

**Studies.** Normalized intervals were compared with plain split
intervals, with a criterion written before the run: every group (basis of
the estimate by tercile of the comparables' spread, at least 100 cases)
covers the nominal 80 % within 5 percentage points, or its bootstrap
interval by building (Bonferroni-corrected) covers 80 %; among the valid
variants the one with the lower Winkler score wins. Groups by the number of
comparables failed coverage. Normalization by spread improved the Winkler
score with an interval of the difference above zero, but a rerun over
random splits (criterion: all groups within 75-85 % in at least 90 % of
the splits) failed. **Coverage by group on that data is not established**;
only the better interval score is. A third check on new data was
inconclusive for lack of observations.

**No source.** ``scale_fraction=0.5`` (half of the calibration data fits
the scale), ``scale_floor=0.25`` (the lower quartile of the absolute
errors, so that the scale cannot shrink the interval to nothing) and
``min_samples=30`` are the maintainers' choices; the 30 follows
:data:`~investval.ratio_study.MIN_SAMPLE` by analogy, not by derivation.

Reservation price and break-even appreciation (:mod:`investval.real_estate`)
============================================================================

**Sources.** The investment value of IVS 104 *Bases of Value*
(https://www.ivsc.org/wp-content/uploads/2021/10/IVS104BasesofValue.pdf):
the most a given investor can pay for a required return. The discounting is
that of chapter 26 of the book; the closed form with the resale price tied
to the purchase price is an addition, checked by computing the internal
rate of return at the reservation price (:func:`investval.tvm.irr` returns
the required return).

**Studies.** Shifting the assumed growth of price by three percentage
points either way changed the verdicts of a large share of objects when the
verdict rested on growth, and none when it rested on the rent with growth
only as a condition. The documentation therefore warns that growth borrowed
from another asset class is a condition, not evidence.

**No source.** ``n_years`` has no default; five years in the examples is a
convention.

Price-to-area elasticity (:func:`~investval.real_estate.price_area_elasticity`)
===============================================================================

**Sources.** The log-linear hedonic regression of S. Rosen, "Hedonic Prices
and Implicit Markets", *Journal of Political Economy* 82(1), 1974,
https://doi.org/10.1086/260169, with area as the only characteristic. The
log-log form is a choice of functional form, not a result of the paper.

**Studies.** The discount of an estimate to the market was correlated with
area positively when comparing per square metre and negatively when
comparing whole units, and not at all with the elasticity measured on the
same corpus: the two usual bases are the limits :math:`\beta = 1` and
:math:`\beta = 0` of one formula. The elasticity moved in the predicted
direction when the objects being valued were removed from the market
sample.

**No source.** Restricting the elasticity to :math:`[0, 1]` and requiring
a minimum number of listings are judgements left to the user.

Comparables: the median, its stability and the choice of comparables (:mod:`investval.real_estate`)
===================================================================================================

**Sources.** B. Efron, *The Jackknife, the Bootstrap and Other Resampling
Plans*, SIAM, 1982, https://doi.org/10.1137/1.9781611970319, for the
leave-one-out check (the technique only; no threshold comes from it).
Fannie Mae, *Selling Guide* B4-1.3-08 "Comparable Sales",
https://selling-guide.fanniemae.com/sel/b4-1.3-08/comparable-sales, for
three comparables as the minimum, comparables from the subject's own
project first, and an explanation when the search leaves it (the
``basis`` of the result). The guide asks for three *closed sales*; here
they are listings, and how a median of three listings behaves has not been
tested. C. Brunsdon, A. S. Fotheringham and M. E. Charlton, *Geographical
Analysis* 28(4), 1996, https://doi.org/10.1111/j.1538-4632.1996.tb00936.x,
for the Gaussian kernel of the distance weights. R. J. Hyndman and
G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., section
5.10, for evaluation on a rolling origin, which
:func:`~investval.real_estate.comparable_backtest` applies to listings.

**Studies.**

* *Can an estimate that one comparable overturns be recognized?* Criterion
  before the run: the upper bound of the 95 % interval of the difference in
  the share within :math:`\pm 20\,\%` (flagged minus the rest) below zero,
  bootstrap by building. Flagged estimates were markedly less accurate and
  the criterion held. The flag (the jackknife shift beyond ``max_shift``)
  was defined after a first candidate proved degenerate and before its own
  run.
* *Distance weights.* Criterion before the run: the slope of the log ratio
  on the log earlier price rises with weighting (interval above zero,
  Bonferroni over four comparisons, paired bootstrap) and the share within
  :math:`\pm 20\,\%` loses at most two points. Met for sale prices, twice
  on different data; not met for rents. Regressivity was reduced, not
  removed. Hence ``distance_weighting=False`` by default.
* *The building key.* The same-building step depends on matching addresses
  of one building; checks of the share of keys recognized and of pairs with
  one key far apart decided how the key is formed. The key is the user's
  column here.
* *Median price per area against the scaled median* (``unit_price``).
  Criterion before the run: the share within :math:`\pm 20\,\%` drops by at
  most one point against the previous implementation. The scaled median
  failed for sale prices; ``"median_ratio"`` was then added and passed on
  the same data. As the variant was chosen after the first run, this
  confirms the cause of the difference; it is not an independent test of
  which rule is better, and the default was left unchanged.

**No source.** ``max_shift=0.20`` equals the accuracy band of the backtest
and is exactly as well founded as that band. ``initial_radius`` is
required because the starting radius that was used (about 555 m) has no
public justification. ``radius_multiplier=1.5``, ``min_comparables=5``,
``bandwidth_ratio=0.5`` (fixed before any test; geographically weighted
regression normally chooses the bandwidth by cross-validation or AICc),
the area corridor ``area_tolerance`` and the rule that only listings on the
market at the same time are comparables are the maintainers' choices.

What did not work
-----------------

* *Comparables of the same sub-type only* (underground, multi-level,
  surface). Criterion before the run: the lower bound of the 95 % interval
  of the gain in the share within :math:`\pm 20\,\%` above zero, paired
  bootstrap by building. Not met for rents or sales; a sub-type multiplier
  fitted on the earlier half of the removals and applied to the later half,
  defined after the first variant failed and before its own run, did not
  help either. Most units were of one sub-type, so the neighbours already
  were.
* *One value per building* (all units of a building valued from one set
  without an area band, scaled by the elasticity). Criterion before the
  run: lower bound of the gain above zero. The share fell, with the whole
  interval below zero.

Auctions (:mod:`investval.auctions`)
====================================

**Sources.** V. Krishna, *Auction Theory*, 2nd ed., 2010, chapter 2 (a
single bidder pays the start; bidding up to one's value). R. J. Hyndman and
Y. Fan, 1996 (sample quantiles). A. C. Cameron and D. L. Miller, 2015
(cluster-robust inference with few clusters). O. Ashenfelter and
D. Genesove, NBER Working Paper 4036, 1992 (price anomalies at real-estate
auctions). On selecting by a noisy estimate: J. E. Smith and R. L. Winkler,
"The Optimizer's Curse", *Management Science* 52(3), 2006,
https://doi.org/10.1287/mnsc.1050.0451; E. C. Capen, R. V. Clapp and
W. M. Campbell, "Competitive Bidding in High-Risk Situations", *Journal of
Petroleum Technology*, 1971, https://doi.org/10.2118/2993-PA;
R. H. Thaler, "The Winner's Curse", *Journal of Economic Perspectives*
2(1), 1988, https://doi.org/10.1257/jep.2.1.191.

**Studies.**

* *Lots or days.* An interval of the contested share computed over lots
  was several times narrower than one computed over auction days: lots of
  one day are not independent. Hence the minimum counts days and the
  interval clusters by day.
* *What separates an uncontested lot from a contested one?* Five candidate
  predictors were named before the run and tested with permutations of
  whole days at a Bonferroni level of 0.01. None was distinguishable, so
  the module models the premium without predictors.
* *Overstatement of the NPV when buying at the start.* A simulation of
  buying under a budget compared the promised NPV with the NPV after the
  premium. The overstatement came from the premium, not from the noise of
  the estimates (the optimizer's curse was tested for and not found). A
  repeat on more data confirmed the overspending; the size of the NPV
  overstatement was not reproduced and remains open.

**No source.** ``tolerance=0.001`` (premia below it are rounding),
:data:`~investval.auctions.MIN_OBSERVATIONS` = 20 and
:data:`~investval.auctions.MIN_GROUPS` = 5, and the 0.8 probability of
:func:`~investval.auctions.sufficient_bid` are conventions.

Time on the market (:mod:`investval.survival`)
==============================================

**Sources.** E. L. Kaplan and P. Meier, *Journal of the American Statistical
Association* 53, 1958, https://doi.org/10.1080/01621459.1958.10501452; D. R.
Cox, *Journal of the Royal Statistical Society B* 34(2), 1972,
https://doi.org/10.1111/j.2517-6161.1972.tb00899.x; J. P. Klein and M. L.
Moeschberger, *Survival Analysis*, 2nd ed. (left truncation); R. Brookmeyer
and J. Crowley, 1982 (interval of the median). J. S. Law and R. Brookmeyer,
"Effects of mid-point imputation on the analysis of doubly censored data",
*Statistics in Medicine* 11(12), 1992, https://doi.org/10.1002/sim.4780111204,
for placing an event observed between two visits at the midpoint
(``event_time="midpoint"``); the nonparametric estimator of Turnbull (1976)
was set aside because it does not handle left truncation. D. A.
Schoenfeld, *Biometrics* 39, 1983, https://doi.org/10.2307/2531021, for the
power of the Cox model. On false removals in a feed that misses pages:
A. R. Solow, *Ecology* 74, 1993, https://doi.org/10.2307/1940821, as the
nearest published problem (inferring an end from sightings).

**Studies.**

* *Delayed entry.* Without the listing date every listing entered at time
  zero; with it most had a positive entry, which is why ``entry`` is an
  argument of :func:`~investval.survival.kaplan_meier`.
* *Unknown removal dates.* Dropping the removals whose date was not known
  exactly discarded most events and lengthened the median several times;
  midpoint imputation replaced it.
* *False removals.* With a criterion written before the run (Wilson
  intervals, Bonferroni, not overlapping), listings were missed only when
  the feed was truncated, and the missed share there was a few percent.
  Hence :attr:`~investval.survival.ListingDurationsResult.n_false_removals`
  and the advice to measure the share of reappearances on one's own feed.
* *Does a lower rent shorten vacancy?* The hazard ratio of the price
  relative to the local market was not distinguishable from one; a large
  discount shortened the median time but did not pay back. The pay-back
  rule of :func:`~investval.survival.rent_cut_breakeven` is arithmetic (a
  cut :math:`\Delta` on a lease of :math:`L` months pays back when it saves
  at least :math:`\Delta L / R` months of vacancy at rent :math:`R`), not a
  borrowed result.

**No source.** :data:`~investval.survival.MISSED_OBSERVATIONS` = 3 and the
other defaults of :func:`~investval.survival.listing_durations`.

Price growth (:mod:`investval.growth`, the additions)
=====================================================

**Sources.** CFA Institute, GIPS 2020, provision 2.A.12 (no annualizing of
periods shorter than a year). 31 CFR part 356, appendix B (the
reference-index lag of Treasury inflation-protected securities, up to three
months of publication lag), https://www.law.cornell.edu/cfr/text/31/appendix-B_to_part_356.
R. E. Fay and R. A. Herriot, *Journal of the American Statistical
Association* 74, 1979, https://doi.org/10.1080/01621459.1979.10482505; N. G.
N. Prasad and J. N. K. Rao, *Journal of the American Statistical
Association* 85, 1990, https://doi.org/10.1080/01621459.1990.10475320; J. N.
K. Rao and I. Molina, *Small Area Estimation*, 2nd ed., Wiley, 2015,
section 6.1, https://doi.org/10.1002/9781118735855; B. Efron and C. Morris,
1975 and 1977. The log-linear slope is ordinary least squares on log
prices (W. H. Greene, *Econometric Analysis*); real growth is the Fisher
identity, measured on the same window because the slope of
:math:`\ln(P/\mathrm{CPI})` is the slope of :math:`\ln P` less that of
:math:`\ln \mathrm{CPI}`.

**Studies.**

* *Windows shorter than a year.* A large share of the price histories were
  shorter than a year and annualized to implausible rates; hence
  ``min_years=1.0``.
* *Which centre for the shrinkage?* The plain and the precision-weighted
  means of the group growth rates differed by a factor of two. The study,
  with three outcomes and their consequences written down before the run
  (an Egger regression of :math:`b_i/\sigma_i` on :math:`1/\sigma_i`, M.
  Egger et al., *BMJ* 315, 1997, https://doi.org/10.1136/bmj.315.7109.629,
  with a bootstrap over series), found that many rows shared one price
  series; over independent series the two means agreed and growth did not
  depend on precision. **Shrink over independent estimates, not over rows
  that repeat one estimate.**
* *Shrinkage and over-shrinkage.* Shrinkage narrowed the growth ranges and
  kept most of the spread between groups (``retained_spread``).

**Why Fay-Herriot and Prasad-Rao.** The moment estimator of Prasad and Rao
reproduces the earlier moment calculation exactly; Fay-Herriot is the
default as the standard area-level model. A negative estimate of
:math:`\tau^2` is a refusal unless ``allow_complete_pooling=True``, to avoid
over-shrinking. REML and maximum likelihood were not compared.

**No source.** At least five dated prices, the refusal below
:math:`R^2 = 0.01`, and at least 30 independent groups for the shrinkage
are thresholds of the maintainers, as is the 0.95 level.

Owner taxes (:mod:`investval.tax`)
==================================

**Sources.** The Tax Code of the Russian Federation by article (chapters
23, 26.2, 32 and article 430), with links in :mod:`investval.tax.russia`;
the rules on contributions (art. 346.21, p. 3.1 against art. 346.16, p. 1,
subp. 7) were read on 24 December 2026.

**Studies.** No formal study. The worked example of the module (revenue of
480,000 roubles under the 6 % regime: a tax of 28,800 offset to zero, but
59,190 of contributions paid) shows why one rate misleads: the payments
read as a 12 % rate.

Weighted median (:mod:`investval.stats`)
========================================

**Source.** The lower weighted median as an order statistic; no threshold
or choice beyond the definition (the smallest value at which the cumulative
weight reaches half the total).
