# Changelog

All notable changes to investval are recorded here, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0 a minor version may change the
interface; every such change is listed under **Changed** or **Removed** with what to do.

Every commit to `main` that changes the public interface raises the version, using
development versions `0.2.0.devN` between releases. An installer pinned to a git commit then
sees a new version and rebuilds instead of keeping the old build.

## Stable interfaces

These functions are used by other projects and keep their signature and behaviour; any
change to them is announced here before it is released:

- `investval.tvm.irr(cash_flows)` — cash flows at times 0, 1, …, n−1 (the
  `numpy_financial` convention); returns the real internal rate of return closest to zero as
  a Python float, or `nan` when the cash flows have no real root (for example when they
  never change sign).

## [Unreleased]

Current development version: `0.2.0.dev4`.

### Added

- `investval.ratio_study` (an addition to the book): the IAAO ratio study — median, mean and
  weighted mean ratio with the median's confidence interval, COD, PRD, PRB with its interval,
  shares within ±10 % and ±20 %, acceptance verdicts, PRB against an independent value
  measure with a cluster bootstrap, and a regression-to-the-mean check (`vertical_bias`).
- `investval.intervals` (an addition to the book): split, Mondrian and normalized conformal
  intervals on ln(actual / estimate), the Winkler interval score, coverage by group and
  `ConformalRegressor`.
- `real_estate.reservation_price` and `real_estate.breakeven_appreciation`: the highest price
  that earns a required return with resale at the end, and the price growth a given price needs.
- `real_estate.price_area_elasticity`, the `area_elasticity` option of
  `comparable_property_value`, and `real_estate.comparable_median_value` with a jackknife
  stability check of the median of comparables.
- `real_estate.select_comparables` (the subject's own building first, then an expanding radius,
  with the basis recorded), `real_estate.gaussian_distance_weights`,
  `real_estate.adaptive_comparable_value` and `real_estate.comparable_backtest` (a
  time-ordered backtest with the hit share by basis).
- `investval.auctions` (an addition to the book): the auction premium over the starting price
  as a point mass at the start plus empirical or lognormal positive premia, with an interval
  of the contested share clustered by auction day; `win_probability`, `sufficient_bid`,
  `expected_purchase_price` and `expected_auction_npv` with a maximum price.
- `investval.survival` (an addition to the book): Kaplan–Meier with right censoring and
  delayed entry, Greenwood bands and the median's Brookmeyer–Crowley interval; the restricted
  mean time; `CoxProportionalHazards` (Efron or Breslow ties, delayed entry, Grambsch–Therneau
  test, concordance); rent-cut breakeven and net gain; `listing_durations` from repeated
  observations of listings.
- `growth.log_linear_growth`, `growth.slope_standard_error` and `growth.growth_range`:
  log-linear price growth from dated prices with its standard error, interval and a flag when
  growth is not distinguishable from zero; growth over windows shorter than a year is not
  annualised (GIPS 2.A.12).
- `growth.real_growth` (Fisher identity with inflation measured on the same window,
  publication lag up to three months) and `growth.deflated_growth` (growth in another
  currency or in gold, price by price).
- `growth.empirical_bayes_shrinkage`: Fay–Herriot, Prasad–Rao and James–Stein shrinkage of
  group estimates toward the pooled mean; reproduces Efron and Morris's baseball example.

### Changed

- `ComparablePropertyResult` gains the fields `value_size_adjusted`, `price_per_scaled_area`
  and `area_elasticity`.

## [0.1.0] — 2026-12-24

First public release: the methods of all 34 chapters of *Investment Valuation* (3rd ed.,
2012), with tests that recompute the book's worked examples, a user guide, a tutorial and an
API reference.
