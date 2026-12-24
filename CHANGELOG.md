# Changelog

All notable changes to investval are recorded here, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0 a minor version may change the
interface; every such change is listed under **Changed** or **Removed** with what to do.

## Stable interfaces

These functions are used by other projects and keep their signature and behaviour; any
change to them is announced here before it is released:

- `investval.tvm.irr(cash_flows)` — cash flows at times 0, 1, …, n−1 (the
  `numpy_financial` convention); returns the real internal rate of return closest to zero as
  a Python float, or `nan` when the cash flows have no real root (for example when they
  never change sign).

## [Unreleased]

## [0.1.0] — 2026-12-24

First public release: the methods of all 34 chapters of *Investment Valuation* (3rd ed.,
2012), with tests that recompute the book's worked examples, a user guide, a tutorial and an
API reference.
