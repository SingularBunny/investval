.. _design:

================
Design decisions
================

This page records the decisions that shape the library and the reasons
behind them, so that a contributor can extend the library in the same
spirit and a user can tell a deliberate choice from an accident. The rules
that follow from them are on :ref:`conventions`.

Goal
====

Turn the methods of Damodaran's *Investment Valuation* (3rd ed., 2012) into
a library that an analyst can trust and compose: every formula of the book
available as a tested, documented function; every worked illustration of
the book reproduced by the test suite; an API that feels familiar to anyone
who knows NumPy, pandas and scikit-learn, the three libraries the project
takes as its models.

Non-goals: market data feeds (the user brings the inputs), spreadsheet-style
templates, plotting, and opinions the book does not hold.

Should the library be built on pandas?
=======================================

**Decision: NumPy at the core, pandas as a required dependency for labelled
input and tabular output; formulas are not tied to DataFrames.**

Three options were considered.

1. *Build on pandas*: functions take DataFrames with agreed column names
   (``df["ebit"]``, ``df["tax_rate"]``) and return DataFrames.
2. *NumPy only, pandas optional*: the scikit-learn route. The core never
   imports pandas; tabular output is available when pandas is installed.
3. *NumPy core, pandas required*: formulas are array-generic NumPy code that
   also accepts and returns pandas objects; tables (projections, comparable
   firms, rating grids, regression summaries) are DataFrames.

Option 3 was chosen, for these reasons.

* **Valuation formulas are scalar algebra.** :math:`V = CF_1 / (r - g)`
  must work on two floats in a notebook cell, on arrays for a sensitivity
  grid and on a column of 3,000 firms. Tying it to DataFrame column names
  (option 1) would make the simple case clumsy and force a naming scheme on
  the user's data. Written with NumPy operations, the same function serves
  all three uses; because pandas implements NumPy's ``__array_ufunc__``
  protocol (`NEP 13 <https://numpy.org/neps/nep-0013-ufunc-overrides.html>`_),
  a Series passes through the arithmetic with its index intact at almost no
  cost.
* **Valuation output is tabular and labelled.** A multi-stage model is a
  table of years by line items; relative valuation is a table of firms by
  multiples and fundamentals. pandas is the standard for labelled tables in
  Python, and the audience (analysts in Jupyter) already has it installed.
* **Optional pandas costs more than it saves here.** scikit-learn keeps
  pandas optional because it serves images, text and signals as much as
  tables (`SLEP018
  <https://scikit-learn-enhancement-proposals.readthedocs.io/en/latest/slep018/proposal.html>`_
  discusses the trade-offs of pandas output). For a valuation library the
  tabular case is the main case; maintaining two code paths, lazy imports
  and a doubled test matrix would buy a smaller install for almost nobody.

Known costs, accepted: a larger installation than NumPy alone, and pandas'
major-version changes (copy-on-write and the string dtype in pandas 3.0).
Mitigation: only long-stable pandas API is used, and the test suite runs on
the oldest and the newest supported versions.

Other decisions
===============

Same kind in, same kind out
    Floats give Python floats (not ``np.float64``), arrays give arrays,
    pandas objects give pandas objects. Python floats keep doctests and
    notebook output clean; scikit-learn made the same move for its metrics.

Errors versus ``nan``
    Domain violations raise by default, because a wrong valuation is worse
    than an exception, but a sensitivity grid should not die because one cell
    has growth above the discount rate. The ``invalid`` option of
    :func:`investval.set_config` (raise, warn, nan) settles both cases, in
    the spirit of :func:`numpy.errstate` and :func:`sklearn.set_config`.

Estimators only where something is learned
    The scikit-learn estimator API (parameters in ``__init__``, ``fit``
    returning ``self``, fitted attributes with a trailing underscore) is used
    for regression betas, multiples regressions and growth estimation. A
    Gordon growth model learns nothing; forcing it into ``fit``/``predict``
    would be ceremony, so models are functions returning result objects.

Result objects are frozen dataclasses
    They give attribute access with IDE autocompletion (PyCharm, VS Code),
    immutability, ``to_dict``/``to_series``/``summary`` and an HTML view in
    Jupyter. scikit-learn's ``Bunch`` and SciPy's ``OptimizeResult`` are
    dictionaries; a typed dataclass documents its fields better.

No magic numbers
    Empirical constants (2011 default spreads, published regression
    coefficients, adjustment weights) are parameters with documented
    defaults, never literals inside formulas: they date, and the user must be
    able to replace them.

Sign convention
    Positive cash flows have positive present values. ``numpy_financial``
    follows the spreadsheet convention where ``pv`` has the opposite sign of
    ``pmt``; for valuation that convention only produces sign errors.

Packaging
    ``src`` layout (`PyPA
    <https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/>`_),
    metadata in ``pyproject.toml`` (`PEP 621
    <https://peps.python.org/pep-0621/>`_), BSD-3-Clause licence like NumPy,
    pandas and scikit-learn. Supported Python versions follow the spirit of
    `SPEC 0 <https://scientific-python.org/specs/spec-0000/>`_; 3.12 is kept
    one cycle longer than SPEC 0 requires because many analysts still run it.

Standards behind the decisions
==============================

The library introduces an API, so the decisions above lean on published
conventions rather than taste. The record, in the format the project uses
for every new mechanism or number:

STANDARD
    scikit-learn estimator API: L. Buitinck et al., "API design for machine
    learning software", 2013, https://arxiv.org/abs/1309.0238, and
    https://scikit-learn.org/stable/developers/develop.html; numpydoc
    docstring standard, https://numpydoc.readthedocs.io/en/latest/format.html;
    NumPy ufunc override protocol, NEP 13; packaging per PEP 621 and the PyPA
    guide; supported versions per SPEC 0. For the formulas the standard is
    the book itself, cited chapter by chapter in every docstring.
THRESHOLDS
    Numerical agreement with the book: half a unit of the last printed digit,
    at most 0.5 % where the book rounds intermediate steps (set before the
    tests were written). Test coverage target 90 % of lines, the "exemplary"
    level in Google's guidance,
    https://testing.googleblog.com/2020/08/code-coverage-best-practices.html.
    Docstring conformance: zero numpydoc errors of types GL08, SS01, PR01,
    PR02, RT01 and EX01 for public objects (enforced by
    ``tests/test_common.py``).
CRITICISM
    The fit/predict pattern is criticised as a poor fit for computations that
    learn nothing; hence estimators only where parameters are estimated. The
    pandas-in/pandas-out pattern is criticised for version churn and hidden
    index alignment (SLEP018 discussion); hence pandas semantics are
    documented, and arrays remain first-class. Coverage percentages are
    criticised as a proxy that rewards trivial tests; hence the primary
    quality bar is reproduction of the book's illustrations, with coverage
    as a floor.
NOT CHECKED
    Whether the book's methods are right for a given valuation, the
    freshness of market data the user supplies, and numerical behaviour far
    outside the ranges the book discusses (for example negative interest
    rates in option models) beyond the property-based tests.
RECORDED IN
    this page (``docs/development/design.rst``) and
    ``docs/development/conventions.rst``.
