.. _conventions:

==================
Coding conventions
==================

This page is the contract every module of investval follows. It exists so
that a reader who learned one corner of the library can predict the rest,
the way a NumPy user can guess the signature of a ufunc they have never
called. When this page and the code disagree, the code is wrong.

The rationale behind the choices (why NumPy at the core, why pandas is a
required dependency, why estimators copy scikit-learn) is on
:ref:`design`.

Layers
======

1. **Formulas.** Plain functions that implement one equation of the book:
   ``capm_cost_of_equity``, ``lever_beta``, ``growing_perpetuity_present_value``.
   They are vectorised with NumPy and follow the *same kind in, same kind
   out* rule (below).
2. **Models.** Functions that chain formulas into a valuation, for example a
   two-stage dividend discount model. They return a frozen dataclass
   derived from :class:`investval._results.Result` that holds the value, its
   components and a year-by-year projection as a :class:`pandas.DataFrame`.
3. **Estimators.** Classes that *learn* parameters from data (a regression
   beta, a sector regression of multiples, a historical growth rate). They
   follow the scikit-learn estimator API (:mod:`investval.base`).
4. **Data.** Reference tables printed in the book, in
   :mod:`investval.datasets`, each with ``attrs["source"]`` and
   ``attrs["as_of"]``.

Same kind in, same kind out
===========================

* A Python ``float`` in gives a Python ``float`` out (never ``np.float64``;
  clean doctests and the scikit-learn precedent of returning Python floats
  from metrics).
* Lists, tuples and arrays give ``float64`` arrays; inputs broadcast against
  each other with NumPy rules, so ``wacc=np.linspace(0.06, 0.10, 5)[:, None]``
  and ``growth=np.linspace(0.01, 0.03, 5)`` give a 5 x 5 sensitivity table.
* A :class:`pandas.Series` or :class:`pandas.DataFrame` gives a pandas object
  with the same labels. Pandas semantics apply: arithmetic between two
  Series aligns on the index.

Use the helpers of :mod:`investval._validation`:

``prepare(*args)``
    Coerces scalars to ``np.float64`` and sequences to arrays, leaves pandas
    objects and ``None`` untouched. Call it first.
``finalize(result)``
    Turns 0-d results into Python scalars. Call it last.
``align_pandas(*args)``
    Aligns pandas inputs on their labels by an outer join, as pandas
    arithmetic does: Series with Series when no DataFrame is among the
    inputs (next to a DataFrame a Series may label either its rows or its
    columns, so only the formula can decide), DataFrames with DataFrames.
    ``prepare`` and ``apply_elementwise`` call it; call it yourself only for
    inputs that do not go through them. A label mismatch that is a
    structural error, such as portfolio weights against a covariance
    matrix, raises instead.
``align_periods(reference, other, names)``
    For per-period inputs of a projection (growth, payout ratios, cash
    flows, discount rates by year): reorders a Series to the periods of the
    reference Series and raises ``ValueError`` when the two cover different
    periods. No union of labels here: a year missing from one input is a
    mistake, not a missing value. Lists and arrays are paired by position.
``wrap_like(result_array, *inputs)``
    Re-attaches the labels of a pandas input when the computation had to go
    through raw arrays (``np.where``, loops, ``np.asarray``).
``apply_elementwise(func, *args)``
    Evaluates a scalar-only function (root finding, iteration) over
    broadcast inputs and keeps pandas labels.
``as_1d(x, name)``
    Converts a per-period sequence to a 1-D array and returns the Series
    index (years) when there is one.

Never pair pandas inputs by position. ``np.where``, ``np.asarray`` and
Python ``float()`` drop pandas labels;
arithmetic operators and NumPy/SciPy ufuncs (``np.exp``, ``np.log``,
``scipy.special.ndtr``) keep them.

Invalid inputs
==============

Two kinds of problems, two treatments:

* **Structural errors** - wrong type, wrong shape, unknown option string,
  missing required argument - always raise ``TypeError`` or ``ValueError``.
* **Domain violations of a formula** - a growth rate not below the discount
  rate, a negative volatility, a probability above one - go through the
  configurable policy (:func:`investval.set_config`, option ``invalid``):
  raise (default), warn and return ``nan``, or silently return ``nan``.

The pattern::

    def growing_perpetuity_present_value(next_payment, rate, growth):
        p, r, g = prepare(next_payment, rate, growth)
        mask = domain_check(r <= g, "rate must be greater than growth ...")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = p / (r - g)
        return finalize(apply_mask(result, mask))

``domain_check`` raises immediately under the default policy, so compute
only after it. Combine several checks with ``combine_masks``. The message
names the parameter and the condition.

No magic numbers
================

Every empirical constant - the 2011 rating table, the Blume adjustment
weights, the coefficients of a published regression, a default liquidity
discount - is a **parameter with a default value**, never a literal inside
a formula. Its docstring says where the default comes from (book chapter,
table or page, and the date of the underlying data) so a user can replace
it with current data. Tables go to :mod:`investval.datasets` or to a
module-level constant with a comment naming the source.

Signatures
==========

* Positional parameters: the main inputs, in the order they appear in the
  book's formula. Everything that is an option, a flag or a convention is
  keyword-only (after ``*``).
* Defaults only where the book has a convention (``dividend_yield=0.0``,
  ``mid_year=False``), never for a market input such as a risk-free rate.
* Units: rates, growth rates, margins and ratios are **decimals**
  (``0.08`` for 8 %); time is in **years** unless the parameter is
  ``n_periods``; money is in any currency unit, consistently.
* Timing: cash flows arrive at the end of each period. A ``mid_year``
  keyword switches to mid-period discounting where the book discusses it.
* Per-share or total: the function does not care; document that inputs
  and outputs share the same basis.

Parameter vocabulary
--------------------

Use these names; add new ones to this table in the same style.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Concept
     - Parameter name
   * - risk-free rate
     - ``riskfree_rate``
   * - equity risk premium
     - ``equity_risk_premium``
   * - country risk premium
     - ``country_risk_premium``
   * - default spread
     - ``default_spread``
   * - beta of equity / of the business
     - ``beta`` or ``levered_beta`` / ``unlevered_beta``
   * - cost of equity
     - ``cost_of_equity``
   * - pre-tax cost of debt
     - ``cost_of_debt`` (always pre-tax)
   * - cost of capital (WACC)
     - ``cost_of_capital``
   * - generic discount rate
     - ``discount_rate`` (``rate`` in :mod:`~investval.tvm`)
   * - growth rate
     - ``growth``; ``high_growth``, ``stable_growth``
   * - tax rate
     - ``tax_rate`` (marginal unless named ``effective_tax_rate``)
   * - debt / equity, debt / capital
     - ``debt_to_equity``, ``debt_to_capital`` (market values)
   * - payout and retention ratios
     - ``payout_ratio``, ``retention_ratio``
   * - return on equity / on capital
     - ``roe``, ``roc`` (after-tax return on invested capital)
   * - reinvestment rate
     - ``reinvestment_rate``
   * - earnings, dividends per share
     - ``eps``, ``dps``
   * - operating income
     - ``ebit``; ``ebitda``
   * - free cash flows
     - ``fcff``, ``fcfe``
   * - capital expenditure, depreciation
     - ``capex``, ``depreciation``
   * - change in non-cash working capital
     - ``change_in_working_capital``
   * - net operating loss carryforward
     - ``nol``
   * - values in year 0 / year 1
     - prefix ``base_`` / ``next_`` (``base_dividend``, ``next_cash_flow``)
   * - length of a period
     - ``n_years`` (models), ``n_periods`` (:mod:`~investval.tvm`)
   * - option inputs
     - ``underlying``, ``strike``, ``maturity``, ``volatility``, ``dividend_yield``
   * - counts
     - ``n_shares``, ``n_options``
   * - shares outstanding
     - ``shares_outstanding``
   * - probability
     - ``probability`` or ``probability_of_<event>``
   * - random seed
     - ``random_state`` (int, Generator or None)
   * - revenue, net income
     - ``revenue``, ``net_income``
   * - interest expense; interest rate on debt
     - ``interest_expense``; ``interest_rate``
   * - invested capital (book debt + equity − cash)
     - ``invested_capital``
   * - net new debt (issued minus repaid)
     - ``net_borrowing``
   * - share of reinvestment financed with debt
     - ``debt_ratio`` (book values, FCFE models)
   * - equity reinvestment rate
     - ``equity_reinvestment_rate``
   * - sales-to-capital ratio
     - ``sales_to_capital``
   * - growth in the first year; length of a transition
     - ``initial_growth``; ``n_transition_years``
   * - level of a stock index; its cash yield
     - ``index_level``; ``cash_yield``
   * - company exposure to country risk (λ)
     - ``country_lambda``
   * - lattice steps; option type; exercise style
     - ``n_steps``; ``kind`` (``"call"``/``"put"``); ``style`` (``"european"``/``"american"``)
   * - value of the firm; face value of debt
     - ``firm_value``; ``debt_face_value``
   * - an empirical table
     - ``table`` (a name of a book table or a DataFrame)

Abbreviations allowed in names: ``eps``, ``dps``, ``ebit``, ``ebitda``,
``fifo``, ``lifo``, ``nol``,
``fcff``, ``fcfe``, ``roe``, ``roc``, ``roa``, ``capex``, ``nol``, ``wacc``,
``apv``, ``ddm``, ``npv``, ``irr``, ``eva``, ``cfroi``, ``pe``, ``peg``,
``pbv``, ``ps``, ``ev``. Everything else is spelled out.

Naming functions and classes
============================

* Formulas returning a quantity are nouns: ``wacc``, ``synthetic_rating``,
  ``fundamental_growth_rate``.
* Transformations are verbs: ``lever_beta``, ``unlever_beta``,
  ``capitalize_rd``.
* Model families are ``<family>_<variant>``: ``ddm_gordon``,
  ``ddm_two_stage``, ``ddm_h_model``, ``ddm_three_stage``, ``fcfe_stable``,
  ``fcfe_two_stage``, ``fcff_stable``, ``fcff_two_stage``.
* Result classes end with ``Result``: ``DCFResult``, ``APVResult``.
* Estimators are CamelCase nouns: ``RegressionBeta``,
  ``MultiplesRegression``.
* Multi-module subpackages keep implementation in private modules
  (``dcf/_ddm.py``) and re-export the public names in ``__init__.py``, as
  scikit-learn does. Every public module defines ``__all__``.

Results
=======

A function that returns more than one number returns a frozen dataclass
derived from :class:`investval._results.Result`::

    @dataclass(frozen=True, repr=False)
    class TwoStageResult(DCFResult):
        """Outcome of a two-stage model.

        Attributes
        ----------
        value : float
            ...
        """

        high_growth_payout: float

The base class provides ``to_dict``, ``to_series``, ``summary``, a readable
``repr`` and an HTML view in Jupyter; a subclass therefore has no fields
named ``to_dict``, ``to_series`` or ``summary``. Discounted cash flow models build on
:func:`investval.dcf.discount_cash_flows`, which returns a
:class:`~investval.dcf.DCFResult` with the projection table; model results
extend it with model-specific fields and projection columns.

Estimators
==========

Follow :mod:`investval.base` (the scikit-learn rules):

* ``__init__`` stores hyper-parameters unchanged, with no validation and no
  computation; every hyper-parameter is an explicit keyword argument.
* ``fit(X, y=None)`` validates inputs, learns, stores results in attributes
  ending with an underscore and returns ``self``.
* ``predict`` / ``transform`` call ``check_is_fitted(self)`` first.
* Accept pandas DataFrames; remember ``feature_names_in_`` when ``X`` has
  column names and return pandas objects when the input was pandas.
* Regressors inherit :class:`investval.base.RegressorMixin` for ``score``.

Docstrings
==========

`numpydoc <https://numpydoc.readthedocs.io/en/latest/format.html>`_ format,
in this order: one-line summary, extended summary, ``Parameters``,
``Returns``, ``Raises``, ``See Also``, ``Notes`` (the formula in
``.. math::``), ``References``, ``Examples``. Every public function and
class has ``Parameters``, ``Returns`` and a runnable ``Examples`` section.

The ``References`` section cites the book chapter and section::

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 13, "Two-stage dividend discount model".

Examples are doctests run by ``pytest --doctest-modules`` with the
``NUMBER`` option: ``57.46`` in the expected output matches any result that
rounds to it. Prefer an example that reproduces a worked illustration of
the book and say so ("Consolidated Edison, book illustration 13.1").

Tests
=====

* One file per module: ``tests/test_<module>.py`` (subpackages:
  ``tests/test_dcf_ddm.py``).
* **Book examples.** Reproduce the worked illustrations of the chapter with
  ``@pytest.mark.book`` and a comment citing the illustration number and the
  page of the Russian edition (Alpina Publisher, 2025). Feed the book's own
  rounded intermediate inputs. Tolerance: half a unit of the last digit the
  book prints (``abs=0.005`` for a value printed as ``$57.46``). When the
  book rounds intermediate results so that this fails, loosen to at most
  ``rel=5e-3`` and explain the reason in a comment. A test that needs more
  slack points at a bug or a misread formula: investigate, do not widen.
* **Identities** with `Hypothesis <https://hypothesis.readthedocs.io>`_:
  put-call parity, a two-stage model collapsing to the stable model when
  both stages are equal, APV equal to the cost-of-capital value under the
  book's assumptions, EVA valuation equal to DCF.
* **Kinds**: at least one test per formula feeding a Series and checking the
  index survives, and one feeding arrays checking broadcasting.
* **Invalid input**: one test per domain check under each policy
  (``with iv.config_context(invalid="nan")``).
* Warnings are errors in the test suite (``filterwarnings = error``); assert
  expected warnings with ``pytest.warns``.
* No network access, no files outside ``tmp_path``.

User guide pages
================

Each topic has a page in ``docs/user_guide/`` written for a reader who has
not read the book: what problem the method solves, the idea and the formula
in a sentence or two, a worked example with code (preferably the book's
illustration, with its numbers), how to read the result, and the pitfalls
the book warns about. Link functions with ``:func:`` roles; cite the
chapter. Keep it practical; the API reference holds the details.

Style
=====

* ``ruff check`` and ``ruff format`` clean; line length 88.
* ``from __future__ import annotations`` and type hints on public
  functions (``FloatLike`` from :mod:`investval._typing` for vectorised
  inputs).
* No printing, no plotting, no network and no global state in library code;
  randomness only through ``random_state``.
* No new runtime dependencies beyond NumPy, SciPy and pandas.
