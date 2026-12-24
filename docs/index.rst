.. _home:

=========
investval
=========

**investval** is a Python library that implements the valuation methods of
Aswath Damodaran's *Investment Valuation: Tools and Techniques for
Determining the Value of Any Asset* (3rd edition, Wiley, 2012; Russian
translation «Инвестиционная оценка. Инструменты и методы оценки любых
активов», Альпина Паблишер, 2025): discounted cash flow models, relative
valuation with multiples, option pricing and real options, and the special
cases the book covers, from banks to start-ups and real estate.

It is built in the image of NumPy, pandas and scikit-learn:

* **Vectorised formulas.** Every formula accepts floats, NumPy arrays and
  pandas objects and returns the same kind; arrays broadcast, so one call
  produces a whole sensitivity table.
* **pandas in, pandas out.** A Series of betas gives a Series of costs of
  equity with the same index; year-by-year projections and comparison
  tables are DataFrames.
* **Estimators with the scikit-learn API** for the methods that learn from
  data: regression betas, sector regressions of multiples, historical growth.
* **Tested against the book.** The worked illustrations of the book are the
  test suite; every public function documents its formula and the chapter it
  comes from.

.. code-block:: python

   import investval as iv

   # Consolidated Edison, book illustration 13.1: Gordon growth model
   ke = iv.cost_of_capital.capm_cost_of_equity(0.035, beta=0.80, equity_risk_premium=0.05)
   iv.dcf.ddm_gordon(next_dividend=2.22 * 1.035, cost_of_equity=ke, growth=0.035)

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started
   tutorial
   user_guide/index
   api/index
   book_map
   book_errata
   glossary
   development/index

Where to go next
================

:doc:`getting_started`
    Install the package and value your first company in five minutes.
:doc:`tutorial`
    A complete valuation of one company, from the discount rate to the value
    per share and its sensitivity to the inputs.
:doc:`user_guide/index`
    The methods of the book, chapter by chapter, with worked examples.
:doc:`api/index`
    Every function and class, with parameters, formulas and references.
:doc:`book_map`
    Which module implements which chapter of the book.
:doc:`book_errata`
    Where the book's printed numbers differ from exact computation, and why.
:doc:`glossary`
    English names used in the code next to the Russian terms of the
    translation.
:doc:`development/index`
    Design decisions, coding conventions and how to contribute.
