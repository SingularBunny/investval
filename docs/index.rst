.. _home:

=========
investval
=========

**investval** is a Python library that implements the valuation methods of
Aswath Damodaran's *Investment Valuation: Tools and Techniques for
Determining the Value of Any Asset* (3rd edition, Wiley, 2012), a standard
textbook on valuing companies and assets. It covers discounted cash flow
models, relative valuation with multiples, option pricing and real options,
and the special cases of the book, from banks to start-ups and real estate.
The library is in alpha: the interface may change before version 1.0.

It was built and tested against the Russian translation (*Investitsionnaya otsenka. Instrumenty i metody otsenki lyubykh aktivov*, 11th Russian edition,
Alpina Publisher, 2025), whose chapters match the English ones; the documentation cites its pages,
and :doc:`glossary` maps the names in the code to its terms. The book's
worked examples are called *illustrations* and numbered by chapter
(illustration 13.1 is the first example of chapter 13).

It is built in the image of NumPy, pandas and scikit-learn:

* **Vectorised formulas.** Formulas accept floats, NumPy arrays and pandas
  objects and return the same kind; arrays broadcast, so one call produces a
  whole sensitivity table.
* **pandas in, pandas out.** A Series of betas gives a Series of costs of
  equity with the same index; year-by-year projections and comparison
  tables are DataFrames.
* **Estimators with the scikit-learn interface** for the methods that learn
  from data (regression betas, regressions of multiples, historical growth);
  they work in scikit-learn pipelines and cross-validation, though
  scikit-learn is not a dependency.
* **Tested against the book.** 566 tests recompute the book's illustrations
  from its printed inputs; 3,644 tests in all. Where the book misprints a
  number, :doc:`book_errata` says so.

.. code-block:: python

   import investval as iv

   # Consolidated Edison, book illustration 13.1. The capital asset pricing model
   # gives the cost of equity, risk-free rate + beta x equity risk premium = 7.5 %.
   ke = iv.cost_of_capital.capm_cost_of_equity(
       riskfree_rate=0.035, beta=0.80, equity_risk_premium=0.05
   )
   # The Gordon growth model values a dividend that grows at a constant rate
   # forever, next year's dividend / (cost of equity - growth).
   round(iv.dcf.ddm_gordon(next_dividend=2.22 * 1.035, cost_of_equity=ke, growth=0.035), 2)
   # 57.44 (the book prints 57.46: it starts from the unrounded dividend, about $2.2208)

The reference tables of the book describe markets at the start of 2011 or
earlier. They reproduce its examples but are not current market data. The
functions that read a table take it as an argument (``table=`` or the values
themselves), so current numbers can be passed instead.

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started
   tutorial
   user_guide/index
   api/index
   book_map
   book_errata
   evidence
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
