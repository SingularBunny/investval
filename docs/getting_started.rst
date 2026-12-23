.. _getting-started:

===============
Getting started
===============

Installation
============

investval needs Python 3.12 or newer and depends only on NumPy, SciPy and
pandas. From a checkout of the repository::

    pip install .

or, for development, with `uv <https://docs.astral.sh/uv/>`_::

    uv sync          # creates .venv with the package and all dev tools
    uv run pytest    # runs the test suite, including docstring examples

Import convention::

    import investval as iv

Conventions in one minute
=========================

* **Rates are decimals**: ``0.08`` means 8 %. Growth rates, margins, payout
  ratios and tax rates too.
* **Cash flows arrive at the end of each year** unless a function has a
  ``mid_year`` switch.
* **Same kind in, same kind out**: a float gives a float, an array an array,
  a pandas Series a Series with the same index.
* **Invalid inputs raise** by default (for example a stable growth rate that
  is not below the discount rate). For sensitivity grids switch to ``nan``
  for the offending cells with :func:`investval.config_context`.

A first valuation
=================

The book opens its chapter on dividend discount models with Consolidated
Edison, a regulated utility: dividends of $2.22 per share in 2010, a beta
of 0.80, a risk-free rate of 3.5 % and an equity risk premium of 5 %. With a
stable growth rate equal to the risk-free rate, the Gordon growth model
values the stock at about $57 (illustration 13.1):

.. code-block:: python

   >>> import investval as iv
   >>> ke = iv.cost_of_capital.capm_cost_of_equity(0.035, beta=0.80, equity_risk_premium=0.05)
   >>> ke
   0.075
   >>> iv.tvm.growing_perpetuity_present_value(2.22 * 1.035, rate=ke, growth=0.035)
   57.44...

The same call on arrays gives a sensitivity table in one line: rows are
costs of equity, columns stable growth rates.

.. code-block:: python

   >>> import numpy as np
   >>> rates = np.array([[0.07], [0.075], [0.08]])
   >>> growth = np.array([0.025, 0.03, 0.035])
   >>> iv.tvm.growing_perpetuity_present_value(2.22 * (1 + growth), rates, growth).round(2)
   array([[50.57, 57.16, 65.65],
          [45.51, 50.81, 57.44],
          [41.37, 45.73, 51.06]])

And pandas objects keep their labels:

.. code-block:: python

   >>> import pandas as pd
   >>> betas = pd.Series({"Con Ed": 0.80, "Exelon": 0.70})
   >>> iv.cost_of_capital.capm_cost_of_equity(0.035, betas, 0.05)
   Con Ed    0.075
   Exelon    0.070
   dtype: float64

Where next
==========

* The :doc:`user_guide/index` walks through the book chapter by chapter.
* :doc:`user_guide/pandas` shows sensitivity grids, labelled data and the
  invalid-input policy in depth.
* :doc:`book_map` tells you which module implements the chapter you are
  reading.
