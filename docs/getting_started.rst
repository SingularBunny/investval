.. _getting-started:

===============
Getting started
===============

You do not need the book to use investval. Every function documents its
inputs and their units, the formula it computes and a runnable example, and
the user guide explains each method. The references to the book (chapter, illustration, page of the Russian
edition) are there so that readers of the book can find the method behind
a function, and the other way round.

Installation
============

investval needs Python 3.12 or newer and depends only on NumPy, SciPy and
pandas. It is not published on PyPI; install it from a copy of the
repository, in the repository folder::

    pip install .

For development the project uses `uv <https://docs.astral.sh/uv/>`_, a
package and environment manager::

    uv sync          # creates .venv with the package and the development tools
    uv run pytest    # runs the tests, the docstring examples and these pages

Import convention::

    import investval as iv

Conventions in one minute
=========================

* **Rates are decimals.** ``0.08`` means 8 %; growth rates, margins, payout
  ratios and tax rates too.
* **Cash flows arrive at the end of each year** unless a function has a
  ``mid_year`` switch.
* **Same kind in, same kind out.** A float gives a float, an array an
  array, a pandas Series a Series with the same index. When inputs are
  mixed, any pandas input makes the result pandas; otherwise any array makes
  it an array. Series are matched by label, as in pandas arithmetic.
* **Invalid inputs raise** by default, for example a stable growth rate that
  is not below the discount rate. In a sensitivity grid the offending cells
  can become ``nan`` instead (see the end of this page).
* **Models return result objects.** A model with several outputs returns a
  frozen dataclass: read its fields as attributes, print ``summary()``.
  Single formulas return plain numbers.

A first valuation
=================

The book opens its chapter on dividend discount models with Consolidated
Edison, a regulated utility: dividends of $2.22 per share in 2010, a beta
of 0.80, a risk-free rate of 3.5 % and an equity risk premium of 5 %
(illustration 13.1). Two formulas do the work. The capital asset pricing
model gives the cost of equity,

.. math::

   k_e = r_f + \beta \times \text{equity risk premium},

and the Gordon growth model values a stock whose dividend grows at a
constant rate :math:`g` forever, from next year's dividend :math:`D_1`:

.. math::

   P = \frac{D_1}{k_e - g}.

With a stable growth rate equal to the risk-free rate:

.. code-block:: python

   >>> import investval as iv
   >>> ke = iv.cost_of_capital.capm_cost_of_equity(
   ...     riskfree_rate=0.035, beta=0.80, equity_risk_premium=0.05
   ... )
   >>> round(ke, 4)
   0.075
   >>> round(iv.dcf.ddm_gordon(next_dividend=2.22 * 1.035, cost_of_equity=ke, growth=0.035), 2)
   57.44

The book prints $57.46 because it starts from the unrounded 2010 dividend,
about $2.2208, which it shows as $2.22.
:doc:`book_errata` lists every such difference.

The same call on arrays gives a sensitivity table in one line: rows are
costs of equity, columns stable growth rates.

.. code-block:: python

   >>> import numpy as np
   >>> rates = np.array([[0.07], [0.075], [0.08]])
   >>> growth = np.array([0.025, 0.03, 0.035])
   >>> iv.dcf.ddm_gordon(
   ...     next_dividend=2.22 * (1 + growth), cost_of_equity=rates, growth=growth
   ... ).round(2)
   array([[50.57, 57.16, 65.65],
          [45.51, 50.81, 57.44],
          [41.37, 45.73, 51.06]])

pandas objects keep their labels:

.. code-block:: python

   >>> import pandas as pd
   >>> betas = pd.Series({"Con Ed": 0.80, "Exelon": 0.70})
   >>> iv.cost_of_capital.capm_cost_of_equity(
   ...     riskfree_rate=0.035, beta=betas, equity_risk_premium=0.05
   ... )
   Con Ed    0.075
   Exelon    0.070
   dtype: float64

A model with several outputs returns a result object. Here the Procter &
Gamble two-stage dividend model of illustration 13.3. Earnings per share of
$3.82 grow 10 % a year for five years with half paid out, then 3 % forever.
In stable growth the return on equity is 12 %, which sets the payout ratio
at 1 - 3 %/12 % = 75 %, and the cost of equity rises from 8 % to 8.5 %:

.. code-block:: python

   >>> res = iv.dcf.ddm_two_stage(
   ...     base_eps=3.82, high_growth=0.10, n_years=5, cost_of_equity=0.08,
   ...     stable_growth=0.03, payout_ratio=0.50, stable_roe=0.12, stable_cost_of_equity=0.085,
   ... )
   >>> round(res.value, 2), round(res.pv_terminal_value, 2)
   (68.9, 58.81)
   >>> res.projection[["eps", "dps"]].round(2).head(2)
            eps   dps
   period
   1       4.20  2.10
   2       4.62  2.31

When some inputs make the formula meaningless, the default is an exception.
For a grid, switch the meaningless cells to ``nan`` for a block of code:

.. code-block:: python

   >>> with iv.config_context(invalid="nan"):
   ...     grid = iv.tvm.growing_perpetuity_present_value(
   ...         next_payment=1.0, rate=np.array([[0.03], [0.05]]),
   ...         growth=np.array([0.02, 0.04]),
   ...     )
   >>> grid.round(2)
   array([[100.  ,    nan],
          [ 33.33, 100.  ]])

Where next
==========

* :doc:`tutorial` values one company from start to finish.
* The :doc:`user_guide/index` walks through the book chapter by chapter.
* :doc:`user_guide/pandas` shows sensitivity grids, labelled data and the
  invalid-input policy in depth.
* :doc:`book_map` tells readers of the book which module implements each
  chapter.
