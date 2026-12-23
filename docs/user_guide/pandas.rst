.. _ug-pandas:

====================================
Arrays, pandas and sensitivity grids
====================================

investval formulas are written once and work on three kinds of input: a
float for a quick calculation, a NumPy array for scenario and sensitivity
analysis, and pandas objects for labelled data such as a universe of firms.
This page shows the three uses and the rules behind them.

Floats
======

A float in gives a Python float out, so results print cleanly and compare
with ``==`` as you expect:

.. code-block:: python

   >>> import investval as iv
   >>> iv.cost_of_capital.wacc(0.10, cost_of_debt=0.06, tax_rate=0.40, debt_to_capital=0.30)
   0.0808

Arrays and broadcasting
=======================

Arrays broadcast against each other with NumPy rules. Give one input a
column shape and another a row shape and you get a table of every
combination: here the value of a growing perpetuity for three discount rates
(rows) and three growth rates (columns):

.. code-block:: python

   >>> import numpy as np
   >>> rates = np.array([[0.08], [0.09], [0.10]])
   >>> growth = np.array([0.02, 0.03, 0.04])
   >>> iv.tvm.growing_perpetuity_present_value(100.0, rates, growth).round(1)
   array([[1666.7, 2000. , 2500. ],
          [1428.6, 1666.7, 2000. ],
          [1250. , 1428.6, 1666.7]])

pandas objects
==============

A Series or DataFrame passes through the arithmetic with its labels, so a
column of betas becomes a column of costs of equity indexed by ticker:

.. code-block:: python

   >>> import pandas as pd
   >>> firms = pd.DataFrame(
   ...     {"beta": [1.2, 0.8, 1.0], "debt_to_equity": [0.5, 0.1, 0.3]},
   ...     index=["AAA Corp", "BBB Inc", "CCC plc"],
   ... )
   >>> unlevered = iv.cost_of_capital.unlever_beta(firms["beta"], firms["debt_to_equity"], 0.25)
   >>> unlevered.round(3)
   AAA Corp    0.873
   BBB Inc     0.744
   CCC plc     0.816
   dtype: float64

Pandas semantics apply: arithmetic between two Series aligns on the index,
so mismatched labels give ``NaN`` rather than silently pairing the wrong
rows. Year-by-year projections and comparison tables come back as
DataFrames, ready for ``.plot()`` or ``.to_excel()``.

Invalid inputs
==============

Some inputs make a formula meaningless: a stable growth rate at or above the
discount rate, a negative volatility. By default investval raises
``ValueError`` - a wrong valuation is worse than an exception. In a grid,
though, a few meaningless cells should not stop the calculation. Change the
policy for a block of code:

.. code-block:: python

   >>> rates = np.array([[0.03], [0.05]])
   >>> with iv.config_context(invalid="nan"):
   ...     iv.tvm.growing_perpetuity_present_value(1.0, rates, np.array([0.02, 0.04]))
   array([[100.        ,          nan],
          [ 33.33333333, 100.        ]])

``invalid="warn"`` does the same but emits
:class:`~investval.exceptions.InvalidInputWarning`; :func:`investval.set_config`
changes the policy for the rest of the session.

Result objects
==============

Models return frozen dataclasses. Read fields as attributes, convert them
with ``to_dict()`` or ``to_series()``, print a report with ``summary()``;
Jupyter renders them as tables:

.. code-block:: python

   >>> from investval.dcf import discount_cash_flows
   >>> res = discount_cash_flows([100.0, 110.0], 0.10, terminal_value=1500.0)
   >>> round(res.pv_terminal_value, 2)
   1239.67
   >>> res.to_series()
   value                1421.487603
   pv_cash_flows         181.818182
   terminal_value            1500.0
   pv_terminal_value    1239.669421
   Name: DCFResult, dtype: object
