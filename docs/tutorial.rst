.. _tutorial:

==============================
Tutorial: a complete valuation
==============================

This page values one company from start to finish, in the order the book
builds a discounted cash flow valuation: the discount rate (chapter 8), the
cash flow (chapter 10), growth (chapter 11), the choice of model (chapter
34), the model itself (chapter 15), the step from the value of the firm to
the value per share (chapter 16) and how much the answer depends on the
inputs. Each step names the user-guide page that explains the method on the
book's own examples.

The company, Kettle Corp, a maker of kitchen appliances, is invented, so
that every input is visible and nothing depends on market data. Amounts are
in millions of dollars.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Input
     - Value
   * - Operating income (EBIT) last year; marginal tax rate
     - 150; 25 %
   * - Capital expenditure; depreciation
     - 90; 60
   * - Increase in non-cash working capital last year
     - 10
   * - Capital invested at the start of the year (book debt plus book
       equity minus cash)
     - 750
   * - Market value of equity (100 million shares at $12); of debt
     - 1,200; 400
   * - Interest expense; cash
     - 24; 50
   * - Options held by employees
     - 5 million, exercise price $10
   * - Ten-year Treasury rate; equity risk premium
     - 4 %; 5 %
   * - Plans
     - borrow more over the next years, so the debt ratio will change

Step 1: the discount rate
=========================

A beta estimated from Kettle's own stock returns would have a large standard
error. The book's alternative, the *bottom-up beta*, averages the betas of
comparable firms after removing the effect of their debt ("unlevering"), then
adds back Kettle's own debt ("relevering"). See :doc:`user_guide/cost_of_capital`.

.. code-block:: python

   >>> import pandas as pd
   >>> import investval as iv
   >>> from investval import cost_of_capital as cc
   >>> peers = pd.DataFrame(
   ...     {"beta": [1.10, 0.90, 1.25, 1.00], "debt_to_equity": [0.30, 0.20, 0.50, 0.40]},
   ...     index=["Peer A", "Peer B", "Peer C", "Peer D"],
   ... )
   >>> unlevered = cc.comparables_unlevered_beta(peers["beta"], peers["debt_to_equity"], 0.25)
   >>> round(unlevered, 4)
   0.8416
   >>> beta = cc.lever_beta(unlevered, debt_to_equity=400 / 1200, tax_rate=0.25)
   >>> cost_of_equity = cc.capm_cost_of_equity(0.04, beta, equity_risk_premium=0.05)
   >>> round(beta, 3), round(cost_of_equity, 4)
   (1.052, 0.0926)

Kettle has no bond rating. The book gives it a *synthetic* one from its
interest coverage ratio (operating income over interest expense) and reads
the default spread of that rating from a table of January 2011; for real
work, pass a current table through the ``table`` argument.

.. code-block:: python

   >>> coverage = cc.interest_coverage_ratio(150.0, 24.0)
   >>> coverage, cc.synthetic_rating(coverage), cc.synthetic_default_spread(coverage)
   (6.25, 'A', 0.01)
   >>> cost_of_debt = cc.pretax_cost_of_debt(0.04, cc.synthetic_default_spread(coverage))
   >>> wacc = cc.cost_of_capital(cost_of_equity, cost_of_debt, 0.25, equity=1200.0, debt=400.0)
   >>> round(wacc.cost_of_capital, 4), wacc.debt_weight
   (0.0788, 0.25)

The cost of capital weights the cost of equity (9.26 %) and the after-tax
cost of debt (5 % × 0.75 = 3.75 %) by market values.

Step 2: the cash flow
=====================

The free cash flow to the firm is what is left of after-tax operating income
once the firm has paid for its growth: net capital expenditure (capital
expenditure minus depreciation) and the increase in working capital. See
:doc:`user_guide/cashflows`.

.. code-block:: python

   >>> from investval import accounting, cashflows, growth
   >>> cashflows.fcff(150.0, tax_rate=0.25, net_capex=90.0 - 60.0, change_in_working_capital=10.0)
   72.5

Of the 112.5 earned after taxes, 40 went back into the business.

Step 3: growth
==============

Growth has to be paid for. Operating income can only grow as fast as the
share of it that is reinvested (the reinvestment rate) times the return
earned on new investment, approximated by the return on capital. See
:doc:`user_guide/growth`.

.. code-block:: python

   >>> rr = growth.reinvestment_rate(90.0, 60.0, 10.0, ebit=150.0, tax_rate=0.25)
   >>> roc = accounting.return_on_capital(150.0, 0.25, invested_capital=750.0)
   >>> round(rr, 4), roc
   (0.3556, 0.15)
   >>> g = growth.fundamental_growth_ebit(rr, roc)
   >>> round(g, 4)
   0.0533

Step 4: which model
===================

Chapter 34 of the book turns the choice of model into rules: which cash flow
to discount depends on whether leverage will change, the growth pattern on
how far growth exceeds the growth of the economy. See
:doc:`user_guide/model_selection`.

.. code-block:: python

   >>> choice = iv.dcf.choose_dcf_model(growth=g, economy_growth=0.03, stable_leverage=False)
   >>> choice.cash_flow, choice.growth_pattern, choice.function
   ('fcff', 'two_stage', 'investval.dcf.fcff_two_stage')

The result also lists the reasons, with the pages of the book
(``choice.reasons``).

Step 5: the value of the firm
=============================

The two-stage model grows operating income at 5.33 % for five years with the
current reinvestment rate, then at a stable 2.5 % forever, below the 4 %
risk-free rate as the book requires. In stable growth the firm earns a 10 %
return on new investment, so it needs to reinvest 2.5 % / 10 % = 25 % of its
after-tax operating income. See :doc:`user_guide/fcff`.

.. code-block:: python

   >>> res = iv.dcf.fcff_two_stage(
   ...     150.0, 0.25, g, 5, wacc.cost_of_capital, 0.025,
   ...     reinvestment_rate=rr, stable_roc=0.10,
   ...     cash=50.0, debt=400.0, shares_outstanding=100.0,
   ... )
   >>> res.projection[["ebit", "reinvestment", "fcff", "present_value"]].round(1)
            ebit  reinvestment  fcff  present_value
   period
   1       158.0          42.1  76.4           70.8
   2       166.4          44.4  80.4           69.1
   3       175.3          46.7  84.7           67.5
   4       184.7          49.2  89.2           65.9
   5       194.5          51.9  94.0           64.3
   >>> round(res.value, 1), round(res.pv_terminal_value, 1)
   (1763.3, 1425.7)

Four fifths of the value of the operating assets comes from the years after
the forecast, which is typical and the reason the stable-growth inputs
deserve as much care as the forecast.

Step 6: the value per share
===========================

Adding cash and subtracting debt gives the value of equity; dividing by the
number of shares gives $14.13. The employee options are a claim on the same
equity. The treasury stock approach, the simplest of the three approaches in
chapter 16, assumes they are exercised now and the proceeds join the equity.
See :doc:`user_guide/equity_value`.

.. code-block:: python

   >>> round(res.equity_value, 1), round(res.value_per_share, 2)
   (1413.3, 14.13)
   >>> round(iv.dcf.value_per_share_treasury_stock(res.equity_value, 100.0, n_options=5.0, strike=10.0), 2)
   13.94

At $12 the stock trades about 14 % below this estimate.

Step 7: how much the answer depends on the inputs
=================================================

The cost of capital and the stable growth rate are the two inputs analysts
argue about most. A table of values per share over both, built with pandas:

.. code-block:: python

   >>> costs = [0.07, 0.08, 0.09]
   >>> stable = [0.02, 0.025, 0.03]
   >>> grid = pd.DataFrame(
   ...     {
   ...         gn: [
   ...             iv.dcf.fcff_two_stage(
   ...                 150.0, 0.25, g, 5, k, gn, reinvestment_rate=rr, stable_roc=0.10,
   ...                 cash=50.0, debt=400.0, shares_outstanding=100.0,
   ...             ).value_per_share
   ...             for k in costs
   ...         ]
   ...         for gn in stable
   ...     },
   ...     index=pd.Index(costs, name="cost_of_capital"),
   ... )
   >>> grid.columns.name = "stable_growth"
   >>> grid.round(2)
   stable_growth    0.020  0.025  0.030
   cost_of_capital
   0.07             16.93  17.73  18.71
   0.08             13.37  13.74  14.18
   0.09             10.83  10.99  11.17

The market price of $12 corresponds to a cost of capital of about 8.6 %.
The value is far more sensitive to the cost of capital than to stable
growth: one percentage point of cost of capital moves it by about $3, a full
point of stable growth by less than $1. For a full distribution of values instead of a
grid, draw the inputs from probability distributions with
:func:`investval.probabilistic.simulate` (chapter 33,
:doc:`user_guide/probabilistic`).

Where next
==========

* Value the same company with multiples of comparable firms:
  :doc:`user_guide/multiples`.
* Special cases (banks, loss-making, young or private firms, acquisitions):
  the corresponding pages of the :doc:`user_guide/index`.
* The full list of functions: :doc:`api/index`.
