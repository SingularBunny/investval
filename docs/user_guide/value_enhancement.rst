.. _ug-value-enhancement:

==================================
Value enhancement: DCF, EVA, CFROI
==================================

Most of the book takes the seat of a passive investor who values a firm as
it is run. Chapters 31 and 32 change seats: what can managers and owners
*do* to make a firm worth more, and how do the popular value-based
management tools, economic value added (EVA) and the cash flow return on
investment (CFROI), relate to a discounted cash flow (DCF) valuation? The
functions live in :mod:`investval.enhancement`.

What creates value
==================

A firm is worth the present value of the cash flows of its existing assets
and of its future growth, discounted at its cost of capital. An action
creates value only if it changes one of four things:

1. the cash flows from assets in place;
2. the expected growth, and only while new investment earns more than the
   cost of capital;
3. the length of the period of high growth and excess returns;
4. the cost of capital.

Actions that change none of these are value-neutral, however much
attention they get: stock dividends and splits, accounting changes that do
not affect taxes, structuring acquisitions to avoid goodwill, a new name.
They may move the *price*, as signals or through liquidity, but not the
value.

:func:`~investval.enhancement.firm_value_from_drivers` values a firm from
exactly these drivers: current operating income and tax rate, the
reinvestment rate and return on capital (their product is the growth
rate), the number of high-growth years, the cost of capital, and a stable
phase reached after an optional linear transition.

Cash flows from assets in place
===============================

Continue, liquidate or sell
---------------------------

An investment that earns less than its cost of capital should not be
dropped on that ground alone. Compare three values: continuing it (the
present value of its remaining cash flows), liquidating it today, and
selling it to the best buyer. :func:`~investval.enhancement.restructuring_choice`
picks the highest and reports the gain over continuing. Boeing's
information, space and defense division in 1998 (book illustration 31.1)
generated $393 million of cash flow growing 5 % a year with a 9 % cost of
capital, and a buyer offered $11 billion:

.. code-block:: python

   >>> from investval import tvm
   >>> from investval.enhancement import restructuring_choice
   >>> continuing = tvm.growing_perpetuity_present_value(393.0 * 1.05, 0.09, 0.05)
   >>> round(continuing)
   10316
   >>> res = restructuring_choice(continuing, divestiture_value=11_000.0)
   >>> res.action, round(res.value_increase)
   ('divest', 684)

The inputs broadcast, so a list of plants or divisions can be screened at
once; a Series of continuing values keeps its labels.

Efficiency, taxes, maintenance and working capital
--------------------------------------------------

Higher operating margins, a lower effective tax rate (the marginal rate
sets the tax benefit of debt, as in the book's Telesp example), less
maintenance capital expenditure and less non-cash working capital all
raise the cash flows of the same assets. Each comes with a catch: cost
cuts that eat into research or training sacrifice growth; maintenance
skipped today shortens the life of the assets; inventory and credit are
there to sell more.

For working capital the arithmetic is simple. A stable firm whose items all
grow at *g* must add :math:`WC \cdot g` of working capital each year; moving
to a smaller share of revenue releases cash once and raises every later
cash flow. Angelos Stores (illustration 31.4): after-tax operating income
$10 million, revenue $200 million, capital expenditure $5 million,
depreciation $3 million, working capital $40 million (20 % of revenue), 3 %
growth, 10 % cost of capital, and a plan to run with 10 % of revenue
(:func:`~investval.enhancement.working_capital_effect`):

.. code-block:: python

   >>> from investval.enhancement import working_capital_effect
   >>> res = working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, 0.10, 0.03, 0.10)
   >>> round(res.status_quo_fcff, 2), round(res.status_quo_value, 2)
   (7.04, 100.57)
   >>> round(res.fcff, 2), res.one_time_cash_flow, round(res.total_value, 2)
   (7.64, 20.0, 129.14)

An array of target ratios traces the book's figure 31.4, with the one-time
cash flow, the value of the assets and their total:

.. code-block:: python

   >>> import numpy as np
   >>> curve = working_capital_effect(10.0, 5.0, 3.0, 200.0, 40.0, np.array([0.0, 0.1, 0.2, 0.3]), 0.03, 0.10)
   >>> curve.total_value.round(2)
   array([157.71, 129.14, 100.57,  72.  ])

The book calls the assumption behind it unrealistic: revenue and growth are
held fixed while inventory and credit shrink.

Expected growth
===============

Growth in operating income equals the reinvestment rate times the return on
capital. Reinvesting more raises growth but lowers today's free cash flow,
:math:`EBIT(1-t)(1 - RR)`; the net effect is positive only when the
*marginal* return on capital exceeds the cost of capital. A firm stuck in a
business that cannot earn its cost of capital creates value by investing
less. The box "less is more" (ch. 31): $10 million of after-tax operating
income, half of it reinvested at 6 % (3 % growth), a 10 % cost of capital:

.. code-block:: python

   >>> from investval.enhancement import firm_value_from_drivers
   >>> as_is = firm_value_from_drivers(
   ...     10.0, 0.0, 0.5, 0.06, 0, 0.10, stable_growth=0.03, stable_reinvestment_rate=0.5
   ... )
   >>> stopped = firm_value_from_drivers(
   ...     10.0, 0.0, 0.0, 0.06, 0, 0.10, stable_growth=0.0, stable_reinvestment_rate=0.0
   ... )
   >>> round(as_is.value, 2), round(stopped.value, 2)
   (73.57, 100.0)

:func:`~investval.enhancement.value_driver_sensitivity` reruns a valuation
with one driver changed at a time, the analysis behind the book's figure
31.5 (Boeing loses value by reinvesting more at a 6.59 % return; Home
Depot, earning 16.38 %, gains):

.. code-block:: python

   >>> from investval.enhancement import value_driver_sensitivity
   >>> base = dict(
   ...     ebit=10.0, tax_rate=0.0, reinvestment_rate=0.5, roc=0.06, n_years=5,
   ...     cost_of_capital=0.10, stable_growth=0.03, stable_roc=0.06,
   ... )
   >>> table = value_driver_sensitivity(
   ...     firm_value_from_drivers,
   ...     base,
   ...     {"reinvestment_rate": [-0.2, 0.2], "roc": [0.06], "cost_of_capital": [-0.01]},
   ... )
   >>> table["percent_change"].round(4)
   driver             change
   reinvestment_rate  -0.20     0.0582
                       0.20    -0.0635
   roc                 0.06     0.1354
   cost_of_capital    -0.01     0.1667
   Name: percent_change, dtype: float64

For firms that lose money, growth is better described by revenue growth, a
target operating margin and the sales-to-capital ratio
(:func:`investval.growth.revenue_projection`): raising any of the three
raises the cash flows, but prices that lift margins usually slow revenue
growth, and a high return on capital invites competitors.

The length of the high-growth period
====================================

Excess returns attract competition, so they last only as long as barriers
to entry: brands, patents and licences, switching costs, cost advantages.
Extending them adds value only when the firm earns more than its cost of
capital. With returns equal to the cost of capital a longer period should
add nothing; in the model it adds a little (721.6 with one year of high
growth, 729.5 with twenty, for the firm below if it earned only its 10 %
cost of capital), an
artefact of the book's two-stage convention: the last high-growth year
still reinvests at the high-growth rate, but the next year grows only at
the stable rate, so that reinvestment earns less than the cost of capital
(the notes of :func:`~investval.enhancement.firm_value_from_drivers` give
the exact size). :func:`~investval.enhancement.sensitivity_table` shows two
drivers at a time:

.. code-block:: python

   >>> from investval.enhancement import sensitivity_table
   >>> firm = dict(
   ...     ebit=100.0, tax_rate=0.3, reinvestment_rate=0.5, roc=0.15, n_years=5,
   ...     cost_of_capital=0.10, stable_growth=0.03, stable_roc=0.10,
   ... )
   >>> sensitivity_table(
   ...     firm_value_from_drivers, firm, ("cost_of_capital", [0.09, 0.11]), ("n_years", [5, 10])
   ... ).round(1)
   n_years             5       10
   cost_of_capital
   0.09             952.8  1056.9
   0.11             696.6   752.6

The cost of capital
===================

A lower cost of capital raises the value of the same cash flows. Firms can
make their products less discretionary (lower operating risk), turn fixed
costs into variable ones (lower operating leverage), move towards the debt
ratio that minimises the cost of capital, and match their debt to their
assets (maturity, currency, fixed or floating rates). Higher debt adds risk
to equity and to lenders; the aim is the highest firm value, not the lowest
cost of capital when leverage hurts operations.

SAP in 2005 (illustration 31.6) reinvested 57.42 % of its after-tax
operating income at a 19.93 % return, with almost no debt and an 8.68 %
cost of capital. Its status quo valuation, five years of 11.44 % growth and
a five-year transition to 3.41 % growth, a 6.62 % cost of capital and a
35 % tax rate:

.. code-block:: python

   >>> sap = firm_value_from_drivers(
   ...     1414.0 / (1 - 0.3654), 0.3654, 0.5742, 0.1993, 5, 0.0868,
   ...     stable_growth=0.0341, stable_reinvestment_rate=0.5154,
   ...     stable_cost_of_capital=0.0662, stable_tax_rate=0.35, n_transition_years=5,
   ... )
   >>> round(sap.high_growth, 4), round(sap.terminal_value), round(sap.value)
   (0.1144, 53500, 31583)

The book prints 31,615: its spreadsheet moves beta and the debt ratio
linearly to their stable values, while this function moves the cost of
capital itself (pass an explicit year-by-year path as ``cost_of_capital``
to replicate any other schedule). At a 30 % debt ratio SAP's cost of
capital falls to 7.95 %, the minimum of the book's table, and the value
per share rises from EUR 106.12 to EUR 118.50.

The value enhancement chain
---------------------------

The book's table 31.2 sorts these actions by how quickly they pay off and
how much the firm controls the result: quick fixes (divest or liquidate
assets worth more to others, drop costs that create no revenue or growth,
use the tax code, move towards the optimal debt ratio), incremental
actions (less working capital and maintenance spending, more reinvestment
at excess returns, financing matched to assets) and long-term actions
(pricing strategy, new brands, switching costs, lower operating risk).
Value enhancement is hard work, involves every part of the firm, has to be
tailored to the firm, and the stock price may not reward it right away.

Economic value added
====================

EVA measures the dollar excess return of the existing assets:

.. math::

    EVA = (ROC - k_c)\,C = EBIT(1 - t) - k_c\,C,

with operating income and capital adjusted as in a DCF valuation (operating
leases, R&D, one-time charges) and the cost of capital from market values
(:func:`~investval.enhancement.eva`;
:func:`~investval.enhancement.equity_eva` for banks and insurers, whose
capital is hard to define). The net present value of a project is the
present value of its EVA, so the value of a firm is

.. math::

    V = C_{aip} + PV(EVA_{aip}) + PV(EVA_{\text{future projects}}).

Illustration 32.1: $100 million in assets earning 15 %, $10 million
invested at the start of each of the next five years at 15 %, a 10 % cost
of capital; later investments earn only the cost of capital
(:func:`~investval.enhancement.firm_value_from_eva`):

.. code-block:: python

   >>> from investval.enhancement import firm_value_from_eva
   >>> res = firm_value_from_eva(
   ...     100.0, 0.15, 0.10, new_investments=[10.0] * 5, new_investment_roc=0.15
   ... )
   >>> round(res.value_of_assets_in_place, 2), round(res.pv_eva_future_projects, 2)
   (150.0, 20.85)
   >>> round(res.value, 2), round(res.market_value_added, 2)
   (170.85, 70.85)

The market value added (MVA, value minus capital,
:func:`~investval.enhancement.market_value_added`) is positive only when
returns exceed the cost of capital. Growth at the cost of capital adds
nothing: it is the combination of growth and excess returns that creates
value.

EVA and DCF give the same value
-------------------------------

For a growing firm, :func:`~investval.enhancement.eva_valuation` rolls the
capital forward with each year's reinvestment, charges each year's EVA on
the capital at the start of the year, and makes the terminal capital
consistent with the stable return on capital. Lululemon in 2011
(illustration 32.2), $ thousands: 17.5 % growth for five years, then a
transition to 3 % growth with a 10 % return on capital, along the book's
path of the cost of capital:

.. code-block:: python

   >>> from investval.enhancement import eva_valuation
   >>> rates = [0.105] * 5 + [0.0998, 0.0945, 0.0891, 0.0836, 0.078]
   >>> dcf = firm_value_from_drivers(
   ...     106_756.0, 0.0, 0.50, 0.35, 5, rates,
   ...     stable_growth=0.03, stable_roc=0.10, n_transition_years=5,
   ... )
   >>> proj = dcf.projection
   >>> res = eva_valuation(
   ...     358_394.0, proj["ebit_after_tax"], proj["reinvestment"], proj["discount_rate"],
   ...     stable_growth=0.03, stable_roc=0.10,
   ... )
   >>> round(res.pv_eva), round(res.pv_terminal_eva), round(res.pv_capital_adjustment)
   (990675, 679679, 922980)
   >>> round(res.value), round(dcf.value)
   (2951728, 2951728)

The book prints $2,951,809 thousand: its spreadsheet used the unrounded
costs of capital (9.9792 % for the 9.98 % shown, and so on). The two
valuations agree only if the operating income, the growth (reinvestment
times return on capital), the capital and the terminal assumptions are the
same in both.

How EVA can mislead
-------------------

* **Capital games.** Measuring capital lower shifts value from capital to
  EVA without changing it (book table 32.1); leasing assets or taking
  restructuring charges can raise EVA while value falls (table 32.2:
  capital $90 million earning $14.8 million, value down by $2 million, EVA
  up by $8 million).
* **Trading future growth for current EVA.** Raising the return on assets
  in place to 16 % at the cost of a 12 % return on new investments lifts
  EVA in the first years and lowers the value (table 32.3, check
  ``annual_eva``).
* **Risk shifting.** Higher returns bought with a higher cost of capital can
  raise every year's EVA and still lower the value (table 32.4: 16.25 %
  returns at an 11 % cost of capital give $167.31 million).
* EVA rises or falls relative to what the market already expects; neither
  its level nor its change predicts stock returns.

Cash flow return on investment
==============================

The CFROI is the internal rate of return of the existing assets in real
terms: the gross investment (book value plus accumulated depreciation,
restated for inflation, :func:`~investval.enhancement.gross_investment`),
the gross cash flow (after-tax operating income plus depreciation,
:func:`~investval.enhancement.gross_cash_flow`) earned each year of the
assets' original life, and the salvage value at the end
(:func:`~investval.enhancement.cfroi`). The alternative definition subtracts
the economic depreciation, the annual payment that funds the replacement of
the assets (:func:`~investval.enhancement.economic_depreciation`). Book
example (ch. 32): gross investment $2,431 million, gross cash flow $390
million for ten years, salvage value $607.8 million, real cost of capital
8 %:

.. code-block:: python

   >>> from investval.enhancement import cfroi
   >>> round(cfroi(2431.0, 390.0, 10, 607.8), 4)
   0.1171
   >>> round(cfroi(2431.0, 390.0, 10, 607.8, method="economic_depreciation", cost_of_capital=0.08), 4)
   0.1087

The two differ in what they assume about reinvesting the cash flows (at
the CFROI or at the cost of capital); they coincide when the economic
depreciation is computed at the CFROI. Compare the CFROI with the *real*
cost of capital, or pass ``inflation=`` to get a nominal rate.

A CFROI above the cost of capital does not mean the assets should be kept.
Three years on, the same asset is worth $2.5 billion and has seven years
left; its internal rate of return on what it could be sold for is only
6.80 %, below the 8 % cost of capital, so selling it would create value:

.. code-block:: python

   >>> round(cfroi(2500.0, 390.0, 7, 607.8), 4)
   0.068

In stable growth the value can be written in terms of the CFROI
(:func:`~investval.enhancement.firm_value_from_cfroi`); CFROI 30 %, gross
investment $100 million, capital expenditure $15 million, depreciation $10
million, a 40 % tax rate, a 10 % cost of capital and 5 % growth:

.. code-block:: python

   >>> from investval.enhancement import firm_value_from_cfroi
   >>> round(firm_value_from_cfroi(0.30, 100.0, 10.0, 0.40, 15.0, 0.0, 0.10, 0.05))
   140

:func:`~investval.enhancement.cfroi_value_components` splits the value into
the cash flows of assets in place over their remaining life and the excess
returns of new investments, which vanish when they earn the real cost of
capital. Like EVA, the CFROI can be raised while value falls: by shrinking
gross investment, by giving up growth, or by taking more risk; practitioners
let the CFROI of new investment fade towards the cost of capital over time.

References
==========

A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 31, "Value
enhancement: a discounted cash flow valuation framework", and ch. 32,
"Value enhancement: economic value added, cash flow return on investment,
and other tools".
