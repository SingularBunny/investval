.. _ug-fcff:

====================================
Free cash flow to the firm models
====================================

Dividend and FCFE models (:ref:`ug-ddm`, :ref:`ug-fcfe`) value the equity
of a firm directly. The alternative is to value the whole business - the
operating assets that all claimholders (stockholders, lenders, preferred
stockholders) share - by discounting the cash flows to the firm at the
weighted average cost of capital, and to subtract the debt at the end.
Chapter 15 of the book calls this the *cost of capital approach*; the
functions live in :mod:`investval.dcf`. The approach is easiest for firms
whose leverage is very high, very low or changing, where forecasting the
debt flows an equity model needs is hard.

Free cash flow to the firm
==========================

The free cash flow to the firm (FCFF) is what the operating assets
generate after taxes and reinvestment and before any payment to lenders.
There are two ways to measure it. Add up the cash flows of the claimholders,

.. math::

    FCFF = FCFE + \text{interest} (1 - t) + \text{principal repaid}
    - \text{new debt} + \text{preferred dividends},

(:func:`investval.dcf.fcff_from_fcfe`), or start from operating income,

.. math::

    FCFF = EBIT (1 - t) - (\text{capex} - \text{depreciation})
    - \Delta WC = EBIT (1 - t)(1 - \text{reinvestment rate}),

(:func:`investval.cashflows.fcff` for the components). FCFF contains no tax
benefit of interest: that benefit is already in the after-tax cost of debt
inside the cost of capital, and counting it in the cash flow too would
count it twice. The book's zero-growth firm (box "Will the equity value be
the same?"): net income of $83.202 million, no reinvestment and no new debt,
so FCFE is net income; interest of $28 million at a 40 % tax rate:

.. code-block:: python

   >>> from investval.dcf import fcff_from_fcfe
   >>> round(fcff_from_fcfe(83.202, 28.0, 0.40, 0.0), 3)
   100.002

which is its EBIT of $166.67 million times :math:`1 - 0.40`.

Other cash flow measures make hidden assumptions (book table 15.1).
Discounting EBITDA at the cost of capital assumes no taxes and that the firm
reinvests nothing, an aggressive liquidation that cannot go on forever.
Discounting after-tax operating income, :math:`EBIT (1 - t)`, assumes that
depreciation is reinvested to maintain the assets and nothing more: a firm
that lives forever but never grows.

Growth comes from reinvestment and the return on capital (:ref:`ug-growth`):
:math:`g = \text{reinvestment rate} \times ROC`. Operating income usually
grows more slowly than net income in high growth, because leverage pushes
the return on equity above the return on capital; in stable growth the two
must converge.

The stable growth model
=======================

A firm growing at a rate it can sustain forever is worth

.. math::

    V_0 = \frac{FCFF_1}{WACC - g_n}

(:func:`investval.dcf.fcff_stable`). Telesp, the telecom operator of Sao
Paulo, in 2010 (book illustration 15.1, BR millions): EBIT of 3544 taxed at
30 %, capital expenditure 1659, depreciation 1914, working capital up 1119;
invested capital at the end of 2009 of 10,057 + 8042 - 2277 (the book
misprints the cash as 12,277). A cost of equity of 7 % + 0.8 x 8 % =
13.4 %, a 9.5 % pre-tax cost of debt and market values of BR21,982 million
of equity and BR5519 million of debt:

.. code-block:: python

   >>> from investval.cost_of_capital import capm_cost_of_equity, cost_of_capital
   >>> from investval.dcf import fcff_stable
   >>> after_tax = 3544.0 * (1 - 0.30)
   >>> reinvestment_rate = (1659.0 - 1914.0 + 1119.0) / after_tax
   >>> roc = after_tax / (10_057.0 + 8042.0 - 2277.0)
   >>> g = reinvestment_rate * roc
   >>> round(reinvestment_rate, 4), round(roc, 4), round(g, 4)
   (0.3483, 0.1568, 0.0546)
   >>> wacc = cost_of_capital(
   ...     capm_cost_of_equity(0.07, 0.8, 0.08), 0.095, 0.30, equity=21_982.0, debt=5519.0
   ... ).cost_of_capital
   >>> round(wacc, 4)
   0.1205
   >>> fcff0 = after_tax + 1914.0 - 1659.0 - 1119.0
   >>> operating_assets = fcff_stable(fcff0 * (1 + g), wacc, g)
   >>> round(operating_assets), round(operating_assets + 1557.0 - 5519.0)
   (25895, 21933)

The book prints BR25,901 million and an equity value of BR21,939 million
(its spreadsheet carries a few more digits), against a market
capitalisation of BR21,982 million: fairly priced. Adding the cash and
marketable securities and subtracting the debt is the bridge from the
operating assets to equity; :ref:`ug-equity-value` covers it in detail.

Two conditions make the model meaningful. The growth rate must not exceed
the growth rate of the economy, in the currency and in the nominal or real
terms of the cost of capital; because the cost of capital is lower than the
cost of equity, the value is even more sensitive to growth than in an
equity model, so keep it below the risk-free rate. And the firm must look
stable: reinvestment consistent with growth, :math:`g_n / ROC` (net capital
expenditure in line with the industry and no permanently negative working
capital investment), and a beta between 0.8 and 1.2.

The circularity of market value weights
---------------------------------------

The cost of capital is computed with market value weights and then used to
estimate values that differ from them. If that bothers you, recompute the
weights with the estimated values until the two agree (box "Market value
weights, cost of capital and circular reasoning").
:func:`investval.dcf.fcff_stable_fixed_point` solves for that point
directly, holding the cost of equity fixed as the book does:

.. code-block:: python

   >>> from investval.dcf import fcff_stable_fixed_point
   >>> res = fcff_stable_fixed_point(
   ...     fcff0 * (1 + g), 0.134, 0.095, 0.30, 5519.0, g, cash=1557.0
   ... )
   >>> round(res.equity_value), round(res.cost_of_capital, 4)
   (21941, 0.1204)

The book's iteration converges to BR21,946 million; the closer the market
was to the estimate, the smaller the change.

The general model: high growth, then stable growth
===================================================

In general the value of the firm is the present value of the FCFF of the
forecast years plus the terminal value of the stable period:

.. math::

    V_0 = \sum_{t=1}^{n} \frac{FCFF_t}{\prod_{i=1}^{t} (1 + WACC_i)}
    + \frac{FCFF_{n+1} / (WACC_{st} - g_n)}{\prod_{i=1}^{n}
    (1 + WACC_i)}.

When the cost of capital changes over time, the cash flow of year *t* is
discounted with the product of all the earlier years' factors, not with
:math:`(1 + WACC_t)^{-t}`. Three functions cover the usual patterns, all
returning an :class:`~investval.dcf.FCFFResult` with the value of the
operating assets, the bridge to equity value per share and the projection:

* :func:`investval.dcf.fcff_two_stage` - constant high growth for *n*
  years, then stable growth;
* :func:`investval.dcf.fcff_three_stage` - a transition in which growth,
  the reinvestment rate and the cost of capital move linearly to their
  stable values;
* :func:`investval.dcf.fcff_n_stage` - any year-by-year path of growth,
  tax rates, reinvestment rates and costs of capital.

The terminal value uses the stable reinvestment rate :math:`g_n / ROC_{st}`
(give ``stable_roc``, or ``stable_reinvestment_rate`` directly), not the
high-growth reinvestment, and the stable tax rate. Setting the stable
return on capital equal to the stable cost of capital, as the book often
does, assumes that growth stops creating value.

Mind the book's timing, which the functions follow: year 1's income is the
base year's grown at the first growth rate, and each year reinvests what
its own growth needs. With every return on capital equal to the cost of
capital, the value is next year's after-tax operating income divided by
the cost of capital, so growth after the first year adds nothing; a growth
rate that changes leaves a small residue, because the last high-growth
year reinvests for the old rate while income grows at the new one (Notes of
:func:`investval.dcf.fcff_n_stage`). Per-year inputs given as Series are
matched by year label, not by position.

Two stages: Target, with leases as debt
---------------------------------------

Target in 2010 (book illustration 15.2, $ millions). Treating its
operating leases as debt adds the lease debt (about $2436 million) to
borrowing and raises operating income to $5346 million. The return on
capital is 10.75 % and the reinvestment rate is expected to return to 40 %,
so operating income grows 4.30 % a year for five years; the cost of capital
is 6.74 % (cost of equity 8.75 %, after-tax cost of debt 2.93 %, debt with
leases 34.59 % of capital). Then growth falls to 3 % and the return on
capital to the cost of capital:

.. code-block:: python

   >>> from investval.dcf import fcff_two_stage
   >>> ke = capm_cost_of_equity(0.035, 1.05, 0.05)
   >>> wacc = cost_of_capital(ke, 0.045, 0.35, equity=34_346.0, debt=18_162.0).cost_of_capital
   >>> roc = 5346.0 * (1 - 0.35) / (16_814.0 + 2353.0 + 15_347.0 - 2200.0)
   >>> target = fcff_two_stage(
   ...     5346.0,
   ...     0.35,
   ...     0.40 * roc,
   ...     5,
   ...     wacc,
   ...     0.03,
   ...     reinvestment_rate=0.40,
   ...     stable_roc=wacc,
   ...     cash=1712.0,
   ...     debt=18_162.0,
   ...     shares_outstanding=689.13,
   ... )
   >>> target.projection[["ebit_after_tax", "reinvestment", "fcff", "present_value"]].round(0)
           ebit_after_tax  reinvestment    fcff  present_value
   period
   1               3624.0        1450.0  2175.0         2037.0
   2               3780.0        1512.0  2268.0         1991.0
   3               3943.0        1577.0  2366.0         1946.0
   4               4112.0        1645.0  2467.0         1901.0
   5               4289.0        1716.0  2574.0         1858.0
   >>> round(target.stable_reinvestment_rate, 4), round(target.terminal_value)
   (0.4454, 65597)
   >>> round(target.equity_value), round(target.value_per_share, 2)
   (40635, 58.97)

A value of $58.97 a share, about 20 % above the price of $49 in May 2011.
Treating the leases as operating expenses instead gives $59.50 a share: the
return on capital (11.39 % against 10.75 %) and the cost of capital (6.92 %
against 6.74 %) both move, and what matters is the excess return, the
difference between them.

Three stages: Amgen, with R&D as capital
----------------------------------------

Amgen in March 2009 (book illustration 15.3, $ millions). Capitalising its
research and development (:func:`investval.accounting.capitalize_rd`)
gives after-tax operating income of $5811 million (at an effective tax rate
of 20 %), a 17.17 % return on capital and a 34.13 % reinvestment rate:
growth of 5.86 % for five years at an 11.23 % cost of capital. Over the
next five years growth falls to 3 %, the reinvestment rate to 30 % (a 10 %
stable return on capital) and the cost of capital to 8.23 %; in stable
growth the tax rate rises to the marginal 35 %:

.. code-block:: python

   >>> from investval.dcf import fcff_three_stage
   >>> amgen = fcff_three_stage(
   ...     5811.0 / 0.80,
   ...     0.20,
   ...     0.0586,
   ...     5,
   ...     5,
   ...     0.1123,
   ...     0.03,
   ...     reinvestment_rate=0.3413,
   ...     stable_roc=0.10,
   ...     stable_cost_of_capital=0.0823,
   ...     stable_tax_rate=0.35,
   ...     cash=9552.0,
   ...     debt=9714.0,
   ... )
   >>> amgen.projection["discount_rate"].round(4).tolist()
   [0.1123, 0.1123, 0.1123, 0.1123, 0.1123, 0.1063, 0.1003, 0.0943, 0.0883, 0.0823]
   >>> amgen.projection["fcff"].round(0).tolist()
   [4052.0, 4289.0, 4541.0, 4807.0, 5089.0, 5425.0, 5751.0, 6063.0, 6355.0, 6624.0]
   >>> round(amgen.terminal_fcff), round(amgen.value), round(amgen.equity_value)
   (5543, 69599, 69437)

The book prints $69,598 million of operating assets and $69,436 million of
equity, $67.16 a share against a price of $47.47; without capitalising R&D
the same valuation gives $48.24. Capitalising R&D raises the value of firms
whose research has paid off in growth and lowers it for those whose
research has not.

Valuing in another currency
---------------------------

Gerdau Steel (book illustration 15.4) earns half its revenue in Brazil; the
book values it in US dollars, converting each year's reais cash flows at
exchange rates that drift with the inflation differential (2 % for the
dollar, 5 % for the real). Valuing it in reais instead requires a reais
cost of capital and stable growth rate, converted with the same
inflation rates (:func:`investval.rates.convert_rate_currency`):

.. code-block:: python

   >>> from investval.rates import convert_rate_currency
   >>> round(convert_rate_currency(0.1079, 0.02, 0.05), 4)
   0.1405
   >>> gerdau = fcff_two_stage(
   ...     8005.0,
   ...     0.34,
   ...     0.60 * 0.16,
   ...     5,
   ...     0.1405,
   ...     0.0603,
   ...     reinvestment_rate=0.60,
   ...     stable_reinvestment_rate=0.3457,
   ...     stable_cost_of_capital=0.1189,
   ... )
   >>> gerdau.projection["fcff"].round(0).tolist()
   [2316.0, 2539.0, 2782.0, 3049.0, 3342.0]

Done consistently, both currencies give the same value; the book's two
valuations ($26,996 million and R$59,261 million / 2.252 = $26,315 million)
differ because of rounding in its reais terminal value, which its printed
inputs put at R$98,913 million rather than R$96,230 million.

Firm or equity valuation: will they agree?
==========================================

Valued with consistent assumptions about leverage, the firm approach (value
the firm, subtract debt) and the equity approach give the same equity
value. For the zero-growth firm above - EBIT $166.67 million, a 40 % tax
rate, equity worth $600 million at a 13.87 % cost of equity, debt of $400
million at 7 % - the cost of capital is 10 %:

.. code-block:: python

   >>> from investval.cost_of_capital import wacc
   >>> kc = wacc(0.1387, 0.07, 0.40, 400.0 / 1000.0)
   >>> firm = fcff_stable(166.67 * (1 - 0.40), kc, 0.0)
   >>> round(firm - 400.0), round((166.67 - 0.07 * 400.0) * (1 - 0.40) / 0.1387)
   (600, 600)

Even this simple case rests on three assumptions: the values in the weights
of the cost of capital equal the estimated values; no non-operating items
separate operating income from net income; and interest equals the pre-tax
cost of debt times the market value of debt (old debt at other rates breaks
it). With growth, the firm must also borrow enough each year to keep the
debt ratio that the cost of capital assumes.

Net debt or gross debt
----------------------

The book values firms on gross debt: cash is added to the operating assets
and all the debt is subtracted. Valuing on net debt (debt minus cash) in the
weights and at the end splits the firm into a riskless cash business
financed with riskless debt and an operating business financed with the
rest, whose debt must cost more than the firm's observed rate
(:func:`investval.dcf.net_debt_cost_of_debt`). $400 million of debt at 7 %
and $200 million of cash earning 5 %:

.. code-block:: python

   >>> from investval.dcf import net_debt_cost_of_debt
   >>> round(net_debt_cost_of_debt(0.07, 400.0, 200.0, 0.05), 4)
   0.09

Net debt can be negative, and holding a net debt ratio constant in a
growing firm requires its cash to grow; gross debt avoids both problems.

Pitfalls
========

* **Double counting the tax benefit.** FCFF is before interest and without
  its tax saving; the saving is in the after-tax cost of debt.
* **Stable growth too high.** The cost of capital is lower than the cost of
  equity, so the terminal value explodes faster as growth approaches it.
* **Reinvestment unrelated to growth.** Cutting capital expenditure
  relative to depreciation inflates FCFF; tie reinvestment to growth with
  :math:`g / ROC`.
* **Debt in the bridge inconsistent with the cost of capital.** Subtract at
  least the debt used in the weights, including the debt value of leases.
* **A debt ratio implies future borrowing.** A constant 30 % market debt
  ratio means a growing firm will borrow more and more; the tax benefits of
  that future debt are in today's value. The APV approach (:ref:`ug-apv`)
  works with the debt in dollars instead.
* **Surviving to the terminal value.** FCFF looks through the debt burden:
  a firm with $100 million of FCFF and -$50 million of FCFE must raise
  equity or fail, which the firm value does not show.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 15, "Firm valuation: cost of capital and adjusted present value
approaches".
