.. _ug-apv:

==========================
Adjusted present value
==========================

The cost of capital approach (:ref:`ug-fcff`) folds the effects of debt into
the discount rate. The adjusted present value (APV) approach keeps them
apart: value the business as if it had no debt, then add what borrowing a
given amount does to value - the tax savings on interest, less the expected
cost of the bankruptcy it makes more likely. Chapter 15 of the book develops
it; the functions live in :mod:`investval.dcf`.

.. math::

    V_L = V_U + PV(\text{tax benefits}) - \pi_a \, BC.

The approach is natural when debt is set in dollars with a known repayment
schedule - leveraged buyouts, project finance - rather than as a ratio of
value.

Step 1: the unlevered firm
==========================

Discount the free cash flows to the firm at the unlevered cost of equity,
the cost of equity of the firm without debt (from the unlevered beta,
:func:`investval.cost_of_capital.unlever_beta`). For a firm in stable
growth, :math:`V_U = FCFF_1 / (k_u - g)`. J. Crew, the clothing retailer
bought in a leveraged buyout in 2010 (book illustration 15.5, $ millions):
an unlevered beta of 1.00, a 3.5 % risk-free rate and a 5 % premium give
:math:`k_u = 8.5 \%`; operating income of $230 million taxed at 35 %, 3.5 %
growth forever and a 14 % return on capital, so 25 % of after-tax income is
reinvested:

.. code-block:: python

   >>> from investval.cost_of_capital import capm_cost_of_equity
   >>> from investval.dcf import fcff_stable
   >>> ku = capm_cost_of_equity(0.035, 1.00, 0.05)
   >>> fcff = 230.0 * (1 - 0.35) * (1 - 0.035 / 0.14)
   >>> unlevered = fcff_stable(fcff * 1.035, ku, 0.035)
   >>> round(fcff, 3), round(unlevered)
   (112.125, 2321)

Step 2: the tax benefits of debt
================================

Interest saves :math:`t \times k_d \times D` of taxes a year. Discounted at
the pre-tax cost of debt - the risk of the debt that generates them - the
savings of a permanent debt are worth :math:`t D`, independent of the
interest rate. A debt that is paid down needs a schedule
(:func:`investval.dcf.debt_tax_benefits`). J. Crew borrowed $1.85 billion at
7 % (a BB rating) and plans to repay it in equal parts down to $500 million
in year 10, keeping that debt forever:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.dcf import debt_tax_benefits
   >>> debt = np.linspace(1850.0, 500.0, 10)
   >>> tb = debt_tax_benefits(debt, 0.07, 0.35)
   >>> tb.projection[["debt", "interest_expense", "tax_benefit", "present_value"]].round(2).head(3)
            debt  interest_expense  tax_benefit  present_value
   period
   1      1850.0             129.5        45.33          42.36
   2      1700.0             119.0        41.65          36.38
   3      1550.0             108.5        37.98          31.00
   >>> round(tb.terminal_value, 2), round(tb.pv_terminal_value, 2), round(tb.value, 2)
   (175.0, 88.96, 305.45)

The benefits of the $500 million kept after year 10 are a perpetuity,
:math:`12.25 / 0.07 = 175` at year 10, worth $88.96 million today. Use the
marginal tax rate (zero in years with operating losses). Some variants
discount the benefits at the unlevered cost of equity or the cost of
capital (``discount_rate=``, which needs ``cost_of_debt`` to compute the
interest), which brings the result closer to the cost of capital approach.

Step 3: the expected cost of bankruptcy
=======================================

Borrowing raises the probability of default and with it the expected cost
of bankruptcy: probability times cost
(:func:`investval.dcf.expected_bankruptcy_cost`). Neither is observable.
The book infers the probability from the bond rating, actual or synthetic
(:func:`investval.cost_of_capital.synthetic_rating`), with the default rates
of each rating class (table 15.2, ten-year cumulative default rates for
1999-2008 from Altman, :func:`investval.dcf.rating_default_probability`):

.. code-block:: python

   >>> from investval.dcf import rating_default_probability
   >>> rating_default_probability(["AAA", "A", "BBB", "BB", "B", "CCC"])
   array([0.0007, 0.0066, 0.0754, 0.1663, 0.368 , 0.5901])

The direct costs of bankruptcy - lawyers, courts - are small relative to
firm value (about 5 % in Warner's study of railroads); the indirect costs -
customers, suppliers and employees who leave, higher costs of doing business
- may reach 25-30 % of value (Shapiro, Titman), but vary widely across
firms.

Putting it together
===================

:func:`investval.dcf.apv` assembles the three pieces into an
:class:`~investval.dcf.APVResult`. For J. Crew the book takes bankruptcy
costs of 30 % of firm value and, given the debt of the deal, a 20 %
probability of bankruptcy:

.. code-block:: python

   >>> from investval.dcf import apv
   >>> res = apv(
   ...     unlevered,
   ...     debt,
   ...     0.35,
   ...     cost_of_debt=0.07,
   ...     probability_of_default=0.20,
   ...     bankruptcy_cost=0.30,
   ... )
   >>> round(res.pv_tax_benefits, 2), round(res.expected_bankruptcy_cost), round(res.value)
   (305.45, 158, 2469)

At $2.469 billion the firm is worth less than the $2.7 billion the private
equity funds paid, unless they can raise operating income substantially.

The book's illustrations levy the bankruptcy costs on the unlevered value
plus the tax benefits (``bankruptcy_cost_base="levered"``, the default);
its five-step procedure and end-of-chapter questions take a share of the
unlevered value (``bankruptcy_cost_base="unlevered"``).

Backing out the unlevered value
-------------------------------

If you accept the market value of a firm, the APV identity gives the
unlevered value without a cash flow model: subtract the tax benefits of the
existing debt and add back the expected bankruptcy cost it creates
(:func:`investval.dcf.unlevered_firm_value`). Disney in 2009 (book
illustration 15.8): a market value of $61,875 million with $16,682 million
of debt, a 38 % tax rate, an A rating (0.66 % default probability) and
bankruptcy costs of 25 % of value:

.. code-block:: python

   >>> from investval.dcf import unlevered_firm_value
   >>> round(
   ...     unlevered_firm_value(
   ...         61_875.0, 16_682.0, 0.38, probability_of_default=0.0066, bankruptcy_cost=0.25
   ...     )
   ... )
   55638

From there :func:`investval.dcf.apv_capital_structure` values the firm at
every debt ratio (:ref:`ug-capital-structure`).

APV or cost of capital?
=======================

Under the same assumptions - permanent riskless debt, no growth, no
bankruptcy costs and a Hamada levered beta - the two approaches give the
same value: :math:`FCFF / WACC = FCFF / k_u + t D`. In practice they differ
for three reasons:

* **Bankruptcy costs.** The cost of capital captures them only through the
  levered beta and the pre-tax cost of debt; APV can include indirect costs
  explicitly and so gives a more conservative value when they are large.
* **Dollar debt versus a debt ratio.** APV usually values the existing
  dollar debt; a cost of capital with a constant debt ratio implies that a
  growing firm keeps borrowing, and puts the tax benefits of that future
  debt into today's value.
* **The discount rate of the tax benefits.** The pre-tax cost of debt in
  standard APV; the cost of capital or the unlevered cost of equity in its
  variants.

Use the cost of capital approach for going concerns that manage a debt
ratio, and APV for deals financed disproportionately with debt whose
repayment schedule is set.

Pitfalls
========

* **Ignoring bankruptcy costs.** Most practitioners do, which makes debt a
  free lunch: the value rises with every dollar borrowed and the optimal
  debt ratio is 100 %.
* **Probabilities and costs are guesses.** The results are very sensitive
  to both; vary them.
* **Old debt at old rates.** If interest expense does not reflect the
  current cost of borrowing, compute the tax benefits from the actual
  interest, not from :math:`t D`.
* **Tax rate.** Use the marginal rate, and none of it in years of losses.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 15, "Firm valuation: the adjusted present value approach".
