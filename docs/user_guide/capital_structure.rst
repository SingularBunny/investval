.. _ug-capital-structure:

=======================================
Leverage and the optimal capital mix
=======================================

Both the cost of capital approach (:ref:`ug-fcff`) and the APV approach
(:ref:`ug-apv`) make the value of a firm a function of how much it borrows.
Debt is cheaper than equity and saves taxes; past some point it raises the
cost of equity, the cost of debt and the expected cost of bankruptcy faster
than it saves. Somewhere in between lies the mix that maximises firm value.
Chapter 15 of the book finds it in two ways; the functions live in
:mod:`investval.dcf`.

The idea: minimise the cost of capital
======================================

If the cash flows of a firm do not depend on its financing, the firm is
worth most where its cost of capital is lowest. Strunks, a chocolate maker
(book illustration 15.6): cash flows of $200 million growing 6 % a year
forever, and estimates of the cost of equity and the after-tax cost of debt
at each debt ratio:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.cost_of_capital import wacc
   >>> from investval.dcf import fcff_stable
   >>> d = np.round(np.arange(0.0, 1.01, 0.1), 2)
   >>> ke = np.array([10.5, 11.0, 11.6, 12.3, 13.1, 14.0, 15.0, 16.1, 17.2, 18.4, 19.7]) / 100
   >>> kd_after_tax = np.array([4.8, 5.1, 5.4, 5.52, 5.7, 6.3, 7.2, 8.1, 9.0, 10.2, 11.4]) / 100
   >>> kc = wacc(ke, kd_after_tax, 0.0, d)
   >>> value = fcff_stable(200.0 * 1.06, kc, 0.06)
   >>> (kc * 100).round(2)
   array([10.5 , 10.41, 10.36, 10.27, 10.14, 10.15, 10.32, 10.5 , 10.64, 11.02, 11.4 ])
   >>> value.round(0)
   array([4711., 4807., 4862., 4970., 5121., 5108., 4907., 4711., 4569., 4223., 3926.])
   >>> d[np.argmax(value)]
   np.float64(0.4)

(The after-tax cost of debt is passed with a zero tax rate. The book prints
the unlevered value as 4717; 212 / 0.045 = 4711, as at 70 %.) In practice
the costs are known only at the current debt ratio, and operating income
may itself fall as the rating drops. The rest of this page builds the costs
from fundamentals.

The cost of capital approach step by step
=========================================

Hold operating income and the market value of the firm fixed and imagine
swapping equity for debt (a recapitalization: borrow and buy back shares,
or issue shares and repay debt). For each debt ratio
:math:`w = D/(D + E)`:

1. **Cost of equity.** Relever the unlevered beta,
   :math:`\beta_L = \beta_U [1 + (1 - t) D/E]`
   (:func:`investval.cost_of_capital.lever_beta`), and apply the CAPM.
2. **Cost of debt.** Dollar debt :math:`D = w V`; interest expense; the
   interest coverage ratio EBIT / interest; the synthetic rating and default
   spread (:func:`investval.cost_of_capital.synthetic_rating`); pre-tax cost
   = risk-free rate + spread. The interest needs the rate and the rate needs
   the rating: iterate (:func:`investval.dcf.synthetic_cost_of_debt`).
3. **Tax rate.** Interest saves taxes only up to operating income
   (:func:`investval.dcf.interest_tax_rate`).
4. **Cost of capital** with the weights :math:`w` and :math:`1 - w`.

Disney in May 2009 (book illustration 15.7, $ millions): EBIT with leases of
$6829 million over the last twelve months, market value of equity $45,193
million and of debt $16,682 million (26.96 % of capital), an unlevered beta
of 0.7333 from its businesses, a 3.5 % Treasury rate, a 6 % equity risk
premium and a 38 % marginal tax rate. At the start of 2009 default spreads
were wide (:func:`investval.dcf.load_rating_table_2009`, large firms). At a
30 % debt ratio the AAA rate gives a coverage of 7.74, an AA rating; at the
AA rate coverage is 7.01, still AA:

.. code-block:: python

   >>> from investval.dcf import load_rating_table_2009, synthetic_cost_of_debt
   >>> table = load_rating_table_2009()
   >>> step = synthetic_cost_of_debt(6829.0, 0.30 * 61_875.0, 0.035, table=table)
   >>> step.rating, round(step.cost_of_debt, 4), round(step.interest_coverage, 2), step.n_iterations
   ('AA', 0.0525, 7.01, 2)

:func:`investval.dcf.optimal_capital_structure` repeats the steps over a
range of debt ratios:

.. code-block:: python

   >>> from investval.dcf import optimal_capital_structure
   >>> disney = optimal_capital_structure(
   ...     6829.0, 61_875.0, 0.7333, 0.035, 0.06, 0.38, table=table
   ... )
   >>> cols = ["debt", "rating", "tax_rate", "levered_beta", "cost_of_equity",
   ...         "after_tax_cost_of_debt", "cost_of_capital"]
   >>> print(disney.table[cols].round(4).to_string())
                       debt rating  tax_rate  levered_beta  cost_of_equity  after_tax_cost_of_debt  cost_of_capital
   debt_to_capital
   0.0                  0.0    AAA    0.3800        0.7333          0.0790                  0.0294           0.0790
   0.1               6187.5    AAA    0.3800        0.7838          0.0820                  0.0294           0.0768
   0.2              12375.0    AAA    0.3800        0.8470          0.0858                  0.0294           0.0745
   0.3              18562.5     AA    0.3800        0.9281          0.0907                  0.0326           0.0732
   0.4              24750.0      A    0.3800        1.0364          0.0972                  0.0372           0.0732
   0.5              30937.5     A-    0.3800        1.1879          0.1063                  0.0403           0.0733
   0.6              37125.0    BBB    0.3800        1.4153          0.1199                  0.0434           0.0740
   0.7              43312.5     B-    0.3800        1.7941          0.1426                  0.0744           0.0949
   0.8              49500.0    CCC    0.3800        2.5519          0.1881                  0.0837           0.1046
   0.9              55687.5    CCC    0.3452        5.0549          0.3383                  0.0884           0.1134
   >>> disney.optimal_debt_to_capital, round(disney.optimal_cost_of_capital, 4)
   (0.4, 0.0732)

The cost of capital falls from 7.90 % without debt to 7.32 % at 40 % and
then rises. At 90 % interest ($7518 million) exceeds operating income, so
only 6829 x 0.38 of it saves taxes: an effective rate of 34.52 %, used both
in the after-tax cost of debt and in the levered beta. (The book prints the
after-tax costs rounded up: 2.95 % for 2.945 %.)

The cost of capital is flat between 30 % and 50 %; a finer grid finds the
book's 43 % at 7.28 %. Ratings move in steps, so the cost of capital is
saw-toothed: over the whole range the lowest point at 1 % steps is 56 %, the
last step before the downgrade to BBB.

.. code-block:: python

   >>> fine = optimal_capital_structure(
   ...     6829.0, 61_875.0, 0.7333, 0.035, 0.06, 0.38, table=table,
   ...     debt_to_capital=np.round(np.arange(0.30, 0.505, 0.01), 2),
   ... )
   >>> fine.optimal_debt_to_capital, round(fine.optimal_cost_of_capital, 4)
   (0.43, 0.0728)

When debt bears market risk
---------------------------

The levered beta above puts all the market risk on stockholders. At high
debt ratios lenders bear some of it; the book infers a debt beta from the
default spread, assuming a quarter of default risk is market risk
(:func:`investval.dcf.debt_beta_from_spread`), and levers with
:math:`\beta_L = \beta_U [1 + (1 - t) D/E] - \beta_D (1 - t) D/E`.
The cost of equity rises more slowly and the optimum moves up to 60 %:

.. code-block:: python

   >>> risky = optimal_capital_structure(
   ...     6829.0, 61_875.0, 0.7333, 0.035, 0.06, 0.38, table=table,
   ...     debt_market_risk_share=0.25,
   ... )
   >>> risky.table["debt_beta"].round(2).tolist()
   [0.05, 0.05, 0.05, 0.07, 0.1, 0.12, 0.15, 0.35, 0.42, 0.42]
   >>> risky.optimal_debt_to_capital, round(risky.optimal_cost_of_capital, 4)
   (0.6, 0.0708)

(The book prints the 60 % debt beta as 0.00; the BBB spread gives 0.15,
which its equity beta and cost of equity use.)

From the cost of capital to firm value
======================================

Minimising the cost of capital matters because it raises firm value. With
the current FCFF and the growth rate implied by today's market value and
cost of capital, :math:`g = (V \, WACC_0 - FCFF_0) / (V + FCFF_0)`, the firm
can be valued at each debt ratio. Disney's FCFF is 6829 (1 - 0.38) + 1593
- 1628 = $4199 million and its current cost of capital 7.51 %, which imply
0.68 % growth:

.. code-block:: python

   >>> valued = optimal_capital_structure(
   ...     6829.0, 61_875.0, 0.7333, 0.035, 0.06, 0.38, table=table,
   ...     fcff=4199.0, current_cost_of_capital=0.0751,
   ... )
   >>> round(valued.stable_growth, 4), round(valued.optimal_firm_value)
   (0.0068, 63654)

The book, with the rounded 7.32 % and 0.68 %, gets $63,665 million: an
increase of about $1.8 billion over the current $61,875 million. The same
number comes from the present value of the annual savings in the cost of
financing, :math:`V (WACC_0 - WACC_1) / (WACC_1 - g)`
(:func:`investval.dcf.recapitalization`), which also gives the effect per
share. The whole gain goes to stockholders; if the extra $8068 million of
debt buys back shares at the new value per share, sellers and holders share
it equally:

.. code-block:: python

   >>> from investval.dcf import recapitalization
   >>> recap = recapitalization(
   ...     61_875.0, 0.0751, 0.0732, 0.0068,
   ...     shares_outstanding=1856.732, price=24.34, debt_increase=8068.0,
   ... )
   >>> round(recap.firm_value_change), round(recap.new_value_per_share, 2)
   (1771, 25.29)
   >>> round(recap.shares_after_buyback, 1)
   1537.8

Buying back at the current $24.34, below the new value, hands the remaining
stockholders more, $1.16 a share (``buyback_price=24.34``); buying back above
it transfers value to the sellers. (The book computes the annual saving as
117.14; 61,875 x 0.0019 is 117.56, which gives $1771 million rather than its
$1763 million.)

When operating income depends on the rating
-------------------------------------------

The approach assumes operating income does not change with leverage. For
many firms it falls as the rating drops - customers and suppliers shy away
from a firm that may fail, an indirect bankruptcy cost. Pass operating
income (and FCFF) as one value per debt ratio; the optimum is then the debt
ratio with the highest firm value, which need not be where the cost of
capital is lowest.

The APV approach
================

The APV approach builds the same curve from the pieces of :ref:`ug-apv`
(:func:`investval.dcf.apv_capital_structure`):

1. back the unlevered value out of the current market value;
2. at each debt ratio, compute the dollar debt and its tax benefits,
   :math:`t D` for permanent debt;
3. get the rating, interest rate and interest as in the cost of capital
   approach;
4. read the probability of default of the rating (table 15.2);
5. subtract the expected bankruptcy cost, probability times the cost share
   of value.

Disney with bankruptcy costs of 25 % of firm value (illustration 15.8). The
book's APV tables rate the debt levels differently from its cost of capital
tables (A+ rather than AA at 30 %, B rather than BBB at 60 %, CCC rather
than B- at 70 %); we pass its ratings:

.. code-block:: python

   >>> from investval.dcf import apv_capital_structure
   >>> book_ratings = ["AAA"] * 3 + ["A+", "A", "A-", "B"] + ["CCC"] * 3
   >>> res = apv_capital_structure(
   ...     6829.0, 61_875.0, 16_682.0, 0.38, 0.035,
   ...     bankruptcy_cost=0.25, current_probability_of_default=0.0066,
   ...     ratings=book_ratings, table=table,
   ... )
   >>> cols = ["tax_benefits", "probability_of_default", "expected_bankruptcy_cost",
   ...         "firm_value"]
   >>> digits = {"tax_benefits": 0, "probability_of_default": 4,
   ...           "expected_bankruptcy_cost": 0, "firm_value": 0}
   >>> print(res.table[cols].round(digits).to_string())
                    tax_benefits  probability_of_default  expected_bankruptcy_cost  firm_value
   debt_to_capital
   0.0                       0.0                  0.0007                      10.0     55628.0
   0.1                    2351.0                  0.0007                      10.0     57979.0
   0.2                    4702.0                  0.0007                      11.0     60330.0
   0.3                    7054.0                  0.0060                      94.0     62598.0
   0.4                    9405.0                  0.0066                     107.0     64936.0
   0.5                   11756.0                  0.0250                     421.0     66973.0
   0.6                   14108.0                  0.3680                    6417.0     63329.0
   0.7                   16459.0                  0.5901                   10636.0     61461.0
   0.8                   18810.0                  0.5901                   10983.0     63465.0
   0.9                   19222.0                  0.5901                   11044.0     63817.0
   >>> res.optimal_debt_to_capital
   0.5

Firm value peaks at about 50 %, a little above the cost of capital answer;
the result is very sensitive to the assumed bankruptcy cost and default
probabilities. Without the ``ratings=`` override the ratings come from the
coverage ratios, as in the cost of capital approach.

Pitfalls
========

* **The firm value used to size the debt is held fixed.** In reality it
  changes with the cost of capital; iterating on it makes the analysis more
  circular without changing the answer much.
* **Existing debt is refinanced at the new rate.** Otherwise stockholders
  expropriate old lenders when they borrow more (and the optimum moves up).
* **Ratings from one ratio.** The interest coverage ratio summarises
  default risk well enough and keeps the process transparent; a multi-ratio
  rating model adds little.
* **A coarse grid misses the optimum.** Refine where the cost of capital is
  flat; the rating steps make it saw-toothed.
* **Operating income constant.** If it falls with the rating, maximise
  value, not the cost of capital.
* **APV without bankruptcy costs** always says borrow more: the optimum is
  100 % debt.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 15, "Effect of leverage on firm value".
