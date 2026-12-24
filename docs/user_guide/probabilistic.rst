.. _ug-probabilistic:

===================================================
Scenarios, decision trees and simulation
===================================================

A discounted cash flow valuation folds all risk into one number: a
discount rate, an expected cash flow or a discount on value. Chapter 33 of
the book describes three ways to see instead what an asset is worth across
outcomes: scenario analysis, decision trees and Monte Carlo simulation.
Each gives an expected value and, more usefully, the range of values around
it. The functions live in :mod:`investval.probabilistic`.

Scenario analysis
=================

Best and worst cases
--------------------

The simplest form values the asset when everything goes right and when
everything goes wrong. Setting every input to its best or worst value can
be unrealistic (fast revenue growth usually needs lower prices and
margins); a better best case combines inputs that can occur together. The
range from worst to best is a crude measure of risk, but it rarely helps a
decision: a stock trading at $50 with a best case of $80 and a worst case
of $10 is neither clearly cheap nor dear.

Multiple scenarios
------------------

The general form builds a few scenarios on the two or three factors that
drive value (the economy, a competitor's response, a regulator's decision),
values the asset in each, and assigns probabilities. Only when the
scenarios cover every outcome do the probabilities sum to one and give an
expected value, :math:`E(V) = \sum_s p_s V_s`
(:func:`~investval.probabilistic.scenario_value`; without probabilities it
reports just the range).

Illustration 33.1 values a Venezuelan firm with $10 million of after-tax
operating income next year, 3 % growth, a 20 % return on capital and a 12 %
cost of capital, worth $94.44 million as a going concern; if nationalized,
the owners get the book value of $50 million. With a 25 % chance of
nationalization:

.. code-block:: python

   >>> import pandas as pd
   >>> from investval import tvm
   >>> from investval.probabilistic import scenario_value
   >>> going_concern = tvm.growing_perpetuity_present_value(10.0 * (1 - 0.03 / 0.20), 0.12, 0.03)
   >>> res = scenario_value(
   ...     pd.Series({"going concern": going_concern, "nationalized": 50.0}), [0.75, 0.25]
   ... )
   >>> round(going_concern, 2), round(res.expected_value, 2)
   (94.44, 83.33)

A DataFrame keeps the inputs of each scenario next to its value. Wells
Fargo in early 2009 (illustration 33.2): book equity of $47,628 million,
3 % stable growth, and three regulatory scenarios for the return on equity
and the cost of equity, valued with the Gordon model on next year's
dividends :math:`BV \times ROE \times (1 - g/ROE)`
(:func:`investval.dcf.ddm_gordon`):

.. code-block:: python

   >>> from investval.dcf import ddm_gordon
   >>> wfc = pd.DataFrame(
   ...     {"probability": [0.10, 0.60, 0.30], "roe": [0.1891, 0.15, 0.12],
   ...      "cost_of_equity": [0.09, 0.10, 0.11]},
   ...     index=["quick fix", "slow fix", "new world order"],
   ... )
   >>> wfc["value"] = ddm_gordon(47_628.0 * (wfc["roe"] - 0.03), wfc["cost_of_equity"], 0.03)
   >>> res = scenario_value(wfc)
   >>> res.scenarios["value"].round(1)
   quick fix          126293.6
   slow fix            81648.0
   new world order     53581.5
   Name: value, dtype: float64
   >>> round(res.expected_value)
   77693

Against a market capitalisation of $66,643 million the bank looked cheap,
but the conclusion depends on the probabilities.

Scenario analysis suits discrete risks, works only as well as the
scenarios and their cash flows, and invites double counting: rejecting an
investment that looks cheap on expected value because it looks expensive in
one scenario counts the same risk twice.

Decision trees
==============

Some risks are sequential: a drug must pass three stages of approval, and
failing any of them ends its life. A decision tree has *chance nodes* (the
uncertain outcomes, with probabilities), *decision nodes* (the choices
available after each outcome) and *end nodes* (the final results). Each
end node is worth the present value of the cash flows on its path; the
tree is *rolled back*: a chance node is worth the probability-weighted
average of its branches, a decision node the best of its alternatives.

The simplest tree (figure 33.1): take $20, or play a game that pays $50 or
$10 with equal odds (:class:`~investval.probabilistic.ChanceNode`,
:class:`~investval.probabilistic.DecisionNode`,
:class:`~investval.probabilistic.EndNode`,
:func:`~investval.probabilistic.decision_tree_value`):

.. code-block:: python

   >>> from investval.probabilistic import ChanceNode, DecisionNode, EndNode, decision_tree_value
   >>> game = DecisionNode(
   ...     "Choice",
   ...     [
   ...         ChanceNode("Play", [(0.5, EndNode("Big win", 50.0)), (0.5, EndNode("Small win", 10.0))]),
   ...         EndNode("Take the money", 20.0),
   ...     ],
   ... )
   >>> res = decision_tree_value(game)
   >>> res.value, res.decisions["Choice"]
   (30.0, 'Play')

A drug in development
---------------------

Illustration 33.3 values a biotechnology firm with one drug for type 1
diabetes ready for the three-stage approval process, at a 10 % cost of
capital:

* phase 1 costs $50 million now, lasts a year and succeeds with 70 %
  probability;
* phase 2 costs $100 million (end of year 1), lasts two years, and shows
  the drug works for type 1 diabetes (30 %), types 1 and 2 (10 %), type 2
  only (10 %) or not at all (50 %);
* phase 3 costs $250 million for one type or $300 million for both (end of
  year 3), lasts four years and succeeds with 80 % or 75 % probability;
* after approval, development costs $500 million ($600 million for both
  types) at the end of year 7 and the drug earns $300 million a year (type
  1), $125 million (type 2) or $400 million (both) for 15 years.

Each node's cash flow is paid when the node is reached, at its ``time``
(years from today); a node without a ``time``, such as the decision after
a successful phase 3, sits at its parent's date:

.. code-block:: python

   >>> annuity = tvm.annuity_present_value(1.0, 0.10, 15)
   >>> def phase3(name, cost, success, investment, cash_flow):
   ...     approval = DecisionNode(
   ...         "Success",
   ...         [EndNode("Develop", -investment + cash_flow * annuity, time=7), EndNode("Abandon")],
   ...     )
   ...     return ChanceNode(name, [(success, approval), (1 - success, EndNode("Failure"))],
   ...                       cash_flow=-cost, time=3)
   >>> phase2 = ChanceNode(
   ...     "Phase 2",
   ...     [
   ...         (0.30, phase3("Type 1", 250.0, 0.80, 500.0, 300.0)),
   ...         (0.10, phase3("Type 2", 250.0, 0.80, 500.0, 125.0)),
   ...         (0.10, phase3("Types 1 and 2", 300.0, 0.75, 600.0, 400.0)),
   ...         (0.50, EndNode("Failure")),
   ...     ],
   ...     cash_flow=-100.0, time=1,
   ... )
   >>> drug = DecisionNode(
   ...     "Drug",
   ...     [ChanceNode("Test", [(0.70, phase2), (0.30, EndNode("Failure"))], cash_flow=-50.0),
   ...      EndNode("Abandon")],
   ... )
   >>> res = decision_tree_value(drug, discount_rate=0.10)
   >>> round(res.value, 2)
   50.36
   >>> round(res.worst, 2), round(res.best, 2)
   (-366.3, 887.05)

The drug, and therefore the firm, is worth $50.36 million today. The node
table holds the book's figures 33.3 and 33.4: ``cumulative_pv`` is the
present value of the cash flows on the path to a node, ``value`` the
rolled-back expected value, ``probability`` the chance of reaching the node
when the decisions are taken optimally:

.. code-block:: python

   >>> res.nodes.loc[
   ...     ["Drug / Test / Phase 2 / Type 1", "Drug / Test / Phase 2 / Type 2",
   ...      "Drug / Test / Phase 2 / Types 1 and 2", "Drug / Test / Phase 2"],
   ...     ["probability", "value"],
   ... ].round(2)
                                          probability   value
   path
   Drug / Test / Phase 2 / Type 1                0.21  402.75
   Drug / Test / Phase 2 / Type 2                0.07 -143.69
   Drug / Test / Phase 2 / Types 1 and 2         0.07  573.71
   Drug / Test / Phase 2                         0.70   93.37

Developing the drug for type 2 diabetes alone has a negative value today
(-$97.43 million), yet it is the right decision: abandoning it is worse
(-$328.74 million), because the costs of the trials are sunk. The column
``incremental_value`` leaves out the costs already paid on the way; at the
end of year 7 developing the type-2 drug is worth
:math:`-500 + 125 \times 7.6061 = 451` million.

Decision trees force a plan for every outcome, show the value of
information (a test market is worth what it adds to the expected value),
and show which risks are worth hedging. They handle sequential, discrete,
independent risks; concurrent or correlated risks are better suited to
scenarios or simulation, and the value depends on sticking to the decisions
the tree assumes.

Which discount rate?
--------------------

Probability-weighted cash flows are expected values, not risk-free ones:
discount them at a risk-adjusted rate. The rate may differ along the tree
as the risk ahead changes; the book's example discounts the cash flows of
a drug that treats both types of diabetes at 8 % and those of a drug for
one type at 12 %. Discounting is stage by stage: a node's
``discount_rate`` covers the stage that ends at the node, from its
parent's date to its own, and the stages below it unless they set their
own, and the factors of the stages on a path multiply. A rate of 8 % on
the development node of year 7 below a phase-3 node of year 3, in a tree
discounted at 10 %, discounts its cash flow by :math:`1.10^3 \times
1.08^4`; the column ``discount_factor`` of the node table shows the
product. The
opposite mistake is to use a rate that already includes the chance of
failure. A venture capitalist who values a $400 million exit in five years
at a 35 % target rate gets $89.20 million; if the right rate for the risk
borne is 15 %, that value implies only a 44.85 % chance of success
(:func:`~investval.probabilistic.implied_probability_of_success`), and
discounting expected values at 35 % counts the risk of failure twice:

.. code-block:: python

   >>> from investval.probabilistic import implied_probability_of_success
   >>> round(implied_probability_of_success(89.20, 400.0, 0.15, 5), 4)
   0.4485

Simulation
==========

Simulation handles continuous risk. Each uncertain input gets a
probability distribution; each draw takes one value from every
distribution and values the asset; thousands of draws give the distribution
of value (:func:`~investval.probabilistic.simulate`). The steps:

1. choose the few inputs that matter most;
2. give each a distribution, from historical data (pass the sample itself),
   from the cross-section of similar firms, or a statistical distribution
   with estimated parameters (any frozen :mod:`scipy.stats`
   distribution, or a function of a NumPy generator);
3. check for correlation between the inputs (interest rates and inflation)
   and either keep only one of them or model it: ``correlation=`` links the
   inputs through a Gaussian copula, which keeps each input's own
   distribution;
4. run enough draws: more inputs, more varied distributions and wider
   ranges need more.

Exxon Mobil (illustration 33.4)
-------------------------------

In early 2009 Exxon's operating income followed the price of oil,
:math:`-6395 + 911.32 \times \text{price}` ($ millions), and the firm was in
stable growth (2 % a year, 8.18 % cost of capital, 38 % tax rate). The
reinvestment rate is :math:`g/ROC`, with the return on capital recomputed
on $101,629 million of capital as income moves. At $45 a barrel the book
values the shares at $69.43. Making the oil price a lognormal variable with
a $45 mean (the book fits its distribution to 30 years of inflation-adjusted
prices without printing the parameters; a 35 % volatility is assumed here):

.. code-block:: python

   >>> import numpy as np
   >>> from scipy import stats
   >>> from investval.probabilistic import simulate
   >>> def value_per_share(oil_price):
   ...     ebit = -6395.0 + 911.32 * oil_price
   ...     operating_assets = 1.02 * (ebit * 0.62 - 0.02 * 101_629.0) / (0.0818 - 0.02)
   ...     return (operating_assets + 32_007.0 - 9_400.0) / 4941.63
   >>> oil = stats.lognorm(s=0.35, scale=45.0 * np.exp(-0.5 * 0.35**2))
   >>> res = simulate(value_per_share, {"oil_price": oil}, n_draws=10_000, random_state=0)
   >>> round(value_per_share(45.0), 2), round(res.mean, 1)
   (69.46, 69.6)
   >>> round(res.probability_below(64.83), 2), round(res.quantile(0.20), 1)
   (0.51, 44.3)

The expected value is close to the value at the expected price, as it
should be (here the value is linear in the price); the gain is the
distribution around it. As in the book (mean $69.59, a 50 % chance that the
value is below the $64.83 price), the stock is not clearly cheap: the
chance that it is undervalued is about one half. ``res.percentiles``,
``res.std``, ``res.minimum`` and ``res.maximum`` describe the spread, and
``res.draws`` holds the inputs of every draw.

Margin of safety and constraints
--------------------------------

A value investor who demands a 20 % margin of safety buys only below the
value that 20 % of the outcomes fall short of: ``res.quantile(0.20)``, about
$44 here (the book's $45). Simulation also measures the probability of
breaching a constraint: regulatory capital for a bank, negative book
equity, or a value below the debt outstanding (``res.probability_below``),
and lets the costs of distress enter the valuation.

Pitfalls
--------

* Garbage in, garbage out: simulations look precise even with made-up
  distributions; choosing them requires data and some statistics.
* Real data rarely fit textbook distributions, distributions shift with the
  market's structure, and correlations change over time.
* The simulated cash flows are expected cash flows: discount them at a
  risk-adjusted rate. Rejecting an investment for a high dispersion of
  simulated values after discounting at a risk-adjusted rate counts risk
  twice, and the dispersion includes risk a diversified investor does not
  bear.
* Draws that cannot be valued (a cost of capital drawn below the growth
  rate, for example, gives ``nan`` under the ``invalid="nan"`` option) are
  kept in ``res.values`` but left out of every statistic:
  :func:`~investval.probabilistic.simulate` warns, and ``res.n_invalid``
  counts them. They are rarely a random subset (a cost of capital just
  above the growth rate gives the highest values, one just below gives
  none), so a large count biases the statistics: narrow the distributions
  instead.

Choosing an approach
====================

The book's table 33.1 matches the approach to the risk
(:func:`~investval.probabilistic.probabilistic_approach`): simulation for
continuous risk; a decision tree for discrete, independent, sequential risk;
scenario analysis for discrete risks that are correlated or concurrent:

.. code-block:: python

   >>> from investval.probabilistic import probabilistic_approach
   >>> probabilistic_approach(continuous=False, correlated=False, sequential=True)
   'decision tree'
   >>> probabilistic_approach(continuous=False, correlated=True, sequential=False)
   'scenario analysis'

Simulation needs the most data; decision trees need probabilities at each
node; with new, poorly understood risks analysts fall back on scenarios.
Scenario analysis always complements a risk-adjusted valuation; trees and
simulations can replace one only when the cash flows are discounted at the
risk-free rate and the variability of the outcomes is used as the measure
of risk, which is reasonable for an investor with everything in one asset,
not for a diversified portfolio manager.

References
==========

A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 33,
"Probabilistic approaches in valuation: scenario analysis, decision trees
and simulations".
