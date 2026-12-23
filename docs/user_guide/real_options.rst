.. _ug-real-options:

============
Real options
============

A discounted cash flow valuation takes a project's expected cash flows as
given. Many investments carry rights that let the owner react to what
happens later: wait before investing, expand if things go well, walk away
if they go badly. Chapters 28 and 29 of the book show that these rights
have the payoffs of options on the present value of the project's cash
flows and value them with the models of chapter 5 (see :ref:`ug-options`).
The functions live in :mod:`investval.options`.

Every valuation function returns a :class:`investval.options.RealOptionResult`
that shows how the project was mapped onto an option:

==============================  ============================================
Option input                    Real-option equivalent
==============================  ============================================
underlying, *S*                 present value of the expected cash flows from
                                taking the project today
strike, *K*                     investment needed to take the project (calls)
                                or salvage value on abandonment (puts)
maturity, *t*                   life of the exclusive right or of the
                                decision window
volatility, :math:`\sigma`      standard deviation of the present value
dividend yield, *y*             value lost each year by waiting (cost of
                                delay)
==============================  ============================================

``exercise_value`` is the value of exercising today, which for an option to
invest is the project's NPV; ``time_premium`` is what waiting adds. The
default model is Black-Scholes; ``method="binomial"`` (with ``n_steps``)
values the same option in a binomial tree and ``style="american"`` lets it
be exercised at any node.

The option to delay
===================

If a firm alone can take a project during the next :math:`n` years, it will
invest only when the present value of the cash flows :math:`V` exceeds the
investment :math:`X`. The payoff, :math:`\max(V - X, 0)`, is that of a call
(ch. 28). A project with a negative NPV today can therefore be worth
something, and a project with a positive NPV may be worth more alive than
taken at once.

The inputs need care because the project does not trade:

* the **variance** of the present value comes from simulations of the
  project, from past projects of the same kind, or from the variance of
  firm value in the business;
* the **life** is that of the exclusive right (a licence, a patent); after
  it, competition is assumed to wipe out excess returns;
* the **cost of delay**: each year of waiting gives up a year of protected
  cash flows. With cash flows spread evenly over :math:`n` years it is
  :math:`1/n` (:func:`investval.options.cost_of_delay`, the default of
  :func:`investval.options.option_to_delay`); otherwise it is next year's
  cash flow over today's present value
  (:func:`investval.options.cash_flow_yield`).

Book illustration 28.1: the exclusive right to a new product that would
generate $10 million a year for five years, worth $33.5 million at a 15 %
discount rate, against an investment of $50 million; the standard
deviation of the present value is 42 %, the right lasts five years, the
riskless rate is 5 %:

.. code-block:: python

   >>> from investval import tvm
   >>> from investval.options import option_to_delay
   >>> pv = tvm.annuity_present_value(10.0, 0.15, 5)
   >>> res = option_to_delay(pv, 50.0, 5.0, 0.42, 0.05)
   >>> round(res.exercise_value, 2), round(res.value, 3)
   (-16.48, 1.019)
   >>> round(res.dividend_yield, 2), round(res.n_d1, 3), round(res.n_d2, 4)
   (0.2, 0.225, 0.0451)

The project is worth -$16.5 million if taken today, yet the right to it is
worth $1.019 million. :math:`N(d_2)`, the risk-neutral probability that the
project is viable when the right expires, is low. The book uses
:math:`N(d_1) = 0.225` as the number of units of the project in the
replicating portfolio (the box "Arbitrage and option pricing models"); with
the cost of delay the exact hedge is :math:`e^{-yt}N(d_1)`
(``BlackScholesResult.delta``).

The binomial tree of the book's figure 28.2 uses the moves of
:func:`investval.options.binomial_moves` with the cost of delay in the
drift; with fine periods it gives the book's $1.02 million:

.. code-block:: python

   >>> round(option_to_delay(pv, 50.0, 5.0, 0.42, 0.05, method="binomial", n_steps=1000).value, 2)
   1.02

Because the project cannot be traded, the replicating portfolio exists only
on paper. To be more conservative the book suggests a higher discount rate
for the present value of the cash flows (a lower :math:`S`) or an
illiquidity discount on the option value, *not* a higher riskless rate,
which would raise the value of a call. At 20 % the present value is $29.9
million (the book misprints $29.1 million):

.. code-block:: python

   >>> lower = tvm.annuity_present_value(10.0, 0.20, 5)
   >>> round(lower, 1), round(option_to_delay(lower, 50.0, 5.0, 0.42, 0.05).value, 3)
   (29.9, 0.743)

Patents
-------

A patent is the exclusive right to develop a product: the firm develops it
when the present value of the cash flows exceeds the cost of development
(:func:`investval.options.patent_value`, with a cost of delay of one over
the remaining life). Biogen's patent on Avonex in 1997 (illustration 28.2):
present value $3,422 million, development cost $2,875 million, 17 years of
patent life, variance 0.224, a 6.7 % Treasury bond rate:

.. code-block:: python

   >>> import math
   >>> from investval.options import patent_value
   >>> res = patent_value(3422.0, 2875.0, 17.0, math.sqrt(0.224), 0.067)
   >>> round(res.value), round(res.exercise_value), round(res.time_premium)
   (907, 547, 360)

The patent is worth $907 million against an NPV of $547 million if the drug
were developed now: waiting is worth $360 million despite the cost of
delay. As the patent ages the cost of delay rises (1/16, 1/15, ...) and the
option loses value; :func:`investval.options.delay_exercise_schedule`
reproduces the book's figure 28.4 and finds the year in which to develop:

.. code-block:: python

   >>> from investval.options import delay_exercise_schedule
   >>> sched = delay_exercise_schedule(3422.0, 2875.0, 17.0, math.sqrt(0.224), 0.067)
   >>> sched.schedule.loc[[10, 9, 8, 7], ["option_value", "exercise_value"]].round(1)
                    option_value  exercise_value
   years_remaining
   10.0                    642.1           547.0
   9.0                     590.0           547.0
   8.0                     533.3           547.0
   7.0                     471.7           547.0
   >>> sched.exercise_time
   8.0

With eight years left the drug is worth more as a product than as a patent.
Competition shortens the effective life of a patent: if a rival drug is
expected sooner, use the time to its approval as the life of the option.
Conversely, if a brand built during the patent keeps earning excess returns
after it expires, the book raises :math:`S` and lowers the cost of delay;
lobbying that extends the patent lengthens :math:`t`.

A firm whose value comes mostly from patents is worth the value of its
commercial products, plus its existing patents valued as options, plus the
excess value of the patents its future research will create
(:func:`investval.options.future_research_value`,
:func:`investval.options.firm_value_with_patents`). Biogen (illustration
28.3): licence income of $50 million a year for 12 years at 7 %; research
spending of $100 million growing 20 % a year for ten years and creating
$1.25 of patents per dollar, after which research only breaks even; a 15 %
cost of capital for research; 35.5 million shares:

.. code-block:: python

   >>> from investval.options import firm_value_with_patents, future_research_value
   >>> licences = tvm.annuity_present_value(50.0, 0.07, 12)
   >>> research = future_research_value(100.0, 0.20, 1.25, 0.15, n_years=10)
   >>> round(licences, 2), round(research.value, 2)
   (397.13, 318.3)
   >>> research.projection[["research_spending", "patent_value", "present_value"]].round(2).head(3)
           research_spending  patent_value  present_value
   period
   1                   120.0         150.0          26.09
   2                   144.0         180.0          27.22
   3                   172.8         216.0          28.40
   >>> firm = firm_value_with_patents(397.13, 907.0, 318.30, shares_outstanding=35.5)
   >>> round(firm.value, 2), round(firm.value_per_share, 2)
   (1622.43, 45.7)

The value per dollar of research can be anchored on the return on capital:
a dollar earning 15 % forever against a 10 % cost of capital is worth
:math:`1 + (0.15 - 0.10)/0.10 = 1.50`
(:func:`investval.options.value_per_dollar_invested`). The book recommends
this approach for small firms with one or two patents; for large firms with
dozens of patents a DCF valuation is more practical.

Natural resource reserves
-------------------------

An undeveloped reserve is developed when the value of the resource exceeds
the cost of development (:func:`investval.options.undeveloped_reserve_value`).
The value of the reserve is the quantity times the marginal value per unit
(price less variable cost); the cost of delay is the net production revenue
as a share of the value of the reserve; and since production starts only
after a development lag, the value is reduced by the cash flows lost during
the lag, :math:`S = Q(P - c)/(1 + y)^{\text{lag}}`. When the rights do not
expire at a fixed date the life of the reserve,
reserves / annual production, serves as the maturity
(:func:`investval.options.reserve_life`).

Illustration 28.4, an offshore oil reserve: 50 million barrels, $12 of
marginal value a barrel, a two-year lag, net production revenue of 5 % a
year, development cost $600 million, 20 years of rights, a variance of the
oil price of 0.03, a riskless rate of 8 %. (The Russian edition prints the
cost as "$600,000" and the marginal value as "$122", where the 2 is a
footnote mark.)

.. code-block:: python

   >>> from investval.options import undeveloped_reserve_value
   >>> res = undeveloped_reserve_value(
   ...     50.0, 12.0, 600.0, 20.0, math.sqrt(0.03), 0.08, 0.05, development_lag=2.0
   ... )
   >>> round(res.underlying, 2), round(res.exercise_value, 2), round(res.value, 1)
   (544.22, -55.78, 97.1)

The reserve is not worth developing at today's prices, but it is worth $97
million because prices may rise (the book prints $97.08 million, computed
from rounded normal probabilities).

A natural resource firm is worth its undeveloped reserves, valued together
as one option, plus the present value of its developed reserves
(:func:`investval.options.natural_resource_firm_value`). Gulf Oil in 1984
(illustration 28.5), a takeover target at $70 a share: 3,038 million barrels
of undeveloped reserves, $22.38 a barrel less $7 of costs, a two-year lag,
development cost $30,380 million, an average life of 12 years, variance
0.03, a 9 % riskless rate, 5 % net production revenue; developed reserves
yield $915 million a year for ten years at a 12.5 % cost of capital; debt
of $9,900 million; 165.3 million shares:

.. code-block:: python

   >>> from investval.options import natural_resource_firm_value
   >>> reserves = undeveloped_reserve_value(
   ...     3038.0, 22.38 - 7.0, 30380.0, 12.0, math.sqrt(0.03), 0.09, 0.05, development_lag=2.0
   ... )
   >>> round(reserves.value), round(reserves.exercise_value)
   (13306, 12000)
   >>> firm = natural_resource_firm_value(
   ...     reserves.value, 915.0, 10, 0.125, debt=9900.0, shares_outstanding=165.3
   ... )
   >>> round(firm.developed_value, 2), round(firm.value), round(firm.value_per_share, 2)
   (5065.83, 18372, 51.25)

At $51.25 a share against a $70 bid, Gulf Oil looks overvalued. The option
view also explains why the value of a resource firm depends on the
volatility of the commodity price, not only on its level: a DCF valuation
at the expected price misses the option component, most of all for firms
with large undeveloped reserves of volatile commodities.

When both the price and the quantity of the resource are uncertain, the
book suggests combining the two variances into the variance of the value,
:math:`\sigma^2 = \sigma_p^2 + \sigma_q^2 + 2\rho\sigma_p\sigma_q`
(:func:`investval.options.product_volatility`), or valuing a rainbow option
(:func:`investval.options.exchange_option`, see
:ref:`ug-options-extensions`).

Other options to delay
----------------------

Table 28.1 of the book maps two more assets onto the option to delay:

========================  =================================  =================================
Input                     Undeveloped land                   Licences and copyrights
========================  =================================  =================================
underlying                PV of the cash flows from          PV of the cash flows from
                          developing the land today          commercialising today
variance                  variance of commercial real        variance of that PV (simulation)
                          estate values in the area
strike                    cost of developing today           cost of commercialising today
maturity                  lease term, or the term of the     life of the licence or copyright
                          loan taken to buy the land
cost of delay             property taxes and other costs     next year's cash flow / PV today
                          of holding the land
========================  =================================  =================================

The option to expand
====================

A first investment, even one with a negative NPV, may open the right to a
later expansion that will be undertaken only if it is then worth more than
it costs (ch. 29, :func:`investval.options.option_to_expand`). The
expansion is the underlying asset; the decision window is often a limit the
firm sets itself.

Ambev (illustration 29.1) considers introducing its guaraná soft drink in a
few US cities, at a cost of $500 million for cash flows worth $400 million.
Success would let it expand nationally, for $1 billion, into cash flows
worth $750 million today. With a 35 % standard deviation, a five-year
window and a 5 % riskless rate, the book values the expansion in a
five-step binomial tree whose replicating portfolios use :math:`(1 + r)`
per period:

.. code-block:: python

   >>> from investval.options import option_to_expand
   >>> ambev = option_to_expand(
   ...     750.0, 1000.0, 5.0, 0.35, 0.05, method="binomial", n_steps=5, compounding="discrete"
   ... )
   >>> round(ambev.value)
   203
   >>> round(-500.0 + 400.0 + ambev.value)
   103

The limited introduction has an NPV of -$100 million but, with the option it
creates, +$103 million. With Black-Scholes the option is worth $218.6
million (the book's footnote rounds to $218 million). If competition caps
the present value of the expansion at $2 billion, the option is a call
spread worth $142 million:

.. code-block:: python

   >>> round(option_to_expand(750.0, 1000.0, 5.0, 0.35, 0.05).value, 1)
   218.6
   >>> round(option_to_expand(750.0, 1000.0, 5.0, 0.35, 0.05, cap=2000.0).value)
   142

The book's three questions decide whether an expansion option is real: is
the first investment a prerequisite for the expansion? Does it give the
firm an exclusive right, or at least a large competitive advantage, in the
expansion? Will that advantage last? Ambev holds no patent on guaraná: if
Coca-Cola and Pepsi can copy the drink once the test market succeeds, the
option is worth little.

A firm with an expansion option is worth its DCF value plus the value of
the option. Secure Mail (illustration 29.2) has a DCF value of $111.54
million and could use its customer base to enter the database market within
five years, at a cost of $500 million, for $40 million a year for ten years
worth $226 million at 12 %; the standard deviation of database firms is
50 %, the five-year Treasury rate 3 %:

.. code-block:: python

   >>> pv = tvm.annuity_present_value(40.0, 0.12, 10)
   >>> round(pv)
   226
   >>> secure = option_to_expand(226.0, 500.0, 5.0, 0.50, 0.03)
   >>> round(secure.d1, 4), round(secure.value, 2), round(111.54 + secure.value, 2)
   (-0.0171, 56.3, 167.84)

(The book prints :math:`d_1 = 0.0171`; the sign is lost, since
:math:`N(d_1) = 0.4932`.) If the DCF valuation already assumes the high
growth that the expansion would bring, adding the option counts it twice.
An expansion in several stages is a sequence of options on options
(:func:`investval.options.compound_option`).

Financial flexibility
---------------------

Spare debt capacity and cash let a firm take unexpected high-return
projects when its reinvestment needs exceed its internal funds. The book
values this as a one-year call (table 29.1): the underlying is the expected
reinvestment need as a fraction of firm value, the strike the fraction that
can be funded without flexibility, the variance that of the log of the
reinvestment fraction; the option is turned into value with the excess
return on new projects, :math:`(ROC - k_c)/k_c`, assuming a project passed
up is lost forever (:func:`investval.options.financial_flexibility_inputs`,
:func:`investval.options.financial_flexibility_value`). Home Depot in 1999
(illustration 29.3), with its reinvestment, firm value, net income and
depreciation for 1989-1998, a 6 % riskless rate, a 16.37 % return on capital
and a 9.51 % cost of capital:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.options import financial_flexibility_inputs, financial_flexibility_value
   >>> reinvestment = [175, 374, 427, 456, 927, 1176, 1344, 1086, 1589, 1817]
   >>> firm_value = [2758, 3815, 5137, 7148, 9239, 12477, 15470, 19535, 24156, 30219]
   >>> net_income = [112, 163, 249, 363, 457, 605, 732, 938, 1160, 1614]
   >>> depreciation = [21, 34, 52, 70, 90, 130, 181, 232, 283, 373]
   >>> inputs = financial_flexibility_inputs(
   ...     reinvestment, firm_value, np.add(net_income, depreciation)
   ... )
   >>> round(inputs.reinvestment_needs, 4), round(inputs.volatility, 4), round(inputs.internal_funds, 4)
   (0.0771, 0.2237, 0.0582)
   >>> flex = financial_flexibility_value(
   ...     inputs.reinvestment_needs, inputs.internal_funds, inputs.volatility, 0.06, 0.1637, 0.0951
   ... )
   >>> round(flex.option_value, 5), round(flex.value, 4)
   (0.02276, 0.0164)

Flexibility is worth about 1.64 % of firm value a year (the book: 1.6425 %),
far more than the 0.34 % a year Home Depot would save on its cost of
capital by using its excess debt capacity. Capping the flexibility at that
capacity (15.45 % of firm value, ``max_flexibility=0.1545``) changes almost
nothing. Flexibility is worth more for firms with high excess returns,
volatile reinvestment needs, small internal funds and poor access to
capital markets.

The option to abandon
=====================

If the value of continuing a project :math:`V` falls below what the firm
gets by abandoning it, :math:`L`, the firm abandons and gains :math:`L - V`:
the option to abandon is a put (:func:`investval.options.option_to_abandon`).
A project with a finite life loses value as its cash flows are used up,
which the book models as a dividend yield of one over the remaining life.

Airbus and Lear Aircraft (illustration 29.4): Airbus's share of a 30-year
joint venture is worth $480 million against an investment of $500 million,
but Lear offers to buy the share for $400 million at any time in the next
five years. With a 25 % standard deviation and a 5 % riskless rate:

.. code-block:: python

   >>> from investval.options import cost_of_delay, option_to_abandon
   >>> airbus = option_to_abandon(480.0, 400.0, 5.0, 0.25, 0.05, cost_of_delay(30))
   >>> round(airbus.value, 2), round(480.0 - 500.0 + airbus.value, 2)
   (40.09, 20.09)

With the put the investment has a positive NPV, and Lear must create at
least $40.09 million of value elsewhere to justify the offer. Since
abandonment is possible at any time, the put is American; the book's
binomial value of $46.44 million is reproduced by annual steps with early
exercise and the yield rounded to 3.33 %:

.. code-block:: python

   >>> round(
   ...     option_to_abandon(
   ...         480.0, 400.0, 5.0, 0.25, 0.05, 0.0333, method="binomial", n_steps=5, style="american"
   ...     ).value,
   ...     2,
   ... )
   46.44

Black-Scholes or binomial?
==========================

Real options are often exercised early, and their underlying values need
not follow the continuous, lognormal process of Black-Scholes; the book
therefore considers the binomial model more general, yet often reports the
Black-Scholes value because it is simple and usually lower. A few points
when switching:

* The book's binomial trees use the moves of
  :func:`investval.options.binomial_moves`; some illustrations (5.1, 29.1)
  compound the riskless rate once a period (``compounding="discrete"``).
* With a cost of delay held constant over the option's life, an American
  valuation can be far above the European one, because exercising early
  captures the cash flows waiting would give up. The book instead lets the
  cost of delay rise as the rights age (figure 28.4, above).
* Several binomial values in the book's footnotes ($915 million for the
  Avonex patent, $99.15 million for the oil reserve, $13.73 billion for Gulf
  Oil) come from spreadsheets whose number of steps and treatment of the
  cost of delay are not given; they cannot be reproduced exactly.

Reconciling NPV and real options
================================

Why can a project be worth more as a real option than in a DCF valuation
with a decision tree that already allows for expansion or abandonment? The
book's answer is the discount rate: the decision tree discounts every
branch at the project's cost of capital, while the option model prices the
branches with a replicating portfolio. As the firm's exposure to market
risk changes from node to node, a single cost of capital is wrong; with
discount rates adjusted node by node both approaches give the same value.

Pitfalls
========

* **The underlying does not trade.** Its value and, above all, its variance
  are estimates. The variance needed is that of the value *over time*, not
  the uncertainty about today's estimate; and it is the variance of the
  present value of the cash flows, not of annual earnings.
* **Exclusivity.** Without an exclusive right or a lasting competitive
  advantage there is no option: competitors take the project or erase the
  excess returns that give it value.
* **Life of the option.** Rights are often vaguely defined; uncertainty about
  how long they last adds to the variance.
* **Double counting.** Do not add an expansion option to a DCF value whose
  growth assumptions already include the expansion.
* **Conservatism.** To reflect the impossibility of arbitrage, lower the
  present value or apply an illiquidity discount; raising the riskless rate
  raises the value of a call.
