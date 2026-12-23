.. _ug-options:

=======================
Option pricing models
=======================

The value of most assets is the present value of their expected cash flows.
Chapter 5 of the book deals with the exception: assets whose value derives
from another asset and whose cash flows depend on whether an event happens.
These are options, and discounting their expected cash flows understates
their value. :mod:`investval.options` implements the models of the chapter;
later chapters reuse them for warrants and management options (ch. 16),
for real options (ch. 28-29, :ref:`ug-real-options`) and for the equity of
distressed firms (ch. 30, :ref:`ug-distressed-equity`).

A **call** gives the right to buy the underlying asset at a fixed price,
the strike :math:`K`, until the option expires; at expiration it pays
:math:`\max(S - K, 0)`. A **put** gives the right to sell, and pays
:math:`\max(K - S, 0)`. An American option can be exercised at any time
before expiration, a European option only at expiration.

What determines the value of an option
======================================

Six inputs: the current value of the underlying asset, the variance of that
value, the dividends paid on the asset, the strike, the time to expiration
and the riskless rate. Table 5.1 of the book lists the direction of each
effect; :func:`investval.options.black_scholes_greeks` measures them as
partial derivatives:

.. code-block:: python

   >>> from investval.options import black_scholes_greeks
   >>> call = black_scholes_greeks(100.0, 100.0, 1.0, 0.30, 0.05, 0.02)
   >>> put = black_scholes_greeks(100.0, 100.0, 1.0, 0.30, 0.05, 0.02, kind="put")
   >>> # value of the underlying, variance, strike, dividends, rates
   >>> [bool(x > 0) for x in (call.delta, call.vega, call.dual_delta, call.psi, call.rho)]
   [True, True, False, False, True]
   >>> [bool(x > 0) for x in (put.delta, put.vega, put.dual_delta, put.psi, put.rho)]
   [False, True, True, True, False]

A higher variance raises the value of both calls and puts: the holder
cannot lose more than the premium but gains from large moves. ``theta`` is
the change of value as time passes, so the effect of a longer time to
expiration is :math:`-\theta` (positive here for both).

The binomial model
==================

The binomial model lets the price move to one of two values each period.
Its key idea, which Black and Scholes used as well, is the **replicating
portfolio**: :math:`\Delta` units of the underlying and :math:`B` of riskless
borrowing that pay exactly what the option pays one period later. By
arbitrage the option is worth what the portfolio costs,

.. math::

   \Delta = \frac{C_u - C_d}{S_u - S_d}, \qquad
   C = \Delta S - B,

and the tree is solved backwards from expiration. Book illustration 5.1: a
$50 stock moves to $70 or $35 and then to $100, $50 or $25; the call has a
strike of $50; the riskless rate is 11 % a period.
:func:`investval.options.binomial_tree_from_prices` takes the price at every
node (top of the tree first):

.. code-block:: python

   >>> from investval.options import binomial_tree_from_prices
   >>> res = binomial_tree_from_prices(
   ...     [[50.0], [70.0, 35.0], [100.0, 50.0, 25.0]], strike=50.0, rate=0.11
   ... )
   >>> res.delta.round(4)
   step             0    1
   down_moves
   0           0.713  1.0
   1             NaN  0.0
   >>> res.borrowing.round(2)
   step            0      1
   down_moves
   0           22.48  45.05
   1             NaN   0.00
   >>> round(res.value, 2)
   13.17

At the $70 node the call is replicated by one share and $45.05 of
borrowing; today by 0.713 shares and $22.48 of borrowing. The book rounds
the intermediate values to $25 and $22.50 and prints $13.21.

The value depends on the current price, not on the probability of an up
move: that probability is already in the price. The implied risk-neutral
probability is in ``res.probability`` for parametric trees.

From Black-Scholes inputs to a tree
-----------------------------------

Specifying every node is impractical. The book derives the moves from the
annualised standard deviation :math:`\sigma` used in the Black-Scholes
model, for periods of :math:`dt` years:

.. math::

   u = e^{\sigma\sqrt{dt} + (r - y - \sigma^2/2)\,dt}, \qquad
   d = e^{-\sigma\sqrt{dt} + (r - y - \sigma^2/2)\,dt}.

The book's box: an asset at $30 with a 40 % standard deviation, a 5 %
riskless rate and one-year periods (:func:`investval.options.binomial_moves`,
:func:`investval.options.binomial_tree`):

.. code-block:: python

   >>> from investval.options import binomial_moves, binomial_tree
   >>> moves = binomial_moves(0.40, 0.05, dt=1.0)
   >>> round(moves.up, 4), round(moves.down, 4)
   (1.4477, 0.6505)
   >>> tree = binomial_tree(30.0, 30.0, 4.0, 0.40, 0.05, n_steps=4)
   >>> tree.prices.round(2).iloc[:, :4]
   step           0      1      2      3
   down_moves
   0           30.0  43.43  62.88  91.03
   1            NaN  19.52  28.25  40.90
   2            NaN    NaN  12.69  18.38
   3            NaN    NaN    NaN   8.26
   4            NaN    NaN    NaN    NaN

Rows count the down moves, columns the periods, so the table reads like the
book's trees. ``tree.option_values``, ``tree.delta``, ``tree.borrowing`` and
``tree.exercise`` hold the rest of the valuation.

:func:`investval.options.binomial_option_value` gives the value for arrays
of inputs. With more steps it converges to the Black-Scholes value for a
European option; ``style="american"`` allows exercise at every node.
``compounding`` chooses how the riskless rate grows over a period:
``"continuous"`` (the Black-Scholes convention, the default) or
``"discrete"``, :math:`(1 + r)` per period, which is what the book's
replicating portfolios use in illustrations 5.1 and 29.1:

.. code-block:: python

   >>> from investval.options import binomial_option_value, black_scholes_call
   >>> round(binomial_option_value(100.0, 105.0, 1.5, 0.3, 0.05, n_steps=2000), 3)
   15.719
   >>> round(black_scholes_call(100.0, 105.0, 1.5, 0.3, 0.05), 3)
   15.717

The Black-Scholes model
=======================

When the periods shrink to zero the binomial model becomes the
Black-Scholes model:

.. math::

   C = S e^{-yt} N(d_1) - K e^{-rt} N(d_2), \qquad
   d_1 = \frac{\ln(S/K) + (r - y + \sigma^2/2)t}{\sigma\sqrt{t}}, \qquad
   d_2 = d_1 - \sigma\sqrt{t}.

The replicating portfolio buys :math:`N(d_1)` units of the underlying (the
option's delta; :math:`e^{-yt}N(d_1)` with dividends) and borrows
:math:`Ke^{-rt}N(d_2)`. :math:`N(d_2)` is the risk-neutral probability that
the option ends in the money.

The inputs must be stated in continuous time and in years: the riskless rate
is :math:`\ln(1 + r)` (:func:`investval.options.continuous_rate`; the book
uses annual rates directly in its illustrations) and a variance estimated
from weekly or monthly prices is annualised by multiplying by 52 or 12
(:func:`investval.options.annualize_volatility`). Book illustration 5.2:
Cisco at $13.62, a July call with a $15 strike, 103 days to expiration, a
weekly standard deviation of 11.23 %, a Treasury bill rate of 4.63 %.
:func:`investval.options.black_scholes` returns the value with
:math:`d_1, d_2, N(d_1), N(d_2)` and the replicating portfolio:

.. code-block:: python

   >>> from investval.options import annualize_volatility, black_scholes, continuous_rate
   >>> round(continuous_rate(0.062), 5)   # a 6.2 % one-year rate
   0.06015
   >>> sigma = annualize_volatility(0.1123, 52)
   >>> round(sigma, 2)
   0.81
   >>> res = black_scholes(13.62, 15.0, 103 / 365, 0.81, 0.0463)
   >>> round(res.n_d1, 4), round(res.n_d2, 4), round(res.value, 2)
   (0.5085, 0.3413, 1.87)
   >>> round(res.delta, 4), round(res.borrowing, 2)
   (0.5085, 5.06)

The call traded at $2, slightly above the model value.

Implied volatility
------------------

The variance is the one input open to serious dispute. The variance at
which the model value equals the market price is the implied variance
(:func:`investval.options.implied_volatility`):

.. code-block:: python

   >>> from investval.options import implied_volatility
   >>> round(implied_volatility(2.0, 13.62, 15.0, 0.2822, 0.0463), 4)
   0.854

The book's box finds the same 85.40 % (it quotes the 81 % value as "$1.81";
it is $1.87).

Dividends
=========

Dividends lower the price of the stock, so they lower the value of calls
and raise the value of puts. The book adjusts the model in two ways.

**Short-term options**: subtract the present value of the dividends expected
during the option's life from the price
(:func:`investval.options.dividend_adjusted_underlying`). AT&T at $20.50, a
$0.15 dividend in 23 days (illustration 5.3):

.. code-block:: python

   >>> from investval.options import dividend_adjusted_underlying
   >>> s = dividend_adjusted_underlying(20.50, [0.15], [23 / 365], 0.0463)
   >>> round(s, 2)
   20.35
   >>> round(black_scholes_call(20.35, 20.0, 0.2822, 0.60, 0.0463), 3)
   2.854

The book prints $2.86 because its :math:`d_1` (0.2551) is slightly too high;
the exact value rounds to $2.85.

**Long-term options**: assume a constant dividend yield :math:`y` and pass
it as ``dividend_yield`` (illustration 5.4, a 1.83-year AT&T call with a
2.51 % yield):

.. code-block:: python

   >>> round(black_scholes_call(20.50, 20.0, 1.8333, 0.60, 0.0485, 0.0251), 2)
   6.63

Early exercise
==============

The Black-Scholes model values European options. Traded American options
are usually worth more alive than exercised, except a call just before a
large dividend or a deep in-the-money put when rates are high. The book's
two remedies:

**Approach 1, pseudo-American valuation**: value the call as if it expired
just before each ex-dividend date (price net of the dividends paid until
then) and at maturity, and keep the largest value
(:func:`investval.options.pseudo_american_call`). Illustration 5.5: a $40
stock, a $35 strike, eight months, variance 0.05, 4 %, dividends of $0.80 in
1, 4 and 7 months:

.. code-block:: python

   >>> import math
   >>> from investval.options import pseudo_american_call
   >>> res = pseudo_american_call(
   ...     40.0,
   ...     35.0,
   ...     8 / 12,
   ...     math.sqrt(0.05),
   ...     0.04,
   ...     dividends=[0.8, 0.8, 0.8],
   ...     dividend_times=[1 / 12, 4 / 12, 7 / 12],
   ... )
   >>> res.candidates.round(3)
                  adjusted_underlying  value
   exercise_time
   0.083333                    40.000  5.131
   0.333333                    39.203  5.075
   0.583333                    38.413  5.131
   0.666667                    37.631  4.758
   >>> round(res.value, 3)
   5.131

The book rounds the adjusted prices to the cent and prints 5.073, 5.128 and
4.757 for the later dates; the conclusion, exercise just before the first
ex-dividend date, is the same.

**Approach 2, the binomial model**: let the price drop by each dividend on
its ex-date and allow exercise at every node.
:func:`investval.options.binomial_option_value` accepts cash dividends and
builds the tree on the price net of the dividends still to come (the
escrowed-dividend model), so early exercise just before an ex-date is
captured. The American value is at least the pseudo-American one:

.. code-block:: python

   >>> value = binomial_option_value(
   ...     40.0,
   ...     35.0,
   ...     8 / 12,
   ...     math.sqrt(0.05),
   ...     0.04,
   ...     n_steps=480,
   ...     style="american",
   ...     dividends=[0.8, 0.8, 0.8],
   ...     dividend_times=[1 / 12, 4 / 12, 7 / 12],
   ... )
   >>> bool(value >= 5.131)
   True

Put-call parity
===============

Selling a call, buying a put with the same strike and expiration and buying
the stock pays the strike for certain, so
:math:`C - P = Se^{-yt} - Ke^{-rt}`. Any deviation is an arbitrage. Book
illustration 5.7 derives puts from calls
(:func:`investval.options.put_from_call`,
:func:`investval.options.call_from_put`):

.. code-block:: python

   >>> from investval.options import put_from_call
   >>> round(put_from_call(1.87, 13.62, 15.0, 0.2822, 0.0463), 2)   # Cisco
   3.06
   >>> round(put_from_call(6.63, 20.5, 20.0, 1.8333, 0.0485, 0.0251), 2)   # AT&T
   5.35

Options issued by the firm: dilution
====================================

When warrants or management options are exercised, the firm issues new
shares, which lowers the value per share. The book adjusts the price for
the expected dilution, :math:`S^{adj} = (S n_s + W n_w)/(n_s + n_w)`, where
:math:`W` is the value of a warrant; since :math:`W` depends on
:math:`S^{adj}`, the value is found iteratively, or in one pass with the
warrant's market price (:func:`investval.options.dilution_adjusted_call`).
Avatek (illustration 5.6): 19.637 million shares at $0.38, 1.8 million
warrants trading at $0.12, a $2.25 strike, four years, a 93 % standard
deviation, 4.9 %:

.. code-block:: python

   >>> from investval.options import dilution_adjusted_call
   >>> round(
   ...     dilution_adjusted_call(
   ...         0.38, 2.25, 4.0, 0.93, 0.049, n_shares=19.637, n_options=1.8, option_price=0.12
   ...     ),
   ...     2,
   ... )
   0.12

The formula gives an adjusted price of $0.3582; the book prints $0.3544,
which does not follow from its own inputs, but both give a warrant value of
$0.12.

.. _ug-options-extensions:

Beyond plain calls and puts
===========================

Chapter 5 of the book closes with options that the Black-Scholes model does
not price directly. They matter when real assets are valued as options
(chapters 28-30): a project's upside may be capped by competitors, a later
stage of an investment may only be reachable through an earlier one, and
the value of an oil field depends on both the oil price and the quantity of
oil. The book describes these options in words; investval implements the
standard closed-form models of the option pricing literature, all
vectorised like :func:`investval.options.black_scholes_call`.

Capped and barrier options
--------------------------

A *capped call* pays the gain above the strike :math:`K_1` but never more
than :math:`K_2 - K_1`; once the asset reaches the cap :math:`K_2` the
option has no time premium left and is exercised. The book approximates it
as a call struck at :math:`K_1` minus a call struck at :math:`K_2`
(:func:`investval.options.capped_call`); chapter 29 caps Ambev's expansion
option at a present value of $2 billion this way:

.. code-block:: python

   >>> from investval.options import capped_call
   >>> round(capped_call(750.0, 1000.0, 2000.0, 5.0, 0.35, 0.05))
   142

A capped call is one member of the family of *barrier options*, whose
payoff or life depends on whether the asset reaches a level before
maturity. A *knock-out* option dies the first time the asset touches the
barrier (a *down-and-out* call has its barrier below the current price, an
*up-and-out* put above it); a *knock-in* option comes to life only then.
:func:`investval.options.barrier_option` values all eight standard types
with the formulas of Merton (1973) and Reiner and Rubinstein (1991), for a
barrier watched continuously, with an optional cash rebate:

.. code-block:: python

   >>> from investval.options import barrier_option
   >>> args = (100.0, 100.0, 95.0, 0.5, 0.25, 0.08, 0.04)  # S, K, H, t, sigma, r, y
   >>> round(barrier_option(*args), 2)  # dies if the asset falls to 95
   4.51
   >>> round(barrier_option(*args, barrier_type="down-and-in"), 2)
   3.34
   >>> round(black_scholes_call(100.0, 100.0, 0.5, 0.25, 0.08, 0.04), 2)
   7.85

The knock-out and the knock-in together are worth the plain call. The book's
warning applies to real options: many carry a cap on the upside or a
condition under which they disappear, and ignoring it overstates their
value. Barriers checked only at discrete dates (a daily close) are hit less
often than the continuous formulas assume.

Compound options
----------------

A *compound option* is an option on an option. Investing in the first stage
of a project often buys the right to invest in the second stage, which is
itself an option on the project's cash flows. Geske (1979) values such an
option in closed form with the bivariate normal distribution;
:func:`investval.options.compound_option` covers the four forms (a call or
a put on a call or a put). Suppose that a first stage costing 100 in two
years opens the option to expand, until year 5, into a market whose cash
flows are worth 750 today, for 1000 (35 % volatility, 5 % risk-free rate):

.. code-block:: python

   >>> from investval.options import compound_option
   >>> round(compound_option(750.0, 100.0, 2.0, 1000.0, 5.0, 0.35, 0.05), 1)
   150.5
   >>> round(black_scholes_call(750.0, 1000.0, 5.0, 0.35, 0.05), 1)
   218.6

The staged investment is worth 150.5: less than the option to expand
outright (218.6), because the first stage has to be paid for, but more than
that option minus the present value of the first stage (128.1), because
the firm pays for the first stage only if the expansion still looks
promising in two years. The book notes that valuing a multi-stage option as
a simple option understates its value, and that the chains quickly become
hard to value; when in doubt it prefers the conservative value of the
simple model to an elaborate model built on shaky inputs.

Rainbow options
---------------

A *rainbow option* is exposed to more than one source of uncertainty. The
book's example is an undeveloped oil reserve, whose value depends on the
oil price and on the quantity of oil, which is not known for certain. It
offers two remedies: fold both uncertainties into one variance of the value
of the reserve (for a value equal to price times quantity, the variance of
its logarithm is :math:`\sigma_p^2 + \sigma_q^2 + 2\rho\sigma_p\sigma_q`,
:func:`investval.options.product_volatility`) and use an ordinary option
model, or value a rainbow option.

The simplest rainbow option is the right to exchange one risky asset for
another (Margrabe, 1978), :func:`investval.options.exchange_option`. It
values, for example, the option to delay a project when the cost of the
investment is uncertain too. With the inputs of the book's delay example
(illustration 28.1: cash flows worth 33.5, an investment of 50, five years,
42 % volatility, a cost of delay of 20 %, a risk-free rate of 5 %), a cost
that stays fixed in present-value terms (no volatility, a yield equal to the
risk-free rate) gives the Black-Scholes value; an uncertain cost adds value
unless it moves with the value of the project:

.. code-block:: python

   >>> from investval.options import exchange_option
   >>> # S_A, S_B, t, sigma_A, sigma_B, correlation, y_A, y_B
   >>> round(exchange_option(33.5, 50.0, 5.0, 0.42, 0.0, 0.0, 0.20, 0.05), 3)
   1.018
   >>> round(exchange_option(33.5, 50.0, 5.0, 0.42, 0.15, 0.0, 0.20, 0.05), 3)
   1.24
   >>> round(exchange_option(33.5, 50.0, 5.0, 0.42, 0.15, 0.5, 0.20, 0.05), 3)
   0.63

Jump processes
--------------

If prices move in jumps rather than continuously, the Black-Scholes model
misprices options. Merton's (1976) jump-diffusion model adds jumps that
arrive at a rate :math:`\lambda` per year and change the price by
:math:`k` on average; :func:`investval.options.jump_diffusion_option`
computes it as a Poisson-weighted sum of Black-Scholes values. Downward
jumps make out-of-the-money puts much dearer:

.. code-block:: python

   >>> from investval.options import black_scholes_put, jump_diffusion_option
   >>> round(
   ...     jump_diffusion_option(
   ...         100.0,
   ...         80.0,
   ...         1.0,
   ...         0.20,
   ...         0.05,
   ...         kind="put",
   ...         jump_intensity=0.5,
   ...         mean_jump=-0.10,
   ...         jump_volatility=0.20,
   ...     ),
   ...     2,
   ... )
   1.88
   >>> round(black_scholes_put(100.0, 80.0, 1.0, 0.20, 0.05), 2)
   0.69

The book's caution: the jump parameters are so hard to estimate for most
firms that the extra realism rarely pays for itself, which is why the model
is seldom used in valuation.

Pitfalls
========

* **The model's assumptions.** Black-Scholes values European options on
  assets whose value follows a continuous process with constant variance,
  and assumes exercise does not change the value of the underlying. Use the
  dividend adjustments, the binomial model for early exercise and the
  dilution adjustment for warrants when those assumptions fail; treat the
  unadjusted value of an American option as a lower bound.
* **Units.** Rates are continuously compounded, variances annual. The book
  plugs annual rates in directly; the difference is small for short options
  and modest rates.
* **Delta and dividends.** The book calls :math:`N(d_1)` the delta. With a
  dividend yield the number of units in the replicating portfolio is
  :math:`e^{-yt}N(d_1)` (``BlackScholesResult.delta``); ``n_d1`` keeps the
  book's quantity.
* **Step count.** A binomial value depends on the number of steps and on
  how the riskless rate is compounded. Coarse trees can differ from
  Black-Scholes by several per cent; several binomial values quoted in the
  book's footnotes (ch. 28-29) come from unstated spreadsheet settings and
  cannot be reproduced exactly.
