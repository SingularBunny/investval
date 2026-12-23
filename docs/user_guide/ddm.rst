.. _ug-ddm:

========================
Dividend discount models
========================

Strictly speaking, the only cash a stockholder who holds on to a listed share
receives from the company is dividends (buybacks pay those who sell). The
dividend discount model therefore values a share as the present value of the
dividends per share (DPS) it is expected to pay,

.. math::

    P_0 = \sum_{t=1}^{\infty} \frac{DPS_t}{(1 + k_e)^t},

discounted at the cost of equity :math:`k_e`, the return stockholders
require for the risk they bear. Since nobody can forecast dividends forever,
the variants of the model differ in the growth they assume: constant growth
(Gordon), a high-growth period followed by stable growth (two-stage),
linearly declining growth (H model), or a gradual transition (three-stage).
Chapter 13 of the book covers them; the functions live in
:mod:`investval.dcf`.

The Gordon growth model
=======================

A firm in steady state that pays out what it can afford, with dividends
growing at *g* forever, is worth :math:`DPS_1 / (k_e - g)`
(:func:`~investval.dcf.ddm_gordon`). Consolidated Edison, a regulated
utility, paid $2.22 a share in 2010. Its cost of equity comes from the
capital asset pricing model: a risk-free rate of 3.5 % plus a beta (the
stock's sensitivity to the market) of 0.8 times an equity risk premium of
5 %, which is 7.5 %. Growth is capped at the risk-free rate (book
illustration 13.1):

.. code-block:: python

   >>> from investval.cost_of_capital import capm_cost_of_equity
   >>> from investval.dcf import ddm_gordon
   >>> ke = capm_cost_of_equity(0.035, beta=0.8, equity_risk_premium=0.05)
   >>> round(ddm_gordon(2.22 * 1.035, ke, 0.035), 2)
   57.44

The value is very sensitive to growth; pass an array of growth rates to see
how much (figure 13.2 of the book):

.. code-block:: python

   >>> import numpy as np
   >>> g = np.array([0.025, 0.03, 0.035, 0.04, 0.045])
   >>> ddm_gordon(2.22 * (1 + g), ke, g).round(2)
   array([45.51, 50.81, 57.44, 65.97, 77.33])

As growth approaches the cost of equity the value goes to infinity, and
above it the formula is meaningless: investval raises an error, or returns
``nan`` inside ``investval.config_context(invalid="nan")``, which is handy
for sensitivity grids. Stable growth should not exceed the risk-free rate,
and the payout ratio must be consistent with it, :math:`1 - g / ROE`
(:func:`~investval.dcf.stable_payout_ratio`); see :ref:`ug-terminal-value`.

The growth rate can be checked against fundamentals (:ref:`ug-growth`): Con
Ed retains :math:`1 - 2.22 / 3.47 = 36 \%` of its $3.47 of earnings per share
(EPS) and earns a 9.79 % return on equity (ROE, net income over book
equity), so it can grow :math:`0.36 \times 9.79 \% = 3.52 \%` a year, close
to the 3.5 % assumed.

What growth does the price imply?
---------------------------------

Instead of asking what the share is worth, ask what growth the market price
requires (:func:`~investval.dcf.ddm_implied_growth`) and what return on
equity that growth needs given the 36 % retention ratio
(:func:`~investval.dcf.ddm_implied_roe`). Con Ed at $53.47:

.. code-block:: python

   >>> from investval.dcf import ddm_implied_growth, ddm_implied_roe
   >>> round(ddm_implied_growth(53.47, 2.22, 0.075), 4)
   0.0321
   >>> round(ddm_implied_roe(53.47, 2.22, 0.075, 0.36), 4)
   0.0893

An implied ROE of 8.93 % against an actual 9.79 % suggests the market is a
little pessimistic, or the analyst a little optimistic.

The two-stage model
===================

A firm with a period of extraordinary growth followed by stable growth is
worth the present value of its dividends during high growth plus the
present value of the price at the end of it, computed with the Gordon model
(:func:`~investval.dcf.ddm_two_stage`). The stable period has its own payout
ratio, usually higher, set directly or from the stable ROE; and its own cost
of equity, with a beta closer to one.

Procter & Gamble earned $3.82 a share in 2010. The book expects five years
of 10 % growth (a 20 % ROE with half of the earnings retained, so a payout
ratio of 50 %) at an 8 % cost of equity; then 3 % growth with a 12 % ROE and
an 8.5 % cost of equity (illustration 13.3):

.. code-block:: python

   >>> from investval.dcf import ddm_two_stage
   >>> res = ddm_two_stage(
   ...     3.82, 0.10, 5, 0.08, 0.03,
   ...     payout_ratio=0.50, stable_roe=0.12, stable_cost_of_equity=0.085,
   ... )
   >>> res.projection[["eps", "payout_ratio", "dps", "present_value"]].round(2)
            eps  payout_ratio   dps  present_value
   period
   1       4.20           0.5  2.10           1.95
   2       4.62           0.5  2.31           1.98
   3       5.08           0.5  2.54           2.02
   4       5.59           0.5  2.80           2.06
   5       6.15           0.5  3.08           2.09
   >>> res.stable_payout_ratio
   0.75
   >>> round(res.pv_cash_flows, 2), round(res.terminal_value, 2), round(res.value, 2)
   (10.09, 86.41, 68.9)

The price at the end of year 5 is :math:`6.15 \times 1.03 \times 0.75 /
(0.085 - 0.03) = 86.41`; discounted at the high-growth cost of equity and
added to the dividends it gives $68.90, against a market price of $68.

The value of growth
-------------------

The result also splits the value into three parts (illustration 13.6), all
computed with the stable-period cost of equity :math:`k_{e,st}`: the value of
assets in place, :math:`EPS_0 / k_{e,st}` (no growth, all earnings paid out);
the value of stable growth, the value as a stable-growth firm,
:math:`EPS_0 \times \text{stable payout} \times (1 + g_n) / (k_{e,st} - g_n)`,
minus the value of assets in place; and the value of extraordinary growth,
the rest:

.. code-block:: python

   >>> round(res.value_of_assets_in_place, 2), round(res.value_of_stable_growth, 2)
   (44.94, 8.71)
   >>> round(res.value_of_extraordinary_growth, 2)
   15.25

:func:`~investval.dcf.ddm_value_of_growth` does the same split for any value,
for example the market price, to see how much investors pay for growth.

Stock buybacks
--------------

Many firms return cash through buybacks rather than dividends. The modified
payout ratio adds them to dividends
(:func:`~investval.dcf.modified_payout_ratio`); because buybacks are lumpy,
pool several years with ``aggregate=True``. Coca-Cola, 2006-2010
(illustration 13.4), first without buybacks (the ordinary payout ratio), then
with them:

.. code-block:: python

   >>> from investval.dcf import modified_payout_ratio
   >>> dividends = [2911.0, 3149.0, 3521.0, 3800.0, 4068.0]
   >>> buybacks = [2268.0, 219.0, 493.0, 856.0, 1295.0]
   >>> net_income = [5080.0, 5981.0, 5807.0, 6824.0, 11809.0]
   >>> round(modified_payout_ratio(dividends, 0.0, net_income, aggregate=True), 4)
   0.4915
   >>> round(modified_payout_ratio(dividends, buybacks, net_income, aggregate=True), 4)
   0.636

A higher payout means more cash now but, through
:math:`g = (1 - \text{payout}) \times ROE`, lower growth; with a 25 % ROE
Coca-Cola's growth falls from 12.7 % to 9.1 %. The 63.6 % payout returns in
the three-stage example below.

The same logic values a whole market. The S&P 500 index on 1 January 2011
paid 23.12 in dividends, or 53.96 with buybacks; with analysts' forecast of
6.95 % growth for five years, 3.29 % afterwards and an 8.29 % cost of equity
(illustration 13.5; the dividends are passed as earnings with a payout of
one):

.. code-block:: python

   >>> for d0 in (23.12, 53.96):
   ...     r = ddm_two_stage(d0, 0.0695, 5, 0.0829, 0.0329, payout_ratio=1.0, stable_payout_ratio=1.0)
   ...     print(round(r.value, 2))
   560.16
   1307.37

Against an index level of 1,257.64, dividends alone say the market is badly
overvalued; with buybacks it looks about 4 % undervalued. The book keeps the
growth rate at 6.95 % in both cases although, by the logic above, the higher
payout should come with lower growth.

The H model
===========

The H model (Fuller and Hsia) lets growth decline in a straight line from an
initial rate :math:`g_a` to the stable rate :math:`g_n` over :math:`2H`
years, with a constant payout ratio:

.. math::

    P_0 = \frac{DPS_0 (1 + g_n)}{k_e - g_n}
    + \frac{DPS_0 \, H \, (g_a - g_n)}{k_e - g_n}.

:func:`~investval.dcf.ddm_h_model` returns both terms; the third argument is
the length of the decline, :math:`2H`. Vodafone: a dividend of 9.8 pence,
growth falling from 6 % to 3 % over five years, a 9 % cost of equity
(illustration 13.7):

.. code-block:: python

   >>> from investval.dcf import ddm_h_model
   >>> h = ddm_h_model(9.8, 0.06, 5, 0.09, 0.03)
   >>> round(h.value_of_stable_growth, 1), round(h.value_of_extraordinary_growth, 1)
   (168.2, 12.2)
   >>> round(h.value, 1)
   180.5

Note that the H model's "stable growth" term is the whole value of the firm
as a stable-growth firm, assets in place included, unlike the two-stage
split above. Because the payout ratio is constant, the model suits firms
that already pay high dividends while growing, a combination that limits
its use.

The three-stage model
=====================

The most general model has a high-growth period, a transition in which
growth falls and the payout ratio and the cost of equity move to their
stable values in equal steps, and stable growth
(:func:`~investval.dcf.ddm_three_stage`). Coca-Cola earned $3.56 a share in
2010; the book assumes 9.10 % growth for five years (a 25 % ROE with 36.4 %
of earnings retained, the modified payout of 63.6 % found above) with an
8.45 % cost of equity, a five-year transition, then 3 % growth with a 15 % ROE
and a 9 % cost of equity (illustration 13.8):

.. code-block:: python

   >>> from investval.dcf import ddm_three_stage
   >>> res = ddm_three_stage(
   ...     3.56, 0.091, 5, 5, 0.0845, 0.03,
   ...     payout_ratio=0.636, stable_roe=0.15, stable_cost_of_equity=0.09,
   ... )
   >>> res.projection[["growth", "payout_ratio", "dps", "discount_rate"]].round(4)
           growth  payout_ratio     dps  discount_rate
   period
   1       0.0910        0.6360  2.4702         0.0845
   2       0.0910        0.6360  2.6950         0.0845
   3       0.0910        0.6360  2.9402         0.0845
   4       0.0910        0.6360  3.2078         0.0845
   5       0.0910        0.6360  3.4997         0.0845
   6       0.0788        0.6688  3.9702         0.0856
   7       0.0666        0.7016  4.4423         0.0867
   8       0.0544        0.7344  4.9029         0.0878
   9       0.0422        0.7672  5.3380         0.0889
   10      0.0300        0.8000  5.7332         0.0900
   >>> round(res.pv_cash_flows, 2), round(res.terminal_value, 2), round(res.value, 2)
   (24.08, 98.42, 67.15)

When the cost of equity changes over time, the dividend of year *t* is
discounted with the product of the one-year factors,
:math:`\prod_{i \le t} (1 + k_{e,i})`, not with :math:`(1 + k_{e,t})^t`; the
``discount_factor`` column holds these cumulative factors (2.2850 for year
10 in the book, the inverse of the factor).

For any other pattern, :func:`~investval.dcf.ddm_n_stage` takes the growth,
payout and cost of equity year by year; a Series of growth rates labels the
projection with its index:

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.dcf import ddm_n_stage
   >>> growth = pd.Series([0.20, 0.15, 0.10], index=[2026, 2027, 2028])
   >>> res = ddm_n_stage(2.0, growth, [0.2, 0.3, 0.4], 0.10, 0.03, stable_payout_ratio=0.6)
   >>> res.projection[["eps", "dps"]].round(3)
           eps    dps
   2026  2.400  0.480
   2027  2.760  0.828
   2028  3.036  1.214

When the model goes wrong
=========================

The book's troubleshooting guides:

* *Value too low*: the stable payout ratio is too low for a stable firm
  (below about 40 %; use a higher stable ROE), the stable beta is too high
  (use one close to 1), or a two-stage model is used where growth should
  fade gradually (use three stages).
* *Value too high*: stable growth is above the risk-free rate, or the
  high-growth and transition periods are too long.
* Dividend models undervalue firms that pay out less than they can afford
  and accumulate cash, and overvalue firms that pay out more; for them use
  the free cash flow to equity models of :ref:`ug-fcfe`.

Differences from the printed book
=================================

* Illustration 13.1 prints $57.46 for Con Ed; :math:`2.22 \times 1.035 /
  0.04` is $57.44 (the book's dividend is unrounded).
* Illustration 13.5 prints the cost of equity as "3.5 % + 5 % = 8.5 %", but
  its values (560.15 and 1307.48) correspond to 3.29 % + 5 % = 8.29 %, the
  risk-free rate the text gives.
* Illustration 13.7 gives Vodafone's dividend as 16.1 pence in the text and
  9.8 pence in the computation; the computation is reproduced.
* Illustration 13.8 prints the present value of the dividends as $20.89;
  its own table sums to $24.08, which the final value of $67.15 requires.

See the book, ch. 13, for the full discussion.
