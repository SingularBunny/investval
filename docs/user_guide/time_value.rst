.. _ug-time-value:

=====================
Time value of money
=====================

Every valuation in the book reduces to discounting: a cash flow received in
*t* years is worth :math:`CF_t / (1 + r)^t` today. :mod:`investval.tvm`
implements this rule and its closed-form special cases. The book uses them
everywhere without a chapter of their own: annuities for operating leases
and capitalised expenses (ch. 9-10), growing perpetuities for terminal
values (ch. 12) and the Gordon growth model (ch. 13), compounded
period-by-period factors when the discount rate changes (ch. 15).

Single amounts
==============

.. code-block:: python

   >>> from investval import tvm
   >>> tvm.present_value(121.0, rate=0.10, n_periods=2)
   100.0
   >>> tvm.future_value(100.0, rate=0.10, n_periods=2)
   121.0

Annuities and perpetuities
==========================

A level payment *A* for *n* periods is worth
:math:`A \, [1 - (1 + r)^{-n}] / r`. Chapter 10 values $50 million a year of
operating lease commitments for four years at a 9 % pre-tax cost of debt:

.. code-block:: python

   >>> round(tvm.annuity_present_value(50.0, rate=0.09, n_periods=4), 2)
   161.99

A payment that grows at *g* forever is worth :math:`A_1 / (r - g)` where
:math:`A_1` is next period's payment. The formula only makes sense when the
discount rate exceeds the growth rate; investval refuses otherwise:

.. code-block:: python

   >>> tvm.growing_perpetuity_present_value(1.0, rate=0.08, growth=0.03)
   20.0...
   >>> tvm.growing_perpetuity_present_value(1.0, rate=0.03, growth=0.03)
   Traceback (most recent call last):
   ...
   ValueError: rate must be greater than growth for a growing perpetuity

Changing discount rates
=======================

When the cost of capital changes over time, for example as a high-growth
firm matures, the cash flow of year *t* must be discounted with the product
of all the one-year factors up to *t*, not with :math:`(1 + r_t)^{-t}`
(ch. 15):

.. code-block:: python

   >>> tvm.cumulative_discount_factors([0.10, 0.10, 0.08]).round(4)
   array([0.9091, 0.8264, 0.7652])

:func:`investval.dcf.discount_cash_flows` uses these factors to discount an
explicit forecast plus a terminal value and returns the projection table.

NPV, IRR and bonds
==================

:func:`~investval.tvm.npv` and :func:`~investval.tvm.irr` follow the
``numpy_financial`` timing (the first cash flow is at time 0) but keep signs
natural: positive cash flows have positive present values.
:func:`~investval.tvm.bond_price` and :func:`~investval.tvm.bond_yield` value
a straight bond, which the book uses to estimate the market value of debt
from its book value (ch. 8).

.. code-block:: python

   >>> round(tvm.irr([-100.0, 60.0, 60.0]), 4)
   0.1307
   >>> round(tvm.bond_price(1000.0, coupon_rate=0.05, yield_rate=0.06, n_periods=10), 2)
   926.4
