.. _ug-intro:

=========================
Approaches to valuation
=========================

Chapters 1 and 2 of the book set out what valuation is for and the three
ways to do it. This page summarises them and shows where each lives in
investval.

Why value anything
==================

Damodaran's starting point is that a sound investor does not pay more for
an asset than it is worth, and that what an asset is worth comes from the
cash flows it is expected to produce, not from what someone else might pay
for it tomorrow. Valuation is therefore an estimate built on assumptions,
not a fact: the models are precise, the inputs are not. Three myths the book
dismantles are worth keeping in mind while using any library: a quantitative
model does not make a valuation objective (the inputs carry the analyst's
biases), a careful valuation does not stay right (new information changes
it), and a more detailed model is not necessarily a better one.

The three approaches
====================

Discounted cash flow (intrinsic) valuation
    The value of an asset is the present value of its expected cash flows,
    discounted at a rate that reflects their risk:

    .. math::

        V = \sum_{t=1}^{n} \frac{CF_t}{(1 + r)^t}.

    You can value the equity (cash flows to shareholders discounted at the
    cost of equity) or the whole firm (cash flows to all claim holders
    discounted at the cost of capital), and you can discount expected cash
    flows at a risk-adjusted rate or certainty equivalents at the risk-free
    rate. In investval: :mod:`investval.tvm` for the discounting itself,
    :mod:`investval.cost_of_capital` and :mod:`investval.rates` for discount
    rates, :mod:`investval.cashflows` and :mod:`investval.growth` for the
    inputs, :mod:`investval.dcf` for the models.

Relative valuation
    The value of an asset follows from how the market prices similar assets,
    standardised by a common variable: earnings, book value, revenues. A
    multiple is a compressed discounted cash flow model, which is why the
    book derives every multiple from its fundamentals before comparing firms.
    In investval: :mod:`investval.multiples`.

Contingent claim valuation
    An asset whose payoff depends on another asset's value, and only under
    some conditions, is valued with option pricing models: patents,
    undeveloped reserves, the option to expand or abandon a project, the
    equity of a distressed firm. In investval: :mod:`investval.options`.

Which approach to use, and which model within it, depends on the asset and
the purpose of the valuation; chapter 34 of the book turns this into rules,
which :doc:`model_selection` implements.

How investval is organised
==========================

Each module covers one or a few chapters (see :doc:`../book_map`). Inside a
module there are three kinds of objects:

* **formulas** - vectorised functions such as
  :func:`investval.cost_of_capital.lever_beta`;
* **models** - functions that chain formulas into a valuation and return a
  result object with the value, its components and a projection table, such
  as :func:`investval.dcf.discount_cash_flows`;
* **estimators** - classes with the scikit-learn ``fit`` API for methods
  that estimate parameters from data.

References
==========

A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 1
("Introduction to valuation") and ch. 2 ("Approaches to valuation");
Russian ed. pp. 17-54.
