.. _api:

=============
API reference
=============

Every public function and class, grouped by module. Modules follow the
chapters of the book (see :doc:`../book_map`); each function page gives the
formula, the parameters with their units, a runnable example and the
chapter it comes from.

Configuration
=============

.. currentmodule:: investval

.. autosummary::
   :toctree: generated
   :nosignatures:

   get_config
   set_config
   config_context

Foundations
===========

Discounting, financial statements, risk and the inputs of every discount rate
(chapters 2-11).

.. autosummary::
   :toctree: generated
   :recursive:

   tvm
   accounting
   cashflows
   risk
   efficiency
   rates
   cost_of_capital
   growth

Valuation models
================

Discounted cash flow models (chapters 12-16 and 34), relative valuation
(chapters 17-20) and option pricing with its applications (chapters 5 and
28-30).

.. autosummary::
   :toctree: generated
   :recursive:

   dcf
   multiples
   options

Special cases
=============

Firms and assets the standard models do not fit (chapters 21-27).

.. autosummary::
   :toctree: generated
   :recursive:

   financial_services
   negative_earnings
   young_firms
   private_firms
   acquisitions
   real_estate
   other_assets

Value enhancement and uncertainty
=================================

Chapters 31-33.

.. autosummary::
   :toctree: generated
   :recursive:

   enhancement
   probabilistic

Additions to the book
=====================

Methods the book does not cover, added for checking and qualifying valuations: the IAAO
ratio study, conformal prediction intervals, auction premia and win probabilities, and
time on the market and the cost of vacancy, and owner taxes as a pluggable regime. The sources
and studies behind each, and the defaults that have no source, are in :doc:`../evidence`.

.. autosummary::
   :toctree: generated
   :recursive:

   ratio_study
   intervals
   auctions
   survival
   tax

Infrastructure
==============

Reference tables, shared statistics, the estimator base classes and the exceptions.

.. autosummary::
   :toctree: generated
   :recursive:

   datasets
   stats
   base
   exceptions
