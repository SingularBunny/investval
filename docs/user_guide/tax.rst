.. _ug-tax:

====================================
Taxes of a property owner as regimes
====================================

.. note::

   *An addition to the book.* *Investment Valuation* taxes a property at one
   marginal rate (ch. 26). :mod:`investval.tax` lets a cash flow model use
   a tax *regime* instead, and :mod:`investval.tax.russia` implements the
   regimes of a private owner in the Russian Federation from the Tax Code
   (part two, https://www.consultant.ru/document/cons_doc_LAW_28165/:
   chapters 23, 26.2 and 32, article 430), with the amounts of the 2026 tax
   year as defaults.

The book's cash flow of a property subtracts :math:`t \times` taxable
income, with a loss saving taxes elsewhere. That is the tax of a
corporation. A person who lets a flat, an office or a parking space pays
something else: a tax on *revenue* with fixed payments on top, a minimum
tax that bites in a loss, a progressive scale that depends on the owner's
wages. Written as one rate, each of these is wrong in one direction or the
other, and the error is invisible because the result looks plausible.

The interface
=============

A regime (:class:`~investval.tax.TaxRegime`) takes the year's income
figures of a property - revenue, operating expenses, interest,
depreciation, capital spending - and returns a
:class:`~investval.tax.TaxBreakdownResult`:

``tax``, ``contributions``, ``property_tax``
   The components charged to the property.
``total``
   Their sum: what the property costs its owner in taxes. The cash flow
   models subtract this.
``total_paid``
   Everything the owner pays under the regime in the year, including what
   he would pay without the property.
``effective_rate``
   ``total / revenue``. Read this, not the headline rate of the regime.
``components``
   The regime's own lines (tax before an offset, the offset, a minimum
   tax).

:class:`~investval.tax.FlatTax` is the book's single rate in this form, and
:func:`~investval.real_estate.property_fcff` and
:func:`~investval.real_estate.property_fcfe` take either ``tax_rate=`` or
``tax=``: ``tax=FlatTax(t)`` gives exactly the numbers of ``tax_rate=t``.

.. code-block:: python

   >>> from investval.real_estate import property_fcfe
   >>> from investval.tax import FlatTax
   >>> args = (7_101_363.0, 3_957_737.0, 2_000_000.0, 1_545_000.0)
   >>> round(property_fcfe(*args, 0.38)), round(property_fcfe(*args, tax=FlatTax(0.38)))
   (1164048, 1164048)

The Russian owner regimes
=========================

:class:`~investval.tax.russia.SimplifiedIncomeTax`
   The simplified tax system (*uproshchyonnaya sistema
   nalogooblozheniya*, USN) of a sole proprietor on revenue: 6 % of
   revenue, no expenses deducted. The proprietor's own insurance
   contributions reduce the tax, down to zero without employees (art.
   346.21, p. 3.1).
:class:`~investval.tax.russia.SimplifiedProfitTax`
   The same system on revenue less expenses: 15 %, with operating
   expenses, interest, capital spending, the property tax and the
   contributions deducted, and a minimum tax of 1 % of revenue (art.
   346.16, 346.18).
:class:`~investval.tax.russia.PersonalIncomeTax`
   Personal income tax (*nalog na dokhody fizicheskikh lits*, NDFL) of an
   individual: rent on top of wages on the scale of art. 224 - 13 % up to
   2.4 million roubles a year, then 15 %, 18 %, 20 % and 22 %. No expenses
   are deducted.
:class:`~investval.tax.russia.PropertyTax`
   The tax on the property of individuals (*nalog na imushchestvo
   fizicheskikh lits*) on the cadastral value at the municipal rate
   (chapter 32), an optional part of each regime.
:class:`~investval.tax.russia.EntrepreneurContributions`
   The proprietor's insurance contributions (*strakhovye vznosy*) for
   himself (art. 430): 57,390 roubles for 2026 whatever the income, plus
   1 % of the income above 300,000, at most 321,818.

The amounts are parameters. ``EntrepreneurContributions.for_year`` and
``PersonalIncomeTax.for_year`` give those of other years printed in the
Code and raise for a year they do not know: silently using last year's
amounts would give a plausible, wrong result.

A worked example: a tax of 59,190 that is not a 12 % rate
=========================================================

A sole proprietor lets two parking spaces for 20,000 roubles a month each:
480,000 a year, with 180,000 of operating expenses. On the simplified
system on revenue, 6 % is 28,800. The contributions are 57,390 plus 1 % of
180,000, together 59,190; they exceed the tax and offset it to zero, and
they are paid:

.. code-block:: python

   >>> from investval.tax.russia import SimplifiedIncomeTax
   >>> res = SimplifiedIncomeTax().breakdown(480_000.0)
   >>> res.components["tax_before_offset"], res.components["contribution_offset"]
   (28800.0, 28800.0)
   >>> res.tax, res.contributions, res.total, round(res.effective_rate, 4)
   (0.0, 59190.0, 59190.0, 0.1233)

Revenue times 6 % would show 28,800 and overstate the return. But 59,190
read as "a 12 % tax" is wrong as well when the proprietor has another
business: the 57,390 fixed part would be paid without the property, which
adds only its 1,800 above the threshold. The regime computes the owner's
year with and without the property and charges the difference:

.. code-block:: python

   >>> res = SimplifiedIncomeTax(has_other_activity=True).breakdown(480_000.0)
   >>> res.total, res.total_paid, round(res.effective_rate, 5)
   (1800.0, 59190.0, 0.00375)

The two readings differ by 57,390 a year, more than the whole tax on this
income, so the choice is the user's (``has_other_activity``, with the
other business's revenue in ``other_income`` when it is known).

In a cash flow, give the operating expenses so that the regime sees
revenue, not only the net operating income of 300,000:

.. code-block:: python

   >>> from investval.real_estate import property_fcfe
   >>> property_fcfe(
   ...     300_000.0, 0.0, 0.0, 0.0,
   ...     tax=SimplifiedIncomeTax(), operating_expenses=180_000.0,
   ... )
   240810.0

On revenue less expenses the contributions are an expense; the base is
480,000 - 180,000 - 57,390 = 242,610 and the tax 36,391.50. With expenses
above revenue the minimum tax of 1 % of revenue remains:

.. code-block:: python

   >>> from investval.tax.russia import SimplifiedProfitTax
   >>> res = SimplifiedProfitTax().breakdown(480_000.0, operating_expenses=180_000.0)
   >>> res.taxable_income, res.tax, res.total
   (242610.0, 36391.5, 93781.5)
   >>> SimplifiedProfitTax().breakdown(480_000.0, operating_expenses=900_000.0).tax
   4800.0

An individual who is not a proprietor pays income tax on the rent at the
brackets the rent reaches on top of his wages; the property tax is added:

.. code-block:: python

   >>> from investval.tax.russia import PersonalIncomeTax, PropertyTax
   >>> regime = PersonalIncomeTax(
   ...     other_income=2_300_000.0, property_tax=PropertyTax(2_000_000.0, 0.001)
   ... )
   >>> res = regime.breakdown(480_000.0)
   >>> res.tax, res.property_tax, res.components["marginal_rate"]
   (70000.0, 2000.0, 0.15)

Pitfalls
========

* **Effective, not headline.** The same regime gives very different
  effective rates at different incomes: a proprietor's burden is
  :math:`\max(6\% \times R, C(R))`, a fixed payment at small incomes and
  6 % at large ones.
* **Property tax counted twice.** A regime with ``property_tax`` adds it to
  the total; pass operating expenses (and a net operating income) before
  that tax, or leave it out of the regime.
* **Exemptions and applicability are not checked.** A proprietor on the
  simplified system may be exempt from the property tax on business
  property (art. 346.11, p. 3); the tax of the self-employed does not
  apply to non-residential property. The library computes; it does not
  decide which regime the law allows.
* **One rate is still taken elsewhere.**
  :func:`~investval.real_estate.property_cost_of_capital` uses
  ``tax_rate`` for the tax saving on interest: under the simplified system
  on revenue interest saves nothing, so the right rate there is zero, not
  the effective rate of the regime. The same holds for any after-tax cost
  of debt. :func:`~investval.real_estate.reservation_price` and
  :func:`~investval.real_estate.breakeven_appreciation` take a cash flow
  *after* taxes: compute it with a regime first.
* **Not modelled:** advance payments and their dates, carrying losses and
  the excess minimum tax forward, the deduction of the purchase price, the
  limits of revenue for the simplified system.

This is arithmetic, not tax advice: check the amounts and the regime with
an accountant.

See also :ref:`the API reference <api>` for :mod:`investval.tax` and
:mod:`investval.tax.russia`.
