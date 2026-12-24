.. _ug-financial-services:

===============================
Valuing financial service firms
===============================

Banks, insurance companies, investment banks and asset managers sell
financial products, and three features of their business break the usual
discounted cash flow recipe (chapter 21 of the book):

* **Debt is raw material, not capital.** A bank borrows from depositors
  and bond markets to lend at a higher rate, the way a car maker buys steel.
  Deposits are hard to tell apart from debt, so neither the value of the
  firm nor its cost of capital (the weighted cost of debt and equity) can
  be measured.
* **Regulation.** Regulators set the equity a bank or an insurer must hold
  as a share of its assets (the *capital ratio*), restrict what it may
  invest in and who may enter the business.
* **Reinvestment is invisible.** Financial firms invest in people and
  brands, which accounting treats as expenses; capital expenditure is
  negligible, and working capital, if defined as current assets minus
  current liabilities, is most of the balance sheet and swings wildly.

The book's answer is to value the **equity** directly, discounting cash
flows to stockholders at the cost of equity, and to redefine reinvestment.
For the same reason only equity multiples (price-earnings, price to book)
make sense in relative valuation. The functions live in
:mod:`investval.financial_services`; the dividend discount models come from
:mod:`investval.dcf` (see :ref:`ug-ddm`).

Dividend discount models
========================

Dividends are observable, financial firms pay out a large share of their
earnings, and in the long run a bank pays out what its regulators and its
growth allow, so the dividend discount model is the natural starting point.
Its inputs are the cost of equity, expected growth and the payout ratio,
and the three must hang together: a firm that grows at *g* and earns a
return on equity (ROE, net income over book equity) of *ROE* on what it
retains can pay out :math:`1 - g / ROE` of its earnings.

HSBC in 2010 earned 74.8 pence a share and paid a dividend of 36 pence, a
payout ratio of 48.13 %. With a beta (sensitivity to the market) of 1, a
risk-free rate of 4 % and an equity risk premium of 5.5 % (5 % for a mature
market plus 0.5 % for its exposure to Asia), its cost of equity is 9.5 %.
Valued as a firm in stable growth of 3.5 % a year (book illustration 21.1):

.. code-block:: python

   >>> from investval.dcf import ddm_gordon, stable_payout_ratio
   >>> from investval.financial_services import roe_from_payout_ratio
   >>> ke = 0.04 + 1.0 * 0.055
   >>> round(ddm_gordon(36.0 * 1.035, ke, 0.035), 1)
   621.0

The stock traded at 635 pence. But a 3.5 % growth rate with a 48.13 %
payout assumes an ROE of only 6.75 %, below the cost of equity
(:func:`~investval.financial_services.roe_from_payout_ratio`); if HSBC can
earn its cost of equity, it can pay out 63.16 % for the same growth
(:func:`~investval.dcf.stable_payout_ratio`) and is worth 815 pence:

.. code-block:: python

   >>> round(roe_from_payout_ratio(0.035, 36.0 / 74.8), 4)
   0.0675
   >>> payout = stable_payout_ratio(0.035, 0.095)
   >>> round(payout, 4), round(74.8 * payout * 1.035 / (0.095 - 0.035))
   (0.6316, 815)

A bank that is still growing fast needs a multi-stage model with the payout
rising as growth falls. State Bank of India in 2001 earned an ROE of
19.72 % and paid out 6.41 % of its earnings per share of 38.98 rupees, so it
could grow 18.46 % a year (retention times ROE). The book keeps that up
for four years, then over four more years lets growth fall to 10 %, the ROE
to 18 % (so the stable payout is :math:`1 - 0.10 / 0.18 = 44.44\,\%`) and
the country risk premium of India from 6.43 % to 3 %, which lowers the cost
of equity from 20.34 % to 17.6 %. This is the three-stage model of
:func:`~investval.dcf.ddm_three_stage` (illustration 21.2):

.. code-block:: python

   >>> from investval.dcf import ddm_three_stage
   >>> payout = 2.5 / 38.98
   >>> growth = 0.1972 * (1 - payout)
   >>> res = ddm_three_stage(
   ...     38.98, growth, 4, 4, 0.12 + 0.8 * (0.04 + 0.03 * 2.1433), 0.10,
   ...     payout_ratio=payout, stable_roe=0.18,
   ...     stable_cost_of_equity=0.12 + 0.8 * (0.04 + 0.03),
   ... )
   >>> res.projection[["eps", "payout_ratio", "dps", "present_value"]].round(2)
              eps  payout_ratio    dps  present_value
   period
   1        46.17          0.06   2.96           2.46
   2        54.70          0.06   3.51           2.42
   3        64.79          0.06   4.16           2.38
   4        76.75          0.06   4.92           2.35
   5        89.29          0.16  14.22           5.66
   6       101.99          0.25  25.94           8.69
   7       114.35          0.35  39.95          11.31
   8       125.78          0.44  55.90          13.46
   >>> round(res.terminal_value, 2), round(res.value, 2)
   (809.12, 243.53)

The stock traded at 235 rupees. (The book prints 809.18 and 243.55 because
it rounds earnings per share every year.)

When the return on equity is expected to change, growth gets an extra
"efficiency" term, :math:`g = b \, ROE_{t+1} + (ROE_{t+1} - ROE_t) / ROE_t`
with *b* the retention ratio
(:func:`~investval.growth.fundamental_growth_eps` with ``base_roe``). A firm
that pays no dividends today still has value: as growth slows it can pay
out :math:`1 - g / ROE` of its earnings, so pass that payout path to
:func:`~investval.dcf.ddm_n_stage`:

.. code-block:: python

   >>> import numpy as np
   >>> from investval.dcf import ddm_n_stage
   >>> g = np.array([0.15, 0.15, 0.12, 0.09, 0.06])
   >>> payout = stable_payout_ratio(g, 0.15)  # ROE of 15 %
   >>> payout.round(2)
   array([0. , 0. , 0.2, 0.4, 0.6])
   >>> res = ddm_n_stage(2.0, g, payout, 0.11, 0.04, stable_roe=0.12)
   >>> round(res.value, 2)
   22.62

Two inputs need care. **Betas**: the book unlevers and relevers betas of
non-financial firms to reflect their debt, but the debt of a bank cannot be
measured and all banks are highly levered, so the bottom-up beta of a
financial firm is a (value-weighted) average of the *levered* betas of
firms in its businesses. :func:`~investval.cost_of_capital.bottom_up_beta`
does this with a debt-to-equity ratio of zero; for example, 60 % commercial
banking with a beta of 1.0 and 40 % investment banking with 1.3:

.. code-block:: python

   >>> from investval.cost_of_capital import bottom_up_beta
   >>> round(bottom_up_beta([1.0, 1.3], [0.6, 0.4], 0.0, 0.0).levered_beta, 2)
   1.12

Regression betas are usable only while the regulatory regime is stable.
**Payout**: financial firms buy back stock too; if you add buybacks to
dividends (:func:`~investval.dcf.modified_payout_ratio`, averaged over
several years because buybacks are lumpy), measure retention and growth the
same way.

Free cash flow to equity: reinvestment in regulatory capital
============================================================

Free cash flow to equity (FCFE) is what is left for stockholders after
reinvestment and debt flows. For a bank the reinvestment that matters is in
*regulatory capital*: to grow its loans it must add equity in proportion to
keep its capital ratio. A bank with a 5 % capital ratio that earns $15
million and pays $5 million of dividends adds $10 million of equity, which
supports $200 million of new loans
(:func:`~investval.financial_services.lending_capacity`):

.. code-block:: python

   >>> from investval.financial_services import lending_capacity
   >>> round(lending_capacity(15.0 - 5.0, 0.05), 6)
   200.0

:func:`~investval.financial_services.fcfe_regulatory_capital` builds the
whole valuation: assets grow at a given rate, regulatory capital is assets
times the capital ratio, net income is the ROE times regulatory capital,
and FCFE (the "potential dividend") is net income minus the increase in
regulatory capital. Deutsche Bank lost money in 2008, so the book values it
on normalised numbers at the start of 2009 (illustration 21.3): assets of
EUR 312,882 million growing 4 % a year for five years, a capital ratio that
moves from 10.20 % to a target of 10 %, an ROE that recovers from 9.40 % to
10 %, a cost of equity of 3.6 % + 1.162 × 6 % = 10.572 %; afterwards 3 %
growth and an ROE equal to the cost of equity of 9.6 % (beta 1):

.. code-block:: python

   >>> from investval.financial_services import fcfe_regulatory_capital
   >>> res = fcfe_regulatory_capital(
   ...     312882.0, 0.04, 5, 0.10, 0.10, 0.036 + 1.162 * 0.06, 0.03,
   ...     base_capital_ratio=0.102, base_roe=0.094,
   ...     stable_roe=0.096, stable_cost_of_equity=0.036 + 1.0 * 0.06,
   ... )
   >>> columns = ["change_in_regulatory_capital", "net_income", "fcfe", "present_value"]
   >>> res.projection[columns].round()
           change_in_regulatory_capital  net_income    fcfe  present_value
   period
   1                             1146.0      3147.0  2001.0         1810.0
   2                             1187.0      3301.0  2114.0         1729.0
   3                             1229.0      3463.0  2233.0         1652.0
   4                             1273.0      3631.0  2358.0         1578.0
   5                             1318.0      3807.0  2489.0         1506.0
   >>> round(res.pv_cash_flows), round(res.terminal_value), round(res.value)
   (8275, 39728, 32311)
   >>> round(res.value / 581.85, 2)  # 581.85 million shares
   55.53

The equity is worth EUR 55.53 a share against a price of EUR 48.06 in June
2009. Read the projection before the value: the FCFE is positive and
smooth because the bank only reinvests what its asset growth needs. The
book computes net income on the regulatory capital of the same year; pass
``roe_basis="beginning"`` to apply the ROE to the capital at the start of
the year, the usual definition. The choice matters for the book's own
principle that growth creates value only when the return exceeds the cost
of equity: on beginning capital, an ROE equal to the cost of equity is worth
exactly today's regulatory capital whatever the growth, while on same-year
capital the equity added each year earns a full year's return at once and
growth adds value even then.

The approach rests on one condition: retained earnings count as
reinvestment only if the bank actually grows. A bank whose capital ratio
keeps rising is piling up equity, not reinvesting it. The book also warns
against the shortcut of discounting a bank's *earnings* because it has no
capital expenditure: a bank that pays out all its earnings cannot grow its
loans without breaching its capital ratio, so even a mature bank cannot pay
out 100 %.

Excess return models
====================

The third model values equity as the book equity invested today plus the
present value of the excess returns it is expected to earn,

.. math::

    V_0 = BV_0 + \sum_{t=1}^{\infty} \frac{(ROE_t - k_e) \, BV_{t-1}}
    {(1 + k_e)^t},

where :math:`(ROE - k_e) \times BV` is the excess equity return in
currency (:func:`~investval.financial_services.excess_equity_return`). A
firm that earns exactly its cost of equity is worth its book value whatever
it grows; one that earns less is worth less. Book value measures the equity
invested in a financial firm better than in other firms, because financial
assets are mostly marked to market and depreciation is small (buybacks and
one-time charges can still understate it).

Goldman Sachs in May 2011 had book equity of $78,228 million and earned an
ROE of 11.66 % in 2010 (net income of 8,354 over the book equity of
71,674 at the start of the year); it paid out 10 % and its cost of equity
was 3.5 % + 1.2 × 5 % = 9.5 %. The book keeps these for five years, then
lets the ROE fall to the cost of equity, so excess returns end and the
terminal value of excess returns is zero
(:func:`~investval.financial_services.excess_return_two_stage`,
illustration 21.4):

.. code-block:: python

   >>> from investval.financial_services import excess_return_two_stage
   >>> res = excess_return_two_stage(
   ...     78228.0, 8354.0 / 71674.0, 5, 0.095, 0.03,
   ...     payout_ratio=0.10, stable_roe=0.095,
   ... )
   >>> columns = ["beginning_book_equity", "net_income", "excess_return", "present_value"]
   >>> res.projection[columns].round()
           beginning_book_equity  net_income  excess_return  present_value
   period
   1                     78228.0      9118.0         1686.0         1540.0
   2                     86434.0     10074.0         1863.0         1554.0
   3                     95501.0     11131.0         2059.0         1568.0
   4                    105519.0     12299.0         2275.0         1582.0
   5                    116588.0     13589.0         2513.0         1596.0
   >>> round(res.pv_cash_flows), res.terminal_value, round(res.value)
   (7840, 0.0, 86068)
   >>> round(res.value / 517.735, 2)  # 517.735 million shares
   166.24

At $140.63 a share the stock looked about 18 % undervalued. Book equity
grows each year by the earnings that are not paid out, so the excess
return model gives exactly the value of the dividend discount model with a
terminal price of book equity plus the terminal value: the projection
holds the ``dividends`` to check it. For a path of fading excess returns use
:func:`~investval.financial_services.excess_return_n_stage` with an ROE
path, for example from :func:`~investval.growth.transition_path`; in
stable growth :func:`~investval.financial_services.excess_return_stable`
gives :math:`BV_0 (ROE - g) / (k_e - g)`, the fundamental price-to-book
ratio times book value. An insurer growing 4 % with an 11 % cost of equity
needs an ROE of 13.8 % to justify 1.4 times book value (end-of-chapter
question 3):

.. code-block:: python

   >>> from investval.financial_services import excess_return_stable
   >>> round(excess_return_stable(1.0, 0.138, 0.11, 0.04), 4)
   1.4

Asset-based valuation
=====================

An asset-based valuation values the existing assets, a bank's loans or an
insurer's policies, and subtracts deposits, debt and other claims. Loans
are valued like a bond: the interest as an annuity over their average
maturity plus the principal, discounted at the market rate for loans of
that default risk (from a rating of the portfolio). $1 billion of loans
with an average maturity of eight years paying $70 million of interest, at
a market rate of 6.5 %
(:func:`~investval.financial_services.loan_portfolio_value`):

.. code-block:: python

   >>> from investval.financial_services import loan_portfolio_value
   >>> round(loan_portfolio_value(70.0, 1000.0, 8, 0.065), 1)
   1030.4

The loans are worth more than their face value because they pay more than
the market rate. The approach suits a mature bank or insurer with little
growth; it gives no value to future growth and excess returns, and it is
hard to apply to a firm in several businesses, whose assets would each need
their own cash flows and discount rates.

Relative valuation
==================

Price-earnings ratios of financial firms depend on growth, payout and risk
as for any firm. Two things are specific: provisions for bad loans lower
reported earnings, so conservative banks show higher PE ratios, and
diversified firms mix businesses that deserve very different multiples.
The book's regression for 38 US insurers in May 2011 explains PE ratios by
beta and payout (:func:`~investval.financial_services.insurer_pe_regression`,
data in :func:`~investval.financial_services.load_us_insurers`,
illustration 21.5):

.. code-block:: python

   >>> from investval.financial_services import insurer_pe_regression, load_us_insurers
   >>> table = load_us_insurers()
   >>> predicted = insurer_pe_regression(table["beta"], table["payout_ratio"])
   >>> view = table[["pe"]].assign(predicted=predicted.round(2))
   >>> view.loc[["CNO Financial Group, Inc.", "Aon Corporation"]]
                                pe  predicted
   company
   CNO Financial Group, Inc.  6.31       6.63
   Aon Corporation           21.94      13.44

CNO's low PE reflects its high risk and zero payout: it is fairly priced.
Aon trades well above what its fundamentals justify.

For a firm in several businesses the book values each business with the
multiple of firms that operate mainly in it and adds up the values
(:func:`~investval.financial_services.sum_of_the_parts`). JP Morgan Chase,
2010 net income by business in $ millions and sector PE ratios
(illustration 21.6):

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.financial_services import sum_of_the_parts
   >>> earnings = pd.Series(
   ...     [6639.0, 2526.0, 2074.0, 2084.0, 1079.0, 1710.0, 1258.0],
   ...     index=["investment bank", "retail", "cards", "commercial",
   ...            "securities", "asset management", "private equity"],
   ... )
   >>> res = sum_of_the_parts(earnings, [12.15, 14.8, 14.8, 10.8, 10.8, 15.67, 8.08])
   >>> round(res.value), round(res.implied_multiple, 2)
   (219865, 12.66)

Against a market capitalisation of $168.29 billion the parts are worth
about 30 % more than the whole.

The price-to-book ratio of a financial firm is driven above all by its
ROE: its book equity is close to the market value of its financial assets,
so a bank that earns less than its cost of equity trades below book (see
:func:`~investval.financial_services.excess_return_stable`). Risk and growth
matter too. The book's regression for 54 European banks in May 2011
(:func:`~investval.financial_services.bank_pbv_regression`, data in
:func:`~investval.financial_services.load_european_banks`, illustration
21.7) shows that Alpha Bank, at 0.42 times book, is not cheap given its
2.64 % ROE and collapsing earnings:

.. code-block:: python

   >>> from investval.financial_services import bank_pbv_regression
   >>> round(bank_pbv_regression(0.0264, -0.463, 1.30), 2)
   0.17

The regression coefficients are keyword arguments with the book's values
of 2011 as defaults; refit them on current data before relying on them
(:ref:`ug-multiples`). Comparing banks across countries or businesses
mixes different regulatory regimes, which also show up in the multiples.

Other issues
============

**Loan loss provisions.** Over time provisions should match actual losses.
A bank that provides 8 % of its loans when losses run at 4 % understates
its earnings, ROE and growth, and is undervalued by a model built on them;
restate the provisions at the actual loss rate
(:func:`~investval.financial_services.provision_adjusted_net_income`). With
$1,000 million of loans and $100 million of reported net income:

.. code-block:: python

   >>> from investval.financial_services import provision_adjusted_net_income
   >>> round(provision_adjusted_net_income(100.0, 1000.0, 0.08, 0.04), 6)
   140.0

The book ignores taxes here; pass ``tax_rate`` where provisions are
tax-deductible.

**Human capital.** Training and development expenses can be capitalised
like research expenses, amortised over the average time an employee stays
(:func:`~investval.accounting.capitalize_expenses`). The value they add
depends on staff turnover, on the spending, and above all on paying
employees less than the value they create.

**Regulatory risk.** Most regulatory risk can be diversified away and does
not belong in the discount rate, except where financial firms dominate the
market. Its main effect is on cash flows: restrictions on what a firm may
invest in cap its ROE and growth.

**Subsidies and social investments.** Value them separately from the rest
of the firm: a subsidy guaranteed for ten years is worth the present value
of ten years of the benefit at the risk-free rate
(:func:`~investval.tvm.annuity_present_value`), and lending below market
rates is worth the (negative) present value of the excess returns it
gives up. Deposit insurance priced at a flat rate works like a put option
sold cheaply to risky banks.

Differences from the printed book
=================================

* Illustration 21.1: the ROE implied by 3.5 % growth and a 48.13 % payout
  is printed as 7.27 % (3.5 % divided by the payout ratio); dividing by the
  retention ratio gives 6.75 %. The payout at a 9.5 % ROE is written as
  "(1 − 3.5 %)/9.5 %" but computed correctly as 63.16 %, and the resulting
  value is printed as 729 pence; its own expression gives 815 pence.
* Illustration 21.2: the printed ROE of 19.72 % does not follow from the
  printed net income and book equity (205 / 1,042 = 19.67 %); earnings per
  share are rounded every year, so the terminal price is 809.18 and the
  value 243.55 rupees instead of 809.12 and 243.53.
* Illustration 21.3: the terminal value is written as
  3,807 (1.03)(0.6875) / (0.096 − 0.03), which gives EUR 40,846 million;
  the printed EUR 39,728 million (and the value of EUR 55.53 a share built
  on it) applies the model's own rule to year 6: the stable ROE on that
  year's regulatory capital minus the increase in regulatory capital. Two
  asset figures and one net income figure differ from the computed ones in
  the last digit.
* Illustration 21.4: the present value of the excess returns is printed as
  $7,880 million; the yearly values add up to $7,840 million, which is
  what the printed value of equity ($86,068 million) uses.
* Illustration 21.5: Aon's predicted PE is written with CNO's beta of 2.91
  instead of Aon's 0.61 (the result, 13.44, uses 0.61). The printed R² of
  37.6 % is the adjusted R², and the regression leaves out Genworth.
* Illustration 21.7: the table lists 54 banks, not 55. Refitting the
  regression on the printed table gives a growth coefficient of 0.43, which
  matches the printed t-statistic of 1.81; the printed 0.40 does not. Pass
  ``growth_coefficient=0.43`` to use the refitted value.

See the book, ch. 21, for the full discussion.
