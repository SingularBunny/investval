.. _ug-equity-value:

==================================
From firm value to value per share
==================================

A discounted cash flow valuation of the firm (:ref:`ug-fcff`) discounts the
cash flows of the operating assets, so it values only those assets. Getting
from there to the value of one share takes four steps, which chapter 16 of
the book works through:

1. add what the operating cash flows leave out: cash and marketable
   securities, holdings in other firms and other non-operating assets. The
   sum is the **value of the firm**;
2. subtract the claims on the firm that are not common equity: debt,
   minority interests in consolidated subsidiaries, preferred stock, and
   other claims such as lawsuits and underfunded pensions. What is left is
   the **value of equity**;
3. subtract the value of the employee options and warrants outstanding,
   which leaves the **value of the common stock**;
4. divide by the number of shares outstanding to get the **value per
   share**, split between share classes if their voting rights differ.

:func:`~investval.dcf.equity_bridge` takes the four steps at once; the
other functions on this page, all in :mod:`investval.dcf`, value the pieces.
Telesp (book illustration 15.1) adds BR 1,557 million of cash to its
operating assets of BR 25,901 million and subtracts BR 5,519 million of
debt:

.. code-block:: python

   >>> from investval.dcf import equity_bridge
   >>> res = equity_bridge(25901.0, cash=1557.0, debt=5519.0)
   >>> res.firm_value, res.equity_value
   (27458.0, 21939.0)

Against a market capitalisation of BR 21,982 million, the stock was fairly
priced. Target (illustration 15.2) treats its operating leases as debt when
it computes its cost of capital, so the debt it subtracts includes their
value, $18,162 million in all. With operating assets worth $57,086
million, $1,712 million of cash and 689.13 million shares:

.. code-block:: python

   >>> res = equity_bridge(57086.0, 689.13, cash=1712.0, debt=18162.0)
   >>> round(res.equity_value), round(res.value_per_share, 2)
   (40636, 58.97)

Cash and marketable securities
==============================

Operating cash and excess cash
------------------------------

A firm may need cash to operate: a small retailer in an emerging market,
where most transactions are in cash, needs much more than a manufacturer in
a developed market, which may need none. Cash held for operations that
earns less than a market rate is part of working capital and belongs with
the operating assets. Cash beyond that, and any cash that earns a fair
return for its risk (the risk-free rate on Treasury bills), is a
non-operating asset: value it separately and add it to the value of the
operating assets.

Consolidated or separate valuation
----------------------------------

Cash can be valued together with the operating assets by discounting total
earnings, interest on the cash included, as an FCFE valuation does with net
income. The discount rate must then blend the risk of the operating assets
with that of the cash (a beta of zero), and the blend changes as the firm
grows. Valuing the two separately is safer. Illustration 16.1 compares the
approaches: a firm has $1,200 million of operating assets with a beta of 1,
earning $120 million a year forever with no reinvestment, and $200 million
of cash earning the 4.5 % risk-free rate; the equity risk premium is 5.5 %.
Consolidated, the beta is the value-weighted average of 1 and 0, the cost of
equity 9.21 % and the equity worth $129 million / 9.21 % = $1,400 million.
Separately, the operating assets are worth $120 million / 10 % = $1,200
million, plus $200 million of cash:

.. code-block:: python

   >>> from investval.cost_of_capital import capm_cost_of_equity
   >>> from investval.dcf import fcfe_stable
   >>> from investval.risk import portfolio_beta
   >>> beta = portfolio_beta([1200.0 / 1400.0, 200.0 / 1400.0], [1.0, 0.0])
   >>> cost_of_equity = capm_cost_of_equity(0.045, beta, 0.055)
   >>> round(beta, 4), round(cost_of_equity, 4)
   (0.8571, 0.0921)
   >>> round(fcfe_stable(120.0 + 0.045 * 200.0, cost_of_equity, 0.0))
   1400
   >>> operating = fcfe_stable(120.0, capm_cost_of_equity(0.045, 1.0, 0.055), 0.0)
   >>> equity_bridge(operating, cash=200.0).firm_value
   1400.0

The two agree. The error to avoid is discounting the consolidated $129
million at the 10 % cost of equity of the operating assets alone: the firm
is then worth $1,290 million, because the $9 million of interest is worth
$90 million at 10 % instead of the $200 million of cash that earns it:

.. code-block:: python

   >>> round(fcfe_stable(129.0, 0.10, 0.0)), round(fcfe_stable(9.0, 0.10, 0.0))
   (1290, 90)

When a discount on cash is justified
------------------------------------

Cash that earns a fair return is neutral: it is worth its face value. The
book accepts two reasons for valuing it below face value, and a third for
cash held abroad.

**Cash invested below the market rate.** Small firms and firms in many
emerging markets cannot easily invest in Treasury bills. Cash earning less
than the market rate for its risk is worth only the present value of its
income, :math:`\text{cash} \times \text{cash yield} / \text{required
return}` (:func:`~investval.dcf.cash_value_low_return`). If the $200 million
of illustration 16.1 earned 3 % instead of 4.5 % (illustration 16.2), it
would be worth $133.33 million and the firm $1,333 million; paying the cash
out to stockholders would add $66.67 million to the value of the firm:

.. code-block:: python

   >>> from investval.dcf import cash_value_low_return
   >>> cash = cash_value_low_return(200.0, 0.03, 0.045)
   >>> round(cash, 2), round(equity_bridge(1200.0, cash=cash).firm_value)
   (133.33, 1333)

**Managers who cannot be trusted with cash.** A large cash balance may
tempt managers with a record of bad acquisitions to overpay for another
firm. Investors who expect this discount the cash by the increase in the
probability of such a deal times the expected overpayment
(:func:`~investval.dcf.cash_value_mistrusted`). In illustration 16.3 the cash
raises the probability of an acquisition from 0 to 30 %, on which the
market expects the firm to overpay by $50 million; the firm is worth $1,385
million instead of $1,400 million:

.. code-block:: python

   >>> from investval.dcf import cash_value_mistrusted
   >>> cash_value_mistrusted(200.0, 0.30, 50.0)
   185.0

The discount is largest in firms with poor investment opportunities and poor
management, and absent where management is trusted. Microsoft was not
penalised for its $23.8 billion of cash and short-term investments in 2000
(illustration 16.4); after a decade of lagging the market, a discount
became defensible.

**Cash trapped abroad.** US firms owe the difference between the US and the
foreign tax rate when they bring foreign earnings home, so many leave the
cash in foreign subsidiaries: Cisco had more than $20 billion abroad in
2011. The conservative approach values that cash net of the tax
(:func:`~investval.dcf.cash_value_trapped`): $20 billion at a 20 %
differential rate is worth $16 billion. Firms rarely disclose how much of
their cash is trapped, and the tax is uncertain in the long run: rates
change, and tax holidays have let cash come home at low rates.

.. code-block:: python

   >>> from investval.dcf import cash_value_trapped
   >>> cash_value_trapped(20.0, 0.20)
   16.0

Risky securities and closed-end funds
-------------------------------------

Firms also hold riskier securities: corporate and high-yield bonds, other
firms' stock. Riskier assets raise the expected return, but if the return
is fair for the risk they do not raise the value; only finding undervalued
securities (as Berkshire Hathaway did) or strategic benefits creates value.
The book lists three ways to value such holdings: at market value, the
simplest and often the only practical way for a going concern (Microsoft's
$17.7 billion of investments in 2000 were mostly marked to market); at
market value net of the capital gains tax due on a sale, if the firm is
valued in liquidation or plans to sell; or by valuing the issuers
themselves, best when the holdings are few and large.

Marketable securities get no premium or discount, with one exception:
closed-end funds, whose business is picking securities. A fund that keeps
earning more than its risk warrants is worth a premium over the market
value of its holdings, and one that keeps earning less a discount: the
present value of the excess return
(:func:`~investval.dcf.closed_end_fund_premium`; a negative result is a
discount). Rising Asia (illustration 16.5) holds $4 billion of Asian stocks;
the market is expected to return 12 % and the fund to keep lagging it by
2 %. If the lag lasts forever, the discount is $667 million, 16.67 % of the
holdings; if the fund is liquidated or returns to normal in ten years, it
is an annuity of ten years of excess returns:

.. code-block:: python

   >>> from investval.dcf import closed_end_fund_premium
   >>> premium = closed_end_fund_premium(0.10, 0.12, 4000.0)
   >>> round(premium, 2), round(premium / 4000.0, 4)
   (-666.67, -0.1667)
   >>> round(closed_end_fund_premium(0.10, 0.12, 4000.0, n_years=10), 2)
   -452.02

Holdings in other firms
=======================

How accounting shows them
-------------------------

Accountants classify a holding in another firm by its size:

* a **passive minority** holding (under 20 % of the other firm) is carried
  at cost if held to maturity, at market value if available for sale or
  held for trading; only dividends, interest and, for trading investments,
  unrealised gains reach the income statement;
* an **active minority** holding (20 to 50 %) uses the equity method: cost,
  plus the share of the other firm's profits, less the dividends received;
  its market value appears only when it is sold;
* a **majority** holding (over 50 %) is consolidated: all of the
  subsidiary's assets, liabilities and income appear in the parent's
  statements (in the US, even when the parent owns less than all of it), and
  the share owned by others appears as a **minority interest**, at book
  value.

Valuing them
------------

The book's rule is the same for all three: value the equity of each firm
held separately, with its own cost of capital, growth and reinvestment,
take the parent's share of it and add that to the value of the parent
(:func:`~investval.dcf.cross_holding_value`). For a consolidated subsidiary,
first take its income, capital and debt out of the consolidated figures, or
it is counted twice. Valuing the consolidated firm instead mixes businesses
with different risk and growth, and leaves the share owned by others to be
subtracted: the accounting minority interest is a book value and says
little about the value of their claim
(:func:`~investval.dcf.minority_interest_value`).

Segovia Entertainment (illustration 16.6) reports operating income of $300
million on $1,500 million of capital, and $500 million of debt. Of these,
$100 million of income, $400 million of capital and $150 million of debt
belong to Seville Television, 51 % owned and fully consolidated. Segovia
also owns 15 % of LatinWorks (operating income $75 million, capital $250
million, debt $100 million), a passive holding. All three firms are in
stable growth and pay 40 % tax: Segovia's own business has a 10 % cost of
capital and grows 5 %, Seville 9 % and 5 %, LatinWorks 12 % and 4.5 %. Each
is worth its after-tax operating income, less the reinvestment its growth
needs, capitalised at its cost of capital
(:func:`~investval.dcf.terminal_value_from_earnings`; the return on capital is
the after-tax operating income over the capital):

.. code-block:: python

   >>> from investval.dcf import cross_holding_value, terminal_value_from_earnings
   >>> segovia = terminal_value_from_earnings(
   ...     200.0 * 0.6 * 1.05, 0.10, 0.05, 200.0 * 0.6 / 1100.0
   ... )
   >>> seville = terminal_value_from_earnings(
   ...     100.0 * 0.6 * 1.05, 0.09, 0.05, 100.0 * 0.6 / 400.0
   ... )
   >>> latinworks = terminal_value_from_earnings(
   ...     75.0 * 0.6 * 1.045, 0.12, 0.045, 75.0 * 0.6 / 250.0
   ... )
   >>> round(segovia), round(seville), round(latinworks, 2)
   (1365, 1050, 470.25)
   >>> stakes = cross_holding_value(seville - 150.0, 0.51) + cross_holding_value(
   ...     latinworks - 100.0, 0.15
   ... )
   >>> round(equity_bridge(segovia, cross_holdings=stakes, debt=350.0).equity_value, 2)
   1529.54

The book prints $1,529 million because it rounds the LatinWorks stake,
:math:`0.15 \times 370.25 = 55.54`, down to 55. The consolidated shortcut,
all $300 million of operating income at Segovia's 10 % cost of capital less
the consolidated debt and the accounting minority interest (49 % of
Seville's book equity of 400 - 150), plus 15 % of LatinWorks' book equity
(250 - 100), gives $1,605 million:

.. code-block:: python

   >>> from investval.dcf import minority_interest_value
   >>> consolidated = terminal_value_from_earnings(300.0 * 0.6 * 1.05, 0.10, 0.05, 0.12)
   >>> minority = minority_interest_value(400.0 - 150.0, 0.51)
   >>> res = equity_bridge(
   ...     consolidated, cross_holdings=0.15 * 150.0, debt=500.0, minority_interests=minority
   ... )
   >>> round(consolidated), minority, round(res.equity_value)
   (2205, 122.5, 1605)

At Seville's estimated equity value of $900 million, the minority's claim is
worth ``minority_interest_value(900.0, 0.51)``, $441 million, not the
$122.5 million on the balance sheet.

When information is scarce
--------------------------

Real groups rarely disclose enough to value every holding. Hyundai Heavy
(illustration 16.7), in May 2008, held stakes in seven other Hyundai Group
companies with a book value of KRW 2,232.70 billion. The four listed ones
are valued at their share of market capitalisation, the three private ones
at the price-to-book ratio of listed Korean firms in the same business
(:func:`~investval.dcf.cross_holding_value_from_book`); pandas labels carry
through:

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.dcf import cross_holding_value_from_book
   >>> listed = cross_holding_value(
   ...     pd.Series(
   ...         {"Merchant Marine": 4806.0, "Motors": 17540.0, "Elevator": 688.0, "Corp": 602.0}
   ...     ),
   ...     pd.Series(
   ...         {"Merchant Marine": 0.1760, "Motors": 0.0346, "Elevator": 0.0216, "Corp": 0.0036}
   ...     ),
   ... )
   >>> private = cross_holding_value_from_book(
   ...     pd.Series({"Oil Bank": 329.80, "Samho": 1068.50, "Finance": 88.20}),
   ...     pd.Series({"Oil Bank": 1.10, "Samho": 1.80, "Finance": 1.10}),
   ... )
   >>> pd.concat([listed, private]).round(2)
   Merchant Marine     845.86
   Motors              606.88
   Elevator             14.86
   Corp                  2.17
   Oil Bank            362.78
   Samho              1923.30
   Finance              97.02
   dtype: float64
   >>> round(float(listed.sum() + private.sum()), 2)
   3852.87

The value added to the operating assets is KRW 3,853 billion, not the book
value of 2,233 billion. Tata Motors (same illustration, May 2010) shows how
much can ride on such estimates: its listed holdings in Tata Steel and Tata
Chemicals are worth Rs 13,596 million at market, but more than twenty other
holdings can only be taken at their book value of Rs 137,875 million.
Against operating assets of Rs 210,832 million, the cross holdings are
almost 42 % of the value of the firm; buying its stock is buying a piece
of the Tata Group as much as a car maker:

.. code-block:: python

   >>> res = equity_bridge(210832.0, cross_holdings=13596.0 + 137875.0)
   >>> round(res.cross_holdings / res.firm_value, 3)
   0.418

The book draws the lesson that opacity is costly: firms with tangled cross
holdings that disclose little often trade below the value of what they own.

Other non-operating assets
==========================

**Unutilised assets.** Undeveloped land or a building bought decades ago
generates no cash flows, so a discounted cash flow valuation misses it, and
its book value says little about its worth. Take an inventory of the
valuable ones, estimate their market value (what they would fetch today, or
the present value of the cash flows they would generate if developed) and
add it as ``other_assets``.

**An overfunded pension plan.** The surplus belongs to the stockholders, but
withdrawing it is taxed (at 50 % in the US) and socially costly. The book
adds the surplus net of the tax
(:func:`~investval.dcf.pension_surplus_value`): $1 billion of overfunding
adds $500 million.

.. code-block:: python

   >>> from investval.dcf import pension_surplus_value
   >>> pension_surplus_value(1000.0, 0.50)
   500.0

Claims to subtract
==================

**Debt.** Subtract at least the debt used to compute the cost of capital: if
operating leases were treated as debt there, subtract their debt value too,
as for Target above. **Preferred stock** at market value, or, if it does not
trade, preferred dividends over the cost of preferred stock. **Minority
interests** in consolidated subsidiaries, preferably at estimated market
value.

Other claims are not debt but must be subtracted as well
(``other_claims``):

* **lawsuits**: the probability of losing times the damages, discounted if
  the payment is years away (:func:`~investval.dcf.expected_liability`); a
  10 % chance of losing $1 billion costs $100 million;
* **underfunded pension and health care plans**: the firm will have to set
  cash aside to meet them, although the cost of capital does not treat them
  as debt;
* **deferred tax liabilities**, the least well defined: it is unclear when,
  or whether, the taxes will be paid. The book treats them as a liability
  that comes due when the firm reaches stable growth, discounted to today;
  for $500 million of deferred taxes due in ten years at 8 %, pass
  ``probability=1.0``:

.. code-block:: python

   >>> from investval.dcf import expected_liability
   >>> expected_liability(0.10, 1000.0)
   100.0
   >>> round(expected_liability(1.0, 500.0, discount_rate=0.08, n_years=10), 2)
   231.6

**Future claims are not subtracted.** A firm with no debt today that is
expected to move to a 30 % debt ratio in stable growth will borrow in the
future. The higher debt ratio may affect today's value of the firm through
the cost of capital, but the equity is worth the value of the firm less the
debt outstanding today.

Employee options
================

Why they matter
---------------

Options that a firm grants to its managers and employees are claims on its
equity. When they are exercised the firm either issues new shares below
their value or buys back shares with cash that would otherwise belong to
the stockholders; either way the existing stockholders lose. Options traded
on an exchange, written by others, do not affect the value per share.
Grants became large in the 1990s, especially at technology firms, which use
options to pay employees at every level and even suppliers. Options already
granted lower the value per share today; options expected to be granted
lower future cash flows (see below).

Four ways to allow for options outstanding
------------------------------------------

1. **Fully diluted shares** (:func:`~investval.dcf.value_per_share_fully_diluted`):
   divide the value of equity by the shares there would be if every option
   were exercised today. This counts options deep out of the money and
   options not yet vested, and ignores both the proceeds from exercise and
   the time value of the options: the value per share is too low.
2. **Expected future exercise**: forecast when the options will be exercised
   and allow for the shares the firm will buy back to cover them. It needs a
   forecast of the stock price, which the valuation is supposed to judge;
   the book dismisses it as impractical, and it is not implemented.
3. **Treasury stock** (:func:`~investval.dcf.value_per_share_treasury_stock`):
   fully diluted shares, but add the proceeds from exercise,
   :math:`(E + n_{options} K) / (n + n_{options})`. This ignores the time
   value of the options and overstates the value per share.
4. **Option value** (:func:`~investval.dcf.employee_options_value`,
   :func:`~investval.dcf.value_per_share_option_value`): value the options
   with an option pricing model, subtract their value from the value of
   equity and divide by the shares outstanding, not the fully diluted count:
   :math:`(E - \text{options}) / n`. This is the approach the book
   recommends.

Cisco in May 2011 (illustrations 16.8 and 16.9): equity worth $113,331
million, 5,528 million shares trading at $16.26 and 732 million options
outstanding:

.. code-block:: python

   >>> from investval.dcf import value_per_share_fully_diluted, value_per_share_treasury_stock
   >>> round(value_per_share_fully_diluted(113331.0, 5528.0, 732.0), 2)
   18.1
   >>> round(value_per_share_treasury_stock(113331.0, 5528.0, 208.0, 15.07), 2)
   20.3

The treasury stock calculation counts only the 208 million options the book
calls in the money, at an average strike of $15.07 (proceeds of $3,135
million). They are the first two strike brackets of Cisco's table, 71
million options at an average of $10.62 and 137 million at $17.38; the
second bracket's average strike is in fact above the $16.26 price.

For the option value approach the book values the 732 million options as
one option with their average strike ($21.39) and maturity (3.94 years), a
40 % volatility and Cisco's 1.48 % dividend yield, using the Black-Scholes
model adjusted for the dilution that exercise causes
(:func:`investval.options.dilution_adjusted_call`; see :ref:`ug-options`).
It does not print the risk-free rate; 3.5 %, the Treasury rate of May 2011
used for Target in chapter 15, reproduces its $2.96 an option:

.. code-block:: python

   >>> from investval.dcf import value_per_share_option_value
   >>> cisco = (113331.0, 5528.0, 732.0, 21.39, 3.94, 0.40, 0.035, 0.0148)
   >>> res = value_per_share_option_value(*cisco, price=16.26)
   >>> round(res.option_value, 2), round(res.options_value), round(res.value_per_share, 2)
   (2.96, 2164, 20.11)

The book prints $2,165 million and $20.10 (it truncates 111,166 / 5,528 =
20.1096). The value per share lies between the fully diluted and treasury
stock values, as the book expects, and well above the $16.26 price.

Vesting, taxes and the choice of stock price
--------------------------------------------

**Vesting.** Options not yet vested may never vest if the employee leaves,
so they are worth less than vested ones; for large grants to managers the
book treats the difference as small (Cuny and Jorion, 1995, and Carpenter,
1998, model forfeiture and early exercise).

**Taxes.** When options are exercised the firm deducts the difference
between the stock price and the strike as an employee expense. The book
values the options after tax, :math:`\text{value} \times (1 - t)`
(``tax_rate=``), which, unlike multiplying the exercise value by the tax
rate, also credits the options out of the money:

.. code-block:: python

   >>> taxed = value_per_share_option_value(*cisco, price=16.26, tax_rate=0.35)
   >>> round(taxed.options_value), round(taxed.value_per_share, 2)
   (1407, 20.25)

**Which stock price?** The market price is at hand, but valuing the options
at the market price and then comparing the resulting value per share with
that same price is inconsistent. The book suggests valuing the options at
the estimated value per share: start from the treasury stock value and
iterate, valuing the options at each new value per share, until the two
agree. ``iterate=True`` does this; with ``price=None``, the default, it
starts from the treasury stock value of all the options at their average
strike:

.. code-block:: python

   >>> fixed = value_per_share_option_value(*cisco, iterate=True)
   >>> round(fixed.value_per_share, 2), round(fixed.options_value)
   (19.87, 3488)
   >>> round(fixed.underlying, 2), fixed.n_iterations > 1
   (19.87, True)

The options are worth more at $19.87 than at $16.26, so the value per share
falls. (The book reports $2,637 million of after-tax options and $20.00 a
share after iterating; those figures cannot be reproduced and do not agree
with each other.)

**Private firms** have neither a stock price nor a volatility. Either fall
back on the treasury stock approach, or value the options at the value per
share from the discounted cash flow valuation (with iteration) and the
volatility of comparable public firms.

Warrants and the conversion options of convertible bonds and preferred
stock dilute the common stock in the same way and are treated the same way;
because they trade, their market prices can stand in for their values.

Options granted in the future
-----------------------------

Options expected to be granted in the future also take a share of the
future cash flows from today's stockholders. Forecasting their number and
terms is hopeless beyond a year or two, so the book treats future grants as
an operating expense, a share of revenue or operating income that should
fall as the firm matures. Since 2007 US and international accounting
standards expense options when they are granted, so current operating
margins already include them: keeping the current margin assumes grants
continue at today's rate (as the book does for Cisco), and moving to the
industry's margin assumes they converge to the industry's rate.

Voting and non-voting shares
============================

Dividing by the number of shares assumes every share has the same rights.
When some carry more votes, they should be worth more, while the total
value of equity stays the same (:func:`~investval.dcf.voting_share_values`).
With a fixed premium for voting shares (Lease, McConnell and Mikkelson found
an average of 5.44 % across 26 US firms with two classes of common stock in
1983, though four firms that also had voting preferred stock showed a
discount of about 1.17 %): $500 million of equity, 25 million voting and 25
million non-voting shares and a 10 % premium:

.. code-block:: python

   >>> from investval.dcf import voting_share_values
   >>> res = voting_share_values(500.0, 25.0, 25.0, voting_premium=0.10)
   >>> round(res.nonvoting_value, 2), round(res.voting_value, 2)
   (9.52, 10.48)

The book prefers a premium that varies with the value of control. Value the
firm as it is run (the status quo value) and as the best management would
run it (the optimal value). Every share is worth the status quo value per
share; the voting shares, which can bring the change about, share in
addition the expected value of control, the probability of a change of
management times the difference in value. Adris Grupa, a Croatian tobacco
company, in June 2010 (illustration 16.10): status quo value HRK 5,484
million, optimal value HRK 5,726 million (more debt, a lower cost of
capital, no investments earning less than their cost), a 30 % probability
of a change of management (low because the family controls the firm),
9.616 million voting and 6.748 million non-voting shares:

.. code-block:: python

   >>> adris = voting_share_values(
   ...     5484.0, 9.616, 6.748, optimal_value=5726.0, probability_of_change=0.30
   ... )
   >>> round(adris.nonvoting_value, 2), round(adris.control_premium, 2)
   (335.13, 7.55)
   >>> round(adris.voting_value, 2)
   342.68

The worse the firm is run and the likelier a change, the larger the
premium.

Reading the results
===================

:class:`~investval.dcf.EquityBridgeResult` keeps every step of the walk,
``firm_value``, ``equity_value``, ``common_equity_value`` and
``value_per_share``, next to the inputs; ``to_series()`` and ``summary()``
give a report. The fields keep the kind of the inputs: an array of
operating asset values gives a range of values per share, and pandas inputs
keep their labels:

.. code-block:: python

   >>> import numpy as np
   >>> grid = equity_bridge(
   ...     np.array([55000.0, 57086.0, 59000.0]), 689.13, cash=1712.0, debt=18162.0
   ... )
   >>> grid.value_per_share.round(2)
   array([55.94, 58.97, 61.74])

:class:`~investval.dcf.ValuePerShareResult` also reports the stock price
used to value the options (``underlying``) and how many times they were
valued (``n_iterations``). Compare the value per share with the market
price: Cisco at $20.11 against $16.26 looked undervalued.

Pitfalls
========

* **Counting income twice.** The operating income behind the value of the
  operating assets must exclude the interest on cash, the income of the
  holdings added separately and, for consolidated subsidiaries valued
  separately, their income, capital and debt.
* **Discounting cash at the operating cost of capital** (illustration
  16.1), or the reverse mistake, valuing at face value cash that earns less
  than the market rate.
* **Subtracting the accounting minority interest**, a book value, instead of
  the minority's share of the estimated value of the subsidiary.
* **Subtracting the wrong debt**: less than the cost of capital assumed
  (forgetting capitalised leases), or debt the firm will only borrow in the
  future.
* **Counting the options twice** by dividing by the fully diluted share
  count after subtracting their value; with the option value approach,
  divide by the shares outstanding.
* **Taking the ranking of the approaches for granted.** For Cisco the
  option value approach falls between the fully diluted and the treasury
  stock values, but this is not guaranteed: the dilution adjustment can
  value deep in-the-money options below their exercise value, and very
  volatile options can be worth more than the fully diluted approach
  implies.
* **Letting cross holdings drive the value unnoticed** (Tata Motors): when
  they are a large part of the firm, the value of the firm is only as good
  as the estimates of the holdings.

Differences from the printed book
=================================

* Illustration 15.4 (Gerdau Steel, p. 550) divides by "449,82"; the share
  count of the text, 1,681.12 million, gives the printed $10.12. The text
  gives cash as $2,404 million, the formula as $2,403 million.
* Illustration 16.2 (p. 592): the Russian text says stockholders "would
  receive only $66.67 million" if the cash were paid out; $66.67 million is
  what paying it out would add to the value of the firm (200 - 133.33).
* Illustration 16.6 (pp. 604-606): the introduction gives LatinWorks'
  operating income as $80 million, the valuation uses $75 million. The
  15 % stake in LatinWorks, 55.54, is printed and added as 55, so the total
  is 1,529.54 rather than 1,529. LatinWorks' book equity is given as "$250
  million (capital invested minus debt)"; capital minus debt is 250 - 100 =
  150, and 15 % of it is the $22.5 million the book adds. The formula for the
  consolidated operating assets lacks its division sign, and the text says
  the consolidated estimate ($1,605 million) "equals" the correct value of
  $1,529 million.
* Illustration 16.7 (p. 607) prints Tata Steel's market value as Rs 13,527
  million; with Rs 24.3 million for Tata Chemicals, the total of Rs 13,596
  million needs Rs 13,571.7 million (transposed digits).
* Illustration 16.8 (p. 616) counts as "in the money" the 137 million
  options of the second strike bracket, whose average strike of $17.38 is
  above the $16.26 price.
* Illustration 16.9 (p. 620) does not print the risk-free rate (3.5 %
  reproduces its numbers), truncates 20.1096 to 20.10, and reports $2,637
  million of after-tax options and $20.00 a share for the iterated
  valuation. The fixed point is $19.87 with options worth $3,488 million,
  and (113,331 - 2,637) / 5,528 is 20.02, not 20.00.
* Illustration 16.10 (p. 624) prints the share counts as "9616 млн" and
  "6748 млн"; its own arithmetic (335.13 HRK a share, the premium divided by
  9.616) needs 9.616 million and 6.748 million shares.

See the book, ch. 16, for the full discussion.
