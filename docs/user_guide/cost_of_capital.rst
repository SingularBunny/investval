.. _ug-cost-of-capital:

====================================
Risk parameters and cost of capital
====================================

A discounted cash flow valuation discounts each cash flow at the cost of
the money behind it: cash flows to equity investors at the **cost of
equity**, cash flows to all investors in the firm at the **cost of
capital**, the average of the costs of equity, debt and preferred stock
weighted by their market values. Chapter 8 of the book ("Estimating risk
parameters and costs of financing") estimates the firm-specific inputs of
these rates:

* the **beta**, which measures how much market risk a firm's equity
  carries;
* the **default spread**, which measures how much more than the government
  the firm pays to borrow;
* the **weights** of debt, equity and hybrid securities.

The risk-free rate and the equity risk premium they are combined with are
the subject of chapter 7 (see :doc:`rates`). The functions of this chapter
live in :mod:`investval.cost_of_capital`; the page also points to a few
neighbours: :mod:`investval.risk` (returns from prices, multi-factor
models), :mod:`investval.rates` (country risk, converting rates between
currencies) and :mod:`investval.accounting` (operating leases).

.. code-block:: python

   >>> from investval import cost_of_capital as cc

The three building blocks are

.. math::

   k_e = r_f + \beta \times ERP, \qquad
   k_d = r_f + \text{default spread}, \qquad
   k_c = k_e \frac{E}{D + E} + k_d (1 - t) \frac{D}{D + E}.

* :math:`k_e`, the **cost of equity**, comes from the capital asset pricing
  model (CAPM): the risk-free rate :math:`r_f` plus beta times the equity
  risk premium :math:`ERP`, the extra return investors demand for holding
  an average-risk stock instead of a riskless government bond.
* :math:`k_d`, the pre-tax **cost of debt**, is the risk-free rate plus the
  default spread.
* :math:`k_c`, the **cost of capital** (weighted average cost of capital,
  WACC), weights the two by the market values of equity :math:`E` and debt
  :math:`D`. Interest is tax deductible, so debt costs :math:`k_d (1 - t)`
  after tax, where :math:`t` is the **marginal** tax rate, the rate on the
  last dollar of income (not the effective rate, taxes paid over taxable
  income).

Betas
=====

A beta measures the risk that an investment adds to a diversified
portfolio: a stock with a beta of 1.2 tends to move 1.2 % when the market
moves 1 %. The book estimates betas in three ways: from past stock prices
(regression betas), from the fundamentals of the business (bottom-up
betas) and from accounting earnings (accounting betas). It prefers
bottom-up betas, for reasons that the regression output itself makes
clear.

Regression betas
----------------

The standard approach regresses the returns of a stock on the returns of a
market index, :math:`R_j = a + b R_m`, usually over five years of monthly
returns. :class:`~investval.cost_of_capital.RegressionBeta` fits the
regression and reports what to read from it:

* ``beta_``, the slope: the beta;
* ``alpha_``, the intercept. The CAPM says
  :math:`R_j = R_f + \beta (R_m - R_f) = R_f (1 - \beta) + \beta R_m`, so
  it predicts an intercept of :math:`R_f (1 - \beta)`; the difference,
  **Jensen's alpha**, says how much better or worse than expected, given
  its beta, the stock did over the period
  (:func:`~investval.cost_of_capital.jensens_alpha`);
* ``r2_``, the R-squared: the share of the stock's variance explained by
  the market. The rest, ``1 - r2_``, is firm-specific risk, which
  diversified investors can eliminate and are not paid for;
* ``beta_stderr_``, the standard error of the slope: how far the true beta
  may be from the estimate.

The book's first illustration (8.1) regresses Boeing's monthly returns,
January 1996 to December 2000, on the S&P 500 and finds a slope of 0.56, an
intercept of 0.54 % a month, an R-squared of 9.43 % and a standard error of
0.23. The average monthly risk-free rate over the period was 0.4 %:

.. code-block:: python

   >>> round(cc.jensens_alpha(0.0054, beta=0.56, riskfree_rate=0.004), 4)
   0.0036

Boeing beat the CAPM's prediction by 0.36 % a month. The book compounds
this rounded figure to an excess return of 4.41 % a year
(:math:`1.0036^{12} - 1`); passing ``periods_per_year=12`` to the call
above compounds the unrounded 0.364 % and gives 4.46 %. That does not make
Boeing a good investment for the future, and part of the excess may belong
to the whole aerospace sector. Only 9.43 % of
Boeing's risk came from the market; 90.57 % was firm-specific. The standard
error puts the true beta between 0.33 and 0.79 with 67 % confidence (one
standard error either side) and between 0.10 and 1.02 with 95 % confidence
(two standard errors): a wide range, and a typical one for US stocks.

With your own data, compute returns from prices with
:func:`investval.risk.holding_period_returns` (dividends included) and fit.
The example assumes daily prices and index levels as pandas Series with a
DatetimeIndex (``return_interval`` and ``n_years`` need dates) and
dividends recorded on their ex-dividend dates; spread the dividends over
the price dates first, with zero on the other days:

.. code-block:: python

   from investval.risk import holding_period_returns

   dividends = dividends.reindex(prices.index, fill_value=0.0)
   index_dividends = index_dividends.reindex(index_levels.index, fill_value=0.0)
   market = holding_period_returns(index_levels, index_dividends)
   stock = holding_period_returns(prices, dividends)
   est = cc.RegressionBeta(return_interval="ME", n_years=5).fit(market, stock)
   est.beta_, est.alpha_, est.r2_, est.beta_stderr_
   est.beta_interval(2.0)                       # 95 % range of the beta
   est.jensens_alpha(rf_monthly, periods_per_year=12)

``return_interval="ME"`` compounds the daily returns into monthly ones; a
month counts only if the stock and the index have a return on every day
of it. ``n_years=5`` keeps the last 60 calendar months.

Pass a DataFrame of several stocks as ``y`` to estimate the betas of a
whole list of comparable firms at once; the attributes then become Series
indexed by stock, missing returns are dropped stock by stock, and a stock
with too short a history stops the fit with an error that names it.

Three choices change a regression beta, and the estimator makes each of
them explicit:

* **The period** (``n_years``). Five years give more data, but the firm may
  have changed in the meantime: Boeing bought Rockwell and McDonnell
  Douglas during the period of illustration 8.1. Bloomberg uses two years.
* **The return interval** (``return_interval``). Daily returns give more
  observations but bias the betas of thinly traded stocks downwards: on
  days without trades the return is zero whatever the market does. Weekly
  or monthly returns reduce the bias; ``method="dimson"`` corrects it by
  adding lagged and leading market returns to the regression and summing
  the slopes (Dimson, 1979, cited by the book).
* **The market index** is the ``X`` you pass. Services regress against the
  local index, which suits a local investor; a globally diversified
  investor needs a global index. Titan Cement, a Greek firm, has a beta of
  0.93 against the Athens index and 0.33 against the European or the global
  MSCI index (illustration 8.2). An index dominated by one firm gives
  precise but meaningless betas: Nokia was 75 % of the Helsinki index, so
  its regression against that index was nearly a regression on itself.

Beta services adjust raw betas towards one, because betas tend to drift
towards one over time. Bloomberg uses 0.67 times the raw beta plus 0.33
(figure 8.2); the book finds the weights arbitrary. Bloomberg's raw beta
for Boeing over the same period is 0.57 rather than 0.56, because it uses
price returns without dividends:

.. code-block:: python

   >>> round(cc.adjusted_beta(0.57), 2)
   0.71

Fundamental determinants of beta
--------------------------------

A beta is not a statistical accident: it follows from three choices of the
firm.

**The business.** Cyclical businesses (housing, cars) and products whose
purchase customers can postpone (luxury goods) have higher betas than
food processing, tobacco or diapers.

**Operating leverage**, the weight of fixed costs, makes operating income
swing more than revenue and raises beta. From the outside it can be
measured as the degree of operating leverage, the percentage change in
operating income per percentage change in revenue:

.. code-block:: python

   >>> cc.degree_of_operating_leverage(ebit_growth=0.32, revenue_growth=0.25)
   1.28

**Financial leverage** multiplies the risk of the business for the equity
investors. If debt carries no market risk and interest is tax deductible,
the levered (equity) beta is the unlevered beta of the business times
:math:`1 + (1 - t) D/E` (Hamada). Boeing's regression beta of 0.56 reflects
its average debt-to-equity ratio of 15.56 % over 1996-2000; at a 35 % tax
rate its unlevered beta is 0.51, and relevering it shows how beta grows
with debt (illustration 8.3):

.. code-block:: python

   >>> import numpy as np
   >>> bu = cc.unlever_beta(0.56, debt_to_equity=0.1556, tax_rate=0.35)
   >>> round(bu, 2)
   0.51
   >>> debt_to_capital = np.array([0.0, 0.3, 0.6, 0.9])
   >>> cc.lever_beta(bu, debt_to_capital / (1 - debt_to_capital), 0.35).round(2)
   array([0.51, 0.65, 1.  , 3.48])

:func:`~investval.cost_of_capital.lever_beta` and
:func:`~investval.cost_of_capital.unlever_beta` also take a ``debt_beta``
for debt that carries market risk, and ``tax_rate=0`` gives the version
without taxes, :math:`\beta_L = \beta_U (1 + D/E)`. A negative
debt-to-equity ratio (net debt, when cash exceeds debt) is allowed.

Bottom-up betas
---------------

Because a firm's beta is the value-weighted average of the betas of its
businesses, it can be built from the betas of other firms instead of the
firm's own price history:

1. identify the businesses the firm is in;
2. collect the regression betas of publicly traded firms in each business;
3. unlever the average beta with the average debt-to-equity ratio
   (:func:`~investval.cost_of_capital.comparables_unlevered_beta`);
4. weight the unlevered betas of the businesses by the value of the firm in
   each (operating income or revenue if values are not available);
5. lever the result at the firm's current debt-to-equity ratio
   (:func:`~investval.cost_of_capital.bottom_up_beta` does steps 4 and 5).

Bottom-up betas beat regression betas on four counts:

* an average of many noisy betas is far more precise: with :math:`n`
  comparable firms the standard error shrinks by :math:`\sqrt{n}`, so an
  average standard error of 0.50 over 100 software firms becomes 0.05
  (:func:`~investval.cost_of_capital.bottom_up_beta_standard_error`);
* they reflect today's business mix, and even planned acquisitions or
  divestitures;
* they use today's (or the planned) debt-to-equity ratio, while a
  regression beta reflects the average leverage of the regression period;
* they need no price history of the firm itself, so they work for private
  firms, divisions, IPOs and firms just restructured.

**Comparable firms.** Cement firms worldwide (108 of them) have an average
beta of 0.99, an average debt-to-equity ratio of 27.06 % and an average tax
rate of 34.2 %; Titan Cement's unlevered beta follows (illustration 8.6):

.. code-block:: python

   >>> round(cc.comparables_unlevered_beta([0.99], [0.2706], 0.342), 2)
   0.84

Pass the betas, debt-to-equity ratios and tax rates of all the comparable
firms and the function averages them. By default it unlevers the average
beta with the average ratio, the book's preference, because errors in
individual betas tend to offset; ``unlever_each=True`` averages individual
unlevered betas instead. The simple mean is the default (it shrinks the
standard error most); ``average="median"`` resists outliers, and
``weights`` gives a value-weighted mean, which lets a few large firms
dominate.

**Operating leverage.** Comparable firms may differ from the firm in their
cost structure. Dividing the unlevered beta by one plus the comparables'
ratio of fixed to variable costs gives a pure business beta, which is then
relevered for the firm's own cost structure. For Vans Shoes, the 21 listed
footwear firms have an unlevered beta of 0.5081 and fixed costs of 42.08 %
of variable costs; Vans' ratio is 31.16 %, its debt-to-equity ratio
9.41 % and its tax rate 34.06 % (illustration 8.4):

.. code-block:: python

   >>> round(cc.lever_beta(0.5081, debt_to_equity=0.0941, tax_rate=0.3406), 4)
   0.5396
   >>> business = cc.remove_operating_leverage(0.5081, fixed_to_variable=0.4208)
   >>> round(business, 4)
   0.3576
   >>> vans = cc.add_operating_leverage(business, fixed_to_variable=0.3116)
   >>> round(cc.lever_beta(vans, debt_to_equity=0.0941, tax_rate=0.3406), 3)
   0.498

The footwear firms have an average (levered) beta of 0.79 and an average
debt-to-equity ratio of 75 %. Relevered at Vans' much lower 9.41 %, their
unlevered beta gives Vans 0.54 (the book prints 0.5397, from the unrounded
0.50813); correcting for Vans' lighter fixed costs brings it down to 0.50
(the book prints 0.4981).

**Several businesses.** In 2000 Boeing was in commercial aircraft (unlevered
beta 0.91) and in defense and space systems (0.80). Each segment's value is
estimated as its revenue ($26,929 million and $18,125 million) times the
typical ratio of enterprise value to sales of its business (1.12 and 0.70);
equity was worth $55.2 billion and debt $7.85 billion (illustration 8.5):

.. code-block:: python

   >>> import pandas as pd
   >>> res = cc.bottom_up_beta(
   ...     pd.Series({"aircraft": 0.91, "defense": 0.80}),
   ...     pd.Series({"aircraft": 26_929 * 1.12, "defense": 18_125 * 0.70}),
   ...     debt_to_equity=7.85 / 55.2,
   ...     tax_rate=0.35,
   ... )
   >>> res.weights.round(4)
   aircraft    0.7039
   defense     0.2961
   Name: weight, dtype: float64
   >>> round(res.unlevered_beta, 4), round(res.levered_beta, 4)
   (0.8774, 0.9585)

The bottom-up beta of 0.96 is far from the regression beta of 0.56, and a
more realistic measure of Boeing's risk after its acquisitions.

The same weighted average gives the beta of a firm after an acquisition.
Boeing (unlevered beta 0.88, firm value $36,418 million) bought McDonnell
Douglas (0.81, $14,698 million) with new shares, so the combined firm's
debt-to-equity ratio was 6,123 / 44,993 (illustration 8.7):

.. code-block:: python

   >>> res = cc.bottom_up_beta([0.88, 0.81], [36_418, 14_698], 6_123 / 44_993, 0.35)
   >>> round(res.unlevered_beta, 2), round(res.levered_beta, 2)
   (0.86, 0.94)

**Cash.** Cash has a beta close to zero, so the unlevered beta of a sector
whose firms hold cash understates the beta of their businesses. With 10 %
of value in cash, an unlevered sector beta of 1.00 becomes a business beta
of 1.00 / 0.90 = 1.11 (box "Cash and betas"):

.. code-block:: python

   >>> round(cc.cash_adjusted_beta(1.00, cash_to_value=0.10), 2)
   1.11

``comparables_unlevered_beta(..., cash_to_value=...)`` applies the same
correction. Cash appears a second time at the firm level: the cash-adjusted
business betas give the beta of the operating assets, which discounts
operating cash flows; the beta of the whole firm treats the firm's own cash
as an asset with a zero beta (``bottom_up_beta(..., cash=...)``, fields
``unlevered_beta_with_cash`` and ``levered_beta_with_cash``).

Comparable firms may trade in other markets: the book sees no reason why a
US steel company's beta should not apply to an Indonesian one, because the
country's extra risk enters through the country risk premium, not the beta
(:doc:`rates`). The exception is a product that is discretionary in one
market and a necessity in another, such as phone service in emerging
markets.

Accounting betas
----------------

Regressing changes in a division's earnings on changes in the earnings of
the market gives an accounting beta, useful in principle for divisions and
private firms. For Boeing's defense business, 1980-1994 (illustration 8.8):

.. code-block:: python

   >>> sp500 = [-2.10, -6.70, -45.50, 37.70, 41.80, -11.80, 7.00, 41.50]
   >>> sp500 += [41.80, 2.60, -18.00, -47.40, 64.50, 20.00, 25.30]
   >>> defense = [-12.70, -35.56, 27.59, 159.36, 13.11, -26.81, -16.83]
   >>> defense += [20.24, 18.81, -29.70, -40.00, -35.00, 10.00, -7.00, 11.00]
   >>> est = cc.RegressionBeta().fit(np.array(sp500) / 100, np.array(defense) / 100)
   >>> round(est.beta_, 2), round(est.alpha_, 2)
   (0.65, -0.03)
   >>> round(est.beta_stderr_, 2), round(est.r2_, 2)
   (0.37, 0.19)

With one observation a year the regression is imprecise: a standard error
of 0.37 and an R-squared of 0.19. The book adds two objections: accountants
smooth earnings over periods, which pulls accounting betas towards one,
and earnings move with accounting choices and cost allocations unrelated
to risk. It almost never uses accounting betas, uses regression betas of
single firms reluctantly, and prefers bottom-up betas.

Cost of equity
==============

With a beta, the risk-free rate and the equity risk premium, the CAPM gives
the cost of equity. The book uses two kinds of premium (chapter 7,
:doc:`rates`): a *historical* premium, the average excess return of stocks
over government bonds in the past, and an *implied* premium, the expected
return that today's stock prices and expected cash flows imply. Boeing's
bottom-up beta of 0.9585, a 5 % Treasury bond rate and a historical
premium of 5.51 % give (illustration 8.9):

.. code-block:: python

   >>> round(cc.capm_cost_of_equity(0.05, beta=0.9585, equity_risk_premium=0.0551), 4)
   0.1028

With the implied premium of 2.87 % at the end of 2000 the cost of equity
would be 7.75 %. Multi-factor models replace :math:`\beta \times ERP` by a
sum of betas times factor premiums
(:func:`investval.risk.factor_model_expected_return`).

Some analysts add a small-firm premium of about 4 % (13.5 % for a small
firm with a beta of 1.2 at a 3.5 % risk-free rate and a 5 % premium;
:func:`investval.risk.composite_cost_of_equity`). The
book warns that the premium is estimated with a standard error of about
2 %, opens the door to adding a premium for every market anomaly, and
should shrink as a small firm grows; it prefers to capture the extra risk
in the beta, for example through operating leverage. For firms exposed to
emerging markets, the country risk premium is added on top (see
:doc:`rates`).

Cost of debt
============

The pre-tax cost of debt is the risk-free rate plus the default spread the
firm would pay today (:func:`~investval.cost_of_capital.pretax_cost_of_debt`).
The spread comes from

* the yield of the firm's traded long-term bonds, if it has liquid ones;
* its bond rating (:func:`~investval.cost_of_capital.rating_default_spread`);
  use the rating of the company, not of a single (possibly secured) bond;
* its recent borrowing from banks;
* a **synthetic rating**: the rating of the firms whose **interest
  coverage ratio** (operating income over interest expense,
  :func:`~investval.cost_of_capital.interest_coverage_ratio`) is similar
  (:func:`~investval.cost_of_capital.synthetic_rating`,
  :func:`~investval.cost_of_capital.synthetic_default_spread`), with the
  book's tables 8.1 (market capitalisation below $5 billion) and 8.2 (above;
  ``table="large"``). Firms with large operating leases (rentals of shops,
  planes or offices for years ahead, which the book treats as debt; see
  Weights below) should add the current lease expense to both operating
  income and interest expense
  (``interest_coverage_ratio(..., lease_expense=...)``).

Interest is tax deductible, so the cost that matters is after tax, at the
**marginal** tax rate rather than the effective rate; a firm with operating
losses gets no tax benefit in the loss years. Boeing, rated AA, borrowed at
5 % + 1 % in December 2000; its marginal tax rate was 35 % (illustration
8.11):

.. code-block:: python

   >>> kd = cc.pretax_cost_of_debt(0.05, default_spread=0.01)
   >>> round(cc.after_tax_cost_of_debt(kd, tax_rate=0.35), 4)
   0.039

(The spreads of tables 8.1 and 8.2 are those of January 2011: AA paid
0.65 % then, ``cc.rating_default_spread("AA")``.) The same cost applies to
short-term and long-term debt.

Firms in emerging markets rarely have ratings, and conservative analysts
assume that no firm borrows more cheaply than its government. Embraer had
operating income of $527 million and interest expense of $176 million in
2007, a BBB synthetic rating (spread 1.50 % at the time) and a Brazilian
sovereign spread of 2.00 % on top of a 3.8 % Treasury rate (illustration
8.12):

.. code-block:: python

   >>> coverage = cc.interest_coverage_ratio(527.0, 176.0)
   >>> round(coverage, 2), cc.synthetic_rating(coverage, table="large")
   (2.99, 'BBB')
   >>> kd = cc.pretax_cost_of_debt(0.038, 0.015, country_default_spread=0.02)
   >>> round(kd, 4), round(cc.after_tax_cost_of_debt(kd, 0.34), 4)
   (0.073, 0.0482)

A firm with much of its revenue in dollars abroad may bear only part of the
sovereign spread; pass a fraction of it.

Hybrid securities
=================

**Preferred stock** pays a fixed dividend that is not tax deductible;
treated as a perpetuity, its cost is the dividend over the price. Ford's
preferred stock paid $1.875 a year and traded at $26.475 in April 2011
(illustration 8.13):

.. code-block:: python

   >>> round(cc.cost_of_preferred_stock(1.875, 26.475), 4)
   0.0708

At 7.08 % it cost Ford more than its debt after taxes (5.10 %) and less
than its equity (10.5 %), as preferred stock should: its holders are paid
after the lenders and before the shareholders.

**Convertible bonds** are split into a straight bond, valued at the rate the
firm would pay on straight debt and counted as debt, and a conversion
option, the rest of the market value, counted as equity. MGM Resorts' 4.25 %
convertible had four years left, traded at 112 % of par, and straight debt
would have cost MGM 10 % (illustration 8.14):

.. code-block:: python

   >>> res = cc.convertible_bond_components(1120.0, 1000.0, 0.0425, 0.10, 4.0)
   >>> round(res.straight_debt), round(res.conversion_option)
   (818, 302)

For the whole $1.15 billion issue, worth $1.288 billion, the same function
gives $940 million of debt and $348 million of equity. The book prints
$916 million and $372 million: it applied the straight value per $1,000 of
face value (0.818) to $1,120 million instead of the $1,150 million face
value.

Weights
=======

**What counts as debt.** Only interest-bearing liabilities, short-term and
long-term, plus operating leases, which commit the firm to fixed payments
just like a loan (convert them with
:func:`investval.accounting.capitalize_operating_leases`). Accounts payable
and supplier credit are not debt.

**Market values, not book values.** The cost of capital is the cost of
raising money today, and securities are issued at market prices. Book
values are not more conservative either: with a 15 % cost of equity and a
5 % after-tax cost of debt, a market debt ratio of 10 % gives 14 %, the
book debt ratio of 30 % gives 12 % (the 5 % is already after tax, hence
``tax_rate=0.0``):

.. code-block:: python

   >>> round(cc.wacc(0.15, 0.05, tax_rate=0.0, debt_to_capital=0.10), 4)
   0.14
   >>> round(cc.wacc(0.15, 0.05, tax_rate=0.0, debt_to_capital=0.30), 4)
   0.12

The market value of equity is the number of shares times the price, plus
other equity claims such as management options and conversion options.
Most debt does not trade, so the book revalues book debt as a single bond:
the interest expense is the coupon, the face-value-weighted average
maturity is the maturity, and the current pre-tax cost of debt is the
yield. $1 billion of debt with $60 million of interest and six years to
maturity, at 7.5 %, is worth $930 million; Boeing's $6,972 million of book
debt with $453 million of interest and an average maturity of 13.76 years,
at 6 %, is worth $7,291 million (illustration 8.16):

.. code-block:: python

   >>> round(cc.market_value_of_debt(1000.0, 60.0, cost_of_debt=0.075, maturity=6.0))
   930
   >>> round(cc.market_value_of_debt(6972.0, 453.0, cost_of_debt=0.06, maturity=13.76))
   7291

Adding $556 million of operating leases gives $7,847 million of debt
against $55,197 million of equity: a market debt-to-capital ratio of
12.45 %, against 36.15 % from the book values of debt ($6,972 million) and
equity ($12,316 million)
(:func:`~investval.cost_of_capital.debt_to_capital_ratio`,
:func:`~investval.cost_of_capital.debt_to_equity_ratio`).

**Gross or net debt.** Net debt subtracts cash from debt, a common practice
in Latin America and Europe. It is safer to work with gross debt and add
cash to the value of the operating assets. If you use net debt, use it
everywhere: lever the beta with net debt to equity, weight the cost of
capital with net debt, and subtract net debt (not gross debt) from the
value of the firm. Netting assumes that cash and debt are equally risky,
which flatters riskier firms.

Cost of capital
===============

:func:`~investval.cost_of_capital.cost_of_capital` weights the costs by
market values and returns the pieces with the result;
:func:`~investval.cost_of_capital.wacc` does the same from a debt ratio
(which must not be negative). Boeing in December 2000 (illustration 8.17),
with the cost of equity, the cost of debt and the market values above:

.. code-block:: python

   >>> res = cc.cost_of_capital(0.1028, 0.06, 0.35, equity=55_197.0, debt=7_847.0)
   >>> round(res.equity_weight, 4), round(res.debt_weight, 4)
   (0.8755, 0.1245)
   >>> round(res.cost_of_capital, 4)
   0.0949

``print(res.summary())`` shows all the fields, and ``res.debt_to_equity``
is the ratio to lever the beta with, so that the cost of equity and the
weights describe the same leverage.

Embraer, the Brazilian aircraft maker, in March 2008 (illustrations 8.10,
8.12 and 8.18): the unlevered beta of aerospace firms worldwide is 0.75;
levered at Embraer's gross debt-to-equity ratio of 26.84 % and a 34 % tax
rate it becomes 0.88. With a 3.8 % Treasury rate, a 4 % premium for a
mature market and Brazil's country risk premium, the cost of equity in
dollars is 8.31 %; the after-tax cost of debt is 4.82 % (above), equity is
worth R$12,729 million and debt R$2,915 million, and the cost of capital
in dollars is 7.66 %
(:math:`1.0766 \times 1.06 / 1.02 - 1 = 11.88\,\%` in nominal reais, with
inflation of 6 % in Brazil and 2 % in the US;
:func:`investval.rates.convert_rate_currency`). With net debt instead,
cash exceeded debt, net debt was R$-1,422 million and the beta fell to
0.695; ``cost_of_capital`` accepts the negative debt, and the equity weight
exceeds one:

.. code-block:: python

   >>> beta = cc.lever_beta(0.75, -1_422 / 12_729, 0.34)
   >>> round(beta, 3)
   0.695
   >>> ke = cc.capm_cost_of_equity(0.038, 0.695, 0.04) + 0.27 * 0.0366
   >>> res = cc.cost_of_capital(ke, 0.073, 0.34, equity=12_729.0, debt=-1_422.0)
   >>> round(res.equity_weight, 4), round(res.cost_of_capital, 4)
   (1.1258, 0.0791)

(The term :math:`0.27 \times 3.66\,\%` is Brazil's country risk premium of
3.66 % scaled by Embraer's exposure to it, lambda = 0.27;
:func:`investval.rates.country_risk_cost_of_equity` computes the whole cost
of equity with ``country_lambda=0.27``, see :doc:`rates`. The book prints
cash of R$4,437 million, which would make net debt R$-1,522 million; its
calculations use R$-1,422 million.)

What firms actually do
======================

A survey of 27 large US companies (Bruner, Eades, Harris and Higgins,
1998; book table 8.3) found that 81 % used the CAPM for the cost of
equity; 70 % used Treasury bonds of ten years or longer as the risk-free
rate; 52 % took betas from published sources and 30 % estimated their own;
37 % used an equity risk premium of 5-6 %; 52 % used the marginal cost of
borrowing and the marginal tax rate; and 59 % weighted debt and equity at
market values (15 % at book values).

Pitfalls
========

* A regression beta is one noisy estimate: check its standard error before
  using it, and prefer a bottom-up beta.
* A narrow index dominated by a few firms produces betas that look precise
  and mean little.
* Unlever a regression beta with the leverage of the regression period,
  lever a bottom-up beta with today's (or the planned) leverage.
* Use the marginal tax rate for the tax benefit of interest, and no tax
  benefit in years of operating losses.
* Use the company's rating, not the rating of a secured bond issue.
* Weight at market values, count operating leases as debt and leave out
  non-interest-bearing liabilities.
* Gross debt or net debt: pick one and apply it to the beta, the weights
  and the bridge from firm value to equity value.

See the API reference of :mod:`investval.cost_of_capital` for every
parameter; the chapter is ch. 8 of A. Damodaran, *Investment Valuation*,
3rd ed. (Wiley, 2012).
