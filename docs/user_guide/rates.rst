.. _ug-rates:

===================================================
Risk-free rates, equity risk premiums and spreads
===================================================

.. currentmodule:: investval.rates

Every discount rate in a valuation has the same structure: the rate an
investor earns without risk, plus a premium for the risk taken. The capital
asset pricing model (CAPM) adds one premium, for the market as a whole;
multi-factor models add one per factor; the cost of debt adds a default
spread. Chapter 7 of A. Damodaran's *Investment Valuation* (3rd ed., Wiley,
2012; "the book" below) shows how to estimate these inputs, and
:mod:`investval.rates` implements its methods. All rates are decimals:
``0.0431`` means 4.31 %.

The examples use the book's own inputs, which come from different dates and
sources: the US Treasury bond rate is 3.29 % on January 1, 2011 in the
implied premium example and 3.5 % in the other early-2011 examples, for
instance; each example keeps its own number. Table numbers
are the book's; the tests of investval cite the pages of the Russian
translation (Альпина Паблишер, 2025).

The chapter's reference tables are DataFrames in :mod:`investval.datasets`
whose ``attrs["source"]`` and
``attrs["as_of"]`` record where and when the numbers come from. They
describe markets at the start of 2011, so they reproduce the book's examples
but are not current data:

==========================================  ===========================================================
Table of the book                           Loader
==========================================  ===========================================================
7.3 Historical equity premiums, US          :func:`~investval.datasets.load_historical_premiums_us`
7.4 Historical equity premiums, 19 markets  :func:`~investval.datasets.load_historical_premiums_global`
7.5 Government ratings and default spreads  :func:`~investval.datasets.load_country_default_spreads`
7.6 Corporate bond spreads by rating        :func:`~investval.datasets.load_bond_default_spreads`
==========================================  ===========================================================


The risk-free rate
==================

An asset is risk-free when its actual return always equals its expected
return. That takes two conditions:

* **no default risk** - only a government that issues its own currency can
  always pay, because it can print money; even that fails when a government
  repudiates debt or borrows in a foreign currency;
* **no reinvestment risk** - the rate must hold for the whole horizon. A
  six-month Treasury bill is not risk-free for a five-year cash flow,
  because nobody knows the bill rate in six months; strictly, each cash flow
  needs the rate on a zero-coupon government bond maturing on its date.

As a practical compromise the book discounts long-lived valuations at the
long-term (usually 10-year) government bond rate: with a normal upward
sloping yield curve, matching each cash flow to its own rate changes values
little. The rate must also match the cash flows: dollar cash flows take a
dollar rate, cash flows in real terms a real rate (for example the yield of
inflation-protected US Treasury bonds, TIPS).

When the government itself can default
--------------------------------------

In many emerging markets investors expect the government to default even on
local currency debt, or there are no long-term local currency bonds at all.

**Net out the default spread.** In early 2011 the Indian government's
10-year rupee bond yielded 8 %. Rating agencies rate governments separately
for borrowing in local and in foreign currency; India's local currency
rating from Moody's was Ba1 (Moody's scale runs Aaa, Aa1 ... Baa3, Ba1 ...;
Ba1 corresponds to S&P's BB+), and governments with that rating paid an
average default spread of 2.40 % on their dollar bonds (table 7.5, which
lists Moody's sovereign ratings with these average spreads). Spreads are
measured on dollar bonds because only there a default-free benchmark, the
US Treasury bond, exists; the book assumes that the same spread is the
default component of the government's local currency yield:

.. code-block:: python

    >>> from investval import datasets, rates
    >>> spreads = datasets.load_country_default_spreads()
    >>> float(spreads.loc["India", "default_spread"])
    0.024
    >>> round(rates.riskfree_rate_government_bond(0.08, default_spread=0.024), 4)
    0.056

So the rupee risk-free rate is 5.60 %. A government rated Aaa (AAA at S&P)
in its own currency is treated as default-free and its bond rate used as is.
The spread can also come from the market for credit default swaps (CDS),
where investors buy insurance against the government's default. In March
2011 Brazil's 10-year government bond in its own currency (the real, plural
reais) yielded 8.25 % and its CDS cost 0.75 % a year, giving a risk-free
rate in reais of 7.50 %:

.. code-block:: python

    >>> round(rates.riskfree_rate_government_bond(0.0825, 0.0075), 4)
    0.075

CDS spreads react to news faster than ratings, but they are more volatile
and move from day to day.

**Build it from fundamentals.** A risk-free rate compensates for expected
inflation plus a real return. If capital flows freely between markets, real
rates should be roughly equal everywhere, so the book takes the 1 % TIPS
yield as the real rate and adds 6 % expected Indian inflation:

.. code-block:: python

    >>> round(rates.riskfree_rate_fundamentals(0.06, real_rate=0.01), 4)
    0.07

The two methods give 5.6 % and 7.0 % for the same currency: each estimate
is uncertain. The book uses the government bond when one trades and falls
back on fundamentals when none does. It adds inflation and the real rate,
an approximation; the exact combination is
:math:`(1 + r)(1 + \pi) - 1` (:func:`investval.tvm.real_to_nominal`), which
differs only at high inflation.

**Read it from forward exchange rates.** Interest rate parity ties the
forward exchange rate :math:`F` (for delivery in *n* years) to the spot rate
:math:`S` and the interest rates of the two currencies,
:math:`F = S \, (1 + r_{local})^n / (1 + r_\$)^n`, with both rates quoted in
local currency per dollar. With 38.10 Thai baht per dollar spot, 61.36 baht
for delivery in ten years and a 5 % US Treasury bond rate, the 10-year baht
rate is :math:`1.05 \times (61.36 / 38.10)^{1/10} - 1`:

.. code-block:: python

    >>> round(rates.riskfree_rate_forward(38.10, 61.36, 0.05, maturity=10), 4)
    0.1012

Long-dated forwards rarely trade in emerging markets. With only a one-year
forward, the book computes the one-year local rate, takes its excess over
the one-year Treasury bill rate and adds that excess to the long-term
Treasury bond rate.

**Convert a mature-currency rate.** If expected inflation is the only
reason rates differ across currencies, a dollar rate converts exactly with
the inflation differential,
:math:`(1 + r_\$)(1 + \pi_{local})/(1 + \pi_\$) - 1`. A 4 % dollar rate, 2 %
dollar inflation and 11 % inflation in Indonesian rupiah:

.. code-block:: python

    >>> round(rates.convert_rate_currency(0.04, inflation=0.02, target_inflation=0.11), 4)
    0.1318

If none of these works, the book values the company in dollars or euros
instead of the local currency.


The equity risk premium
=======================

Historical premiums
-------------------

The common estimate of the equity risk premium is the average return of
stocks in excess of government securities over a long past period.
Practitioners' estimates for the United States range from 3 % to 12 %
(as reported in the book), although they use the same data, because of
three choices:

* **The period.** Short periods may reflect today's attitude to risk but
  are very noisy. If annual returns are independent, the standard error of
  an average over *n* years is :math:`\sigma / \sqrt{n}`; with the 20 %
  annual standard deviation of US stock returns in 1926-2010 (Ibbotson
  data; the premiums of table 7.3 start in 1928) this gives the book's
  table 7.2:

  .. code-block:: python

      >>> rates.risk_premium_standard_error(0.20, [5, 10, 25, 50]).round(4)
      array([0.0894, 0.0632, 0.04  , 0.0283])

  A 10-year estimate has a standard error of 6.3 %, as large as the
  long-run premiums themselves (4.31-7.62 % for 1928-2010 in table 7.3
  below). The book approximates the standard deviation of the premium by
  that of stock returns; with annual data at hand, use the standard
  deviation of the annual excess returns, as
  :func:`historical_equity_risk_premium` does.
* **The risk-free security.** Measure the premium over the security whose
  rate you will add it to: Treasury bonds for long-term valuation, not
  bills. Because the US yield curve has mostly sloped upwards, premiums
  over bills are larger.
* **Arithmetic or geometric average.** The arithmetic average is the best
  estimate of next year's premium if returns are uncorrelated over time.
  Stock returns are negatively correlated over long horizons (good years
  tend to be followed by bad ones), so the arithmetic average overstates
  what an investor earns by holding stocks for many years; the geometric
  (compounded) average measures that holding-period return, and valuation
  needs long-term expected returns.

Table 7.3 shows how far apart the choices fall (premiums of stocks over
Treasury bills and over Treasury bonds):

.. code-block:: python

    >>> us = datasets.load_historical_premiums_us()
    >>> columns = ["tbills_arithmetic", "tbills_geometric", "tbonds_arithmetic", "tbonds_geometric"]
    >>> print(us[columns].to_string())
               tbills_arithmetic  tbills_geometric  tbonds_arithmetic  tbonds_geometric
    period
    1928-2010             0.0762            0.0567             0.0603            0.0431
    1960-2010             0.0583            0.0444             0.0413            0.0309
    2000-2010             0.0137           -0.0079            -0.0226           -0.0411

For a mature market, one with a long history and little country risk, the
book's choice in this chapter is 4.31 %: the geometric premium over
Treasury bonds in 1928-2010, the longest period to keep the standard error
down. The country risk examples below use it as the mature-market premium.

To compute premiums from your own annual returns use
:func:`historical_equity_risk_premium`. The arithmetic premium is the
average of the annual excess returns, the geometric premium the difference
between the geometric average returns of stocks and of bonds (the book's
convention), and the standard error uses the standard deviation of the
annual excess returns. With four years of made-up returns (two Series are
aligned on their years):

.. code-block:: python

    >>> import pandas as pd
    >>> years = [2007, 2008, 2009, 2010]
    >>> stocks = pd.Series([0.15, -0.10, 0.25, 0.05], index=years)  # total returns
    >>> bonds = pd.Series([0.04, 0.05, 0.03, 0.04], index=years)  # T-bond returns
    >>> res = rates.historical_equity_risk_premium(stocks, bonds)
    >>> round(res.arithmetic_premium, 4), round(res.geometric_premium, 4)
    (0.0475, 0.0396)
    >>> round(res.standard_error, 4)
    0.0786

Outside the United States most stock markets have shorter or broken
histories. Even the 111 years (1900-2010) of the 19 markets in table 7.4,
compiled by E. Dimson, P. Marsh and M. Staunton of the London Business
School (:func:`~investval.datasets.load_historical_premiums_global`), leave standard errors of
1.5-3 %; with ten years of volatile data, historical premiums of emerging
markets are too noisy to use. The book instead adds a country risk premium
to the mature-market premium (see `Country risk`_).

Implied premiums
----------------

The implied premium needs no history. If the market is priced correctly,
the level of a stock index equals the present value of the cash it will
pay to investors; the discount rate that makes the two equal is the
expected return on stocks, and the premium is that return minus the
risk-free rate.

With cash flows growing at a constant rate *g* forever, the present value
is the Gordon growth model :math:`P = CF_1 / (r - g)`, so
:math:`r = CF_1 / P + g` (:func:`implied_equity_risk_premium_gordon`, which
takes next year's cash flow as an amount). The book's introductory example:
the S&P 500 at 900 with an expected dividend yield of 2 %, so
:math:`CF_1 = 0.02 \times 900 = 18`, growth of 7 % and a 6 % risk-free rate
give an expected return of 9 % and a premium of 3 %:

.. code-block:: python

    >>> round(rates.implied_equity_risk_premium_gordon(900.0, 18.0, 0.07, 0.06), 4)
    0.03

The example is only illustrative: its growth rate exceeds the risk-free
rate, which the book rules out in its actual estimate. No firm can grow
faster than the economy forever, and the nominal growth of the economy is
inflation plus real growth, which the book takes to be about the risk-free
rate (expected inflation plus the real rate). So it sets long-term growth
equal to the risk-free rate.

That estimate (:func:`implied_equity_risk_premium`, which takes the cash
yield of the last year) uses dividends plus buybacks and two stages. On
January 1, 2011 the S&P 500 stood at 1257.64 and its companies had returned
53.96 index points to investors in 2010 (a cash yield of 4.29 %). Analysts
expected earnings to grow 6.95 % a year for five years; cash flows are
assumed to grow at that rate, and after year five at the 3.29 % Treasury
bond rate. The last argument is the risk-free rate, which is also the
stable growth rate unless ``stable_growth`` is given; ``n_years=5`` is the
default:

.. code-block:: python

    >>> res = rates.implied_equity_risk_premium(1257.64, 53.96 / 1257.64, 0.0695, 0.0329)
    >>> round(res.cost_of_equity, 4), round(res.equity_risk_premium, 4)
    (0.0849, 0.052)
    >>> res.projection[["cash_flow", "present_value"]].round(2)
          cash_flow  present_value
    year
    1         57.71          53.20
    2         61.72          52.44
    3         66.01          51.70
    4         70.60          50.97
    5         75.51          50.25
    >>> round(res.terminal_cash_flow, 2)
    77.99
    >>> round(res.terminal_value, 2), round(res.pv_terminal_value, 2)
    (1501.23, 999.08)

The expected return is 8.49 % (8.485 % unrounded) and the implied premium
5.20 %. The terminal value is the value of the index at the end of year
five, :math:`CF_6 / (r - g_s) = 77.99 / (0.08485 - 0.0329) = 1501.2`; the
present values of
the five cash flows and of the terminal value add up to the index level.
The result is a :class:`~investval.dcf.DCFResult`.

The same function gives the premium of the Brazilian market (the Bovespa,
the index of the São Paulo exchange) on September 30, 2009: index 61 172,
a cash yield of 4.95 %, earnings growth of 6 % for five years, then the
3.45 % US Treasury bond rate. The book computes it in dollars, with dollar
growth rates, so the dollar risk-free rate applies and the 5.72 % is a
dollar premium for the Brazilian market as a whole, an alternative to
adding a country premium to a mature-market premium (next section):

.. code-block:: python

    >>> round(rates.implied_equity_risk_premium(61172.0, 0.0495, 0.06, 0.0345).equity_risk_premium, 4)
    0.0572

Implied premiums move with prices, earnings and interest rates. The book's
series for the S&P 500 since 1960 peaked at 6.5 % in 1978, fell to 2 % at
the end of the dot-com boom, rose sharply in the last weeks of 2008, and
each time drifted back towards its long-run average. Because of that mean
reversion the book suggests normalising today's premium: average the
implied premiums of the last 10-15 years, or predict the premium from the
Treasury bond rate (premiums are higher when inflation and rates are high).
Its regression of implied premiums on the T-bond rate over 1996-2010 is
premium = 2.97 % + 0.2903 × T-bond rate (:math:`R^2` = 15 %). Its footnote
applies the regression to a 3.5 % T-bond rate with a slope of 0.149 instead
and gets 3.49 %, where the printed equation gives 3.99 %; the book does not
say which slope is right. :func:`implied_equity_risk_premium_regression`
defaults to the printed equation, the one shown with its statistics, and
takes the slope as a keyword; re-estimate the regression on current data
before relying on it:

.. code-block:: python

    >>> round(rates.implied_equity_risk_premium_regression(0.035), 4)
    0.0399
    >>> round(rates.implied_equity_risk_premium_regression(0.035, slope=0.149), 4)
    0.0349

Which premium?
--------------

Historical and implied premiums can differ widely: at the end of 2008 the
historical premium was 3.88 % and the implied one 6.43 %. The book ties the
choice to your view of markets (:func:`recommended_equity_risk_premium`):

* ``"efficient"`` - the market is right in the aggregate, though it
  misprices individual stocks: use the current implied premium
  (``current_implied=``). ``"market_neutral"`` gives the same answer for a
  valuation that must judge a stock against the market as it is priced
  today, as in equity research or when pricing an acquisition;
* ``"mean_reverting"`` - the market often errs and premiums return to the
  historical norm: use the historical premium (``historical=``);
* ``"efficient_on_average"`` - markets are right on average but wrong at
  times: use the average implied premium over a long period
  (``average_implied=``), 3.95 % for 1960-2010.

Pass the premiums you have; the function returns the one the view calls
for and raises if it is missing:

.. code-block:: python

    >>> premiums = dict(current_implied=0.052, historical=0.0431, average_implied=0.0395)
    >>> rates.recommended_equity_risk_premium("efficient", **premiums)
    0.052
    >>> rates.recommended_equity_risk_premium("mean_reverting", **premiums)
    0.0431

The book itself uses the average implied premium in most of its later
valuations; the examples of chapter 7 use the 4.31 % historical premium.


Country risk
============

Investing in emerging market stocks is riskier than investing in US
stocks; the question for the cost of equity is whether the extra risk can be
diversified away, because only undiversifiable risk earns a premium. It can,
if investors hold global portfolios *and* country returns move largely
independently. The book argues that investors still favour home markets
(markets are partly segmented) and that correlations across markets have
risen, so part of country risk is market risk and deserves a premium. The
total premium of a country's market is then

.. math::

    ERP_{country} = ERP_{mature} + CRP,

the mature-market premium plus a country risk premium (CRP)
(:func:`total_equity_risk_premium`).

Measuring the country risk premium
----------------------------------

**Default spread.** The simplest measure is the default spread of the
country's government bonds. The book gives two versions: the average spread
of governments with the same rating (more stable, better for long-term
work) and the market spread of the country's own dollar bond (current but
volatile). For Peru, rated Baa3, the first is 2.00 % (table 7.5); its own
10-year dollar bond yielded 5.2 % against the 3.5 % Treasury bond in
January 2011, a market spread of 1.70 % (see `Default spreads on bonds`_).
Added to the cost of equity of a Peruvian company with a beta of 1.2, the
2.00 % gives :math:`3.5\% + 1.2 \times 4.31\% + 2.00\%`:

.. code-block:: python

    >>> round(rates.country_risk_cost_of_equity(0.035, 1.2, 0.0431, 0.02), 4)
    0.1067

A default spread measures the risk of the country's bonds, not of its
stocks, which are riskier; this measure therefore understates the equity
premium.

**Relative standard deviation.** Scale the mature-market premium by the
standard deviation of the country's stock returns relative to US stocks.
Indonesian stocks with a 35 % standard deviation against 20 % for US stocks
give a total premium of :math:`4.31\% \times 35/20 = 7.54\%`, hence a
country premium of 3.23 % (:func:`relative_volatility` gives the ratio):

.. code-block:: python

    >>> crp = rates.country_risk_premium_relative_volatility(0.0431, 0.35, 0.20)
    >>> round(crp, 4), round(rates.total_equity_risk_premium(0.0431, crp), 4)
    (0.0323, 0.0754)

The measure breaks down for illiquid markets, whose prices move little
because they trade little: a very risky market can show a low standard
deviation. It also needs like-for-like standard deviations: the US figure
is measured on dollar returns, so measure the country's on dollar returns
too (the book's fix). With the Brazilian figures below (17.65 % over two years against
the long-run 20 % for US stocks) it would give Brazil a negative premium.

**Default spread times relative volatility.** Start from the default
spread and scale it by how much more volatile the country's stocks are than
its government bond:
:math:`CRP = \text{spread} \times \sigma_{equity} / \sigma_{bond}`. Brazil,
January 2011: a 2.00 % spread for its Baa3 rating, a 17.65 % annualised
standard deviation of the Bovespa and 7.32 % of Brazil's dollar bond over
the previous two years:

.. code-block:: python

    >>> round(rates.country_risk_premium_combined(0.02, 0.1765, 0.0732), 4)
    0.0482

The book considers this larger premium the most realistic for the near
term: it starts from the country's default spread (rating-based, as here,
or a market spread; :func:`country_risk_premium_combined` accepts either)
and corrects it for the higher risk of equities. It expects the premium to fall
over time towards the default spread (from 4.82 % to 2.00 % for Brazil) as
the gap between equity and bond volatility narrows and the country matures.

How exposed is a company?
-------------------------

:func:`country_risk_cost_of_equity` implements the book's three answers.
For Petrobras, Brazil's integrated oil company (beta 0.80, Treasury bond
rate 3.5 %, mature-market premium 4.31 %, Brazilian premium 4.82 %):

1. every company in the country is equally exposed,
   :math:`k_e = r_f + \beta \, ERP + CRP` (the default);
2. exposure is proportional to beta, :math:`k_e = r_f + \beta (ERP + CRP)`
   (``beta_scaled=True``);
3. exposure is measured separately by a factor lambda,
   :math:`k_e = r_f + \beta \, ERP + \lambda \, CRP` (``country_lambda``).

.. code-block:: python

    >>> args = (0.035, 0.80, 0.0431, 0.0482)
    >>> round(rates.country_risk_cost_of_equity(*args), 4)
    0.1177
    >>> round(rates.country_risk_cost_of_equity(*args, beta_scaled=True), 4)
    0.108
    >>> round(rates.country_risk_cost_of_equity(*args, country_lambda=0.5), 4)
    0.0936

The book prefers the third approach. Exposure to country risk depends on
where a company earns its money: Petrobras sells oil for dollars on world
markets and is less exposed than a local retailer with the same beta. One
measure of lambda is the company's share of local revenues relative to the
average company of the country (:func:`country_risk_lambda`). The book's
footnote does this for Petrobras: 20 % of its revenues come from Brazil,
against 80 % for the average Brazilian company, a lambda of 0.25. Its
worked example above simply assumes 0.5 for illustration; the
revenue-based rule is the one to apply:

.. code-block:: python

    >>> rates.country_risk_lambda(0.20, 0.80)
    0.25

For companies exposed to many countries, add up lambda times premium over
the countries (:func:`aggregate_country_risk_premium`) and pass the sum as
the country risk premium. For a hypothetical company with lambdas of 0.5 for
Brazil and 0.2 for India, and an invented Indian premium of 3.6 %:

.. code-block:: python

    >>> lambdas = pd.Series({"Brazil": 0.5, "India": 0.2})
    >>> premiums = pd.Series({"Brazil": 0.0482, "India": 0.036})
    >>> round(rates.aggregate_country_risk_premium(lambdas, premiums), 4)
    0.0313

Any of these dollar costs of equity converts to the local currency with the
inflation differential (:func:`convert_rate_currency`): with 6 % inflation
in Brazil and 2 % in the United States, approach 1's 11.77 % is 16.15 % in
reais (the Brazilian currency, the real).

Pitfalls
--------

* **Double counting.** Some analysts take the yield of the country's dollar
  bonds as the risk-free rate; it already contains the default spread.
  Adding a country premium on top, raising the beta and cutting the cash
  flows for country risk counts the same risk several times.
* **Illiquid markets look safe** under the relative volatility approach,
  and standard deviations must be measured in one currency.
* **Premiums are not forever.** Countries mature, and the premium of the
  combined approach should shrink towards the default spread.
* **A misprint in the Russian translation.** It prints the relative
  standard deviation upside down, :math:`\sigma_{US} / \sigma_{country}`;
  its own worked example, the English original and
  :func:`relative_volatility` use :math:`\sigma_{country} / \sigma_{US}`.


Default spreads on bonds
========================

The interest rate on a bond is the risk-free rate plus a default spread that
widens as the rating falls. To estimate the spread of a rating class, take
a sample of liquid bonds of that class without special features (a
convertible or callable bond's price reflects more than default risk),
compute their yields to maturity (better than the current yield, coupon
over price, :func:`current_yield`), average them, simply or weighted by
trading volume so that liquid bonds count more, and subtract the yield of a
Treasury security of the same maturity (:func:`average_default_spread`).
For three hypothetical BBB bonds traded in volumes of 300, 100 and 50:

.. code-block:: python

    >>> round(rates.average_default_spread([0.0505, 0.0515, 0.0512], 0.035, weights=[300, 100, 50]), 4)
    0.0158

The same function gives Peru's market spread from its single dollar bond:

.. code-block:: python

    >>> round(rates.average_default_spread([0.052], 0.035), 4)
    0.017

Table 7.6 lists the spreads of 10-year corporate bonds by S&P rating in
January 2011. The cost of debt belongs to chapter 8, so the lookup lives in
:mod:`investval.cost_of_capital`:
:func:`~investval.cost_of_capital.rating_default_spread` reads the table
(its default, ``table="bonds"``) and
:func:`~investval.cost_of_capital.pretax_cost_of_debt` adds the risk-free
rate. Corporate and government spreads come from different tables: a BB+
company paid 3.00 %, a Ba1 government 2.40 %.

.. code-block:: python

    >>> from investval import cost_of_capital as cc
    >>> cc.rating_default_spread(["AAA", "BBB", "BB+"])
    array([0.005, 0.016, 0.03 ])
    >>> round(cc.pretax_cost_of_debt(0.035, cc.rating_default_spread("BBB")), 4)
    0.051

Spreads change: they widen in recessions and narrow in expansions, and they
may rise or fall with maturity (in January 2011 they hardly varied with
maturity). For current work pass your own table with columns ``rating`` and
``default_spread`` (the numbers below are made up):

.. code-block:: python

    >>> import pandas as pd
    >>> current = pd.DataFrame({"rating": ["AAA", "BBB", "B"], "default_spread": [0.0063, 0.0159, 0.0425]})
    >>> cc.rating_default_spread("BBB", table=current)
    0.0159

Firms without a rating get a synthetic one from their interest coverage
ratio (:func:`investval.cost_of_capital.synthetic_rating`, chapter 8); its
tables carry the same January 2011 spreads.


References
==========

A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 7,
"Riskless rates and risk premiums".
