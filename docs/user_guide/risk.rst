.. _ug-risk:

====
Risk
====

A discount rate has to reflect the risk of the cash flows it discounts: the
cost of equity must include a premium for the risk of owning shares, the
cost of debt a premium for the risk that the borrower defaults. Chapter 4,
"Basics of risk", of A. Damodaran's *Investment Valuation* (3rd ed., Wiley,
2012) shows how to measure both, and :mod:`investval.risk` implements its
measures and models. The risk-free rate and the risk premiums are estimated
on :ref:`ug-rates` (ch. 7); :mod:`investval.cost_of_capital` (ch. 8) turns
them into discount rates.

Unless an example is marked as made up, simulated or hypothetical, its
numbers are the book's. Most come from its end-of-chapter review questions,
exercises whose answers the book does not print, so the results below are
computed, not quoted. Company figures such as Microsoft's share prices are
the book's historical data, mostly for 1989-1998, not current data.
investval's test suite cites the pages of the Russian translation
(*Investitsionnaya otsenka*, Alpina Publisher, 2025); the slips of that
translation which investval corrects are listed at the end of the page.

For equity, the chapter measures risk as the spread of actual returns
around the expected return, separates the part a diversified investor can
eliminate from the part he cannot (market risk), and measures market risk
with a model of risk and return. For debt, it measures default risk with
bond ratings and the financial ratios behind them.

Risk as a distribution of returns
=================================

To a financial analyst risk is the chance that the actual return differs
from the expected return, in either direction. A one-year Treasury bill
bought to yield 5 % returns exactly 5 %: it has no risk. A stock has a whole
distribution of possible returns, described by its expected return, its
variance (or standard deviation), its skewness (are large gains more likely
than large losses?) and its kurtosis (how fat are the tails?). For a normal
distribution the first two describe everything.

In practice the distribution is estimated from past returns.
:func:`investval.risk.holding_period_returns` turns prices and dividends into
returns, :math:`R_t = (P_t + D_t - P_{t-1}) / P_{t-1}`, and
:func:`investval.risk.return_moments` summarises them. The ten numbers below
are Microsoft's share prices in dollars at the end of each year from 1989 to
1998 (review question 1); the company paid no dividends, so they give nine
annual returns:

.. code-block:: python

   >>> import numpy as np
   >>> from investval import risk
   >>> prices = [1.20, 2.09, 4.64, 5.34, 5.05, 7.64, 10.97, 20.66, 32.31, 69.34]
   >>> returns = risk.holding_period_returns(prices)
   >>> res = risk.return_moments(returns)
   >>> round(res.expected_return, 4), round(res.standard_deviation, 4)
   (0.6223, 0.4249)
   >>> round(res.skewness, 4), round(res.excess_kurtosis, 4), res.n_observations
   (-0.0954, -0.7241, 9)

The result also holds the skewness (here slightly negative) and the excess
kurtosis (kurtosis minus 3, zero for a normal distribution; negative here,
so nine years show no fat tails). Dividends paid during each period go in
an array of the same length as the prices; the first entry is ignored,
because the first price only serves as the base:

.. code-block:: python

   >>> risk.holding_period_returns([50.0, 55.0, 52.0], dividends=[0.0, 1.0, 1.5]).round(4)
   array([ 0.12  , -0.0273])

An average return of 62 % a year with a standard deviation of 42 %. A list
of past returns is treated as a sample, so the variance is the sample
variance, which divides by *n* - 1 (Excel's ``VAR.S``). Passing
probabilities treats the numbers as the outcomes of a probability
distribution instead: the variance is then probability-weighted, and with
equal probabilities 1/*n* it divides by *n*, which gives a standard
deviation of 0.4006 for the same Microsoft returns. The second call below
describes three scenarios for next year, made up for the illustration: a
loss of 10 % with probability 0.25, a gain of 5 % with probability 0.5 and
a gain of 30 % with probability 0.25.

.. code-block:: python

   >>> res = risk.return_moments(returns, probabilities=np.full(9, 1 / 9))
   >>> round(res.standard_deviation, 4)
   0.4006
   >>> scenarios = risk.return_moments(
   ...     [-0.10, 0.05, 0.30], probabilities=[0.25, 0.50, 0.25]
   ... )
   >>> round(scenarios.expected_return, 4), round(scenarios.variance, 6)
   (0.075, 0.020625)

The book's warning: past variance measures future risk only if the asset
has not changed. A firm that has grown, changed its business mix or its
leverage has a different distribution of returns.

Diversification
===============

Some risks hit one firm or a few: a project fails, a competitor wins a
contract, a sector loses a subsidy. Others hit nearly every investment:
interest rates, inflation, the economy. In a portfolio of many assets the
first kind averages out and the second does not. The variance of a
portfolio of two assets A and B, with weight :math:`w_A` in A, shows how:

.. math::

   \sigma_p^2 = w_A^2 \sigma_A^2 + (1 - w_A)^2 \sigma_B^2
   + 2 w_A (1 - w_A) \rho_{AB} \sigma_A \sigma_B ,

where the :math:`\sigma` are standard deviations and :math:`\rho_{AB}` is
the correlation of the two assets' returns. The lower the correlation, the
lower the portfolio's risk. Review question 5 puts 60 % in Coca-Cola
(expected return 25 %, standard deviation 36 %) and 40 % in Texas Utilities
(12 %, 22 %), with a correlation of 0.28:

.. code-block:: python

   >>> risk.portfolio_expected_return(weights=[0.6, 0.4], expected_returns=[0.25, 0.12])
   0.198
   >>> variance = risk.two_asset_portfolio_variance(
   ...     weight=0.6,
   ...     standard_deviation_a=0.36,
   ...     standard_deviation_b=0.22,
   ...     correlation=0.28,
   ... )
   >>> round(variance**0.5, 4)
   0.255

The portfolio's standard deviation, 25.5 %, is below the weighted average of
the two standard deviations, 0.6 × 36 % + 0.4 × 22 % = 30.4 %. The
difference is the gain from diversification, and only a correlation of one
removes it.

The functions are vectorised, so the effect of the correlation takes one
call. Review question 6 uses a different pair: half in Times Mirror
(standard deviation 25 %) and half in Unilever (40 %), with the correlation
going from -1 to +1:

.. code-block:: python

   >>> rho = np.linspace(-1.0, 1.0, 5)
   >>> variance = risk.two_asset_portfolio_variance(
   ...     weight=0.5,
   ...     standard_deviation_a=0.25,
   ...     standard_deviation_b=0.40,
   ...     correlation=rho,
   ... )
   >>> variance.round(4)
   array([0.0056, 0.0306, 0.0556, 0.0806, 0.1056])
   >>> np.sqrt(variance).round(3)
   array([0.075, 0.175, 0.236, 0.284, 0.325])

At a correlation of +1 the standard deviation, 32.5 %, is the weighted
average of 25 % and 40 %; every lower correlation reduces it, down to 7.5 %
at -1.

For more than two assets, :func:`investval.risk.covariance_matrix` builds
the covariance matrix :math:`\Sigma` from standard deviations and
correlations (:math:`\sigma_{ij} = \rho_{ij} \sigma_i \sigma_j`) and
:func:`investval.risk.portfolio_variance` computes
:math:`w^\top \Sigma w`. Review question 7 holds Sony, Tesoro Petroleum and
Storage Technology in equal parts:

.. code-block:: python

   >>> import pandas as pd
   >>> names = ["Sony", "Tesoro", "StorageTek"]
   >>> sd = pd.Series([0.23, 0.27, 0.50], index=names)
   >>> corr = pd.DataFrame(
   ...     [[1.0, -0.15, 0.20], [-0.15, 1.0, -0.25], [0.20, -0.25, 1.0]],
   ...     index=names,
   ...     columns=names,
   ... )
   >>> cov = risk.covariance_matrix(standard_deviations=sd, correlation=corr)
   >>> round(risk.portfolio_variance(pd.Series(1 / 3, index=names), cov) ** 0.5, 4)
   0.1931

Pandas labels are matched, so weights may be listed in any order. The
weights below put 50 % in Sony, 30 % in Tesoro and 20 % in Storage
Technology, listed in a different order from the covariance matrix; the
result is the same as with a plain array in the matrix's order, while the
same numbers taken in the wrong order would give 18.3 %:

.. code-block:: python

   >>> tilted = pd.Series({"StorageTek": 0.2, "Sony": 0.5, "Tesoro": 0.3})
   >>> round(risk.portfolio_variance(tilted, cov) ** 0.5, 4)
   0.166
   >>> round(risk.portfolio_variance([0.5, 0.3, 0.2], cov.to_numpy()) ** 0.5, 4)
   0.166

With equal weights 1/*n*, each of the *n* variances enters the portfolio
variance with weight :math:`1/n^2`, and so does each of the
:math:`n(n - 1)` covariances. Summed up,

.. math::

   \sigma_p^2 = \frac{\bar\sigma^2}{n} + \left(1 - \frac{1}{n}\right)
   \overline{\mathrm{cov}},

where :math:`\bar\sigma^2` is the average variance and
:math:`\overline{\mathrm{cov}}` the average covariance. As *n* grows the
first term vanishes and the portfolio variance falls toward the average
covariance, the risk that diversification cannot remove
(:func:`investval.risk.equally_weighted_portfolio_variance`). Review
question 8 gives an average variance of 50 and an average covariance of 10
without units; read as squared percentage points they are 0.0050 and 0.0010
in the decimal units investval uses (the formula is linear, so any
consistent unit works). For portfolios of 5, 10, 20, 50 and 100 assets:

.. code-block:: python

   >>> risk.equally_weighted_portfolio_variance(
   ...     n_assets=[5, 10, 20, 50, 100],
   ...     average_variance=0.0050,
   ...     average_covariance=0.0010,
   ... ).round(5)
   array([0.0018 , 0.0014 , 0.0012 , 0.00108, 0.00104])

A single stock has the average variance, 0.0050; diversification can remove
at most 0.0040 of it, down to the average covariance 0.0010. Five stocks
already remove 80 % of that (variance 0.0018), twenty stocks 95 % (0.0012);
going from 50 to 100 stocks adds little. The book gives this falling marginal
benefit, set against the costs of holding more assets, as one reason why
investors hold fairly few stocks.

Market risk and beta
====================

The models of risk and return assume that the investor who sets prices is
well diversified, so the only risk that counts is the risk an investment
adds to a diversified portfolio. In the capital asset pricing model (CAPM)
every investor holds the market portfolio of all traded assets, combined
with the riskless asset according to his taste for risk, and the risk an
asset adds is its covariance with the market, :math:`\sigma_{im}`. Divided
by the market's variance it becomes the beta, which is one for the market
and zero for a riskless asset. The expected return rises linearly with
beta:

.. math::

   \beta_i = \frac{\sigma_{im}}{\sigma_m^2}, \qquad
   E(R_i) = R_f + \beta_i [E(R_m) - R_f],

where :math:`R_f` is the riskless rate and :math:`E(R_m) - R_f` the equity
risk premium. :func:`investval.risk.beta_from_covariance` computes the
ratio and :func:`investval.cost_of_capital.capm_cost_of_equity` the expected
return. :class:`investval.risk.FactorRegression` (below) estimates betas
from return data by regression, for one factor or several; chapter 8 of the
book covers the practical choices for a market beta, such as the market
index, the return interval and the length of the estimation period.

A diversified investor bears only the market part of an asset's variance.
In the CAPM that part is :math:`\beta_i^2 \sigma_m^2` and the rest is
firm-specific. The correlation with the market is
:math:`\rho_{im} = \beta_i \sigma_m / \sigma_i`, and the share of the
variance that is market risk is :math:`\rho_{im}^2`. Review question 12
gives United Airlines a beta of 1.5 and a standard deviation of 66 %,
against 22 % for the market, so :math:`\rho = 1.5 \times 22 / 66 = 0.5` and
only :math:`0.5^2 = 25\,\%` of its variance is market risk
(:func:`investval.risk.risk_decomposition`):

.. code-block:: python

   >>> res = risk.risk_decomposition(
   ...     beta=1.5, standard_deviation=0.66, market_standard_deviation=0.22
   ... )
   >>> round(res.correlation, 4), round(res.market_risk_share, 4)
   (0.5, 0.25)

The portfolios of CAPM investors need no special function: a mix of the
market and the riskless asset is a two-asset portfolio in which one asset
has no risk, so its standard deviation is the market weight times the
market's. Review question 9 moves $200,000 of $1 million from an index fund
(expected return 12 %, standard deviation 25 %) into Treasury bills at 5 %:

.. code-block:: python

   >>> mix = risk.portfolio_expected_return(
   ...     weights=[0.8, 0.2], expected_returns=[0.12, 0.05]
   ... )
   >>> round(mix, 4)
   0.106
   >>> variance = risk.two_asset_portfolio_variance(
   ...     weight=0.8,
   ...     standard_deviation_a=0.25,
   ...     standard_deviation_b=0.0,
   ...     correlation=0.0,
   ... )
   >>> round(variance**0.5, 4)
   0.2

Arbitrage pricing and multi-factor models
=========================================

The arbitrage pricing model (APM) keeps the idea that only market risk is
rewarded but allows several sources of it, each measured by its own factor
beta. Its argument is arbitrage: two portfolios with the same risk must
offer the same expected return. In the book's example, with one factor,
portfolio A has a beta of 2.0 and an expected return of 20 %, portfolio B a
beta of 1.0 and 12 %, and portfolio C a beta of 1.5 and 14 %. Half in A and
half in B has C's beta and earns 16 %:

.. code-block:: python

   >>> risk.portfolio_beta(weights=[0.5, 0.5], betas=[2.0, 1.0])
   1.5
   >>> risk.portfolio_expected_return(weights=[0.5, 0.5], expected_returns=[0.20, 0.12])
   0.16

Selling C short and buying the A/B mix with the proceeds needs no money of
one's own, carries no net exposure to the factor and earns
16 % - 14 % = 2 %: an arbitrage. Investors keep selling C until its price
has fallen enough for its expected return to reach 16 %. When no such trade
is left, expected returns lie on a straight line in the betas; with *K*
factors,

.. math::

   E(R) = R_f + \sum_{j=1}^{K} \beta_j [E(R_j) - R_f],

where :math:`E(R_j) - R_f` is the risk premium of factor *j*, the expected
excess return of a portfolio with a beta of one on that factor and zero on
the others. This is :func:`investval.risk.factor_model_expected_return`; the
CAPM is the special case of one factor, the market. Review question 13
gives Bethlehem Steel five factor betas and premiums and a riskless rate of
5 %:

.. code-block:: python

   >>> betas = [1.2, 0.6, 1.5, 2.2, 0.5]
   >>> premiums = [0.025, 0.015, 0.010, 0.008, 0.012]
   >>> expected = risk.factor_model_expected_return(
   ...     riskfree_rate=0.05, factor_betas=betas, factor_premiums=premiums
   ... )
   >>> round(expected, 4)
   0.1276

A DataFrame of betas (firms in rows, factors in columns) gives one expected
return per firm, with the premiums matched on the factor names.

The APM finds its factors with factor analysis, a statistical method that
extracts a few common components from the past returns of many assets: it
tells how many factors there are and each asset's beta on them, but not
what the factors are. Multi-factor models replace them with named
macroeconomic variables. Chen, Roll and Ross (1986) used industrial
production, changes in the default premium (the extra yield of risky over
safe bonds), shifts in the term structure (the gap between long-term and
short-term interest rates), unanticipated inflation and changes in the real
rate of return. The cost is that the relevant factors, and their premiums,
change over time.

Factor betas are estimated by regressing an asset's returns on the factors'
returns over time. :class:`investval.risk.FactorRegression` does it with
ordinary least squares and reports the standard errors of the estimates.
The data below are simulated: 250 months of returns on two factors and an
asset whose true betas are 1.2 and 0.4, with a true intercept of 0.002 (0.2 %
a month) and noise:

.. code-block:: python

   >>> rng = np.random.default_rng(0)
   >>> factors = pd.DataFrame(
   ...     rng.normal(0.01, 0.04, size=(250, 2)), columns=["market", "size"]
   ... )
   >>> noise = rng.normal(0.0, 0.005, 250)
   >>> asset = 0.002 + factors @ np.array([1.2, 0.4]) + noise
   >>> est = risk.FactorRegression().fit(factors, asset)
   >>> est.coef_.round(2), est.coef_standard_error_.round(3)
   (array([1.21, 0.4 ]), array([0.008, 0.007]))

Both estimates lie within one standard error of the true betas; the
estimated intercept is in ``est.intercept_``. The expected return then
needs a riskless rate (3 % here) and a premium for each factor (5 % for the
market and 3 % for size; both illustrative). A Series of premiums is
matched to the factors by name, so its order does not matter; a plain list
is taken in the order of the columns used in ``fit``:

.. code-block:: python

   >>> factor_premiums = pd.Series({"size": 0.03, "market": 0.05})
   >>> expected = est.expected_return(riskfree_rate=0.03, factor_premiums=factor_premiums)
   >>> round(expected, 3)
   0.102

That is :math:`0.03 + 1.206 \times 0.05 + 0.402 \times 0.03 \approx 0.102`
with the unrounded betas. The intercept
of the regression, the asset's past return beyond what its betas explain,
is left out: an expected return comes from the betas and the premiums only.

Proxy and composite models
==========================

Proxy models drop the economic theory and look for firm characteristics
that explained past returns. Fama and French ("The cross-section of
expected stock returns", *Journal of Finance* 47(2), 1992, pp. 427-465)
found that, among US stocks from 1963 to 1990, small firms and firms with a
high book-to-market ratio (book value of equity over market value of
equity) earned higher returns than their betas predicted. Their monthly
cross-sectional regression is, with all coefficients as decimals per month
and the market value *MV* in millions of dollars,

.. math::

   E(R) = 0.0177 - 0.0011 \ln(MV) + 0.0035 \ln(BV / MV),

that is 1.77 %, -0.11 % and 0.35 % per month.
:func:`investval.risk.fama_french_expected_return` evaluates it. The
coefficients are keyword arguments, so a re-estimated regression can be
plugged in, and ``annualize=True`` compounds the monthly return over twelve
months, :math:`(1 + R)^{12} - 1`. Review question 15 gives Lucent
Technologies a market value of $180 billion and a book value of
$73.5 billion:

.. code-block:: python

   >>> monthly = risk.fama_french_expected_return(
   ...     market_value=180_000.0, book_to_market=73.5 / 180
   ... )
   >>> round(monthly, 5)
   0.00125
   >>> annual = risk.fama_french_expected_return(
   ...     market_value=180_000.0, book_to_market=73.5 / 180, annualize=True
   ... )
   >>> round(annual, 4)
   0.0152

That is 0.125 % a month, or 1.5 % a year. Part (b) of the same question
gives Lucent a beta of 1.55, a riskless rate of 6 % and a market risk
premium of 5.5 %, for which the CAPM expects 6 % + 1.55 × 5.5 % = 14.5 % a
year. The proxy model's figure is not merely lower: it is below the
riskless rate, a return no investor would accept for holding a risky stock.
The regression extrapolates the low returns that very large firms with low
book-to-market ratios earned in 1963-1990; whether those low returns
reflected low risk or overpricing is something the regression cannot tell,
which is one of the book's warnings about proxy models (below).

Composite models add proxy-model variables to the CAPM. Analysts who value
small companies add a small-cap premium, estimated from the historical
excess returns of the smallest listed firms (usually the bottom decile), to
the CAPM expected return; this is
:func:`investval.risk.composite_cost_of_equity`. The inputs below, a
riskless rate of 3 %, a beta of 1.2, an equity risk premium of 5 % and a
small-cap premium of 2 %, are illustrative; the book gives no figures here:

.. code-block:: python

   >>> cost = risk.composite_cost_of_equity(
   ...     riskfree_rate=0.03,
   ...     beta=1.2,
   ...     equity_risk_premium=0.05,
   ...     small_cap_premium=0.02,
   ... )
   >>> round(cost, 4)
   0.11

The three-factor version adds a size beta and a book-to-market beta to the
market beta:

.. math::

   E(R) = R_f + \beta_m \, ERP + \beta_{size} \, \lambda_{size}
   + \beta_{value} \, \lambda_{value},

where ERP is the equity risk premium and :math:`\lambda_{size}` and
:math:`\lambda_{value}` are the premiums for small size and for a high
book-to-market ratio. The betas come from regressing the stock's returns
over time on the market's excess return and on the returns of two factor
portfolios: small minus large firms (size) and high minus low
book-to-market firms (value), with :class:`~investval.risk.FactorRegression`
and three factors. Each premium is the long-run average return of its
factor portfolio; the book gives no values, so estimate them from such
return series (Fama and French publish them). Do not plug in the monthly
coefficients of the 1992 regression above: they belong to a different,
cross-sectional model. The expected return is then
:func:`investval.risk.factor_model_expected_return` with three betas and
three premiums.

The book names three dangers of proxy models: data mining (with enough
data, some variable always correlates with past returns), standard errors
so large that the size and value betas add as much noise as precision, and
the risk of mistaking mispricing for risk (if every anomaly becomes a risk
factor, markets are efficient by definition).

Fat tails
=========

The models above describe returns by their mean and variance. Critics
argue that real returns have fatter tails than a normal distribution, are
skewed and jump. The book's example: with a mean of 10 % and a standard
deviation of 15 %, a normal distribution expects a return above 40 % (two
standard deviations above the mean) once in 44 years, above 55 % (three)
once in 740 years and above 85 % (five) once in 3.5 million years. The
book, following Mandelbrot, states that actual stock returns exceed such
levels far more often, without giving data. The expected waiting time is
one over the probability:

.. code-block:: python

   >>> years = 1 / risk.exceedance_probability_normal(
   ...     [0.40, 0.55], mean=0.10, standard_deviation=0.15
   ... )
   >>> years.round(1)
   array([ 44. , 740.8])

In a power-law tail the probability of exceeding a level *x* falls as a
power of the level, :math:`P(R > x) \propto x^{-k}` with a positive
exponent *k* (the ``exponent`` argument), so doubling *x* divides the
probability by :math:`2^k`. The book illustrates this with an exponent of
2 and a return above 25 % once in 6 years, chosen to match the normal
distribution at 25 % (once in 6.3 years); these are illustrative values,
not estimates for any market. A return above 50 % then comes once in 24
years and above 100 % once in 96 years. The book's normal example uses
other levels (two, three and five standard deviations); evaluated at 25 %,
50 % and 100 %, the same normal distribution also gives 25 % about once in
6 years, but 50 % only once in 261 years and 100 % once in a billion years:

.. code-block:: python

   >>> p = risk.exceedance_probability_power_law(
   ...     [0.25, 0.50, 1.00],
   ...     exponent=2.0,
   ...     reference_threshold=0.25,
   ...     reference_probability=1 / 6,
   ... )
   >>> (1 / p).round(6)
   array([ 6., 24., 96.])
   >>> years = 1 / risk.exceedance_probability_normal(
   ...     [0.25, 0.50, 1.00], mean=0.10, standard_deviation=0.15
   ... )
   >>> [f"{y:.3g}" for y in years]
   ['6.3', '261', '1.01e+09']

Choosing a model
================

Table 4.1 of the book compares the models (ERP is the equity risk premium,
:math:`E(R_m) - R_f`; *K* is the number of factors; :math:`X_1, X_2` are
firm characteristics, such as :math:`\ln MV` and :math:`\ln(BV/MV)` in the
Fama-French regression):

.. list-table::
   :header-rows: 1
   :widths: 18 32 25 25

   * - Model
     - Expected return
     - Advantages
     - Disadvantages
   * - CAPM
     - :math:`R_f + \beta \times ERP`
     - Simple to compute
     - Explains differences between stocks poorly
   * - APM (*K* factors)
     - :math:`R_f + \sum_{j=1}^{K} \beta_j [E(R_j) - R_f]`
     - Finer split of market risk
     - Statistical, unnamed factors
   * - Multi-factor model (*K* factors)
     - :math:`R_f + \sum_{j=1}^{K} \beta_j [E(R_j) - R_f]`
     - More intuitive than the APM
     - Factors unstable over time
   * - Alternative distributions
     - Depends on the model
     - More realistic
     - Parameters very hard to estimate
   * - Proxy models
     - :math:`a + b X_1 + c X_2`
     - Explain past returns well
     - Variables may not be risk measures and reflect data mining

The book's rule: move from the CAPM to a richer model only with evidence
that it *forecasts* expected returns better, not that it explains past
returns better. The book's own judgement is that the CAPM survives because
richer models have not improved estimates of expected returns much, so in
most valuations better inputs to the CAPM pay off more than a more complex
model; it names commodity businesses, private firms and illiquid stocks as
the exceptions where fuller models are justified, without saying which
model suits which case. For private firms, note that every beta on this
page is estimated from the traded returns of the asset itself.

Default risk
============

A bond's risk is asymmetric. The best outcome is that the promised coupons
and principal are paid: the bondholder gains nothing if the firm does
better than expected, but loses much if firm-specific trouble leads to a
default. The book therefore measures this risk on its own terms, as the
chance that promised payments are not made, rather than with the variance
of returns used for equity. Default risk depends on the cash flows a firm
generates relative to its financial obligations (interest and principal)
and on how stable those cash flows are.

Rating agencies summarise default risk in a letter rating, from AAA (S&P)
or Aaa (Moody's) down to D (S&P) for firms in default; BBB (S&P) or Baa
(Moody's) and above is investment grade
(:func:`investval.risk.is_investment_grade`).
The ratings rest mainly on financial ratios. Table 4.2 of the book lists
the ratios S&P uses; :func:`investval.risk.credit_ratios` computes them from
the financial statements:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Ratio (field name)
     - Definition
   * - ``ebitda_to_revenue``
     - EBITDA / revenue, with EBITDA = EBIT + depreciation and amortisation
   * - ``pretax_return_on_capital``
     - EBIT / (book debt + book equity - cash)
   * - ``ebit_interest_coverage``
     - EBIT / interest expense
   * - ``ebitda_interest_coverage``
     - EBITDA / interest expense
   * - ``funds_from_operations_to_debt``
     - funds from operations / debt, where funds from operations = net
       income + depreciation, the cash the business generates before it
       invests
   * - ``free_operating_cash_flow_to_debt``
     - (funds from operations - capital expenditures - increase in working
       capital) / debt
   * - ``discretionary_cash_flow_to_debt``
     - (free operating cash flow - dividends) / debt
   * - ``debt_to_ebitda``
     - book debt / EBITDA
   * - ``book_debt_to_capital``
     - book debt / (book debt + book equity)

:func:`investval.risk.sp_ratio_medians` gives the medians of these ratios by
rating for S&P-rated industrial firms in 2007-2009 (table 4.3): coverage
ratios and debt / EBITDA in times, all other ratios as decimals, like the
firm's ratios. Medians move with the economy; compare with a current table
for live work. :func:`investval.risk.credit_ratios` returns a result object
whose fields are the ratios; ``to_series()`` turns them into a Series (of
object dtype, hence ``astype(float)``) indexed like the table. The firm in
the second call is hypothetical:

.. code-block:: python

   >>> table = risk.sp_ratio_medians()
   >>> table.loc[["ebit_interest_coverage", "debt_to_ebitda"], ["AAA", "BBB", "CCC"]]
   rating                   AAA  BBB   CCC
   ratio
   ebit_interest_coverage  26.2  5.8   0.4
   debt_to_ebitda           0.4  2.2   8.6
   >>> ratios = risk.credit_ratios(
   ...     revenue=1000.0,
   ...     ebit=150.0,
   ...     depreciation=50.0,
   ...     interest_expense=20.0,
   ...     net_income=80.0,
   ...     capex=70.0,
   ...     change_in_working_capital=10.0,
   ...     dividends=30.0,
   ...     book_debt=400.0,
   ...     book_equity=600.0,
   ...     cash=100.0,
   ... )
   >>> comparison = table.assign(firm=ratios.to_series().astype(float))
   >>> comparison.loc["ebit_interest_coverage", ["A", "BBB", "firm"]].tolist()
   [11.2, 5.8, 7.5]
   >>> comparison.loc["debt_to_ebitda", ["A", "BBB", "firm"]].tolist()
   [1.5, 2.2, 2.0]

The firm's interest coverage of 7.5 lies between the medians of A firms
(11.2) and BBB firms (5.8), and so does its debt of 2.0 times EBITDA (1.5
and 2.2): on these two ratios it looks like a typical firm between A and
BBB. The ratios of firms with the same rating spread widely around the
medians, and neighbouring classes overlap (two rows, EBITDA / revenue and
return on capital, are not even ordered by rating); agencies also add
judgement about the future. A firm's ratios therefore point to a range of
ratings, not to one.

Chapter 8 takes a deliberate shortcut for firms that have no rating: it
assigns a *synthetic rating* from the interest coverage ratio alone
(:func:`investval.cost_of_capital.synthetic_rating`) in order to estimate
the firm's cost of debt as the riskless rate plus the default spread of
that rating. One ratio is easy to compute and to update for any firm and
any level of debt, and coverage is the ratio most directly tied to the
ability to pay interest; the price is precision. Its thresholds come from a
different table (ch. 8, January 2011) than these medians and rate the
example firm higher than the A-BBB range above:

.. code-block:: python

   >>> from investval.cost_of_capital import synthetic_rating
   >>> synthetic_rating(7.5, table="small"), synthetic_rating(7.5, table="large")
   ('A+', 'AA')

Default spreads depend on the rating and the maturity and change over time;
chapter 7 estimates them (:ref:`ug-rates`).

Corrections to the Russian translation
======================================

The Russian translation of the book has four slips that investval
corrects:

1. Table 4.2 defines free operating cash flow / debt as funds from
   operations / debt, a repeat of the row above. investval uses S&P's
   definition: funds from operations minus capital expenditures minus the
   increase in working capital.
2. The same table translates S&P's *discretionary* cash flow as
   "discounted cash flow". Discretionary cash flow is free operating cash
   flow after dividends; the medians of table 4.3 obey this order
   (discretionary ≤ free operating cash flow ≤ funds from operations, for
   every rating).
3. Review question 15 states that the market and book values of Lucent
   ($180 billion and $73.5 billion) are in hundreds of millions of
   dollars, which would mean entering 1,800 and 735; the Fama-French
   regression, and the text of the chapter, measure them in millions
   (180,000 and 73,500), as in the example above.
4. The power law is printed as :math:`Y = \alpha^k`, without the variable.
   The English original reads :math:`Y = \alpha X^k`; for a tail
   probability the exponent is negative, :math:`P(R > x) = \alpha x^{-k}`,
   and investval's ``exponent`` is the positive *k*.

References
==========

- A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 4,
  "Basics of risk"; Russian translation *Investitsionnaya otsenka* (Alpina
  Publisher, 2025), pp. 101-140.
- E. F. Fama and K. R. French, "The cross-section of expected stock
  returns", *Journal of Finance* 47(2), 1992, pp. 427-465.
- N.-F. Chen, R. Roll and S. A. Ross, "Economic forces and the stock
  market", *Journal of Business* 59(3), 1986, pp. 383-403.
