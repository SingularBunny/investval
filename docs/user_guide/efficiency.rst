.. _ug-efficiency:

=================
Market efficiency
=================

:mod:`investval.efficiency` implements the tests of market efficiency in
chapter 6 of A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
"Market efficiency: definition, tests and evidence". The examples marked
as the book's (illustrations 6.1 and 6.2, end-of-chapter problem 14, the
runs example) use its numbers; the others are made up or simulated.
investval's own tests cite the page numbers of the book's Russian
translation (*Investitsionnaya otsenka*, Alpina Publisher, 2025).

Why a valuation analyst cares: if markets are efficient, the market price
is the best available estimate of value and a valuation can only explain
it; if they are not, a valuation can find mispriced stocks, but it pays off
only if the market corrects its mistake within the investor's horizon.

An **efficient market** is one where the price is an *unbiased* estimate of
the true value. Prices can be above or below value at any moment, as long
as the errors are random: a stock with a low price-earnings ratio (PE) is as
likely to be overvalued as undervalued, and no group of investors can find
mispriced stocks consistently. Fama ("Efficient capital markets: a review
of theory and empirical work", *Journal of Finance*, 1970) distinguishes
three forms by the information the price reflects: past prices (weak form),
all public information (semi-strong form), and all public and private
information (strong form). The form decides which test applies: serial
correlation, runs tests, filter rules and relative strength use only past
prices and test the weak form; event studies, portfolio studies on public
data (PE ratios, size) and calendar effects test the semi-strong form; the
returns of insiders and of professional managers bear on the strong
form.

The tests of the chapter ask different questions:

* **event studies** and **portfolio studies** measure *excess* (or
  *abnormal*) returns, the actual return minus the return expected from a
  model of risk and return. They test the market and the model jointly: a
  strategy that earns excess returns has found either an inefficiency or a
  risk the model misses;
* **serial correlation** and **runs tests** ask whether past returns
  predict future returns, assuming expected returns are constant;
* **filter rules** compare a trading rule with buying and holding;
* **calendar tests** compare average returns across months or weekdays,
  and **persistence tests** ask whether the best fund managers stay the
  best.

Abnormal returns
================

:func:`investval.efficiency.abnormal_return` computes

.. math::

   AR_{jt} = R_{jt} - [\alpha + r_f + \beta \, (R_{mt} - r_f)],

the return :math:`R_{jt}` of security *j* in period *t* minus the return
expected given the market index return :math:`R_{mt}`. The arguments set the
model:

* the defaults (:math:`\alpha = 0`, :math:`\beta = 1`) give market-adjusted
  returns :math:`R_{jt} - R_{mt}`; at :math:`\beta = 1` the risk-free rate
  :math:`r_f` cancels;
* a beta alone gives :math:`R_{jt} - \beta R_{mt}`, the form of the book's
  illustration 6.1;
* the intercept and slope of a regression of the stock's past returns on
  the market's, passed as ``alpha=`` and ``beta=``, give the *market
  model*;
* a beta and a risk-free rate (``riskfree_rate=``, default 0) give the
  excess return over the capital asset pricing model (CAPM),
  :math:`R_{jt} - [r_f + \beta (R_{mt} - r_f)]`.
  Averaged over time for a fund, this is Jensen's alpha (M. C. Jensen, "The
  performance of mutual funds in the period 1945-1964", *Journal of
  Finance*, 1968).

The first argument is the return of the stock (or fund), the second the
return of the market. A stock with a beta of 1.2 that returns 1.5 % on a day
the market returns 1 % (made-up numbers) has an abnormal return of 0.3 %:

.. code-block:: python

   >>> from investval.efficiency import abnormal_return
   >>> round(abnormal_return(returns=0.015, market_return=0.01, beta=1.2), 6)
   0.003

End-of-chapter problem 14 compares two funds over 1988-1992. The value fund
earned 16 % a year (11 % price appreciation plus a 5 % dividend yield) with
a beta of 0.8, the growth fund also 16 % (15 % plus 1 %) with a beta of 1.2,
and the market index 16 % (13 % plus 3 %), when the riskless rate averaged
6 %. Adjusted for risk, the value fund beat the market by 2 % a year and the
growth fund lagged it by 2 %:

.. code-block:: python

   >>> round(
   ...     abnormal_return(returns=0.16, market_return=0.16, beta=0.8, riskfree_rate=0.06),
   ...     4,
   ... )
   0.02
   >>> round(
   ...     abnormal_return(returns=0.16, market_return=0.16, beta=1.2, riskfree_rate=0.06),
   ...     4,
   ... )
   -0.02

Event studies
=============

An event study measures how prices react to an information event: an
earnings report, an acquisition, a dividend change, the listing of options
on a stock. On an efficient market the reaction is immediate and unbiased.
A drift after the announcement (a market that learns slowly) or a reversal
(an overreaction) could be exploited. The book lists five steps:

1. identify the event and its **announcement date**, day 0 (markets react
   to the announcement, not to the event);
2. collect the returns of each firm in a window from day :math:`-n` to day
   :math:`+n`, counted in trading days (or weeks);
3. compute the abnormal return :math:`AR_{jt}` of each event *j* on each
   event day *t*, with a model of expected returns estimated outside the
   event window;
4. average across the *N* events: the average abnormal return
   :math:`\overline{AR}_t`, and its standard error, the cross-sectional
   standard deviation of the :math:`AR_{jt}` divided by :math:`\sqrt{N}`;
5. divide the average by its standard error: the t-statistic has
   :math:`N - 1` degrees of freedom, and a significant value means the
   event affects returns, its sign telling in which direction.

The **cumulative abnormal return** :math:`CAR_j(\tau)` of an event is the
sum of its abnormal returns from the first day of the window to day
:math:`\tau`; its average over the events, tested the same way, shows
whether the reaction builds up over several days.

:class:`investval.efficiency.EventStudy` does steps 3 to 5; steps 1 and 2,
choosing the events, the dates and the windows and collecting the returns,
are yours. In the *event-time* layout, ``X`` is a DataFrame with one row per
event day (an integer index, 0 = announcement day) and one column per
event, and ``y`` holds the market returns, as a Series indexed by event day
or, when every event has its own dates, as a DataFrame shaped like ``X``.
``event_window`` is a pair ``(first, last)`` of event days, both ends
included, by default ``(-10, 10)``; ``estimation_window`` is such a pair
(default ``(-250, -11)``) or several pairs whose days are pooled, as in
illustration 6.1 below. :meth:`~investval.efficiency.EventStudy.fit`
returns the fitted estimator. The ``model`` is one of:

* ``"market"`` (default): the market model :math:`\alpha_j + \beta_j R_{mt}`,
  fitted by least squares on the estimation window;
* ``"capm"``: :math:`r_f + \beta_j (R_{mt} - r_f)`, with the risk-free rate
  per period (a daily rate for daily returns) given as ``riskfree_rate``
  and :math:`\beta_j` the least-squares slope of the firm's excess returns
  on the market's over the estimation window. With ``riskfree_rate=0`` it
  gives :math:`R - \beta R_m`, the form of illustration 6.1;
* ``"market_adjusted"``: the market return itself;
* ``"mean_adjusted"``: the firm's own average return over the estimation
  window, a constant; ``fit`` then needs no market returns (omit ``y``).

In the example three events (columns A, B, C) are observed from five days
before to one day after the announcement. Their returns follow a market
model exactly on the estimation days -5 to -2, so the model fits perfectly,
and they earn abnormal returns of 1 %, 2 % and 3 % on day 0. On days -1 and
+1 the abnormal returns are zero and their t-statistics are meaningless
(rounding noise or ``nan``).

.. code-block:: python

   >>> import numpy as np
   >>> import pandas as pd
   >>> from investval.efficiency import EventStudy, critical_t_value
   >>> days = pd.Index(range(-5, 2), name="event_day")
   >>> market = pd.Series([0.01, -0.02, 0.015, 0.005, 0.0, 0.01, -0.01], days)
   >>> returns = pd.DataFrame(
   ...     np.outer(market, [1.0, 1.5, 0.5]), index=days, columns=["A", "B", "C"]
   ... )
   >>> returns.loc[0] += [0.01, 0.02, 0.03]
   >>> study = EventStudy(event_window=(-1, 1), estimation_window=(-5, -2))
   >>> study = study.fit(returns, market)
   >>> columns = ["average_abnormal_return", "t_statistic", "p_value"]
   >>> study.statistics_.loc[0, columns].round(4)
   average_abnormal_return    0.0200
   t_statistic                3.4641
   p_value                    0.0742
   Name: 0, dtype: float64
   >>> round(critical_t_value(0.05, df=2), 2)
   4.3

With three events the t-statistic has two degrees of freedom: 3.46 is above
the large-sample value 1.96 but below the 5 % two-tailed critical value of
4.30, and the p-value of 0.074 says the same. ``study.statistics_`` has one
row per event day with ``n_events``, ``average_abnormal_return``,
``standard_error``, ``t_statistic`` and ``p_value``, and the same test for
the cumulative abnormal returns: ``cumulative_abnormal_return`` (the
average of the events' CARs), ``car_standard_error`` (their standard
deviation across events divided by :math:`\sqrt{N}`), ``car_t_statistic``
and ``car_p_value``. The p-values are two-sided, from Student's t with
:math:`N - 1` degrees of freedom; for a one-sided test of a positive effect
halve the p-value of a positive t-statistic. The test treats the events as
independent; events that cluster on the same dates share market-wide news,
and their t-statistics overstate significance. ``study.abnormal_returns_``
holds the abnormal return of every event on every day, ``study.alpha_`` and
``study.beta_`` the fitted models.

Real data usually comes in *calendar time*: a DataFrame of daily returns
indexed by trading date with one column per firm, a Series of market
returns by date, and the announcement date of each firm. With
``event_dates`` the estimator lines up the windows itself (the firms and
dates below are hypothetical)::

    study = EventStudy(event_window=(-10, 10), estimation_window=(-250, -11))
    study.fit(daily_returns, market_returns,
              event_dates={"firm_a": "2024-03-04", "firm_b": "2024-05-13"})

Day 0 is the first trading day on or after the date given: for an
announcement made after the close, pass the next trading day. The default
estimation window, days -250 to -11, is about one year of daily returns
ending the day before the default event window starts; it is a common
choice, not the book's.

To read a t-statistic, compare it with
:func:`investval.efficiency.critical_t_value`. A two-tailed test asks
whether the abnormal return differs from zero, a one-tailed test whether it
is positive. Without ``df`` the function returns the large-sample (normal)
values; pass ``df=N - 1`` when the statistic averages *N* events:

.. code-block:: python

   >>> round(critical_t_value(0.05), 2), round(critical_t_value(0.01, tails=1), 2)
   (1.96, 2.33)

Illustration 6.1: options listings
----------------------------------

The book's illustration 6.1 reports the event study of J. Conrad ("The
price effect of option introduction", *Journal of Finance*, 1989) of the
announcements that options on a stock would be listed on the Chicago Board
Options Exchange. It uses daily returns from 10 trading days before to 10
after the announcement, betas estimated on the 100 trading days before and
the 100 after that window (``estimation_window=((-110, -11), (11, 110))``),
and abnormal returns :math:`R - \beta R_m`. The book does not print the
number of events. The average abnormal returns start with 0.17 %, 0.48 %,
-0.24 % and 0.28 %; their running sum,
:func:`investval.efficiency.cumulative_abnormal_return`, is the printed
cumulative column:

.. code-block:: python

   >>> from investval.efficiency import cumulative_abnormal_return
   >>> average = pd.Series([0.0017, 0.0048, -0.0024, 0.0028], index=[-10, -9, -8, -7])
   >>> cumulative_abnormal_return(average).round(4).tolist()
   [0.0017, 0.0065, 0.0041, 0.0069]

The book concludes that there is no announcement-day effect (day 0: an
average abnormal return of 0.01 %, t = 1.27) and weak evidence of a positive
effect over the announcement period, because the t-statistics of days +6
and +7 (1.99 and 2.00) exceed 1.96, the large-sample 5 % two-tailed level.
The numbers support less:

* with Student's t and :math:`N - 1` degrees of freedom, 2.00 is the 5 %
  critical value at 60 degrees of freedom, so with 61 events or fewer
  neither value is significant, and the book does not print *N*;
* with 21 daily tests at 5 %, about one value beyond ±1.96 (half a positive
  one) is expected by chance alone;
* the printed t-statistics cannot be tests of the daily averages: they are
  positive on every day, including the days with negative averages (day -8:
  -0.24 %, t = 1.43), and they rise and fall with the cumulative column
  (lowest, 0.93, at day -3 where the cumulative return is -0.10 %; highest,
  2.00, at day +7 where it is 1.82 %). The book does not say what they
  test; by day +10 (cumulative 1.80 %) the value is 1.91.

If the effect is real, the cumulative return, which grows from 0.46 % on
day 0 to 1.80 % on day +10, points to a drift after the announcement, which
by the rule above would be an inefficiency rather than an announcement
effect.

Portfolio studies
=================

Strategies based on an observable characteristic (buy low-PE stocks, small
firms, stocks trading below book value) are tested with portfolios. The
book's seven steps and the functions that do them:

1. choose the characteristic;
2. measure it for every firm at the start of the test period and sort the
   firms into classes, from the lowest to the highest value, with enough
   firms in each class to diversify:
   :func:`investval.efficiency.assign_portfolios` (class 1 = lowest);
3. compute the return of each portfolio over the test period, equally
   weighted or value-weighted:
   :func:`investval.efficiency.portfolio_return`. The book gives firms that
   go bankrupt or are delisted a return of -100 %; the function leaves
   missing returns out, so enter that return yourself, and remember that a
   delisting by merger is not a loss;
4. estimate the beta of each portfolio on an earlier period (a regression
   of its past returns on the market's, or the average beta of its stocks);
5. compute the excess returns with
   :func:`investval.efficiency.abnormal_return` (portfolio returns, market
   returns, betas, risk-free rate);
6. test whether the mean excess returns differ across portfolios, and
7. compare the extreme portfolios: both with
   :func:`investval.efficiency.compare_portfolios`.

Steps 2 to 5 on four firms (made-up numbers) sorted into two classes on
their PE ratios. :func:`~investval.efficiency.assign_portfolios` sorts the
values it gets, so drop firms with negative earnings first, as the book
does: a negative PE would land in class 1. ``portfolio_return`` weights
firms equally unless ``weights=`` (for example market values) is given:

.. code-block:: python

   >>> from investval.efficiency import assign_portfolios, portfolio_return
   >>> pe = pd.Series({"a": 8.0, "b": 25.0, "c": 12.0, "d": 40.0})
   >>> groups = assign_portfolios(pe, 2)
   >>> groups.tolist()
   [1.0, 2.0, 1.0, 2.0]
   >>> annual = pd.DataFrame(
   ...     {"a": [0.12, 0.05], "b": [0.02, -0.04], "c": [0.08, 0.01], "d": [-0.05, 0.03]},
   ...     index=[1988, 1989],
   ... )
   >>> returns = portfolio_return(annual, groups)
   >>> returns
   portfolio     1      2
   1988       0.10 -0.015
   1989       0.03 -0.005

For steps 4 and 5, ``abnormal_return`` takes the years x portfolios table:
a Series indexed by year (the market's returns) applies row by row, a Series
indexed by portfolio (the betas) column by column. With market returns of
6 % and 2 %, betas of 0.9 and 1.2 and a 3 % risk-free rate:

.. code-block:: python

   >>> market = pd.Series([0.06, 0.02], index=[1988, 1989])
   >>> betas = pd.Series({1: 0.9, 2: 1.2})
   >>> abnormal_return(returns, market, beta=betas, riskfree_rate=0.03)
   portfolio      1      2
   1988       0.043 -0.081
   1989       0.009 -0.023

Illustration 6.2: PE quintiles
------------------------------

The book's illustration 6.2 sorts firms into five classes on their PE ratios
at the end of 1987, leaving out firms with negative earnings; the book does
not name the universe of firms or the market index. The portfolios are
equally weighted and held from 1988 to 1992, with -100 % for bankrupt and
delisted firms. The beta of each stock is estimated from monthly returns
over 1983-1987 and averaged within each portfolio, and the excess return of
a portfolio is its return minus the return expected from its beta and the
return of the market index (the book does not say whether a risk-free rate
entered). Column 1 holds the lowest-PE quintile, column 5 the highest; the
excess returns are the book's, in percent, divided by 100:

.. code-block:: python

   >>> from investval.efficiency import compare_portfolios
   >>> excess = pd.DataFrame(
   ...     {
   ...         1: [3.84, -0.83, 2.10, 6.68, 0.64],
   ...         2: [1.75, 2.26, 0.19, 1.09, 1.13],
   ...         3: [0.20, -3.15, -0.20, -0.17, 0.12],
   ...         4: [-1.25, -0.94, -0.65, -1.99, -0.48],
   ...         5: [-1.74, -0.63, -1.44, -4.06, -1.25],
   ...     },
   ...     index=[1988, 1989, 1990, 1991, 1992],
   ... ) / 100
   >>> result = compare_portfolios(excess)
   >>> result.portfolio_statistics["mean"].round(4).tolist()
   [0.0249, 0.0128, -0.0064, -0.0106, -0.0182]
   >>> result.t_test, round(result.extreme_t_statistic, 2), result.extreme_df
   ('paired', 2.31, 4.0)
   >>> round(result.extreme_p_value, 3), round(result.rank_p_value, 4)
   (0.082, 0.007)
   >>> unpaired = compare_portfolios(excess, paired=False)
   >>> unpaired.t_test, round(unpaired.extreme_t_statistic, 2)
   ('welch', 3.01)
   >>> round(unpaired.extreme_p_value, 3)
   0.026

The mean excess return falls steadily from the lowest-PE to the
highest-PE quintile. The extreme pair is always the first and the last
column, so order the columns by the characteristic. All five quintiles are
observed in the same five years, so the observations come in matched sets,
one per year, and by default ``compare_portfolios`` treats the years as
blocks. The two blocked results answer different questions:

* the paired t-test asks whether the lowest and the highest quintile
  differ: the difference of 4.3 % a year has t = 2.31 with 4 degrees of
  freedom (p = 0.082), not significant at 5 % with five years;
* the Friedman test, which ranks the five quintiles within each year, and
  the F-test of a two-way analysis of variance with years as blocks
  (``result.f_p_value``) ask whether all five quintiles have the same mean
  excess return: both reject it (p = 0.007), because within most years the
  excess returns fall from the low-PE to the high-PE quintiles (1989 is the
  exception).

So the data support excess returns that fall with PE, but five years cannot
pin down how large the low-PE advantage is. ``paired=False`` gives the
tests for independent samples that the book names: Welch's t-test of the
extremes (t = 3.01, p = 0.026; ``equal_var=True`` gives Student's pooled
test, p = 0.017), Welch's one-way F-test and the Kruskal-Wallis rank test,
the book's non-parametric "chi-square" test. They ignore the pairing, and
their error depends on how the portfolios move together: returns that rise
and fall together (common market shocks) make them too conservative,
returns that move in opposite directions make them overstate the evidence.
Here quintiles 1 and 5 move in opposite directions from year to year
(correlation -0.94), hence the lower unpaired p-value. The fields
``f_test``, ``rank_test`` and ``t_test`` of the result name the tests that
were run.

Excess returns are measured against beta, so a characteristic that
predicts them is either an inefficiency or a proxy for a risk that beta
misses, the joint hypothesis again. The book warns that low PE ratios and
high later returns could both be caused by such a risk. It also notes that
low-PE firms tend to be large, stable firms with low growth, which makes a
risk story hard to tell; the explanation it gives that is consistent with
efficiency is that low-PE stocks pay high dividends, which were taxed more
heavily than capital gains.

Price changes over time
=======================

Serial correlation
------------------

:func:`investval.efficiency.serial_correlation` measures the correlation
between returns in consecutive periods (or ``lag`` periods apart).
Positive correlation means momentum, negative correlation reversals. Fama
("The behavior of stock-market prices", *Journal of Business*, 1965) found
small daily serial correlations for the 30 Dow Jones stocks, rarely above
0.05 and negative for 8 of them. The function returns the coefficient (the
Pearson correlation of :math:`R_t` and :math:`R_{t-k}`, as
:meth:`pandas.Series.autocorr`), its standard error :math:`1/\sqrt{n}` under
the hypothesis of no correlation, the z-statistic and the two-sided
p-value. On simulated independent returns:

.. code-block:: python

   >>> from investval.efficiency import serial_correlation
   >>> rng = np.random.default_rng(0)
   >>> daily = pd.Series(rng.normal(0.0005, 0.01, 1000))
   >>> result = serial_correlation(daily)
   >>> round(result.coefficient, 3), round(result.standard_error, 3)
   (0.006, 0.032)
   >>> round(result.p_value, 2)
   0.85

A significant correlation can be exploited only if it is strong enough to
cover transaction costs. Two features of markets bias the measure. Stocks
of an index that did not trade on a day catch up the next day, which
creates positive correlation in index returns. Transaction prices bounce
between the bid and the ask, which creates negative correlation in the
returns of a stock. R. Roll ("A simple implicit measure of the effective
bid-ask spread in an efficient market", *Journal of Finance*, 1984) turned
the bounce into a measure of the spread,
:math:`s = 2\sqrt{-\operatorname{cov}(R_t, R_{t-1})}`,
:func:`investval.efficiency.roll_spread`. Pass returns to get the spread as
a fraction of the price, price changes to get it in money. A stock worth
$100 that trades at random at $99.75 or $100.25:

.. code-block:: python

   >>> from investval.efficiency import roll_spread
   >>> prices = 100.0 + 0.25 * rng.choice([-1.0, 1.0], size=10_000)
   >>> round(roll_spread(np.diff(prices)), 2)
   0.5

When the serial covariance is positive the spread is undefined. What
happens then is set by investval's ``invalid`` option, which applies to
every function whose inputs can fall outside its formula's domain (see
:func:`investval.set_config`): by default ``roll_spread`` raises
``ValueError``; under ``"warn"`` it warns and returns ``nan``; under
``"nan"`` it returns ``nan`` silently. :func:`investval.config_context`
sets the option for a block of code:

.. code-block:: python

   >>> import investval as iv
   >>> with iv.config_context(invalid="nan"):
   ...     print(roll_spread([0.01, 0.02, 0.03, 0.04, 0.05]))
   nan

Runs test
---------

:func:`investval.efficiency.runs_test` counts runs, the maximal sequences of
price changes with the same sign, and compares the count with the number
expected in a random series. More runs than expected indicate negative
correlation, fewer runs positive correlation. Pass price *changes*
(returns or price differences, whose signs are used), not price levels, or
labels; a string of one-character labels such as ``"UUU DD U"`` (U for up,
D for down) ignores the spaces. Zero changes are dropped by default;
``zeros="separate"`` counts them as a third category. The book's example
has 33 price changes, 17 up and 16 down, in 18 runs; a random sequence with
that composition has 17.48 runs on average, so there is no evidence against
randomness (z = 0.18):

.. code-block:: python

   >>> from investval.efficiency import runs_test
   >>> result = runs_test("UUU DD U DDD UU DD U D UU DD U DD UUU DD UU D UU D")
   >>> result.n_runs, round(result.expected_runs, 2), round(result.z_statistic, 2)
   (18, 17.48, 0.18)

Filter rules and relative strength
----------------------------------

An X % filter buys when the price rises X % above its previous low and
sells when it falls X % below its subsequent high.
:func:`investval.efficiency.filter_rule` backtests it against buy and hold.
It starts in cash with the first price as the low, trades at the price that
triggers a signal, and values a position still open at the end at the last
price; the purchase of that position counts as a transaction. Each
transaction costs ``transaction_cost`` times the amount traded, compounded
over the transactions; buy and hold is charged nothing. A 5 % filter with a
1 % cost buys at 100 (5 % above the low of 95), sells at 104 (5 % below the
high of 110) and buys again at 105:

.. code-block:: python

   >>> from investval.efficiency import filter_rule
   >>> prices = [100.0, 95.0, 100.0, 106.0, 110.0, 104.0, 99.0, 105.0]
   >>> result = filter_rule(prices, 0.05, transaction_cost=0.01)
   >>> result.n_transactions, round(result.strategy_return, 4)
   (3, 0.04)
   >>> round(result.return_after_costs, 4), round(result.buy_and_hold_return, 4)
   (0.0091, 0.05)

The after-cost return is :math:`1.04 \times 0.99^3 - 1`. In the studies of
table 6.1 of the book (E. F. Fama and M. E. Blume, "Filter rules and
stock-market trading", *Journal of Business*, 1966; M. C. Jensen and G. A.
Bennington, "Random walks and technical theories: some additional
evidence", *Journal of Finance*, 1970) only the 0.5 % filter beat buy and
hold: 11.5 % a year against 10.4 % before costs, but it traded 12,514 times
over the test period and returned -103.6 % after costs. The book does not
say over how many stocks and years the trades were counted, nor how the
after-cost figure was computed; a return below -100 % is only possible if
costs are subtracted from the return rather than compounded as in
``filter_rule``, whose returns cannot fall below -100 %.

:func:`investval.efficiency.relative_strength`, the ratio of the current
price to its average over a look-back window (``method="average"``, the
default) or to the price ``window`` observations earlier
(``method="start"``), is a popular variant of the same momentum bet. The
window is counted in observations: 126 for six months of daily prices, 6
for monthly prices (``method="start"`` then compares each month with the
price six months earlier). For a DataFrame of prices (dates x firms) it
returns a DataFrame of the same shape, ``nan`` until the window is full.

Momentum and reversals over longer horizons are tested as portfolio
studies: take the row of ``relative_strength(prices, window,
method="start") - 1`` at the formation date, the past return of each firm,
as the characteristic in :func:`~investval.efficiency.assign_portfolios`.
N. Jegadeesh and S. Titman ("Returns to buying winners and selling losers:
implications for stock market efficiency", *Journal of Finance*, 1993)
found momentum over months: stocks that rose over the past six months kept
outperforming, for up to about eight months in the book's summary. W. De
Bondt and R. Thaler ("Does the stock market overreact?", *Journal of
Finance*, 1985) found reversals over years: portfolios of the 35 biggest
losers, formed every year from 1933 to 1978, outperformed portfolios of the
35 biggest winners over the following 60 months.

Anomalies and professional investors
====================================

Some patterns are hard to reconcile with the CAPM. Small firms earned more
than their betas predict (R. Banz, "The relationship between return and
market value of common stocks", *Journal of Financial Economics*, 1981), and
so did low-PE and low price-to-book stocks; these are portfolio studies
again. Returns have been much higher in January than in other months,
especially for small firms (R. Roll, "Vas ist das? The turn-of-the-year
effect and the return premia of small firms", *Journal of Portfolio
Management*, 1983), and returns from Friday's close to Monday's close have
been negative (M. Gibbons and P. Hess, "Day of the week effects and asset
returns", *Journal of Business*, 1981). Each is either an inefficiency or a
risk the CAPM misses.

:func:`investval.efficiency.calendar_returns` averages returns by month
(``by="month"``, the default) or by weekday (``by="weekday"``, for daily
returns and the Monday effect) and tests each group against all other
periods: ``difference`` is the group's mean return minus the mean of all
other periods, and ``t_statistic`` and ``p_value`` are those of Welch's
two-sample t-test (two-sided). With 12 months (or 5 weekdays) tested at
5 %, about one in twenty groups looks significant by chance, so judge a
calendar effect by its size and its persistence across periods, not by one
p-value. Ten years of made-up monthly returns, dated at the start of each
month: a deterministic wiggle, :math:`0.01 + 0.02 \sin t`, stands in for
noise, and 3 % is added every January; because the wiggle does not average
to exactly zero within the Januaries, the measured difference is 2.87 %
rather than 3 %:

.. code-block:: python

   >>> from investval.efficiency import calendar_returns
   >>> dates = pd.date_range("2001-01-01", periods=120, freq="MS")
   >>> monthly = pd.Series(0.01 + 0.02 * np.sin(np.arange(120)), index=dates)
   >>> monthly[dates.month == 1] += 0.03
   >>> table = calendar_returns(monthly)
   >>> table.loc["January", ["mean_return", "mean_other", "difference"]].round(4)
   mean_return    0.0388
   mean_other     0.0101
   difference     0.0287
   Name: January, dtype: float64
   >>> table.loc["January", ["t_statistic", "p_value"]].round(4)
   t_statistic    5.7641
   p_value        0.0002
   Name: January, dtype: float64

Professional money managers as a group have not beaten the market: in
Jensen's (1968) study, mutual funds did worse than the market on average
(the paper covers 1945-1964; the book's figure 6.22 shows 1955-1964), and
later studies agree. Past performance also says little
about future performance. In table 6.4 of the book (fund managers ranked
into quartiles each year over 1983-1990; the book does not name the source)
a manager in the top quartile had a 26 % chance of staying there the next
year and a 27 % chance of dropping to the bottom quartile. Without any
persistence each chance would be 25 %, so the table shows little
persistence. :func:`investval.efficiency.performance_persistence` builds
the transition matrix from fund returns, one row per period and one column
per fund, ranking the funds into ``n_groups`` groups each period (default
4, quartiles; group 1 = best), and tests it against independence with a
chi-square test. With 400 simulated funds and no skill every entry is close
to 25 %:

.. code-block:: python

   >>> from investval.efficiency import performance_persistence
   >>> rng = np.random.default_rng(1)
   >>> funds = pd.DataFrame(rng.normal(0.08, 0.15, size=(10, 400)))
   >>> result = performance_persistence(funds)
   >>> result.probabilities.round(2)
   next_group     1     2     3     4
   group
   1           0.25  0.25  0.26  0.24
   2           0.24  0.26  0.25  0.24
   3           0.24  0.25  0.26  0.26
   4           0.27  0.24  0.23  0.26
   >>> round(result.p_value, 2)
   0.66

Pitfalls
========

The book warns against six serious mistakes in testing a strategy:

* **Anecdotal evidence.** Every strategy works sometimes and fails
  sometimes; a story proves nothing either way.
* **Testing on the data that suggested the strategy.** A rule picked from
  thousands because it worked in one period will work in that period. Test
  it on another period or another market.
* **Sample selection bias.** A small sample chosen for convenience may not
  represent the market; choose it at random.
* **Ignoring market returns.** Most strategies earn high returns in a
  rising market; the question is whether they beat what was expected.
* **Ignoring risk.** Without a risk adjustment, risky strategies look good
  and safe ones look bad.
* **Mistaking correlation for causation**, as in the PE example above.

It adds three lesser ones: **survivorship bias** (testing on today's firms
leaves out those that failed during the period, which inflates the returns
of strategies that buy troubled firms), **transaction costs** (see the
filter rules), and **execution problems** (trading in very small firms
moves their prices).
