.. _ug-growth:

=================
Estimating growth
=================

The value of a firm is the present value of the cash flows it will
generate, and for most firms those cash flows depend above all on how fast
earnings will grow. Chapter 11 of the book compares three sources of a growth
estimate: the firm's own history, the forecasts of equity analysts, and the
firm's fundamentals, that is, how much it reinvests and how well. The book's
verdict is that fundamentals are the most reliable source, because they tie
growth to the investment that has to pay for it. :mod:`investval.growth`
implements all three, plus the revenue-and-margin approach for firms that
lose money today.

Historical growth
=================

How fast did earnings grow?
---------------------------

The answer depends on how you average. The *arithmetic* mean averages the
year-by-year growth rates; the *geometric* mean compounds, looking only at
the first and the last year, :math:`(E_n / E_0)^{1/n} - 1`. Regressions of
earnings on time use every year: the slope of :math:`E_t = a + bt` divided
by average earnings is a growth rate, and the slope of
:math:`\ln E_t = a + bt` measures compounded growth.
:class:`~investval.growth.HistoricalGrowth` learns all of them from a series
ordered from the oldest year to the latest. With General Electric's earnings
per share (EPS) for 1991-2000 (book illustration 11.2):

.. code-block:: python

   >>> import pandas as pd
   >>> from investval.growth import HistoricalGrowth
   >>> eps = pd.Series(
   ...     [0.42, 0.41, 0.40, 0.58, 0.65, 0.72, 0.82, 0.93, 1.07, 1.27],
   ...     index=range(1991, 2001),
   ... )
   >>> est = HistoricalGrowth().fit(eps)
   >>> round(est.arithmetic_mean_, 4), round(est.geometric_mean_, 4)
   (0.1379, 0.1308)
   >>> round(est.linear_, 4), round(est.log_linear_, 4)
   (0.131, 0.1335)

The four estimates agree because GE's earnings grew steadily. The book reads
the log-linear slope (13.35 %) as the compounded growth rate; strictly it is
a continuously compounded rate, and the equivalent annual rate is
``est.log_linear_annual_`` (14.29 %).

For a volatile series the averages part company. A DataFrame fits one series
per column; Motorola's revenue, operating income and net income for
1994-1999 (illustration 11.1):

.. code-block:: python

   >>> motorola = pd.DataFrame(
   ...     {
   ...         "revenue": [22245, 27037, 27973, 29794, 29398, 30931],
   ...         "ebit": [2604, 2931, 1960, 1947, 822, 3216],
   ...         "net_income": [1560, 1781, 1154, 1180, 212, 817],
   ...     },
   ...     index=range(1994, 2000),
   ... )
   >>> m = HistoricalGrowth().fit(motorola)
   >>> pd.DataFrame({"arithmetic": m.arithmetic_mean_, "geometric": m.geometric_mean_}).round(4)
               arithmetic  geometric
   revenue         0.0708     0.0682
   ebit            0.4245     0.0431
   net_income      0.3691    -0.1213

Net income fell by almost half over the period, yet its arithmetic average
growth is +37 %. The geometric mean is the better measure of what actually
happened.

Negative earnings
-----------------

A percentage change is meaningless when last year's earnings were negative:
Tesla's operating loss widened from $52 million to $154 million, and the
standard formula reports growth of +196 %.
:func:`~investval.growth.earnings_growth_rate` therefore refuses: it raises
an error under the default setting ``invalid="raise"``, or returns ``nan``
under :func:`investval.config_context` with ``invalid="nan"``, unless you
choose one of the book's fixes: divide by the absolute value of last year's
earnings, or by the larger of the two years. Aracruz Celulose went from a
loss of 0.067 reais a share to a profit of 0.065 (illustration 11.3):

.. code-block:: python

   >>> from investval.growth import earnings_growth_rate
   >>> round(earnings_growth_rate(0.065, -0.067, method="absolute"), 2)
   1.97
   >>> round(earnings_growth_rate(0.065, -0.067, method="max"), 2)
   2.03

``HistoricalGrowth(method="absolute")`` applies the same fix to every year.
Even then, the book concludes that such growth rates say little about the
future.

Time-series models
------------------

For quarterly earnings the book reviews three seasonal ARIMA models
(autoregressive integrated moving average models of a time series, with a
four-quarter seasonal cycle) published by Foster, by Griffin and Watts and by
Brown and Rozeff. :class:`~investval.growth.QuarterlyEarningsModel` fits them
and forecasts the next quarters. They beat simple averages for the next
quarter, but their edge fades beyond a quarter or two and analysts beat
them; since a valuation needs annual earnings years ahead, the book
concludes that their costs usually exceed their benefits.

What history is worth
---------------------

The book warns that past growth is a noisy predictor ("higgledy-piggledy
growth": correlations between growth in consecutive periods are close to
zero), especially for small firms and for earnings rather than revenue. Firms
that have grown a lot find it harder to keep growing at the same rate:
Cisco's operating income grew 87 % a year in the 1990s; another five years at
that rate would have meant $78 billion of operating income by 2005. For
young firms, use revenue growth rather than earnings growth, look at the
latest year rather than long averages, and do not extrapolate more than a
year or two.

Analysts' forecasts
===================

Analysts know more than the past earnings record, but the evidence is that
their long-term forecasts are not much better than historical growth. The
book suggests weighting them more heavily when there is significant recent
news about the firm, when many analysts follow it, when they agree with each
other and when their past forecasts were accurate.
:func:`~investval.growth.weighted_growth_estimate` keeps the arithmetic of
such a blend straight; the weights are your judgement. Here a historical
estimate of 13 %, an analysts' consensus of 12 % and a fundamental estimate
of 10 % are weighted 1:2:1:

.. code-block:: python

   >>> from investval.growth import weighted_growth_estimate
   >>> weighted_growth_estimate([0.13, 0.12, 0.10], [0.25, 0.5, 0.25])
   0.1175

Remember that analysts forecast earnings per share, which usually grow
faster than operating income.

Fundamental growth
==================

Growth comes from reinvestment and from the return earned on it. The book
writes the same idea three ways, one for each measure of earnings. Two
returns appear throughout: the return on equity (ROE), net income over the
book value of equity at the start of the year, and the return on capital
(ROC), after-tax operating income over the capital invested in the business
(book debt plus book equity minus cash).

Earnings per share
------------------

A firm that retains a share *b* of its earnings (the retention ratio, one
minus the payout ratio) and earns *ROE* on the new equity grows its EPS at
:math:`g = b \times ROE` (:func:`~investval.growth.fundamental_growth_eps`).
Consolidated Edison retains 36 % and earns 9.79 % (illustration 11.5):

.. code-block:: python

   >>> from investval.growth import fundamental_growth_eps
   >>> fundamental_growth_eps(0.36, 0.0979)
   0.035244

If the return on *existing* equity changes, the change itself creates
growth, which the book calls *efficiency growth*:

.. math::

    g = b \times ROE_t + \frac{ROE_t - ROE_{t-1}}{ROE_{t-1}}, \qquad
    \text{or, over } n \text{ years,} \quad
    g = b \times ROE_n + \left(\frac{ROE_n}{ROE_0}\right)^{1/n} - 1.

If Con Ed's ROE on existing and new investments rose to 11 % next year, EPS
would grow 16.32 % that year, falling back to
:math:`0.36 \times 11\% = 3.96 \%` afterwards (illustration 11.8):

.. code-block:: python

   >>> round(fundamental_growth_eps(0.36, 0.11, base_roe=0.0979), 4)
   0.1632

``base_roe`` is the current return on existing equity, ``existing_roe`` the
return it will earn if it differs from the return on new investments, and
``n_years`` spreads the change over several years.

Leverage raises the return on equity when the return on capital exceeds the
after-tax interest rate on debt: :math:`ROE = ROC + D/E\,[ROC - i(1 - t)]`,
with the debt-to-equity ratio :math:`D/E`, the interest rate :math:`i` and
the tax rate :math:`t`, all in book values
(:func:`~investval.growth.roe_from_roc`). For Con Ed (illustration 11.7):

.. code-block:: python

   >>> from investval.growth import roe_from_roc
   >>> round(roe_from_roc(0.0666, debt_to_equity=1.0341, interest_rate=0.0575, tax_rate=0.3533), 4)
   0.097

Net income
----------

Net income can grow faster than EPS because the firm can issue shares.
Reinvestment is then measured by the *equity reinvestment rate*: net capital
expenditure (capital expenditure minus depreciation) plus the increase in
non-cash working capital, minus the net new debt that finances part of it,
over net income (:func:`~investval.growth.equity_reinvestment_rate`); growth
is that rate times ROE
(:func:`~investval.growth.fundamental_growth_net_income`). Coca-Cola in 2010
(illustration 11.6), $ millions; the book gives only net capital
expenditure, so depreciation is passed as zero:

.. code-block:: python

   >>> from investval.growth import equity_reinvestment_rate, fundamental_growth_net_income
   >>> rate = equity_reinvestment_rate(
   ...     capex=3006.0, depreciation=0.0, change_in_working_capital=335.0,
   ...     net_borrowing=1848.0, net_income=11809.0,
   ... )
   >>> round(rate, 4), round(fundamental_growth_net_income(rate, 0.4659), 4)
   (0.1264, 0.0589)

Operating income
----------------

For the whole firm, growth in operating income is the reinvestment rate (net
capital expenditure plus the increase in working capital, over after-tax
operating income) times the return on capital
(:func:`~investval.growth.reinvestment_rate`,
:func:`~investval.growth.return_on_capital`,
:func:`~investval.growth.fundamental_growth_ebit`). Tata Motors in 2009,
rupees million, with an effective tax rate of 21 % (illustration 11.9):

.. code-block:: python

   >>> from investval.growth import fundamental_growth_ebit, reinvestment_rate, return_on_capital
   >>> rr = reinvestment_rate(40291.0, 25072.0, 957.0, ebit=17527.0, tax_rate=0.21)
   >>> roc = return_on_capital(17527.0, 0.21, invested_capital=78395.0 + 62805.0 - 23973.0)
   >>> round(rr, 4), round(roc, 4), round(fundamental_growth_ebit(rr, roc), 4)
   (1.1683, 0.1181, 0.138)

Both inputs swing from year to year (Tata's reinvestment rate ranged from
-6 % to 228 % in 2005-2009). Pass several years with ``aggregate=True`` to
get the pooled rate, the ratio of the totals, which the book prefers to a
single year.

The return that matters is the one on *new* investments. The marginal
return, the change in earnings over the change in capital, shows where it is
heading. Disney's net income rose from $3,307 million in 2009 to $3,963
million in 2010, an average ROE of 11.8 % on the $33,667 million of book
equity it started the year with; book equity rose to $35,425 million, so the
marginal ROE was 37 %:

.. code-block:: python

   >>> from investval.growth import marginal_return
   >>> round(marginal_return(3963.0 - 3307.0, 35425.0 - 33667.0), 4)
   0.3732

A return on capital that is expected to move adds efficiency growth, as for
ROE. Motorola's ROC was expected to rise from 12.18 % to 17.22 % over five
years while it reinvested 52.99 % of its operating income (illustration
11.11):

.. code-block:: python

   >>> round(fundamental_growth_ebit(0.5299, 0.1722, base_roc=0.1218, n_years=5), 4)
   0.163

Growth for firms that lose money
================================

When earnings and the return on capital are negative, the equations above do
not apply. The book builds growth from the income statement instead: forecast
revenue growth, apply an operating margin (operating income over revenue)
that moves towards a target margin, typically the average of mature firms in
the business, and tie the reinvestment needed to the revenue increase through
a *sales-to-capital ratio*, the revenue each dollar of invested capital
generates.

A target market share disciplines the revenue forecast. An online toy
retailer with $100 million of revenue that expects 5 % of a $70 billion
market growing 3 % a year needs revenue growth of 47 % a year for ten years
(:func:`~investval.growth.revenue_growth_from_market_share`; amounts in
$ billions):

.. code-block:: python

   >>> from investval.growth import revenue_growth_from_market_share
   >>> round(revenue_growth_from_market_share(0.1, 70.0, 0.03, 0.05, 10), 4)
   0.4698

:func:`~investval.growth.transition_path` moves a margin towards its target,
either in equal steps or, as the book does for young firms, by closing a
fixed fraction of the remaining gap each year.
:func:`~investval.growth.revenue_projection` then builds revenue, operating
income, reinvestment (:func:`~investval.growth.reinvestment_from_sales_to_capital`),
invested capital and the implied return on capital year by year. Linkedin
(illustrations 11.12-11.14): revenue of $243 million growing 80 % next year
and more slowly after that, down to 4 % in year 10; an 8.23 % margin moving
halfway to a 15 % target every year; a sales-to-capital ratio of 2.2; $126
million of invested capital; a 40 % tax rate:

.. code-block:: python

   >>> from investval.growth import revenue_projection, transition_path
   >>> margins = transition_path(0.0823, 0.15, 10, gap_closed=0.5)
   >>> growth = [0.80, 0.70, 0.60, 0.50, 0.40, 0.32, 0.24, 0.16, 0.08, 0.04]
   >>> table = revenue_projection(
   ...     243.0, growth, margins, sales_to_capital=2.2,
   ...     base_invested_capital=126.0, tax_rate=0.40,
   ... )
   >>> table[["revenue", "ebit", "reinvestment", "roc"]].round(3)
            revenue     ebit  reinvestment    roc
   period
   1        437.400   50.804        88.364  0.242
   2        743.580   98.952       139.173  0.277
   3       1189.728  168.391       202.795  0.286
   4       1784.592  260.138       270.393  0.281
   5       2498.429  369.479       324.471  0.268
   6       3297.926  491.200       363.408  0.256
   7       4089.428  611.251       359.774  0.242
   8       4743.737  710.306       297.413  0.227
   9       5123.236  767.808       172.500  0.212
   10      5328.165  798.873        93.150  0.204

The return on capital is the check on the assumptions. It should end near
the average of mature firms in the business and above the cost of capital;
a return far above both means the forecast does not reinvest enough to
deliver its revenue growth, and the sales-to-capital ratio should be
lowered. The book's first-year return for Linkedin is 40 %, not 24 %,
because past losses shield that year's income from tax; the text does not
give the size of this net operating loss carryforward, so the example above
passes none and taxes year 1 in full. Pass it as ``nol=``: losses are carried
forward and offset against later profits, and no tax is paid on losses.
Also check the revenue of the final year against the size of the market, and
keep margins and growth consistent: higher growth usually comes with lower
margins.

Differences from the printed book
=================================

* The changing-ROC formula is printed as :math:`(ROC_t - ROC_{t-1}) / ROC_t`;
  the book's own example divides by :math:`ROC_{t-1}`, as investval does.
* Illustration 11.10 (Tata Motors) prints an aggregate reinvestment rate of
  83.53 %, but its aggregate column is not the sum of the yearly figures;
  the pooled rate of the printed years is 92.68 %.
* Illustration 11.3 prints 192 % for the absolute-value growth of Aracruz;
  0.132 / 0.067 is 197 %.

See the book, ch. 11, for the full discussion.
