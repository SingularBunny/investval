.. _ug-young-firms:

==========================
Young and start-up firms
==========================

Many analysts give up on young firms: they have a short history or none,
they lose money, and they are often the first of their kind, so there are
no comparable firms either. Chapter 23 of the book takes the opposite view.
Valuing a young firm is harder, but the principle does not change: its
value is the present value of the cash flows it is expected to generate.
What changes is where the inputs come from. With little to learn from the
firm's own past, the forecast leans on the size of its market, on the
economics of mature firms in the same business and on explicit assumptions
about how fast it gets there. The functions on this page live in
:mod:`investval.young_firms`.

Where the firm is in its life cycle
===================================

The book places the problem on the life cycle of a firm. A start-up has no
operating history and no peers, and its value comes entirely from future
growth; a declining firm has decades of history, many mature peers, and its
value comes from the assets it already has. Valuation gets easier, and the
room for error smaller, along the way.
:func:`~investval.young_firms.load_life_cycle_stages` holds the book's
summary (figure 23.1):

.. code-block:: python

   >>> from investval.young_firms import load_life_cycle_stages
   >>> stages = load_life_cycle_stages()
   >>> for stage, source in stages["source_of_value"].items():
   ...     print(f"{stage:16} {source}")
   start-up         entirely future growth
   rapid expansion  mostly future growth
   high growth      part existing assets, but growth still dominates
   mature growth    existing assets more than growth
   decline          entirely existing assets

The venture capital method
==========================

Young firms raise equity mostly from venture capitalists, and most venture
capitalists value firms with the *venture capital method*. Forecast the
earnings of the year after the firm is expected to go public, multiply them
by the price-earnings ratio of comparable public firms to get an *exit
value*, and discount it at a *target return*:

.. math::

    V_0 = \frac{\text{exit value}}{(1 + r_{target})^n}.

The book's example is InfoSoft, a small software firm expected to go public
in three years with net income of $4 million, when public software firms
trade at 25 times earnings, and a 30 % target return
(:func:`~investval.young_firms.discounted_exit_value`, with
:func:`~investval.dcf.terminal_value_multiple` for the exit value; amounts in
$ millions):

.. code-block:: python

   >>> from investval.dcf import terminal_value_multiple
   >>> from investval.young_firms import discounted_exit_value
   >>> exit_value = terminal_value_multiple(4.0, 25.0)
   >>> exit_value
   100.0
   >>> round(discounted_exit_value(exit_value, 0.30, 3), 2)
   45.52

The discounted exit value is what the firm is worth today *after* the
investment, its *post-money value*. The rest of the method is deal
arithmetic, as taught by Sahlman (1987) and Metrick and Yasuda (2011): the
*pre-money value* is the post-money value minus the investment, the stake
the investor must ask for is the investment over the post-money value, and
the new shares are priced at the pre-money value per existing share.
Suppose a venture capitalist puts $10 million into InfoSoft, which has
1 million shares (:func:`~investval.young_firms.venture_capital_method`):

.. code-block:: python

   >>> from investval.young_firms import ownership_retention, venture_capital_method
   >>> deal = venture_capital_method(100.0, 0.30, 3, 10.0, shares_outstanding=1.0)
   >>> round(deal.post_money_value, 2), round(deal.pre_money_value, 2)
   (45.52, 35.52)
   >>> round(deal.required_ownership, 4), round(deal.price_per_share, 2)
   (0.2197, 35.52)

Young firms raise money several times before they go public, and every
later round dilutes the earlier investors. If one more round will sell a
fifth of the firm, an investor keeps 80 % of today's stake
(:func:`~investval.young_firms.ownership_retention`) and has to ask for
more now, which lowers the post-money value the deal implies:

.. code-block:: python

   >>> keep = ownership_retention([0.20])
   >>> deal = venture_capital_method(
   ...     100.0, 0.30, 3, 10.0, ownership_retention=keep, shares_outstanding=1.0
   ... )
   >>> round(deal.post_money_value, 2), round(deal.required_ownership, 4)
   (36.41, 0.2746)
   >>> round(deal.exit_ownership, 4), round(deal.price_per_share, 2)
   (0.2197, 26.41)

How to read it, and what the book warns about:

* Target returns are high, 30-70 % in 2011 against costs of equity that
  rarely exceed 20 %, because they bundle three things: young firms are
  more exposed to the economy (high betas), venture capitalists are not
  diversified and want to be paid for firm-specific risk, and many young
  firms fail. In practice the target return is negotiated, not estimated:
  the venture capitalist pushes it up, the owners push it down.
* The exit multiple comes from the market. When the market is wrong, the
  valuation is wrong: venture capitalists who assumed in 2000 that they
  could sell internet firms at 80 times revenue overvalued them.
* For values *before* and *after* new money from a discounted cash flow
  valuation, and the stake an investor should ask for, see chapter 24
  (:doc:`private_firms`).

Discounted cash flows driven by revenue
=======================================

The book's alternative is a discounted cash flow valuation built from the
top of the income statement, in seven steps.
:func:`~investval.young_firms.fcff_revenue_driven` runs them all; the
example throughout is the book's valuation of Tesla Motors in 2011
(illustrations 23.1-23.6). Amounts are in $ millions.

Step 1: start from the latest numbers
-------------------------------------

The numbers of a young firm change fast, so use the latest twelve months
rather than the last annual report
(:func:`~investval.accounting.trailing_twelve_months`). Fiber Networks
(end-of-chapter question 2) reported revenue of $1,100 million for 2000,
then $600 million in the first quarter of 2001 against $120 million a year
earlier:

.. code-block:: python

   >>> from investval.accounting import trailing_twelve_months
   >>> trailing_twelve_months(1100.0, 120.0, 600.0)
   1580.0

Step 2: revenue growth
----------------------

Revenue growth is the first key input. Anchor it on the firm's recent
growth, the growth of its market and its competitive advantages, and make
it fall as the firm gets bigger. The book recommends working backwards from
the revenue the firm can reach if it succeeds: the value is much more
sensitive to that end point than to the year-by-year path. Tesla's revenue
was $117 million in 2010 (up from $15 million in 2008); the book lets it
grow 150 % next year, slowing to 5 % in year 10, which still leaves a small
car company with about $5 billion of revenue in year 11. A target market
share gives the same discipline
(:func:`~investval.growth.revenue_growth_from_market_share`): Verispace
Software (question 3), with $25 million of revenue, needs 66 % a year to
win 10 % of a $25 billion market growing 5 % a year within ten years:

.. code-block:: python

   >>> from investval.growth import revenue_growth_from_market_share
   >>> round(revenue_growth_from_market_share(25.0, 25_000.0, 0.05, 0.10, 10), 4)
   0.6641

Step 3: the target margin and the path to it
--------------------------------------------

Fast revenue growth with negative margins only makes the losses bigger.
What makes a young firm valuable is the expectation that its margin turns
positive, and the decisive input is the margin it will earn when it
matures. Look at the firm's real competitors (Tesla makes cars, so its
margin should approach that of car makers) and at its margin before
expenses that are really investments, such as research and selling costs
aimed at future growth. Tesla's 2010 operating margin was -69.28 %; the
book sets the target at 10 %, the 2010 average pre-tax margin of car makers
worldwide, and closes a third of the remaining gap each year
(:func:`~investval.growth.transition_path`):

.. code-block:: python

   >>> from investval.growth import transition_path
   >>> margins = transition_path(-0.6928, 0.10, 10, gap_closed=1 / 3)
   >>> margins.round(4)
   array([-0.4285, -0.2524, -0.1349, -0.0566, -0.0044,  0.0304,  0.0536,
           0.0691,  0.0794,  0.0863])

Losses are carried forward and offset against later profits, so a young
firm pays little tax for years after it turns profitable. Tesla starts with
a net operating loss (NOL) of $141 million and a 40 % marginal tax rate;
the model taxes each year with
:func:`~investval.cashflows.taxes_with_nol`.

Step 4: reinvestment
--------------------

Growth has to be paid for. With negative operating income the usual
:math:`g = \text{reinvestment rate} \times ROC` breaks down, so the book
ties reinvestment to the revenue increase through a *sales-to-capital
ratio*, the revenue each extra dollar of capital generates:

.. math::

    \text{reinvestment}_t = \frac{R_t - R_{t-1}}{\text{sales-to-capital}}.

Car makers averaged 1.69 in 2010 and technology firms 2.20; the book uses
2.00 for Tesla. The return on capital implied by the forecast, after-tax
operating income over the capital invested at the start of the year, is the
check that keeps the forecast consistent: it should end near the return
assumed for the stable period. Tesla's invested capital at the end of 2010
was $310.58 million (book equity plus capitalised R&D plus debt minus
cash, :func:`~investval.accounting.invested_capital`).

If the investment comes before the growth it pays for, set
``reinvestment_lag=1``: the reinvestment of year *t* then follows the
revenue growth of year *t + 1* (the book's box on lags). For a firm whose
operating income is already positive, reinvestment can instead be given as
a share of after-tax operating income, ``reinvestment_rate=``, as the book
does for MGM Resorts, a casino operator whose margins had collapsed
(chapter 22, :doc:`negative_earnings`).

Step 5: the cost of capital and how it changes
----------------------------------------------

A young firm has no useful price history for a regression beta, so use a
bottom-up beta from comparable firms
(:func:`~investval.cost_of_capital.bottom_up_beta`), raised for the high
fixed costs of a young firm if the comparables are larger
(:func:`~investval.cost_of_capital.add_operating_leverage`). Its operating
losses make a synthetic rating from today's interest coverage meaningless;
rate it on the coverage expected in a few years instead
(:func:`~investval.cost_of_capital.synthetic_rating`). As the firm matures,
its beta, cost of debt and debt ratio should move towards those of a
mature firm. Tesla's beta is 1.50 (between 0.90 for car makers and 2.10 for
technology firms) for five years and then falls linearly to 0.90; its cost
of debt reflects a CCC rating at first; its debt ratio rises from 3.80 % to
35 %. While losses shelter its income, interest saves no tax, so the tax
rate in the cost of debt is the rate Tesla actually pays. Each year's cost
of capital follows from the CAPM and the weighted average
(:func:`~investval.cost_of_capital.capm_cost_of_equity`,
:func:`~investval.cost_of_capital.wacc`, which work on whole paths at
once):

.. code-block:: python

   >>> import numpy as np
   >>> from investval.cost_of_capital import capm_cost_of_equity, wacc
   >>> beta = np.concatenate([np.full(5, 1.5), transition_path(1.5, 0.9, 5)])
   >>> beta
   array([1.5 , 1.5 , 1.5 , 1.5 , 1.5 , 1.38, 1.26, 1.14, 1.02, 0.9 ])
   >>> cost_of_debt = np.array([0.08] * 5 + [0.074, 0.0725, 0.07, 0.065, 0.05])
   >>> tax_rate = np.array([0.0] * 8 + [0.3006, 0.40])
   >>> debt_ratio = np.array([0.038] * 5 + [0.1004, 0.116, 0.142, 0.194, 0.35])
   >>> cost_of_equity = capm_cost_of_equity(0.035, beta, 0.05)
   >>> cost_of_capital = wacc(cost_of_equity, cost_of_debt, tax_rate, debt_ratio)
   >>> cost_of_capital.round(4)
   array([0.1089, 0.1089, 0.1089, 0.1089, 0.1089, 0.101 , 0.095 , 0.0889,
          0.0781, 0.0625])

The tax rates come from the tax schedule of the forecast: run the
valuation once and read its ``effective_tax_rate`` column, or call
:func:`~investval.cashflows.taxes_with_nol` on the operating income. The
cash flows of each year are discounted at the *cumulated* cost of capital,
the product of :math:`1 + k_c` over the years so far, not at the current
year's rate.

Step 6: value the firm
----------------------

After year 10 Tesla grows 3.5 % a year forever and earns 10 % on new
capital, so it reinvests :math:`3.5 / 10 = 35 \%` of its after-tax operating
income, and the terminal value is

.. math::

    TV_{10} = \frac{EBIT_{11} (1 - t) (1 - g / ROC)}{k_c - g}.

With $196 million of cash, $110 million of debt (straight debt plus the
present value of leases), 95.63 million shares and employee options worth
$328 million:

.. code-block:: python

   >>> from investval.young_firms import fcff_revenue_driven
   >>> growth = [1.50, 1.00, 0.80, 0.60, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05]
   >>> tesla = {
   ...     "sales_to_capital": 2.0,
   ...     "nol": 141.0,
   ...     "base_invested_capital": 310.58,
   ...     "stable_operating_margin": 0.10,
   ...     "stable_roc": 0.10,
   ...     "cash": 196.0,
   ...     "debt": 110.0,
   ...     "shares_outstanding": 95.63,
   ...     "options_value": 328.0,
   ... }
   >>> res = fcff_revenue_driven(
   ...     117.0,
   ...     growth,
   ...     margins,
   ...     0.40,
   ...     cost_of_capital,
   ...     0.035,
   ...     **tesla,
   ... )
   >>> res.projection[["revenue", "ebit", "ebit_after_tax", "reinvestment", "fcff"]].round(0)
           revenue   ebit  ebit_after_tax  reinvestment   fcff
   period
   1         292.0 -125.0          -125.0          88.0 -213.0
   2         585.0 -148.0          -148.0         146.0 -294.0
   3        1053.0 -142.0          -142.0         234.0 -376.0
   4        1685.0  -95.0           -95.0         316.0 -411.0
   5        2359.0  -10.0           -10.0         337.0 -347.0
   6        3066.0   93.0            93.0         354.0 -261.0
   7        3680.0  197.0           197.0         307.0 -109.0
   8        4232.0  292.0           292.0         276.0   16.0
   9        4655.0  369.0           253.0         212.0   42.0
   10       4887.0  422.0           253.0         116.0  137.0
   >>> round(res.pv_cash_flows, 1), round(res.terminal_value, 1)
   (-1302.4, 7173.9)
   >>> round(res.value, 1), round(res.firm_value, 1), round(res.equity_value, 1)
   (1543.2, 1739.2, 1629.2)

How to read the result:

* Free cash flows stay negative for seven years, first because of the
  operating losses and then because of reinvestment. The losses are not a
  reason to add shares: the value already accounts for the capital Tesla
  must raise, about $2 billion (``res.financing_need``).
* The terminal value is worth more than the whole firm; the present value
  of the first ten years is negative. That is typical of a young firm, and
  it is why the assumptions about growth and the target margin decide the
  value.
* Check the ``roc`` column: Tesla's return on capital rises to 14 % in year
  8, partly because the NOL shelters its income, and ends at 9.8 %, close
  to the 10 % assumed forever after.

Will the firm survive?
----------------------

A discounted cash flow value assumes the firm lives forever, and many
young firms do not. Either build the bad outcomes into the expected cash
flows, or value the firm as a going concern and weigh that value with what
the assets would fetch if the firm failed:

.. math::

    V = V_{DCF} \, (1 - p_{failure}) + V_{distress} \, p_{failure}.

Pass ``probability_of_failure`` and ``distress_sale_value`` to
:func:`~investval.young_firms.fcff_revenue_driven` (the arithmetic is
:func:`~investval.dcf.distress_adjusted_value`). For the probability, the
book uses the survival rates of the US firms founded in 1998 (table 23.1,
:func:`~investval.young_firms.load_firm_survival_rates`): only 44 % lasted
four years and 31 % seven, from 25 % in the information sector to almost
44 % in health services
(:func:`~investval.young_firms.failure_probability`):

.. code-block:: python

   >>> from investval.young_firms import failure_probability, load_firm_survival_rates
   >>> load_firm_survival_rates().loc[["Information", "Health services", "All firms"], [4, 7]]
   year                  4       7
   sector
   Information      0.3770  0.2478
   Health services  0.5537  0.4371
   All firms        0.4436  0.3118
   >>> round(failure_probability("Information", 5), 4)
   0.6876

Vitale Systems (question 6) is worth $700 million as a going concern, seven
times its book value; with a 40 % chance of failing within five years and
assets that would sell for 1.5 times book value, it is worth $480 million,
or $16 a share for 30 million shares:

.. code-block:: python

   >>> from investval.dcf import distress_adjusted_value
   >>> distress_adjusted_value(700.0, 1.5 * 100.0, 0.40) / 30.0
   16.0

Do not combine both treatments: if the cash flows already include the bad
scenarios, weighting by a probability of failure counts the risk twice.
And use a recent cash balance; a young firm burns cash fast.

Step 7: equity value per share
------------------------------

Subtract the debt (and preferred stock, if any) from the value of the firm,
then deal with the employee options, which are worth far more relative to
equity in a young firm than in a mature one. The book's choice is to value
all options, vested or not, with an option pricing model that allows for
dilution (:func:`~investval.options.dilution_adjusted_call`), subtract
them, and divide by the shares outstanding. Tesla's 13.805 million options
have an average strike of $8.59 and 6.06 years to run; with a $29 share
price and 71 % volatility they are worth $328 million:

.. code-block:: python

   >>> from investval.options import dilution_adjusted_call
   >>> per_option = dilution_adjusted_call(
   ...     29.0, 8.59, 6.06, 0.71, 0.035, n_shares=95.63, n_options=13.805
   ... )
   >>> round(13.805 * per_option, 1)
   327.6
   >>> round(res.value_per_share, 2)
   13.61

``options_approach="treasury_stock"`` (add the exercise proceeds and divide
by the fully diluted number of shares, with ``n_options`` and ``strike``)
and ``"fully_diluted"`` give the cruder estimates of chapter 16, $15.97 and
$14.89 here. A value of $13.61 against a price of $29 says the stock is
overvalued, if one accepts the assumptions.

Value drivers and estimation noise
==================================

Behind the dozens of inputs of Tesla's valuation, two drive the value: the
compounded revenue growth of the next ten years (45.24 % a year here,
``res.compounded_revenue_growth``) and the target margin.
:func:`~investval.young_firms.value_driver_grid` revalues the firm over a
grid; :func:`~investval.young_firms.implied_value_driver` finds the value of
a driver that justifies a price, which is useful even when the valuation is
noisy: it tells you what you have to believe to buy at the market price.

.. code-block:: python

   >>> from investval.young_firms import implied_value_driver, value_driver_grid
   >>> def by_margin(target_margin):
   ...     return fcff_revenue_driven(
   ...         117.0,
   ...         growth,
   ...         transition_path(-0.6928, target_margin, 10, gap_closed=1 / 3),
   ...         0.40,
   ...         cost_of_capital,
   ...         0.035,
   ...         **{**tesla, "stable_operating_margin": target_margin},
   ...     )
   >>> value_driver_grid(by_margin, {"target_margin": [0.08, 0.10, 0.12, 0.14]}).round(2)
   target_margin
   0.08     6.00
   0.10    13.61
   0.12    21.17
   0.14    28.72
   Name: value_per_share, dtype: float64
   >>> round(implied_value_driver(by_margin, 29.0, (0.10, 0.20)), 4)
   0.1407

The value rises by about $3.80 a share for each point of target margin, and
a margin of about 14 % justifies the $29 price, as the book finds. For
growth, :func:`~investval.young_firms.rescale_growth_path` scales the whole
revenue path to a given compounded rate (the book does not say how it
varied the path; scaling it is investval's choice):

.. code-block:: python

   >>> from investval.young_firms import rescale_growth_path
   >>> def by_growth(compounded_growth):
   ...     scaled = rescale_growth_path(growth, compounded_growth)
   ...     return fcff_revenue_driven(
   ...         117.0, scaled, margins, 0.40, cost_of_capital, 0.035, **tesla
   ...     )
   >>> round(implied_value_driver(by_growth, 29.0, (0.40, 0.60)), 4)
   0.5432

Compounded growth of about 54 % a year justifies the price, within the
book's 50-55 %.

The book is blunt about the noise in such valuations. It reflects the real
uncertainty about the firm's future, not a defect of the model, and the
analysts who replace the valuation with a price-to-sales comparison only
hide the same uncertainty. Its advice to investors: focus on the sustainable
margin and on survival rather than on quarterly earnings; be wary of profits
that rise because the firm cut research or other investment; diversify more
than usual, across firms and sectors, because the errors of individual
valuations then average out; and expect to be wrong on some firms.

Differences from the printed book
=================================

* The revenues of illustration 23.1 are computed from Tesla's unrounded
  2010 revenue of $116.744 million, not the printed $117 million.
* The margin path of illustration 23.2 closes a third of the gap to the
  target each year; the text does not state the rule.
* The tables from illustration 23.3 on (return on capital, free cash flows,
  the year-9 tax rate of 30.06 % in the cost of capital table, and the
  values of illustrations 23.5-23.6) were computed with a current margin of
  about -69.87 %, not the -69.28 % of illustration 23.2. From the printed
  inputs the firm is worth $1,739 million rather than $1,730 million;
  with $116.744 million and -69.87 % every printed return on capital and
  cash flow is reproduced to the last digit.
* The text says the debt ratio rises linearly to 35 % in year 10, which
  would give 16.28, 22.52 and 28.76 % in years 7-9; the table prints 11.60,
  14.20 and 19.40 %, and its cost of capital column follows the printed
  ratios.
* The terminal value formula prints :math:`(0.0625 - 0.35)` for
  :math:`(0.0625 - 0.035)`; the $7,158 million result is computed from
  operating income of $504.74 million, printed as $505 million.
* Illustration 23.6 prints $13.57 a share for :math:`(1620 - 328) / 95.63`,
  which is $13.51.
* The bars of figures 23.2 and 23.3 (about $15 a share at a 10 % margin) do
  not match the base case of $13.57; the statements of the text (about $4 a
  share per point of margin, about 14 % or 50-55 % growth to justify $29)
  are reproduced above.

See the book, ch. 23, for the full discussion.
