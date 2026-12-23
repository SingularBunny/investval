.. _ug-model-selection:

===========================================
Choosing the valuation approach and model
===========================================

The problem in valuation is not that there are too few models but that
there are too many, and they can give very different values for the same
asset. Choosing the right model matters as much as knowing how to use it,
and the model should fit the asset rather than the asset be bent to fit a
favourite model: there is no "best" model. Chapter 34 of the book closes
with rules for the choice, which investval turns into functions in
:mod:`investval.dcf`:

* :func:`~investval.dcf.choose_approach`: which of the four approaches to
  use;
* :func:`~investval.dcf.choose_dcf_model`: which discounted cash flow model;
* :func:`~investval.dcf.choose_multiple`: which multiple, against which
  comparables;
* :func:`~investval.dcf.choose_management_case`: whether to value the firm
  as it is run or under optimal management;
* :func:`~investval.dcf.valuation_signal`: what to make of a discounted cash
  flow value and a relative value that disagree.

These functions compute no values. Each returns a recommendation together
with its ``reasons``: one sentence per rule that fired, with the figure,
table or page of the book (page numbers of the Russian edition). Where it
recommends a model, it names the investval function to call next as a
public path, such as ``"investval.dcf.fcff_two_stage"``.
``print(result.summary())`` shows everything; Jupyter shows it as a table
followed by the reasons.

The four approaches
===================

Figure 34.1 of the book sorts valuation models into four families.

Asset-based valuation
    What the firm's assets are worth today: their *liquidation value*, what
    the market would pay for them if they were sold now, or their
    *replacement value*, what it would cost to rebuild them.
Discounted cash flow (DCF) valuation
    The present value of expected cash flows. Discounting the cash flows to
    equity investors (dividends, or free cash flows to equity, FCFE) at the
    cost of equity values the equity; discounting the cash flows to all
    investors (free cash flows to the firm, FCFF) at the cost of capital,
    or with the adjusted present value (APV) approach, values the whole
    firm. The models differ in their growth pattern (stable, two-stage,
    three-stage or n-stage) and in the earnings they start from (current or
    normalized).
Relative valuation
    The value implied by the prices of comparable assets: multiples of
    earnings, book value, revenue or a sector-specific variable, of the
    equity or of the whole firm, estimated from firms in the same sector or
    from regressions across the whole market.
Contingent claim valuation
    Option pricing models for assets that pay off only in some
    circumstances: the option to delay (a patent, undeveloped reserves),
    the option to expand (a young firm with a potentially large market,
    undeveloped land) and the option to liquidate that the equity investors
    of a troubled firm with a lot of debt hold.

Which approach to use
=====================

The choice depends partly on the asset and partly on the analyst.
:func:`~investval.dcf.choose_approach` lets six factors vote for the
approaches at their end of the book's scales (figures 34.2-34.7):

.. list-table::
   :header-rows: 1
   :widths: 26 44 30

   * - Factor (parameter)
     - Answer
     - Points to
   * - Marketability of the assets (``separable_assets``)
     - separable and marketable, as for mature firms, a real estate company
       or a closed-end fund (``True``); linked or intangible assets, such as
       a brand shared by several businesses, and growth assets (``False``)
     - liquidation or replacement value; the other approaches
   * - Cash flows (``cash_flows``)
     - now or soon (``"current"``); only if a contingency occurs
       (``"contingent"``); never (``"none"``)
     - DCF or relative; option pricing; relative only
   * - Uniqueness (``unique``)
     - unique (``True``); one of many similar assets with market prices
       (``False``)
     - DCF or option pricing; relative
   * - Horizon (``horizon``)
     - ``"very_short"``; ``"short"``; ``"medium"``; ``"long"``
     - liquidation; relative; relative or option pricing; DCF
   * - Reason for the valuation (``purpose``)
     - market-neutral, judged against other analysts (``"relative"``);
       taking a view on the market, judged on an absolute basis
       (``"intrinsic"``)
     - relative; DCF or option pricing
   * - Beliefs about markets (``market_view``)
     - right on average, wrong on individual assets
       (``"right_on_average"``); markets for real and financial assets can
       diverge (``"assets_diverge"``); markets make mistakes and correct
       them over time (``"corrects"``)
     - relative; liquidation; DCF or option pricing

A very short horizon treats the firm as if it stopped operating today and a
long one as a going concern that lasts forever, which is why DCF valuation
dominates acquisitions and relative valuation dominates equity research and
portfolio management. The approach with the most votes wins; ties go to
DCF, then relative valuation, then option pricing, then liquidation.

The answer about cash flows is a hard rule. An asset that will never
generate cash flows (an owner-occupied home, a collection of baseball
cards, art) can be valued only relative to similar assets. An asset that
generates cash flows only if something happens (a drug patent awaiting
approval, a promising technology, an undeveloped oil reserve) should be
valued as an option: probability-weighted discounted cash flows tend to
undervalue it.

The defaults describe a listed firm with cash flows, valued by a long-term
investor who believes markets correct their mistakes:

.. code-block:: python

   >>> from investval.dcf import choose_approach
   >>> choice = choose_approach()
   >>> choice.approach, choice.alternatives
   ('dcf', ('relative', 'option_pricing'))
   >>> choice.votes
   approach
   dcf               5
   relative          3
   option_pricing    3
   liquidation       0
   Name: votes, dtype: int64

An equity research analyst who covers a sector, is judged against other
analysts and takes the market as right on average needs multiples. A patent
goes to option pricing whatever the other answers, and ``functions`` lists
the investval entry points of the recommended approach; art has no
alternative to relative valuation:

.. code-block:: python

   >>> choose_approach(
   ...     horizon="short", purpose="relative", market_view="right_on_average"
   ... ).approach
   'relative'
   >>> patent = choose_approach(cash_flows="contingent", unique=True)
   >>> patent.approach
   'option_pricing'
   >>> patent.functions
   ('investval.options.option_to_delay', 'investval.options.option_to_expand',
    'investval.options.equity_as_call')
   >>> choose_approach(cash_flows="none", unique=True).alternatives
   ()

The book also shows how to borrow the strengths of one approach in the
other. A DCF valuation stays market-neutral if it uses the equity risk
premium implied by current prices (see :ref:`ug-rates`) and the margins and
betas of comparable firms; a relative valuation becomes as rigorous as a DCF
valuation if it controls for differences in fundamentals.

Choosing the discounted cash flow model
=======================================

With consistent assumptions about growth and leverage, valuing the firm and
subtracting its debt gives the same equity value as valuing the equity
directly. The choice between models is therefore pragmatic, and figure 34.8
of the book reduces it to three independent questions, which
:func:`~investval.dcf.choose_dcf_model` asks in turn.

1. **Can you estimate the cash flows?**

   * No: use a dividend discount model. Financial service firms are the
     typical case, since their debt is hard to define
     (``cash_flows_estimable=False``). Dividends are also the only cash flow
     to expect when buybacks are restricted and investors have no control
     over management (``dividends_only=True``).
   * Yes: is leverage stable?

     * Stable: value the equity with free cash flows to equity; with a
       stable debt ratio both approaches need much the same inputs.
     * Unstable (too much or too little debt, moving to a target ratio):
       value the firm with free cash flows to the firm and the cost of
       capital. This needs no forecast of interest and principal payments
       and is much less sensitive to errors in the changing leverage. If you
       prefer to forecast debt in dollars rather than as a ratio
       (``dollar_debt=True``), use the adjusted present value.

2. **Are current earnings positive and normal**, that is, in line with the
   firm's own history?

   * Yes: start from current earnings.
   * No: is the cause temporary (a cyclical downturn, one-off charges, a
     restructuring)?

     * Yes: replace current earnings with normalized earnings, from the
       firm's history or industry averages
       (:func:`~investval.accounting.normalized_earnings` removes one-time
       items).
     * No: is the firm likely to survive?

       * Yes: move its operating margins gradually back to healthy levels.
         Infrastructure firms and young firms, whose low earnings reflect
         investments that have not paid off yet, are valued the same way.
       * No: does the firm have a lot of debt? Yes: value the equity as an
         option to liquidate (see :ref:`ug-distressed-equity`); no:
         estimate the liquidation value.

3. **How fast is the firm growing?**

   * At or below the nominal growth rate of the economy, for which the
     risk-free rate is a proxy: a stable growth model. Stable growth can
     be negative.
   * Above it: do the firm's competitive advantages have a time limit?

     * Yes (legal barriers to entry such as patents or licences): growth
       drops abruptly when the barrier expires, so a two-stage model.
     * No (a brand, economies of scale): the advantages erode gradually as
       competitors enter. How fast depends on the nature of the advantage
       (a consumer brand lasts longer than a first-mover advantage), the
       competence of management and the ease of entry into the business.

   The book adds a rule of thumb on the momentum of growth: growth within
   8-10 % of the economy's growth (read as percentage points, and
   ``moderate_growth_margin=0.10`` by default) is moderate, and a two-stage
   model gives enough flexibility; faster growth needs a three-stage or
   n-stage model with a transition period. The function applies the time
   limit first and the momentum rule otherwise; with
   ``time_limited_advantage=None`` it decides on momentum alone.

The answers lead to these models:

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * - Cash flow
     - Stable growth
     - Two-stage
     - Three-stage
   * - dividends
     - :func:`~investval.dcf.ddm_gordon`
     - :func:`~investval.dcf.ddm_two_stage`
     - :func:`~investval.dcf.ddm_three_stage`
   * - FCFE
     - :func:`~investval.dcf.fcfe_stable`
     - :func:`~investval.dcf.fcfe_two_stage`
     - :func:`~investval.dcf.fcfe_three_stage`
   * - FCFF
     - :func:`~investval.dcf.fcff_stable`
     - :func:`~investval.dcf.fcff_two_stage`
     - :func:`~investval.dcf.fcff_three_stage`
   * - APV
     - :func:`~investval.dcf.apv`
     - :func:`~investval.dcf.apv`
     - :func:`~investval.dcf.apv`

The n-stage models (:func:`~investval.dcf.ddm_n_stage`,
:func:`~investval.dcf.fcfe_n_stage`, :func:`~investval.dcf.fcff_n_stage`)
replace the three-stage model when you want to forecast the transition year
by year. A firm valued as an option goes to
:func:`~investval.options.equity_as_call` and a firm valued at its
liquidation value to :func:`~investval.dcf.liquidation_value_book`; the
growth pattern is then ``None``. See :ref:`ug-ddm`, :ref:`ug-fcfe` and
:ref:`ug-terminal-value` for the models themselves.

Four profiles
-------------

A mature utility growing 3 % a year in an economy that grows 4 % a year in
nominal terms, with a stable debt ratio, needs a stable growth model of free
cash flows to equity; if regulation restricts buybacks and investors have no
say in what management does with the cash, a Gordon growth model of
dividends:

.. code-block:: python

   >>> from investval.dcf import choose_dcf_model
   >>> choose_dcf_model(growth=0.03, economy_growth=0.04).function
   'investval.dcf.fcfe_stable'
   >>> choose_dcf_model(growth=0.03, economy_growth=0.04, dividends_only=True).function
   'investval.dcf.ddm_gordon'

A drug firm growing 25 % a year behind its patents gets a two-stage model:
its high growth ends when the patents expire.

.. code-block:: python

   >>> drug = choose_dcf_model(
   ...     growth=0.25, economy_growth=0.04, time_limited_advantage=True
   ... )
   >>> drug.growth_pattern, drug.function
   ('two_stage', 'investval.dcf.fcfe_two_stage')

A young firm built on a brand, growing 40 % a year, still losing money and
moving towards a target debt ratio, needs a valuation of the firm with
margins rising over time and a long transition to stable growth. The
reasons say why:

.. code-block:: python

   >>> young = choose_dcf_model(
   ...     growth=0.40,
   ...     economy_growth=0.04,
   ...     stable_leverage=False,
   ...     earnings_positive_normal=False,
   ...     temporary=False,
   ...     survival_likely=True,
   ...     time_limited_advantage=False,
   ... )
   >>> young.cash_flow, young.earnings, young.growth_pattern
   ('fcff', 'restore_margins', 'three_stage')
   >>> young.function
   'investval.dcf.fcff_three_stage'
   >>> for reason in young.reasons:
   ...     print("-", reason)
   - Leverage will change (too much or too little debt, moving to an optimal
     or target ratio): value the firm with free cash flows to the firm and
     the cost of capital, which needs no forecast of interest and principal
     payments and is much less sensitive to errors in the change of leverage
     (fig. 34.8, pp. 1268-1269).
   - Earnings will stay low for long, but the firm is likely to survive:
     move its operating margins gradually to healthy levels and value it on
     the expected cash flows, as for infrastructure firms and young firms
     whose margins rise as their investments pay off (fig. 34.8,
     pp. 1271-1272).
   - Growth of 40 % exceeds the economy's 4 % by 36 percentage points, more
     than the 10 percentage points that count as moderate growth: high
     growth needs a longer transition to stable growth, a three-stage model,
     or an n-stage model such as investval.dcf.fcff_n_stage (p. 1272).
   - The competitive advantages have no time limit (a brand, economies of
     scale): they will erode gradually as competitors enter rather than
     vanish when a legal barrier expires (fig. 34.8, pp. 1272-1273).
   - How fast the firm's competitive advantages erode, and so how long its
     growth stays above the economy's, depends on the nature of the
     advantage (a consumer brand erodes more slowly than a first-mover
     advantage), the competence of management and the ease of entry into the
     business (p. 1273).

A distressed firm that will probably not survive and has a lot of debt: its
equity is worth something only as an option to liquidate.

.. code-block:: python

   >>> distressed = choose_dcf_model(
   ...     growth=-0.10,
   ...     economy_growth=0.04,
   ...     stable_leverage=False,
   ...     earnings_positive_normal=False,
   ...     temporary=False,
   ...     survival_likely=False,
   ...     high_debt=True,
   ... )
   >>> distressed.earnings, distressed.growth_pattern, distressed.function
   ('equity_as_option', None, 'investval.options.equity_as_call')

The follow-up questions about earnings are needed only on the branch the
firm takes; leaving out one that is needed raises an error naming it:

.. code-block:: python

   >>> choose_dcf_model(growth=0.05, economy_growth=0.04, earnings_positive_normal=False)
   Traceback (most recent call last):
   ...
   ValueError: temporary is required when earnings_positive_normal is False: ...

Choosing the multiple
=====================

Different multiples give different values, so the choice of multiple drives
a relative valuation. The book warns against two habits. The *cynical*
approach picks the multiple that serves your purpose, the one giving the
highest value when you sell and the lowest when you buy; guard against it by
taking part in choosing the multiple and the comparables, and by checking
what an alternative multiple gives. The *total* approach applies a dozen
multiples and reports the range (usually too wide to support any decision),
a simple average (which weights precise and imprecise multiples alike) or an
average weighted by precision. The book prefers the single *best* multiple,
found in one of three ways that should agree in an ideal world:

* from the fundamentals most correlated with value: current earnings track
  value much more closely for consumer product firms than for technology
  firms, so price-earnings ratios suit the former;
* statistically: regress each multiple on its fundamentals across the
  sector and use the one with the highest R-squared;
* by convention: the multiple most widely used in the sector, table 34.1 of
  the book:

.. list-table::
   :header-rows: 1
   :widths: 30 22 48

   * - Sector (``sector``)
     - Multiple
     - Why
   * - cyclical manufacturing (``"cyclical"``)
     - PE, relative PE
     - often with normalized earnings
   * - high technology, high growth (``"high_tech_growth"``)
     - PEG
     - big differences in growth make PE ratios hard to compare
   * - high growth, negative earnings (``"high_growth_negative_earnings"``)
     - PS, EV/Sales
     - assumes that future margins will be positive
   * - infrastructure (``"infrastructure"``)
     - EV/EBITDA
     - losses in the early years; reported earnings vary with the
       depreciation method
   * - real estate investment trusts (``"reit"``)
     - P/CF
     - restrictions on investment policy and large depreciation charges make
       cash flow a better measure than equity earnings
   * - financial services (``"financial_services"``)
     - PBV
     - book value is often marked to market
   * - retail (``"retail"``)
     - PS; EV/Sales
     - PS if leverage is similar across firms, the value of the firm to sales
       if it differs (``leverage_similar``)

:func:`~investval.dcf.choose_multiple` applies the table, or the
statistical approach when you pass the R-squared of your sector regressions
as a dict or a Series (see :ref:`ug-multiples`). The R-squared takes
precedence; when both are given the reasons say whether the conventional
multiple agrees, because a conventional multiple that does not reflect
fundamentals, as can happen in a sector in transition, is likely to
mislead.

.. code-block:: python

   >>> from investval.dcf import choose_multiple
   >>> choose_multiple(sector="retail").multiple
   'PS'
   >>> choose_multiple(sector="retail", leverage_similar=False).multiple
   'EV/Sales'
   >>> choice = choose_multiple(
   ...     sector="financial_services", r_squared={"PBV": 0.62, "PE": 0.35, "PS": 0.12}
   ... )
   >>> choice.multiple, choice.alternatives
   ('PBV', ('PE', 'PS'))

Sector or market
----------------

Most relative valuations compare a firm with its sector: given how the
market prices its peers, is it cheap or expensive? Use a narrow group of
comparables when you adjust for differences subjectively and a broad one
when a regression controls for them. Comparing the firm with the whole
market asks a wider question, and the answers can differ: a firm can be
cheap relative to its sector and expensive relative to the market when the
whole sector is mispriced. Pass ``comparables_scope="market"`` when the aim
is to find under- and overvalued stocks across the market, perhaps in
addition to a sector comparison.

When to use option pricing models
=================================

Option pricing models can show a premium over a DCF value, but the book
attaches three cautions (p. 1280 of the Russian edition), which
:func:`~investval.dcf.choose_approach` repeats in its reasons whenever it
recommends option pricing:

* **Use options sparingly**, where they make the biggest difference: small
  firms that get most of their value from option-like assets. Valuing
  patents as options makes more sense for a small biotechnology firm than
  for a giant such as Merck, which gets most of its value from the drugs it
  has already developed.
* **Opportunities are not always options.** A growth opportunity is a
  valuable option only when the firm has some exclusivity, from legal
  protection or a significant competitive advantage.
* **Do not count options twice.** If an oil company's expected growth is
  already higher because of its undeveloped reserves, adding their option
  value to the DCF value counts them twice.

The option models are described in :ref:`ug-real-options` and
:ref:`ug-distressed-equity`.

Status quo or optimal management
================================

A firm can be worth much more under optimal management than under its
existing managers. Which value to use depends on who is valuing the firm
(box on the status quo and optimal management, p. 1275):

* an acquirer that intends to change management values the firm under
  optimal management; how much of that value it pays depends on its
  bargaining power and on how long the change will take;
* a small investor cannot replace management and should value the firm as
  it is run, unless corporate governance is strong (hostile takeovers are
  common and bad managers are replaced quickly), in which case value can be
  expected to move to the optimal and a premium may be paid for the chance
  of a change;
* an institutional investor stands in between: it may not intend to take
  over the firm, but it can help bring the change about.

.. code-block:: python

   >>> from investval.dcf import choose_management_case
   >>> choose_management_case(investor="acquirer").case
   'optimal'
   >>> choose_management_case(investor="small_investor").case
   'status_quo'
   >>> choose_management_case(investor="small_investor", strong_governance=True).case
   'optimal'
   >>> choose_management_case(investor="institutional").case
   'between'

When DCF and relative valuation disagree
========================================

A firm can look undervalued by one approach and overvalued by the other
(box on p. 1279). In March 2000 the book's DCF valuation put Amazon at $30
a share while it traded at $70, yet next to other internet firms it looked
cheap: overvalued by DCF and undervalued relative to its peers, the usual
sign of a sector overvalued relative to its fundamentals. By March 2001 the
price had fallen to $15 while internet stocks as a whole had lost almost
90 %; now DCF said undervalued and relative valuation overvalued, the sign
of an undervalued sector. :func:`~investval.dcf.valuation_signal` reads the
two values against the price. The book prints no relative values, so the
example below assumes $80 for March 2000 and scales it with the sector's
fall, and keeps the DCF value at $30:

.. code-block:: python

   >>> from investval.dcf import valuation_signal
   >>> march_2000 = valuation_signal(price=70.0, dcf_value=30.0, relative_value=80.0)
   >>> march_2000.dcf_signal, march_2000.relative_signal, march_2000.sector_view
   ('overvalued', 'undervalued', 'overvalued')
   >>> march_2001 = valuation_signal(
   ...     price=15.0, dcf_value=30.0, relative_value=80.0 * (1 - 0.90)
   ... )
   >>> march_2001.dcf_signal, march_2001.relative_signal, march_2001.sector_view
   ('undervalued', 'overvalued', 'undervalued')
   >>> march_2001.buy
   False

The best buys are firms undervalued by both approaches: they gain from
market corrections over time, the way DCF valuation makes money, and across
firms.

.. code-block:: python

   >>> valuation_signal(price=40.0, dcf_value=55.0, relative_value=48.0).buy
   True

Differences from the printed book
=================================

* Figure 34.8 of the Russian edition prints "FCFE" under both "stable
  leverage" and "unstable leverage". The text (pp. 1268-1269) and the
  original edition send unstable leverage to the firm model (FCFF), and so
  does :func:`~investval.dcf.choose_dcf_model`.
* The same figure prints "estimate the liquidation value" under both
  answers to "does the firm have a lot of debt?". The text (p. 1271) and the
  original edition value the equity of a highly levered firm that will not
  survive as an option to liquidate.
* Figure 34.1 of the Russian edition lists free cash flows *to the firm*
  under the equity valuation models; the text (p. 1262) has free cash flows
  to equity.

See the book, ch. 34, "Overview and conclusion", for the full discussion.
