.. _ug-auctions:

==========================================
Buying at auction: the price is a variable
==========================================

.. note::

   *An addition to the book.* *Investment Valuation* values an asset as if
   it could be bought at a known price. This page and
   :mod:`investval.auctions` treat the price paid at an ascending auction
   as a random variable, following auction theory (V. Krishna, *Auction
   Theory*, 2nd ed., Academic Press, 2010, ch. 2,
   https://doi.org/10.1016/C2009-0-22474-3) and estimating its
   distribution from closed auctions.

Public land, municipal property, foreclosed homes and parking spaces are
often sold at English (ascending) auctions with a starting price. A buyer
who values a lot by discounted cash flows (:ref:`ug-property`) knows what
it is worth to them; what they will pay depends on who else turns up.
Ranking lots, or planning a budget, by their starting prices pretends that
every lot is bought at the start. It is not, and the error always goes the
same way: the plan promises more than it delivers.

Why the premium has two humps
=============================

In an English auction the price stops where the second-to-last bidder
drops out, and never below the start. A lot with a single bidder therefore
sells exactly at the start; a contested lot goes as far as the runner-up is
willing to follow, often tens of percent higher. The premium
:math:`P = C/S - 1` of the clearing price :math:`C` over the start
:math:`S` is a mixture: a point mass at zero, the share :math:`s` of
uncontested lots, plus a spread of positive premia,

.. math::

   P(P \le x) = s + (1 - s)\,F_+(x), \qquad x \ge 0 .

The mean premium belongs to neither hump: "on average 20 % over the start"
describes no lot that was actually sold. The questions a buyer asks have
answers in probabilities and quantiles instead.

Fitting the distribution
========================

:func:`~investval.auctions.premium_distribution` takes the start and final
prices of closed auctions. Forty auctions on eight days, five a day: 24
sold at the start and 16 went 5 % to 120 % above it, the contested lots
concentrated on some of the days:

.. code-block:: python

   >>> from investval import auctions
   >>> premia = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
   ...           0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]
   >>> contested_per_day = [0, 0, 1, 2, 2, 3, 4, 4]
   >>> day = [d for d in range(8) for _ in range(5)]
   >>> contested = [j < contested_per_day[d] for d in range(8) for j in range(5)]
   >>> next_premium = iter(premia)
   >>> start = [2_000_000.0] * 40
   >>> final = [2_000_000.0 * (1 + next(next_premium)) if c else 2_000_000.0
   ...          for c in contested]
   >>> dist = auctions.premium_distribution(start, final, groups=day)
   >>> dist.share_at_start, dist.share_above_start
   (0.6, 0.4)
   >>> round(dist.mean_premium, 3), round(dist.mean_premium_when_contested, 3)
   (0.199, 0.497)
   >>> dist.quantiles
   probability
   0.50    0.0
   0.80    0.4
   0.90    0.7
   0.95    0.9
   Name: premium, dtype: float64

Three lots in five sold at the start, so the median premium is zero; four in
five went for at most 40 % over it. Contested lots cost half as much again
as their start on average. Prices are rounded in practice, so premia up to
``tolerance=0.001`` count as zero. ``method="lognormal"`` fits a lognormal
distribution to the positive premia by maximum likelihood, which smooths
the quantiles and extends them beyond the largest observed premium.

The effective sample is the number of days
------------------------------------------

Lots auctioned on the same day share the seller, the crowd and the mood:
their outcomes are alike. Forty lots from eight days carry nearer eight
observations' worth of information than forty. Pass the day (or the
session) as ``groups``. The interval of the contested share is then
cluster-robust (A. C. Cameron and D. L. Miller, "A Practitioner's Guide to
Cluster-Robust Inference", *Journal of Human Resources* 50(2), 2015,
https://doi.org/10.3368/jhr.50.2.317). Here it is much wider than the
naive one, which treats the forty lots as independent:

.. code-block:: python

   >>> round(dist.share_above_start_lower, 2), round(dist.share_above_start_upper, 2)
   (0.13, 0.67)
   >>> naive = auctions.premium_distribution(start, final)
   >>> round(naive.share_above_start_lower, 2), round(naive.share_above_start_upper, 2)
   (0.24, 0.56)

The fit refuses (raises, or returns ``nan`` under the ``"nan"`` policy of
:func:`investval.set_config`) with fewer than 20 auctions or fewer than 5
groups. These are floors, not a standard; near them, read the results as
indicative. Auctions without a day form one group together, so undated
records cannot make the sample look broader than it is.

How likely is my bid enough?
============================

:func:`~investval.auctions.win_probability` scales the distribution to a
lot's start: the share of closed auctions whose price, relative to their
start, would not have beaten the bid. :func:`~investval.auctions.sufficient_bid`
inverts it: the smallest bid that would have won in a given share of
closed auctions (the inverse of the empirical distribution, type 1 of R. J.
Hyndman and Y. Fan, "Sample Quantiles in Statistical Packages", *The
American Statistician* 50(4), 1996,
https://doi.org/10.1080/00031305.1996.10473566):

.. code-block:: python

   >>> auctions.win_probability([1.0e6, 1.2e6, 1.5e6], 1.0e6, dist)
   array([0.6 , 0.7 , 0.85])
   >>> auctions.sufficient_bid(1.0e6, dist)
   1400000.0
   >>> auctions.sufficient_bid(1.0e6, dist, probability=0.9)
   1700000.0

Both take arrays and pandas objects and broadcast, so a column of starting
prices gives a column of answers.

What buying at auction is worth
===============================

A buyer to whom a lot is worth :math:`V` - its discounted cash flow value,
or the reservation price of :func:`investval.real_estate.reservation_price`
- and who will pay at most :math:`m` wins when :math:`C \le m`, pays
:math:`C` and earns :math:`V - C`:

.. math::

   E[\text{NPV}] = E\big[(V - C)\,\mathbf 1\{C \le m\}\big]
   = W(m)\,\big(V - E[C \mid C \le m]\big),

with :math:`W(m)` the win probability.
:func:`~investval.auctions.expected_auction_npv` computes it and
:func:`~investval.auctions.expected_purchase_price` the expected price of
the lots won. The NPV at the start, :math:`V - S`, overstates it twice:
contested lots cost more than the start, and lots that go above :math:`m`
are lost. Three lots, worth 1.6, 3.65 and 2.0 million, starting at 1.0, 3.0
and 1.5 million:

.. code-block:: python

   >>> import pandas as pd
   >>> lots = pd.DataFrame(
   ...     {"start": [1.0e6, 3.0e6, 1.5e6], "value": [1.6e6, 3.65e6, 2.0e6]},
   ...     index=["A", "B", "C"],
   ... )
   >>> at_start = lots["value"] - lots["start"]
   >>> expected = auctions.expected_auction_npv(
   ...     lots["value"], lots["start"], dist, max_price=lots["value"]
   ... )
   >>> pd.DataFrame({"at start": at_start, "expected": expected.round()})
      at start  expected
   A  600000.0  441250.0
   B  650000.0  417500.0
   C  500000.0  335625.0
   >>> round(float(at_start.sum() / expected.sum()), 2)
   1.47

The plan by starting prices promises 47 % more than bidding delivers on
average, and it ranks the lots wrongly: B looks best at the start but its
thin margin (22 % over the start, against 60 % for A) is eaten by
competition more often. The overstatement is not a matter of noisy
valuations - the values here are exact - but of the price.

Where to stop bidding
---------------------

For a single lot the expectation is largest at :math:`m = V`: stay in until
the price reaches the value. That is the weakly dominant strategy of an
English auction (Krishna, ch. 2), and paying a cent more loses money on
the lots it wins. Stopping at the start earns less here (360,000 instead of
441,250 for lot A):

.. code-block:: python

   >>> round(auctions.expected_auction_npv(1.6e6, 1.0e6, dist, max_price=1.0e6))
   360000

With a budget and many similar lots the picture changes. Money not spent
on a lost lot buys the next one on the list, so the value to bid up to is
the lot's value *less* what the money would earn on the next-best lot.
When close substitutes are plentiful that difference is small and a low
ceiling pays; when the lot is unique (one flat in one building) losing it
costs its whole NPV and the ceiling should be the value.

Pitfalls
========

* **The prices were set without you.** The winner of each closed auction
  was willing to pay at least what they paid, and the sole bidder on an
  uncontested lot would have bid against a newcomer. Win probabilities are
  therefore an upper bound and expected prices a lower bound; the
  overstatement of :math:`V - S` is at least what is shown. Uninformed
  bidders overpay at real-estate auctions, too (O. Ashenfelter and D.
  Genesove, "Testing for Price Anomalies in Real Estate Auctions", NBER
  Working Paper 4036, 1992, https://doi.org/10.3386/w4036): a high premium
  does not prove the start was too low.
* **Only sold lots have a final price.** Failed auctions are missing, so
  the distribution describes lots that sold - the right condition for "what
  will I pay if I win", the wrong one for "how many lots sell".
* **One distribution for all lots** assumes the premium does not depend on
  the lot. Whether it rises or falls with price can be checked with a
  ratio study, taking the start as the assessed value and the final price
  as the sale price
  (:func:`investval.ratio_study.price_related_bias`). Split the sample by
  segment only when each segment still has enough days.
* **Do not plan with the mean premium for one lot.** It is the right input
  for a budget over many lots (:func:`~investval.auctions.expected_purchase_price`)
  and the wrong one for a single lot, whose price is either the start or
  well above it.
