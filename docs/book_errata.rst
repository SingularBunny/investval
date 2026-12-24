.. _book-errata:

=====================================================
Differences from the printed numbers of the book
=====================================================

The test suite of investval reproduces the worked illustrations of
*Investment Valuation* (3rd ed., 2012) from the inputs printed in the book.
Most results match to the last printed digit. Where they do not, the cause
is one of three things, and this page lists every case found, so that a
reader who checks a result against the book knows which number to trust:

**Rounding.**
    The book carries rounded intermediate results forward (a beta rounded to
    two decimals, a present value to whole dollars). investval computes with
    full precision, so the last digit can differ. The tests then use a
    tolerance of at most 0.5 % and say why.
**Misprints and slips.**
    An arithmetic slip, a misread number, a sign lost in printing. The tests
    assert the value computed exactly from the book's inputs, and a comment
    records the printed value.
**Errors in a formula as printed.**
    A formula whose printed form contradicts the book's own worked example
    or the published source. investval follows the version that the
    example (or the source) supports and says so in the docstring.

Page numbers refer to the Russian edition (*Investitsionnaya otsenka*,
Alpina Publisher, 2025), which the project used. Many of the slips may be
the translation's; the English original was not checked. Each entry is
covered by a test that cites the page.

.. contents:: Chapters
   :local:
   :depth: 1

Chapters 3, 9 and 10: financial statements, earnings and cash flows
====================================================================

.. list-table::
   :header-rows: 1
   :widths: 9 25 20 20 26

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 82
     - ROC decomposition
     - "after-tax operating income"
     - after-tax operating *margin*
     - translation; the formula is the margin times capital turnover
   * - 83
     - definition of ROC
     - glossed as return on equity
     - return on capital
     - translation
   * - 83
     - illustration 3.5
     - "book tax rate"
     - book *interest* rate
     - translation
   * - 83
     - illustration 3.5, Home Depot ROE
     - 22.33 %
     - 22.32 %
     - rounding: the book used unrounded components
   * - 336
     - illustration 9.1
     - tax rate "40 %"
     - 34 %
     - the figures of the illustration give 34 %
   * - 340-341
     - illustration 9.2, Amgen
     - 21 985 + 11 948 = 33 843; ROC 20.48 %
     - 33 933; ROC 20.42 %
     - addition slip
   * - 341
     - illustration 9.2, first row
     - labelled "доходность капитала"
     - return on equity
     - translation
   * - 345-346
     - illustration 9.5, Gap leases
     - 741.40 a year; total 4202
     - the computation uses 741.50; total 4208
     - inconsistent rounding
   * - 355-356
     - illustration 9.6, Xerox
     - average 212
     - 212.33 (the value used)
     - rounding in print only
   * - 365-367
     - illustration 10.1, Convoy, approach 2
     - current-year column
     - differs from approach 1
     - the column is copied from approach 1
   * - 367
     - illustration 10.1
     - "/1,095"
     - divided by :math:`1.09^5`
     - typesetting of the exponent
   * - 368
     - illustration 10.2, Tesla, years 2-6
     - operating income
     - the values implied by the NOL column and the text
     - the printed row contradicts the rest of the table; tests use the
       implied values. Year 9: 290 and 31.44 % against 289 and 31.40 %
       printed (rounding)
   * - 370
     - illustration 10.3
     - 1060.5 − 592.9 = 468.6
     - 467.6
     - subtraction slip
   * - 374
     - illustration 10.4
     - 21 166, giving 8382
     - 21 666 (the table average), giving 8882
     - transposed digits
   * - 377
     - illustration 10.6, Cisco
     - amortisation 484.99
     - 484.60 (the value in the total)
     - inconsistent figure
   * - 381-383
     - illustration 10.8, Gap working capital
     - inventory 1902
     - 1904
     - misprint
   * - 384
     - negative working capital example
     - 1212; −0.63
     - 1210; −3.63
     - misprints
   * - various
     - years in the text; caption of figure 10.1
     - 1988, 2008; "2001"
     - 1998
     - misprints

Chapters 4, 6 and 7: risk, market efficiency, rates and premiums
================================================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 121
     - power-law tails
     - Y = α^k
     - a tail with a negative exponent
     - the variable is missing; investval implements the power law with a
       negative exponent, which reproduces the 6 / 24 / 96 years example
   * - 121
     - normal tails
     - 740 years
     - 740.8 years
     - truncation
   * - 131
     - table 4.2
     - FFO/debt repeated in the row of free operating cash flow/debt;
       "discretionary" translated as "discounted"
     - S&P definitions
     - table and translation slips
   * - 139
     - review questions 14 and 15
     - values in hundreds of millions; "12"
     - millions; probably 1.2
     - misprints
   * - 181
     - event studies
     - the standard error printed as a variance; critical value 2.55
     - :math:`s/\sqrt{N}`; 2.576
     - formula and rounding slips
   * - 182
     - abnormal return under the CAPM
     - :math:`R_f + \beta R_m`
     - :math:`R_f + \beta (R_m - R_f)`
     - formula slip
   * - 182
     - illustration 6.1
     - t-statistics
     - cannot be recomputed without firm data; they stay positive on days
       with negative average returns
     - not reproducible; tests check the cumulative column only
   * - 185
     - illustration 6.2, "1988-1992" column
     - averages of the annual columns
     - neither the arithmetic nor the geometric mean
     - inconsistent table; tests reproduce the ranking
   * - 190
     - Roll's bid-ask spread
     - :math:`-\sqrt{2\,cov}`
     - :math:`2\sqrt{-cov}`
     - formula slip
   * - 234
     - India's local-currency rating
     - Ba2 (text)
     - Ba1 (table 7.5 and its 2.40 % spread)
     - inconsistency
   * - 236
     - Thai forward rate footnote
     - "39.95 %"; 9.04 % and 10.04 %
     - an exchange rate of 39.95; 9.05 % and 10.05 %
     - misprint; truncation
   * - 236
     - Indonesian example
     - "cost of capital"
     - risk-free rate
     - translation
   * - 243
     - table 7.4
     - period 1970-2010
     - 1900-2010 (the standard errors are :math:`\sigma / \sqrt{111}`)
     - misprint
   * - 250-251
     - relative standard deviation
     - :math:`\sigma_{US} / \sigma_{country}`
     - :math:`\sigma_{country} / \sigma_{US}`, as in the book's example
     - formula inverted
   * - 256-257
     - implied premium of the S&P 500, January 2011
     - year-1 cash flow 57.72
     - 57.71
     - rounding
   * - 259-260
     - regression of the implied premium
     - slope 0.2903 in the equation, 0.149 in the footnote
     - 0.2903 (the default; the slope is a parameter)
     - inconsistency
   * - 260
     - box on the premium to use
     - 4.31 % "at the end of 2000"
     - end of 2010
     - misprint

Chapter 8: risk parameters and the cost of financing
====================================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 271
     - regression intercept
     - "on the x-axis"
     - on the y-axis
     - translation
   * - 274
     - illustration 8.1, annualised alpha
     - :math:`(1 - 0.0036)^{12} - 1`; "intercept: :math:`R_f(1-\beta)`"
     - :math:`(1 + 0.0036)^{12} - 1`; intercept :math:`- R_f(1-\beta)`
     - sign slips
   * - 274
     - illustration 8.1, Jensen's alpha
     - 4.41 %
     - 4.41 % only from the rounded monthly alpha of 0.36 %
     - rounding (the test feeds 0.36 %)
   * - 287
     - footnote, beta without taxes
     - :math:`\beta_L = \beta_u (1 + (1 - t) D/E)`
     - :math:`\beta_L = \beta_u (1 + D/E)`
     - a stray :math:`(1 - t)`
   * - 288
     - Boeing leverage table
     - relevered betas
     - computed from the unrounded unlevered beta 0.5086
     - rounding
   * - 294-296
     - illustration 8.4, Vans
     - 0.5081; 0.4981; "31,6 %" (p. 295)
     - from the unrounded average 0.7905; 0.4982; 31.16 %
     - rounding; misprint
   * - 311
     - Boeing's cost of debt
     - 1 %, "the AA spread of table 8.2"
     - table 8.2 gives 0.65 % for AA
     - inconsistency; tests use the 1 % of the example
   * - 314
     - illustration 8.13, Ford preferred stock
     - the 5 % premium
     - dropped from the computation
     - omission
   * - 314
     - illustration 8.14, MGM convertible
     - debt $916 million, equity $372 million (0.818 × 1120)
     - debt $940 million, equity $348 million (0.818 × 1150)
     - wrong issue price in the product; tests assert the correct split
   * - 316
     - present value of lease commitments, year 2
     - 146.83
     - 148.63 (the total confirms it)
     - transposed digits
   * - 321
     - Embraer
     - cash 4437; weights 112.57 % and −12.57 %; "0,75 %"
     - net debt −1422 is used (2915 − 4437 would be −1522); weights
       truncated; 7.57 %
     - inconsistent figures; misprint

Chapter 5 and chapters 28-30: options and real options
======================================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 148-149
     - illustration 5.1
     - $13.21
     - $13.17
     - rounded intermediates
   * - 154
     - dividend-adjusted call
     - $1.81
     - $1.87
     - misprint
   * - 155
     - illustration 5.3
     - :math:`d_1 = 0.2551`; $2.86
     - 0.2548; $2.854
     - computation slip
   * - 157
     - dividends in Black-Scholes
     - the strike is reduced by the dividends
     - the price is reduced, as in the illustration
     - text contradicts the illustration; investval follows the
       illustration
   * - 159
     - binomial parameters
     - "dt = number of periods per year"
     - dt = 1 / number of periods (as on p. 1082)
     - slip
   * - 160-161
     - illustration 5.6, Avatek warrants
     - adjusted price 0.3544
     - 0.3582 = (0.38 × 19.637 + 0.12 × 1.8) / 21.437
     - arithmetic slip; the warrant value of $0.12 is unaffected
   * - 165
     - cross-reference
     - "chapter 30"
     - chapter 29
     - misprint
   * - 1079
     - present value at a 20 % discount rate
     - $29.1 million
     - $29.9 million
     - misprint
   * - 1082-1083
     - illustration 28.1 and figure 28.2
     - binomial value 1.02
     - matched with 1000 steps, not with the five-step tree of figure 28.2
     - unstated settings; tests use the printed tree
   * - 1085-1089
     - illustration 28.2, Avonex
     - :math:`d_2 = -0.8512`; y = 5.89 %; time premium 907 − 507
     - −0.8152; 5.88 %; 907 − 547
     - transposed digits; rounding; misprint
   * - 1085, 1093, 1095
     - binomial footnotes (Avonex 915, reserve 99.15, Gulf 13.73 billion)
     - values
     - not reproducible: the number of steps and the dividend treatment are
       not stated
     - not tested against the printed values
   * - 1092
     - illustration 28.4
     - development cost "$600 000"
     - $600 million
     - misprint
   * - 1116
     - illustration 29.2, footnote
     - :math:`d_1 = 0.0171`
     - −0.0171 (the printed :math:`d_2 = -1.1351` agrees with it)
     - lost sign
   * - 1118
     - illustration 29.3
     - standard deviation 22.36 %; value 0.02277
     - 22.37 %; the value uses unrounded inputs
     - rounding
   * - 1122-1123
     - illustration 29.4, binomial value 46.44
     - 46.44
     - matched only with the yield rounded to 3.33 %
     - rounding
   * - 1139-1140
     - illustration 30.5, Eurotunnel
     - £116 million; S = 2312
     - £115 million; the computation uses 2278
     - inconsistent figure
   * - 1145
     - merger of two firms
     - 207.58
     - matched only with the volatility rounded to 40 %
     - rounding

Chapters 11-14: growth, terminal value, dividend and FCFE models
================================================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 393
     - GE log-linear regression
     - "0.0952 EPS"; years numbered −1, −2, ...; R²; t = 11.07
     - time t = 1, 2, ...; the printed R² is the adjusted one; t = 11.70
     - formula and transposition slips
   * - 395
     - Aracruz
     - 192 %
     - 197 %
     - misprint
   * - 397
     - quarterly earnings models (Griffin-Watts, Brown-Rozeff)
     - signs and missing terms
     - the published forms
     - formula slips; investval follows the original papers
   * - 416-417
     - illustration 11.9, Tata Motors, aggregate column
     - 83.53 %
     - 92.68 % (the pooled rate of its years)
     - inconsistent table
   * - 420
     - growth with a changing return on capital
     - efficiency term over :math:`ROC_t`
     - over :math:`ROC_{t-1}`, as in the book's example
     - formula slip
   * - 421-428
     - target-margin convergence (LinkedIn, Tesla)
     - garbled footnote
     - closing a fixed fraction of the gap each year (½, ⅓), which matches
       the tables
     - reconstructed
   * - 448
     - Alloy Mills
     - $2075 million
     - $1825 million, from the book's own expression
     - arithmetic slip
   * - 466
     - illustration 13.1, Consolidated Edison
     - $57.46
     - $57.44
     - rounding
   * - 468
     - illustration 13.2, Total
     - (0.082 − 0.2)
     - (0.082 − 0.02)
     - misprint
   * - 476
     - illustration 13.5, S&P 500
     - cost of equity 8.5 %
     - the printed values need 8.29 %
     - inconsistency
   * - 480
     - Vodafone
     - dividend 16.1p in the text
     - the computation uses 9.8p
     - inconsistency
   * - 484
     - Coca-Cola, two-stage DDM
     - present value of dividends $20.89
     - $24.08 (the sum of its table)
     - addition slip
   * - 498
     - FCFE with preferred stock
     - new preferred issues subtracted
     - added, as financing (``net_borrowing``)
     - sign slip
   * - 498-499
     - illustration 14.1, Disney, 2001 net income
     - 158 (first table)
     - −158 (the second table and the FCFE of −586)
     - lost sign
   * - 507-508
     - illustration 14.2, Volkswagen
     - reinvestment rate 20.41 %; value 61 392
     - 20.41 % omits the 40 % debt financing; 61 390
     - inconsistency; rounding
   * - 518
     - illustration 14.5, Tsingtao, growth with a changing ROE
     - 44.91 %
     - 51.78 % with the "1 +" of the efficiency term
     - the printed computation drops "1 +"; tests feed 44.91 % and document
       both
   * - 518-519
     - illustration 14.5, Tsingtao, FCFE of year 7
     - +83.35
     - −83.35 (its present value, −32.02, is negative)
     - lost sign
   * - 526
     - illustration 14.6, Coca-Cola, sum of present values
     - $82 285 million
     - $82 585 million (the sum of its table)
     - addition slip
   * - 511-514
     - Nestlé tables; Tata 2006
     - printed totals
     - within 0.5 %
     - rounded inputs

Chapters 15, 16 and 34: firm valuation, value per share, choosing the model
===========================================================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 539
     - 15.1 Telesp, ROC
     - cash 12 277
     - 2 277
     - misprint
   * - 539
     - 15.1, reinvestment rate
     - 34.82 %
     - 34.83 %
     - truncation
   * - 540
     - 15.1, operating assets
     - 25 901
     - 25 895
     - unrounded inputs
   * - 541
     - box on circular reasoning
     - 21 946
     - 21 941
     - unrounded inputs
   * - 544
     - 15.2 Target, year-1 reinvestment
     - 1149
     - 1450
     - misprint
   * - 544
     - 15.2, year 4 EBIT(1−t), FCFF; year-5 reinvestment
     - 4113, 2468; 1715
     - 4112, 2467; 1716
     - rounding
   * - 544
     - 15.2, equity
     - 40 636
     - 40 635
     - rounding
   * - 545
     - comparison table
     - 40 633
     - 40 635
     - inconsistent
   * - 546
     - fig. 15.1 Amgen, terminal value
     - 105 950
     - 106 004
     - label misprint
   * - 549
     - 15.4 Gerdau, $EBIT(1−t)
     - 8335/2.60
     - 8355/2.60
     - misprint
   * - 549
     - 15.4, $ terminal value
     - 38 096
     - 38 128
     - unrounded rates
   * - 549
     - 15.4, cash
     - 2404 (text), 2403 (formula)
     - one figure
     - inconsistent
   * - 550
     - 15.4, stable WACC in R$
     - 11.89 %
     - 11.88 %
     - rounding
   * - 550
     - 15.4, R$ terminal value
     - 96 230
     - 98 913
     - other inputs
   * - 550
     - 15.4, per-share divisor
     - 449.82
     - 1681.12
     - misprint
   * - 553
     - box on equal equity values
     - EBIT 167.67; weights 700/1000, 300/1000
     - 166.67; 600/1000, 400/1000
     - misprints
   * - 558
     - 15.5 J. Crew
     - (0.085 − 0.0355) − 1
     - 0.085 − 0.035
     - misprint
   * - 561
     - 15.6, value at 0 %
     - 4717
     - 4711
     - misprint
   * - 562
     - 15.6, growth
     - 0,6
     - 0.06
     - misprint
   * - 571
     - 15.7 Disney, debt beta at 60 %
     - 0.00
     - 0.15
     - misprint
   * - 572
     - 15.7, annual saving
     - 117.14
     - 117.56
     - arithmetic
   * - 573-574
     - 15.7, its PV
     - 1763
     - 1770.5
     - follows
   * - 574
     - 15.7 summary, rating at 40 %
     - A−
     - A
     - misprint
   * - 578
     - 15.8, ratings 30/60/70 %
     - A+, B, CCC
     - AA, BBB, B−
     - inconsistent with 15.7
   * - 578
     - 15.8, bankruptcy cost at 80 %
     - 10 938
     - 10 983
     - transposition
   * - 605
     - 16.6, LatinWorks stake
     - 55
     - 55.54
     - truncation
   * - 607
     - 16.7, Tata Steel
     - 13 527
     - 13 571.7
     - transposition
   * - 620
     - 16.9 Cisco
     - 2165; 20.10
     - 2164.3; 20.11
     - rf not printed; truncation
   * - 620
     - 16.9, iterated
     - 2637, 20.00
     - 3487.5, 19.87
     - inconsistent
   * - 624
     - 16.10 Adris
     - 9616, 6748 mln shares
     - 9.616, 6.748 mln
     - units
   * - 1274
     - fig. 34.8, unstable leverage
     - FCFE
     - FCFF
     - misprint
   * - 1274
     - fig. 34.8, high debt "Да"
     - liquidation value
     - option to liquidate
     - misprint

Chapters 17-20: relative valuation
==================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 644
     - 17.1 PEG of Corby
     - 2.16
     - 2.17
     - unrounded inputs
   * - 646
     - 17.2 intercept
     - 20.87
     - 20.88
     - unrounded data
   * - 646
     - 17.2 PE of Coca-Cola
     - 32.9
     - 32.97
     - truncated
   * - 654
     - table 18.1 vs "capped at 200" (pp. 653-654)
     - maximum 11 270
     - at most 200
     - text contradicts table
   * - 663
     - 18.4 S&P EP, PE
     - 0.0481, 20.77
     - 0.0371, 26.92
     - T-bill rate in spread term
   * - 665
     - 18.6 t of 10-year rate
     - 1.41
     - 1.42
     - truncated
   * - 667
     - 18.7 PE of Turkey
     - 13.354
     - 13.343
     - unrounded coefficients
   * - 674
     - 18.9 PE of P&G
     - 22.50
     - 9.46
     - intercept sign; beta, payout coefficients swapped
   * - 678
     - table 18.3 vs "set at 10" (footnote p. 677)
     - sd 73.21
     - impossible under the cap
     - text contradicts table
   * - 679
     - 18.10 PEG formula
     - divides by 0.25
     - by 25
     - units
   * - 685
     - 18.11 sd coefficient
     - −3.38
     - −3.75
     - misprint
   * - 685
     - 18.11 PEG of Hansen
     - 1.01
     - 0.78
     - follows from −3.38
   * - 685
     - 18.11 averages of growth, sd
     - 13.00, 33.00
     - 12.60, 33.30
     - misprint
   * - 687
     - Ford relative PE in text
     - 0.24
     - 0.41
     - text contradicts table 18.12
   * - 688
     - 18.12 Renault, GM
     - 0.21, 0.30
     - 0.20, 0.29
     - unrounded PEs
   * - 692
     - EV definition
     - −debt
     - +debt
     - sign
   * - 693
     - 18.14 parent-only
     - 5.7
     - 4.97
     - arithmetic
   * - 693
     - 18.14 proportional
     - 4.37
     - 4.58
     - inconsistent numerator
   * - 694
     - 18.14 consolidated adjusted
     - 4.21
     - 4.40
     - drops subsidiary debt, minority stake
   * - 700
     - 18.16 slopes tax, D&A
     - −7.2, −8.08
     - −8.07, −7.19
     - labels swapped
   * - 700
     - 18.16 R²
     - 30 %
     - 35.1 %
     - adjusted R² printed
   * - 700
     - 18.16 Birmingham Steel
     - 4.45
     - 4.91
     - swapped slopes
   * - 701
     - EV/EBIT box
     - (1 М RIR)
     - (1 − RIR)
     - typesetting
   * - 713
     - 19.1 payout 4468/7968
     - 55.82 %
     - 56.07 %
     - misprint
   * - 716
     - FCFE PBV, first denominator
     - k_e,hg
     - k_e,hg − g
     - misprint
   * - 717
     - 19.4 potential payout
     - 1 − FCFE/NI
     - FCFE/NI
     - misprint
   * - 726
     - 19.6 average PBV
     - 2.30
     - 2.29
     - unrounded data
   * - 726
     - 19.6 matrix reading
     - none overvalued
     - UCL, XOM overvalued
     - not reproducible
   * - 726
     - 19.6 PBV on ROE
     - 1.043 + 10.24 ROE
     - 1.040 + 10.257 ROE
     - unrounded data
   * - 727
     - 19.6 PBV on ROE, sd
     - 2.21 + 8.22 ROE
     - 2.203 + 8.239 ROE
     - unrounded data
   * - 727
     - 19.6 Crown Central
     - «Пренебрежимо малое число»
     - not meaningful
     - translation
   * - 728
     - PBV regressions 1987-91
     - coefficients ×100
     - first-edition values
     - translation
   * - 730
     - 19.7 price
     - $68.64
     - $68.645
     - truncated
   * - 758
     - 20.2 terminal discount
     - 1.10^10
     - 1.085^10
     - misprint
   * - 760
     - 20.3 first denominator
     - 0.09 − 0.10
     - 0.0803 − 0.096
     - misprint
   * - 760
     - 20.3 sales to capital
     - 35 119/31 169
     - 35 119/31 679
     - misprint
   * - 760
     - 20.3 margin
     - 8449/35 119
     - 8449 × 0.6/35 119
     - tax factor missing
   * - 761
     - 20.3 EV 35 119 × 3.51
     - 123 197
     - 123 268
     - unrounded multiple 3.508 used
   * - 763
     - 20.4 stable term
     - 1.03
     - 1.08
     - misprint
   * - 765
     - 20.5 low-margin stable payout
     - 0.05
     - 0.50
     - misprint
   * - 766
     - 20.6 PS, equity, change
     - 0.56, $5812.63, "almost 20 %"
     - 0.514, $5319.98, +7 %
     - old margin 2.73 % used
   * - 768
     - 20.7 stable growth
     - 6 % in text
     - 8 % in formulas
     - text contradicts formulas
   * - 769
     - 20.7 brand value
     - $3.95 bn
     - $3.96 bn
     - rounded multiples
   * - 778
     - 20.12 Amazon
     - ln(1.92)
     - ln(1920)
     - units
   * - 781
     - 20.13 PS, May 2011
     - 0.126 × 0.273 = 0.34
     - 0.126 × 2.73 = 0.648
     - units
   * - 785
     - Tesla, second approach
     - $19.51 m
     - $1951 m
     - misprint
   * - 791
     - 20.15 firm value
     - $301.87 m
     - $301.88 m
     - sum of rounded parts
   * - 792
     - reference to Golive
     - 20.13
     - 20.15
     - typo

Chapters 21-24: financial service, distressed, young and private firms
======================================================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 810
     - 21.1 implied ROE
     - 7.27 %
     - 6.75 % = 3.5 %/(1 − 0.4813)
     - payout used for retention
   * - 810
     - 21.1 payout
     - (1 − 3.5 %)/9.5 %
     - 1 − 3.5 %/9.5 %
     - parenthesis
   * - 811
     - 21.1 value
     - 729 pence
     - 815 pence
     - arithmetic
   * - 811
     - 21.2 ROE
     - 19.72 % (205/1,042)
     - 19.67 %
     - rounded inputs
   * - 812-813
     - 21.2 price, value
     - 809.18 / 243.55
     - 809.12 / 243.53
     - EPS rounded
   * - 817
     - 21.3 TV
     - 3,807(1.03)(0.6875)/0.066 = 39,728
     - expression gives 40,846; 39,728 is the model's
     - expression ≠ number
   * - 817
     - 21.3 assets, NI
     - 325,398; 338,414; 3,302
     - 325,397.3; 338,413.2; 3,301.45
     - last digit
   * - 821
     - 21.4 PV excess returns
     - $7,880m
     - $7,840m
     - typo
   * - 826
     - 21.5 Aon PE
     - β 2.91
     - β 0.61
     - CNO's beta copied
   * - 826
     - 21.6
     - "average beta"
     - average PE
     - wording
   * - 828
     - fig. 21.1 text
     - SUSQ, BXS negative ROE
     - ≈1-2 %
     - text vs figure
   * - 830
     - 21.7
     - 55 banks
     - 54
     - miscount
   * - 830
     - 21.7 growth coefficient
     - 0.40
     - 0.43
     - probable misprint
   * - 846
     - 22.1 reinvestment
     - 5693(1.05)(0.6831)
     - × (1 − 0.44)
     - omission
   * - 847
     - 22.1
     - «оборотных активов»
     - operating assets
     - translation
   * - 849
     - 22.2
     - $5447.78
     - $547.78
     - typo
   * - 851
     - 22.3 "1998-2008"
     - 1306.9 bn, 7.33 %
     - include 2009
     - period mislabelled
   * - 852
     - 22.3
     - 0.2046
     - 0.2946
     - typo
   * - 855
     - 22.4 cost of equity
     - 10.4 %
     - 10.24 %
     - typo
   * - 855
     - 22.4 TV
     - 0.087
     - 0.0887
     - typo
   * - 855
     - 22.4 FCFF yr 4
     - blank
     - 30
     - omission
   * - 855
     - 22.4 EBIT
     - 644 … 1063
     - 640.2 … 965.4
     - grown at ROC
   * - 855
     - 22.4
     - 27.11 %
     - 27.12 %
     - truncation
   * - 856
     - 22.4 market cap
     - 2149
     - 3749
     - book equity quoted
   * - 857
     - 22.5 shares
     - 4961.63m
     - 4941.63m
     - typo
   * - 862
     - 22.6 ROC
     - 5.33 %
     - 4.87 %
     - inconsistent inputs
   * - 864
     - 22.7
     - "cost of capital" 27.20 %
     - cost of equity
     - label
   * - 864
     - 22.7
     - "pre-tax" kd
     - after-tax
     - label
   * - 865
     - 22.7 TV
     - 1626
     - 1629.4
     - rounding
   * - 868
     - equity-today formula
     - × (1 − p)
     - × p
     - misprint
   * - 868
     - 22.8
     - 15 % growth four years
     - 20 % yr 2
     - text vs table
   * - 869
     - 22.8 yrs 7-9
     - 56.33/55.20/52.96 %; 10.13/9.67/8.75 %
     - 54.30/51.61/48.91 %; 9.30/8.20/7.10 %
     - rule ≠ table
   * - 869
     - 22.8 beta
     - 2.63
     - 2.626
     - rounding
   * - 870
     - 22.8 TV
     - 17,080(1.03)(1 − 0.38)(1 − 0.30)
     - × 0.1984 margin
     - omission
   * - 870
     - 22.8
     - (1 − 0.0342)^10
     - 0.0428
     - digits transposed
   * - 870
     - 22.8 proceeds
     - $11,531m
     - $11,056.5m
     - arithmetic
   * - 871
     - 22.8
     - $22,777
     - $22.77
     - typo
   * - 888
     - 23.1 revenues
     - from $117m
     - from $116.744m
     - unrounded input
   * - 890
     - 23.2 yr-9 tax
     - 31.40 %
     - 31.41-31.44 %
     - rounding
   * - 892-900
     - 23.3-23.6
     - ROC −40.64 %, FCFF −214, $1,730m
     - −40.36 %, −213.1, $1,739m
     - margin −69.87 % used
   * - 896
     - 23.4 D/V yrs 7-9
     - 11.60/14.20/19.40 %
     - 16.28/22.52/28.76 %
     - rule ≠ table
   * - 899
     - 23.5 TV
     - (0.0625 − 0.35)
     - 0.035
     - typo
   * - 899
     - 23.5 TV
     - $7,158m
     - $7,162m
     - unrounded EBIT
   * - 899
     - 23.5 PV yr 7
     - −55
     - −54.4
     - unrounded FCFF
   * - 899
     - 23.5 operating assets
     - 1,534
     - 1,533.4
     - rounded parts
   * - 900, 902
     - 23.6 per share
     - $13.57
     - $13.51
     - arithmetic
   * - 902-903
     - figs 23.2-23.3
     - ≈$15.3
     - $13.5-13.6
     - other model version
   * - 916
     - accounting beta
     - Δ index returns
     - Δ S&P 500 earnings
     - wording
   * - 916
     - 24.1
     - 14.75 %
     - 14.74 %
     - rounding
   * - 923
     - coverage 5.1
     - A, 1.25 %
     - A−
     - older table
   * - 925
     - 24.5 BB spread
     - 4 %
     - 3.35 %
     - different table
   * - 929
     - 24.7
     - 828,233 × 0.075
     - 928,233
     - typo
   * - 929
     - 24.7
     - taxable 300.38, NI 180.23
     - 250.00, 150.00
     - depreciation omitted
   * - 929
     - 24.7
     - "на"
     - "до"
     - translation
   * - 931
     - 24.8
     - (1 − 40)
     - (1 − 0.40)
     - typo
   * - 933
     - key person
     - "$10", "как есть"
     - $10.2m, "без ключевого лица"
     - typo
   * - 937
     - text
     - 1.19 %
     - 1.29
     - inputs or misprint
   * - 940
     - 24.10
     - cash 0.03
     - 0.01
     - typo
   * - 942
     - 24.11 PV
     - 191,770
     - 191,770 × 1.02
     - typo
   * - 942
     - 24.11
     - 1.1527^10
     - 1.1527^12
     - typo
   * - 942
     - 24.11
     - 928,333
     - 928,233
     - typo
   * - 944-945
     - 24.13
     - 17.904
     - 17.9046
     - truncation
   * - 947
     - staged
     - 24 % or 9 % forever
     - TV at 9 %
     - wording
   * - 948
     - 24.14
     - 16.66 %
     - 16.67 %
     - truncation

Chapters 25-27: acquisitions, real estate and other assets
==========================================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 981
     - ill. 25.3, margin with $100 m savings
     - 9.36 %
     - 9.37 %
     - truncated, not rounded
   * - 981
     - ill. 25.3, Compaq terminal-year row
     - 92,16307,82
     - 92.16 and 307.82
     - two columns run together
   * - 982
     - ill. 25.3, value of synergy
     - $2,422.08 m
     - $2,432.08 m
     - subtraction slip
   * - 982
     - ill. 25.3, synergy delayed 3 years
     - $1,724.86 m
     - $1,732.03 m
     - uses the misprinted $2,422 m
   * - 986
     - ill. 25.4, PV of 1986 saving
     - 0.43
     - 0.44
     - discounted the rounded saving 1.12
   * - 989
     - table 25.4, value with debt capacity (text p. 987)
     - $11,429.35 m
     - $11,428.27 m
     - rounded and unrounded rates mixed
   * - 996
     - ill. 25.5, value per Compaq share
     - $27.00
     - $27.07
     - rounding slip
   * - 1002
     - ill. 25.6, debt raised vs tranches
     - $327.10 m
     - $332.00 m
     - inconsistent with tranches 125 + 115 + 92
   * - 1004
     - ill. 25.6, cost of preferred
     - 13.51 %
     - 13.5 %
     - typo
   * - 1004
     - ill. 25.6, terminal value formula
     - k_e
     - k_c (14.21 %)
     - wrong symbol
   * - 1004
     - ill. 25.6, buyout value
     - $820.21 m
     - $820.08 m
     - rates rounded to 0.01 %
   * - 1031
     - box on cap rates
     - 9.70 %
     - 9.71 %
     - truncated
   * - 1033
     - ill. 26.1, cost of equity
     - 10.20 %
     - 10.19 %
     - rounded beta 1.20
   * - 1034
     - ill. 26.1, year-3 total costs
     - 8,664,881
     - 8,694,881
     - digit typo
   * - 1035
     - ill. 26.1, terminal value
     - 166,810,659
     - 116,810,659
     - digit typo
   * - 1035
     - ill. 26.1, year-5 present value
     - 90,928,871
     - 88,370,242
     - PVs must add to $101.48 m
   * - 1035
     - ill. 26.2, discount rate of the stake
     - cost of borrowing
     - cost of equity
     - translation slip
   * - 1040
     - ill. 26.3, value from NOI multiple
     - $81.470 m
     - $81.465 m
     - rounding slip
   * - 1041
     - ill. 26.4, data source
     - illustration 24.3
     - illustration 26.3
     - wrong cross-reference
   * - 1041
     - ill. 26.4, intercept t-statistic
     - 2.07
     - -2.07
     - sign dropped
   * - 1041
     - ill. 26.4, second equation
     - -2,535.70
     - -2,535.50
     - typo
   * - 1058
     - ill. 27.3, buyer
     - Art Restaurants
     - Ark Restaurants
     - translation slip
   * - 1059
     - ill. 27.3, formula, year-3 cash flow
     - 621,598
     - 658,894
     - wrong figure in formula
   * - 1059
     - ill. 27.3, value of Lutece
     - $7,524,559
     - $7,523,614
     - discounts at 11.2 %, TV at 11.205 %

Chapters 31-33: value enhancement and probabilistic valuation
=============================================================

.. list-table::
   :header-rows: 1
   :widths: 10 25 20 20 25

   * - Page
     - Where
     - Printed
     - Correct
     - Cause and treatment
   * - 1163
     - illustration 31.5, Home Depot growth
     - 14,51 %
     - 14,52 % (0,8862 × 0,1638)
     - truncated
   * - 1176
     - illustration 31.6, betas at 70/80/90 % debt
     - 3,70; 5,55; 11,11
     - 3,71; 5,56; 11,12
     - unlevered beta ≈ 1,2485 shown as 1,25
   * - 1176
     - figure 31.7, cost of equity
     - λ × 2,50 % outside the beta product
     - 3,41 % + β (4 % + 0,10 × 2,50 %) = 8,77 %
     - formula inconsistent with its numbers
   * - 1195
     - illustration 32.2, cost of capital years 6-10
     - 9,98; 9,45; 8,91; 8,36 %
     - 9,9792; 9,4488; 8,9088; 8,3592 %
     - rounded; printed rates give $2 951 728, not $2 951 809
   * - 1196
     - illustration 32.2, capital at start of year 1
     - $353 394
     - $358 394
     - typo
   * - 1196
     - illustration 32.2, ending capital
     - \+ $108 109
     - \+ $108 969 (sum correct)
     - typo
   * - 1204
     - table 32.4, year-2 line
     - (0,1625 – 0,10)
     - (0,1625 – 0,11)
     - typo
   * - 1209
     - CFROI time line, gross investment
     - 2.341
     - 2 431
     - transposed digits
   * - 1209
     - economic depreciation
     - $125,86
     - $125,85 (125,8546)
     - rounding
   * - 1233
     - figure 33.4, types 1 and 2
     - –$573,71
     - +$573,71
     - sign
   * - 1236
     - exit value today
     - $89,20
     - $89,21 (400 / 1,35^5)
     - truncated
