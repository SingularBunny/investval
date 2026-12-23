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

Page numbers refer to the Russian edition («Инвестиционная оценка»,
Альпина Паблишер, 2025), which the project used. Many of the slips may be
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
