.. _ug-distressed-equity:

=======================================
Equity in distressed firms as an option
=======================================

A firm with negative earnings, large debts and substantial assets in place
is hard to value with discounted cash flows: the expected cash flows to
equity may be negative for years and the firm may not survive to collect
them, so a discounted cash flow model can put the equity at zero or below.
Yet the shares of such firms trade at positive prices. Chapter 30 of the
book explains why: with limited liability, equity is a **call option on the
firm**.

The idea
========

The equity investors control the firm and can liquidate it at any time,
paying off the debt holders and keeping the rest. If the firm is worth less
than its debt, limited liability lets them walk away, losing their
investment but nothing more. When the debt matures, equity therefore
receives

.. math::

   \max(V - D, 0),

where :math:`V` is the value of the firm's assets and :math:`D` the face
value of the debt. That is the payoff of a call on the firm with the face
value of the debt as the strike and the maturity of the debt as the life of
the option. A call is worth something as long as there is time left and the
underlying asset is uncertain, so equity keeps a value even when the firm is
currently worth less than what it owes.

:func:`investval.options.equity_as_call` values that call with the
Black-Scholes model (see :ref:`ug-options`):

=====================================  ======================================
Option input                           Distressed-firm equivalent
=====================================  ======================================
value of the underlying asset, *S*     value of the firm's assets, *V*
strike, *K*                            face value of the debt, *D*
time to expiration, *t*                maturity (duration) of the debt
variance of the underlying             variance of the log firm value
risk-free rate                         Treasury rate for the maturity of the debt
dividend yield                         payments out of the firm (optional)
=====================================  ======================================

Whatever is not equity belongs to the lenders, so the same model values the
debt: debt :math:`= V - E`. Read as the price of a zero-coupon bond with
face value :math:`D`, it implies the interest rate the debt should carry,
:math:`(D / \text{debt})^{1/t} - 1`, and its default spread over the
risk-free rate. :math:`N(d_2)` is the risk-neutral probability that the firm
ends up worth more than its debt, so :math:`1 - N(d_2)` is the risk-neutral
probability of default.

A first example
===============

Book illustration 30.1: a firm's assets are worth $100 million with a
standard deviation of 40 %; it owes $80 million in ten-year zero-coupon
debt; the ten-year Treasury rate is 10 %.

.. code-block:: python

   >>> from investval.options import equity_as_call
   >>> res = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
   >>> round(res.value, 2), round(res.debt_value, 2)
   (75.94, 24.06)
   >>> round(res.interest_rate, 4), round(res.default_spread, 4)
   (0.1277, 0.0277)
   >>> round(res.probability_of_default, 4)
   0.369

Equity is worth $75.94 million and debt $24.06 million. A ten-year
zero-coupon bond priced at $24.06 per $80 of face value yields 12.77 %, a
default spread of 2.77 % over the Treasury rate. The result object also
holds :math:`d_1, d_2, N(d_1), N(d_2)` and the inputs; ``res.summary()``
prints them all.

Equity survives a collapse in firm value
----------------------------------------

If the firm's assets fall to $50 million, well below the $80 million owed
(illustration 30.2), a discounted cash flow analyst would call the equity
worthless. The option still has ten years to run:

.. code-block:: python

   >>> import pandas as pd
   >>> firm = pd.Series([100.0, 50.0, 10.0], index=[100, 50, 10])
   >>> equity_as_call(firm, 80.0, 10.0, 0.40, 0.10).value.round(2)
   100    75.94
   50     30.45
   10      2.11
   dtype: float64

(The book prints $30.44 for the second case because it rounds
:math:`N(d_1)` to four digits.)

Risk can raise the value of equity
----------------------------------

For a call, more volatility means more value. Holding the firm value at
$100 million, a riskier firm has more valuable equity, a higher interest
rate on its debt and a higher probability of default (figures 30.3 and
30.4):

.. code-block:: python

   >>> sigma = pd.Index([0.2, 0.4, 0.6, 0.8], name="volatility")
   >>> res = equity_as_call(100.0, 80.0, 10.0, pd.Series(sigma, index=sigma), 0.10)
   >>> pd.DataFrame(
   ...     {
   ...         "equity": res.value,
   ...         "interest_rate": res.interest_rate,
   ...         "probability_of_default": res.probability_of_default,
   ...     }
   ... ).round(4)
                equity  interest_rate  probability_of_default
   volatility
   0.2         70.9035         0.1064                  0.0529
   0.4         75.9430         0.1277                  0.3690
   0.6         83.2460         0.1692                  0.6194
   0.8         89.5857         0.2262                  0.7827

The same calculation over a portfolio of loans gives a probability of
default and a check on whether the interest charged covers it; commercial
credit-risk services use refined versions of this model.

Estimating the inputs
=====================

Real firms do not have a single zero-coupon bond, and neither the value nor
the variance of the firm is observed directly. The book's compromises:

Value of the firm
   The model wants the value of the firm's **existing assets** if they were
   sold today, not a going-concern value that includes future growth. Three
   ways to estimate it: (1) the market value of debt plus equity, simple but
   circular, since the model then reallocates that value into different
   values of debt and equity; (2) a discounted cash flow value of the assets
   in place (value the firm as if in stable growth, with reinvestment that
   only maintains the existing assets); (3) a revenue multiple of healthy
   firms in the same business, assuming a buyer would pay that in a
   liquidation.

Variance of firm value
   If both the stock and the bonds trade, the firm is a portfolio of the
   two: :func:`investval.options.firm_value_volatility` combines their
   standard deviations with market value weights and their correlation.
   For untraded debt use bonds with a similar rating. Volatilities of
   stocks and bonds rise as a firm slides into distress, so the average
   standard deviation of firm value of healthy firms in the same industry
   is often the more reliable input.

Maturity of the debt
   Several issues, most with coupons, are collapsed into one zero-coupon
   equivalent whose maturity is the face-value-weighted average duration:
   :func:`investval.options.debt_duration`.

Face value of the debt
   Three choices: (1) the principal of all debt, which ignores the interest
   and coupons due over the life of the debt; (2) the principal plus all
   expected interest and coupon payments, the simplest way to include them
   although it adds payments made at different times; (3) the principal
   alone, with the annual interest payments, as a fraction of firm value,
   passed as ``dividend_yield``: the firm value then drops by the expected
   payments every year.

Worked example: Eurotunnel, 1997
================================

Eurotunnel built and operated the Channel Tunnel. At the end of 1997 its
book equity was -£117 million, its 1997 operating income -£3.45 million and
its net income -£611 million on revenues of £456 million. Its debt, several
bond issues and bank loans, amounted to £8,865 million including the
expected interest and coupon payments (book illustration 30.5).

**Maturity.** The face-value-weighted duration of the four classes of debt:

.. code-block:: python

   >>> from investval.options import debt_duration
   >>> face = [935.0, 2435.0, 3555.0, 1940.0]
   >>> round(debt_duration(face, [0.5, 6.7, 12.6, 18.2]), 2)
   10.93

**Firm value.** The tunnel is the only significant asset. The book projects
its free cash flows to the firm for five years (revenue growth 10 % a year,
cost of goods falling from 72 % to 60 % of revenue, a 35 % tax rate) and
discounts them at a cost of capital of 6.99 % (cost of equity
:math:`6\% + 2.0 \times 5.5\% = 17\%`, after-tax cost of debt
:math:`10\% \times (1 - 0.35)`, debt ratio 95.35 %); after year five the
cash flows grow at 3 % and the cost of capital falls to 6.76 % (beta 0.8,
pre-tax cost of debt 8 %, debt ratio 70 %):

.. code-block:: python

   >>> from investval.dcf import discount_cash_flows
   >>> wacc = 0.0465 * (0.06 + 2.0 * 0.055) + 0.9535 * 0.10 * (1 - 0.35)
   >>> stable_wacc = 0.30 * (0.06 + 0.8 * 0.055) + 0.70 * 0.08 * (1 - 0.35)
   >>> terminal_value = 90.34 / (stable_wacc - 0.03)
   >>> firm = discount_cash_flows(
   ...     [94.10, 114.31, 137.36, 163.89, 194.36], wacc, terminal_value=terminal_value
   ... )
   >>> round(firm.value, 2)
   2277.72

The book reports £2,277.73 million from the unrounded cash flows.

**Variance.** Over the previous years Eurotunnel's stock had a standard
deviation of 41 %, its bonds 17 %, with a correlation of 0.5 and an average
market debt ratio of 85 %:

.. code-block:: python

   >>> from investval.options import firm_value_volatility
   >>> sigma = firm_value_volatility(0.41, 0.17, 0.5, 0.85)
   >>> round(sigma, 4), round(sigma**2, 4)
   (0.1832, 0.0335)

**Equity as an option** with the six-percent long-term Treasury rate:

.. code-block:: python

   >>> res = equity_as_call(2278.0, 8865.0, 10.93, sigma, 0.06)
   >>> round(res.d1, 4), round(res.d2, 4)
   (-0.8582, -1.4637)
   >>> round(res.value, 1)
   115.5
   >>> round(res.probability_of_default, 3), round(res.default_spread, 4)
   (0.928, 0.0778)

The equity is worth about £115 million as an option; the book prints
£116 million (its own expression,
:math:`2278 (0.1955) - 8865 e^{-0.06 \times 10.93} (0.0717)`, evaluates to
£115.4 million) and notes that the shares traded at a total of £150
million. Equity has value although the firm is worth a quarter of its
debt, because the debt has almost eleven years to run and the tunnel's
value is uncertain. The two inputs that matter most are the duration of the
debt and the variance of firm value: when the French government pressed the
banks to relax covenants and extend the debt, the shareholders gained,
since their option became longer-lived.

The model can also be run backwards.
:func:`investval.options.implied_firm_volatility` finds the standard
deviation of firm value at which the option equals the market value of
equity; £150 million implies about 19.9 % instead of the 18.3 % estimate:

.. code-block:: python

   >>> from investval.options import implied_firm_volatility
   >>> round(implied_firm_volatility(150.0, 2278.0, 8865.0, 10.93, 0.06), 4)
   0.1989

Consequences for decisions
==========================

Because equity is a call on the firm, what is good for stockholders is not
always good for the firm or its lenders.

**Riskier projects.** Take the firm of illustration 30.1 and let it accept
a project with a net present value of -$2 million that raises the standard
deviation of firm value from 40 % to 50 %. The firm is worth less, yet the
equity is worth more; the bondholders pay for it:

.. code-block:: python

   >>> before = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
   >>> after = equity_as_call(98.0, 80.0, 10.0, 0.50, 0.10)
   >>> round(after.value - before.value, 2), round(after.debt_value - before.debt_value, 2)
   (1.77, -3.77)

**Conglomerate mergers.** Merging two firms whose cash flows are not
perfectly correlated lowers the variance of the combined firm and hence the
value of its equity option. Lube & Auto (firm $100 million, debt $80
million, standard deviation 40 %) and Gianni Cosmetics ($150 million, $50
million, 50 %), both with ten-year zero-coupon debt and a correlation of
0.4:

.. code-block:: python

   >>> from investval.options import merged_firm_volatility
   >>> lube = equity_as_call(100.0, 80.0, 10.0, 0.40, 0.10)
   >>> gianni = equity_as_call(150.0, 50.0, 10.0, 0.50, 0.10)
   >>> round(lube.value + gianni.value, 2)
   210.42
   >>> sigma = merged_firm_volatility(100.0, 150.0, 0.40, 0.50, 0.4)
   >>> round(sigma**2, 3)
   0.154
   >>> round(equity_as_call(250.0, 130.0, 10.0, sigma, 0.10).value, 2)
   207.22

Stockholders lose about $3 million to the bondholders. (The book prints a
merged equity value of $207.58 million, which corresponds to the merged
standard deviation rounded to 40 %.) Stockholders can recover the loss by
using the merged firm's larger debt capacity and issuing new debt.

**Investing in distressed firms.** Buying the equity of deeply troubled
firms is buying deep out-of-the-money options: most will expire worthless,
a few will pay off handsomely. The option view says to prefer firms in
volatile businesses and firms whose debt is long-term rather than
short-term; and a buyer of distressed debt should take an active role
(for example through convertible debt) rather than stay a passive lender.

Pitfalls
========

* **Limited liability is essential.** Owners of private firms who are
  personally liable for its debts do not hold a call; do not value their
  equity this way.
* **Not every firm's equity deserves an option premium.** Every firm's
  equity is technically a call on its assets, but for most firms, and
  especially for young growth firms with few assets in place, the
  going-concern value of equity is far above the value of the option to
  liquidate. The option view is for mature firms with large assets in
  place, heavy debt and poor earnings.
* **The simplifying assumptions.** The model assumes two claims (debt and
  equity), a single zero-coupon issue that can be repaid at face value, and
  a known firm value and variance. Coupons can force the equity holders to
  "exercise" (liquidate or default) before the final maturity when the cash
  to pay them is missing; other claims such as preferred stock complicate
  the split.
* **Market values in, different values out.** Using the market value of
  debt plus equity as the firm value is internally inconsistent: the model
  returns other values for both.
* **Default spread conventions.** Following the book, the implied interest
  rate is an annually compounded yield and the spread subtracts the
  risk-free rate used in the Black-Scholes model, which compounds
  continuously; at zero volatility the spread is therefore
  :math:`e^{r} - 1 - r` (0.5 % at a 10 % rate), not zero. With a
  ``dividend_yield`` the debt is no longer a zero-coupon bond and the
  implied interest rate loses its meaning.

Reference: A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
ch. 30, "Valuing equity in distressed firms".
