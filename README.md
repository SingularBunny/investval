# investval

**The valuation methods of Aswath Damodaran's *Investment Valuation* as a Python library,
built in the image of NumPy, pandas and scikit-learn.** This is an alpha release, and the
interface may still change before version 1.0.

*Investment Valuation: Tools and Techniques for Determining the Value of Any Asset*
(3rd edition, Wiley, 2012) is a standard textbook on valuing companies and assets. investval
turns its methods into tested, documented Python code. They cover discounted cash flow (DCF)
models, valuation with multiples of comparable firms, option pricing applied to valuation,
and the book's special cases, from banks and young firms to acquisitions and real estate.
It is meant for analysts, students and developers who value companies in Python. The
documentation explains the methods, so the book is a companion rather than a prerequisite.

## How the book is referenced

The library was built and tested against the Russian translation (*Investitsionnaya otsenka*,
11th Russian edition, Alpina Publisher, 2025), which follows the English chapters one to one.
Docstrings cite the chapter and section; tests and the documentation also cite the page of the
Russian edition. The book's worked examples are called *illustrations* and numbered by chapter
(illustration 13.1 is the first example of chapter 13); 566 tests recompute these examples
and the book's numerical tables and boxes from its printed inputs. Where a printed number
differs from the exact result, the documentation says so, and `docs/book_errata.rst` lists
all 261 such cases with their cause. Only the translation was checked, so some of these slips
may be the translator's or the typesetter's rather than the author's. `docs/glossary.rst`
maps the English names in the code to the Russian terms of the translation.

## What it does for you

* **Formulas work on numbers, arrays and pandas objects.** A float gives a float, a NumPy
  array an array, a pandas Series a Series with the same index. When inputs are mixed, any
  pandas input makes the result pandas, otherwise any array makes it an array. Arrays
  broadcast against each other, so one call fills a sensitivity table.
* **pandas labels are respected.** Series are matched by their labels, as in pandas
  arithmetic; year-by-year projections and comparison tables are DataFrames.
* **Estimators with the scikit-learn interface** for the methods that learn from data, such
  as a regression beta or a regression of multiples on fundamentals. They have `fit`, fitted
  attributes like `beta_`, `predict` and `score`, and work in scikit-learn pipelines and
  cross-validation, but scikit-learn itself is not required.
* **Result objects.** A model that produces more than one number returns a frozen dataclass
  with the value and its components (and, for multi-year models, a year-by-year projection
  table), plus `summary()`, `to_series()` and an HTML view in Jupyter. Single formulas return plain numbers.
* **Invalid inputs raise** by default, because a wrong valuation is worse than an exception;
  for sensitivity grids they can be turned into `nan` instead (see the last example).

In numbers, the library has 21 modules (listed below), 426 public functions, 85 result classes
and 7 estimators. Its 3,644 tests cover 96 % of lines and branches and pass on Python 3.12
with the oldest supported versions of NumPy (1.26), SciPy (1.12) and pandas (2.2.2), and on
Python 3.14 with the newest.

## Installation

investval is not published on PyPI. Install it from a copy of this repository:

```bash
pip install .            # in the repository folder; needs Python 3.12 or newer
```

The only dependencies are NumPy, SciPy and pandas. For development the project uses
[uv](https://docs.astral.sh/uv/), a package and environment manager:

```bash
uv sync                  # creates .venv with the package and the development tools
uv run pytest            # runs the tests, the docstring examples and the documentation examples
```

## A quick tour

```python
import numpy as np
import pandas as pd
import investval as iv

# Consolidated Edison, a regulated utility (book illustration 13.1). The capital asset
# pricing model (CAPM) gives the cost of equity: risk-free rate + beta x equity risk premium.
ke = iv.cost_of_capital.capm_cost_of_equity(
    riskfree_rate=0.035, beta=0.80, equity_risk_premium=0.05
)
round(ke, 4)  # 0.075

# The Gordon growth model values a stock whose dividends grow at a constant rate forever:
# value = next year's dividend / (cost of equity - growth). The 2010 dividend was $2.22.
round(iv.dcf.ddm_gordon(next_dividend=2.22 * 1.035, cost_of_equity=ke, growth=0.035), 2)
# 57.44 (the book prints 57.46: it starts from the unrounded dividend, about $2.2208)

# The same formula on arrays: values per share for three costs of equity (rows)
# and three growth rates (columns).
rates = np.array([[0.07], [0.075], [0.08]])
growth = np.array([0.025, 0.03, 0.035])
iv.dcf.ddm_gordon(
    next_dividend=2.22 * (1 + growth), cost_of_equity=rates, growth=growth
).round(2)
# array([[50.57, 57.16, 65.65],
#        [45.51, 50.81, 57.44],
#        [41.37, 45.73, 51.06]])

# pandas objects keep their labels.
betas = pd.Series({"Con Ed": 0.80, "Exelon": 0.70})
iv.cost_of_capital.capm_cost_of_equity(
    riskfree_rate=0.035, beta=betas, equity_risk_premium=0.05
)
# Con Ed    0.075
# Exelon    0.070
# dtype: float64
```

Models return result objects with a projection table:

```python
# Procter & Gamble (book illustration 13.3): earnings per share of $3.82 growing 10 % a year
# for five years with half of them paid out, then 3 % forever. In stable growth the return
# on equity is 12 %, which sets the payout ratio at 1 - 3 %/12 % = 75 %, and the cost of
# equity rises from 8 % to 8.5 %.
res = iv.dcf.ddm_two_stage(
    base_eps=3.82,
    high_growth=0.10,
    n_years=5,
    cost_of_equity=0.08,
    stable_growth=0.03,
    payout_ratio=0.50,
    stable_roe=0.12,
    stable_cost_of_equity=0.085,
)
round(res.value, 2)  # 68.9
res.projection[["eps", "dps", "present_value"]].round(2)
#          eps   dps  present_value
# period
# 1       4.20  2.10           1.95
# 2       4.62  2.31           1.98
# ...
print(res.summary())  # the value, its components and the table
```

Option pricing reaches beyond traded options. A patent is an option to launch a product
(chapter 28). Here the product's cash flows are worth $500 million today, launching costs
$600 million, the patent runs 20 more years, the value of the product varies with a
standard deviation of 35 % a year and the risk-free rate is 7 %.

```python
patent = iv.options.option_to_delay(
    underlying=500.0, strike=600.0, maturity=20.0, volatility=0.35, riskfree_rate=0.07
)
round(patent.value, 2)  # 112.68
```

Launching today would lose $100 million, yet the patent is worth $112.68 million. All of it
is the value of being able to wait. Each year of waiting gives up one of the 20 years of
protected cash flows, so the function charges a cost of delay of 1/20 = 5 % a year, the
option's dividend yield (`patent.dividend_yield`).

Invalid inputs raise by default. In a sensitivity grid, switch the cells that make no sense
(here a growth rate not below the discount rate) to `nan`:

```python
with iv.config_context(invalid="nan"):
    grid = iv.tvm.growing_perpetuity_present_value(
        next_payment=1.0, rate=np.array([[0.03], [0.05]]), growth=np.array([0.02, 0.04])
    )
grid.round(2)
# array([[100.  ,    nan],
#        [ 33.33, 100.  ]])
```

## What is inside

Modules follow the chapters of the book (`docs/book_map.rst` has the full map).

| Module | Chapters | Content |
|---|---|---|
| `tvm` | 2, used throughout | time value of money: discounting, annuities, perpetuities, net present value (NPV), internal rate of return (IRR), bonds |
| `accounting` | 3, 9 | profitability, financial ratios, capitalised R&D and operating leases, normalised earnings |
| `risk`, `efficiency` | 4, 6 | portfolio risk and factor models; tests of market efficiency such as event studies |
| `rates` | 7 | risk-free rates, historical and implied equity risk premiums, country risk |
| `cost_of_capital` | 8 | regression and bottom-up betas, ratings from interest coverage, cost of debt, weighted average cost of capital (WACC) |
| `cashflows` | 10 | taxes with loss carryforwards, reinvestment, free cash flow to the firm |
| `growth` | 11 | historical, analyst and fundamental growth; revenue-driven projections |
| `dcf` | 12-16, 34 | terminal value; models discounting dividends, free cash flow to equity (FCFE) or to the firm (FCFF); adjusted present value (APV); optimal debt ratio; value per share; rules for choosing the model |
| `multiples` | 17-20 | price-earnings (PE), price-to-book (PBV), price-to-sales (PS) and enterprise-value (EV) multiples from fundamentals, statistics and regressions of comparable firms |
| `financial_services` | 21 | banks and insurers: excess return model, regulatory capital |
| `negative_earnings` | 22 | normalised earnings, probability of distress, distress-adjusted value |
| `young_firms` | 23 | revenue-driven valuation with the risk of failure, the venture capital method |
| `private_firms` | 24 | total beta, illiquidity discounts, private sales and public offerings, control |
| `acquisitions` | 25 | value of control, synergy, leveraged buyouts (LBO), exchange ratios |
| `real_estate`, `other_assets` | 26, 27 | property cash flows, capitalisation rates, hedonic regressions; franchises, key persons, collectibles |
| `options` | 5, 28-30 | Black-Scholes and binomial models, real options, equity of a distressed firm as an option |
| `enhancement` | 31, 32 | value drivers, economic value added (EVA), cash flow return on investment (CFROI) |
| `probabilistic` | 33 | scenario analysis, decision trees, Monte Carlo simulation |
| `datasets` | 7, 8 | the book's reference tables (default spreads, risk premiums), each with its source and date |

The book's tables describe markets at the start of 2011 or earlier. They reproduce its
examples but are not current data. Functions that read a table take it as an argument
(`table=` or the values themselves), so you can pass current numbers.

## Documentation

The documentation is written in reStructuredText for [Sphinx](https://www.sphinx-doc.org/),
the generator NumPy, pandas and scikit-learn use. Build the HTML with

```bash
uv run sphinx-build docs docs/_build/html   # then open docs/_build/html/index.html
```

Start with `docs/getting_started.rst` and `docs/tutorial.rst`, which values one company
from start to finish; the user guide has a page per topic with the book's examples.
`docs/development/design.rst` records the main decisions, such as why the formulas are NumPy
code that accepts pandas objects instead of functions tied to DataFrame columns.

## License

BSD 3-Clause, the license of NumPy, pandas and scikit-learn (see [LICENSE](LICENSE)). The
library implements the methods of the book; it supplies no current market data and is not
investment advice.
