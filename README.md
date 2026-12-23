# investval

**The valuation methods of Aswath Damodaran's *Investment Valuation* as a Python library,
built in the image of NumPy, pandas and scikit-learn.**

*Investment Valuation: Tools and Techniques for Determining the Value of Any Asset*
(3rd ed., Wiley, 2012; Russian translation «Инвестиционная оценка», Альпина Паблишер, 2025)
is the standard reference on valuing businesses and assets. investval turns its methods
into tested, documented functions: discounted cash flow models, relative valuation,
option pricing and real options, and the special cases of the book, from banks and
young firms to acquisitions and real estate.

[Русская версия](README.ru.md)

## Why

Valuation is usually done in spreadsheets, where formulas hide in cells and every analyst
rebuilds the same models. investval gives the models of the book one implementation each,
with the formula, the parameters and the chapter in the docstring, and a test suite that
reproduces the book's own worked examples.

* **Vectorised formulas.** Every formula accepts floats, NumPy arrays and pandas objects
  and returns the same kind. Arrays broadcast, so one call produces a sensitivity table.
* **pandas in, pandas out.** A Series of betas gives a Series of costs of equity with
  the same index, aligned on labels; projections and comparison tables are DataFrames.
* **scikit-learn estimators** for the methods that learn from data: regression betas,
  historical growth, event studies, factor models.
* **Result objects** for models: frozen dataclasses with the value, its components and a
  year-by-year projection, with `summary()`, `to_series()` and an HTML view in Jupyter.
* **Tested against the book.** The worked illustrations are the test suite. Where a
  printed number is a misprint, the docs say so ([differences from the book](docs/book_errata.rst)).

## Installation

Python 3.12 or newer; the only dependencies are NumPy, SciPy and pandas.

```bash
pip install .            # from a checkout of the repository
```

For development, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                  # .venv with the package and all development tools
uv run pytest            # tests, docstring examples and the examples in the docs
```

## A quick tour

```python
import numpy as np
import pandas as pd
import investval as iv

# Consolidated Edison (book illustration 13.1): a regulated utility with a beta of 0.80,
# dividends of $2.22 a share growing 3.5 % a year forever.
ke = iv.cost_of_capital.capm_cost_of_equity(0.035, beta=0.80, equity_risk_premium=0.05)
iv.dcf.ddm_gordon(next_dividend=2.22 * 1.035, cost_of_equity=ke, growth=0.035)
# 57.44

# The same formula on arrays: a sensitivity table of costs of equity by growth rates.
rates = np.array([[0.07], [0.075], [0.08]])
growth = np.array([0.025, 0.03, 0.035])
iv.dcf.ddm_gordon(2.22 * (1 + growth), rates, growth).round(2)
# array([[50.57, 57.16, 65.65],
#        [45.51, 50.81, 57.44],
#        [41.37, 45.73, 51.06]])

# pandas objects keep their labels.
betas = pd.Series({"Con Ed": 0.80, "Exelon": 0.70})
iv.cost_of_capital.capm_cost_of_equity(0.035, betas, 0.05)
# Con Ed    0.075
# Exelon    0.070
# dtype: float64
```

Models return result objects with a projection table:

```python
# Procter & Gamble (book illustration 13.3): EPS of $3.82 growing 10 % for five years,
# then 3 % forever.
res = iv.dcf.ddm_two_stage(3.82, 0.10, 5, 0.08, 0.03, payout_ratio=0.50,
                           stable_roe=0.12, stable_cost_of_equity=0.085)
round(res.value, 2)                      # 68.9
res.projection[["eps", "dps", "present_value"]].round(2)
#          eps   dps  present_value
# period
# 1       4.20  2.10           1.95
# ...
print(res.summary())                     # value, its components and the table
```

Option pricing reaches beyond traded options. An undeveloped patent is a call on the
product's cash flows (chapter 28):

```python
patent = iv.options.option_to_delay(500.0, strike=600.0, maturity=20.0,
                                    volatility=0.35, riskfree_rate=0.07)
round(patent.value, 2), round(patent.time_premium, 2)    # (112.68, 112.68)
```

Invalid inputs raise by default, since a wrong valuation is worse than an exception. In a
sensitivity grid, switch the cells that make no sense to `nan` instead:

```python
with iv.config_context(invalid="nan"):
    iv.tvm.growing_perpetuity_present_value(1.0, np.array([[0.03], [0.05]]),
                                            np.array([0.02, 0.04]))
# array([[100.  ,    nan],
#        [ 33.33, 100.  ]])
```

## What is inside

Modules follow the chapters of the book ([full map](docs/book_map.rst)):

| Module | Chapters | Content |
|---|---|---|
| `tvm` | 2 | discounting, annuities, perpetuities, NPV, IRR, bonds |
| `accounting` | 3, 9 | profitability, ratios, capitalised R&D and leases, normalised earnings |
| `risk`, `efficiency` | 4, 6 | portfolio risk, factor models; event studies and other market tests |
| `rates` | 7 | risk-free rates, historical and implied equity risk premiums, country risk |
| `cost_of_capital` | 8 | regression and bottom-up betas, synthetic ratings, cost of debt, WACC |
| `cashflows` | 10 | taxes with loss carryforwards, reinvestment, free cash flow to the firm |
| `growth` | 11 | historical, analyst and fundamental growth; revenue-driven projections |
| `dcf` | 12-16, 34 | terminal value; dividend, FCFE and FCFF models; APV; optimal capital structure; value per share; choosing the model |
| `multiples` | 17-20 | fundamental PE, PBV, PS and EV multiples, comparables, statistics, regressions |
| `financial_services` | 21 | banks and insurers: excess return model, regulatory capital, relative valuation |
| `negative_earnings` | 22 | normalised earnings, probability of distress, distress-adjusted value |
| `young_firms` | 23 | revenue-driven DCF with failure risk, the venture capital method |
| `private_firms` | 24 | total beta, illiquidity discounts, private transactions and IPOs, control |
| `acquisitions` | 25 | value of control, synergy, LBOs, exchange ratios, acquisition premiums |
| `real_estate`, `other_assets` | 26, 27 | property DCF, cap rates, hedonic regressions; franchises, key persons, collectibles |
| `options` | 5, 28-30 | Black-Scholes, binomial trees, real options, equity as a call |
| `enhancement` | 31, 32 | value drivers, EVA, CFROI, restructuring choices |
| `probabilistic` | 33 | scenario analysis, decision trees, Monte Carlo simulation |
| `datasets` | 7, 8 | the book's reference tables, with their source and date (and a catalogue of all tables) |

The numbers in `datasets` describe markets at the start of 2011: they reproduce the book's
examples, but are not current market data. Every function that uses a table accepts your
own.

## Documentation

The documentation (user guide, API reference, design decisions) is in `docs/`:

```bash
uv run sphinx-build docs docs/_build/html   # then open docs/_build/html/index.html
```

Start with `docs/getting_started.rst` and the user guide; `docs/development/design.rst`
explains the main decisions, such as why the formulas are NumPy code that accepts pandas
objects instead of DataFrame-only functions.

## Status

Alpha. The API may still change before 1.0. The library implements the methods of the
book; it does not supply market data and is not investment advice.

## License

BSD 3-Clause, like NumPy, pandas and scikit-learn. See [LICENSE](LICENSE).
