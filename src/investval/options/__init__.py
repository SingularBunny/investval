"""Option pricing and its applications in valuation (book chapters 5, 28-30).

* Option pricing models (ch. 5): Black-Scholes with dividends and the
  dilution adjustment for warrants and management options.
"""

from ._pricing import black_scholes_call, black_scholes_put, dilution_adjusted_call

__all__ = ["black_scholes_call", "black_scholes_put", "dilution_adjusted_call"]
