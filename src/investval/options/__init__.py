"""Option pricing and its applications in valuation (book chapters 5, 28-30).

* Option pricing models (ch. 5): the binomial model (replicating portfolios,
  trees from Black-Scholes inputs, American options, discrete dividends);
  Black-Scholes with dividends, its replicating portfolio and sensitivities;
  implied volatility; put-call parity; the pseudo-American adjustment for
  early exercise; capped calls; the dilution adjustment for warrants and
  management options.
* Extensions (ch. 5): compound, exchange (rainbow), barrier and
  jump-diffusion options.
* Real options (ch. 28-29): the options to delay (patents, natural resource
  reserves), to expand and to abandon, and the value of financial
  flexibility.
* Equity in distressed firms as a call on the firm (ch. 30).
"""

from ._binomial import (
    BinomialMovesResult,
    BinomialTreeResult,
    binomial_moves,
    binomial_option_value,
    binomial_tree,
    binomial_tree_from_prices,
)
from ._equity import (
    EquityAsCallResult,
    debt_duration,
    equity_as_call,
    firm_value_volatility,
    implied_firm_volatility,
    merged_firm_volatility,
)
from ._exotic import (
    barrier_option,
    compound_option,
    exchange_option,
    jump_diffusion_option,
)
from ._pricing import (
    BlackScholesResult,
    GreeksResult,
    PseudoAmericanResult,
    annualize_volatility,
    black_scholes,
    black_scholes_call,
    black_scholes_greeks,
    black_scholes_put,
    call_from_put,
    capped_call,
    continuous_rate,
    dilution_adjusted_call,
    dividend_adjusted_underlying,
    implied_volatility,
    pseudo_american_call,
    put_from_call,
)
from ._real import (
    ExerciseScheduleResult,
    FinancialFlexibilityInputsResult,
    FinancialFlexibilityResult,
    PatentFirmResult,
    RealOptionResult,
    ResourceFirmResult,
    cash_flow_yield,
    cost_of_delay,
    delay_exercise_schedule,
    financial_flexibility_inputs,
    financial_flexibility_value,
    firm_value_with_patents,
    future_research_value,
    natural_resource_firm_value,
    option_to_abandon,
    option_to_delay,
    option_to_expand,
    patent_value,
    product_volatility,
    reserve_life,
    undeveloped_reserve_value,
    value_per_dollar_invested,
)

__all__ = [
    "BinomialMovesResult",
    "BinomialTreeResult",
    "BlackScholesResult",
    "EquityAsCallResult",
    "ExerciseScheduleResult",
    "FinancialFlexibilityInputsResult",
    "FinancialFlexibilityResult",
    "GreeksResult",
    "PatentFirmResult",
    "PseudoAmericanResult",
    "RealOptionResult",
    "ResourceFirmResult",
    "annualize_volatility",
    "barrier_option",
    "binomial_moves",
    "binomial_option_value",
    "binomial_tree",
    "binomial_tree_from_prices",
    "black_scholes",
    "black_scholes_call",
    "black_scholes_greeks",
    "black_scholes_put",
    "call_from_put",
    "capped_call",
    "cash_flow_yield",
    "compound_option",
    "continuous_rate",
    "cost_of_delay",
    "debt_duration",
    "delay_exercise_schedule",
    "dilution_adjusted_call",
    "dividend_adjusted_underlying",
    "equity_as_call",
    "exchange_option",
    "financial_flexibility_inputs",
    "financial_flexibility_value",
    "firm_value_volatility",
    "firm_value_with_patents",
    "future_research_value",
    "implied_firm_volatility",
    "implied_volatility",
    "jump_diffusion_option",
    "merged_firm_volatility",
    "natural_resource_firm_value",
    "option_to_abandon",
    "option_to_delay",
    "option_to_expand",
    "patent_value",
    "product_volatility",
    "pseudo_american_call",
    "put_from_call",
    "reserve_life",
    "undeveloped_reserve_value",
    "value_per_dollar_invested",
]
