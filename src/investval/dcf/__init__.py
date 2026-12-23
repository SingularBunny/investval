"""Discounted cash flow valuation (book chapters 12-16 and 34).

The building block is :func:`discount_cash_flows`, which discounts an
explicit forecast and a terminal value and returns a :class:`DCFResult`
with the year-by-year projection. The model families of the book are built
on top of it:

* terminal value (ch. 12): stable growth, multiples, liquidation value and
  the adjustment for the risk of distress;
* dividend discount models (ch. 13): Gordon growth, two-stage, H-model,
  three-stage and n-stage models, implied growth and the value of growth;
* free cash flow to equity models (ch. 14).
"""

from ._ddm import (
    DDMResult,
    HModelResult,
    ValueOfGrowthResult,
    ddm_gordon,
    ddm_h_model,
    ddm_implied_growth,
    ddm_implied_roe,
    ddm_n_stage,
    ddm_three_stage,
    ddm_two_stage,
    ddm_value_of_growth,
    modified_payout_ratio,
    stable_payout_ratio,
)
from ._engine import DCFResult, discount_cash_flows
from ._fcfe import (
    FCFEResult,
    cash_to_fcfe_ratio,
    fcfe,
    fcfe_n_stage,
    fcfe_stable,
    fcfe_three_stage,
    fcfe_two_stage,
    noncash_roe,
)
from ._terminal import (
    cash_burn_ratio,
    distress_adjusted_value,
    liquidation_value_book,
    liquidation_value_cash_flows,
    stable_growth_checks,
    stable_reinvestment_rate,
    terminal_value_from_earnings,
    terminal_value_multiple,
    terminal_value_stable_growth,
)

__all__ = [
    "DCFResult",
    "DDMResult",
    "FCFEResult",
    "HModelResult",
    "ValueOfGrowthResult",
    "cash_burn_ratio",
    "cash_to_fcfe_ratio",
    "ddm_gordon",
    "ddm_h_model",
    "ddm_implied_growth",
    "ddm_implied_roe",
    "ddm_n_stage",
    "ddm_three_stage",
    "ddm_two_stage",
    "ddm_value_of_growth",
    "discount_cash_flows",
    "distress_adjusted_value",
    "fcfe",
    "fcfe_n_stage",
    "fcfe_stable",
    "fcfe_three_stage",
    "fcfe_two_stage",
    "liquidation_value_book",
    "liquidation_value_cash_flows",
    "modified_payout_ratio",
    "noncash_roe",
    "stable_growth_checks",
    "stable_payout_ratio",
    "stable_reinvestment_rate",
    "terminal_value_from_earnings",
    "terminal_value_multiple",
    "terminal_value_stable_growth",
]
