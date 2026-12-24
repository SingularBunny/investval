"""Relative valuation with multiples (book chapters 17-20).

Relative valuation prices an asset from the prices of similar assets,
scaled by a common measure: earnings, book value, revenue or a measure
specific to a sector. The book's four steps map onto this subpackage [1]_:

* definitions (ch. 17): :func:`enterprise_value`,
  :func:`is_consistent_multiple`, :func:`ev_to_ebitda_cross_holdings`,
  :func:`adjusted_book_value_of_equity`, :func:`pe_before_rd`;
* distributions (ch. 17): :func:`describe_multiples`,
  :func:`aggregate_multiple`, and the book's reference tables
  :func:`market_multiple_statistics` and :func:`price_of_growth_us`;
* fundamentals (ch. 17-20): what a discounted cash flow model says a
  multiple should be - :func:`pe_stable`, :func:`pe_two_stage`,
  :func:`peg_stable`, :func:`peg_two_stage`, :func:`pbv_stable`,
  :func:`pbv_two_stage`, :func:`ps_stable`, :func:`ps_two_stage`,
  :func:`ev_to_sales_stable`, :func:`ev_to_sales_two_stage`,
  :func:`ev_to_invested_capital_stable`,
  :func:`ev_to_invested_capital_two_stage`, :func:`ev_to_ebitda_stable`,
  :func:`ev_to_ebit_stable`, :func:`ev_to_after_tax_ebit_stable`,
  :func:`ev_to_fcff_stable`, the value of a brand (:func:`brand_value`) and
  Tobin's Q (:func:`tobins_q`);
* comparisons across firms (ch. 17-20): modified and relative multiples
  (:func:`peg_ratio`, :func:`pe_from_peg`, :func:`relative_multiple`,
  :func:`companion_variable`, :func:`mismatch_quadrant`), sector and market
  regressions (:class:`MultiplesRegression`) and the regressions printed in
  the book (:func:`published_regression`, :func:`published_regressions`,
  :func:`predicted_multiple`);
* special cases (ch. 18, 20): :func:`value_from_future_multiple`,
  :func:`value_per_unit`, :func:`subscriber_value`,
  :func:`subscriber_base_value`.

The formulas are vectorised and pair pandas inputs by label: two Series on
their index; next to a DataFrame, a Series on the columns of the table, or
on its rows when it is indexed by the row labels. An array next to pandas
inputs must broadcast to their shape (a 2-D grid next to a Series raises
``ValueError``).

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
   ch. 17-20.
"""

from ._comparables import (
    CrossHoldingsMultipleResult,
    adjusted_book_value_of_equity,
    companion_variable,
    enterprise_value,
    ev_to_ebitda_cross_holdings,
    is_consistent_multiple,
    pe_before_rd,
    pe_from_peg,
    peg_ratio,
    relative_multiple,
    tobins_q,
    value_from_future_multiple,
)
from ._fundamentals import (
    brand_value,
    ev_to_after_tax_ebit_stable,
    ev_to_ebit_stable,
    ev_to_ebitda_stable,
    ev_to_fcff_stable,
    ev_to_invested_capital_stable,
    ev_to_invested_capital_two_stage,
    ev_to_sales_stable,
    ev_to_sales_two_stage,
    pbv_stable,
    pbv_two_stage,
    pe_stable,
    pe_two_stage,
    peg_stable,
    peg_two_stage,
    ps_stable,
    ps_two_stage,
)
from ._regression import (
    MultiplesRegression,
    PublishedRegression,
    predicted_multiple,
    published_regression,
    published_regressions,
)
from ._sector import (
    SubscriberBaseResult,
    subscriber_base_value,
    subscriber_value,
    value_per_unit,
)
from ._statistics import (
    MultipleStatisticsResult,
    aggregate_multiple,
    describe_multiples,
    market_multiple_statistics,
    mismatch_quadrant,
    price_of_growth_us,
)

__all__ = [
    "CrossHoldingsMultipleResult",
    "MultipleStatisticsResult",
    "MultiplesRegression",
    "PublishedRegression",
    "SubscriberBaseResult",
    "adjusted_book_value_of_equity",
    "aggregate_multiple",
    "brand_value",
    "companion_variable",
    "describe_multiples",
    "enterprise_value",
    "ev_to_after_tax_ebit_stable",
    "ev_to_ebit_stable",
    "ev_to_ebitda_cross_holdings",
    "ev_to_ebitda_stable",
    "ev_to_fcff_stable",
    "ev_to_invested_capital_stable",
    "ev_to_invested_capital_two_stage",
    "ev_to_sales_stable",
    "ev_to_sales_two_stage",
    "is_consistent_multiple",
    "market_multiple_statistics",
    "mismatch_quadrant",
    "pbv_stable",
    "pbv_two_stage",
    "pe_before_rd",
    "pe_from_peg",
    "pe_stable",
    "pe_two_stage",
    "peg_ratio",
    "peg_stable",
    "peg_two_stage",
    "predicted_multiple",
    "price_of_growth_us",
    "ps_stable",
    "ps_two_stage",
    "published_regression",
    "published_regressions",
    "relative_multiple",
    "subscriber_base_value",
    "subscriber_value",
    "tobins_q",
    "value_from_future_multiple",
    "value_per_unit",
]
