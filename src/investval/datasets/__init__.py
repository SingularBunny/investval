"""Reference tables printed in the book.

Each loader returns a fresh :class:`pandas.DataFrame` whose ``attrs``
dictionary records where the numbers come from (``source``) and the date
they describe (``as_of``). The book's tables describe markets at the start
of 2011 or earlier; they reproduce the worked examples but are not current
market data. Functions that use a table take it as a parameter, so current
data can be passed instead.

Tables used across chapters live here:

=======================================  ========  ===================================
Loader                                   Table     Content
=======================================  ========  ===================================
:func:`load_historical_premiums_us`      7.3       US equity risk premiums, 1928-2010
:func:`load_historical_premiums_global`  7.4       premiums in 19 markets, 1900-2010
:func:`load_country_default_spreads`     7.5       sovereign ratings and spreads, 2011
:func:`load_bond_default_spreads`        7.6       corporate spreads by rating, 2011
:func:`load_rating_table`                8.1, 8.2  coverage ratios to ratings, 2011
=======================================  ========  ===================================

Tables that serve one chapter live next to the functions that use them:

==============================================================  =====  ==========================================
Function                                                        Ch.    Content
==============================================================  =====  ==========================================
:func:`investval.dcf.load_rating_table_2009`                    15     coverage ratios to ratings, 2009 (Disney)
:func:`investval.dcf.rating_default_probability`                15     default probability by rating (table 15.2)
:func:`investval.multiples.market_multiple_statistics`          18-20  distributions of multiples, January 2011
:func:`investval.multiples.price_of_growth_us`                  18     price of growth in the US, 2000-2011
:func:`investval.multiples.published_regressions`               17-20  the book's regressions of multiples
:func:`investval.financial_services.load_us_insurers`           21     PE and fundamentals of US insurers, 2011
:func:`investval.financial_services.load_european_banks`        21     PBV and fundamentals of European banks
:func:`investval.negative_earnings.load_default_probabilities`  22     cumulative default rates (table 22.1)
:func:`investval.young_firms.load_firm_survival_rates`          23     survival of new firms (table 23.1)
:func:`investval.young_firms.load_life_cycle_stages`            23     valuation issues over the life cycle
:func:`investval.private_firms.load_restricted_stock_studies`   24     discounts on restricted stock
:func:`investval.real_estate.asset_class_returns`               26     returns of real estate and securities
:func:`investval.real_estate.asset_class_correlations`          26     correlations of real estate (table 26.2)
:func:`investval.other_assets.art_returns`                      27     returns on art and stocks (table 27.1)
:func:`investval.other_assets.art_correlations`                 27     correlations of art (table 27.2)
==============================================================  =====  ==========================================
"""

from __future__ import annotations

from importlib import resources

import pandas as pd

from .._validation import check_option
from ._chapter7 import (
    load_bond_default_spreads,
    load_country_default_spreads,
    load_historical_premiums_global,
    load_historical_premiums_us,
)

__all__ = [
    "load_bond_default_spreads",
    "load_country_default_spreads",
    "load_historical_premiums_global",
    "load_historical_premiums_us",
    "load_rating_table",
]

_RATING_SOURCE = (
    "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), ch. 8, "
    "tables 8.1 (market capitalisation below $5 billion) and 8.2 (above "
    "$5 billion); underlying data: Capital IQ, BondsOnline.com"
)


def load_rating_table(kind: str = "small") -> pd.DataFrame:
    """Interest coverage ratios, synthetic ratings and default spreads.

    Parameters
    ----------
    kind : {"small", "large"}, default "small"
        ``"small"``: non-financial firms with market capitalisation below
        $5 billion (table 8.1); ``"large"``: above $5 billion (table 8.2).
        Larger firms earn a given rating with a lower coverage ratio.

    Returns
    -------
    pandas.DataFrame
        Columns ``min_coverage`` and ``max_coverage`` (the interval
        ``[min, max)`` of EBIT / interest expense), ``rating`` (S&P scale)
        and ``default_spread`` (decimal spread over the risk-free rate),
        sorted from AAA to D. ``attrs["source"]`` and ``attrs["as_of"]``
        document the origin of the data.

    See Also
    --------
    investval.cost_of_capital.synthetic_rating : Look up a rating.

    Notes
    -----
    The spreads are those of January 2011. Pass an up-to-date table with
    the same columns to the ``table`` argument of the rating functions for
    current work.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 8, tables 8.1 and 8.2.

    Examples
    --------
    >>> from investval.datasets import load_rating_table
    >>> table = load_rating_table("large")
    >>> table.head(3)
       min_coverage  max_coverage rating  default_spread
    0           8.5           inf    AAA          0.0050
    1           6.5           8.5     AA          0.0065
    2           5.5           6.5     A+          0.0085
    >>> table.attrs["as_of"]
    '2011-01'
    """
    check_option(kind, "kind", ("small", "large"))
    path = resources.files(__name__) / "data" / "rating_spreads_2011.csv"
    with resources.as_file(path) as csv_path:
        frame = pd.read_csv(csv_path)
    frame = frame.loc[frame["table"] == kind].drop(columns="table")
    frame = frame.reset_index(drop=True)
    frame.attrs["source"] = _RATING_SOURCE
    frame.attrs["as_of"] = "2011-01"
    return frame
