"""Reference tables of book chapter 7: historical premiums and default spreads.

Loaded through :mod:`investval.datasets`. The numbers are the book's
(January 2011 or earlier) and reproduce its examples; they are not current
market data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "load_bond_default_spreads",
    "load_country_default_spreads",
    "load_historical_premiums_global",
    "load_historical_premiums_us",
]

_BOOK = "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), ch. 7"

# Table 7.3: historical risk premiums for the United States, 1928-2010.
# Columns: period, years, stocks minus T-bills (arithmetic, geometric,
# standard error of the arithmetic average), stocks minus T-bonds (same).
_US_PREMIUMS = (
    ("1928-2010", 83, 0.0762, 0.0567, 0.0225, 0.0603, 0.0431, 0.0238),
    ("1960-2010", 51, 0.0583, 0.0444, 0.0242, 0.0413, 0.0309, 0.0269),
    ("2000-2010", 11, 0.0137, -0.0079, 0.0673, -0.0226, -0.0411, 0.0900),
)

# Table 7.4: stocks minus long-term government bonds outside the United
# States (Dimson, Marsh and Staunton, 2010). Columns: geometric average,
# arithmetic average, standard error, standard deviation.
_GLOBAL_PREMIUMS = (
    ("Australia", 0.059, 0.078, 0.019, 0.198),
    ("Belgium", 0.025, 0.049, 0.020, 0.214),
    ("Canada", 0.037, 0.053, 0.017, 0.182),
    ("Denmark", 0.020, 0.034, 0.016, 0.172),
    ("Finland", 0.056, 0.092, 0.029, 0.303),
    ("France", 0.032, 0.056, 0.022, 0.229),
    ("Germany", 0.054, 0.088, 0.027, 0.284),
    ("Ireland", 0.029, 0.049, 0.019, 0.198),
    ("Italy", 0.037, 0.072, 0.028, 0.296),
    ("Japan", 0.050, 0.091, 0.031, 0.328),
    ("Netherlands", 0.035, 0.058, 0.021, 0.222),
    ("New Zealand", 0.038, 0.054, 0.017, 0.181),
    ("Norway", 0.025, 0.055, 0.027, 0.280),
    ("South Africa", 0.055, 0.072, 0.019, 0.196),
    ("Spain", 0.023, 0.043, 0.020, 0.208),
    ("Sweden", 0.038, 0.061, 0.021, 0.223),
    ("Switzerland", 0.021, 0.036, 0.017, 0.176),
    ("United Kingdom", 0.039, 0.052, 0.016, 0.170),
    ("United States", 0.044, 0.064, 0.019, 0.205),
    ("World ex-US", 0.038, 0.050, 0.015, 0.155),
    ("World", 0.038, 0.050, 0.015, 0.155),
)

# Table 7.5: sovereign default spreads, January 2011. Columns: Moody's
# local-currency rating, average spread of countries with that rating,
# market price of 10-year credit default swaps (NaN: not traded).
_COUNTRY_SPREADS = (
    ("Argentina", "B3", 0.0600, 0.0662),
    ("Brazil", "Baa3", 0.0200, 0.0159),
    ("Chile", "Aa3", 0.0070, 0.0100),
    ("China", "Aa3", 0.0070, 0.0099),
    ("India", "Ba1", 0.0240, np.nan),
    ("Indonesia", "Ba2", 0.0275, 0.0206),
    ("Malaysia", "A3", 0.0115, 0.0099),
    ("Peru", "Baa3", 0.0200, 0.0152),
    ("Poland", "A2", 0.0100, 0.0164),
    ("Russia", "Baa1", 0.0150, 0.0178),
    ("South Africa", "A3", 0.0115, 0.0165),
    ("Turkey", "Ba2", 0.0275, 0.0201),
)

# Table 7.6: default spreads and interest rates of 10-year corporate bonds,
# January 2011, with a 3.5 % 10-year T-bond rate (BondsOnline.com).
_BOND_SPREADS = (
    ("AAA", 0.0050, 0.0400),
    ("AA", 0.0065, 0.0415),
    ("A+", 0.0085, 0.0435),
    ("A", 0.0100, 0.0450),
    ("A-", 0.0110, 0.0460),
    ("BBB", 0.0160, 0.0510),
    ("BB+", 0.0300, 0.0650),
    ("BB", 0.0335, 0.0685),
    ("B+", 0.0375, 0.0725),
    ("B", 0.0500, 0.0850),
    ("B-", 0.0525, 0.0875),
    ("CCC", 0.0800, 0.1150),
    ("CC", 0.1000, 0.1350),
    ("C", 0.1200, 0.1550),
    ("D", 0.1500, 0.1850),
)


def load_historical_premiums_us() -> pd.DataFrame:
    """Historical equity risk premiums for the United States (table 7.3).

    Returns
    -------
    pandas.DataFrame
        One row per estimation period (``"1928-2010"``, ``"1960-2010"``,
        ``"2000-2010"``) with the columns ``n_years``,
        ``tbills_arithmetic``, ``tbills_geometric``,
        ``tbills_standard_error`` (stocks minus Treasury bills) and the same
        three columns with the prefix ``tbonds_`` (stocks minus Treasury
        bonds). Standard errors refer to the arithmetic averages.
        ``attrs["source"]`` and ``attrs["as_of"]`` record the origin.

    See Also
    --------
    investval.rates.historical_equity_risk_premium : Compute the premiums
        from returns.

    Notes
    -----
    The book settles on 4.31 %, the geometric premium of stocks over
    Treasury bonds in 1928-2010: a long period keeps the standard error
    down, the T-bond matches the risk-free rate used in valuation, and the
    geometric average suits long-term expected returns.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Historical risk premiums", table 7.3.

    Examples
    --------
    >>> from investval.datasets import load_historical_premiums_us
    >>> table = load_historical_premiums_us()
    >>> float(table.loc["1928-2010", "tbonds_geometric"])
    0.0431
    """
    frame = pd.DataFrame(
        list(_US_PREMIUMS),
        columns=[
            "period",
            "n_years",
            "tbills_arithmetic",
            "tbills_geometric",
            "tbills_standard_error",
            "tbonds_arithmetic",
            "tbonds_geometric",
            "tbonds_standard_error",
        ],
    ).set_index("period")
    frame.attrs["source"] = (
        f"{_BOOK}, table 7.3; underlying data: S&P and the Federal Reserve "
        "(Damodaran's histretSP.xls)"
    )
    frame.attrs["as_of"] = "2010"
    return frame


def load_historical_premiums_global() -> pd.DataFrame:
    r"""Historical equity risk premiums outside the United States (table 7.4).

    Returns
    -------
    pandas.DataFrame
        Indexed by country, with the columns ``geometric`` and
        ``arithmetic`` (average premium of stocks over long-term government
        bonds), ``standard_error`` of the arithmetic average and
        ``standard_deviation`` of the annual premiums.

    See Also
    --------
    investval.rates.risk_premium_standard_error : The standard error column
        from the standard deviation column.

    Notes
    -----
    The data come from Dimson, Marsh and Staunton (Credit Suisse Global
    Investment Returns Sourcebook 2011) and cover 1900-2010: every standard
    error equals the standard deviation over :math:`\sqrt{111}`. The
    Russian edition labels the period 1970-2010, which the standard errors
    contradict. The rows "World ex-US" and "World" are printed with
    identical numbers. Even over 111 years the standard errors are large;
    the book uses the table to show why historical premiums of young
    markets are unusable.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Historical risk premiums: other markets", table 7.4.

    Examples
    --------
    >>> from investval.datasets import load_historical_premiums_global
    >>> table = load_historical_premiums_global()
    >>> float(table.loc["Japan", "arithmetic"])
    0.091
    """
    frame = pd.DataFrame(
        list(_GLOBAL_PREMIUMS),
        columns=[
            "country",
            "geometric",
            "arithmetic",
            "standard_error",
            "standard_deviation",
        ],
    ).set_index("country")
    frame.attrs["source"] = (
        f"{_BOOK}, table 7.4; underlying data: E. Dimson, P. Marsh and "
        "M. Staunton, Credit Suisse Global Investment Returns Sourcebook 2011"
    )
    frame.attrs["as_of"] = "1900-2010"
    return frame


def load_country_default_spreads() -> pd.DataFrame:
    """Sovereign ratings, default spreads and CDS spreads (table 7.5).

    Returns
    -------
    pandas.DataFrame
        Indexed by country, with the columns ``rating`` (Moody's sovereign
        rating; the book needs the local-currency rating when it nets the
        spread out of a local bond yield), ``default_spread`` (average
        spread over the US Treasury rate of dollar bonds of governments
        with the same rating) and ``cds_spread`` (market price of 10-year
        credit default swaps; ``NaN`` where none traded).

    See Also
    --------
    investval.rates.riskfree_rate_government_bond : Use a spread to clean a
        local bond rate.
    investval.rates.country_risk_premium_combined : Scale a spread into an
        equity premium.

    Notes
    -----
    Ratings lag markets; CDS spreads react faster but are more volatile.
    The text gives India the rating Ba2 on p. 234 of the Russian edition,
    while the table (and the 2.40 % spread) belong to Ba1.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Measuring country risk premiums: default risk spreads",
       table 7.5.

    Examples
    --------
    >>> from investval.datasets import load_country_default_spreads
    >>> table = load_country_default_spreads()
    >>> table.loc["Brazil", "rating"], float(table.loc["Brazil", "default_spread"])
    ('Baa3', 0.02)
    """
    frame = pd.DataFrame(
        list(_COUNTRY_SPREADS),
        columns=["country", "rating", "default_spread", "cds_spread"],
    ).set_index("country")
    frame.attrs["source"] = (
        f"{_BOOK}, table 7.5; ratings: Moody's; CDS: market prices of 10-year contracts"
    )
    frame.attrs["as_of"] = "2011-01"
    return frame


def load_bond_default_spreads() -> pd.DataFrame:
    """Default spreads and interest rates by bond rating (table 7.6).

    Returns
    -------
    pandas.DataFrame
        One row per rating from AAA to D with the columns ``rating``,
        ``default_spread`` and ``interest_rate`` (pre-tax cost of 10-year
        debt: the 3.5 % T-bond rate of January 2011 plus the spread,
        ``attrs["riskfree_rate"]``).

    See Also
    --------
    investval.cost_of_capital.rating_default_spread : Look up the spread of
        a rating (``table="bonds"``).
    investval.cost_of_capital.synthetic_rating : Rating from the interest
        coverage ratio (tables 8.1 and 8.2 use the same spreads, without
        the BB+ class).

    Notes
    -----
    Spreads widen in recessions and narrow in expansions (figure 7.3) and
    can depend on maturity (figure 7.2); use a current table for live work
    (Damodaran publishes one every January).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Default spreads on bonds", table 7.6.

    Examples
    --------
    >>> from investval.datasets import load_bond_default_spreads
    >>> table = load_bond_default_spreads()
    >>> table.loc[table["rating"] == "BBB", "default_spread"].item()
    0.016
    """
    frame = pd.DataFrame(
        list(_BOND_SPREADS), columns=["rating", "default_spread", "interest_rate"]
    )
    frame.attrs["source"] = f"{_BOOK}, table 7.6; underlying data: BondsOnline.com"
    frame.attrs["as_of"] = "2011-01"
    frame.attrs["riskfree_rate"] = 0.035
    return frame
