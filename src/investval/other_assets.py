r"""Valuing other assets: franchises, key persons, copyrights, collectibles (book chapter 27).

Every asset can be valued with the tools of the rest of the book; what
changes is which tool fits. The chapter sorts assets into three groups [1]_:

1. **Assets that generate cash flows** - a franchise or licence (a New York
   taxi medallion), a business built around a person (a dental practice, a
   restaurant and its chef), a copyright or trademark. They are valued with
   discounted cash flows, often over a finite life and with no terminal
   value. The pieces are in the rest of the library:
   :func:`investval.cashflows.fcff` for the cash flow,
   :func:`investval.tvm.growing_perpetuity_present_value` for a perpetual
   franchise, :func:`investval.tvm.growing_annuity_present_value` for a
   finite one and :func:`investval.dcf.ddm_two_stage` (with a payout ratio
   of one) for two growth phases. This module adds
   :func:`key_person_value`, the value lost if the key person leaves, and
   :func:`split_cash_flow_value`, for cash flows whose parts carry different
   risks.
2. **Assets that do not generate cash flows** - art, collectibles, coins,
   wine. They have no intrinsic value and are priced against comparable
   sales (:func:`comparable_sales_value`); :func:`art_returns` and
   :func:`art_correlations` hold the book's tables on art as an investment.
3. **Assets with option characteristics** - work by an unknown artist, a
   copyright that could become a hit, an off-Broadway show. Value them with
   :mod:`investval.options`.

:func:`asset_valuation_approach` encodes the classification.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 27,
   "Valuing other assets".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._results import Result
from ._typing import FloatLike
from ._validation import (
    align_pandas,
    apply_mask,
    as_1d,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)

__all__ = [
    "SplitCashFlowResult",
    "art_correlations",
    "art_returns",
    "asset_valuation_approach",
    "comparable_sales_value",
    "key_person_value",
    "split_cash_flow_value",
]


def key_person_value(
    value_with_key_person: FloatLike,
    value_without_key_person: FloatLike,
    *,
    relative: bool = False,
) -> Any:
    r"""Value that depends on a key person: the firm with them minus without them.

    Expensive restaurants and their chefs, service businesses and the people
    who provide the service, funds and their star managers: the business is
    valued twice, once with the key person and once without, with
    reasonable assumptions about how much revenue and cash flow would be
    lost. A buyer who will run the business without the seller should pay
    the second value.

    Parameters
    ----------
    value_with_key_person : float, array_like or pandas object
        Value of the business as it runs with the key person.
    value_without_key_person : float, array_like or pandas object
        Value of the business without the key person.
    relative : bool, default False
        Return the loss as a fraction of the value with the key person (a
        key-person discount) instead of an amount.

    Returns
    -------
    float, ndarray or pandas object
        :math:`V_{with} - V_{without}`, or :math:`1 - V_{without} / V_{with}`
        when ``relative`` is True.

    Raises
    ------
    ValueError
        If ``relative`` is True, ``value_with_key_person`` is not positive
        and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.tvm.growing_annuity_present_value : Value of a finite-life
        practice.
    investval.dcf.ddm_two_stage : Two growth phases with full payout.

    Notes
    -----
    In the extreme, when all the value comes from one person, it can fall to
    zero when that person leaves or dies. Keeping the seller on for a
    transition period is worth something to the buyer, who may be asked to
    pay more for it.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 27, "Valuing firms with a personal component" and illustrations
       27.2-27.3.

    Examples
    --------
    A dental practice (book illustration 27.2): $123,600 of after-tax cash
    flow next year growing 3 % for ten years at a 10 % cost of capital with
    the current dentist; $61,800 with a new one, who loses 20 % of the
    revenue:

    >>> from investval.other_assets import key_person_value
    >>> from investval.tvm import growing_annuity_present_value
    >>> with_dentist = growing_annuity_present_value(123_600.0, 0.10, 0.03, 10)
    >>> without = growing_annuity_present_value(61_800.0, 0.10, 0.03, 10)
    >>> round(with_dentist), round(without)
    (850831, 425415)
    >>> round(key_person_value(with_dentist, without), 2)
    425415.36
    >>> key_person_value(with_dentist, without, relative=True)
    0.5
    """
    w, wo = prepare(value_with_key_person, value_without_key_person)
    if not relative:
        return finalize(w - wo)
    mask = domain_check(
        w <= 0.0, "value_with_key_person must be positive for a relative loss"
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = 1.0 - wo / w
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class SplitCashFlowResult(Result):
    """Outcome of :func:`split_cash_flow_value`.

    Attributes
    ----------
    value : float
        Sum of the present values of all components.
    component_values : ndarray or pandas.Series
        Present value of each component.
    cash_flows : pandas.DataFrame
        Cash flow of each component, years along the rows.
    present_values : pandas.DataFrame
        Present value of each component's cash flow of each year.
    """

    value: float
    component_values: Any
    cash_flows: pd.DataFrame
    present_values: pd.DataFrame


def split_cash_flow_value(
    cash_flows: Any, fractions: Any, discount_rates: Any
) -> SplitCashFlowResult:
    r"""Value a cash flow stream whose parts carry different risks.

    A share of the cash flows that is predictable (sales to institutions
    with standing orders) is discounted at a low rate and the volatile rest
    (sales to the public) at a higher one; the asset is worth the sum (ch.
    27, illustration 27.4).

    Parameters
    ----------
    cash_flows : array_like or pandas.Series of shape (n,)
        Total cash flows of years 1, ..., n (no terminal value: copyrights,
        licences and patents end). A Series keeps its index.
    fractions : array_like or pandas.Series of shape (k,)
        Share of every year's cash flow in each component; non-negative and
        adding up to one. A Series names the components.
    discount_rates : float, array_like or pandas.Series of shape (k,)
        Discount rate of each component. A Series is matched to a Series
        ``fractions`` by label.

    Returns
    -------
    SplitCashFlowResult
        Total value, the value of each component and the year-by-year cash
        flows and present values.

    Raises
    ------
    ValueError
        If the shapes do not match, or (under the default ``invalid``
        option) a fraction is negative, the fractions do not add up to one
        or a rate is not above -1. Under the ``"nan"`` and ``"warn"``
        options invalid fractions blank every output (the values and both
        tables); an invalid rate blanks its component's present values.

    See Also
    --------
    investval.dcf.discount_cash_flows : One rate for the whole stream.
    investval.options.option_to_delay : Copyrights, licences and patents
        whose value lies in an unlikely success (option characteristics).

    Notes
    -----
    .. math::

        V = \sum_{j=1}^{k} \sum_{t=1}^{n} \frac{w_j \, CF_t}{(1 + r_j)^t}.

    Copyrights and trademarks also bear the costs of enforcing exclusivity
    (legal and monitoring costs, and the revenue lost to infringement that
    cannot be stopped); take them out of the cash flows.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 27, "Valuing trademarks, copyrights and licences" and
       illustration 27.4.

    Examples
    --------
    The copyright of *Investment Valuation* (book illustration 27.4):
    $150,000 a year for three years and $100,000 for two, 40 % of it stable
    (7 %) and 60 % volatile (10 %):

    >>> from investval.other_assets import split_cash_flow_value
    >>> res = split_cash_flow_value(
    ...     [150_000.0] * 3 + [100_000.0] * 2, [0.40, 0.60], [0.07, 0.10]
    ... )
    >>> res.component_values.round().tolist(), round(res.value)
    ([216494.0, 302053.0], 518547)
    """
    if isinstance(fractions, pd.Series) and isinstance(discount_rates, pd.Series):
        discount_rates = discount_rates.reindex(fractions.index)
    flows, index = as_1d(cash_flows, "cash_flows")
    shares, labels = as_1d(fractions, "fractions")
    n, k = flows.size, shares.size
    rates = np.asarray(discount_rates, dtype=np.float64)
    try:
        rates = np.array(np.broadcast_to(rates, (k,)), dtype=np.float64)
    except ValueError as exc:
        raise ValueError(
            f"discount_rates must be a scalar or have one rate per component ({k}); "
            f"got shape {rates.shape}"
        ) from exc
    mask = combine_masks(
        domain_check(bool(np.any(shares < 0.0)), "fractions must be non-negative"),
        domain_check(
            not np.isclose(shares.sum(), 1.0, rtol=0.0, atol=1e-9),
            "fractions must add up to one",
        ),
    )
    rate_mask = domain_check(
        rates <= -1.0, "discount_rates must be greater than -1 (-100 %)"
    )
    if rate_mask is not None:
        rates = np.where(np.asarray(rate_mask, dtype=bool), np.nan, rates)
    years = np.arange(1, n + 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        parts = flows[:, None] * shares[None, :]
        pv = parts / (1.0 + rates[None, :]) ** years[:, None]
    if mask is not None:
        # Invalid fractions make every split invalid: blank the tables too,
        # not only the values computed from them.
        parts = np.full_like(parts, np.nan)
        pv = np.full_like(pv, np.nan)
    component_values = pv.sum(axis=0)
    value = float(component_values.sum())
    rows = index if index is not None else pd.RangeIndex(1, n + 1, name="year")
    columns = labels if labels is not None else pd.RangeIndex(k, name="component")
    return SplitCashFlowResult(
        value=value,
        component_values=(
            pd.Series(component_values, index=labels, name="present_value")
            if labels is not None
            else component_values
        ),
        cash_flows=pd.DataFrame(parts, index=rows, columns=columns),
        present_values=pd.DataFrame(pv, index=rows, columns=columns),
    )


def comparable_sales_value(
    prices: Any,
    *,
    groups: Any = None,
    group: Any = None,
    statistic: str = "mean",
) -> float:
    r"""Value of an asset from the prices paid for comparable assets.

    Assets that generate no cash flows (collectibles, art, rare coins,
    wine) have no intrinsic value; their price is read from recent sales of
    similar items, restricted to items like the one being valued (same
    artist, same condition).

    Parameters
    ----------
    prices : array_like or pandas.Series of shape (n,)
        Prices of the comparable sales; missing prices are ignored.
    groups : array_like or pandas.Series of shape (n,), optional
        A category of each sale (condition, grade, edition). Two Series are
        matched by label.
    group : object, optional
        The category of the asset to value; only sales in this category are
        used. Give both ``groups`` and ``group`` or neither.
    statistic : {"mean", "median"}, default "mean"
        Central value of the prices. The book averages comparables
        (ch. 26-27); the median resists the odd extreme sale.

    Returns
    -------
    float
        Mean or median price of the selected sales.

    Raises
    ------
    ValueError
        If ``statistic`` is unknown, only one of ``groups`` and ``group`` is
        given, the lengths differ, or no sale is in ``group``.

    See Also
    --------
    investval.real_estate.comparable_property_value : Comparables with
        standardized prices.

    Notes
    -----
    Comparables for such assets are hard to find, markets are illiquid and
    private (reported prices are unreliable), differences are often matters
    of perception, and prices depend on scarcity: one more Honus Wagner card
    found in an attic changes the price of all of them. Judge the seller's
    reputation too: forgeries and misdescribed items are common.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 27, "Assets that do not generate cash flows" and end-of-chapter
       problem 5.

    Examples
    --------
    Eight eBay sales of a Ken Griffey Jr. rookie card (book, ch. 27,
    problem 5); the card for sale is in good condition:

    >>> from investval.other_assets import comparable_sales_value
    >>> prices = [800.0, 200.0, 550.0, 500.0, 850.0, 400.0, 350.0, 650.0]
    >>> condition = [
    ...     "excellent",
    ...     "poor",
    ...     "good",
    ...     "good",
    ...     "excellent",
    ...     "good",
    ...     "poor",
    ...     "excellent",
    ... ]
    >>> round(comparable_sales_value(prices, groups=condition, group="good"), 2)
    483.33
    """
    check_option(statistic, "statistic", ("mean", "median"))
    if (groups is None) != (group is None):
        raise ValueError("groups and group go together; give both or neither")
    prices, groups = align_pandas(prices, groups)
    values, _ = as_1d(prices, "prices")
    if groups is not None:
        labels = np.asarray(groups, dtype=object)
        if labels.shape != values.shape:
            raise ValueError(
                f"groups must have the length of prices ({values.size}); got "
                f"{labels.size}"
            )
        selected = labels == group
        if not np.any(selected):
            raise ValueError(f"no comparable sale in group {group!r}")
        values = values[selected]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(np.mean(values) if statistic == "mean" else np.median(values))


def asset_valuation_approach(
    *, generates_cash_flows: bool, contingent_value: bool = False
) -> str:
    """Valuation approach that suits an asset, by the chapter's classification.

    Parameters
    ----------
    generates_cash_flows : bool
        Whether the asset is expected to generate cash flows for its owner.
    contingent_value : bool, default False
        Whether much of its value depends on an uncertain future event (an
        unknown artist becoming famous, a book or show becoming a hit).

    Returns
    -------
    str
        ``"option"`` for assets with contingent value (option pricing, on
        top of their cash flow or relative value), ``"dcf"`` for assets that
        generate cash flows, ``"relative"`` for the others (comparable
        sales).

    Raises
    ------
    TypeError
        If a flag is not a boolean.

    See Also
    --------
    comparable_sales_value : Relative valuation of collectibles.
    split_cash_flow_value : Discounted cash flows of different risk.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 27, introduction.

    Examples
    --------
    >>> from investval.other_assets import asset_valuation_approach
    >>> asset_valuation_approach(generates_cash_flows=True)
    'dcf'
    >>> asset_valuation_approach(generates_cash_flows=False)
    'relative'
    """
    for name, flag in (
        ("generates_cash_flows", generates_cash_flows),
        ("contingent_value", contingent_value),
    ):
        if not isinstance(flag, (bool, np.bool_)):
            raise TypeError(f"{name} must be True or False; got {flag!r}")
    if contingent_value:
        return "option"
    return "dcf" if generates_cash_flows else "relative"


# Table 27.1, p. 1062 of the Russian edition: Mei and Moses art index and the
# S&P 500, annual mean returns and standard deviations.
_ART_RETURNS = (
    ("1875-2010", 0.0463, 0.4430, 0.0802, 0.1779),
    ("1910-2010", 0.0567, 0.2840, 0.0779, 0.1909),
    ("1960-2010", 0.0949, 0.1710, 0.1110, 0.1706),
)

# Table 27.2, p. 1063 of the Russian edition: correlations, 1961-2010.
_ART_LABELS = ("Art", "S&P 500", "Treasury bonds")
_ART_CORRELATIONS = ((1.00, 0.13, -0.01), (0.13, 1.00, 0.05), (-0.01, 0.05, 1.00))


def art_returns() -> pd.DataFrame:
    """Returns on art and on stocks over three periods (book table 27.1).

    Returns
    -------
    pandas.DataFrame
        One row per period (``"1875-2010"``, ``"1910-2010"``,
        ``"1960-2010"``) with ``art_mean``, ``art_standard_deviation``,
        ``stocks_mean`` and ``stocks_standard_deviation`` (annual, as
        decimals), and ``attrs["source"]`` and ``attrs["as_of"]``. A new
        copy on every call.

    See Also
    --------
    art_correlations : Correlations of art with stocks and bonds.

    Notes
    -----
    Art has earned less than stocks; its volatility fell in the last fifty
    years, perhaps because more sales were recorded. A low correlation with
    stocks earns it at most a small place in a diversified portfolio.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 27, table 27.1 (Mei and Moses art index).

    Examples
    --------
    >>> from investval.other_assets import art_returns
    >>> art_returns().loc["1960-2010", ["art_mean", "stocks_mean"]]
    art_mean       0.0949
    stocks_mean    0.1110
    Name: 1960-2010, dtype: float64
    """
    table = pd.DataFrame(
        [row[1:] for row in _ART_RETURNS],
        index=[row[0] for row in _ART_RETURNS],
        columns=[
            "art_mean",
            "art_standard_deviation",
            "stocks_mean",
            "stocks_standard_deviation",
        ],
    )
    table.attrs["source"] = (
        "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), table 27.1, "
        "from the Mei and Moses art index"
    )
    table.attrs["as_of"] = "2010"
    return table


def art_correlations() -> pd.DataFrame:
    """Correlations of art with stocks and Treasury bonds, 1961-2010 (book table 27.2).

    Returns
    -------
    pandas.DataFrame
        Symmetric correlation matrix of art, the S&P 500 and Treasury bonds,
        with ``attrs["source"]`` and ``attrs["as_of"]``. A new copy on every
        call.

    See Also
    --------
    art_returns : Returns on art and stocks.
    investval.risk.two_asset_portfolio_variance : Risk of a portfolio that
        adds art.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 27, table 27.2 (Mei and Moses).

    Examples
    --------
    >>> from investval.other_assets import art_correlations
    >>> float(art_correlations().loc["Art", "S&P 500"])
    0.13
    """
    table = pd.DataFrame(
        np.array(_ART_CORRELATIONS), index=list(_ART_LABELS), columns=list(_ART_LABELS)
    )
    table.attrs["source"] = (
        "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), table 27.2, "
        "from Mei and Moses"
    )
    table.attrs["as_of"] = "1961-2010"
    return table
