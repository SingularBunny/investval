r"""Definitions and simple comparisons of multiples (book chapters 17-18).

Helpers for the first and the last of the four steps of relative valuation
(ch. 17): defining a multiple consistently, and controlling for differences
between firms with a *modified multiple* that divides the multiple by its
companion variable.

* :func:`enterprise_value` - market value of equity plus debt minus cash,
  the numerator of firm-value multiples;
* :func:`is_consistent_multiple` - the definitional consistency test: an
  equity value over an equity measure, or a firm value over a firm measure;
* :func:`peg_ratio` and :func:`pe_from_peg` - the PE divided by expected
  growth, and the PE a sector PEG implies for a firm;
* :func:`relative_multiple` - a multiple divided by the market's (relative
  PE, ch. 18);
* :func:`companion_variable` - the fundamental that drives each multiple
  most (ch. 20);
* :func:`pe_before_rd` - a PE that adds research and development back to
  earnings (ch. 18);
* :func:`ev_to_ebitda_cross_holdings` - EV/EBITDA corrected for majority
  and minority holdings in other firms (ch. 18);
* :func:`adjusted_book_value_of_equity` and :func:`tobins_q` - book value
  corrected for buybacks and goodwill, and market value over replacement
  cost (ch. 19);
* :func:`value_from_future_multiple` - today's value from a multiple applied
  to a forecast of earnings or revenue years ahead (ch. 18 and 20).

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 17,
   "Definitional tests" and "Controlling for differences across firms".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .._results import Result
from .._typing import FloatLike
from .._validation import apply_mask, domain_check, finalize
from ._inputs import prepare_inputs

__all__ = [
    "CrossHoldingsMultipleResult",
    "adjusted_book_value_of_equity",
    "companion_variable",
    "enterprise_value",
    "ev_to_ebitda_cross_holdings",
    "is_consistent_multiple",
    "pe_before_rd",
    "pe_from_peg",
    "peg_ratio",
    "relative_multiple",
    "tobins_q",
    "value_from_future_multiple",
]

# Numerators and denominators of multiples, classified by whose claim they
# measure (ch. 17, "Consistency", pp. 634-636 of the Russian edition).
_EQUITY_NUMERATORS = frozenset(
    {"price", "market_value_of_equity", "market_capitalization", "equity_value"}
)
_FIRM_NUMERATORS = frozenset({"enterprise_value", "firm_value", "value_of_firm"})
_EQUITY_DENOMINATORS = frozenset(
    {
        "eps",
        "net_income",
        "dps",
        "dividends",
        "fcfe",
        "book_value_of_equity",
        "book_value_per_share",
    }
)
_FIRM_DENOMINATORS = frozenset(
    {
        "ebit",
        "after_tax_ebit",
        "ebitda",
        "fcff",
        "revenue",
        "invested_capital",
        "book_value_of_capital",
        "replacement_cost",
    }
)


def enterprise_value(
    market_value_of_equity: FloatLike, debt: FloatLike, cash: FloatLike
) -> Any:
    r"""Enterprise value: the market value of the operating assets.

    .. math::

        EV = E + D - \text{Cash}.

    It is the numerator of the firm-value multiples (EV/EBITDA, EV/sales,
    EV/invested capital), so that the denominator - a measure of the
    operating business - matches it (ch. 17, "Consistency").

    Parameters
    ----------
    market_value_of_equity : float, array_like or pandas object
        Market value of equity (market capitalisation).
    debt : float, array_like or pandas object
        Debt, at market value when available (book value is the usual
        proxy).
    cash : float, array_like or pandas object
        Cash and marketable securities.

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value, in the currency of the inputs.

    See Also
    --------
    is_consistent_multiple : Which measures go with an enterprise value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Consistency".

    Examples
    --------
    >>> from investval.multiples import enterprise_value
    >>> enterprise_value(800.0, 300.0, 100.0)
    1000.0
    """
    e, d, c = prepare_inputs(
        market_value_of_equity=market_value_of_equity, debt=debt, cash=cash
    )
    return finalize(e + d - c)


def is_consistent_multiple(numerator: str, denominator: str) -> bool:
    """Definitional consistency test of a multiple.

    A multiple is consistently defined when its numerator and denominator
    measure the same claim: an equity value (price, market value of equity)
    over an equity measure (EPS, net income, book value of equity), or a
    firm value (enterprise value) over a firm measure (operating income,
    EBITDA, revenue, invested capital). Price over EBITDA fails the test:
    with it, highly levered firms look cheap (ch. 17, p. 635 of the Russian
    edition). Price over sales fails it too, since revenues belong to
    lenders as well as stockholders (ch. 20).

    Parameters
    ----------
    numerator : str
        One of ``"price"``, ``"market_value_of_equity"``,
        ``"market_capitalization"``, ``"equity_value"`` (equity) or
        ``"enterprise_value"``, ``"firm_value"``, ``"value_of_firm"``
        (firm).
    denominator : str
        One of ``"eps"``, ``"net_income"``, ``"dps"``, ``"dividends"``,
        ``"fcfe"``, ``"book_value_of_equity"``, ``"book_value_per_share"``
        (equity) or ``"ebit"``, ``"after_tax_ebit"``, ``"ebitda"``,
        ``"fcff"``, ``"revenue"``, ``"invested_capital"``,
        ``"book_value_of_capital"``, ``"replacement_cost"`` (firm).

    Returns
    -------
    bool
        True when both measure the same claim.

    Raises
    ------
    ValueError
        If a measure is not one of the names above.

    See Also
    --------
    enterprise_value : The firm-value numerator.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Definitional tests".

    Examples
    --------
    >>> from investval.multiples import is_consistent_multiple
    >>> is_consistent_multiple("enterprise_value", "ebitda")
    True
    >>> is_consistent_multiple("price", "ebitda")
    False
    """
    numerators = _EQUITY_NUMERATORS | _FIRM_NUMERATORS
    denominators = _EQUITY_DENOMINATORS | _FIRM_DENOMINATORS
    if numerator not in numerators:
        raise ValueError(
            f"unknown numerator {numerator!r}; expected one of {sorted(numerators)}"
        )
    if denominator not in denominators:
        raise ValueError(
            f"unknown denominator {denominator!r}; expected one of "
            f"{sorted(denominators)}"
        )
    return (numerator in _EQUITY_NUMERATORS) == (denominator in _EQUITY_DENOMINATORS)


def peg_ratio(pe: FloatLike, growth: FloatLike) -> Any:
    r"""PEG ratio: the PE divided by the expected growth rate in percent.

    .. math::

        PEG = \frac{PE}{100\, g}.

    The growth-adjusted PE is the most widely used *modified multiple*: it
    lets firms with different growth be compared on one number (ch. 17).
    Comparing PEGs assumes that the firms are alike in everything else
    (risk, payout) and that PE rises linearly with growth, which the
    fundamentals do not support (ch. 18, "PEG ratios").

    Parameters
    ----------
    pe : float, array_like or pandas object
        Price-earnings ratio.
    growth : float, array_like or pandas object
        Expected growth rate of earnings per share as a decimal (0.095 for
        9.5 %); the ratio follows the market convention of dividing by the
        rate in percent. Must be positive.

    Returns
    -------
    float, ndarray or pandas object
        PEG ratio.

    Raises
    ------
    ValueError
        If ``growth <= 0`` and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    pe_from_peg : The inverse: the PE implied by a PEG.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Modified multiples"; ch. 18, "PEG ratios".

    Examples
    --------
    Coca-Cola Bottling in 2001 (book illustration 17.1): a trailing PE of
    29.18 and expected growth of 9.5 %:

    >>> from investval.multiples import peg_ratio
    >>> round(peg_ratio(29.18, 0.095), 2)
    3.07
    """
    pe, g = prepare_inputs(pe=pe, growth=growth)
    mask = domain_check(g <= 0.0, "growth must be positive for a PEG ratio")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = pe / (100.0 * g)
    return finalize(apply_mask(result, mask))


def pe_from_peg(peg: FloatLike, growth: FloatLike) -> Any:
    r"""PE ratio implied by a PEG ratio and the firm's expected growth.

    .. math::

        PE = PEG \times 100\, g.

    Applying the average PEG of a sector to a firm's expected growth gives
    the PE the firm would trade at if the sector priced growth linearly
    (ch. 17, illustration 17.1).

    Parameters
    ----------
    peg : float, array_like or pandas object
        PEG ratio, for example the average of comparable firms.
    growth : float, array_like or pandas object
        Expected growth rate of earnings per share as a decimal; must be
        positive.

    Returns
    -------
    float, ndarray or pandas object
        Implied PE ratio.

    Raises
    ------
    ValueError
        If ``growth <= 0`` and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    peg_ratio : PE over growth.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Modified multiples".

    Examples
    --------
    Andres Wines (book illustration 17.1): the sector's average PEG of 2.00
    and expected growth of 3.5 % imply a PE of 7.00, below the actual 8.96:

    >>> from investval.multiples import pe_from_peg
    >>> round(pe_from_peg(2.00, 0.035), 2)
    7.0
    """
    peg, g = prepare_inputs(peg=peg, growth=growth)
    mask = domain_check(g <= 0.0, "growth must be positive for a PEG ratio")
    result = peg * 100.0 * g
    return finalize(apply_mask(result, mask))


def relative_multiple(multiple: FloatLike, benchmark: FloatLike) -> Any:
    r"""A multiple relative to the market's (or a sector's) multiple.

    .. math::

        \text{relative multiple} = \frac{M_{firm}}{M_{market}}.

    The relative PE is used to compare firms across time or across markets
    whose overall level of multiples differs: a firm whose relative PE has
    always been about 1.5 looks cheap when it falls to 1.2, other things
    being equal (ch. 18, "Relative PE ratios").

    Parameters
    ----------
    multiple : float, array_like or pandas object
        Multiple of the firm.
    benchmark : float, array_like or pandas object
        Multiple of the market or the sector over the same period; must be
        positive.

    Returns
    -------
    float, ndarray or pandas object
        The ratio of the two.

    Raises
    ------
    ValueError
        If ``benchmark <= 0`` and the ``invalid`` option is ``"raise"``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "Relative PE ratios".

    Examples
    --------
    >>> from investval.multiples import relative_multiple
    >>> relative_multiple(30.0, 15.0)
    2.0
    """
    m, b = prepare_inputs(multiple=multiple, benchmark=benchmark)
    mask = domain_check(b <= 0.0, "benchmark multiple must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = m / b
    return finalize(apply_mask(result, mask))


# Companion variables: the fundamental that best explains each multiple (ch. 20,
# box "Companion variables and modified multiples", p. 764 of the Russian
# edition; ch. 17-19 for the determinants).
_COMPANION_VARIABLES = {
    "pe": "growth",
    "peg": "growth",
    "pbv": "roe",
    "ps": "net_margin",
    "ev_to_ebitda": "reinvestment_rate",
    "ev_to_invested_capital": "roc",
    "ev_to_sales": "after_tax_operating_margin",
}


def companion_variable(multiple: str) -> str:
    """The fundamental that drives a multiple most (its companion variable).

    Each multiple depends on growth, risk and cash flow potential, but one
    of them usually dominates the differences across firms (ch. 17,
    "Companion variables"; ch. 20, box on companion variables): expected
    growth for the PE, the return on equity for price to book, the net
    margin for price to sales, the reinvestment rate for EV/EBITDA, the
    return on capital for EV/invested capital and the after-tax operating
    margin for EV/sales. A *modified multiple* divides the multiple by its
    companion variable (the PEG ratio); a mismatch between the two
    (:func:`investval.multiples.mismatch_matrix`) flags firms that may be
    mispriced.

    Parameters
    ----------
    multiple : str
        One of ``"pe"``, ``"peg"``, ``"pbv"``, ``"ps"``, ``"ev_to_ebitda"``,
        ``"ev_to_invested_capital"``, ``"ev_to_sales"``.

    Returns
    -------
    str
        Name of the companion variable, in the parameter vocabulary of the
        library (``"growth"``, ``"roe"``, ``"net_margin"``,
        ``"reinvestment_rate"``, ``"roc"``, ``"after_tax_operating_margin"``).

    Raises
    ------
    ValueError
        If ``multiple`` is not one of the names above.

    Notes
    -----
    The book finds the companion variable either as the fundamental with
    the highest t-statistic in a market regression of the multiple, or by
    dividing net income (equity multiples) or after-tax operating income
    (firm multiples) by the denominator of the multiple.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Companion variables and modified multiples".

    Examples
    --------
    >>> from investval.multiples import companion_variable
    >>> companion_variable("pbv")
    'roe'
    """
    if multiple not in _COMPANION_VARIABLES:
        raise ValueError(
            f"unknown multiple {multiple!r}; expected one of "
            f"{sorted(_COMPANION_VARIABLES)}"
        )
    return _COMPANION_VARIABLES[multiple]


def pe_before_rd(
    market_value_of_equity: FloatLike,
    net_income: FloatLike,
    rd_expense: FloatLike,
    *,
    rd_amortization: FloatLike = 0.0,
) -> Any:
    r"""PE ratio with research and development added back to earnings.

    Accounting expenses research and development, so firms that spend
    heavily on it report low earnings and high (or meaningless) PE ratios.
    Some analysts compute the PE on earnings before R&D; the complete
    adjustment capitalises R&D and subtracts the amortisation of the
    research asset (ch. 9), ch. 18:

    .. math::

        PE = \frac{\text{market value of equity}}
                  {\text{net income} + R\&D - \text{amortisation of R\&D}}.

    Parameters
    ----------
    market_value_of_equity : float, array_like or pandas object
        Market value of equity (or price per share).
    net_income : float, array_like or pandas object
        Net income (or earnings per share), on the same basis; may be
        negative.
    rd_expense : float, array_like or pandas object
        Research and development expensed in the period, on the same basis.
    rd_amortization : float, array_like or pandas object, default 0.0
        Amortisation of capitalised research assets (see
        :func:`investval.accounting.capitalize_rd`). The default gives the
        PE before R&D; the book's note that this is an incomplete
        adjustment is why the parameter exists.

    Returns
    -------
    float, ndarray or pandas object
        Adjusted PE ratio.

    Raises
    ------
    ValueError
        If the adjusted earnings are not positive and the ``invalid``
        option is ``"raise"``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "Price earnings ratios before R&D".

    Examples
    --------
    Amylin Pharmaceuticals in May 2011 (book illustration 18.13): a price
    of $13.28 and a loss of $1.05 a share, about $0.15 a share before R&D
    (R&D of about $1.20 a share):

    >>> from investval.multiples import pe_before_rd
    >>> round(pe_before_rd(13.28, -1.05, 1.20), 2)
    88.53
    """
    v, ni, rd, amort = prepare_inputs(
        market_value_of_equity=market_value_of_equity,
        net_income=net_income,
        rd_expense=rd_expense,
        rd_amortization=rd_amortization,
    )
    earnings = ni + rd - amort
    mask = domain_check(
        earnings <= 0.0, "earnings adjusted for R&D must be positive for a PE ratio"
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = v / earnings
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class CrossHoldingsMultipleResult(Result):
    """EV/EBITDA of a firm with cross holdings, measured four ways.

    Attributes
    ----------
    consolidated : float, ndarray or pandas object
        As reported: market value of the parent's equity plus consolidated
        debt minus cash, over consolidated EBITDA. Too high with minority
        holdings (their value is in the numerator, their EBITDA is not),
        too low with majority holdings (100 % of the subsidiary's EBITDA
        against the parent's share of its equity).
    parent_only : float, ndarray or pandas object
        The parent's own operations: the value of both holdings and the
        subsidiary's debt and cash removed from the numerator, the
        subsidiary's EBITDA from the denominator. Compare with the parent's
        sector.
    proportional : float, ndarray or pandas object
        The parent's share of everything: the parent's operations plus the
        held shares of each holding's enterprise value over the same shares
        of their EBITDA. Compare with firms with similar holdings.
    consolidated_adjusted : float, ndarray or pandas object
        The consolidated firm: the market value of the minority interest in
        the subsidiary added, the minority holding removed, over
        consolidated EBITDA. Compare with the subsidiary's sector when
        parent and subsidiary are in the same business.
    parent_ebitda : float, ndarray or pandas object
        Consolidated EBITDA minus the subsidiary's.
    proportional_ebitda : float, ndarray or pandas object
        The parent's EBITDA plus the held shares of the holdings' EBITDA.
    """

    consolidated: Any
    parent_only: Any
    proportional: Any
    consolidated_adjusted: Any
    parent_ebitda: Any
    proportional_ebitda: Any


def ev_to_ebitda_cross_holdings(
    market_value_of_equity: FloatLike,
    debt: FloatLike,
    cash: FloatLike,
    ebitda: FloatLike,
    *,
    majority_stake: FloatLike = 0.0,
    majority_equity_value: FloatLike = 0.0,
    majority_debt: FloatLike = 0.0,
    majority_cash: FloatLike = 0.0,
    majority_ebitda: FloatLike = 0.0,
    minority_stake: FloatLike = 0.0,
    minority_equity_value: FloatLike = 0.0,
    minority_debt: FloatLike = 0.0,
    minority_cash: FloatLike = 0.0,
    minority_ebitda: FloatLike = 0.0,
) -> CrossHoldingsMultipleResult:
    r"""EV/EBITDA corrected for holdings in other firms.

    A majority holding is consolidated: the parent's statements show 100 %
    of the subsidiary's EBITDA and debt while the parent's market value
    includes only its share of the subsidiary's equity. A minority holding
    is not: its value is in the parent's market value, its EBITDA is not in
    the parent's. Either way the reported EV/EBITDA is inconsistent. The
    book offers three consistent alternatives (ch. 18, illustration 18.14):

    .. math::

        \text{parent only} &= \frac{E - s_1 E_1 - s_2 E_2 + (D - D_1)
                                    - (C - C_1)}{EBITDA - EBITDA_1}, \\
        \text{proportional} &= \frac{E + (D - D_1) - (C - C_1)
            + s_1 (D_1 - C_1) + s_2 (D_2 - C_2)}
            {EBITDA - EBITDA_1 + s_1 EBITDA_1 + s_2 EBITDA_2}, \\
        \text{consolidated} &= \frac{E + (1 - s_1) E_1 - s_2 E_2 + D - C}
                                    {EBITDA},

    where :math:`E, D, C, EBITDA` are the parent's market value of equity
    and its consolidated debt, cash and EBITDA, index 1 is the
    consolidated subsidiary (stake :math:`s_1`), index 2 the minority
    holding (stake :math:`s_2`), and :math:`E_1, E_2` the market (or
    estimated) values of their equity. Which one to use depends on the
    comparable firms.

    Parameters
    ----------
    market_value_of_equity : float, array_like or pandas object
        Market value of the parent's equity.
    debt : float, array_like or pandas object
        Consolidated debt (includes the subsidiary's).
    cash : float, array_like or pandas object
        Consolidated cash (includes the subsidiary's).
    ebitda : float, array_like or pandas object
        Consolidated EBITDA (includes 100 % of the subsidiary's).
    majority_stake : float, array_like or pandas object, default 0.0
        Share of the consolidated subsidiary owned by the parent.
    majority_equity_value : float, array_like or pandas object, default 0.0
        Market value of 100 % of the subsidiary's equity.
    majority_debt : float, array_like or pandas object, default 0.0
        The subsidiary's debt.
    majority_cash : float, array_like or pandas object, default 0.0
        The subsidiary's cash.
    majority_ebitda : float, array_like or pandas object, default 0.0
        The subsidiary's EBITDA.
    minority_stake : float, array_like or pandas object, default 0.0
        Share owned in the minority holding.
    minority_equity_value : float, array_like or pandas object, default 0.0
        Market (or estimated) value of 100 % of the minority holding's
        equity.
    minority_debt : float, array_like or pandas object, default 0.0
        The minority holding's debt.
    minority_cash : float, array_like or pandas object, default 0.0
        The minority holding's cash.
    minority_ebitda : float, array_like or pandas object, default 0.0
        The minority holding's EBITDA.

    Returns
    -------
    CrossHoldingsMultipleResult
        The reported multiple, the three corrected ones and the parent's
        and proportional EBITDA.

    Raises
    ------
    ValueError
        If an EBITDA denominator is not positive and the ``invalid`` option
        is ``"raise"``.

    See Also
    --------
    enterprise_value : The numerator without holdings.
    investval.multiples.ev_to_ebitda_stable : The fundamental multiple.

    Notes
    -----
    The book's own numbers for illustration 18.14 differ in three places:
    it prints 5.7 for the parent-only expression, which evaluates to 4.97;
    its proportional multiple (4.37) removes all of the subsidiary's debt
    from the numerator and adds none of the holdings' debt, although its
    denominator keeps their shares of EBITDA; and its consolidated
    expression (4.21) drops the subsidiary's debt and omits the minority
    holding that its text says to subtract. The formulas above keep each
    numerator consistent with its denominator.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "Enterprise value to EBITDA multiple: definition".

    Examples
    --------
    Segovia (book illustration 18.14): market value of equity $1,529
    million, consolidated debt and EBITDA $500 million each, of which $150
    million of debt and $180 million of EBITDA belong to Seville
    Television (51 % owned, market value $459 million); 15 % of LatinWorks
    (equity value $370.25 million, debt $100 million, EBITDA $120 million):

    >>> from investval.multiples import ev_to_ebitda_cross_holdings
    >>> res = ev_to_ebitda_cross_holdings(
    ...     1529.0, 500.0, 0.0, 500.0,
    ...     majority_stake=0.51, majority_equity_value=459.0,
    ...     majority_debt=150.0, majority_ebitda=180.0,
    ...     minority_stake=0.15, minority_equity_value=370.25,
    ...     minority_debt=100.0, minority_ebitda=120.0,
    ... )
    >>> round(res.consolidated, 2), round(res.parent_only, 2)
    (4.06, 4.97)
    >>> round(res.proportional, 2), round(res.consolidated_adjusted, 2)
    (4.58, 4.4)
    """
    (e, d, c, x, s1, e1, d1, c1, x1, s2, e2, d2, c2, x2) = prepare_inputs(
        market_value_of_equity=market_value_of_equity,
        debt=debt,
        cash=cash,
        ebitda=ebitda,
        majority_stake=majority_stake,
        majority_equity_value=majority_equity_value,
        majority_debt=majority_debt,
        majority_cash=majority_cash,
        majority_ebitda=majority_ebitda,
        minority_stake=minority_stake,
        minority_equity_value=minority_equity_value,
        minority_debt=minority_debt,
        minority_cash=minority_cash,
        minority_ebitda=minority_ebitda,
    )
    parent_ebitda = x - x1
    proportional_ebitda = parent_ebitda + s1 * x1 + s2 * x2
    message = "EBITDA must be positive for the multiple to be meaningful"
    mask_cons = domain_check(x <= 0.0, f"consolidated {message}")
    mask_parent = domain_check(parent_ebitda <= 0.0, f"parent {message}")
    mask_prop = domain_check(proportional_ebitda <= 0.0, f"proportional {message}")
    parent_debt, parent_cash = d - d1, c - c1
    with np.errstate(divide="ignore", invalid="ignore"):
        consolidated = (e + d - c) / x
        parent_only = (
            e - s1 * e1 - s2 * e2 + parent_debt - parent_cash
        ) / parent_ebitda
        proportional = (
            e + parent_debt - parent_cash + s1 * (d1 - c1) + s2 * (d2 - c2)
        ) / proportional_ebitda
        adjusted = (e + (1.0 - s1) * e1 - s2 * e2 + d - c) / x
    return CrossHoldingsMultipleResult(
        consolidated=finalize(apply_mask(consolidated, mask_cons)),
        parent_only=finalize(apply_mask(parent_only, mask_parent)),
        proportional=finalize(apply_mask(proportional, mask_prop)),
        consolidated_adjusted=finalize(apply_mask(adjusted, mask_cons)),
        parent_ebitda=finalize(parent_ebitda),
        proportional_ebitda=finalize(proportional_ebitda),
    )


def adjusted_book_value_of_equity(
    book_value_of_equity: FloatLike,
    *,
    goodwill: FloatLike = 0.0,
    buybacks: FloatLike = 0.0,
) -> Any:
    r"""Book value of equity corrected for acquisitions and stock buybacks.

    .. math::

        BV_{adjusted} = BV - \text{goodwill} + \text{buybacks}.

    Acquisitions add goodwill to book value, and buybacks reduce book value
    by the market value of the shares bought back; both make PBV ratios
    hard to compare across firms with different histories (ch. 19, box
    "Book value and buybacks"). Removing goodwill and adding back the
    buybacks puts firms on a common footing.

    Parameters
    ----------
    book_value_of_equity : float, array_like or pandas object
        Reported book value of common equity (without preferred stock).
    goodwill : float, array_like or pandas object, default 0.0
        Goodwill from acquisitions.
    buybacks : float, array_like or pandas object, default 0.0
        Market value of the shares bought back over the years.

    Returns
    -------
    float, ndarray or pandas object
        Adjusted book value of equity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 19, "Price-to-book value: definition".

    Examples
    --------
    A firm with a market value of 100 and a book value of 50 (PBV 2)
    borrows 25 to buy back stock: market value 75, book value 25, so the
    PBV jumps to 3 although nothing else changed (ch. 19). Adding the
    buyback back restores the comparison:

    >>> from investval.multiples import adjusted_book_value_of_equity
    >>> 75 / adjusted_book_value_of_equity(25.0, buybacks=25.0)
    1.5
    """
    bv, gw, bb = prepare_inputs(
        book_value_of_equity=book_value_of_equity, goodwill=goodwill, buybacks=buybacks
    )
    return finalize(bv - gw + bb)


def tobins_q(market_value: FloatLike, replacement_cost: FloatLike) -> Any:
    r"""Tobin's Q: market value of assets over their replacement cost.

    .. math::

        Q = \frac{\text{market value of installed assets}}
                 {\text{replacement cost of installed assets}}.

    A Q above one means the assets earn more than their cost of capital
    (positive net present value); below one, the firm is using its assets
    poorly, and low-Q firms are more likely to be acquired and
    restructured. Unlike the PBV, it is not distorted by inflation or
    technological change, but replacement cost is hard to estimate except
    for mature firms with mostly installed assets (book value adjusted for
    inflation is the usual proxy), ch. 19.

    Parameters
    ----------
    market_value : float, array_like or pandas object
        Market value of the firm's assets: market value of equity plus
        market value of debt.
    replacement_cost : float, array_like or pandas object
        Cost of replacing the assets in place; must be positive. The common
        approximation by the book value of total assets is biased (it
        includes current liabilities that the numerator lacks).

    Returns
    -------
    float, ndarray or pandas object
        Tobin's Q.

    Raises
    ------
    ValueError
        If ``replacement_cost <= 0`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    investval.multiples.ev_to_invested_capital_stable : Market value over
        book value of capital.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 19, "Tobin's Q: market value / replacement cost".

    Examples
    --------
    >>> from investval.multiples import tobins_q
    >>> tobins_q(1200.0, 1000.0)
    1.2
    """
    v, rc = prepare_inputs(market_value=market_value, replacement_cost=replacement_cost)
    mask = domain_check(rc <= 0.0, "replacement_cost must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = v / rc
    return finalize(apply_mask(result, mask))


def value_from_future_multiple(
    future_metric: FloatLike,
    multiple: FloatLike,
    discount_rate: FloatLike,
    n_years: FloatLike,
) -> Any:
    r"""Value today from a multiple applied to a metric expected years ahead.

    Firms with losses or negligible revenue today cannot be valued with a
    current multiple. Forecast the metric (earnings, revenue) for a year in
    which the firm will look like today's mature comparables, apply their
    current multiple to get the value in that year, and discount it back
    (ch. 18, "PE on future earnings"; ch. 20, "Future revenue multiples"):

    .. math::

        V_0 = \frac{X_n \times M}{(1 + r)^n}.

    Discount equity values (PE, PS) at the cost of equity and enterprise
    values (EV/sales, EV/EBITDA) at the cost of capital.

    Parameters
    ----------
    future_metric : float, array_like or pandas object
        Forecast of the metric in year *n* (earnings per share, revenue).
    multiple : float, array_like or pandas object
        Multiple of comparable firms today (or a multiple predicted for
        year *n* from a regression on margins and growth).
    discount_rate : float, array_like or pandas object
        Discount rate per year.
    n_years : float, array_like or pandas object
        Years until the forecast year.

    Returns
    -------
    float, ndarray or pandas object
        Present value of the value in year *n*.

    Raises
    ------
    ValueError
        If ``discount_rate <= -1`` and the ``invalid`` option is
        ``"raise"``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Future revenue multiples".

    Examples
    --------
    Tesla Motors (book, ch. 20): revenue of $4,877 million expected in ten
    years, comparables at 0.82 times sales, discounted at about 10 % (the
    book divides by 2.5945):

    >>> from investval.multiples import value_from_future_multiple
    >>> round(value_from_future_multiple(4877.0, 0.82, 2.5945**0.1 - 1, 10))
    1541
    """
    x, m, r, n = prepare_inputs(
        future_metric=future_metric,
        multiple=multiple,
        discount_rate=discount_rate,
        n_years=n_years,
    )
    mask = domain_check(r <= -1.0, "discount_rate must be greater than -1 (-100 %)")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = x * m / (1.0 + r) ** n
    return finalize(apply_mask(result, mask))
