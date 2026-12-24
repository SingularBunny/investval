r"""From the value of the operating assets to the value per share (book chapter 16).

A discounted cash flow valuation of the firm (chapter 15) values its
operating assets. Chapter 16 of the book walks from there to the value of a
share:

.. math::

    \text{firm value} = \text{operating assets} + \text{cash} +
    \text{cross holdings} + \text{other non-operating assets},

.. math::

    \text{equity value} = \text{firm value} - \text{debt} -
    \text{minority interests} - \text{preferred stock} - \text{other claims},

.. math::

    \text{value per share} = \frac{\text{equity value} -
    \text{value of employee options}}{\text{shares outstanding}}.

:func:`equity_bridge` takes the whole walk. The other functions value its
pieces:

* **Cash and marketable securities.** Cash that earns a fair return for its
  risk is worth its face value and must not be discounted at the cost of
  capital of the operating assets. A discount is justified for cash
  invested below the market rate (:func:`cash_value_low_return`), for cash
  that managers are expected to waste on bad acquisitions
  (:func:`cash_value_mistrusted`) and for cash trapped abroad, which owes a
  tax on repatriation (:func:`cash_value_trapped`). A closed-end fund trades
  at a premium or discount to its holdings that reflects its excess return
  (:func:`closed_end_fund_premium`).
* **Holdings in other firms.** Value each holding separately and take the
  firm's share of it (:func:`cross_holding_value`; private holdings at the
  price-to-book ratio of their sector, :func:`cross_holding_value_from_book`);
  for consolidated subsidiaries subtract the minority's share at estimated
  market value, not book value (:func:`minority_interest_value`).
* **Other assets and claims.** The after-tax surplus of an overfunded
  pension plan (:func:`pension_surplus_value`); the expected cost of
  lawsuits and other contingent liabilities (:func:`expected_liability`).
* **Employee options.** The fully diluted
  (:func:`value_per_share_fully_diluted`) and treasury stock
  (:func:`value_per_share_treasury_stock`) approaches, and the approach the
  book recommends: value the options with an option pricing model adjusted
  for dilution, subtract them from the equity value and divide by the shares
  outstanding (:func:`employee_options_value`,
  :func:`value_per_share_option_value`).
* **Voting rights.** Split the equity value between voting and non-voting
  shares (:func:`voting_share_values`).

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 16,
   "Estimating equity value per share".
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._typing import FloatLike
from .._validation import (
    align_pandas,
    apply_mask,
    combine_masks,
    domain_check,
    finalize,
    is_pandas,
    prepare,
)
from ..exceptions import ConvergenceError

__all__ = [
    "EquityBridgeResult",
    "ValuePerShareResult",
    "VotingSharesResult",
    "cash_value_low_return",
    "cash_value_mistrusted",
    "cash_value_trapped",
    "closed_end_fund_premium",
    "cross_holding_value",
    "cross_holding_value_from_book",
    "employee_options_value",
    "equity_bridge",
    "expected_liability",
    "minority_interest_value",
    "pension_surplus_value",
    "value_per_share_fully_diluted",
    "value_per_share_option_value",
    "value_per_share_treasury_stock",
    "voting_share_values",
]


def _outside_unit_interval(x: Any) -> Any:
    """True where ``x`` is not between 0 and 1 (a share or a probability)."""
    return (x < 0.0) | (x > 1.0)


def _scalar(value: Any, name: str) -> float:
    """Convert a scalar input of a model function; arrays are a structural error."""
    if isinstance(value, (pd.Series, pd.DataFrame)) or np.ndim(value) != 0:
        raise TypeError(f"{name} must be a scalar in value_per_share_option_value")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number; got {value!r}") from exc


# ---------------------------------------------------------------------------
# From operating assets to value per share
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class EquityBridgeResult(Result):
    """Walk from the value of the operating assets to the value per share.

    Every field is a float for scalar inputs and an array or pandas object
    when the inputs are; the input fields are echoed back after coercion
    (and alignment of pandas labels).

    Attributes
    ----------
    operating_asset_value : float, ndarray or pandas object
        Value of the operating assets, for example from a discounted cash
        flow valuation of the firm.
    cash : float, ndarray or pandas object
        Cash and marketable securities.
    cross_holdings : float, ndarray or pandas object
        Value of the holdings in other firms.
    other_assets : float, ndarray or pandas object
        Other non-operating assets (unutilised land, a pension surplus).
    firm_value : float, ndarray or pandas object
        ``operating_asset_value + cash + cross_holdings + other_assets``.
    debt : float, ndarray or pandas object
        Debt subtracted, including the debt value of leases.
    minority_interests : float, ndarray or pandas object
        Minority's share of consolidated subsidiaries.
    preferred_stock : float, ndarray or pandas object
        Value of preferred stock.
    other_claims : float, ndarray or pandas object
        Other non-equity claims (lawsuits, underfunded pensions, deferred
        taxes).
    equity_value : float, ndarray or pandas object
        ``firm_value - debt - minority_interests - preferred_stock -
        other_claims``.
    options_value : float, ndarray or pandas object
        Value of the employee options and warrants outstanding.
    common_equity_value : float, ndarray or pandas object
        ``equity_value - options_value``, the value of the common stock.
    shares_outstanding : float, ndarray, pandas object or None
        Shares outstanding, ``None`` if not given.
    value_per_share : float, ndarray or pandas object
        ``common_equity_value / shares_outstanding``; ``nan`` without a
        share count.
    """

    operating_asset_value: Any
    cash: Any
    cross_holdings: Any
    other_assets: Any
    firm_value: Any
    debt: Any
    minority_interests: Any
    preferred_stock: Any
    other_claims: Any
    equity_value: Any
    options_value: Any
    common_equity_value: Any
    shares_outstanding: Any
    value_per_share: Any


def equity_bridge(
    operating_asset_value: FloatLike,
    shares_outstanding: FloatLike | None = None,
    *,
    cash: FloatLike = 0.0,
    cross_holdings: FloatLike = 0.0,
    other_assets: FloatLike = 0.0,
    debt: FloatLike = 0.0,
    minority_interests: FloatLike = 0.0,
    preferred_stock: FloatLike = 0.0,
    other_claims: FloatLike = 0.0,
    options_value: FloatLike = 0.0,
) -> EquityBridgeResult:
    r"""Value of equity and value per share from the value of the operating assets.

    A valuation of the firm with free cash flows to the firm values only the
    operating assets. Chapter 16 adds the non-operating assets to get the
    value of the firm, subtracts the claims that are not common equity to get
    the value of equity, subtracts the value of the employee options and
    warrants and divides by the shares outstanding.

    Parameters
    ----------
    operating_asset_value : float, array_like or pandas object
        Value of the operating assets. Must exclude the income of anything
        added below (the interest on cash, the earnings of unconsolidated
        holdings, those of consolidated subsidiaries valued separately), or
        it is counted twice.
    shares_outstanding : float, array_like or pandas object, optional
        Shares outstanding, the primary count (not fully diluted when the
        options are valued separately). Omitted, the value per share is
        ``nan``.
    cash : float, array_like or pandas object, default 0.0
        Cash and marketable securities at their market value; see
        :func:`cash_value_low_return`, :func:`cash_value_mistrusted` and
        :func:`cash_value_trapped` for the cases that justify a discount.
    cross_holdings : float, array_like or pandas object, default 0.0
        Value of minority holdings in other firms and of consolidated
        subsidiaries valued separately (:func:`cross_holding_value`).
    other_assets : float, array_like or pandas object, default 0.0
        Other non-operating assets: unutilised assets at market value, the
        after-tax pension surplus (:func:`pension_surplus_value`).
    debt : float, array_like or pandas object, default 0.0
        Debt, at least the debt used to compute the cost of capital; if
        operating leases were treated as debt there, include their debt
        value. Debt the firm is expected to borrow in the future is not a
        claim today and is not subtracted.
    minority_interests : float, array_like or pandas object, default 0.0
        Minority's claim on consolidated subsidiaries, preferably at
        estimated market value (:func:`minority_interest_value`).
    preferred_stock : float, array_like or pandas object, default 0.0
        Market value of preferred stock (if not traded, preferred dividends
        over the cost of preferred stock).
    other_claims : float, array_like or pandas object, default 0.0
        Other claims that are not debt: the expected cost of lawsuits
        (:func:`expected_liability`), underfunded pension and health care
        obligations, deferred tax liabilities (discounted to when they are
        expected to be paid).
    options_value : float, array_like or pandas object, default 0.0
        Value of employee options and warrants outstanding, after tax
        (:func:`employee_options_value`).

    Returns
    -------
    EquityBridgeResult
        The components, ``firm_value``, ``equity_value``,
        ``common_equity_value`` and ``value_per_share``.

    Raises
    ------
    ValueError
        If ``shares_outstanding`` is not positive and the ``invalid`` option
        is ``"raise"``.
    TypeError
        If an input is not numeric.

    See Also
    --------
    value_per_share_option_value : Value per share with the options valued
        by an option pricing model.
    value_per_share_fully_diluted, value_per_share_treasury_stock : The
        simpler, biased ways of allowing for options.

    Notes
    -----
    .. math::

        V_{firm} = V_{op} + \text{cash} + \text{cross holdings} +
        \text{other assets},

    .. math::

        E = V_{firm} - D - MI - PS - \text{other claims}, \qquad
        \text{value per share} = \frac{E - \text{options}}{n}.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Value of nonoperating assets", "Firm value and equity value"
       and "Management and employee options".

    Examples
    --------
    Telesp (book illustration 15.1), BR millions:

    >>> from investval.dcf import equity_bridge
    >>> equity_bridge(25901.0, cash=1557.0, debt=5519.0).equity_value
    21939.0

    Gerdau Steel (illustration 15.4), $ millions, with minority interests in
    consolidated subsidiaries and 1,681.12 million shares:

    >>> res = equity_bridge(
    ...     26996.0, 1681.12, cash=2403.0, debt=9788.0, minority_interests=2599.0
    ... )
    >>> res.equity_value, round(res.value_per_share, 2)
    (17012.0, 10.12)
    """
    names = (
        "operating_asset_value",
        "shares_outstanding",
        "cash",
        "cross_holdings",
        "other_assets",
        "debt",
        "minority_interests",
        "preferred_stock",
        "other_claims",
        "options_value",
    )
    op, n, c, x, oa, d, mi, ps, oc, ov = prepare(
        operating_asset_value,
        shares_outstanding,
        cash,
        cross_holdings,
        other_assets,
        debt,
        minority_interests,
        preferred_stock,
        other_claims,
        options_value,
        names=names,
    )
    firm = op + c + x + oa
    equity = firm - d - mi - ps - oc
    common = equity - ov
    if n is None:
        per_share = common * np.nan
    else:
        mask = domain_check(n <= 0.0, "shares_outstanding must be positive")
        with np.errstate(divide="ignore", invalid="ignore"):
            per_share = apply_mask(common / n, mask)
    return EquityBridgeResult(
        operating_asset_value=finalize(op),
        cash=finalize(c),
        cross_holdings=finalize(x),
        other_assets=finalize(oa),
        firm_value=finalize(firm),
        debt=finalize(d),
        minority_interests=finalize(mi),
        preferred_stock=finalize(ps),
        other_claims=finalize(oc),
        equity_value=finalize(equity),
        options_value=finalize(ov),
        common_equity_value=finalize(common),
        shares_outstanding=finalize(n),
        value_per_share=finalize(per_share),
    )


# ---------------------------------------------------------------------------
# Cash and marketable securities
# ---------------------------------------------------------------------------


def cash_value_low_return(
    cash: FloatLike, cash_yield: FloatLike, required_return: FloatLike
) -> Any:
    r"""Value of cash invested at a rate below the market rate for its risk.

    Cash that earns a fair return is worth its face value. Cash invested
    below the market rate (idle balances of small firms, deposits in
    markets where Treasury bills are not available) is worth only the
    present value of its income, a perpetuity:

    .. math::

        \text{value} = \frac{\text{cash} \times \text{cash yield}}
        {\text{required return}}.

    The shortfall, cash minus this value, is what paying the cash out to
    stockholders would add to the value of the firm.

    Parameters
    ----------
    cash : float, array_like or pandas object
        Cash balance.
    cash_yield : float, array_like or pandas object
        Rate the cash actually earns; must be non-negative.
    required_return : float, array_like or pandas object
        Market rate for the risk of the investment (the risk-free rate for
        riskless investments); must be positive.

    Returns
    -------
    float, ndarray or pandas object
        Value of the cash. A yield above the required return gives a value
        above face value, the mark of a positive net present value
        investment.

    Raises
    ------
    ValueError
        If ``required_return`` is not positive or ``cash_yield`` is negative
        and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    cash_value_mistrusted : Discount for managers who may waste the cash.
    equity_bridge : Adds the cash to the value of the operating assets.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Cash and near-cash investments" ("Should you ever discount
       cash?").

    Examples
    --------
    Book illustration 16.2: $200 million earning 3 % when the risk-free rate
    is 4.5 %; the firm is worth $1,333 million instead of $1,400 million:

    >>> from investval.dcf import cash_value_low_return
    >>> round(cash_value_low_return(200.0, 0.03, 0.045), 2)
    133.33
    """
    c, y, k = prepare(
        cash,
        cash_yield,
        required_return,
        names=("cash", "cash_yield", "required_return"),
    )
    mask = combine_masks(
        domain_check(k <= 0.0, "required_return must be positive"),
        domain_check(y < 0.0, "cash_yield must be non-negative"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = c * y / k
    return finalize(apply_mask(result, mask))


def cash_value_mistrusted(
    cash: FloatLike, change_in_probability: FloatLike, expected_overpayment: FloatLike
) -> Any:
    r"""Value of cash in the hands of managers expected to misuse it.

    Holding cash is value-neutral in itself, but a large balance can tempt
    managers with a record of poor acquisitions into overpaying for another
    one. Investors who expect this value the cash at a discount:

    .. math::

        \text{value} = \text{cash} - \Delta p \times \text{expected overpayment},

    where :math:`\Delta p` is the increase in the probability of a bad
    acquisition that the cash creates. The discount is largest in firms with
    poor investment prospects and poor management, and absent where
    management is trusted.

    Parameters
    ----------
    cash : float, array_like or pandas object
        Cash balance.
    change_in_probability : float, array_like or pandas object
        Increase in the probability of a value-destroying acquisition caused
        by the cash; between 0 and 1.
    expected_overpayment : float, array_like or pandas object
        Expected overpayment (negative net present value) of such an
        acquisition; non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Value of the cash.

    Raises
    ------
    ValueError
        If the probability is outside [0, 1] or the overpayment is negative
        and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    cash_value_low_return : Discount for cash earning below the market rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Cash and near-cash investments" ("Should you ever discount
       cash?").

    Examples
    --------
    Book illustration 16.3: the cash raises the probability of a bad
    acquisition from 0 to 30 % and the market expects an overpayment of
    $50 million; the firm is worth $1,385 million instead of $1,400 million:

    >>> from investval.dcf import cash_value_mistrusted
    >>> cash_value_mistrusted(200.0, 0.30, 50.0)
    185.0
    """
    c, p, o = prepare(
        cash,
        change_in_probability,
        expected_overpayment,
        names=("cash", "change_in_probability", "expected_overpayment"),
    )
    mask = combine_masks(
        domain_check(
            _outside_unit_interval(p), "change_in_probability must be between 0 and 1"
        ),
        domain_check(o < 0.0, "expected_overpayment must be non-negative"),
    )
    return finalize(apply_mask(c - p * o, mask))


def cash_value_trapped(
    trapped_cash: FloatLike, repatriation_tax_rate: FloatLike
) -> Any:
    r"""Value of cash held abroad, net of the tax due when it is brought home.

    US firms owe the difference between the US tax rate and the foreign one
    when they repatriate foreign earnings, so many leave the cash in foreign
    subsidiaries ("trapped cash"). The conservative approach values it net
    of that differential tax:

    .. math::

        \text{value} = \text{trapped cash} \times (1 - t_{differential}).

    Two caveats: firms rarely disclose how much of their cash is trapped,
    and the tax is uncertain in the long run (tax rates change; tax holidays
    have allowed cash home at low rates).

    Parameters
    ----------
    trapped_cash : float, array_like or pandas object
        Cash held in foreign subsidiaries.
    repatriation_tax_rate : float, array_like or pandas object
        Differential tax rate due on repatriation; between 0 and 1.

    Returns
    -------
    float, ndarray or pandas object
        After-tax value of the cash.

    Raises
    ------
    ValueError
        If the tax rate is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    equity_bridge : Adds the cash to the value of the operating assets.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Cash and near-cash investments".

    Examples
    --------
    $20 billion trapped abroad with a 20 % differential tax (book, ch. 16):

    >>> from investval.dcf import cash_value_trapped
    >>> cash_value_trapped(20.0, 0.20)
    16.0
    """
    c, t = prepare(
        trapped_cash,
        repatriation_tax_rate,
        names=("trapped_cash", "repatriation_tax_rate"),
    )
    mask = domain_check(
        _outside_unit_interval(t), "repatriation_tax_rate must be between 0 and 1"
    )
    return finalize(apply_mask(c * (1.0 - t), mask))


def closed_end_fund_premium(
    fund_return: FloatLike,
    expected_return: FloatLike,
    portfolio_value: FloatLike,
    *,
    n_years: FloatLike | None = None,
) -> Any:
    r"""Premium or discount of a closed-end fund to the value of its holdings.

    Marketable securities are normally worth their market value, with no
    premium or discount. Closed-end funds are the exception: their business
    is picking securities, so a fund that keeps earning more than its risk
    warrants deserves a premium and one that keeps earning less a discount,
    the present value of the excess return:

    .. math::

        \text{premium} = \frac{(r_{fund} - r_{expected}) \, V}{r_{expected}}

    if it lasts forever, or an annuity over ``n_years`` if the fund is
    expected to be liquidated or to return to normal by then:

    .. math::

        \text{premium} = (r_{fund} - r_{expected}) \, V \,
        \frac{1 - (1 + r_{expected})^{-n}}{r_{expected}}.

    Parameters
    ----------
    fund_return : float, array_like or pandas object
        Return the fund is expected to earn on its holdings.
    expected_return : float, array_like or pandas object
        Return it should earn for their risk (the expected return of the
        market it invests in); must be positive.
    portfolio_value : float, array_like or pandas object
        Market value of the securities the fund holds.
    n_years : float, array_like or pandas object, optional
        Years the excess return lasts; ``None`` (the default) for ever.
        Must be non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Premium (positive) or discount (negative) in the units of
        ``portfolio_value``; divide by it for a percentage.

    Raises
    ------
    ValueError
        If ``expected_return`` is not positive or ``n_years`` is negative and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.tvm.annuity_present_value : The annuity factor.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Investments in risky securities" ("Should there be a premium
       or discount on marketable securities?").

    Examples
    --------
    Rising Asia (book illustration 16.5): $4 billion of Asian stocks
    expected to earn 12 %, a fund expected to lag by 2 % forever. The book
    prints the discount of $667 million (16.67 %):

    >>> from investval.dcf import closed_end_fund_premium
    >>> round(closed_end_fund_premium(0.10, 0.12, 4000.0), 2)
    -666.67

    If the underperformance ends after ten years the discount is smaller:

    >>> round(closed_end_fund_premium(0.10, 0.12, 4000.0, n_years=10), 2)
    -452.02
    """
    f, k, v, n = prepare(
        fund_return,
        expected_return,
        portfolio_value,
        n_years,
        names=("fund_return", "expected_return", "portfolio_value", "n_years"),
    )
    mask = domain_check(k <= 0.0, "expected_return must be positive")
    if n is not None:
        mask = combine_masks(
            mask, domain_check(n < 0.0, "n_years must be non-negative")
        )
    excess = (f - k) * v
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Share of the perpetuity earned in n years, the annuity factor times
        # k: 1 - (1 + k)**-n, computed without losing digits near k = 0.
        horizon = 1.0 if n is None else -np.expm1(-n * np.log1p(k))
        result = excess * horizon / k
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Holdings in other firms
# ---------------------------------------------------------------------------


def cross_holding_value(equity_value: FloatLike, ownership: FloatLike) -> Any:
    r"""Value of a stake in another firm, the firm's share of its equity.

    The book's rule for every kind of holding (passive minority, active
    minority, majority with consolidation) is the same: value the equity of
    each firm held separately, with its own cost of capital, growth and
    reinvestment, and add the proportional share to the value of the
    parent:

    .. math::

        \text{value of holding} = \text{ownership} \times E_{held}.

    For a consolidated subsidiary, first strip its income, assets and debt
    out of the parent's consolidated statements, or it is counted twice.
    When holdings are many and traded, their market values are a
    time-saving substitute for estimated ones.

    Parameters
    ----------
    equity_value : float, array_like or pandas object
        Value (estimated or market) of the equity of the firm held.
    ownership : float, array_like or pandas object
        Share of that equity owned; between 0 and 1.

    Returns
    -------
    float, ndarray or pandas object
        Value of the holding.

    Raises
    ------
    ValueError
        If ``ownership`` is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    cross_holding_value_from_book : Private holdings at a sector multiple.
    minority_interest_value : The other owners' share of a subsidiary.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Holdings in other firms" ("Valuing cross holdings in other
       firms").

    Examples
    --------
    Segovia Entertainment's 51 % of Seville Television, whose equity is
    worth $900 million (book illustration 16.6):

    >>> from investval.dcf import cross_holding_value
    >>> cross_holding_value(900.0, 0.51)
    459.0

    Hyundai Heavy's 17.60 % of Hyundai Merchant Marine, market value
    KRW 4,806 billion (illustration 16.7):

    >>> round(cross_holding_value(4806.0, 0.176), 2)
    845.86
    """
    e, w = prepare(equity_value, ownership, names=("equity_value", "ownership"))
    mask = domain_check(_outside_unit_interval(w), "ownership must be between 0 and 1")
    return finalize(apply_mask(w * e, mask))


def cross_holding_value_from_book(
    book_value: FloatLike, price_to_book: FloatLike
) -> Any:
    r"""Value of a holding in a private firm at the price-to-book ratio of its sector.

    Information on private firms held by a public one is often too thin for
    a discounted cash flow valuation. The book's shortcut applies the
    price-to-book ratio at which public firms in the same business trade to
    the book value of the holding; with dozens of holdings it can be applied
    to their total book value.

    .. math::

        \text{value of holding} = \text{book value} \times P/BV_{sector}.

    Parameters
    ----------
    book_value : float, array_like or pandas object
        Book value of the holding.
    price_to_book : float, array_like or pandas object
        Price-to-book ratio of comparable public firms; non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Estimated market value of the holding.

    Raises
    ------
    ValueError
        If ``price_to_book`` is negative and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    cross_holding_value : Holdings valued from the equity of the firm held.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, box "Valuing private cross holdings", and illustration 16.7.

    Examples
    --------
    Five private biotechnology holdings with a book value of $50 million,
    in a sector trading at ten times book (book, ch. 16, box):

    >>> from investval.dcf import cross_holding_value_from_book
    >>> cross_holding_value_from_book(50.0, 10.0)
    500.0

    Hyundai Samho, KRW 1,068.50 billion of book value at 1.80 times book
    (illustration 16.7):

    >>> round(cross_holding_value_from_book(1068.50, 1.80), 2)
    1923.3
    """
    bv, pbv = prepare(book_value, price_to_book, names=("book_value", "price_to_book"))
    mask = domain_check(pbv < 0.0, "price_to_book must be non-negative")
    return finalize(apply_mask(bv * pbv, mask))


def minority_interest_value(
    subsidiary_equity_value: FloatLike, ownership: FloatLike
) -> Any:
    r"""Value of the minority's claim on a consolidated subsidiary.

    A parent that owns more than half of a subsidiary consolidates all of
    it, so the value of the consolidated operating assets includes the
    share owned by others, which must be subtracted:

    .. math::

        MI = (1 - \text{ownership}) \times E_{subsidiary}.

    Use the estimated (or market) value of the subsidiary's equity. The
    minority interest on the balance sheet is the same share of its book
    value and misstates the claim.

    Parameters
    ----------
    subsidiary_equity_value : float, array_like or pandas object
        Value of the subsidiary's equity (book value reproduces the
        accounting minority interest).
    ownership : float, array_like or pandas object
        Parent's share of the subsidiary; between 0 and 1.

    Returns
    -------
    float, ndarray or pandas object
        Value of the minority interest.

    Raises
    ------
    ValueError
        If ``ownership`` is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    cross_holding_value : The parent's share.
    equity_bridge : Subtracts minority interests from the value of the firm.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Holdings in other firms" ("Valuing cross holdings in other
       firms").

    Examples
    --------
    Segovia owns 51 % of Seville Television (book illustration 16.6). At
    Seville's book equity of $250 million the minority interest is the
    accounting one; at its estimated equity value of $900 million it is
    larger:

    >>> from investval.dcf import minority_interest_value
    >>> (
    ...     minority_interest_value(250.0, 0.51),
    ...     round(minority_interest_value(900.0, 0.51)),
    ... )
    (122.5, 441)
    """
    e, w = prepare(
        subsidiary_equity_value,
        ownership,
        names=("subsidiary_equity_value", "ownership"),
    )
    mask = domain_check(_outside_unit_interval(w), "ownership must be between 0 and 1")
    return finalize(apply_mask((1.0 - w) * e, mask))


# ---------------------------------------------------------------------------
# Other non-operating assets and claims
# ---------------------------------------------------------------------------


def pension_surplus_value(surplus: FloatLike, withdrawal_tax_rate: FloatLike) -> Any:
    r"""After-tax value of the surplus of an overfunded pension plan.

    Pension assets in excess of the obligations belong to the stockholders,
    but withdrawing them is taxed (and socially costly). The book adds the
    surplus net of that tax to the value of the firm:

    .. math::

        \text{value} = \text{surplus} \times (1 - t_{withdrawal}).

    An underfunded plan is a claim instead; subtract the deficit through
    ``other_claims`` in :func:`equity_bridge`.

    Parameters
    ----------
    surplus : float, array_like or pandas object
        Pension fund assets minus pension obligations.
    withdrawal_tax_rate : float, array_like or pandas object
        Tax rate on the withdrawal of the surplus; between 0 and 1.

    Returns
    -------
    float, ndarray or pandas object
        Value added to the firm.

    Raises
    ------
    ValueError
        If the tax rate is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    equity_bridge : Adds the surplus as ``other_assets``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Other nonoperating assets" ("Pension fund assets").

    Examples
    --------
    $1 billion of overfunding and a 50 % tax on withdrawals (book, ch. 16):

    >>> from investval.dcf import pension_surplus_value
    >>> pension_surplus_value(1000.0, 0.50)
    500.0
    """
    s, t = prepare(
        surplus, withdrawal_tax_rate, names=("surplus", "withdrawal_tax_rate")
    )
    mask = domain_check(
        _outside_unit_interval(t), "withdrawal_tax_rate must be between 0 and 1"
    )
    return finalize(apply_mask(s * (1.0 - t), mask))


def expected_liability(
    probability: FloatLike,
    damages: FloatLike,
    *,
    discount_rate: FloatLike = 0.0,
    n_years: FloatLike = 0.0,
) -> Any:
    r"""Expected value of a contingent claim, such as a lawsuit, on the firm.

    A firm that may lose a lawsuit owes its expected cost: the probability
    of losing times the damages, discounted when the payment is years away:

    .. math::

        \text{expected liability} = \frac{p \times \text{damages}}
        {(1 + r)^{n}}.

    Subtract it from the value of the firm (``other_claims`` in
    :func:`equity_bridge`). With ``probability=1`` the same formula
    discounts a deferred tax liability to the year it is expected to be
    paid, for example when the firm reaches stable growth.

    Parameters
    ----------
    probability : float, array_like or pandas object
        Probability that the claim must be paid; between 0 and 1.
    damages : float, array_like or pandas object
        Amount payable if it must.
    discount_rate : float, array_like or pandas object, default 0.0
        Discount rate for a payment expected in the future; greater than -1.
    n_years : float, array_like or pandas object, default 0.0
        Years until the payment; non-negative. The default 0 pays now.

    Returns
    -------
    float, ndarray or pandas object
        Expected (present) value of the claim.

    Raises
    ------
    ValueError
        If the probability is outside [0, 1], ``discount_rate <= -1`` or
        ``n_years`` is negative and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    equity_bridge : Subtracts the claim as ``other_claims``.
    investval.tvm.present_value : The discounting.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Firm value and equity value" ("What should be subtracted?").

    Examples
    --------
    A 10 % chance of losing a lawsuit with $1 billion of damages (book,
    ch. 16):

    >>> from investval.dcf import expected_liability
    >>> expected_liability(0.10, 1000.0)
    100.0

    The same claim payable in three years, discounted at 8 %:

    >>> round(expected_liability(0.10, 1000.0, discount_rate=0.08, n_years=3), 2)
    79.38
    """
    p, d, r, n = prepare(
        probability,
        damages,
        discount_rate,
        n_years,
        names=("probability", "damages", "discount_rate", "n_years"),
    )
    mask = combine_masks(
        domain_check(_outside_unit_interval(p), "probability must be between 0 and 1"),
        domain_check(r <= -1.0, "discount_rate must be greater than -1"),
        domain_check(n < 0.0, "n_years must be non-negative"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = p * d / (1.0 + r) ** n
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Employee options
# ---------------------------------------------------------------------------


def value_per_share_fully_diluted(
    equity_value: FloatLike, shares_outstanding: FloatLike, n_options: FloatLike
) -> Any:
    r"""Value per share dividing the value of equity by the fully diluted share count.

    The simplest way to allow for options outstanding: divide by the number
    of shares there would be if all options were exercised today,

    .. math::

        \text{value per share} = \frac{E}{n + n_{options}}.

    The book calls the result too low: it counts every option, including
    those far out of the money or not vested, it ignores the proceeds from
    exercise and it ignores the time value of the options.

    Parameters
    ----------
    equity_value : float, array_like or pandas object
        Value of equity, before subtracting anything for the options.
    shares_outstanding : float, array_like or pandas object
        Shares outstanding; positive.
    n_options : float, array_like or pandas object
        Options (and warrants) outstanding; non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Value per share.

    Raises
    ------
    ValueError
        If ``shares_outstanding`` is not positive or ``n_options`` is
        negative and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    value_per_share_treasury_stock : Adds the exercise proceeds.
    value_per_share_option_value : The approach the book recommends.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Management and employee options" ("Use fully diluted number
       of shares to estimate per share value").

    Examples
    --------
    Cisco (book illustration 16.8): $113,331 million of equity, 5,528
    million shares and 732 million options:

    >>> from investval.dcf import value_per_share_fully_diluted
    >>> round(value_per_share_fully_diluted(113331.0, 5528.0, 732.0), 2)
    18.1
    """
    e, n, m = prepare(
        equity_value,
        shares_outstanding,
        n_options,
        names=("equity_value", "shares_outstanding", "n_options"),
    )
    mask = combine_masks(
        domain_check(n <= 0.0, "shares_outstanding must be positive"),
        domain_check(m < 0.0, "n_options must be non-negative"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = e / (n + m)
    return finalize(apply_mask(result, mask))


def value_per_share_treasury_stock(
    equity_value: FloatLike,
    shares_outstanding: FloatLike,
    n_options: FloatLike,
    strike: FloatLike,
) -> Any:
    r"""Value per share with the treasury stock approach.

    Divide by the fully diluted share count, but add the proceeds the firm
    receives when the options are exercised:

    .. math::

        \text{value per share} = \frac{E + n_{options} K}{n + n_{options}}.

    The result is the value per share at which every option is worth its
    exercise value, so it ignores the time value of the options and
    overstates the value per share. The book applies it to the options in
    the money only.

    Parameters
    ----------
    equity_value : float, array_like or pandas object
        Value of equity, before subtracting anything for the options.
    shares_outstanding : float, array_like or pandas object
        Shares outstanding; positive.
    n_options : float, array_like or pandas object
        Options counted (typically those in the money); non-negative.
    strike : float, array_like or pandas object
        Average exercise price of those options; non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Value per share.

    Raises
    ------
    ValueError
        If ``shares_outstanding`` is not positive, or ``n_options`` or
        ``strike`` is negative, and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    value_per_share_fully_diluted : Without the exercise proceeds.
    value_per_share_option_value : The approach the book recommends.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Management and employee options" ("Treasury stock
       approach").

    Examples
    --------
    Cisco (book illustration 16.8): the 208 million options the book counts
    as in the money, at an average strike of $15.07:

    >>> from investval.dcf import value_per_share_treasury_stock
    >>> round(value_per_share_treasury_stock(113331.0, 5528.0, 208.0, 15.07), 2)
    20.3
    """
    e, n, m, k = prepare(
        equity_value,
        shares_outstanding,
        n_options,
        strike,
        names=("equity_value", "shares_outstanding", "n_options", "strike"),
    )
    mask = combine_masks(
        domain_check(n <= 0.0, "shares_outstanding must be positive"),
        domain_check(m < 0.0, "n_options must be non-negative"),
        domain_check(k < 0.0, "strike must be non-negative"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (e + m * k) / (n + m)
    return finalize(apply_mask(result, mask))


def employee_options_value(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    n_shares: FloatLike,
    n_options: FloatLike,
    tax_rate: FloatLike = 0.0,
) -> Any:
    r"""After-tax value of the options a firm has issued to its employees.

    The book values options issued by the firm with the Black-Scholes model
    adjusted for the dilution their exercise causes
    (:func:`investval.options.dilution_adjusted_call`), and allows for the
    tax deduction the firm gets when they are exercised by valuing them
    after tax:

    .. math::

        \text{options value} = n_{options} \times W \times (1 - t),

    where :math:`W` is the dilution-adjusted value of one option. Unlike the
    alternative of multiplying the exercise value by the tax rate, this
    captures the tax benefit of options out of the money too. Options not
    yet vested are worth somewhat less; the book treats the adjustment as
    small for large grants.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Value per share used to value the options: the price, or (more
        consistently) the estimated value per share.
    strike : float, array_like or pandas object
        Exercise price (the average strike of the options outstanding).
    maturity : float, array_like or pandas object
        Time to expiration in years (the average maturity).
    volatility : float, array_like or pandas object
        Annualised standard deviation of the stock price; for a private firm,
        that of comparable public firms.
    riskfree_rate : float, array_like or pandas object
        Risk-free rate for the options' life.
    dividend_yield : float, array_like or pandas object, default 0.0
        Dividend yield of the stock.
    n_shares : float, array_like or pandas object
        Shares outstanding.
    n_options : float, array_like or pandas object
        Options outstanding.
    tax_rate : float, array_like or pandas object, default 0.0
        Tax rate at which the firm deducts the options when they are
        exercised; between 0 and 1.

    Returns
    -------
    float, ndarray or pandas object
        Total after-tax value of the options.

    Raises
    ------
    ValueError
        If ``tax_rate`` is outside [0, 1], or the option inputs fall outside
        the domain of :func:`~investval.options.dilution_adjusted_call`, and
        the ``invalid`` option is ``"raise"``.

    See Also
    --------
    value_per_share_option_value : Value per share with these options.
    investval.options.dilution_adjusted_call : Value of one option.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Management and employee options" ("Value options using an
       option pricing model"); ch. 5, "The effect of exercise on underlying
       asset value".

    Examples
    --------
    Cisco (book illustration 16.9): 732 million options with an average
    strike of $21.39 and 3.94 years to expiration, 5,528 million shares at
    $16.26, volatility 40 %, dividend yield 1.48 % and a 3.5 % risk-free
    rate (not printed in the book). The book prints $2,165 million:

    >>> from investval.dcf import employee_options_value
    >>> cisco = {"n_shares": 5528.0, "n_options": 732.0}
    >>> round(employee_options_value(16.26, 21.39, 3.94, 0.40, 0.035, 0.0148, **cisco))
    2164

    After tax, at a 35 % marginal tax rate:

    >>> value = employee_options_value(
    ...     16.26, 21.39, 3.94, 0.40, 0.035, 0.0148, **cisco, tax_rate=0.35
    ... )
    >>> round(value)
    1407
    """
    # Imported here because investval.options imports investval.dcf.
    from ..options import dilution_adjusted_call

    (
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        n_shares,
        n_options,
        tax_rate,
    ) = align_pandas(
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        n_shares,
        n_options,
        tax_rate,
    )
    m, t = prepare(n_options, tax_rate, names=("n_options", "tax_rate"))
    mask = domain_check(_outside_unit_interval(t), "tax_rate must be between 0 and 1")
    one = dilution_adjusted_call(
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        n_shares=n_shares,
        n_options=n_options,
    )
    return finalize(apply_mask(m * one * (1.0 - t), mask))


@dataclass(frozen=True, repr=False)
class ValuePerShareResult(Result):
    """Value per share with the employee options valued as options.

    Attributes
    ----------
    value_per_share : float
        ``(equity_value - options_value) / shares_outstanding``.
    options_value : float
        Total value of the options outstanding, after tax.
    option_value : float
        Value of one option before tax, adjusted for dilution.
    underlying : float
        Stock price used to value the options: the price given, the
        treasury stock value per share, or (with iteration) the value per
        share itself, to within the tolerance.
    n_iterations : int
        Number of times the options were valued (1 without iteration, 0 when
        the inputs were invalid).
    """

    value_per_share: float
    options_value: float
    option_value: float
    underlying: float
    n_iterations: int


def value_per_share_option_value(
    equity_value: float,
    shares_outstanding: float,
    n_options: float,
    strike: float,
    maturity: float,
    volatility: float,
    riskfree_rate: float,
    dividend_yield: float = 0.0,
    *,
    price: float | None = None,
    tax_rate: float = 0.0,
    iterate: bool = False,
    tol: float = 1e-10,
    max_iterations: int = 100,
) -> ValuePerShareResult:
    r"""Value per share with the options valued by an option pricing model.

    The approach the book recommends for options outstanding: value them
    with the Black-Scholes model adjusted for dilution, subtract their
    after-tax value from the value of equity and divide by the shares
    outstanding (not the fully diluted count):

    .. math::

        \text{value per share} = \frac{E - n_{options} W (1 - t)}{n}.

    Which stock price should value the options? The market price is
    available but inconsistent: the point of the valuation is to tell
    whether that price is right. The book suggests starting from the value
    per share of the treasury stock approach and iterating, feeding each
    value per share back into the option pricing model, until the value per
    share and the price that values the options agree (footnote to
    "Which stock price?").

    Parameters
    ----------
    equity_value : float
        Value of equity, before subtracting the options; must be positive.
    shares_outstanding : float
        Shares outstanding; must be positive.
    n_options : float
        Options outstanding; non-negative.
    strike : float
        Average exercise price of the options.
    maturity : float
        Average time to expiration in years.
    volatility : float
        Annualised standard deviation of the stock price.
    riskfree_rate : float
        Risk-free rate for the options' life.
    dividend_yield : float, default 0.0
        Dividend yield of the stock.
    price : float, optional
        Stock price at which to value the options (the market price, as in
        the book's Cisco example). ``None`` uses the treasury stock value
        per share, :math:`(E + n_{options} K) / (n + n_{options})`.
    tax_rate : float, default 0.0
        Tax rate at which the firm deducts the options when exercised;
        between 0 and 1.
    iterate : bool, default False
        Replace the price by the resulting value per share until the two
        agree (a fixed point), starting from ``price`` or the treasury stock
        value.
    tol : float, default 1e-10
        Iteration stops when the value per share and the price used differ
        by at most ``tol`` times the larger of 1 and the price.
    max_iterations : int, default 100
        Maximum number of valuations of the options when iterating.

    Returns
    -------
    ValuePerShareResult
        Value per share, total after-tax value of the options, value of one
        option, the price used and the number of valuations.

    Raises
    ------
    ValueError
        If ``tol`` or ``max_iterations`` is not positive and, under the
        default ``invalid="raise"`` policy, if ``equity_value`` or
        ``shares_outstanding`` is not positive, ``n_options`` or ``price`` is
        negative, ``tax_rate`` is outside [0, 1] or the option inputs fall
        outside the domain of
        :func:`~investval.options.dilution_adjusted_call`.
    TypeError
        If an input is an array or a pandas object (this is a model
        function: loop over scenarios), ``iterate`` is not a bool or
        ``max_iterations`` is not an integer.
    ConvergenceError
        If the iteration does not converge in ``max_iterations`` valuations
        (it may oscillate when options are many relative to shares).

    See Also
    --------
    employee_options_value : The value of the options.
    value_per_share_fully_diluted, value_per_share_treasury_stock : The
        simpler approaches; for Cisco they bracket this one.
    equity_bridge : The walk from the operating assets to equity.

    Notes
    -----
    With iteration the result is the fixed point

    .. math::

        V = \frac{E - n_{options} \, W(V) \, (1 - t)}{n},

    where :math:`W(V)` is the dilution-adjusted call value with the stock
    price :math:`V`. The value per share often lies between the fully
    diluted and the treasury stock values, but this is not a theorem: the
    dilution adjustment can value deep in-the-money options below their
    exercise value, and very volatile options can be worth more than the
    fully diluted approach assumes.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Management and employee options" ("Value options using an
       option pricing model").

    Examples
    --------
    Cisco (book illustration 16.9), with the options valued at the $16.26
    price; the book prints $2.96 an option, $2,165 million in total and
    $20.10 a share:

    >>> from investval.dcf import value_per_share_option_value
    >>> cisco = (113331.0, 5528.0, 732.0, 21.39, 3.94, 0.40, 0.035, 0.0148)
    >>> res = value_per_share_option_value(*cisco, price=16.26)
    >>> (
    ...     round(res.option_value, 2),
    ...     round(res.options_value),
    ...     round(res.value_per_share, 2),
    ... )
    (2.96, 2164, 20.11)

    Iterating from the treasury stock value converges on $19.87 a share,
    with the options worth $3,488 million:

    >>> fixed = value_per_share_option_value(*cisco, iterate=True)
    >>> round(fixed.value_per_share, 2), round(fixed.options_value)
    (19.87, 3488)
    """
    # Imported here because investval.options imports investval.dcf.
    from ..options import dilution_adjusted_call

    e = _scalar(equity_value, "equity_value")
    n = _scalar(shares_outstanding, "shares_outstanding")
    m = _scalar(n_options, "n_options")
    k = _scalar(strike, "strike")
    t = _scalar(maturity, "maturity")
    sigma = _scalar(volatility, "volatility")
    r = _scalar(riskfree_rate, "riskfree_rate")
    y = _scalar(dividend_yield, "dividend_yield")
    tax = _scalar(tax_rate, "tax_rate")
    s = None if price is None else _scalar(price, "price")
    if not isinstance(iterate, bool | np.bool_):
        raise TypeError(f"iterate must be True or False; got {iterate!r}")
    tolerance = _scalar(tol, "tol")
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError(f"tol must be a positive number; got {tol!r}")
    if isinstance(max_iterations, bool) or not isinstance(
        max_iterations, numbers.Integral
    ):
        raise TypeError(f"max_iterations must be an integer; got {max_iterations!r}")
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be at least 1; got {max_iterations!r}")
    mask = combine_masks(
        domain_check(e <= 0.0, "equity_value must be positive"),
        domain_check(n <= 0.0, "shares_outstanding must be positive"),
        domain_check(m < 0.0, "n_options must be non-negative"),
        # Written so that a missing (nan) rate is not flagged.
        domain_check(tax < 0.0 or tax > 1.0, "tax_rate must be between 0 and 1"),
        domain_check(s is not None and s < 0.0, "price must be non-negative"),
    )
    if mask is not None:
        nan = float("nan")
        return ValuePerShareResult(
            value_per_share=nan,
            options_value=nan,
            option_value=nan,
            underlying=nan,
            n_iterations=0,
        )
    underlying = (e + m * k) / (n + m) if s is None else s
    count = 0
    while True:
        count += 1
        one = float(
            dilution_adjusted_call(
                underlying, k, t, sigma, r, y, n_shares=n, n_options=m
            )
        )
        options = m * one * (1.0 - tax)
        value = (e - options) / n
        if (
            not iterate
            or not math.isfinite(value)
            or abs(value - underlying) <= tolerance * max(1.0, abs(underlying))
        ):
            break
        if count >= max_iterations:
            raise ConvergenceError(
                f"the value per share did not converge in {max_iterations} "
                f"iterations (last values {underlying:.6g} and {value:.6g})"
            )
        # A stock price cannot be negative; the option is then worthless.
        underlying = max(value, 0.0)
    return ValuePerShareResult(
        value_per_share=value,
        options_value=options,
        option_value=one,
        underlying=underlying,
        n_iterations=count,
    )


# ---------------------------------------------------------------------------
# Voting rights
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class VotingSharesResult(Result):
    """Value per voting and per non-voting share.

    Every field is a float for scalar inputs and an array or pandas object
    otherwise.

    Attributes
    ----------
    nonvoting_value : float, ndarray or pandas object
        Value per non-voting share.
    voting_value : float, ndarray or pandas object
        Value per voting share.
    control_premium : float, ndarray or pandas object
        ``voting_value - nonvoting_value``, per voting share.
    value_of_control : float, ndarray or pandas object
        ``control_premium * n_voting``: the value the voting shares carry
        over the same number of non-voting shares. With the value-of-control
        inputs it equals ``probability_of_change * (optimal_value -
        equity_value)``.
    voting_premium : float, ndarray or pandas object
        ``voting_value / nonvoting_value - 1``, as a decimal.
    """

    nonvoting_value: Any
    voting_value: Any
    control_premium: Any
    value_of_control: Any
    voting_premium: Any


def voting_share_values(
    equity_value: FloatLike,
    n_voting: FloatLike,
    n_nonvoting: FloatLike,
    *,
    voting_premium: FloatLike | None = None,
    optimal_value: FloatLike | None = None,
    probability_of_change: FloatLike | None = None,
) -> VotingSharesResult:
    r"""Split the value of equity between voting and non-voting shares.

    When share classes carry different voting rights, the shares with more
    votes are worth more. The book offers two ways of setting the
    difference (give the inputs of exactly one); with a fixed premium the
    shares add up to the value of equity, with the value of control they
    add up to the expected value of equity, the status quo value plus
    ``value_of_control``:

    * a **fixed premium** for voting shares, for example from empirical
      studies (Lease, McConnell and Mikkelson, 1983, found an average
      premium of 5.44 % across 26 firms with two classes of shares):

      .. math::

          P_{nv} = \frac{E}{n_v (1 + p) + n_{nv}}, \qquad
          P_v = P_{nv} (1 + p);

    * the **value of control**: value the firm as it is run (the status quo
      value, ``equity_value``) and as it would be run by the best
      management (``optimal_value``); every share gets the status quo
      value, and the voting shares share the expected value of changing
      management:

      .. math::

          P_{nv} = \frac{E_{status\,quo}}{n_v + n_{nv}}, \qquad
          P_v = P_{nv} + \frac{\pi (E_{optimal} - E_{status\,quo})}{n_v}.

    The premium is larger the worse the firm is managed and the more likely
    a change of management. Chapter 24 prices the shares of a private firm
    that sells only non-voting shares in its initial public offering the
    same way (illustration 24.13).

    Parameters
    ----------
    equity_value : float, array_like or pandas object
        Value of equity; with the value-of-control inputs, the status quo
        value.
    n_voting : float, array_like or pandas object
        Number of voting shares; must be positive.
    n_nonvoting : float, array_like or pandas object
        Number of non-voting shares; non-negative.
    voting_premium : float, array_like or pandas object, optional
        Premium of a voting over a non-voting share, as a decimal; greater
        than -1 (a negative value is a discount).
    optimal_value : float, array_like or pandas object, optional
        Value of equity under optimal management; not below
        ``equity_value``. Give it with ``probability_of_change``.
    probability_of_change : float, array_like or pandas object, optional
        Probability that management will change; between 0 and 1.

    Returns
    -------
    VotingSharesResult
        Value per non-voting share, per voting share, the control premium
        per voting share, the total value of control and the voting
        premium.

    Raises
    ------
    ValueError
        If not exactly one of the two sets of inputs is given and, under the
        default ``invalid="raise"`` policy, if ``n_voting`` is not positive,
        ``n_nonvoting`` is negative, ``voting_premium <= -1``, the
        probability is outside [0, 1] or ``optimal_value`` is below
        ``equity_value``.

    See Also
    --------
    equity_bridge : The value of equity to split.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 16, "Value per share when voting rights vary", and ch. 24,
       "Control premium".
    .. [2] R. C. Lease, J. J. McConnell and W. H. Mikkelson, "The market
       value of control in publicly-traded corporations", *Journal of
       Financial Economics* 11, 1983.

    Examples
    --------
    $500 million of equity, 25 million voting and 25 million non-voting
    shares, voting shares worth 10 % more (book, ch. 16):

    >>> from investval.dcf import voting_share_values
    >>> res = voting_share_values(500.0, 25.0, 25.0, voting_premium=0.10)
    >>> round(res.nonvoting_value, 2), round(res.voting_value, 2)
    (9.52, 10.48)

    Adris Grupa (illustration 16.10), HRK millions: status quo value 5,484,
    optimal value 5,726, a 30 % chance of a change in management, 9.616
    million voting and 6.748 million non-voting shares:

    >>> adris = voting_share_values(
    ...     5484.0, 9.616, 6.748, optimal_value=5726.0, probability_of_change=0.30
    ... )
    >>> round(adris.nonvoting_value, 2), round(adris.voting_value, 2)
    (335.13, 342.68)

    InfoSoft (illustration 24.13), a private firm worth $17.904 million as
    run and $20 million run optimally, keeps 0.1 million voting shares and
    sells 0.9 million non-voting shares, which cuts the chance of a change
    in management to 25 %:

    >>> infosoft = voting_share_values(
    ...     17.904, 0.1, 0.9, optimal_value=20.0, probability_of_change=0.25
    ... )
    >>> round(infosoft.voting_value, 2), round(infosoft.voting_premium, 4)
    (23.14, 0.2927)
    """
    control = optimal_value is not None or probability_of_change is not None
    if (voting_premium is not None) == control:
        raise ValueError(
            "give either voting_premium or optimal_value and probability_of_change"
        )
    if control and (optimal_value is None or probability_of_change is None):
        raise ValueError(
            "optimal_value and probability_of_change must be given together"
        )
    e, nv, nn, p, optimal, pi = prepare(
        equity_value,
        n_voting,
        n_nonvoting,
        voting_premium,
        optimal_value,
        probability_of_change,
        names=(
            "equity_value",
            "n_voting",
            "n_nonvoting",
            "voting_premium",
            "optimal_value",
            "probability_of_change",
        ),
    )
    checks = [
        domain_check(nv <= 0.0, "n_voting must be positive"),
        domain_check(nn < 0.0, "n_nonvoting must be non-negative"),
    ]
    if not control:
        checks.append(domain_check(p <= -1.0, "voting_premium must be greater than -1"))
    else:
        checks.append(
            domain_check(
                _outside_unit_interval(pi),
                "probability_of_change must be between 0 and 1",
            )
        )
        checks.append(
            domain_check(
                optimal < e,
                "optimal_value must not be below equity_value (the status quo value)",
            )
        )
    mask = combine_masks(*checks)
    with np.errstate(divide="ignore", invalid="ignore"):
        if not control:
            nonvoting = e / (nv * (1.0 + p) + nn)
            voting = nonvoting * (1.0 + p)
            premium = voting - nonvoting
        else:
            premium = pi * (optimal - e) / nv
            # Broadcast to the kind of the premium so all fields share labels,
            # without passing a missing premium on to the non-voting value.
            zero = premium * 0.0
            zero = zero.fillna(0.0) if is_pandas(zero) else np.zeros(np.shape(zero))
            nonvoting = e / (nv + nn) + zero
            voting = nonvoting + premium
        value_of_control = premium * nv
        voting_premium = voting / nonvoting - 1.0
    return VotingSharesResult(
        nonvoting_value=finalize(apply_mask(nonvoting, mask)),
        voting_value=finalize(apply_mask(voting, mask)),
        control_premium=finalize(apply_mask(premium, mask)),
        value_of_control=finalize(apply_mask(value_of_control, mask)),
        voting_premium=finalize(apply_mask(voting_premium, mask)),
    )
