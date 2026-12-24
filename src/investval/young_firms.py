r"""Valuing young and start-up firms (book chapter 23).

Young firms have little history, often no profits and few comparable firms,
but the book holds that the principles of valuation do not change: the value
of a young firm is the present value of its expected cash flows, estimated
with more help from the market and the industry than from the firm's own
past. The chapter offers two approaches [1]_.

* **The venture capital method.** Earnings expected in the year after an
  initial public offering times the multiple of public firms give an *exit
  value*, which is discounted at the venture capitalist's target return:
  :math:`V = \text{exit value} / (1 + r_{target})^n`
  (:func:`discounted_exit_value`). :func:`venture_capital_method` adds the
  deal arithmetic of the method: post- and pre-money values, the ownership
  the investor needs, the dilution by later financing rounds
  (:func:`ownership_retention`), the new shares and their price.
* **Discounted cash flows driven by revenue.** Revenue grows along a path
  anchored on the size of the market, the operating margin converges on
  the margin of mature firms in the business, reinvestment follows revenue
  through a sales-to-capital ratio, past and future losses shelter income
  from taxes, the cost of capital moves towards that of a mature firm
  (:func:`investval.cost_of_capital.capm_cost_of_equity` and
  :func:`investval.cost_of_capital.wacc` year by year), and the terminal
  value ties reinvestment to growth, :math:`g / ROC`. The value of the operating assets is weighted
  with the proceeds of a distress sale by the probability that the firm
  fails (survival rates of new firms: :func:`load_firm_survival_rates`,
  :func:`failure_probability`); cash, debt and employee options lead to the
  value per share. :func:`fcff_revenue_driven` runs the whole valuation.

Most of the value of a young firm lies in its terminal value, and two
inputs dominate it: revenue growth and the target margin.
:func:`value_driver_grid` revalues the firm over a grid of drivers,
:func:`rescale_growth_path` changes the compounded growth of a revenue path
without changing its shape, and :func:`implied_value_driver` finds the
driver value that justifies a market price. :func:`load_life_cycle_stages`
summarises what information is available at each stage of the life cycle.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 23,
   "Valuing young or start-up firms".
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ._results import Result
from ._typing import FloatLike
from ._validation import (
    align_pandas,
    apply_elementwise,
    apply_mask,
    as_1d,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from .cashflows import taxes_with_nol
from .dcf import (
    DCFResult,
    discount_cash_flows,
    distress_adjusted_value,
    terminal_value_from_earnings,
    terminal_value_stable_growth,
)
from .dcf import stable_reinvestment_rate as _stable_reinvestment_rate
from .exceptions import ConvergenceError
from .growth import (
    compound_growth_rate,
    reinvestment_from_sales_to_capital,
    revenue_projection,
)

__all__ = [
    "RevenueDrivenResult",
    "VentureCapitalResult",
    "discounted_exit_value",
    "failure_probability",
    "fcff_revenue_driven",
    "implied_value_driver",
    "load_firm_survival_rates",
    "load_life_cycle_stages",
    "ownership_retention",
    "rescale_growth_path",
    "value_driver_grid",
    "venture_capital_method",
]

_OPTIONS_APPROACHES = ("option_value", "treasury_stock", "fully_diluted")

#: Survival of US firms founded in 1998, per cent still in business after
#: 1 to 7 years (Knaup, 2005; Knaup and Piazza, 2008; book table 23.1).
_SURVIVAL_RATES = {
    "Natural resources": (82.33, 69.54, 59.41, 49.56, 43.43, 39.96, 36.68),
    "Construction": (80.69, 65.73, 53.56, 42.59, 36.96, 33.36, 29.96),
    "Manufacturing": (84.19, 68.67, 56.98, 47.41, 40.88, 37.03, 33.91),
    "Transportation": (82.58, 66.82, 54.70, 44.68, 38.21, 34.12, 31.02),
    "Information": (80.75, 62.85, 49.49, 37.70, 31.24, 28.29, 24.78),
    "Financial activities": (84.09, 69.57, 58.56, 49.24, 43.93, 40.34, 36.90),
    "Business services": (82.32, 66.82, 55.13, 44.28, 38.11, 34.46, 31.08),
    "Health services": (85.59, 72.83, 63.73, 55.37, 50.09, 46.47, 43.71),
    "Leisure": (81.15, 64.99, 53.61, 43.76, 38.11, 34.54, 31.40),
    "Other services": (80.72, 64.81, 53.32, 43.88, 37.05, 32.33, 28.77),
    "All firms": (81.24, 65.77, 54.29, 44.36, 38.29, 34.44, 31.18),
}

#: Valuation issues across the life cycle (book figure 23.1).
_LIFE_CYCLE_STAGES = {
    "start-up": (
        "no revenue or very little; operating losses",
        "none",
        "none",
        "entirely future growth",
    ),
    "rapid expansion": (
        "revenue increasing; income still low or negative",
        "very limited",
        "some, at the same stage of growth",
        "mostly future growth",
    ),
    "high growth": (
        "revenue in high growth; operating income also growing",
        "some operating history",
        "more, at different stages of growth",
        "part existing assets, but growth still dominates",
    ),
    "mature growth": (
        "revenue growth slows; operating income still growing",
        "operating history can be used in the valuation",
        "large number, at different stages of growth",
        "existing assets more than growth",
    ),
    "decline": (
        "revenue and operating income drop",
        "substantial operating history",
        "declining number, mostly mature",
        "entirely existing assets",
    ),
}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class VentureCapitalResult(Result):
    r"""Outcome of the venture capital method.

    Attributes
    ----------
    exit_value : float
        Estimated value of the firm at the exit (initial public offering or
        sale), typically forecast earnings times the multiple of comparable
        public firms.
    investment : float
        Capital the venture capitalist puts in now.
    discounted_exit_value : float
        Exit value discounted at the target return,
        :math:`\text{exit value} / (1 + r)^n`.
    ownership_retention : float
        Share of today's ownership left after the later financing rounds
        expected before the exit (1 when no further dilution is expected).
    post_money_value : float
        Value of the firm today, including the investment:
        ``discounted_exit_value * ownership_retention``.
    pre_money_value : float
        ``post_money_value - investment``, the value the deal implies for
        the firm before the investment.
    required_ownership : float
        Share of the firm the investor needs today to earn the target
        return, ``investment / post_money_value``.
    exit_ownership : float
        Share the investor still holds at the exit,
        ``required_ownership * ownership_retention``.
    new_shares : float
        Shares to issue to the investor, ``nan`` without
        ``shares_outstanding``.
    price_per_share : float
        Price of the new shares, ``pre_money_value / shares_outstanding``;
        ``nan`` without ``shares_outstanding``.
    """

    exit_value: Any
    investment: Any
    discounted_exit_value: Any
    ownership_retention: Any
    post_money_value: Any
    pre_money_value: Any
    required_ownership: Any
    exit_ownership: Any
    new_shares: Any
    price_per_share: Any


@dataclass(frozen=True, repr=False)
class RevenueDrivenResult(DCFResult):
    r"""Outcome of a revenue-driven free cash flow to the firm valuation.

    Attributes
    ----------
    value : float
        Value of the operating assets as a going concern: present value of
        the forecast FCFF plus present value of the terminal value.
    pv_cash_flows : float
        Present value of the FCFF of the forecast years.
    terminal_value : float
        Value of the operating assets at the end of the forecast,
        :math:`EBIT_{n+1}(1 - t)(1 - RR_{st}) / (k_{c,st} - g)`.
    pv_terminal_value : float
        ``terminal_value`` discounted with the cumulated cost of capital.
    projection : pandas.DataFrame
        One row per forecast year: ``revenue_growth``, ``revenue``,
        ``operating_margin``, ``ebit``, ``taxes``, ``effective_tax_rate``,
        ``ebit_after_tax``, ``nol`` (loss carried forward at the end of the
        year), ``reinvestment``, then ``invested_capital`` (start of the
        year) and ``roc`` when the base invested capital is given, ``fcff``,
        and the discounting columns ``cash_flow``, ``discount_rate`` (the
        cost of capital), ``discount_factor`` and ``present_value``.
    stable_growth : float
        Growth rate after the forecast.
    stable_operating_margin : float
        Pre-tax operating margin of the terminal year.
    stable_reinvestment_rate : float
        Share of after-tax operating income reinvested after the forecast,
        :math:`g / ROC_{st}`.
    stable_cost_of_capital : float
        Cost of capital after the forecast.
    compounded_revenue_growth : float
        Compounded annual revenue growth over the forecast.
    terminal_revenue : float
        Revenue of the first year after the forecast.
    terminal_ebit_after_tax : float
        After-tax operating income of that year, at the stable tax rate.
    ending_nol : float
        Net operating loss still unused at the end of the forecast; the
        terminal value does not use it.
    financing_need : float
        Largest cumulative shortfall of FCFF over the forecast, the capital
        the firm must raise if it holds no cash (zero when FCFF never adds
        up to a deficit).
    probability_of_failure : float
        Probability that the firm does not survive as a going concern.
    distress_sale_value : float
        Proceeds from the operating assets if the firm fails.
    value_of_operating_assets : float
        ``value * (1 - probability_of_failure) + distress_sale_value *
        probability_of_failure``.
    cash : float
        Cash and other non-operating assets added.
    firm_value : float
        ``value_of_operating_assets + cash``.
    debt : float
        Debt and other non-equity claims subtracted.
    equity_value : float
        ``firm_value - debt``.
    options_value : float
        Value of the employee options outstanding (subtracted under the
        option value approach).
    value_per_share : float
        Value of equity per share; ``nan`` without ``shares_outstanding``.
    """

    stable_growth: float
    stable_operating_margin: float
    stable_reinvestment_rate: float
    stable_cost_of_capital: float
    compounded_revenue_growth: float
    terminal_revenue: float
    terminal_ebit_after_tax: float
    ending_nol: float
    financing_need: float
    probability_of_failure: float
    distress_sale_value: float
    value_of_operating_assets: float
    cash: float
    firm_value: float
    debt: float
    equity_value: float
    options_value: float
    value_per_share: float


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _scalar(x: Any, name: str) -> float:
    """Return ``x`` as a Python float, rejecting arrays and pandas objects."""
    if isinstance(x, (pd.Series, pd.DataFrame)) or np.ndim(x) != 0:
        raise TypeError(f"{name} must be a scalar; got {type(x).__name__}")
    try:
        return float(x)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number; got {x!r}") from exc


def _non_negative_int(x: Any, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, numbers.Integral) or x < 0:
        raise ValueError(f"{name} must be a non-negative integer; got {x!r}")
    return int(x)


def _per_year(x: Any, n: int, name: str) -> np.ndarray:
    """Broadcast a scalar or check a per-year sequence against the forecast."""
    if isinstance(x, pd.DataFrame):
        raise TypeError(f"{name} must be a scalar or a one-dimensional sequence")
    if np.ndim(x) == 0 and not isinstance(x, pd.Series):
        return np.full(n, _scalar(x, name))
    values, _ = as_1d(x, name)
    if values.size != n:
        raise ValueError(
            f"{name} must be a scalar or have one value per year ({n}); "
            f"got {values.size}"
        )
    return values


def _align_years(**inputs: Any) -> tuple[dict[str, Any], pd.Index | None]:
    """Align the per-year Series among ``inputs`` on their labels.

    Series are aligned with :func:`investval._validation.align_pandas`, as
    pandas arithmetic does (the same labels in another order are matched,
    never paired by position). Series whose labels differ, not only in
    order, describe different years: a structural error. Returns the
    inputs and the labels of the years (``None`` without a Series).
    """
    aligned = dict(zip(inputs, align_pandas(*inputs.values()), strict=True))
    series = [name for name, value in inputs.items() if isinstance(value, pd.Series)]
    if any(len(aligned[name]) != len(inputs[name]) for name in series):
        labels = "; ".join(f"{name} {list(inputs[name].index)}" for name in series)
        raise ValueError(f"the per-year Series must have the same labels; got {labels}")
    index = aligned[series[0]].index if series else None
    return aligned, index


def _check_options(approach: str, n_options: float, strike: float | None) -> None:
    check_option(approach, "options_approach", _OPTIONS_APPROACHES)
    if approach == "treasury_stock" and n_options > 0.0 and strike is None:
        raise ValueError("the treasury stock approach needs the strike of the options")


def _value_per_share(
    equity_value: float,
    shares_outstanding: float | None,
    *,
    approach: str = "option_value",
    options_value: float = 0.0,
    n_options: float = 0.0,
    strike: float | None = None,
) -> float:
    """Value of equity per share with employee options (book chapter 16).

    The three approaches of chapter 16: subtract the value of the options
    and divide by the shares outstanding (``"option_value"``, the book's
    choice); add the proceeds from exercise and divide by the fully diluted
    number of shares (``"treasury_stock"``); divide by the fully diluted
    number of shares (``"fully_diluted"``). Private until the public version
    of chapter 16 exists in :mod:`investval.dcf`.
    """
    k = _scalar(n_options, "n_options")
    _check_options(approach, k, strike)
    if shares_outstanding is None:
        return math.nan
    shares = _scalar(shares_outstanding, "shares_outstanding")
    mask = combine_masks(
        domain_check(shares <= 0.0, "shares_outstanding must be positive"),
        domain_check(k < 0.0, "n_options must be non-negative"),
    )
    if mask is not None:
        return math.nan
    if approach == "option_value":
        return (equity_value - _scalar(options_value, "options_value")) / shares
    if approach == "treasury_stock":
        proceeds = 0.0 if strike is None else k * _scalar(strike, "strike")
        return (equity_value + proceeds) / (shares + k)
    return equity_value / (shares + k)


def _read_output(result: Any, output: str | Callable[[Any], float] | None) -> float:
    """Number to report from a valuation: the result itself or one field."""
    if isinstance(result, numbers.Real):
        return float(result)
    if callable(output):
        return float(output(result))
    if output is None:
        raise TypeError("the valuation returned an object; name the output to read")
    return float(getattr(result, output))


# ---------------------------------------------------------------------------
# Life cycle and survival
# ---------------------------------------------------------------------------


def load_life_cycle_stages() -> pd.DataFrame:
    """Valuation issues across the life cycle of a firm.

    The book's figure 23.1 follows a firm from an idea to decline. Early on
    there is little to value but potential: no operating history, no
    comparable firms, and a value that comes entirely from future growth.
    As the firm matures, its history and its peers carry more information
    and existing assets carry more of the value. The difficulty of a
    valuation, and the room for error, fall along the way.

    Returns
    -------
    pandas.DataFrame
        One row per stage (``start-up``, ``rapid expansion``,
        ``high growth``, ``mature growth``, ``decline``) with the columns
        ``revenue_and_operations``, ``operating_history``,
        ``comparable_firms`` and ``source_of_value``. ``attrs["source"]``
        names the figure.

    See Also
    --------
    load_firm_survival_rates : How many young firms survive.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, "New paradigms or old principles: a life cycle perspective",
       figure 23.1.

    Examples
    --------
    >>> from investval.young_firms import load_life_cycle_stages
    >>> load_life_cycle_stages().loc["start-up", "source_of_value"]
    'entirely future growth'
    """
    table = pd.DataFrame.from_dict(
        _LIFE_CYCLE_STAGES,
        orient="index",
        columns=[
            "revenue_and_operations",
            "operating_history",
            "comparable_firms",
            "source_of_value",
        ],
    )
    table.index.name = "stage"
    table.attrs["source"] = (
        "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), chapter 23, "
        "figure 23.1 (p. 882 of the Russian edition)"
    )
    table.attrs["as_of"] = "2012"
    return table


def load_firm_survival_rates() -> pd.DataFrame:
    """Share of new US firms still in business one to seven years later.

    Knaup (2005) and Knaup and Piazza (2008) followed the more than 8.9
    million US businesses of the Bureau of Labor Statistics' Quarterly
    Census of Employment and Wages. Of the firms founded in 1998, 44 %
    survived four years and 31 % all seven; survival differed by sector,
    from 25 % after seven years in information (which includes technology
    firms) to almost 44 % in health services. The book uses the table to
    estimate the probability that a young firm fails.

    Returns
    -------
    pandas.DataFrame
        One row per sector (``Natural resources``, ``Construction``,
        ``Manufacturing``, ``Transportation``, ``Information``,
        ``Financial activities``, ``Business services``,
        ``Health services``, ``Leisure``, ``Other services``,
        ``All firms``) and one column per year since founding (1 to 7);
        shares as decimals. ``attrs["source"]`` and ``attrs["as_of"]``
        describe the data.

    See Also
    --------
    failure_probability : One minus a survival rate.
    fcff_revenue_driven : Uses a probability of failure.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, "Survival", table 23.1.
    .. [2] A. E. Knaup (2005) and A. E. Knaup and M. C. Piazza (2008),
       studies of the Business Employment Dynamics data of the Bureau of
       Labor Statistics, as cited in [1].

    Examples
    --------
    >>> from investval.young_firms import load_firm_survival_rates
    >>> load_firm_survival_rates().loc["All firms", [4, 7]].tolist()
    [0.4436, 0.3118]
    """
    table = pd.DataFrame.from_dict(
        _SURVIVAL_RATES, orient="index", columns=pd.RangeIndex(1, 8, name="year")
    )
    table = (table / 100.0).round(4)
    table.index.name = "sector"
    table.attrs["source"] = (
        "Knaup (2005) and Knaup and Piazza (2008), Bureau of Labor Statistics, "
        "Quarterly Census of Employment and Wages; A. Damodaran, Investment "
        "Valuation, 3rd ed., table 23.1 (p. 898 of the Russian edition)"
    )
    table.attrs["as_of"] = "US firms founded in 1998, followed until 2005"
    return table


def failure_probability(
    sector: str,
    n_years: FloatLike,
    *,
    survival_rates: pd.DataFrame | None = None,
) -> Any:
    """Probability that a new firm fails within a number of years.

    One minus the share of firms of the sector founded in 1998 that were
    still in business ``n_years`` later (book table 23.1). The book uses
    such empirical survival rates for the probability that a young firm
    does not survive as a going concern.

    Parameters
    ----------
    sector : str
        Row of the survival table, case-insensitive: one of the sectors of
        :func:`load_firm_survival_rates`, or ``"All firms"``.
    n_years : int, array_like of int or pandas object
        Years since founding; must be a column of the table (1 to 7 for the
        book's table). A missing value (``nan``) gives ``nan``.
    survival_rates : pandas.DataFrame, optional
        Survival table with sectors as rows and years as integer columns,
        shares as decimals. Defaults to the book's table 23.1 (firms founded
        in 1998, data until 2005); pass current data for a current
        valuation.

    Returns
    -------
    float, ndarray or pandas object
        Probability of failure, between 0 and 1.

    Raises
    ------
    ValueError
        If the sector is not in the table or ``n_years`` is not one of its
        columns.
    TypeError
        If ``sector`` is not a string or ``survival_rates`` is not a
        DataFrame.

    See Also
    --------
    load_firm_survival_rates : The table.
    fcff_revenue_driven : Weighs the value by the probability of failure.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, "Survival", table 23.1.

    Examples
    --------
    Three firms in four in the information sector failed within seven years:

    >>> from investval.young_firms import failure_probability
    >>> round(failure_probability("Information", 7), 4)
    0.7522
    """
    table = load_firm_survival_rates() if survival_rates is None else survival_rates
    if not isinstance(table, pd.DataFrame):
        raise TypeError("survival_rates must be a pandas DataFrame")
    if not isinstance(sector, str):
        raise TypeError(f"sector must be a string; got {sector!r}")
    matches = [label for label in table.index if str(label).lower() == sector.lower()]
    if not matches:
        raise ValueError(
            f"unknown sector {sector!r}; choose one of {[str(s) for s in table.index]}"
        )
    row = table.loc[matches[0]]
    try:
        rates = {int(year): float(share) for year, share in row.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError("survival_rates must have integer years as columns") from exc

    def lookup(years: float) -> float:
        if math.isnan(years):  # missing, not invalid
            return math.nan
        if not (math.isfinite(years) and years.is_integer() and int(years) in rates):
            raise ValueError(f"n_years must be one of {sorted(rates)}; got {years}")
        return 1.0 - rates[int(years)]

    (n,) = prepare(n_years)
    return apply_elementwise(lookup, n)


# ---------------------------------------------------------------------------
# Venture capital method
# ---------------------------------------------------------------------------


def discounted_exit_value(
    exit_value: FloatLike, target_return: FloatLike, n_years: FloatLike
) -> Any:
    r"""Exit value discounted at a venture capitalist's target return.

    The venture capital method values a private firm from its expected
    value at an exit, usually an initial public offering, and discounts it
    at the *target return* the venture capitalist demands:

    .. math::

        V_0 = \frac{\text{exit value}}{(1 + r_{target})^n}.

    The target return (30-70 % in 2011, depending on the stage of the firm)
    is far above a conventional cost of equity: it adds compensation for
    undiversified, firm-specific risk and for the chance that the firm
    fails, and it is set in negotiation as much as estimated.

    Parameters
    ----------
    exit_value : float, array_like or pandas object
        Value at the exit, typically the forecast earnings of the year after
        the offering times the earnings multiple of comparable public firms
        (:func:`investval.dcf.terminal_value_multiple`).
    target_return : float, array_like or pandas object
        Annual return the investor demands; must be above -1.
    n_years : float, array_like or pandas object
        Years until the exit; must be non-negative.

    Returns
    -------
    float, ndarray or pandas object
        Value today, which the method treats as the post-money value of the
        firm when no further dilution is expected.

    Raises
    ------
    ValueError
        If ``target_return <= -1`` or ``n_years < 0`` and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    venture_capital_method : Post- and pre-money values and ownership.
    investval.dcf.terminal_value_multiple : The exit value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, "Venture capital valuation".

    Examples
    --------
    InfoSoft (book, ch. 23): net income of $4 million in three years, a
    price-earnings ratio of 25 for public software firms, a 30 % target
    return:

    >>> from investval.dcf import terminal_value_multiple
    >>> from investval.young_firms import discounted_exit_value
    >>> exit_value = terminal_value_multiple(4.0, 25.0)
    >>> round(discounted_exit_value(exit_value, 0.30, 3), 2)
    45.52
    """
    v, r, n = prepare(exit_value, target_return, n_years)
    mask = combine_masks(
        domain_check(r <= -1.0, "target_return must be greater than -1"),
        domain_check(n < 0.0, "n_years must be non-negative"),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = v / (1.0 + r) ** n
    return finalize(apply_mask(result, mask))


def ownership_retention(dilution: FloatLike) -> Any:
    r"""Share of a stake kept after later financing rounds.

    A young firm raises capital several times before it goes public. Each
    round in which new investors buy a fraction :math:`d_i` of the firm
    dilutes everyone who invested earlier, so a stake bought today shrinks
    by the factor

    .. math::

        \text{retention} = \prod_i (1 - d_i)

    by the exit. The venture capital method divides the ownership an
    investor needs at the exit by this factor to get the stake to ask for
    today.

    Parameters
    ----------
    dilution : float, array_like or pandas object
        Fraction of the firm sold in each later round, in [0, 1). A scalar
        is one round; a sequence or Series holds one value per round; a 2-D
        array or DataFrame holds one deal per row and one round per column.

    Returns
    -------
    float, ndarray or pandas.Series
        Retention ratio: a float for a scalar, a sequence or a Series, one
        value per row for a 2-D array (ndarray) or a DataFrame (Series with
        its index).

    Raises
    ------
    ValueError
        If a dilution lies outside [0, 1) and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    venture_capital_method : Uses the retention ratio.

    Notes
    -----
    The retention ratio is part of the venture capital method as taught by
    Sahlman (1987) and Metrick and Yasuda (2011); this edition of the book
    describes only the discounting of the exit value.

    References
    ----------
    .. [1] W. A. Sahlman, "The venture capital method", Harvard Business
       School note 9-288-006 (1987).
    .. [2] A. Metrick and A. Yasuda, *Venture Capital and the Finance of
       Innovation*, 2nd ed. (Wiley, 2011), ch. 10, "The VC method".

    Examples
    --------
    Two later rounds that sell 20 % and 25 % of the firm leave an early
    investor with 60 % of the stake:

    >>> from investval.young_firms import ownership_retention
    >>> ownership_retention([0.20, 0.25])
    0.6
    """
    (d,) = prepare(dilution)
    mask = domain_check((d < 0.0) | (d >= 1.0), "dilution must be in [0, 1)")
    kept = apply_mask(1.0 - d, mask)
    if isinstance(kept, pd.DataFrame):
        return kept.prod(axis=1, skipna=False)
    if isinstance(kept, pd.Series):
        return float(np.prod(kept.to_numpy(dtype=np.float64)))
    arr = np.asarray(kept, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr)
    return finalize(np.prod(arr, axis=-1))


def venture_capital_method(
    exit_value: FloatLike,
    target_return: FloatLike,
    n_years: FloatLike,
    investment: FloatLike,
    *,
    ownership_retention: FloatLike = 1.0,
    shares_outstanding: FloatLike | None = None,
) -> VentureCapitalResult:
    r"""Venture capital method: value, ownership and share price of a deal.

    The investor discounts the exit value at the target return and, when
    later financing rounds will dilute the stake, keeps only the retained
    share of it. That gives the post-money value of the firm today, the
    stake the investment buys and the price of the new shares:

    .. math::

        V_{post} = \frac{\text{exit value} \times \text{retention}}
        {(1 + r_{target})^n}, \quad
        V_{pre} = V_{post} - I, \quad
        s = \frac{I}{V_{post}}, \quad
        s_{exit} = s \times \text{retention}
        = \frac{I (1 + r_{target})^n}{\text{exit value}}.

    With :math:`N` shares outstanding before the deal the investor gets
    :math:`N s / (1 - s)` new shares at :math:`V_{pre} / N` each.

    Parameters
    ----------
    exit_value : float, array_like or pandas object
        Value of the firm at the exit (initial public offering or sale);
        must be positive. See :func:`investval.dcf.terminal_value_multiple`.
    target_return : float, array_like or pandas object
        Annual return the investor demands; must be above -1.
    n_years : float, array_like or pandas object
        Years until the exit; must be non-negative.
    investment : float, array_like or pandas object
        Capital invested now; must be positive and below the post-money
        value (otherwise no stake can deliver the target return).
    ownership_retention : float, array_like or pandas object, default 1.0
        Share of today's stake left at the exit after the later financing
        rounds, in (0, 1]; see :func:`ownership_retention`.
    shares_outstanding : float, array_like or pandas object, optional
        Shares outstanding before the investment; gives the number and the
        price of the new shares.

    Returns
    -------
    VentureCapitalResult
        Discounted exit value, post- and pre-money values, the required
        ownership today and at the exit, the new shares and their price.
        Fields follow the kind of the inputs (floats, arrays or pandas
        objects).

    Raises
    ------
    ValueError
        If an input is outside the domain stated above and the ``invalid``
        option is ``"raise"``.

    See Also
    --------
    discounted_exit_value : The first step of the method.
    ownership_retention : Dilution by later rounds.
    fcff_revenue_driven : The discounted cash flow alternative.

    Notes
    -----
    The book (ch. 23) presents the discounting of the exit value and warns
    that the target return is negotiated rather than estimated and that
    exit multiples taken from the market import its mistakes. The
    post-money, ownership and dilution steps are the standard deal
    arithmetic of the method (Sahlman, 1987; Metrick and Yasuda, 2011).
    For pre- and post-cash values from a discounted cash flow valuation see
    chapter 24 (:mod:`investval.private_firms`).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, "Venture capital valuation".
    .. [2] W. A. Sahlman, "The venture capital method", Harvard Business
       School note 9-288-006 (1987).
    .. [3] A. Metrick and A. Yasuda, *Venture Capital and the Finance of
       Innovation*, 2nd ed. (Wiley, 2011), ch. 10, "The VC method".

    Examples
    --------
    $10 million for InfoSoft (exit value $100 million in three years, 30 %
    target return, book ch. 23), with 1 million shares outstanding:

    >>> from investval.young_firms import venture_capital_method
    >>> res = venture_capital_method(100.0, 0.30, 3, 10.0, shares_outstanding=1.0)
    >>> round(res.post_money_value, 2), round(res.pre_money_value, 2)
    (45.52, 35.52)
    >>> round(res.required_ownership, 4), round(res.price_per_share, 2)
    (0.2197, 35.52)

    If a later round will sell a fifth of the firm, the investor needs more
    today:

    >>> res = venture_capital_method(100.0, 0.30, 3, 10.0, ownership_retention=0.8)
    >>> round(res.required_ownership, 4)
    0.2746
    """
    v, r, n, i, keep, shares = prepare(
        exit_value,
        target_return,
        n_years,
        investment,
        ownership_retention,
        shares_outstanding,
    )
    masks = [
        domain_check(v <= 0.0, "exit_value must be positive"),
        domain_check(r <= -1.0, "target_return must be greater than -1"),
        domain_check(n < 0.0, "n_years must be non-negative"),
        domain_check(i <= 0.0, "investment must be positive"),
        domain_check(
            (keep <= 0.0) | (keep > 1.0), "ownership_retention must be in (0, 1]"
        ),
    ]
    if shares is not None:
        masks.append(domain_check(shares <= 0.0, "shares_outstanding must be positive"))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        present = v / (1.0 + r) ** n
        post = present * keep
        pre = post - i
        share = i / post
    masks.append(
        domain_check(
            (share >= 1.0) & (i > 0.0) & (post > 0.0),
            "investment must be smaller than the post-money value (exit value "
            "times ownership_retention, discounted at the target return)",
        )
    )
    mask = combine_masks(*masks)
    if shares is None:
        new_shares: Any = math.nan
        price: Any = math.nan
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            new_shares = finalize(apply_mask(shares * share / (1.0 - share), mask))
            price = finalize(apply_mask(pre / shares, mask))
    return VentureCapitalResult(
        exit_value=finalize(v),
        investment=finalize(i),
        discounted_exit_value=finalize(apply_mask(present, mask)),
        ownership_retention=finalize(keep),
        post_money_value=finalize(apply_mask(post, mask)),
        pre_money_value=finalize(apply_mask(pre, mask)),
        required_ownership=finalize(apply_mask(share, mask)),
        exit_ownership=finalize(apply_mask(share * keep, mask)),
        new_shares=new_shares,
        price_per_share=price,
    )


# ---------------------------------------------------------------------------
# Discounted cash flow valuation
# ---------------------------------------------------------------------------


def rescale_growth_path(revenue_growth: Any, compounded_growth: float) -> Any:
    r"""Scale a revenue growth path to a target compounded growth rate.

    The book builds the revenue forecast of a young firm backwards from the
    revenue it can reach when it succeeds, and stresses that the value is
    far more sensitive to that end point, or equivalently to the compounded
    growth rate, than to the year-by-year path. This function keeps the
    shape of a path and multiplies every year's growth by the factor
    :math:`k` that gives the target compounded rate:

    .. math::

        \prod_{t=1}^{n} (1 + k g_t) = (1 + g_c)^n.

    Parameters
    ----------
    revenue_growth : array_like or pandas.Series
        Revenue growth of each forecast year; non-negative, with at least
        one positive value.
    compounded_growth : float
        Target compounded annual growth over the path, above -1.

    Returns
    -------
    ndarray or pandas.Series
        The rescaled path, with the index and name of a Series input. A
        missing (``nan``) year or target makes the whole path ``nan``: the
        scale factor depends on every year.

    Raises
    ------
    ValueError
        If the path is empty or not one-dimensional, or (with the
        ``invalid`` option ``"raise"``) if it has negative or infinite
        values or no positive value, or ``compounded_growth <= -1``.
    TypeError
        If ``compounded_growth`` is not a scalar.

    See Also
    --------
    value_driver_grid : Value over a grid of compounded growth rates.
    investval.growth.revenue_growth_from_market_share : Growth implied by a
        target market share.

    Notes
    -----
    The book does not say how it varied the revenue path for its figure of
    value against compounded growth (illustration 23.7); scaling the whole
    path is investval's choice.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, "Step 2: estimating revenue growth" and illustration 23.7.

    Examples
    --------
    Tesla's path (book illustration 23.1) compounds at 45.24 % a year;
    scaled to 50 %:

    >>> import numpy as np
    >>> from investval.young_firms import rescale_growth_path
    >>> tesla = [1.50, 1.00, 0.80, 0.60, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05]
    >>> path = rescale_growth_path(tesla, 0.50)
    >>> path[:3].round(4)
    array([1.6722, 1.1148, 0.8918])
    >>> round(float(np.prod(1.0 + path) ** 0.1 - 1.0), 4)
    0.5
    """
    if isinstance(compounded_growth, (pd.Series, pd.DataFrame)) or np.ndim(
        compounded_growth
    ):
        raise TypeError("compounded_growth must be a scalar")
    growth, _ = as_1d(revenue_growth, "revenue_growth")
    n = growth.size
    if n == 0:
        raise ValueError("revenue_growth must hold at least one year")
    target = float(compounded_growth)
    known = growth[~np.isnan(growth)]
    mask = combine_masks(
        domain_check(target <= -1.0, "compounded_growth must be greater than -1"),
        domain_check(
            bool(np.any((known < 0.0) | np.isinf(known)) or not np.any(known > 0.0)),
            "revenue_growth must be finite and non-negative with at least one "
            "positive value",
        ),
    )
    if mask is not None or math.isnan(target) or known.size < n:
        # Invalid, or missing (nan) inputs: the scale factor depends on every
        # year, so the whole path is unknown.
        scaled = np.full(n, np.nan)
    else:
        goal = n * math.log1p(target)

        def gap(k: float) -> float:
            return float(np.sum(np.log1p(k * growth))) - goal

        # The bracket may touch k * max(growth) = -1, where log1p is -inf.
        with np.errstate(divide="ignore"):
            if goal >= 0.0:
                lo, hi = 0.0, 1.0
                while gap(hi) < 0.0:
                    hi *= 2.0
            else:
                hi = 0.0
                floor = -1.0 / float(growth.max())
                lo = floor / 2.0
                while gap(lo) > 0.0:
                    lo = floor + (lo - floor) / 2.0
            k = lo if gap(lo) == 0.0 else brentq(gap, lo, hi, xtol=1e-15)
        scaled = k * growth
    if isinstance(revenue_growth, pd.Series):
        return pd.Series(scaled, index=revenue_growth.index, name=revenue_growth.name)
    return scaled


def fcff_revenue_driven(
    base_revenue: float,
    revenue_growth: Any,
    operating_margin: Any,
    tax_rate: Any,
    cost_of_capital: Any,
    stable_growth: float,
    *,
    sales_to_capital: Any = None,
    reinvestment_rate: Any = None,
    nol: float = 0.0,
    base_invested_capital: float | None = None,
    reinvestment_lag: int = 0,
    stable_operating_margin: float | None = None,
    stable_roc: float | None = None,
    stable_reinvestment_rate: float | None = None,
    stable_cost_of_capital: float | None = None,
    stable_tax_rate: float | None = None,
    probability_of_failure: float = 0.0,
    distress_sale_value: float = 0.0,
    cash: float = 0.0,
    debt: float = 0.0,
    shares_outstanding: float | None = None,
    options_value: float = 0.0,
    n_options: float = 0.0,
    strike: float | None = None,
    options_approach: str = "option_value",
    mid_year: bool = False,
) -> RevenueDrivenResult:
    r"""Value a young or money-losing firm from revenue growth and a target margin.

    The book's seven steps for a firm whose earnings cannot anchor a
    forecast:

    1. start from the most recent revenue;
    2. grow revenue along a path that slows as the firm grows;
    3. apply an operating margin that moves from today's (often negative)
       level towards the margin of mature firms in the business, and tax
       the operating income, carrying losses forward
       (:func:`investval.cashflows.taxes_with_nol`);
    4. reinvest the revenue increase divided by a sales-to-capital ratio
       (or, for a firm with positive operating income, a given share of
       it);
    5. discount the free cash flows to the firm at a cost of capital that
       may change every year, compounded: as the firm matures its beta, cost
       of debt and debt ratio move towards those of a mature firm (compute
       each year with :func:`investval.cost_of_capital.capm_cost_of_equity`
       and :func:`investval.cost_of_capital.wacc`, using the tax rate the
       firm pays, ``effective_tax_rate`` of the projection, for the cost of
       debt);
    6. close with a terminal value in which reinvestment is tied to growth
       and to the return on capital of the stable period, weigh the value
       of the operating assets by the probability that the firm fails, and
       add cash;
    7. subtract debt and the employee options to get the value per share.

    .. math::

        FCFF_t = EBIT_t - \text{taxes}_t
        - \frac{R_{t+L} - R_{t+L-1}}{S/C_t}, \qquad
        TV_n = \frac{R_n (1 + g)\, m_{st} (1 - t_{st})
        (1 - g / ROC_{st})}{k_{c,st} - g},

    where :math:`EBIT_t = R_t m_t` and :math:`L` is the reinvestment lag;
    with ``reinvestment_rate`` the reinvestment is instead
    :math:`RR_t \, EBIT_t (1 - t)`. The same model serves any firm valued
    through its revenue and margins, for example a mature firm whose margins
    have collapsed (MGM Resorts, book illustration 22.8).

    Parameters
    ----------
    base_revenue : float
        Revenue of the latest twelve months (year 0); must be positive.
    revenue_growth : array_like or pandas.Series
        Revenue growth of each forecast year; its length sets the horizon
        and a Series index labels the projection. Per-year Series among the
        inputs are aligned on their labels as in pandas arithmetic (never
        paired by position) and label the projection; Series with different
        labels raise ``ValueError``. See
        :func:`investval.growth.revenue_growth_from_market_share` and
        :func:`rescale_growth_path`.
    operating_margin : float, array_like or pandas.Series
        Pre-tax operating margin (EBIT over revenue) of each year, for
        example :func:`investval.growth.transition_path` from the current
        margin to the target.
    tax_rate : float, array_like or pandas.Series
        Marginal tax rate, constant or one per year, in [0, 1].
    cost_of_capital : float, array_like or pandas.Series
        Cost of capital of each year, compounded year by year (see
        :func:`investval.cost_of_capital.wacc`); greater than -1.
    stable_growth : float
        Growth rate after the forecast; must be below the stable cost of
        capital.
    sales_to_capital : float, array_like or pandas.Series, optional
        Revenue per unit of new capital invested, constant or one per year;
        must be positive. Reinvestment is the revenue increase divided by
        it. Give this or ``reinvestment_rate``.
    reinvestment_rate : float, array_like or pandas.Series, optional
        Reinvestment as a share of after-tax operating income, constant or
        one per year; meaningful once that income is positive.
    nol : float, default 0.0
        Net operating loss carried forward into year 1.
    base_invested_capital : float, optional
        Invested capital at the start of year 1 (book debt plus book equity,
        including capitalised R&D, minus cash); adds the
        ``invested_capital`` and ``roc`` columns, the check on the forecast.
    reinvestment_lag : int, default 0
        Years between reinvestment and the growth it creates (with
        ``sales_to_capital``). With a lag of one the reinvestment of year
        *t* pays for the revenue growth of year *t + 1*; revenue after the
        forecast grows at ``stable_growth``.
    stable_operating_margin : float, optional
        Pre-tax operating margin of the terminal year; defaults to the
        margin of the last forecast year. Pass the target margin when the
        margin path only approaches it.
    stable_roc : float, optional
        Return on capital after the forecast; sets the stable reinvestment
        rate to ``stable_growth / stable_roc``. Give this or
        ``stable_reinvestment_rate``.
    stable_reinvestment_rate : float, optional
        Share of after-tax operating income reinvested after the forecast.
    stable_cost_of_capital : float, optional
        Cost of capital after the forecast; defaults to that of the last
        forecast year.
    stable_tax_rate : float, optional
        Tax rate of the terminal year; defaults to the last forecast year's
        rate. Losses still carried forward at the end of the forecast are
        not used in the terminal value (see ``ending_nol``).
    probability_of_failure : float, default 0.0
        Probability that the firm does not survive as a going concern, for
        example from :func:`failure_probability`. Leave it at zero when the
        cash flows already include the bad outcomes.
    distress_sale_value : float, default 0.0
        Proceeds from the operating assets if the firm fails.
    cash : float, default 0.0
        Cash, marketable securities and other non-operating assets. Use a
        recent balance: young firms burn cash quickly.
    debt : float, default 0.0
        Debt (including the debt value of leases) and other claims that come
        before common equity, such as preferred stock.
    shares_outstanding : float, optional
        Shares outstanding; gives ``value_per_share``.
    options_value : float, default 0.0
        Value of all employee options outstanding (vested or not), for
        example ``n_options`` times
        :func:`investval.options.dilution_adjusted_call`; used by the
        option value approach.
    n_options : float, default 0.0
        Number of options outstanding; used by the treasury stock and fully
        diluted approaches.
    strike : float, optional
        Average exercise price of the options; needed by the treasury stock
        approach.
    options_approach : {"option_value", "treasury_stock", "fully_diluted"}, default "option_value"
        How the options enter the value per share: subtract their value
        and divide by the shares outstanding (the book's choice); add the
        exercise proceeds and divide by the fully diluted number of shares;
        or simply divide by the fully diluted number.
    mid_year : bool, default False
        Discount the forecast cash flows from the middle of each year.

    Returns
    -------
    RevenueDrivenResult
        Value of the operating assets, the firm and the equity, the value per
        share, the terminal value and the year-by-year projection.

    Raises
    ------
    ValueError
        If a per-year input has the wrong length or other labels than the
        forecast years, not exactly one of ``sales_to_capital`` and
        ``reinvestment_rate`` or of ``stable_roc`` and
        ``stable_reinvestment_rate`` is given, ``options_approach`` is
        unknown, the treasury stock approach lacks a strike,
        ``reinvestment_lag`` is not a non-negative integer or is used
        without ``sales_to_capital``, or (with the
        ``invalid`` option ``"raise"``) an input is outside its domain: base
        revenue, sales-to-capital ratio, stable return on capital or shares
        not positive, tax rates or the probability of failure outside
        [0, 1], a negative NOL, a cost of capital not above -1, or the
        stable cost of capital not above stable growth. Each invalid input
        is reported once, by its name.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    investval.cost_of_capital.wacc : The cost of capital of each year.
    investval.growth.revenue_projection : Revenue, margins and reinvestment
        without the valuation.
    investval.growth.transition_path : Margin paths.
    investval.dcf.distress_adjusted_value : The failure adjustment.
    value_driver_grid, implied_value_driver : What drives the value.

    Notes
    -----
    The implied return on capital of each year, after-tax operating income
    over the capital invested at the start of the year, is the check on the
    assumptions: it should approach the return assumed for the stable
    period, and a value far above the industry's means that the
    sales-to-capital ratio understates the reinvestment the growth needs.
    Negative cash flows in the early years are not a reason to add shares
    to the denominator: the value already reflects the capital the firm
    must raise (``financing_need``).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, "General framework for analysis", steps 1-7, illustrations
       23.1-23.6.

    Examples
    --------
    Tesla Motors (book illustrations 23.1-23.6): revenue of $117 million,
    growth from 150 % down to 5 % in year 10, a -69.28 % margin closing a
    third of the gap to 10 % each year, a 40 % tax rate and $141 million of
    losses carried forward, a sales-to-capital ratio of 2, the cost of
    capital path of illustration 23.4, stable growth of 3.5 % with a 10 %
    return on capital; $196 million of cash, $110 million of debt, 95.63
    million shares and options worth $328 million:

    >>> from investval.growth import transition_path
    >>> from investval.young_firms import fcff_revenue_driven
    >>> res = fcff_revenue_driven(
    ...     117.0,
    ...     [1.50, 1.00, 0.80, 0.60, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05],
    ...     transition_path(-0.6928, 0.10, 10, gap_closed=1 / 3),
    ...     0.40,
    ...     [0.1089] * 5 + [0.1010, 0.0950, 0.0889, 0.0781, 0.0625],
    ...     0.035,
    ...     sales_to_capital=2.0,
    ...     nol=141.0,
    ...     stable_operating_margin=0.10,
    ...     stable_roc=0.10,
    ...     cash=196.0,
    ...     debt=110.0,
    ...     shares_outstanding=95.63,
    ...     options_value=328.0,
    ... )
    >>> res.projection[["revenue", "ebit", "fcff"]].round(1).head(3)
            revenue   ebit   fcff
    period
    1         292.5 -125.3 -213.1
    2         585.0 -147.6 -293.9
    3        1053.0 -142.1 -376.1
    >>> round(res.firm_value, 1), round(res.value_per_share, 2)
    (1739.0, 13.6)

    The book prints a firm value of $1,730 million and $13.57 a share: its
    tables from illustration 23.3 on start from a margin of about -69.87 %
    and the unrounded revenue of $116.744 million, and its last division is
    off by six cents (see the user guide).
    """
    k_options = _scalar(n_options, "n_options")
    _check_options(options_approach, k_options, strike)
    lag = _non_negative_int(reinvestment_lag, "reinvestment_lag")
    if (sales_to_capital is None) == (reinvestment_rate is None):
        raise ValueError("give exactly one of sales_to_capital and reinvestment_rate")
    if lag and sales_to_capital is None:
        raise ValueError("reinvestment_lag needs sales_to_capital")
    if (stable_roc is None) == (stable_reinvestment_rate is None):
        raise ValueError("give exactly one of stable_roc and stable_reinvestment_rate")
    r0 = _scalar(base_revenue, "base_revenue")
    g_st = _scalar(stable_growth, "stable_growth")
    # Per-year Series are matched on their labels, which label the forecast.
    years, index = _align_years(
        revenue_growth=revenue_growth,
        operating_margin=operating_margin,
        tax_rate=tax_rate,
        cost_of_capital=cost_of_capital,
        sales_to_capital=sales_to_capital,
        reinvestment_rate=reinvestment_rate,
    )
    growth, _ = as_1d(years["revenue_growth"], "revenue_growth")
    n = growth.size
    if n == 0:
        raise ValueError("revenue_growth must hold at least one year")
    margin = _per_year(years["operating_margin"], n, "operating_margin")
    rates_tax = _per_year(years["tax_rate"], n, "tax_rate")
    rates = _per_year(years["cost_of_capital"], n, "cost_of_capital")
    bad_rates = rates <= -1.0
    if domain_check(bool(np.any(bad_rates)), "cost_of_capital must be greater than -1"):
        rates = np.where(bad_rates, np.nan, rates)

    # Steps 2-3: revenue, operating income and taxes with losses carried forward.
    operations = revenue_projection(r0, growth, margin)
    revenue = operations["revenue"].to_numpy()
    ebit = operations["ebit"].to_numpy()
    schedule = taxes_with_nol(ebit, _scalar(nol, "nol"), rates_tax).schedule
    after_tax = schedule["after_tax_operating_income"].to_numpy()

    # Step 4: reinvestment from the revenue increase (possibly lagged) or
    # as a share of after-tax operating income.
    if sales_to_capital is not None:
        s2c = _per_year(years["sales_to_capital"], n, "sales_to_capital")
        later = revenue[-1] * (1.0 + g_st) ** np.arange(1, lag + 1)
        change = np.diff(np.concatenate(([r0], revenue, later)))[lag : lag + n]
        reinvest = np.asarray(
            reinvestment_from_sales_to_capital(change, s2c), dtype=float
        )
    else:
        reinvest = (
            _per_year(years["reinvestment_rate"], n, "reinvestment_rate") * after_tax
        )
    fcff = after_tax - reinvest
    columns: dict[str, np.ndarray] = {
        "revenue_growth": growth,
        "revenue": revenue,
        "operating_margin": margin,
        "ebit": ebit,
        "taxes": schedule["taxes"].to_numpy(),
        "effective_tax_rate": schedule["effective_tax_rate"].to_numpy(),
        "ebit_after_tax": after_tax,
        "nol": schedule["ending_nol"].to_numpy(),
        "reinvestment": reinvest,
    }
    if base_invested_capital is not None:
        k0 = _scalar(base_invested_capital, "base_invested_capital")
        capital_mask = domain_check(k0 <= 0.0, "base_invested_capital must be positive")
        capital = k0 + np.concatenate(([0.0], np.cumsum(reinvest)[:-1]))
        if capital_mask is not None:
            capital = np.full(n, np.nan)
        columns["invested_capital"] = capital
        with np.errstate(divide="ignore", invalid="ignore"):
            columns["roc"] = after_tax / capital
    columns["fcff"] = fcff

    # Step 6: terminal value with reinvestment tied to growth.
    margin_st = (
        float(margin[-1])
        if stable_operating_margin is None
        else _scalar(stable_operating_margin, "stable_operating_margin")
    )
    if stable_tax_rate is None:
        # The last year's rate, already checked with the per-year rates.
        tax_st = float(rates_tax[-1])
        if tax_st < 0.0 or tax_st > 1.0:
            tax_st = math.nan
    else:
        tax_st = _scalar(stable_tax_rate, "stable_tax_rate")
        if domain_check(
            tax_st < 0.0 or tax_st > 1.0, "stable_tax_rate must be between 0 and 1"
        ):
            tax_st = math.nan
    rate_st = (
        float(rates[-1])
        if stable_cost_of_capital is None
        else _scalar(stable_cost_of_capital, "stable_cost_of_capital")
    )
    if domain_check(
        rate_st <= g_st, "stable_cost_of_capital must be greater than stable_growth"
    ):
        rate_st = math.nan
    revenue_next = float(revenue[-1]) * (1.0 + g_st)
    earnings_next = revenue_next * margin_st * (1.0 - tax_st)
    if stable_roc is not None:
        roc_st = _scalar(stable_roc, "stable_roc")
        if domain_check(roc_st <= 0.0, "stable_roc must be positive"):
            roc_st = math.nan
        rr_st = float(_stable_reinvestment_rate(g_st, roc_st))
        tv = terminal_value_from_earnings(earnings_next, rate_st, g_st, roc_st)
    else:
        rr_st = _scalar(stable_reinvestment_rate, "stable_reinvestment_rate")
        tv = terminal_value_stable_growth(earnings_next * (1.0 - rr_st), rate_st, g_st)
    flows = fcff if index is None else pd.Series(fcff, index=index)
    dcf = discount_cash_flows(
        flows, rates, terminal_value=tv, mid_year=mid_year, columns=columns
    )

    # Survival, non-operating assets and claims on the firm.
    p = _scalar(probability_of_failure, "probability_of_failure")
    if domain_check(
        p < 0.0 or p > 1.0, "probability_of_failure must be between 0 and 1"
    ):
        p = math.nan
    distress = _scalar(distress_sale_value, "distress_sale_value")
    operating = float(distress_adjusted_value(dcf.value, distress, p))
    cash_ = _scalar(cash, "cash")
    debt_ = _scalar(debt, "debt")
    firm = operating + cash_
    equity = firm - debt_
    options = _scalar(options_value, "options_value")
    per_share = _value_per_share(
        equity,
        shares_outstanding,
        approach=options_approach,
        options_value=options,
        n_options=k_options,
        strike=strike,
    )
    product = float(np.prod(1.0 + growth))
    compounded = (
        float(compound_growth_rate(1.0, product, n)) if product > 0.0 else math.nan
    )
    shortfall = float(np.maximum(0.0, -np.min(np.cumsum(fcff))))
    return RevenueDrivenResult(
        value=dcf.value,
        pv_cash_flows=dcf.pv_cash_flows,
        terminal_value=dcf.terminal_value,
        pv_terminal_value=dcf.pv_terminal_value,
        projection=dcf.projection,
        stable_growth=g_st,
        stable_operating_margin=margin_st,
        stable_reinvestment_rate=rr_st,
        stable_cost_of_capital=rate_st,
        compounded_revenue_growth=compounded,
        terminal_revenue=revenue_next,
        terminal_ebit_after_tax=earnings_next,
        ending_nol=float(schedule["ending_nol"].iloc[-1]),
        financing_need=shortfall,
        probability_of_failure=p,
        distress_sale_value=distress,
        value_of_operating_assets=operating,
        cash=cash_,
        firm_value=firm,
        debt=debt_,
        equity_value=equity,
        options_value=options,
        value_per_share=per_share,
    )


# ---------------------------------------------------------------------------
# Value drivers
# ---------------------------------------------------------------------------


def value_driver_grid(
    valuation: Callable[..., Any],
    drivers: Mapping[str, Any],
    *,
    output: str | Callable[[Any], float] | None = "value_per_share",
) -> pd.Series | pd.DataFrame:
    """Value of a firm over a grid of one or two value drivers.

    The book closes its valuation of a young firm by asking which inputs
    drive the value; for a young firm they are almost always revenue growth
    and the target operating margin (illustration 23.7). This function
    calls a valuation once per driver value, or per pair of values, and
    collects one number from each result.

    Parameters
    ----------
    valuation : callable
        Function that takes the drivers as keyword arguments and returns a
        result object (for example a :class:`RevenueDrivenResult`) or a
        number.
    drivers : mapping of str to array_like
        One or two driver names, each with the values to try.
    output : str, callable or None, default "value_per_share"
        Field of the result to collect, or a function of the result. Ignored
        when the valuation returns a number.

    Returns
    -------
    pandas.Series or pandas.DataFrame
        For one driver, a Series indexed by its values and named after
        ``output``; for two, a DataFrame with the first driver's values as
        rows and the second's as columns.

    Raises
    ------
    ValueError
        If ``drivers`` does not name one or two inputs.

    See Also
    --------
    implied_value_driver : The driver value that justifies a price.
    rescale_growth_path : A revenue path with a given compounded growth.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, "Value drivers", illustration 23.7 and figures 23.2-23.3.

    Examples
    --------
    Value of $100 of revenue at a value-to-sales multiple that rises with
    the margin:

    >>> from investval.young_firms import value_driver_grid
    >>> value_driver_grid(
    ...     lambda margin: 100.0 * margin / 0.05, {"margin": [0.05, 0.10]}
    ... )
    margin
    0.05    100.0
    0.10    200.0
    dtype: float64
    """
    names = list(drivers)
    if len(names) not in (1, 2):
        raise ValueError("drivers must name one or two inputs of the valuation")
    read_field = False

    def evaluate(**kwargs: Any) -> float:
        nonlocal read_field
        result = valuation(**kwargs)
        if not isinstance(result, numbers.Real):
            read_field = True
        return _read_output(result, output)

    first = list(drivers[names[0]])
    if len(names) == 1:
        data = [evaluate(**{names[0]: x}) for x in first]
        name = output if read_field and isinstance(output, str) else None
        return pd.Series(data, index=pd.Index(first, name=names[0]), name=name)
    second = list(drivers[names[1]])
    grid = [[evaluate(**{names[0]: x, names[1]: y}) for y in second] for x in first]
    return pd.DataFrame(
        grid,
        index=pd.Index(first, name=names[0]),
        columns=pd.Index(second, name=names[1]),
    )


def implied_value_driver(
    valuation: Callable[[float], Any],
    target: float,
    bracket: tuple[float, float],
    *,
    output: str | Callable[[Any], float] | None = "value_per_share",
) -> float:
    """Value of a driver at which the valuation equals a target, such as a price.

    Even a noisy valuation answers a useful question: what would one have to
    believe to pay the market price? The book finds, for example, that
    Tesla's $29 share price needs a target margin of about 14 % or
    compounded revenue growth of 50-55 % a year, other things equal
    (illustration 23.7). The driver is solved for with Brent's method.

    Parameters
    ----------
    valuation : callable
        Function of the driver value returning a result object or a number.
    target : float
        Value to match, for example the market price per share.
    bracket : tuple of float
        Driver values ``(low, high)`` between which the valuation crosses
        the target.
    output : str, callable or None, default "value_per_share"
        Field of the result to match, or a function of the result. Ignored
        when the valuation returns a number.

    Returns
    -------
    float
        Driver value at which the valuation equals ``target``.

    Raises
    ------
    ValueError
        If the valuation does not cross the target within ``bracket``.
    ConvergenceError
        If the root finder fails.

    See Also
    --------
    value_driver_grid : The value over a grid of drivers.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 23, illustration 23.7 and "Estimation noise".

    Examples
    --------
    Growth that doubles revenue in ten years:

    >>> from investval.young_firms import implied_value_driver
    >>> round(
    ...     implied_value_driver(lambda g: 100.0 * (1.0 + g) ** 10, 200.0, (0.0, 0.5)),
    ...     4,
    ... )
    0.0718
    """
    lo, hi = (float(b) for b in bracket)
    goal = float(target)

    def gap(x: float) -> float:
        return _read_output(valuation(x), output) - goal

    f_lo, f_hi = gap(lo), gap(hi)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo * f_hi > 0.0:
        raise ValueError(
            f"the target is not bracketed: the valuation gives {f_lo + goal} at "
            f"{lo} and {f_hi + goal} at {hi}"
        )
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    try:
        root = brentq(gap, lo, hi, xtol=1e-12, maxiter=200)
    except (RuntimeError, ValueError) as exc:  # pragma: no cover - brentq failure
        raise ConvergenceError(f"no driver value found: {exc}") from exc
    return float(root)
