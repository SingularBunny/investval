r"""Risk-free rates, equity risk premiums, country risk and default spreads.

Every model of risk and return in the book (ch. 4) starts from the rate an
investor can earn without risk and adds one or more risk premiums. Book
chapter 7 shows how to estimate both inputs; this module implements its
methods:

* **risk-free rates** - from a government bond net of its default spread
  (:func:`riskfree_rate_government_bond`), from expected inflation plus a
  real rate (:func:`riskfree_rate_fundamentals`), from forward exchange
  rates (:func:`riskfree_rate_forward`), or by converting a rate from one
  currency to another with the inflation differential
  (:func:`convert_rate_currency`);
* **historical equity risk premiums** - arithmetic and geometric averages of
  the excess return of stocks over government securities and the standard
  error of the estimate (:func:`historical_equity_risk_premium`,
  :func:`risk_premium_standard_error`, :func:`geometric_average_return`);
* **implied equity risk premiums** - the premium that makes the present
  value of the cash flows of a stock index equal to its level
  (:func:`implied_equity_risk_premium`,
  :func:`implied_equity_risk_premium_gordon`);
* **country risk** - country risk premiums from the sovereign default
  spread and the relative volatility of equities
  (:func:`country_risk_premium_combined`,
  :func:`country_risk_premium_relative_volatility`), a company's exposure
  to country risk (:func:`country_risk_lambda`) and the cost of equity with
  country risk under the three approaches of the book
  (:func:`country_risk_cost_of_equity`);
* **default spreads on bonds** - from a sample of bonds
  (:func:`average_default_spread`); the spread of a rating class comes from
  :func:`investval.cost_of_capital.rating_default_spread` with
  ``table="bonds"`` (table 7.6).

The tables of the chapter are available as DataFrames in
:mod:`investval.datasets` (:func:`~investval.datasets.load_historical_premiums_us`,
:func:`~investval.datasets.load_historical_premiums_global`,
:func:`~investval.datasets.load_country_default_spreads`,
:func:`~investval.datasets.load_bond_default_spreads`). They describe markets
at the start of 2011: they reproduce the book's examples but are not current
data.

All rates are decimals (``0.0431`` for 4.31 %).
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from ._results import Result
from ._typing import FloatLike
from ._validation import (
    apply_mask,
    as_1d,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    prepare,
)
from .cost_of_capital import capm_cost_of_equity
from .dcf import DCFResult, discount_cash_flows
from .exceptions import ConvergenceError

__all__ = [
    "HistoricalPremiumResult",
    "ImpliedPremiumResult",
    "aggregate_country_risk_premium",
    "average_default_spread",
    "convert_rate_currency",
    "country_risk_cost_of_equity",
    "country_risk_lambda",
    "country_risk_premium_combined",
    "country_risk_premium_relative_volatility",
    "current_yield",
    "geometric_average_return",
    "historical_equity_risk_premium",
    "implied_equity_risk_premium",
    "implied_equity_risk_premium_gordon",
    "implied_equity_risk_premium_regression",
    "recommended_equity_risk_premium",
    "relative_volatility",
    "risk_premium_standard_error",
    "riskfree_rate_forward",
    "riskfree_rate_fundamentals",
    "riskfree_rate_government_bond",
    "total_equity_risk_premium",
]

# ---------------------------------------------------------------------------
# Risk-free rates
# ---------------------------------------------------------------------------


def riskfree_rate_government_bond(
    government_bond_rate: FloatLike, default_spread: FloatLike
) -> Any:
    r"""Risk-free rate from a government bond that carries default risk.

    When the government of a currency can default even on its local
    currency debt, the yield of its bonds contains a default spread. The
    risk-free rate in that currency is the yield net of the spread.

    Parameters
    ----------
    government_bond_rate : float, array_like or pandas object
        Yield of a long-term government bond in the local currency.
    default_spread : float, array_like or pandas object
        Default spread of the government: the typical spread of the local
        currency sovereign rating (table 7.5) or the spread of a credit
        default swap on the government.

    Returns
    -------
    float, ndarray or pandas object
        :math:`r_f = \text{government bond rate} - \text{default spread}`.

    See Also
    --------
    investval.datasets.load_country_default_spreads : Rating-based and CDS
        spreads, 2011.
    riskfree_rate_fundamentals : Alternative when no bond trades.

    Notes
    -----
    A government rated Aaa (Moody's) or AAA (S&P) in its local currency is
    treated as default-free; its bond rate is the risk-free rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Risk-free rates when there is no default-free entity".

    Examples
    --------
    India, early 2011 (book, ch. 7): a 10-year rupee bond yields 8 % and
    the Ba1 rating carries a 2.40 % spread:

    >>> from investval.rates import riskfree_rate_government_bond
    >>> round(riskfree_rate_government_bond(0.08, 0.024), 4)
    0.056
    """
    y, s = prepare(government_bond_rate, default_spread)
    mask = domain_check(s < 0.0, "default_spread must be non-negative")
    return finalize(apply_mask(y - s, mask))


def riskfree_rate_fundamentals(
    expected_inflation: FloatLike, real_rate: FloatLike
) -> Any:
    r"""Risk-free rate built from expected inflation and a real rate.

    When the government issues no bonds in the local currency, or they do
    not trade, the book estimates the risk-free rate as expected inflation
    in the currency plus the expected long-term real rate.

    Parameters
    ----------
    expected_inflation : float, array_like or pandas object
        Expected inflation rate of the currency, for example the current
        inflation rate extrapolated.
    real_rate : float, array_like or pandas object
        Expected long-term real rate: the yield of inflation-protected US
        Treasury bonds (TIPS) if real rates are the same across markets, or
        the long-term real growth rate of the economy.

    Returns
    -------
    float, ndarray or pandas object
        :math:`r_f = \text{expected inflation} + \text{real rate}`.

    See Also
    --------
    investval.tvm.real_to_nominal : The exact (Fisher) combination
        :math:`(1 + r)(1 + \pi) - 1`.

    Notes
    -----
    The book adds the two components; the product form differs by the
    cross term :math:`r \pi`, which matters only at high inflation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Risk-free rates when there is no default-free entity: using
       fundamentals".

    Examples
    --------
    India, 2011 (book, ch. 7): 6 % expected inflation plus the 1 % TIPS
    rate:

    >>> from investval.rates import riskfree_rate_fundamentals
    >>> round(riskfree_rate_fundamentals(0.06, real_rate=0.01), 4)
    0.07
    """
    i, r = prepare(expected_inflation, real_rate)
    return finalize(i + r)


def riskfree_rate_forward(
    spot_exchange_rate: FloatLike,
    forward_exchange_rate: FloatLike,
    foreign_riskfree_rate: FloatLike,
    maturity: FloatLike,
) -> Any:
    r"""Local-currency risk-free rate implied by a forward exchange rate.

    Interest rate parity ties the forward exchange rate to the interest
    rates of the two currencies:

    .. math::

        F = S \, \frac{(1 + r_{local})^n}{(1 + r_{foreign})^n}.

    Solving for :math:`r_{local}` gives the risk-free rate of the local
    currency from the risk-free rate of the foreign (mature) currency.

    Parameters
    ----------
    spot_exchange_rate : float, array_like or pandas object
        Spot rate, in units of the local currency per unit of the foreign
        currency (for example, baht per dollar).
    forward_exchange_rate : float, array_like or pandas object
        Forward rate for delivery in ``maturity`` years, same quotation.
    foreign_riskfree_rate : float, array_like or pandas object
        Risk-free rate of the foreign currency for the same maturity (for
        example, the US Treasury bond rate).
    maturity : float, array_like or pandas object
        Maturity of the forward contract in years.

    Returns
    -------
    float, ndarray or pandas object
        :math:`r_{local} = (1 + r_{foreign}) (F / S)^{1/n} - 1`.

    See Also
    --------
    convert_rate_currency : Conversion with an inflation differential.

    Notes
    -----
    Long-dated forwards are rarely available in emerging markets. When only
    a one-year forward exists, the book (footnote to the Thai example)
    computes the one-year local rate, takes its spread over the one-year
    Treasury bill rate and adds it to the long-term Treasury bond rate.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Risk-free rates when there is no default-free entity:
       derivatives markets".

    Examples
    --------
    Thailand (book, ch. 7): spot 38.10 baht per dollar, 10-year forward
    61.36, US T-bond rate 5 %:

    >>> from investval.rates import riskfree_rate_forward
    >>> round(riskfree_rate_forward(38.10, 61.36, 0.05, maturity=10), 4)
    0.1012
    """
    s, f, r, n = prepare(
        spot_exchange_rate, forward_exchange_rate, foreign_riskfree_rate, maturity
    )
    mask = combine_masks(
        domain_check((s <= 0.0) | (f <= 0.0), "exchange rates must be positive"),
        domain_check(n <= 0.0, "maturity must be positive"),
        domain_check(r <= -1.0, "foreign_riskfree_rate must be greater than -1"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (1.0 + r) * (f / s) ** (1.0 / n) - 1.0
    return finalize(apply_mask(result, mask))


def convert_rate_currency(
    rate: FloatLike, inflation: FloatLike, target_inflation: FloatLike
) -> Any:
    r"""Convert a rate from one currency to another with expected inflation.

    If expected inflation is the only reason rates differ across
    currencies, a rate in a mature currency (US dollars, euros) converts to
    a rate in another currency through the inflation differential. The
    book applies the same conversion to risk-free rates and to costs of
    equity.

    Parameters
    ----------
    rate : float, array_like or pandas object
        Rate in the original currency, for example a dollar risk-free rate
        or a dollar cost of equity.
    inflation : float, array_like or pandas object
        Expected inflation of the original currency.
    target_inflation : float, array_like or pandas object
        Expected inflation of the target currency.

    Returns
    -------
    float, ndarray or pandas object
        :math:`(1 + r) \, \dfrac{1 + \pi_{target}}{1 + \pi} - 1`.

    See Also
    --------
    riskfree_rate_forward : Market-based alternative.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Risk-free rates when there is no default-free entity:
       converting a risk-free rate" and "Estimating asset exposure to
       country risk premiums".

    Examples
    --------
    Indonesia (book, ch. 7): a 4 % dollar risk-free rate, 2 % dollar and
    11 % rupiah inflation:

    >>> from investval.rates import convert_rate_currency
    >>> round(convert_rate_currency(0.04, inflation=0.02, target_inflation=0.11), 4)
    0.1318

    Petrobras's 11.77 % dollar cost of equity in reais, with 6 % Brazilian
    inflation:

    >>> round(convert_rate_currency(0.1177, inflation=0.02, target_inflation=0.06), 4)
    0.1615
    """
    r, a, b = prepare(rate, inflation, target_inflation)
    mask = domain_check(
        (a <= -1.0) | (b <= -1.0),
        "inflation and target_inflation must be greater than -1",
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (1.0 + r) * (1.0 + b) / (1.0 + a) - 1.0
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Historical equity risk premiums
# ---------------------------------------------------------------------------


def _geometric_mean(values: np.ndarray) -> Any:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.expm1(np.mean(np.log1p(values), axis=0))


def geometric_average_return(returns: Any) -> Any:
    r"""Compounded (geometric) average of a series of periodic returns.

    Parameters
    ----------
    returns : array_like, pandas.Series or pandas.DataFrame
        Periodic returns as decimals, periods along the first axis. Each
        column of a DataFrame (or of a 2-D array) is a separate series.
        Missing values propagate.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\left[\prod_{t=1}^{N} (1 + r_t)\right]^{1/N} - 1`, a float for
        one series and one value per column otherwise.

    Raises
    ------
    ValueError
        If ``returns`` is empty or has more than two dimensions.

    See Also
    --------
    historical_equity_risk_premium : Arithmetic and geometric premiums.

    Notes
    -----
    Equivalently :math:`(V_N / V_0)^{1/N} - 1` with :math:`V_0` and
    :math:`V_N` the value of an investment at the start and the end of the
    period (footnote to "Arithmetic and geometric averages"). The geometric
    average never exceeds the arithmetic one.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Historical risk premiums: arithmetic and geometric averages".

    Examples
    --------
    >>> from investval.rates import geometric_average_return
    >>> round(geometric_average_return([0.10, -0.05, 0.20]), 4)
    0.0784
    """
    labels = None
    values: np.ndarray
    if isinstance(returns, pd.DataFrame):
        values = returns.to_numpy(dtype=np.float64)
        labels = returns.columns
    elif isinstance(returns, pd.Series):
        values = returns.to_numpy(dtype=np.float64)
    else:
        try:
            values = np.asarray(returns, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError("returns must be a sequence of numbers") from exc
    if values.ndim not in (1, 2):
        raise ValueError(
            f"returns must be one- or two-dimensional; got shape {values.shape}"
        )
    if values.shape[0] == 0:
        raise ValueError("returns must contain at least one period")
    mask = domain_check(
        np.any(values < -1.0, axis=0), "returns must be at least -1 (-100 %)"
    )
    result = apply_mask(_geometric_mean(values), mask)
    if labels is not None:
        return pd.Series(result, index=labels, name="geometric_average")
    return finalize(result)


def risk_premium_standard_error(
    standard_deviation: FloatLike, n_years: FloatLike
) -> Any:
    r"""Standard error of a historical (arithmetic average) risk premium.

    Parameters
    ----------
    standard_deviation : float, array_like or pandas object
        Annual standard deviation of stock returns (or of the annual
        premiums).
    n_years : float, array_like or pandas object
        Number of annual observations in the average.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\sigma / \sqrt{n}`.

    See Also
    --------
    historical_equity_risk_premium : Estimate the premium and its error.

    Notes
    -----
    The formula assumes that annual returns are uncorrelated over time;
    the book warns that the evidence of serial correlation makes the true
    standard errors larger. With a 20 % standard deviation, a 10-year
    premium has a standard error of 6.3 %, as large as the premium itself,
    which is why the book estimates premiums over very long periods.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Historical risk premiums", table 7.2.

    Examples
    --------
    Table 7.2 of the book, a 20 % standard deviation:

    >>> from investval.rates import risk_premium_standard_error
    >>> risk_premium_standard_error(0.20, [5, 10, 25, 50]).round(4)
    array([0.0894, 0.0632, 0.04  , 0.0283])
    """
    sd, n = prepare(standard_deviation, n_years)
    mask = combine_masks(
        domain_check(sd < 0.0, "standard_deviation must be non-negative"),
        domain_check(n <= 0.0, "n_years must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = sd / np.sqrt(n)
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class HistoricalPremiumResult(Result):
    """Historical equity risk premium estimated from annual returns.

    Attributes
    ----------
    arithmetic_premium : float
        Average annual excess return of stocks over the risk-free security,
        the unbiased estimate of next year's premium if returns are
        uncorrelated over time.
    geometric_premium : float
        Geometric average return of stocks minus the geometric average
        return of the risk-free security, the book's choice for long-term
        expected returns.
    standard_error : float
        Standard error of the arithmetic premium,
        ``standard_deviation / sqrt(n_years)``.
    standard_deviation : float
        Sample standard deviation of the annual excess returns.
    n_years : int
        Number of annual observations.
    arithmetic_stock_return : float
        Arithmetic average return of stocks.
    geometric_stock_return : float
        Geometric average return of stocks.
    arithmetic_riskfree_return : float
        Arithmetic average return of the risk-free security.
    geometric_riskfree_return : float
        Geometric average return of the risk-free security.
    """

    arithmetic_premium: float
    geometric_premium: float
    standard_error: float
    standard_deviation: float
    n_years: int
    arithmetic_stock_return: float
    geometric_stock_return: float
    arithmetic_riskfree_return: float
    geometric_riskfree_return: float


def historical_equity_risk_premium(
    stock_returns: Any, riskfree_returns: Any
) -> HistoricalPremiumResult:
    r"""Historical equity risk premium from annual returns.

    The historical premium is the average return of stocks in excess of the
    return of a default-free government security over a long period. The
    estimate depends on three choices the book discusses: the period, the
    risk-free security (bills or bonds) and the averaging method.

    Parameters
    ----------
    stock_returns : array_like or pandas.Series of shape (n,)
        Annual returns of a broad stock index (dividends included).
    riskfree_returns : array_like or pandas.Series of shape (n,)
        Annual returns of the risk-free security over the same years. Use
        the long-term government bond when the premium will be added to a
        long-term bond rate, as in valuation. Two Series are aligned on
        their index (years present in both).

    Returns
    -------
    HistoricalPremiumResult
        Arithmetic and geometric premiums, the standard error of the
        arithmetic premium and the averages behind them.

    Raises
    ------
    ValueError
        If the series have different lengths or fewer than two years.

    See Also
    --------
    investval.datasets.load_historical_premiums_us : The book's estimates for
        1928-2010.
    risk_premium_standard_error : Standard error from a standard deviation.

    Notes
    -----
    .. math::

        ERP_{arith} = \frac{1}{n} \sum_{t=1}^{n} (R_{m,t} - R_{f,t}), \qquad
        ERP_{geo} = \bar R_m^{geo} - \bar R_f^{geo}, \qquad
        SE = \frac{s(R_m - R_f)}{\sqrt{n}}.

    The arithmetic average overstates the premium when returns are
    negatively correlated over time and is less suited to long horizons;
    the book prefers the geometric premium over T-bonds for valuation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Historical risk premiums".

    Examples
    --------
    >>> from investval.rates import historical_equity_risk_premium
    >>> res = historical_equity_risk_premium(
    ...     [0.15, -0.10, 0.25, 0.05], [0.04, 0.05, 0.03, 0.04]
    ... )
    >>> round(res.arithmetic_premium, 4), round(res.geometric_premium, 4)
    (0.0475, 0.0396)
    >>> round(res.standard_error, 4)
    0.0786
    """
    if isinstance(stock_returns, pd.Series) and isinstance(riskfree_returns, pd.Series):
        stock_returns, riskfree_returns = stock_returns.align(
            riskfree_returns, join="inner"
        )
    stocks, _ = as_1d(stock_returns, "stock_returns")
    riskfree, _ = as_1d(riskfree_returns, "riskfree_returns")
    if stocks.size != riskfree.size:
        raise ValueError("stock_returns and riskfree_returns must have the same length")
    n = int(stocks.size)
    if n < 2:
        raise ValueError("at least two years of returns are needed")
    mask = domain_check(
        bool(np.any(stocks < -1.0) or np.any(riskfree < -1.0)),
        "returns must be at least -1 (-100 %)",
    )
    if mask is not None:
        nan = float("nan")
        return HistoricalPremiumResult(nan, nan, nan, nan, n, nan, nan, nan, nan)
    excess = stocks - riskfree
    sd = float(np.std(excess, ddof=1))
    geo_stocks = float(_geometric_mean(stocks))
    geo_riskfree = float(_geometric_mean(riskfree))
    return HistoricalPremiumResult(
        arithmetic_premium=float(np.mean(excess)),
        geometric_premium=geo_stocks - geo_riskfree,
        standard_error=sd / float(np.sqrt(n)),
        standard_deviation=sd,
        n_years=n,
        arithmetic_stock_return=float(np.mean(stocks)),
        geometric_stock_return=geo_stocks,
        arithmetic_riskfree_return=float(np.mean(riskfree)),
        geometric_riskfree_return=geo_riskfree,
    )


# ---------------------------------------------------------------------------
# Implied equity risk premiums
# ---------------------------------------------------------------------------


def implied_equity_risk_premium_gordon(
    index_level: FloatLike,
    next_cash_flow: FloatLike,
    growth: FloatLike,
    riskfree_rate: FloatLike,
) -> Any:
    r"""Implied equity risk premium from a stable-growth (Gordon) model.

    If the market is priced correctly, its level equals the present value
    of the cash flows it will pay. With cash flows growing at a constant
    rate, solving the Gordon growth model for the discount rate gives the
    expected return on stocks; the premium is that return minus the
    risk-free rate.

    Parameters
    ----------
    index_level : float, array_like or pandas object
        Current level of the index (its value).
    next_cash_flow : float, array_like or pandas object
        Expected cash flow to investors next year in index units: dividends
        (and, more completely, buybacks). For an expected yield ``y``, pass
        ``y * index_level``.
    growth : float, array_like or pandas object
        Expected long-term growth rate of earnings and cash flows.
    riskfree_rate : float, array_like or pandas object
        Risk-free rate (the long-term government bond rate).

    Returns
    -------
    float, ndarray or pandas object
        :math:`\dfrac{CF_1}{P} + g - r_f`.

    See Also
    --------
    implied_equity_risk_premium : Two-stage version with a high-growth
        period, the book's preferred implementation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Implied equity premiums".

    Examples
    --------
    The book's introductory example: the S&P 500 at 900, an expected
    dividend yield of 2 %, 7 % growth and a 6 % risk-free rate give a 9 %
    expected return and a 3 % premium:

    >>> from investval.rates import implied_equity_risk_premium_gordon
    >>> round(implied_equity_risk_premium_gordon(900.0, 18.0, 0.07, 0.06), 4)
    0.03
    """
    p, cf, g, rf = prepare(index_level, next_cash_flow, growth, riskfree_rate)
    mask = combine_masks(
        domain_check(p <= 0.0, "index_level must be positive"),
        domain_check(cf <= 0.0, "next_cash_flow must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = cf / p + g - rf
    return finalize(apply_mask(result, mask))


@dataclass(frozen=True, repr=False)
class ImpliedPremiumResult(DCFResult):
    """Outcome of solving a stock index valuation for its expected return.

    Attributes
    ----------
    value : float
        Present value of the projected cash flows at the implied rate:
        the index level the model was solved for.
    pv_cash_flows : float
        Present value of the cash flows of the high-growth period.
    terminal_value : float
        Value of the index at the end of the high-growth period,
        ``terminal_cash_flow / (cost_of_equity - stable_growth)``.
    pv_terminal_value : float
        ``terminal_value`` discounted to today.
    projection : pandas.DataFrame
        One row per high-growth year (index ``year``) with the columns
        ``growth``, ``cash_flow``, ``discount_rate``, ``discount_factor`` and
        ``present_value``.
    cost_of_equity : float
        Implied expected return on stocks, the discount rate that makes the
        present value equal to the index level.
    equity_risk_premium : float
        ``cost_of_equity - riskfree_rate``.
    riskfree_rate : float
        Risk-free rate subtracted to get the premium.
    high_growth : float
        Growth rate of the cash flows during the high-growth period.
    stable_growth : float
        Growth rate after the high-growth period.
    terminal_cash_flow : float
        Cash flow of the first year after the high-growth period.
    """

    cost_of_equity: float
    equity_risk_premium: float
    riskfree_rate: float
    high_growth: float
    stable_growth: float
    terminal_cash_flow: float


def _scalar(value: Any, name: str) -> float:
    if isinstance(value, pd.Series | pd.DataFrame) or np.ndim(value) != 0:
        raise TypeError(f"{name} must be a scalar; got {type(value).__name__}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a scalar number") from exc


def implied_equity_risk_premium(
    index_level: float,
    cash_yield: float,
    high_growth: float,
    riskfree_rate: float,
    *,
    n_years: int = 5,
    stable_growth: float | None = None,
) -> ImpliedPremiumResult:
    r"""Implied equity risk premium from a two-stage model of index cash flows.

    The book's preferred estimate of the equity risk premium needs no
    history: it finds the expected return that makes the present value of
    the cash flows paid by a stock index (dividends plus buybacks) equal to
    its current level, and subtracts the risk-free rate. Cash flows grow at
    ``high_growth`` for ``n_years`` (analysts' consensus earnings growth),
    then at ``stable_growth`` forever.

    Parameters
    ----------
    index_level : float
        Current level of the index.
    cash_yield : float
        Cash returned to investors over the last year (dividends plus
        buybacks) as a fraction of ``index_level``. The cash flow of year
        one is ``index_level * cash_yield * (1 + high_growth)``.
    high_growth : float
        Expected growth rate of the cash flows during the first
        ``n_years`` years.
    riskfree_rate : float
        Risk-free rate (long-term government bond rate).
    n_years : int, default 5
        Length of the high-growth period; the book uses five years, the
        horizon of analysts' growth forecasts. ``0`` gives a stable-growth
        model.
    stable_growth : float, optional
        Growth rate after the high-growth period. Defaults to
        ``riskfree_rate``: the book argues that the long-term growth rate
        of the economy cannot exceed the risk-free rate, the sum of
        expected inflation and the real rate.

    Returns
    -------
    ImpliedPremiumResult
        The implied expected return, the premium, the projected cash flows
        and the terminal value.

    Raises
    ------
    TypeError
        If an input is not a scalar or ``n_years`` is not an integer.
    ValueError
        If ``n_years`` is negative.
    ConvergenceError
        If the root finder fails, which should not happen for valid inputs.

    See Also
    --------
    implied_equity_risk_premium_gordon : Closed-form stable-growth version.
    implied_equity_risk_premium_regression : Premium predicted from the
        Treasury bond rate.

    Notes
    -----
    The implied expected return :math:`r` solves

    .. math::

        P = \sum_{t=1}^{N} \frac{CF_0 (1 + g)^t}{(1 + r)^t}
            + \frac{CF_{N+1}}{(r - g_s)(1 + r)^N},
        \qquad CF_{N+1} = CF_0 (1 + g)^N (1 + g_s),

    found with :func:`scipy.optimize.brentq` on :math:`r > g_s`, where the
    right-hand side falls monotonically from infinity to zero, so the root
    is unique. The premium moves with stock prices, earnings and interest
    rates; it can be estimated for any market and on any day, but it is
    only as good as the growth forecast and the assumption that the market
    is priced correctly.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Implied equity premiums".

    Examples
    --------
    The S&P 500 on January 1, 2011 (book, ch. 7): index 1257.64, 53.96 of
    dividends and buybacks in 2010, 6.95 % growth for five years, then the
    3.29 % T-bond rate:

    >>> from investval.rates import implied_equity_risk_premium
    >>> res = implied_equity_risk_premium(1257.64, 53.96 / 1257.64, 0.0695, 0.0329)
    >>> round(res.cost_of_equity, 4), round(res.equity_risk_premium, 4)
    (0.0849, 0.052)
    >>> res.projection["cash_flow"].round(2).tolist()
    [57.71, 61.72, 66.01, 70.6, 75.51]
    >>> round(res.terminal_cash_flow, 2)
    77.99
    """
    if isinstance(n_years, bool) or not isinstance(n_years, numbers.Integral):
        raise TypeError(f"n_years must be an integer; got {n_years!r}")
    n = int(n_years)
    if n < 0:
        raise ValueError(f"n_years must be non-negative; got {n}")
    level = _scalar(index_level, "index_level")
    yld = _scalar(cash_yield, "cash_yield")
    g = _scalar(high_growth, "high_growth")
    rf = _scalar(riskfree_rate, "riskfree_rate")
    gs = rf if stable_growth is None else _scalar(stable_growth, "stable_growth")
    mask = combine_masks(
        domain_check(not level > 0.0, "index_level must be positive"),
        domain_check(not yld > 0.0, "cash_yield must be positive"),
        domain_check(not g > -1.0, "high_growth must be greater than -1"),
        domain_check(not np.isfinite(rf), "riskfree_rate must be finite"),
        domain_check(not gs > -1.0, "stable_growth must be greater than -1"),
    )
    years = np.arange(1, n + 1)
    flows = level * yld * (1.0 + g) ** years
    terminal_cash_flow = (flows[-1] if n else level * yld) * (1.0 + gs)
    cash_flows = pd.Series(flows, index=pd.RangeIndex(1, n + 1, name="year"))
    growth_column = {"growth": np.full(n, g)}

    if mask is not None:
        nan = float("nan")
        table = discount_cash_flows(cash_flows, nan, columns=growth_column)
        return ImpliedPremiumResult(
            value=nan,
            pv_cash_flows=nan,
            terminal_value=nan,
            pv_terminal_value=nan,
            projection=table.projection,
            cost_of_equity=nan,
            equity_risk_premium=nan,
            riskfree_rate=rf,
            high_growth=g,
            stable_growth=gs,
            terminal_cash_flow=nan,
        )

    def gap(r: float) -> float:
        pv = np.sum(flows / (1.0 + r) ** years)
        pv += terminal_cash_flow / (r - gs) / (1.0 + r) ** n
        return float(pv) - level

    low = gs + 1e-12 * max(1.0, abs(gs))
    high = gs + 1.0
    for _ in range(64):
        if gap(high) < 0.0:
            break
        high = gs + 2.0 * (high - gs)
    else:  # pragma: no cover - the present value always falls below the level
        raise ConvergenceError("could not bracket the implied rate of return")
    try:
        rate = float(optimize.brentq(gap, low, high, xtol=1e-14, maxiter=500))
    except (RuntimeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ConvergenceError("the implied rate of return did not converge") from exc
    dcf = discount_cash_flows(
        cash_flows,
        rate,
        terminal_value=terminal_cash_flow / (rate - gs),
        columns=growth_column,
    )
    return ImpliedPremiumResult(
        value=dcf.value,
        pv_cash_flows=dcf.pv_cash_flows,
        terminal_value=dcf.terminal_value,
        pv_terminal_value=dcf.pv_terminal_value,
        projection=dcf.projection,
        cost_of_equity=rate,
        equity_risk_premium=rate - rf,
        riskfree_rate=rf,
        high_growth=g,
        stable_growth=gs,
        terminal_cash_flow=float(terminal_cash_flow),
    )


def implied_equity_risk_premium_regression(
    riskfree_rate: FloatLike,
    *,
    intercept: FloatLike = 0.0297,
    slope: FloatLike = 0.2903,
) -> Any:
    r"""Implied equity risk premium predicted from the Treasury bond rate.

    Implied premiums revert to the mean and rise with inflation and
    interest rates. The book regresses the implied premiums of the S&P 500
    on the Treasury bond rate and uses the fitted line to normalise the
    current premium.

    Parameters
    ----------
    riskfree_rate : float, array_like or pandas object
        Treasury bond rate.
    intercept : float, array_like or pandas object, default 0.0297
        Intercept of the regression.
    slope : float, array_like or pandas object, default 0.2903
        Coefficient on the Treasury bond rate.

    Returns
    -------
    float, ndarray or pandas object
        :math:`a + b \times r_f`.

    See Also
    --------
    implied_equity_risk_premium : The premium of a single date.

    Notes
    -----
    The defaults are the book's regression of implied premiums on the
    T-bond rate for 1996-2010 (:math:`R^2` = 15 %, t-statistic 2.89 on the
    slope). The book's footnote applies the equation to the 3.5 % T-bond
    rate of April 30, 2011 with a slope of 0.149 and gets 3.49 %; the
    printed equation gives 3.99 %. The two coefficients cannot both be
    right; pass ``slope=0.149`` to reproduce the footnote. Re-estimate the
    regression on current data before relying on it.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Implied equity premiums" (regression of implied premiums on
       the T-bond rate).

    Examples
    --------
    >>> from investval.rates import implied_equity_risk_premium_regression
    >>> round(implied_equity_risk_premium_regression(0.035), 4)
    0.0399
    >>> round(implied_equity_risk_premium_regression(0.035, slope=0.149), 4)
    0.0349
    """
    rf, a, b = prepare(riskfree_rate, intercept, slope)
    return finalize(a + b * rf)


_VIEWS = {
    "efficient": "current_implied",
    "market_neutral": "current_implied",
    "mean_reverting": "historical",
    "efficient_on_average": "average_implied",
}


def recommended_equity_risk_premium(
    view: str,
    *,
    current_implied: FloatLike | None = None,
    historical: FloatLike | None = None,
    average_implied: FloatLike | None = None,
) -> Any:
    """Choose between historical and implied premiums by the analyst's view.

    The book's decision rule: the premium to use depends on what you
    believe about markets and on the purpose of the valuation.

    Parameters
    ----------
    view : {"efficient", "mean_reverting", "efficient_on_average", "market_neutral"}
        * ``"efficient"`` - the market is right in the aggregate, even if
          it misprices individual stocks: use the current implied premium.
        * ``"mean_reverting"`` - the market often makes mistakes and
          premiums revert to historical norms: use the historical premium.
        * ``"efficient_on_average"`` - markets are right on average but
          wrong at points in time: use the average implied premium over a
          long period (3.95 % for 1960-2010 in the book).
        * ``"market_neutral"`` - the valuation must be neutral with respect
          to the market (equity research, acquisitions): use the current
          implied premium.
    current_implied : float, array_like or pandas object, optional
        Current implied premium; required by ``"efficient"`` and
        ``"market_neutral"``.
    historical : float, array_like or pandas object, optional
        Historical premium; required by ``"mean_reverting"``.
    average_implied : float, array_like or pandas object, optional
        Average implied premium; required by ``"efficient_on_average"``.

    Returns
    -------
    float, ndarray or pandas object
        The premium the view calls for.

    Raises
    ------
    ValueError
        If ``view`` is not one of the options.
    TypeError
        If the premium the view calls for is not given.

    See Also
    --------
    implied_equity_risk_premium : Current implied premium.
    historical_equity_risk_premium : Historical premium.

    Notes
    -----
    The book itself uses the average implied premium in most of its
    valuations. Historical and implied premiums can diverge widely: at the
    end of 2008 the historical premium was 3.88 % and the implied 6.43 %.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, box "Historical and implied equity risk premiums: the effect
       of market views".

    Examples
    --------
    >>> from investval.rates import recommended_equity_risk_premium
    >>> recommended_equity_risk_premium(
    ...     "efficient_on_average", current_implied=0.052, average_implied=0.0395
    ... )
    0.0395
    """
    check_option(view, "view", tuple(_VIEWS))
    name = _VIEWS[view]
    value = {
        "current_implied": current_implied,
        "historical": historical,
        "average_implied": average_implied,
    }[name]
    if value is None:
        raise TypeError(f"view {view!r} uses the {name} premium; pass {name}=...")
    (premium,) = prepare(value)
    return finalize(premium)


# ---------------------------------------------------------------------------
# Country risk
# ---------------------------------------------------------------------------


def total_equity_risk_premium(
    equity_risk_premium: FloatLike, country_risk_premium: FloatLike
) -> Any:
    r"""Equity risk premium of a market: mature-market premium plus country premium.

    Parameters
    ----------
    equity_risk_premium : float, array_like or pandas object
        Base premium of a mature equity market (the book uses the 4.31 %
        historical premium of the United States).
    country_risk_premium : float, array_like or pandas object
        Additional premium for the country's risk.

    Returns
    -------
    float, ndarray or pandas object
        :math:`ERP_{country} = ERP_{mature} + CRP`.

    See Also
    --------
    country_risk_premium_combined : Country premium from the default spread.
    country_risk_premium_relative_volatility : Country premium from
        relative equity volatility.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Modified historical risk premium".

    Examples
    --------
    >>> from investval.rates import total_equity_risk_premium
    >>> round(total_equity_risk_premium(0.0431, 0.0482), 4)
    0.0913
    """
    erp, crp = prepare(equity_risk_premium, country_risk_premium)
    return finalize(erp + crp)


def relative_volatility(
    volatility: FloatLike, mature_market_volatility: FloatLike
) -> Any:
    r"""Standard deviation of an equity market relative to a mature market.

    Parameters
    ----------
    volatility : float, array_like or pandas object
        Annualised standard deviation of the country's equity returns,
        measured in the same currency as the mature market's.
    mature_market_volatility : float, array_like or pandas object
        Annualised standard deviation of the mature market (US equities).

    Returns
    -------
    float, ndarray or pandas object
        :math:`\sigma_{country} / \sigma_{mature}`.

    See Also
    --------
    country_risk_premium_relative_volatility : The premium it implies.

    Notes
    -----
    The Russian edition prints the ratio upside down
    (:math:`\sigma_{US} / \sigma_{country}`); its worked example
    (:math:`35\% / 20\%` for Indonesia) and the English original divide the
    country's standard deviation by that of the United States.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Measuring country risk premiums: relative standard
       deviation".

    Examples
    --------
    >>> from investval.rates import relative_volatility
    >>> relative_volatility(0.35, 0.20)
    1.75
    """
    sigma, mature = prepare(volatility, mature_market_volatility)
    mask = combine_masks(
        domain_check(sigma < 0.0, "volatility must be non-negative"),
        domain_check(mature <= 0.0, "mature_market_volatility must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = sigma / mature
    return finalize(apply_mask(result, mask))


def country_risk_premium_relative_volatility(
    equity_risk_premium: FloatLike,
    country_volatility: FloatLike,
    mature_market_volatility: FloatLike,
) -> Any:
    r"""Country risk premium from the relative volatility of equity markets.

    Scaling the mature-market premium by the relative standard deviation of
    the country's equity market gives the total premium of that market; the
    country risk premium is the excess over the mature-market premium.

    Parameters
    ----------
    equity_risk_premium : float, array_like or pandas object
        Mature-market equity risk premium.
    country_volatility : float, array_like or pandas object
        Annualised standard deviation of the country's equity returns, in
        the currency of the mature market.
    mature_market_volatility : float, array_like or pandas object
        Annualised standard deviation of the mature equity market.

    Returns
    -------
    float, ndarray or pandas object
        :math:`ERP_{mature} \left(\dfrac{\sigma_{country}}{\sigma_{mature}} -
        1\right)`.

    See Also
    --------
    relative_volatility : The ratio of standard deviations.
    total_equity_risk_premium : Add the result back to the mature premium.
    country_risk_premium_combined : The book's preferred approach.

    Notes
    -----
    Illiquid emerging markets can have low standard deviations, which makes
    this approach understate (even turn negative) their premiums. Measure
    both standard deviations in the same currency.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Measuring country risk premiums: relative standard
       deviation".

    Examples
    --------
    Indonesia (book, ch. 7): a 35 % standard deviation against 20 % for US
    equities and a 4.31 % mature-market premium; the total premium is
    7.54 %, the country premium 3.23 %:

    >>> from investval.rates import country_risk_premium_relative_volatility
    >>> round(country_risk_premium_relative_volatility(0.0431, 0.35, 0.20), 4)
    0.0323
    """
    erp, sigma, mature = prepare(
        equity_risk_premium, country_volatility, mature_market_volatility
    )
    mask = combine_masks(
        domain_check(sigma < 0.0, "country_volatility must be non-negative"),
        domain_check(mature <= 0.0, "mature_market_volatility must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = erp * (sigma / mature - 1.0)
    return finalize(apply_mask(result, mask))


def country_risk_premium_combined(
    default_spread: FloatLike, equity_volatility: FloatLike, bond_volatility: FloatLike
) -> Any:
    r"""Country risk premium from the default spread and relative volatility.

    The sovereign default spread measures the premium for the default risk
    of the country's bonds; equities are riskier than bonds, so the book
    scales the spread by the volatility of the country's equity market
    relative to that of its government bond.

    Parameters
    ----------
    default_spread : float, array_like or pandas object
        Sovereign default spread (from the rating, table 7.5, or from CDS).
    equity_volatility : float, array_like or pandas object
        Annualised standard deviation of the country's equity index.
    bond_volatility : float, array_like or pandas object
        Annualised standard deviation of the government bond used for the
        spread (a dollar- or euro-denominated bond).

    Returns
    -------
    float, ndarray or pandas object
        :math:`CRP = \text{default spread} \times
        \sigma_{equity} / \sigma_{bond}`.

    See Also
    --------
    country_risk_premium_relative_volatility : Alternative measure.
    country_risk_cost_of_equity : Use the premium in a cost of equity.

    Notes
    -----
    The book regards this premium as the most realistic for the near term,
    and expects it to shrink over longer horizons towards the default
    spread, as the gap between equity and bond volatility narrows and
    countries mature.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Measuring country risk premiums: default spreads + relative
       standard deviations".

    Examples
    --------
    Brazil, January 2011 (book, ch. 7): Baa3 spread 2.00 %, standard
    deviation of the Bovespa 17.65 %, of the dollar bond 7.32 %:

    >>> from investval.rates import country_risk_premium_combined
    >>> round(country_risk_premium_combined(0.02, 0.1765, 0.0732), 4)
    0.0482
    """
    s, sigma_e, sigma_b = prepare(default_spread, equity_volatility, bond_volatility)
    mask = combine_masks(
        domain_check(sigma_e < 0.0, "equity_volatility must be non-negative"),
        domain_check(sigma_b <= 0.0, "bond_volatility must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = s * sigma_e / sigma_b
    return finalize(apply_mask(result, mask))


def country_risk_lambda(
    local_revenue_share: FloatLike, average_local_revenue_share: FloatLike
) -> Any:
    r"""Exposure of a company to country risk relative to the average firm.

    A company that earns most of its revenues abroad, in hard currencies,
    is less exposed to the risk of its home country than a company selling
    in the local market. The book measures the exposure, lambda, as the
    company's share of revenues from the local market relative to that of
    the average company of the country.

    Parameters
    ----------
    local_revenue_share : float, array_like or pandas object
        Fraction of the company's revenues earned in the local market.
    average_local_revenue_share : float, array_like or pandas object
        The same fraction for the average company of the country.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\lambda = \dfrac{\%\ \text{local revenues}_{firm}}
        {\%\ \text{local revenues}_{average\ firm}}`.

    See Also
    --------
    country_risk_cost_of_equity : Use lambda in the cost of equity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Estimating asset exposure to country risk premiums".

    Examples
    --------
    Petrobras (book, ch. 7, footnote): 20 % of revenues in Brazil against
    80 % for the average Brazilian company:

    >>> from investval.rates import country_risk_lambda
    >>> country_risk_lambda(0.20, 0.80)
    0.25
    """
    local, average = prepare(local_revenue_share, average_local_revenue_share)
    mask = combine_masks(
        domain_check(
            (local < 0.0) | (local > 1.0) | (average < 0.0) | (average > 1.0),
            "revenue shares must be between 0 and 1",
        ),
        domain_check(average <= 0.0, "average_local_revenue_share must be positive"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = local / average
    return finalize(apply_mask(result, mask))


def aggregate_country_risk_premium(
    country_lambdas: Any, country_risk_premiums: Any
) -> Any:
    r"""Lambda-weighted sum of the premiums of the countries a firm operates in.

    For a company exposed to several countries (the book mentions Coca-Cola
    and Nestlé), estimate a country risk premium and a lambda for each
    country and add up the products; pass the result as
    ``country_risk_premium`` of :func:`country_risk_cost_of_equity`.

    Parameters
    ----------
    country_lambdas : array_like, pandas.Series or pandas.DataFrame
        Exposure of the firm to each country, countries along the last
        axis. A DataFrame holds one firm per row and one country per
        column.
    country_risk_premiums : array_like or pandas.Series
        Country risk premium of each country. Pandas objects align on the
        country labels; a country missing on either side gives ``NaN``.

    Returns
    -------
    float, ndarray or pandas.Series
        :math:`\sum_j \lambda_j \, CRP_j`: a float for one firm, a Series
        indexed by firm for a DataFrame, an array for 2-D arrays.

    See Also
    --------
    country_risk_lambda : Lambda from revenue shares.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Estimating asset exposure to country risk premiums".

    Examples
    --------
    >>> import pandas as pd
    >>> from investval.rates import aggregate_country_risk_premium
    >>> lambdas = pd.Series({"Brazil": 0.5, "India": 0.2})
    >>> premiums = pd.Series({"Brazil": 0.0482, "India": 0.036})
    >>> round(aggregate_country_risk_premium(lambdas, premiums), 4)
    0.0313
    """
    lam, crp = prepare(country_lambdas, country_risk_premiums)
    product = lam * crp
    if isinstance(product, pd.DataFrame):
        return product.sum(axis=1, skipna=False).rename("country_risk_premium")
    if isinstance(product, pd.Series):
        return float(product.sum(skipna=False))
    values = np.asarray(product, dtype=np.float64)
    if values.ndim == 0:
        return float(values)
    return finalize(values.sum(axis=-1))


def country_risk_cost_of_equity(
    riskfree_rate: FloatLike,
    beta: FloatLike,
    equity_risk_premium: FloatLike,
    country_risk_premium: FloatLike,
    *,
    country_lambda: FloatLike | None = None,
    beta_scaled: bool = False,
) -> Any:
    r"""Cost of equity of a company exposed to country risk.

    The book gives three ways to bring a country risk premium into the
    cost of equity, which differ in how exposed each company is assumed to
    be:

    1. every company in the country is equally exposed (the default):
       :math:`k_e = r_f + \beta \, ERP + CRP`;
    2. exposure is proportional to beta (``beta_scaled=True``):
       :math:`k_e = r_f + \beta \, (ERP + CRP)`;
    3. exposure is measured separately by lambda (``country_lambda``), the
       book's preferred approach, which turns the CAPM into a two-factor
       model: :math:`k_e = r_f + \beta \, ERP + \lambda \, CRP`.

    Parameters
    ----------
    riskfree_rate : float, array_like or pandas object
        Risk-free rate of the currency of the valuation (the US T-bond rate
        for a dollar valuation).
    beta : float, array_like or pandas object
        Beta of the company's equity.
    equity_risk_premium : float, array_like or pandas object
        Mature-market equity risk premium.
    country_risk_premium : float, array_like or pandas object
        Country risk premium (for example from
        :func:`country_risk_premium_combined`, or the sovereign default
        spread itself).
    country_lambda : float, array_like or pandas object, optional
        Exposure to country risk relative to the average company of the
        country (see :func:`country_risk_lambda`). ``None`` means 1, the
        average company, which is approach 1.
    beta_scaled : bool, default False
        Scale the country risk premium by beta (approach 2). Cannot be
        combined with ``country_lambda``.

    Returns
    -------
    float, ndarray or pandas object
        Cost of equity in the currency of ``riskfree_rate``.

    Raises
    ------
    ValueError
        If both ``country_lambda`` and ``beta_scaled=True`` are given.

    See Also
    --------
    investval.cost_of_capital.capm_cost_of_equity : The CAPM without
        country risk.
    convert_rate_currency : Convert the result to the local currency.
    aggregate_country_risk_premium : Firms exposed to several countries.

    Notes
    -----
    Do not count country risk twice: a risk-free rate taken from the
    country's dollar bonds already contains the default spread.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Estimating asset exposure to country risk premiums".

    Examples
    --------
    Petrobras (book, ch. 7): beta 0.80, T-bond rate 3.5 %, mature-market
    premium 4.31 %, Brazilian country risk premium 4.82 %:

    >>> from investval.rates import country_risk_cost_of_equity
    >>> round(country_risk_cost_of_equity(0.035, 0.80, 0.0431, 0.0482), 4)
    0.1177
    >>> round(
    ...     country_risk_cost_of_equity(0.035, 0.80, 0.0431, 0.0482, beta_scaled=True),
    ...     4,
    ... )
    0.108
    >>> round(
    ...     country_risk_cost_of_equity(
    ...         0.035, 0.80, 0.0431, 0.0482, country_lambda=0.50
    ...     ),
    ...     4,
    ... )
    0.0936
    """
    if beta_scaled and country_lambda is not None:
        raise ValueError("pass either country_lambda or beta_scaled=True, not both")
    rf, b, erp, crp = prepare(
        riskfree_rate, beta, equity_risk_premium, country_risk_premium
    )
    mask = None
    if beta_scaled:
        exposure = b
    elif country_lambda is None:
        exposure = 1.0
    else:
        (exposure,) = prepare(country_lambda)
        mask = domain_check(exposure < 0.0, "country_lambda must be non-negative")
    result = capm_cost_of_equity(rf, b, erp) + exposure * crp
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Default spreads on bonds
# ---------------------------------------------------------------------------


def average_default_spread(
    bond_yields: Any, riskfree_rate: FloatLike, *, weights: Any = None
) -> Any:
    r"""Default spread of a rating class from a sample of bond yields.

    The book estimates the spread of a rating class from a sample of liquid
    bonds of that class: the (simple or trading-volume weighted) average
    yield to maturity minus the yield of a Treasury security of the same
    maturity. The same procedure averages the dollar bond spreads of
    countries with the same sovereign rating.

    Parameters
    ----------
    bond_yields : array_like or pandas.Series of shape (n,)
        Yields to maturity of the bonds in the sample (one bond is
        allowed).
    riskfree_rate : float, array_like or pandas object
        Treasury yield of matching maturity.
    weights : array_like of shape (n,), optional
        Weights of the bonds, for example trading volume, so that more
        liquid bonds count more. Equal weights by default.

    Returns
    -------
    float, ndarray or pandas object
        :math:`\bar y - r_f`, with :math:`\bar y` the (weighted) average
        yield.

    Raises
    ------
    ValueError
        If the sample is empty or ``weights`` has the wrong length.

    See Also
    --------
    investval.datasets.load_bond_default_spreads : Spreads by rating,
        January 2011.
    investval.tvm.bond_yield : Yield to maturity from a bond price.

    Notes
    -----
    Prefer the yield to maturity to the current yield (coupon over price),
    and leave out bonds with special features (convertibility, call
    options) whose prices do not reflect default risk alone.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Estimating default spreads".

    Examples
    --------
    Peru (book, ch. 7): a dollar bond yielding 5.2 % against the 3.5 %
    T-bond rate:

    >>> from investval.rates import average_default_spread
    >>> round(average_default_spread([0.052], 0.035), 4)
    0.017
    """
    yields, _ = as_1d(bond_yields, "bond_yields")
    if yields.size == 0:
        raise ValueError("bond_yields must contain at least one yield")
    if weights is None:
        average = float(np.mean(yields))
    else:
        w, _ = as_1d(weights, "weights")
        if w.size != yields.size:
            raise ValueError("weights and bond_yields must have the same length")
        mask = domain_check(
            bool(np.any(w < 0.0) or not np.sum(w) > 0.0),
            "weights must be non-negative with a positive sum",
        )
        average = float(np.sum(w * yields) / np.sum(w)) if mask is None else np.nan
    (rf,) = prepare(riskfree_rate)
    return finalize(average - rf)


def current_yield(coupon: FloatLike, price: FloatLike) -> Any:
    r"""Current yield of a bond: annual coupon over market price.

    Parameters
    ----------
    coupon : float, array_like or pandas object
        Annual coupon payment, in the same units as ``price``.
    price : float, array_like or pandas object
        Market price of the bond.

    Returns
    -------
    float, ndarray or pandas object
        :math:`C / P`.

    See Also
    --------
    investval.tvm.bond_yield : Yield to maturity, the better measure.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 7, "Estimating default spreads".

    Examples
    --------
    >>> from investval.rates import current_yield
    >>> current_yield(50.0, 1000.0)
    0.05
    """
    c, p = prepare(coupon, price)
    mask = domain_check(p <= 0.0, "price must be positive")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = c / p
    return finalize(apply_mask(result, mask))
