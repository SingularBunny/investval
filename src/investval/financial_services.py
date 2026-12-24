r"""Valuing financial service firms (book chapter 21).

Banks, insurance companies, investment banks and investment firms differ
from other firms in three ways that matter for valuation. Debt is raw
material rather than a source of capital, so the value of the firm and its
cost of capital cannot be estimated; regulators set the equity capital the
firm must hold and restrict what it may invest in; and reinvestment does not
show up as capital expenditure or working capital, so free cash flows
cannot be measured the usual way. The book's answer is to value the
**equity** directly and to redefine reinvestment [1]_.

* **Dividend discount models.** Dividends are observable and, over time, a
  financial firm pays out what it can afford after meeting its capital
  requirements, so the dividend discount models of :mod:`investval.dcf`
  apply, with the payout tied to growth and the return on equity:
  :math:`\text{payout} = 1 - g / ROE`
  (:func:`investval.dcf.stable_payout_ratio`, the ``stable_roe`` option of
  :func:`investval.dcf.ddm_two_stage` and
  :func:`investval.dcf.ddm_three_stage`); :func:`roe_from_payout_ratio`
  checks the ROE a payout and a growth rate assume.
* **FCFE with reinvestment in regulatory capital.** A bank must add equity
  as its assets grow to keep its capital ratio, and that equity is its
  reinvestment: :math:`FCFE = NI - \Delta \text{regulatory capital}`
  (:func:`fcfe_regulatory_capital`; :func:`lending_capacity` shows how
  retained earnings support new loans).
* **Excess return model.** Equity is worth the book equity invested plus
  the present value of the excess returns it earns,
  :math:`(ROE - k_e) \times BV`
  (:func:`excess_equity_return`, :func:`excess_return_stable`,
  :func:`excess_return_two_stage`, :func:`excess_return_n_stage`).
* **Asset-based valuation.** Value the loans (or policies) at the market
  rate of their risk and subtract deposits, debt and other claims
  (:func:`loan_portfolio_value`).
* **Relative valuation.** Equity multiples only: PE and price to book,
  controlled for risk, payout, growth and ROE with the book's sector
  regressions (:func:`insurer_pe_regression`, :func:`bank_pbv_regression`,
  data in :func:`load_us_insurers` and :func:`load_european_banks`); a firm
  in several businesses is best valued business by business
  (:func:`sum_of_the_parts`).
* **Loan loss provisions** that differ from actual losses distort earnings;
  :func:`provision_adjusted_net_income` restates them.

Training expenses can be capitalised with
:func:`investval.accounting.capitalize_expenses`, and the bottom-up beta of
a financial firm is an average of *levered* betas of comparable firms
(:func:`investval.cost_of_capital.bottom_up_beta` with a debt-to-equity
ratio of zero), because their debt cannot be measured.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 21,
   "Valuing financial service firms".
"""

from __future__ import annotations

import numbers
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
    is_pandas,
    prepare,
)
from .dcf import DCFResult, discount_cash_flows
from .growth import transition_path
from .tvm import annuity_present_value, present_value

__all__ = [
    "ExcessReturnResult",
    "RegulatoryCapitalFCFEResult",
    "SumOfPartsResult",
    "bank_pbv_regression",
    "excess_equity_return",
    "excess_return_n_stage",
    "excess_return_stable",
    "excess_return_two_stage",
    "fcfe_regulatory_capital",
    "insurer_pe_regression",
    "lending_capacity",
    "load_european_banks",
    "load_us_insurers",
    "loan_portfolio_value",
    "provision_adjusted_net_income",
    "roe_from_payout_ratio",
    "sum_of_the_parts",
]

_BOOK = "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012), ch. 21"

# fmt: off
# Illustration 21.5 (pp. 824-825 of the Russian edition): US insurance
# companies with a market capitalisation above $1 billion, May 2011.
# Columns: company, ticker, PE, payout ratio (%), ROE (%), analysts'
# expected EPS growth for the next five years (%), beta.
_US_INSURERS = (
    ("CNO Financial Group, Inc.", "NYSE: CNO", 6.31, 0.00, 7.04, 13.00, 2.91),
    ("Hartford Financial Services Group Inc.", "NYSE: HIG", 6.31, 4.49, 9.48, 7.95, 2.78),
    ("Reinsurance Group of America Inc.", "NYSE: RGA", 7.53, 5.74, 12.16, 12.20, 1.33),
    ("Travelers Companies, Inc.", "NYSE: TRV", 7.56, 0.00, 13.41, 8.60, 0.65),
    ("Protective Life Corp.", "NYSE: PL", 8.01, 18.60, 7.75, 10.30, 2.28),
    ("American Financial Group Inc.", "NYSE: AFG", 8.03, 14.04, 10.20, 9.00, 1.00),
    ("Delphi Financial Group, Inc.", "NYSE: DFG", 8.44, 12.79, 11.72, 10.30, 1.68),
    ("Chubb Corporation", "NYSE: CB", 8.56, 21.00, 14.29, 9.33, 0.80),
    ("American International Group, Inc.", "NYSE: AIG", 8.73, 0.00, 17.26, 12.00, 2.48),
    ("Lincoln National Corp.", "NYSE: LNC", 8.74, 0.00, 8.09, 12.00, 2.48),
    ("ProAssurance Corporation", "NYSE: PRA", 8.82, 0.00, 13.00, 10.30, 0.83),
    ("AmTrust Financial Services, Inc.", "NasdaqGS: AFSI", 8.90, 11.95, 20.78, 13.00, 0.98),
    ("Fidelity National Financial, Inc.", "NYSE: FNF", 8.91, 37.57, 11.56, 11.50, 0.81),
    ("Unum Group", "NYSE: UNM", 9.11, 13.27, 9.86, 12.30, 1.50),
    ("Unitrin Inc.", "NYSE: UTR", 9.48, 29.19, 9.01, 7.00, 1.72),
    ("RLI Corp.", "NYSE: RLI", 9.71, 23.36, 16.39, 11.00, 0.76),
    ("Prudential Financial, Inc.", "NYSE: PRU", 9.92, 18.74, 9.58, 12.90, 2.22),
    ("Torchmark Corp.", "NYSE: TMK", 10.01, 10.00, 12.47, 10.10, 1.62),
    ("W. R. Berkley Corporation", "NYSE: WRB", 10.39, 9.06, 12.08, 11.00, 0.58),
    ("AFLAC Inc.", "NYSE: AFL", 10.68, 25.63, 19.02, 11.90, 1.87),
    ("StanCorp Financial Group Inc.", "NYSE: SFG", 11.19, 22.89, 9.05, 11.00, 1.42),
    ("HCC Insurance Holdings Inc.", "NYSE: HCC", 11.62, 20.11, 9.73, 10.00, 0.76),
    ("CNA Financial Corporation", "NYSE: CNA", 12.10, 4.04, 6.10, 7.50, 1.69),
    ("Allstate Corporation", "NYSE: ALL", 12.29, 32.40, 6.98, 9.00, 0.98),
    ("Progressive Corp.", "NYSE: PGR", 12.42, 22.53, 18.77, 8.20, 0.79),
    ("Hanover Insurance Group Inc.", "NYSE: THG", 13.15, 33.31, 5.78, 9.00, 0.76),
    ("Cincinnati Financial Corp.", "NasdaqGS: CINF", 13.22, 68.19, 7.37, 7.50, 0.97),
    ("Assurant Inc.", "NYSE: AIZ", 13.57, 25.86, 5.52, 9.00, 1.07),
    ("Principal Financial Group Inc.", "NYSE: PFG", 14.12, 25.00, 7.25, 11.40, 2.44),
    ("Transatlantic Holdings Inc.", "NYSE: TRH", 14.76, 26.71, 4.58, 8.00, 0.78),
    ("Mercury General Corporation", "NYSE: MCY", 15.17, 87.40, 8.31, 7.30, 0.67),
    ("MetLife, Inc.", "NYSE: MET", 15.62, 26.48, 6.09, 12.70, 1.80),
    ("Markel Corp.", "NYSE: MKL", 17.26, 0.00, 7.33, 10.50, 0.74),
    ("Marsh & McLennan Companies, Inc.", "NYSE: MMC", 18.08, 49.36, 14.64, 9.25, 0.85),
    ("Arthur J. Gallagher & Co.", "NYSE: AJG", 19.75, 84.57, 14.47, 9.00, 0.70),
    ("Aon Corporation", "NYSE: AON", 21.94, 23.90, 9.38, 7.50, 0.61),
    ("Brown & Brown Inc.", "NYSE: BRO", 22.74, 27.39, 10.88, 11.60, 0.60),
    ("Erie Indemnity Co.", "NasdaqGS: ERIE", 24.74, 62.26, 17.43, 7.00, 0.58),
    ("Genworth Financial Inc.", "NYSE: GNW", 118.27, 0.00, 0.33, 17.00, 3.31),
)

# Illustration 21.7 (pp. 828-830 of the Russian edition): European banks,
# May 2011. Columns: company, ticker, price to book, ROE in 2010 (%),
# analysts' expected growth for the next five years (%), beta.
_EUROPEAN_BANKS = (
    ("Alpha Bank SA", "ATSE: ALPHA", 0.42, 2.64, -46.30, 1.30),
    ("Banca Carige SpA", "BIT: CRG", 0.95, 5.21, 12.60, 0.88),
    ("Banca Monte dei Paschi di Siena SpA", "BIT: BMPS", 0.37, 6.06, 33.10, 1.12),
    ("Banca Popolare dell'Emilia Romagna s.c.r.l.", "BIT: BPE", 0.66, 9.02, 25.30, 1.04),
    ("Banca Popolare di Milano Scrl", "BIT: PMI", 0.22, 2.70, 44.10, 1.42),
    ("Banco Bilbao Vizcaya Argentaria, S.A.", "CATS: BBVA", 1.09, 13.30, 4.21, 1.52),
    ("Banco BPI SA", "ENXTLS: BPI", 0.80, 13.53, 4.13, 0.91),
    ("Banco Comercial Português, S.A.", "ENXTLS: BCP", 0.58, 5.20, 17.00, 1.00),
    ("Banco de Sabadell, S.A.", "CATS: SAB", 0.77, 6.66, -4.43, 0.90),
    ("Banco de Valencia SA", "CATS: BVA", 1.03, 4.74, -2.50, 1.28),
    ("Banco Espirito Santo SA", "ENXTLS: BES", 0.54, 7.55, -1.40, 1.15),
    ("Banco Pastor", "CATS: PAS", 0.61, 4.08, 14.10, 0.60),
    ("Banco Popolare Societa Cooperativa SCRL", "BIT: BP", 0.30, 2.67, 7.60, 1.31),
    ("Banco Popular Espanol SA", "CATS: POP", 0.73, 7.37, 0.49, 1.26),
    ("Banco Santander, S.A.", "CATS: SAN", 0.99, 11.38, 15.20, 1.39),
    ("Banesto Banco Espanol de Credito SA", "CATS: BTO", 0.80, 8.13, 1.40, 1.07),
    ("Bank of Cyprus Public Company Ltd.", "CSE: BOCY", 0.75, 11.55, -3.03, 0.81),
    ("Bankinter, S.A.", "CATS: BKT", 0.93, 5.47, 4.78, 1.06),
    ("Banque Cantonale Vaudoise SA", "SWX: BCVN", 1.45, 9.62, 0.80, 0.63),
    ("Barclays PLC", "LSE: BARC", 0.68, 7.01, 14.00, 1.45),
    ("BNP Paribas", "ENXTPA: BNP", 0.93, 11.59, 9.87, 1.45),
    ("Comdirect bank AG", "XTRA: COM", 2.36, 12.79, 9.77, 0.70),
    ("Commerzbank AG", "DB: CBK", 0.33, 6.48, -4.43, 1.28),
    ("Crédit Agricole Nord de France", "ENXTPA: CNF", 0.46, 6.87, 13.00, 0.56),
    ("Crédit Agricole SA", "ENXTPA: ACA", 0.60, 4.15, 40.10, 1.65),
    ("Credito Emiliano SpA", "BIT: CE", 0.93, 5.19, 19.90, 1.01),
    ("Credito Valtellinese Soc Coop", "BIT: CVAL", 0.38, 3.76, 10.20, 0.72),
    ("Danske Bank A/S", "CPSE: DANSKE", 1.04, 3.64, 50.60, 1.22),
    ("Deutsche Postbank AG", "XTRA: DPB", 0.95, 2.77, 79.10, 0.83),
    ("Dexia SA", "ENXTBR: DEXB", 0.57, 8.08, 11.70, 1.58),
    ("DnB NOR ASA", "OB: DNBNOR", 1.28, 13.76, 9.80, 1.10),
    ("EFG Eurobank Ergasias S.A.", "ATSE: EUROB", 0.45, 3.31, 54.60, 1.68),
    ("Erste Group Bank AG", "WBAG: EBS", 0.99, 7.95, 26.10, 1.77),
    ("HSBC Holdings plc", "LSE: HSBA", 1.24, 9.94, 27.80, 0.80),
    ("Intesa Sanpaolo SpA", "BIT: ISP", 0.46, 5.29, 14.00, 1.57),
    ("Jyske Bank A/S", "CPSE: JYSK", 1.26, 6.14, 38.40, 0.93),
    ("KBC Group NV", "ENXTBR: KBC", 0.59, 13.05, 17.20, 1.99),
    ("Liechtensteinische Landesbank AG", "SWX: LLB", 1.43, 6.14, 23.60, 0.30),
    ("Marfin Popular Bank Public Co Ltd.", "CSE: CPB", 0.34, 3.48, 9.80, 0.87),
    ("National Bank of Greece SA", "ATSE: ETE", 0.56, 6.43, 18.40, 1.47),
    ("Nordea Bank AB", "OM: NDA SEK", 1.44, 11.91, 14.90, 0.87),
    ("Raiffeisen Bank International AG", "WBAG: RBI", 0.85, 11.65, 18.70, 1.52),
    ("Skandinaviska Enskilda Banken AB", "OM: SEB A", 1.33, 9.30, 14.50, 1.42),
    ("Société Générale Group", "ENXTPA: GLE", 0.68, 8.59, 60.20, 1.61),
    ("SpareBank 1 SR-Bank", "OB: ROGG", 0.78, 14.36, 6.50, 0.58),
    ("St. Galler Kantonalbank AG", "SWX: SGKN", 1.54, 8.00, 6.40, 0.32),
    ("Standard Chartered PLC", "LSE: STAN", 1.66, 11.34, 11.80, 1.04),
    ("Svenska Handelsbanken AB", "OM: SHB A", 1.59, 13.38, 8.47, 0.86),
    ("Swedbank AB", "OM: SWED A", 1.52, 12.07, 26.50, 1.23),
    ("Sydbank A/S", "CPSE: SYDB", 1.08, 4.12, 54.40, 1.03),
    ("UniCredit S.p.A.", "BIT: UCG", 0.48, 2.66, 36.20, 1.55),
    ("Unione di Banche Italiane Scpa", "BIT: UBI", 0.34, 1.91, 44.20, 1.08),
    ("Valiant Holding AG", "SWX: VATN", 1.18, 7.55, 7.40, 0.11),
    ("Van Lanschot NV", "ENXTAM: LANS", 0.90, 3.87, 14.20, 0.14),
)
# fmt: on


# ---------------------------------------------------------------------------
# Result classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class ExcessReturnResult(DCFResult):
    r"""Outcome of an excess return model of equity.

    Attributes
    ----------
    value : float
        Value of equity: ``base_book_equity`` plus the present value of the
        excess returns of the forecast years plus the present value of the
        terminal value.
    pv_cash_flows : float
        Present value of the excess equity returns of the forecast years.
    terminal_value : float
        Value at the end of the forecast of the excess returns of all later
        years, :math:`(ROE_{st} - k_{e,st}) BV_n / (k_{e,st} - g_n)`; zero
        when the stable return on equity equals the cost of equity.
    pv_terminal_value : float
        ``terminal_value`` discounted with the cumulative cost of equity of
        the forecast years.
    projection : pandas.DataFrame
        One row per forecast year: ``beginning_book_equity``, ``roe``,
        ``net_income`` (ROE times beginning book equity), ``equity_charge``
        (cost of equity times beginning book equity), ``excess_return``,
        ``payout_ratio``, ``dividends``, ``retained_earnings``, then
        ``cash_flow`` (the excess return), ``discount_rate`` (the cost of
        equity), ``discount_factor`` and ``present_value``.
    base_book_equity : float
        Book value of equity today, :math:`BV_0`.
    ending_book_equity : float
        Book value of equity at the end of the forecast, :math:`BV_n`.
    stable_growth : float
        Growth rate of book equity and excess returns after the forecast.
    stable_roe : float
        Return on equity after the forecast.
    stable_cost_of_equity : float
        Cost of equity after the forecast.
    terminal_excess_return : float
        Excess return of the first stable year,
        :math:`(ROE_{st} - k_{e,st}) BV_n`.
    """

    base_book_equity: float
    ending_book_equity: float
    stable_growth: float
    stable_roe: float
    stable_cost_of_equity: float
    terminal_excess_return: float


@dataclass(frozen=True, repr=False)
class RegulatoryCapitalFCFEResult(DCFResult):
    r"""Outcome of an FCFE model with reinvestment in regulatory capital.

    Attributes
    ----------
    value : float
        Value of equity: present value of the FCFE (the potential
        dividends) of the forecast years plus the present value of the
        terminal value.
    pv_cash_flows : float
        Present value of the FCFE of the forecast years.
    terminal_value : float
        Value of equity at the end of the forecast,
        :math:`FCFE_{n+1} / (k_{e,st} - g_n)`.
    pv_terminal_value : float
        ``terminal_value`` discounted with the cumulative cost of equity of
        the forecast years.
    projection : pandas.DataFrame
        One row per forecast year: ``assets``, ``capital_ratio``,
        ``regulatory_capital`` (assets times the capital ratio),
        ``change_in_regulatory_capital`` (the reinvestment), ``roe``,
        ``net_income``, ``fcfe``, then ``cash_flow`` (the FCFE),
        ``discount_rate`` (the cost of equity), ``discount_factor`` and
        ``present_value``.
    base_regulatory_capital : float
        Regulatory capital today: assets times today's capital ratio.
    stable_growth : float
        Growth rate of assets, regulatory capital and earnings after the
        forecast.
    stable_roe : float
        Return on equity after the forecast.
    stable_cost_of_equity : float
        Cost of equity after the forecast.
    terminal_net_income : float
        Net income of the first stable year, :math:`NI_{n+1}`.
    terminal_fcfe : float
        FCFE of the first stable year,
        :math:`NI_{n+1} - g_n \times \text{regulatory capital}_n`.
    """

    base_regulatory_capital: float
    stable_growth: float
    stable_roe: float
    stable_cost_of_equity: float
    terminal_net_income: float
    terminal_fcfe: float


@dataclass(frozen=True, repr=False)
class SumOfPartsResult(Result):
    """Value of a firm as the sum of the values of its businesses.

    Attributes
    ----------
    value : float
        Sum of the values of the businesses.
    segment_values : float, ndarray or pandas.Series
        Value of each business, ``metric * multiple``; a Series keeps the
        labels of the businesses.
    total_metric : float
        Sum of the metric over the businesses (for example total net
        income).
    implied_multiple : float
        ``value / total_metric``: the multiple of the whole firm implied by
        the multiples of its parts.
    """

    value: float
    segment_values: Any
    total_metric: float
    implied_multiple: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _scalar(value: Any, name: str) -> float:
    """Convert a scalar input of a model; arrays are a structural error."""
    if isinstance(value, (pd.Series, pd.DataFrame)) or np.ndim(value) != 0:
        raise TypeError(f"{name} must be a scalar in a multi-year model")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number; got {value!r}") from exc


def _count(value: Any, name: str) -> int:
    """Validate a number of years (zero allowed)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative; got {value!r}")
    return int(value)


def _is_scalar_input(value: Any) -> bool:
    return np.ndim(value) == 0 and not isinstance(value, pd.Series)


def _per_year(value: Any, n: int, name: str) -> np.ndarray:
    """Broadcast a scalar or check a per-year sequence of length ``n``."""
    if _is_scalar_input(value):
        return np.full(n, _scalar(value, name))
    values, _ = as_1d(value, name)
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


def _check_rates(rates: np.ndarray, name: str) -> np.ndarray:
    """Report per-year discount rates not above -1; ``nan`` in their place."""
    bad = rates <= -1.0
    if domain_check(bool(np.any(bad)), f"{name} must be greater than -1") is None:
        return rates
    return np.where(bad, np.nan, rates)


def _phase_in(start: float, end: float, n: int) -> np.ndarray:
    """Equal steps from ``start`` to ``end``, reached in year ``n``."""
    if n == 0:
        return np.empty(0)
    return np.asarray(transition_path(start, end, n), dtype=np.float64)


def _stable_cost(cost_of_equity: Any, rates: np.ndarray, stable: Any) -> float:
    """Stable cost of equity: given, else that of the last forecast year."""
    if stable is not None:
        return _scalar(stable, "stable_cost_of_equity")
    if rates.size:
        return float(rates[-1])
    if _is_scalar_input(cost_of_equity):
        return _scalar(cost_of_equity, "cost_of_equity")
    raise ValueError("stable_cost_of_equity is required without forecast years")


def _discount_with_terminal(
    flows: np.ndarray,
    rates: np.ndarray,
    index: pd.Index | None,
    terminal_flow: float,
    stable_cost_of_equity: float,
    stable_growth: float,
    columns: dict[str, np.ndarray],
) -> DCFResult:
    """Discount the forecast and a growing perpetuity after it."""
    mask = domain_check(
        stable_cost_of_equity <= stable_growth,
        "stable_cost_of_equity must be greater than stable_growth",
    )
    terminal = (
        float("nan")
        if mask is not None
        else terminal_flow / (stable_cost_of_equity - stable_growth)
    )
    series = flows if index is None else pd.Series(flows, index=index)
    finite = bool(np.isfinite(terminal))
    base = discount_cash_flows(
        series, rates, terminal_value=terminal if finite else 0.0, columns=columns
    )
    if finite:
        return base
    nan = float("nan")
    return DCFResult(
        value=nan,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=nan,
        pv_terminal_value=nan,
        projection=base.projection,
    )


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def roe_from_payout_ratio(growth: FloatLike, payout_ratio: FloatLike) -> Any:
    r"""Return on equity that a growth rate and a payout ratio assume.

    Fundamental growth is the retention ratio times the return on equity,
    :math:`g = (1 - \text{payout}) \times ROE`, so a valuation that
    combines a growth rate with a payout ratio implicitly assumes

    .. math::

        ROE = \frac{g}{1 - \text{payout ratio}}.

    An implied ROE below the cost of equity makes the valuation
    conservative: the firm could pay out more for the same growth.

    Parameters
    ----------
    growth : float, array_like or pandas object
        Expected growth rate of earnings per share.
    payout_ratio : float, array_like or pandas object
        Dividends (plus buybacks, if growth is measured consistently) over
        earnings; must be below one.

    Returns
    -------
    float, ndarray or pandas object
        Implied return on equity.

    Raises
    ------
    ValueError
        If ``payout_ratio >= 1`` and the ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.dcf.stable_payout_ratio : The inverse, :math:`1 - g / ROE`.
    investval.growth.fundamental_growth_eps : Growth from retention and
        ROE.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Dividend discount models: stable growth" (illustration
       21.1).

    Examples
    --------
    HSBC (book illustration 21.1) pays out 36 of 74.8 pence and is valued
    with 3.5 % growth, which assumes an ROE of 6.75 %, well below its 9.5 %
    cost of equity (the book prints 7.27 %, dividing by the payout ratio
    instead of the retention ratio):

    >>> from investval.financial_services import roe_from_payout_ratio
    >>> round(roe_from_payout_ratio(0.035, 36.0 / 74.8), 4)
    0.0675
    """
    g, p = prepare(growth, payout_ratio)
    mask = domain_check(p >= 1.0, "payout_ratio must be below 1")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = g / (1.0 - p)
    return finalize(apply_mask(result, mask))


def lending_capacity(retained_earnings: FloatLike, capital_ratio: FloatLike) -> Any:
    r"""New loans (assets) that retained earnings support under a capital ratio.

    Regulators require a bank to hold equity of at least a share
    :math:`k` (the capital ratio) of its assets. Earnings that are not paid
    out add to equity and let the bank grow its assets by

    .. math::

        \Delta \text{assets} = \frac{\text{retained earnings}}{k}.

    The retained earnings are reinvestment only if the bank does grow; a
    rising capital ratio means equity piling up instead.

    Parameters
    ----------
    retained_earnings : float, array_like or pandas object
        Net income minus dividends (the increase in equity).
    capital_ratio : float, array_like or pandas object
        Equity capital over assets (or risk-weighted assets) the bank
        maintains; in (0, 1].

    Returns
    -------
    float, ndarray or pandas object
        Additional assets the new equity supports.

    Raises
    ------
    ValueError
        If ``capital_ratio`` is outside (0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    fcfe_regulatory_capital : The valuation built on this logic.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Investment in regulatory capital".

    Examples
    --------
    A bank with a 5 % capital ratio that earns $15 million and pays $5
    million in dividends can lend $200 million more (book, ch. 21):

    >>> from investval.financial_services import lending_capacity
    >>> round(lending_capacity(15.0 - 5.0, 0.05), 6)
    200.0
    """
    r, k = prepare(retained_earnings, capital_ratio)
    mask = domain_check((k <= 0.0) | (k > 1.0), "capital_ratio must be in (0, 1]")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = r / k
    return finalize(apply_mask(result, mask))


def excess_equity_return(
    roe: FloatLike, cost_of_equity: FloatLike, book_equity: FloatLike
) -> Any:
    r"""Excess return on equity in currency units.

    .. math::

        \text{excess equity return} = (ROE - k_e) \times BV,

    with the return on equity on the book equity invested at the start of
    the year. A firm that earns its cost of equity creates no value beyond
    the equity invested; one that earns less destroys value.

    Parameters
    ----------
    roe : float, array_like or pandas object
        Return on equity, net income over beginning book equity.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    book_equity : float, array_like or pandas object
        Book value of equity invested (start of the year).

    Returns
    -------
    float, ndarray or pandas object
        Excess return (negative when the ROE is below the cost of equity).

    See Also
    --------
    excess_return_two_stage : Equity valued from excess returns.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Excess return models: inputs".

    Examples
    --------
    Goldman Sachs in 2011 (book illustration 21.4): ROE of 8,354 / 71,674,
    cost of equity 9.5 %, book equity $78,228 million:

    >>> from investval.financial_services import excess_equity_return
    >>> round(excess_equity_return(8354.0 / 71674.0, 0.095, 78228.0))
    1686
    """
    r, ke, bv = prepare(roe, cost_of_equity, book_equity)
    return finalize((r - ke) * bv)


def excess_return_stable(
    book_equity: FloatLike,
    roe: FloatLike,
    cost_of_equity: FloatLike,
    stable_growth: FloatLike,
) -> Any:
    r"""Value of equity with excess returns growing at a stable rate forever.

    .. math::

        V_0 = BV_0 + \frac{(ROE - k_e) \, BV_0}{k_e - g}
        = BV_0 \, \frac{ROE - g}{k_e - g}.

    Book equity grows at :math:`g` because the firm retains
    :math:`g / ROE` of its earnings, so the value equals the Gordon growth
    model with the payout ratio :math:`1 - g / ROE`; divided by book equity
    it is the fundamental price-to-book ratio of a stable firm. Equity is
    worth its book value when the ROE equals the cost of equity, whatever
    the growth.

    Parameters
    ----------
    book_equity : float, array_like or pandas object
        Book value of equity today.
    roe : float, array_like or pandas object
        Return on equity earned forever.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    stable_growth : float, array_like or pandas object
        Growth rate of book equity and excess returns; must be below the
        cost of equity.

    Returns
    -------
    float, ndarray or pandas object
        Value of equity.

    Raises
    ------
    ValueError
        If ``cost_of_equity <= stable_growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    excess_return_two_stage : A period of different excess returns first.
    investval.dcf.ddm_gordon : The equivalent dividend discount model.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Excess return models".

    Examples
    --------
    LongLife Insurance (book, end-of-chapter question 3) grows 4 % a year
    with an 11 % cost of equity; an ROE of 13.8 % justifies its price of
    1.4 times book value, an ROE equal to the cost of equity a price equal
    to book:

    >>> from investval.financial_services import excess_return_stable
    >>> round(excess_return_stable(1.0, 0.138, 0.11, 0.04), 4)
    1.4
    >>> round(excess_return_stable(1.0, 0.11, 0.11, 0.04), 4)
    1.0
    """
    bv, r, ke, g = prepare(book_equity, roe, cost_of_equity, stable_growth)
    mask = domain_check(ke <= g, "cost_of_equity must be greater than stable_growth")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = bv + (r - ke) * bv / (ke - g)
    return finalize(apply_mask(result, mask))


def loan_portfolio_value(
    interest_income: FloatLike,
    loans: FloatLike,
    maturity: FloatLike,
    discount_rate: FloatLike,
) -> Any:
    r"""Market value of a loan portfolio, the core of an asset-based valuation.

    The loans are valued like a bond: the interest income as an annuity
    over the average maturity and the principal at maturity, both
    discounted at the market interest rate for loans of that default risk
    (from a rating of the portfolio or an estimate of its default risk):

    .. math::

        V = I \, \frac{1 - (1 + r)^{-n}}{r} + \frac{L}{(1 + r)^n}.

    Loans priced above the market rate are worth more than their book
    value. Subtract deposits, debt and other claims to value the equity.
    The approach ignores the value of future growth and excess returns and
    is hard to apply to a firm in several businesses; it suits mature banks
    and insurers.

    Parameters
    ----------
    interest_income : float, array_like or pandas object
        Annual interest income from the portfolio, :math:`I`.
    loans : float, array_like or pandas object
        Face (book) value of the loans, :math:`L`.
    maturity : float, array_like or pandas object
        Weighted average maturity of the loans in years, :math:`n`; must
        not be negative.
    discount_rate : float, array_like or pandas object
        Market interest rate on loans of the portfolio's default risk,
        :math:`r`.

    Returns
    -------
    float, ndarray or pandas object
        Value of the loans.

    Raises
    ------
    ValueError
        If ``maturity`` is negative or ``discount_rate <= -1`` and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    investval.tvm.annuity_present_value : The interest annuity.
    investval.tvm.bond_price : The same calculation for a bond.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Asset-based valuation".

    Examples
    --------
    $1 billion of loans with an average maturity of eight years earning $70
    million of interest, at a market rate of 6.5 % (book, ch. 21):

    >>> from investval.financial_services import loan_portfolio_value
    >>> round(loan_portfolio_value(70.0, 1000.0, 8, 0.065), 1)
    1030.4

    Signet Bank (end-of-chapter question 5): $1 billion of six-year loans
    earning $75 million, rated A (6.5 %), and $800 million of debt:

    >>> round(loan_portfolio_value(75.0, 1000.0, 6, 0.065) - 800.0, 1)
    248.4
    """
    i, face, n, r = prepare(interest_income, loans, maturity, discount_rate)
    bad_rate = r <= -1.0
    mask = combine_masks(
        domain_check(n < 0.0, "maturity must be non-negative"),
        domain_check(bad_rate, "discount_rate must be greater than -1"),
    )
    if mask is not None:
        # Invalid rates are already reported; pass them on as missing so the
        # discounting functions do not report them again.
        r = r.mask(bad_rate) if is_pandas(r) else np.where(bad_rate, np.nan, r)
    # Huge rates or maturities overflow (1 + r)^n to inf: the limits are right.
    with np.errstate(over="ignore"):
        result = annuity_present_value(i, r, n) + present_value(face, r, n)
    return finalize(apply_mask(result, mask))


def provision_adjusted_net_income(
    net_income: FloatLike,
    loans: FloatLike,
    provision_rate: FloatLike,
    loss_rate: FloatLike,
    *,
    tax_rate: FloatLike = 0.0,
) -> Any:
    r"""Net income restated for loan loss provisions that differ from losses.

    Provisions for bad debts reduce today's earnings to cover losses
    expected later. Over time the provisions should add up to the losses;
    a bank that systematically provides more understates its earnings,
    ROE and growth, one that provides less overstates them. The book
    re-estimates the provisions with the actual loss ratio:

    .. math::

        NI_{adj} = NI + (p - l) \times \text{loans} \times (1 - t).

    Parameters
    ----------
    net_income : float, array_like or pandas object
        Reported net income.
    loans : float, array_like or pandas object
        Loans the provisions are computed on.
    provision_rate : float, array_like or pandas object
        Provisions as a share of loans, :math:`p`.
    loss_rate : float, array_like or pandas object
        Actual losses as a share of loans, :math:`l`, for example
        cumulative losses over cumulative loans of several years.
    tax_rate : float, array_like or pandas object, default 0.0
        Tax rate on the change in provisions. The book ignores taxes;
        where provisions are tax-deductible pass the marginal tax rate.

    Returns
    -------
    float, ndarray or pandas object
        Restated net income.

    Raises
    ------
    ValueError
        If ``tax_rate`` is outside [0, 1] and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    investval.accounting.normalized_earnings : Other one-time and volatile
        items.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Loss provisions and earnings".

    Examples
    --------
    A bank provides 8 % of its loans when actual losses run at 4 % (book,
    ch. 21); with $1,000 million of loans its $100 million of net income
    becomes $140 million:

    >>> from investval.financial_services import provision_adjusted_net_income
    >>> round(provision_adjusted_net_income(100.0, 1000.0, 0.08, 0.04), 6)
    140.0
    """
    ni, amount, p, loss, t = prepare(
        net_income, loans, provision_rate, loss_rate, tax_rate
    )
    mask = domain_check((t < 0.0) | (t > 1.0), "tax_rate must be between 0 and 1")
    result = ni + (p - loss) * amount * (1.0 - t)
    return finalize(apply_mask(result, mask))


def insurer_pe_regression(
    beta: FloatLike,
    payout_ratio: FloatLike,
    *,
    intercept: float = 12.311,
    beta_coefficient: float = -1.953,
    payout_coefficient: float = 9.70,
) -> Any:
    r"""PE ratio predicted by the book's cross-sectional regression for insurers.

    .. math::

        PE = 12.311 - 1.953 \, \beta + 9.70 \times \text{payout ratio}.

    Riskier insurers trade at lower PE ratios, those that pay out more at
    higher ones. Comparing the predicted with the actual PE controls for
    these differences: CNO Financial looks cheap at 6.31 times earnings,
    but its beta of 2.91 and its zero payout justify only 6.63.

    Parameters
    ----------
    beta : float, array_like or pandas object
        Beta of the stock.
    payout_ratio : float, array_like or pandas object
        Dividend payout ratio, as a decimal.
    intercept : float, default 12.311
        Regression intercept.
    beta_coefficient : float, default -1.953
        Coefficient on beta.
    payout_coefficient : float, default 9.70
        Coefficient on the payout ratio.

    Returns
    -------
    float, ndarray or pandas object
        Predicted PE ratio.

    See Also
    --------
    load_us_insurers : The data behind the regression.
    bank_pbv_regression : The price-to-book regression for banks.

    Notes
    -----
    The default coefficients are the book's regression of PE on beta and
    payout for 38 US insurance companies with a market capitalisation above
    $1 billion in May 2011 (illustration 21.5, p. 825 of the Russian
    edition; Genworth, at 118 times earnings, is left out). The
    t-statistics are 7.04, 2.08 and 3.21 and the adjusted :math:`R^2`
    37.6 %; expected growth was dropped as insignificant. Ordinary least
    squares on the printed table gives 12.316, -1.956 and 9.652, the
    differences coming from the rounding of the table. Refit the
    regression on current data for real work.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Price-earnings ratios" (illustration 21.5).

    Examples
    --------
    CNO Financial (beta 2.91, no dividends) and Aon (beta 0.61, payout
    23.9 %), book illustration 21.5:

    >>> from investval.financial_services import insurer_pe_regression
    >>> round(insurer_pe_regression(2.91, 0.0), 2)
    6.63
    >>> round(insurer_pe_regression(0.61, 0.239), 2)
    13.44
    """
    b, p = prepare(beta, payout_ratio)
    result = (
        float(intercept) + float(beta_coefficient) * b + float(payout_coefficient) * p
    )
    return finalize(result)


def bank_pbv_regression(
    roe: FloatLike,
    growth: FloatLike,
    beta: FloatLike,
    *,
    intercept: float = 0.712,
    roe_coefficient: float = 7.20,
    growth_coefficient: float = 0.40,
    beta_coefficient: float = -0.42,
) -> Any:
    r"""Price-to-book ratio predicted by the book's regression for banks.

    .. math::

        PBV = 0.712 + 7.20 \, ROE + 0.40 \, g - 0.42 \, \beta.

    The return on equity is the main driver of a bank's price-to-book
    ratio: book equity of a financial firm is close to the market value of
    its financial assets, so a bank that earns less than its cost of equity
    trades below book. Growth and risk matter too. Alpha Bank at 0.42
    times book looks cheap, but its 2.64 % ROE and falling earnings justify
    only 0.17.

    Parameters
    ----------
    roe : float, array_like or pandas object
        Return on equity, as a decimal.
    growth : float, array_like or pandas object
        Expected growth rate of earnings (analysts' estimate for the next
        five years), as a decimal.
    beta : float, array_like or pandas object
        Beta of the stock.
    intercept : float, default 0.712
        Regression intercept.
    roe_coefficient : float, default 7.20
        Coefficient on the ROE.
    growth_coefficient : float, default 0.40
        Coefficient on expected growth.
    beta_coefficient : float, default -0.42
        Coefficient on beta.

    Returns
    -------
    float, ndarray or pandas object
        Predicted price-to-book ratio.

    See Also
    --------
    load_european_banks : The data behind the regression.
    insurer_pe_regression : The PE regression for insurers.
    excess_return_stable : The fundamental price-to-book ratio,
        :math:`(ROE - g) / (k_e - g)`.

    Notes
    -----
    The default coefficients are the book's regression for 54 European
    banks in May 2011 (illustration 21.7, p. 830 of the Russian edition;
    t-statistics 4.33, 5.51, 1.81 and 3.76, adjusted :math:`R^2` 42.7 %).
    Ordinary least squares on the printed table gives 0.712, 7.19, 0.431
    and -0.415 with the printed t-statistics; the printed growth
    coefficient of 0.40 does not match its t-statistic of 1.81 and is
    probably a misprint for 0.43. The default keeps the printed value so
    that the book's example is reproduced; refit the regression on current
    data for real work. Figure 21.1 of the book shows the same relation for
    US banks (:math:`R^2` = 60 %) without printing the equation.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Price-to-book value ratios" (illustration 21.7).

    Examples
    --------
    Alpha Bank (ROE 2.64 %, expected growth -46.3 %, beta 1.30), book
    illustration 21.7:

    >>> from investval.financial_services import bank_pbv_regression
    >>> round(bank_pbv_regression(0.0264, -0.463, 1.30), 2)
    0.17
    """
    r, g, b = prepare(roe, growth, beta)
    result = (
        float(intercept)
        + float(roe_coefficient) * r
        + float(growth_coefficient) * g
        + float(beta_coefficient) * b
    )
    return finalize(result)


def sum_of_the_parts(metric: Any, multiple: Any) -> SumOfPartsResult:
    """Value a firm in several businesses business by business.

    A diversified financial firm earns its income from businesses with
    different risk, growth and returns: investors pay a different multiple
    for a dollar of commercial lending income than for a dollar of
    proprietary trading income. Rather than looking for comparable firms
    for the whole, the book values each business with the multiple of
    firms that operate mainly in it and adds up the values.

    Parameters
    ----------
    metric : array_like or pandas.Series
        Earnings (or book value, revenue, ...) of each business. A Series
        keeps the names of the businesses.
    multiple : float, array_like or pandas.Series
        Multiple applied to each business (one for all, or one per
        business); Series align on their labels.

    Returns
    -------
    SumOfPartsResult
        Total ``value``, ``segment_values``, ``total_metric`` and the
        ``implied_multiple`` of the whole firm.

    Raises
    ------
    ValueError
        If the inputs are not one-dimensional.

    See Also
    --------
    insurer_pe_regression : Multiples controlled for fundamentals.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Price-earnings ratios" (illustration 21.6).

    Examples
    --------
    JP Morgan Chase in May 2011 (book illustration 21.6): 2010 net income
    of each business ($ millions) times the average PE of firms in that
    business:

    >>> import pandas as pd
    >>> from investval.financial_services import sum_of_the_parts
    >>> earnings = pd.Series(
    ...     [6639.0, 2526.0, 2074.0, 2084.0, 1079.0, 1710.0, 1258.0],
    ...     index=[
    ...         "investment bank",
    ...         "retail",
    ...         "cards",
    ...         "commercial",
    ...         "securities",
    ...         "asset management",
    ...         "private equity",
    ...     ],
    ... )
    >>> pe = [12.15, 14.8, 14.8, 10.8, 10.8, 15.67, 8.08]
    >>> res = sum_of_the_parts(earnings, pe)
    >>> round(res.value), round(res.implied_multiple, 2)
    (219865, 12.66)
    >>> res.segment_values.round()
    investment bank     80664.0
    retail              37385.0
    cards               30695.0
    commercial          22507.0
    securities          11653.0
    asset management    26796.0
    private equity      10165.0
    dtype: float64
    """
    m, x = prepare(metric, multiple, names=("metric", "multiple"))
    values = m * x
    if np.ndim(values) > 1:
        raise ValueError(
            "metric and multiple must be one-dimensional (one value per business)"
        )
    total = float(np.sum(np.asarray(values, dtype=np.float64)))
    total_metric = float(np.sum(np.asarray(m + 0.0 * x, dtype=np.float64)))
    implied = total / total_metric if total_metric != 0.0 else float("nan")
    return SumOfPartsResult(
        value=total,
        segment_values=finalize(values),
        total_metric=total_metric,
        implied_multiple=implied,
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def excess_return_n_stage(
    base_book_equity: float,
    roe: Any,
    payout_ratio: Any,
    cost_of_equity: Any,
    stable_growth: float,
    *,
    stable_roe: float,
    stable_cost_of_equity: float | None = None,
) -> ExcessReturnResult:
    r"""Excess return model with year-by-year ROE, payout and cost of equity.

    Equity is worth the book equity invested today plus the present value
    of the excess returns on the equity invested at the start of each year:

    .. math::

        V_0 = BV_0 + \sum_{t=1}^{n} \frac{(ROE_t - k_{e,t}) \, BV_{t-1}}
        {\prod_{i=1}^{t} (1 + k_{e,i})}
        + \frac{(ROE_{st} - k_{e,st}) \, BV_n / (k_{e,st} - g_n)}
        {\prod_{i=1}^{n} (1 + k_{e,i})},

    where book equity grows by the earnings not paid out,
    :math:`BV_t = BV_{t-1} (1 + ROE_t (1 - \text{payout}_t))`. Because book
    equity changes only through earnings and dividends, the value equals
    that of the dividend discount model with a terminal price of
    :math:`BV_n` plus the terminal value; the model shows explicitly that
    growth adds value only when the ROE exceeds the cost of equity. Book
    equity is a better measure of the equity invested in a financial firm,
    whose assets are mostly marked to market, than in other firms;
    buybacks and one-time charges reduce it.

    Parameters
    ----------
    base_book_equity : float
        Book value of equity today, :math:`BV_0` (total or per share).
    roe : array_like or pandas.Series
        Return on beginning book equity in each forecast year; a Series
        index (for example calendar years) labels the projection.
    payout_ratio : float, array_like or pandas.Series
        Payout ratio of each forecast year.
    cost_of_equity : float, array_like or pandas.Series
        Cost of equity of each forecast year (compounded year by year); must
        be greater than -1. Per-year Series among ``roe``, ``payout_ratio``
        and ``cost_of_equity`` are aligned on their labels as in pandas
        arithmetic (never paired by position) and label the projection;
        Series with different labels raise ``ValueError``.
    stable_growth : float
        Growth rate of book equity and excess returns after the forecast;
        must be below the stable cost of equity.
    stable_roe : float
        Return on equity after the forecast. Competition drives excess
        returns down; the book often sets it equal to the cost of equity,
        which makes the terminal value zero.
    stable_cost_of_equity : float, optional
        Cost of equity after the forecast; defaults to that of the last
        forecast year.

    Returns
    -------
    ExcessReturnResult
        Value, its components and the year-by-year projection of book
        equity, earnings, the equity charge, excess returns and dividends.

    Raises
    ------
    ValueError
        If a per-year input has the wrong length or other labels than the
        forecast years, ``stable_cost_of_equity`` is missing without
        forecast years, or (``invalid`` option ``"raise"``) a cost of equity
        is not above -1 or the stable cost of equity is not above the stable
        growth rate.
    TypeError
        If a scalar input is an array.

    See Also
    --------
    excess_return_two_stage : Constant inputs in the forecast period.
    excess_return_stable : No forecast period.
    investval.dcf.ddm_n_stage : The dividend discount counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Excess return models".

    Examples
    --------
    Book equity of $100 earning 20 % and paying nothing in year 1, then
    earning 15 % and paying out half, with the cost of equity falling from
    12 % to 10 %; after year 2 an ROE of 11 % and 2 % growth:

    >>> from investval.financial_services import excess_return_n_stage
    >>> res = excess_return_n_stage(
    ...     100.0, [0.20, 0.15], [0.0, 0.5], [0.12, 0.10], 0.02, stable_roe=0.11
    ... )
    >>> res.projection[["beginning_book_equity", "net_income", "excess_return"]]
            beginning_book_equity  net_income  excess_return
    period
    1                       100.0        20.0            8.0
    2                       120.0        18.0            6.0
    >>> round(res.terminal_value, 4), round(res.value, 2)
    (16.125, 125.1)
    """
    bv0 = _scalar(base_book_equity, "base_book_equity")
    years, index = _align_years(
        roe=roe, payout_ratio=payout_ratio, cost_of_equity=cost_of_equity
    )
    returns, _ = as_1d(years["roe"], "roe")
    n = returns.size
    payout = _per_year(years["payout_ratio"], n, "payout_ratio")
    ke = _check_rates(
        _per_year(years["cost_of_equity"], n, "cost_of_equity"), "cost_of_equity"
    )
    gn = _scalar(stable_growth, "stable_growth")
    roe_st = _scalar(stable_roe, "stable_roe")
    ke_st = _stable_cost(years["cost_of_equity"], ke, stable_cost_of_equity)
    ending = bv0 * np.cumprod(1.0 + returns * (1.0 - payout))
    beginning = np.concatenate(([bv0], ending))[:-1]
    net_income = returns * beginning
    charge = ke * beginning
    excess = net_income - charge
    dividends = payout * net_income
    bv_n = float(ending[-1]) if n else bv0
    terminal_excess = (roe_st - ke_st) * bv_n
    base = _discount_with_terminal(
        excess,
        ke,
        index,
        terminal_excess,
        ke_st,
        gn,
        {
            "beginning_book_equity": beginning,
            "roe": returns,
            "net_income": net_income,
            "equity_charge": charge,
            "excess_return": excess,
            "payout_ratio": payout,
            "dividends": dividends,
            "retained_earnings": net_income - dividends,
        },
    )
    return ExcessReturnResult(
        value=bv0 + base.value,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=base.terminal_value,
        pv_terminal_value=base.pv_terminal_value,
        projection=base.projection,
        base_book_equity=bv0,
        ending_book_equity=bv_n,
        stable_growth=gn,
        stable_roe=roe_st,
        stable_cost_of_equity=ke_st,
        terminal_excess_return=terminal_excess,
    )


def excess_return_two_stage(
    base_book_equity: float,
    roe: float,
    n_years: int,
    cost_of_equity: float,
    stable_growth: float,
    *,
    payout_ratio: float,
    stable_roe: float,
    stable_cost_of_equity: float | None = None,
) -> ExcessReturnResult:
    r"""Two-stage excess return model.

    The firm earns a constant return on equity, pays out a constant share
    of its earnings and has a constant cost of equity for ``n_years``; then
    its book equity and excess returns grow at a stable rate forever with
    the stable return on equity and cost of equity:

    .. math::

        V_0 = BV_0 + \sum_{t=1}^{n} \frac{(ROE - k_e) \, BV_{t-1}}
        {(1 + k_e)^t}
        + \frac{(ROE_{st} - k_{e,st}) \, BV_n}{(k_{e,st} - g_n)(1 + k_e)^n},
        \qquad BV_t = BV_0 \left(1 + ROE (1 - \text{payout})\right)^t.

    Parameters
    ----------
    base_book_equity : float
        Book value of equity today.
    roe : float
        Return on beginning book equity in the first stage.
    n_years : int
        Length of the first stage; 0 gives :func:`excess_return_stable`.
    cost_of_equity : float
        Cost of equity in the first stage.
    stable_growth : float
        Growth rate after year *n*; must be below the stable cost of
        equity.
    payout_ratio : float
        Payout ratio in the first stage.
    stable_roe : float
        Return on equity after year *n*.
    stable_cost_of_equity : float, optional
        Cost of equity after year *n*; defaults to ``cost_of_equity``.

    Returns
    -------
    ExcessReturnResult
        Value, its components and the year-by-year projection.

    Raises
    ------
    ValueError
        If ``n_years`` is negative or (``invalid`` option ``"raise"``) the
        stable cost of equity is not above the stable growth rate.
    TypeError
        If ``n_years`` is not an integer or another input is an array.

    See Also
    --------
    excess_return_n_stage : Any year-by-year path.
    excess_equity_return : The excess return of one year.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Excess return models" (illustration 21.4).

    Examples
    --------
    Goldman Sachs in May 2011 (book illustration 21.4): book equity of
    $78,228 million, an ROE of 8,354 / 71,674 = 11.66 %, a 10 % payout and
    a 9.5 % cost of equity for five years; then 3 % growth with the ROE
    equal to the cost of equity, so no terminal value of excess returns.
    The book prints the present value of the excess returns as $7,880
    million; its own column adds up to $7,840 million:

    >>> from investval.financial_services import excess_return_two_stage
    >>> res = excess_return_two_stage(
    ...     78228.0,
    ...     8354.0 / 71674.0,
    ...     5,
    ...     0.095,
    ...     0.03,
    ...     payout_ratio=0.10,
    ...     stable_roe=0.095,
    ... )
    >>> round(res.pv_cash_flows), round(res.value), round(res.value / 517.735, 2)
    (7840, 86068, 166.24)
    >>> res.projection[["net_income", "equity_charge", "excess_return"]].round()
            net_income  equity_charge  excess_return
    period
    1           9118.0         7432.0         1686.0
    2          10074.0         8211.0         1863.0
    3          11131.0         9073.0         2059.0
    4          12299.0        10024.0         2275.0
    5          13589.0        11076.0         2513.0
    """
    n = _count(n_years, "n_years")
    r = _scalar(roe, "roe")
    ke = _scalar(cost_of_equity, "cost_of_equity")
    # Without a stable cost of equity the model uses the first stage's, as
    # excess_return_n_stage does (which reports an invalid one only once).
    return excess_return_n_stage(
        base_book_equity,
        np.full(n, r),
        _scalar(payout_ratio, "payout_ratio"),
        ke,
        stable_growth,
        stable_roe=stable_roe,
        stable_cost_of_equity=stable_cost_of_equity,
    )


def fcfe_regulatory_capital(
    base_assets: float,
    asset_growth: Any,
    n_years: int,
    capital_ratio: Any,
    roe: Any,
    cost_of_equity: Any,
    stable_growth: float,
    *,
    base_capital_ratio: float | None = None,
    base_roe: float | None = None,
    stable_roe: float,
    stable_cost_of_equity: float | None = None,
    roe_basis: str = "ending",
) -> RegulatoryCapitalFCFEResult:
    r"""FCFE model of a bank whose reinvestment is the change in regulatory capital.

    A bank cannot grow its loans (assets) without adding equity to keep its
    regulatory capital ratio, so the equity it must add is its
    reinvestment and what is left of net income is the cash it could pay
    out, its "potential dividend":

    .. math::

        RC_t = A_t \, k_t, \qquad NI_t = ROE_t \, RC_t, \qquad
        FCFE_t = NI_t - (RC_t - RC_{t-1}),

    with assets :math:`A_t` growing at the given rate and the capital
    ratio :math:`k_t`. After year *n* assets and regulatory capital grow
    at :math:`g_n` with the capital ratio of year *n* and the stable return
    on equity, and the terminal value is
    :math:`FCFE_{n+1} / (k_{e,st} - g_n)`. The FCFE of the forecast years
    and the terminal value are discounted at the cost of equity, compounded
    year by year.

    Parameters
    ----------
    base_assets : float
        Assets (or risk-weighted assets) today.
    asset_growth : float or array_like
        Growth rate of assets in each forecast year; a Series index labels
        the projection.
    n_years : int
        Length of the forecast period.
    capital_ratio : float or array_like
        Regulatory capital (equity) over assets in each forecast year. A
        scalar is the target reached in year *n*: with
        ``base_capital_ratio`` the ratio moves to it in equal steps,
        without it the ratio is constant.
    roe : float or array_like
        Return on equity in each forecast year. A scalar is the target
        reached in year *n*, approached in equal steps from ``base_roe``
        when that is given.
    cost_of_equity : float or array_like
        Cost of equity in each forecast year; must be greater than -1.
        Per-year Series among ``asset_growth``, ``capital_ratio``, ``roe``
        and ``cost_of_equity`` are aligned on their labels as in pandas
        arithmetic (never paired by position) and label the projection;
        Series with different labels raise ``ValueError``.
    stable_growth : float
        Growth rate after year *n*; must be below the stable cost of
        equity.
    base_capital_ratio : float, optional
        Capital ratio today, which sets today's regulatory capital.
        Defaults to the target of a scalar ``capital_ratio`` or to the
        ratio of the first forecast year.
    base_roe : float, optional
        Return on equity today; only with a scalar ``roe``.
    stable_roe : float
        Return on equity after year *n*.
    stable_cost_of_equity : float, optional
        Cost of equity after year *n*; defaults to that of the last
        forecast year.
    roe_basis : {"ending", "beginning"}, default "ending"
        Regulatory capital the return on equity applies to: that of the
        same year, as in the book's illustration, or that of the previous
        year (the usual definition of ROE, net income over beginning
        equity). See the notes for what the choice implies.

    Returns
    -------
    RegulatoryCapitalFCFEResult
        Value of equity, its components and the year-by-year projection of
        assets, regulatory capital, net income and FCFE. Under the ``"warn"``
        and ``"nan"`` options an invalid capital ratio is treated as missing:
        the capital, net income and FCFE that depend on it, and the value,
        are ``nan``.

    Raises
    ------
    ValueError
        If ``roe_basis`` is unknown, a per-year input has the wrong length
        or other labels than the forecast years, ``base_roe`` is given with
        a per-year ``roe``, or (``invalid`` option ``"raise"``) a capital
        ratio is outside (0, 1], a cost of equity is not above -1 or the
        stable cost of equity is not above the stable growth rate.
    TypeError
        If ``n_years`` is not an integer or a scalar input is an array.

    See Also
    --------
    lending_capacity : New loans that retained earnings support.
    excess_return_n_stage : The same value seen through excess returns.
    investval.dcf.fcfe_n_stage : FCFE models of non-financial firms.

    Notes
    -----
    The illustration computes net income as the ROE times the regulatory
    capital of the same year (``roe_basis="ending"``) and its printed
    terminal value of EUR 39,728 million applies the same rule to year 6:
    :math:`0.096 \times 38{,}067 \times 1.03 - 0.03 \times 38{,}067`. The
    expression printed next to it, :math:`3{,}807 (1.03)(0.6875) /
    (0.096 - 0.03)`, gives EUR 40,846 million. A firm that retains earnings
    without growing builds up cash rather than reinvesting: the model
    treats only the equity the asset growth requires as reinvestment.

    With ``roe_basis="ending"`` the equity added in a year earns a full
    year's return at once, so the return on the equity actually invested is
    :math:`ROE (1 + g)` (for a constant capital ratio) and growth adds value
    even when the ROE equals the cost of equity. With
    ``roe_basis="beginning"`` an ROE equal to the cost of equity in every
    year, stable growth included, gives a value equal to today's regulatory
    capital, whatever the growth: the book's principle that growth creates
    value only when the return exceeds the cost of equity.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, "Cash flow to equity models" (illustration 21.3).

    Examples
    --------
    Deutsche Bank at the start of 2009 (book illustration 21.3), EUR
    millions: assets of 312,882 growing 4 % a year for five years, the
    capital ratio falling from 10.20 % to 10 % and the ROE rising from
    9.40 % to 10 %; cost of equity 3.6 % + 1.162 x 6 % = 10.572 %; then 3 %
    growth with an ROE and a cost of equity of 9.6 %:

    >>> from investval.financial_services import fcfe_regulatory_capital
    >>> res = fcfe_regulatory_capital(
    ...     312882.0,
    ...     0.04,
    ...     5,
    ...     0.10,
    ...     0.10,
    ...     0.10572,
    ...     0.03,
    ...     base_capital_ratio=0.102,
    ...     base_roe=0.094,
    ...     stable_roe=0.096,
    ...     stable_cost_of_equity=0.096,
    ... )
    >>> res.projection[["regulatory_capital", "net_income", "fcfe"]].round()
            regulatory_capital  net_income    fcfe
    period
    1                  33060.0      3147.0  2001.0
    2                  34247.0      3301.0  2114.0
    3                  35477.0      3463.0  2233.0
    4                  36749.0      3631.0  2358.0
    5                  38067.0      3807.0  2489.0
    >>> round(res.pv_cash_flows), round(res.terminal_value), round(res.value)
    (8275, 39728, 32311)
    >>> round(res.value / 581.85, 2)  # per share, 581.85 million shares
    55.53
    """
    check_option(roe_basis, "roe_basis", ("ending", "beginning"))
    n = _count(n_years, "n_years")
    assets0 = _scalar(base_assets, "base_assets")
    years, index = _align_years(
        asset_growth=asset_growth,
        capital_ratio=capital_ratio,
        roe=roe,
        cost_of_equity=cost_of_equity,
    )
    asset_growth, capital_ratio, roe, cost_of_equity = years.values()
    growth = _per_year(asset_growth, n, "asset_growth")
    if _is_scalar_input(capital_ratio):
        target = _scalar(capital_ratio, "capital_ratio")
        if base_capital_ratio is None:
            ratio0 = target
            ratios = np.full(n, target)
        else:
            ratio0 = _scalar(base_capital_ratio, "base_capital_ratio")
            ratios = _phase_in(ratio0, target, n)
    else:
        ratios = _per_year(capital_ratio, n, "capital_ratio")
        if base_capital_ratio is not None:
            ratio0 = _scalar(base_capital_ratio, "base_capital_ratio")
        elif n:
            ratio0 = float(ratios[0])
        else:
            raise ValueError("base_capital_ratio is required without forecast years")
    if _is_scalar_input(roe):
        target_roe = _scalar(roe, "roe")
        returns = (
            np.full(n, target_roe)
            if base_roe is None
            else _phase_in(_scalar(base_roe, "base_roe"), target_roe, n)
        )
    else:
        if base_roe is not None:
            raise ValueError("base_roe applies only to a scalar roe")
        returns = _per_year(roe, n, "roe")
    ke = _check_rates(_per_year(cost_of_equity, n, "cost_of_equity"), "cost_of_equity")
    gn = _scalar(stable_growth, "stable_growth")
    roe_st = _scalar(stable_roe, "stable_roe")
    ke_st = _stable_cost(cost_of_equity, ke, stable_cost_of_equity)
    all_ratios = np.concatenate(([ratio0], ratios))
    bad_ratios = (all_ratios <= 0.0) | (all_ratios > 1.0)
    if (
        domain_check(
            bool(np.any(bad_ratios)),
            "capital_ratio and base_capital_ratio must be in (0, 1]",
        )
        is not None
    ):
        # Invalid ratios become missing: the capital, net income and FCFE
        # that depend on them, and the value, come out as nan.
        all_ratios = np.where(bad_ratios, np.nan, all_ratios)
        ratio0, ratios = float(all_ratios[0]), all_ratios[1:]
    assets = assets0 * np.cumprod(1.0 + growth)
    capital = assets * ratios
    capital0 = assets0 * ratio0
    previous = np.concatenate(([capital0], capital))[:-1]
    change = capital - previous
    net_income = returns * (capital if roe_basis == "ending" else previous)
    flows = net_income - change
    capital_n = float(capital[-1]) if n else capital0
    capital_next = capital_n * (1.0 + gn)
    terminal_ni = roe_st * (capital_next if roe_basis == "ending" else capital_n)
    terminal_fcfe = terminal_ni - (capital_next - capital_n)
    base = _discount_with_terminal(
        flows,
        ke,
        index,
        terminal_fcfe,
        ke_st,
        gn,
        {
            "assets": assets,
            "capital_ratio": ratios,
            "regulatory_capital": capital,
            "change_in_regulatory_capital": change,
            "roe": returns,
            "net_income": net_income,
            "fcfe": flows,
        },
    )
    return RegulatoryCapitalFCFEResult(
        value=base.value,
        pv_cash_flows=base.pv_cash_flows,
        terminal_value=base.terminal_value,
        pv_terminal_value=base.pv_terminal_value,
        projection=base.projection,
        base_regulatory_capital=capital0,
        stable_growth=gn,
        stable_roe=roe_st,
        stable_cost_of_equity=ke_st,
        terminal_net_income=terminal_ni,
        terminal_fcfe=terminal_fcfe,
    )


# ---------------------------------------------------------------------------
# Reference tables
# ---------------------------------------------------------------------------


def load_us_insurers() -> pd.DataFrame:
    """PE ratios and fundamentals of US insurance companies, May 2011.

    Returns
    -------
    pandas.DataFrame
        One row per company (index ``company``) with the columns
        ``ticker``, ``pe`` (price-earnings ratio), ``payout_ratio``,
        ``roe``, ``growth`` (analysts' expected EPS growth for the next five
        years) and ``beta``; rates are decimals. ``attrs["source"]`` and
        ``attrs["as_of"]`` record the origin.

    See Also
    --------
    insurer_pe_regression : The book's regression on these data.

    Notes
    -----
    The 39 US insurance companies with a market capitalisation above $1
    billion of book illustration 21.5. The book's regression of PE on beta
    and payout leaves out Genworth (PE of 118.27).

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, illustration 21.5 (pp. 824-825 of the Russian edition).

    Examples
    --------
    >>> from investval.financial_services import load_us_insurers
    >>> table = load_us_insurers()
    >>> table.loc["CNO Financial Group, Inc.", ["pe", "payout_ratio", "beta"]].astype(
    ...     float
    ... )
    pe              6.31
    payout_ratio    0.00
    beta            2.91
    Name: CNO Financial Group, Inc., dtype: float64
    >>> table.attrs["as_of"]
    '2011-05'
    """
    frame = pd.DataFrame(
        list(_US_INSURERS),
        columns=["company", "ticker", "pe", "payout_ratio", "roe", "growth", "beta"],
    ).set_index("company")
    frame[["payout_ratio", "roe", "growth"]] /= 100.0
    frame.attrs["source"] = (
        f"{_BOOK}, illustration 21.5 (pp. 824-825 of the Russian edition)"
    )
    frame.attrs["as_of"] = "2011-05"
    return frame


def load_european_banks() -> pd.DataFrame:
    """Price-to-book ratios and fundamentals of European banks, May 2011.

    Returns
    -------
    pandas.DataFrame
        One row per bank (index ``company``) with the columns ``ticker``,
        ``pbv`` (price to book value of equity), ``roe`` (2010),
        ``growth`` (analysts' expected growth for the next five years) and
        ``beta``; rates are decimals. ``attrs["source"]`` and
        ``attrs["as_of"]`` record the origin.

    See Also
    --------
    bank_pbv_regression : The book's regression on these data.

    Notes
    -----
    The 54 banks of book illustration 21.7 (the text speaks of 55); 37 of
    them trade below book value.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 21, illustration 21.7 (pp. 828-830 of the Russian edition).

    Examples
    --------
    >>> from investval.financial_services import load_european_banks
    >>> table = load_european_banks()
    >>> table.loc["Alpha Bank SA", ["pbv", "roe", "growth", "beta"]].astype(float)
    pbv       0.4200
    roe       0.0264
    growth   -0.4630
    beta      1.3000
    Name: Alpha Bank SA, dtype: float64
    >>> int((table["pbv"] < 1.0).sum())
    37
    """
    frame = pd.DataFrame(
        list(_EUROPEAN_BANKS),
        columns=["company", "ticker", "pbv", "roe", "growth", "beta"],
    ).set_index("company")
    frame[["roe", "growth"]] /= 100.0
    frame.attrs["source"] = (
        f"{_BOOK}, illustration 21.7 (pp. 828-830 of the Russian edition)"
    )
    frame.attrs["as_of"] = "2011-05"
    return frame
