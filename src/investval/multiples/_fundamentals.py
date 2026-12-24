r"""Fundamental multiples: what a discounted cash flow model says a multiple should be.

Every multiple is a function of the same three fundamentals as a
discounted cash flow value - the capacity to generate cash flows, expected
growth and risk (ch. 17, "Analytical tests"). Dividing a stable-growth
model by the denominator of the multiple makes the relation explicit; for
the price-earnings ratio, the Gordon growth model gives

.. math::

    \frac{P_0}{EPS_0} = PE = \frac{\text{payout ratio} \times (1 + g_n)}{k_e - g_n},

and a two-stage model gives the PE of a high-growth firm. The other
multiples follow by multiplying the PE by the ratio that links the two
denominators: the return on equity for price to book value (ch. 19), the
net margin for price to sales (ch. 20), and their firm-value analogues for
enterprise value to EBITDA, to invested capital and to sales.

All functions are vectorised: inputs broadcast against each other, so a
grid of growth rates and interest rates gives the sensitivity tables of
the book's figures. Pandas inputs are paired by label: Series with Series
on the index and, next to a DataFrame, a Series with the columns of the
table (or with its rows, when the Series is indexed by the row labels); an
array next to pandas inputs must broadcast to their shape.

Families
    * price-earnings: :func:`pe_stable`, :func:`pe_two_stage`,
      :func:`peg_stable`, :func:`peg_two_stage` (ch. 18);
    * price to book value: :func:`pbv_stable`, :func:`pbv_two_stage`
      (ch. 19);
    * price to sales: :func:`ps_stable`, :func:`ps_two_stage` (ch. 20);
    * enterprise value to sales: :func:`ev_to_sales_stable`,
      :func:`ev_to_sales_two_stage` (ch. 20), and the value of a brand name,
      :func:`brand_value`;
    * enterprise value to invested capital: :func:`ev_to_invested_capital_stable`,
      :func:`ev_to_invested_capital_two_stage` (ch. 19);
    * enterprise value to operating earnings: :func:`ev_to_ebitda_stable`,
      :func:`ev_to_ebit_stable`, :func:`ev_to_after_tax_ebit_stable`,
      :func:`ev_to_fcff_stable` (ch. 17-18).

Timing. Each stable-growth function computes the formula as the book
prints it; the keyword ``forward`` switches the earnings measure in the
formula between the current year (``forward=False``) and next year
(``forward=True``), which differ by a factor :math:`1 + g`. The two-stage
functions always work from current-year values, so with ``n_years=0`` they
equal the stable function with ``forward=False``.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 17,
   "Analytical tests"; ch. 18-20, "Determinants".
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._typing import FloatLike
from .._validation import (
    apply_mask,
    combine_masks,
    domain_check,
    finalize,
    prepare,
    wrap_like,
)
from ..dcf import stable_payout_ratio as _stable_payout_ratio
from ..dcf import stable_reinvestment_rate as _stable_reinvestment_rate
from ._comparables import peg_ratio
from ._inputs import prepare_inputs

__all__ = [
    "brand_value",
    "ev_to_after_tax_ebit_stable",
    "ev_to_ebit_stable",
    "ev_to_ebitda_stable",
    "ev_to_fcff_stable",
    "ev_to_invested_capital_stable",
    "ev_to_invested_capital_two_stage",
    "ev_to_sales_stable",
    "ev_to_sales_two_stage",
    "pbv_stable",
    "pbv_two_stage",
    "pe_stable",
    "pe_two_stage",
    "peg_stable",
    "peg_two_stage",
    "ps_stable",
    "ps_two_stage",
]


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def _growth_annuity(growth: Any, rate: Any, n_years: Any) -> Any:
    r"""Present value factor of a payment growing for ``n_years``.

    .. math::

        A = \sum_{t=1}^{n} \left(\frac{1 + g}{1 + r}\right)^t
          = \frac{(1 + g)\left[1 - \frac{(1 + g)^n}{(1 + r)^n}\right]}{r - g},

    which tends to :math:`n` when :math:`g = r`. Computed as
    :math:`q\,\mathrm{expm1}(n x) / \mathrm{expm1}(x)` with
    :math:`q = (1 + g)/(1 + r)` and :math:`x = \ln q`, accurate for
    :math:`g` close to :math:`r`.
    """
    g, r, n = (np.asarray(a, dtype=np.float64) for a in (growth, rate, n_years))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = np.log1p(g) - np.log1p(r)
        q = np.exp(x)
        ratio = np.where(
            x == 0.0, n, np.expm1(n * x) / np.where(x == 0.0, 1.0, np.expm1(x))
        )
        return q * ratio


def _two_stage_factor(
    payout: Any,
    growth: Any,
    n_years: Any,
    rate: Any,
    stable_payout: Any,
    stable_growth: Any,
    stable_rate: Any,
) -> Any:
    r"""Value of a two-stage stream per unit of current earnings.

    .. math::

        \Pi \sum_{t=1}^{n} \frac{(1 + g)^t}{(1 + r)^t}
        + \frac{\Pi_n (1 + g)^n (1 + g_n)}{(r_n - g_n)(1 + r)^n}.

    Arrays in, array out (labels are restored by the callers).
    """
    p, g, n, r, pn, gn, rn = (
        np.asarray(a, dtype=np.float64)
        for a in (
            payout,
            growth,
            n_years,
            rate,
            stable_payout,
            stable_growth,
            stable_rate,
        )
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        high = p * _growth_annuity(g, r, n)
        q_n = np.exp(n * (np.log1p(g) - np.log1p(r)))
        stable = pn * q_n * (1.0 + gn) / (rn - gn)
        return high + stable


def _stable_check(rate: Any, growth: Any, rate_name: str, growth_name: str) -> Any:
    return domain_check(
        rate <= growth, f"{rate_name} must be greater than {growth_name}"
    )


def _two_stage_checks(
    growth: Any,
    n_years: Any,
    rate: Any,
    stable_growth: Any,
    stable_rate: Any,
    stable_rate_name: str,
) -> Any:
    return combine_masks(
        domain_check(n_years < 0.0, "n_years must not be negative"),
        domain_check(
            (growth <= -1.0) | (rate <= -1.0),
            "high_growth and the discount rate must be greater than -1 (-100 %)",
        ),
        domain_check(
            stable_rate <= stable_growth,
            f"{stable_rate_name} must be greater than stable_growth",
        ),
    )


def _stable_payout(
    stable_payout_ratio: Any, stable_roe: Any, stable_growth: Any
) -> Any:
    if (stable_payout_ratio is None) == (stable_roe is None):
        raise ValueError("give exactly one of stable_payout_ratio and stable_roe")
    if stable_payout_ratio is not None:
        return stable_payout_ratio
    return _stable_payout_ratio(stable_growth, stable_roe)


def _stable_reinvestment(
    stable_reinvestment_rate: Any, stable_roc: Any, stable_growth: Any
) -> Any:
    if (stable_reinvestment_rate is None) == (stable_roc is None):
        raise ValueError("give exactly one of stable_reinvestment_rate and stable_roc")
    if stable_reinvestment_rate is not None:
        return stable_reinvestment_rate
    return _stable_reinvestment_rate(stable_growth, stable_roc)


def _stable_ratio(
    scale: Any,
    cash_flow_share: Any,
    rate: Any,
    growth: Any,
    forward: bool,
    rate_name: str,
) -> Any:
    """``scale * cash_flow_share * [1 + g] / (rate - g)``, with the domain check."""
    s, c, r, g = prepare(scale, cash_flow_share, rate, growth)
    mask = _stable_check(r, g, rate_name, "growth")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = s * c / (r - g) if forward else s * c * (1.0 + g) / (r - g)
    return finalize(apply_mask(result, mask))


def _two_stage_multiple(
    scale: Any,
    payout: Any,
    growth: Any,
    n_years: Any,
    rate: Any,
    stable_payout: Any,
    stable_growth: Any,
    stable_rate: Any,
    stable_rate_name: str,
) -> Any:
    """``scale`` times the two-stage factor, with labels and domain checks."""
    k, p, g, n, r, pn, gn, rn = prepare(
        scale, payout, growth, n_years, rate, stable_payout, stable_growth, stable_rate
    )
    mask = _two_stage_checks(g, n, r, gn, rn, stable_rate_name)
    with np.errstate(invalid="ignore", over="ignore"):
        result = np.asarray(k, dtype=np.float64) * _two_stage_factor(
            p, g, n, r, pn, gn, rn
        )
    result = wrap_like(result, k, p, g, n, r, pn, gn, rn)
    return finalize(apply_mask(result, mask))


# ---------------------------------------------------------------------------
# Price-earnings ratio (ch. 17-18)
# ---------------------------------------------------------------------------


def pe_stable(
    payout_ratio: FloatLike,
    cost_of_equity: FloatLike,
    growth: FloatLike,
    *,
    forward: bool = False,
) -> Any:
    r"""Fundamental PE ratio of a firm in stable growth.

    Dividing the Gordon growth model by earnings per share gives the PE a
    stable firm should trade at (ch. 17-18):

    .. math::

        \frac{P_0}{EPS_0} = \frac{\text{payout ratio} \times (1 + g_n)}{k_e - g_n},
        \qquad
        \frac{P_0}{EPS_1} = \frac{\text{payout ratio}}{k_e - g_n}.

    The PE rises with the payout ratio and growth and falls with risk.
    Writing the payout ratio as :math:`1 - g_n / ROE_n`
    (:func:`investval.dcf.stable_payout_ratio`) shows that growth raises
    the PE only when the return on equity exceeds the cost of equity.

    Parameters
    ----------
    payout_ratio : float, array_like or pandas object
        Dividends (or FCFE, for a firm that pays out less than it can
        afford) as a share of earnings.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    growth : float, array_like or pandas object
        Stable growth rate of earnings and dividends, forever; must be
        below the cost of equity.
    forward : bool, default False
        False: the PE on current earnings, :math:`P_0 / EPS_0`. True: the
        forward PE on next year's earnings, :math:`P_0 / EPS_1`.

    Returns
    -------
    float, ndarray or pandas object
        Price-earnings ratio.

    Raises
    ------
    ValueError
        If ``cost_of_equity <= growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    pe_two_stage : PE of a high-growth firm.
    investval.dcf.ddm_gordon : The underlying valuation model.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "PE ratio for a stable growth firm".

    Examples
    --------
    A firm paying out 60 % of its earnings, growing 3 % a year forever, with
    an 8 % cost of equity:

    >>> from investval.multiples import pe_stable
    >>> round(pe_stable(0.60, 0.08, 0.03), 2)
    12.36
    >>> round(pe_stable(0.60, 0.08, 0.03, forward=True), 2)
    12.0
    """
    p, ke, g = prepare_inputs(
        payout_ratio=payout_ratio, cost_of_equity=cost_of_equity, growth=growth
    )
    mask = _stable_check(ke, g, "cost_of_equity", "growth")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = p / (ke - g) if forward else p * (1.0 + g) / (ke - g)
    return finalize(apply_mask(result, mask))


def pe_two_stage(
    high_growth: FloatLike,
    n_years: FloatLike,
    cost_of_equity: FloatLike,
    stable_growth: FloatLike,
    *,
    payout_ratio: FloatLike,
    stable_payout_ratio: FloatLike | None = None,
    stable_roe: FloatLike | None = None,
    stable_cost_of_equity: FloatLike | None = None,
) -> Any:
    r"""Fundamental PE ratio of a high-growth firm (two-stage model).

    Earnings grow at :math:`g` for :math:`n` years with payout ratio
    :math:`\Pi`, then at :math:`g_n` forever with payout ratio
    :math:`\Pi_n`. Dividing the two-stage dividend discount model by
    current earnings per share gives (ch. 18):

    .. math::

        \frac{P_0}{EPS_0} =
        \frac{\Pi (1 + g)\left[1 - \frac{(1 + g)^n}{(1 + k_{e,hg})^n}\right]}
             {k_{e,hg} - g}
        + \frac{\Pi_n (1 + g)^n (1 + g_n)}{(k_{e,st} - g_n)(1 + k_{e,hg})^n}.

    The PE rises with the payout ratios (equivalently, the returns on
    equity), with growth in either stage when the return on equity exceeds
    the cost of equity, and falls with risk. With FCFE as a share of
    earnings in place of the payout ratio, the formula applies to firms
    that pay out less than they can afford.

    Parameters
    ----------
    high_growth : float, array_like or pandas object
        Growth rate of earnings during the high-growth period; it may
        exceed the cost of equity.
    n_years : float, array_like or pandas object
        Length of the high-growth period in years; 0 gives the stable
        model.
    cost_of_equity : float, array_like or pandas object
        Cost of equity during the high-growth period.
    stable_growth : float, array_like or pandas object
        Growth rate after year *n*, forever; must be below the stable cost
        of equity.
    payout_ratio : float, array_like or pandas object
        Payout ratio during the high-growth period.
    stable_payout_ratio : float, array_like or pandas object, optional
        Payout ratio in stable growth. Give this or ``stable_roe``.
    stable_roe : float, array_like or pandas object, optional
        Return on equity in stable growth; sets the stable payout ratio to
        :math:`1 - g_n / ROE_n`.
    stable_cost_of_equity : float, array_like or pandas object, optional
        Cost of equity in stable growth; defaults to ``cost_of_equity``.

    Returns
    -------
    float, ndarray or pandas object
        Price over current earnings per share.

    Raises
    ------
    ValueError
        If not exactly one of ``stable_payout_ratio`` and ``stable_roe`` is
        given, or (``invalid`` option ``"raise"``) the stable cost of equity
        is not above the stable growth rate, ``n_years`` is negative or a
        rate is at or below -100 %.

    See Also
    --------
    pe_stable : The stable-growth PE.
    investval.dcf.ddm_two_stage : The same model as a valuation with a
        year-by-year projection.

    Notes
    -----
    When the high growth rate equals the cost of equity the first term
    tends to :math:`\Pi \, n`; the function uses this limit.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "PE ratio for a high-growth firm".

    Examples
    --------
    A high-growth firm (book illustration 18.1): 25 % growth and a 20 %
    payout for five years, then 8 % growth and a 50 % payout, with an
    11.5 % cost of equity:

    >>> from investval.multiples import pe_two_stage
    >>> round(
    ...     pe_two_stage(
    ...         0.25, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
    ...     ),
    ...     2,
    ... )
    28.75

    Procter & Gamble in May 2011 (book illustration 18.2), with a 12 %
    return on equity and an 8.5 % cost of equity in stable growth:

    >>> round(
    ...     pe_two_stage(
    ...         0.10,
    ...         5,
    ...         0.08,
    ...         0.03,
    ...         payout_ratio=0.50,
    ...         stable_roe=0.12,
    ...         stable_cost_of_equity=0.085,
    ...     ),
    ...     2,
    ... )
    18.04
    """
    g, n, ke, gn, p, pn, roe_n, ke_st = prepare_inputs(
        high_growth=high_growth,
        n_years=n_years,
        cost_of_equity=cost_of_equity,
        stable_growth=stable_growth,
        payout_ratio=payout_ratio,
        stable_payout_ratio=stable_payout_ratio,
        stable_roe=stable_roe,
        stable_cost_of_equity=stable_cost_of_equity,
    )
    pn = _stable_payout(pn, roe_n, gn)
    if ke_st is None:
        ke_st = ke
    mask = _two_stage_checks(g, n, ke, gn, ke_st, "stable_cost_of_equity")
    result = _two_stage_factor(p, g, n, ke, pn, gn, ke_st)
    result = wrap_like(result, g, n, ke, gn, p, pn, ke_st)
    return finalize(apply_mask(result, mask))


def peg_stable(
    payout_ratio: FloatLike, cost_of_equity: FloatLike, growth: FloatLike
) -> Any:
    r"""Fundamental PEG ratio of a firm in stable growth.

    The stable-growth PE (:func:`pe_stable`) divided by the growth rate in
    percent:

    .. math::

        PEG = \frac{\text{payout ratio} \times (1 + g_n)}{(k_e - g_n) \times 100\, g_n}.

    Parameters
    ----------
    payout_ratio : float, array_like or pandas object
        Payout ratio.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    growth : float, array_like or pandas object
        Stable growth rate; must be positive and below the cost of equity.

    Returns
    -------
    float, ndarray or pandas object
        PEG ratio.

    Raises
    ------
    ValueError
        If ``cost_of_equity <= growth`` or ``growth <= 0`` and the
        ``invalid`` option is ``"raise"``.

    See Also
    --------
    peg_two_stage : PEG of a high-growth firm.
    investval.multiples.peg_ratio : PEG from an observed PE.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "Determinants of the PEG ratio".

    Examples
    --------
    >>> from investval.multiples import peg_stable
    >>> round(peg_stable(0.60, 0.08, 0.03), 2)
    4.12
    """
    p, ke, g = prepare_inputs(
        payout_ratio=payout_ratio, cost_of_equity=cost_of_equity, growth=growth
    )
    return peg_ratio(pe_stable(p, ke, g), g)


def peg_two_stage(
    high_growth: FloatLike,
    n_years: FloatLike,
    cost_of_equity: FloatLike,
    stable_growth: FloatLike,
    *,
    payout_ratio: FloatLike,
    stable_payout_ratio: FloatLike | None = None,
    stable_roe: FloatLike | None = None,
    stable_cost_of_equity: FloatLike | None = None,
) -> Any:
    r"""Fundamental PEG ratio of a high-growth firm (two-stage model).

    The two-stage PE (:func:`pe_two_stage`) divided by the high growth rate
    in percent (ch. 18):

    .. math::

        PEG = \frac{PE}{100\, g}.

    The formula shows why the PEG does not neutralise growth: growth stays
    in the numerator as well, and the PEG first falls and then rises as
    growth increases (a U shape, figure 18.8). It also rises with the
    payout ratio and falls with risk and with interest rates, so firms with
    a low PEG are not necessarily cheap: they may be riskier, pay out less
    or grow much faster or slower than their peers.

    Parameters
    ----------
    high_growth : float, array_like or pandas object
        Expected growth rate of earnings during the high-growth period;
        must be positive.
    n_years : float, array_like or pandas object
        Length of the high-growth period in years.
    cost_of_equity : float, array_like or pandas object
        Cost of equity during the high-growth period.
    stable_growth : float, array_like or pandas object
        Growth rate after year *n*.
    payout_ratio : float, array_like or pandas object
        Payout ratio during the high-growth period.
    stable_payout_ratio : float, array_like or pandas object, optional
        Payout ratio in stable growth. Give this or ``stable_roe``.
    stable_roe : float, array_like or pandas object, optional
        Return on equity in stable growth (payout :math:`1 - g_n / ROE_n`).
    stable_cost_of_equity : float, array_like or pandas object, optional
        Cost of equity in stable growth; defaults to ``cost_of_equity``.

    Returns
    -------
    float, ndarray or pandas object
        PEG ratio.

    Raises
    ------
    ValueError
        As :func:`pe_two_stage`, and if ``high_growth <= 0`` under the
        ``"raise"`` policy.

    See Also
    --------
    pe_two_stage : The PE in the numerator.
    investval.multiples.peg_ratio : PEG from an observed PE.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "Determinants of the PEG ratio".

    Examples
    --------
    The firm of book illustration 18.1 (illustration 18.10):

    >>> from investval.multiples import peg_two_stage
    >>> round(
    ...     peg_two_stage(
    ...         0.25, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
    ...     ),
    ...     2,
    ... )
    1.15
    """
    g, n, ke, gn, p, pn, roe_n, ke_st = prepare_inputs(
        high_growth=high_growth,
        n_years=n_years,
        cost_of_equity=cost_of_equity,
        stable_growth=stable_growth,
        payout_ratio=payout_ratio,
        stable_payout_ratio=stable_payout_ratio,
        stable_roe=stable_roe,
        stable_cost_of_equity=stable_cost_of_equity,
    )
    pe = pe_two_stage(
        g,
        n,
        ke,
        gn,
        payout_ratio=p,
        stable_payout_ratio=pn,
        stable_roe=roe_n,
        stable_cost_of_equity=ke_st,
    )
    return peg_ratio(pe, g)


# ---------------------------------------------------------------------------
# Price to book value (ch. 19)
# ---------------------------------------------------------------------------


def _fundamental_payout(payout_ratio: Any, growth: Any, roe: Any) -> Any:
    """Payout ratio, or :math:`1 - g / ROE` when it is not given."""
    if payout_ratio is not None:
        return payout_ratio
    g, r = prepare(growth, roe)
    mask = domain_check(r <= 0.0, "roe must be positive to derive the payout ratio")
    with np.errstate(divide="ignore", invalid="ignore"):
        return apply_mask(1.0 - g / r, mask)


def pbv_stable(
    roe: FloatLike,
    cost_of_equity: FloatLike,
    growth: FloatLike,
    *,
    payout_ratio: FloatLike | None = None,
    forward: bool = True,
) -> Any:
    r"""Fundamental price-to-book ratio of a firm in stable growth.

    With the return on equity defined as next year's earnings over the
    current book value, :math:`ROE = EPS_1 / BV_0`, the Gordon growth model
    divided by book value gives (ch. 19)

    .. math::

        \frac{P_0}{BV_0} = \frac{ROE \times \text{payout ratio}}{k_e - g_n}
                         = \frac{ROE - g_n}{k_e - g_n},

    the second form when the payout ratio is the one stable growth allows,
    :math:`1 - g_n / ROE`. A firm trades above book value exactly when its
    return on equity exceeds its cost of equity; the spread between the two
    is the main driver of the multiple.

    Parameters
    ----------
    roe : float, array_like or pandas object
        Return on equity: next year's earnings over current book value of
        equity (the book's usual practice of dividing this year's earnings
        by last year's book value gives the same ratio one year earlier).
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    growth : float, array_like or pandas object
        Stable growth rate, forever; must be below the cost of equity.
    payout_ratio : float, array_like or pandas object, optional
        Payout ratio. ``None`` uses :math:`1 - g_n / ROE`.
    forward : bool, default True
        True: ROE on next year's earnings, the book's formula. False: ROE
        on current earnings, :math:`EPS_0 / BV_0`, which adds a factor
        :math:`1 + g_n` (the convention of :func:`pbv_two_stage`).

    Returns
    -------
    float, ndarray or pandas object
        Price over book value of equity.

    Raises
    ------
    ValueError
        If ``cost_of_equity <= growth``, or the payout ratio is derived and
        ``roe <= 0``, under the ``"raise"`` policy.

    See Also
    --------
    pbv_two_stage : PBV of a high-growth firm.
    pe_stable : The same model per unit of earnings.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 19, "PBV ratio for a stable growth firm".

    Examples
    --------
    Vodafone (book illustration 19.1): ROE 8.77 %, payout 55.82 %, growth
    3.88 % and a 9 % cost of equity:

    >>> from investval.multiples import pbv_stable
    >>> round(pbv_stable(0.0877, 0.09, 0.0388, payout_ratio=0.5582), 2)
    0.96

    Jenapharm (illustration 19.2): expected ROE 9 / 58, growth 5 %, cost of
    equity 11.375 %:

    >>> round(pbv_stable(9 / 58, 0.11375, 0.05), 2)
    1.65
    """
    r, ke, g, p = prepare_inputs(
        roe=roe, cost_of_equity=cost_of_equity, growth=growth, payout_ratio=payout_ratio
    )
    payout = _fundamental_payout(p, g, r)
    return _stable_ratio(r, payout, ke, g, forward, "cost_of_equity")


def pbv_two_stage(
    roe: FloatLike,
    high_growth: FloatLike,
    n_years: FloatLike,
    cost_of_equity: FloatLike,
    stable_growth: FloatLike,
    *,
    payout_ratio: FloatLike | None = None,
    stable_payout_ratio: FloatLike | None = None,
    stable_roe: FloatLike | None = None,
    stable_cost_of_equity: FloatLike | None = None,
) -> Any:
    r"""Fundamental price-to-book ratio of a high-growth firm (two-stage model).

    Writing current earnings as :math:`EPS_0 = BV_0 \times ROE` in the
    two-stage dividend discount model gives (ch. 19)

    .. math::

        \frac{P_0}{BV_0} = ROE \left\{
        \frac{\Pi (1 + g)\left[1 - \frac{(1 + g)^n}{(1 + k_{e,hg})^n}\right]}
             {k_{e,hg} - g}
        + \frac{\Pi_n (1 + g)^n (1 + g_n)}{(k_{e,st} - g_n)(1 + k_{e,hg})^n}
        \right\},

    the two-stage PE times the return on equity. The current ROE multiplies
    both terms; the return on equity of the stable period enters only
    through the stable payout ratio :math:`\Pi_n = 1 - g_n / ROE_n`. With
    FCFE as a share of net income (the *potential payout*) in place of the
    payout ratio, the same formula values firms that pay out less than they
    can afford.

    Parameters
    ----------
    roe : float, array_like or pandas object
        Return on equity: current earnings over current book value.
    high_growth : float, array_like or pandas object
        Growth rate of earnings during the high-growth period.
    n_years : float, array_like or pandas object
        Length of the high-growth period in years.
    cost_of_equity : float, array_like or pandas object
        Cost of equity during the high-growth period.
    stable_growth : float, array_like or pandas object
        Growth rate after year *n*; must be below the stable cost of equity.
    payout_ratio : float, array_like or pandas object, optional
        Payout ratio (or FCFE over net income) during high growth. ``None``
        uses :math:`1 - g / ROE`.
    stable_payout_ratio : float, array_like or pandas object, optional
        Payout ratio in stable growth. Give this or ``stable_roe``.
    stable_roe : float, array_like or pandas object, optional
        Return on equity in stable growth; sets the stable payout ratio to
        :math:`1 - g_n / ROE_n`.
    stable_cost_of_equity : float, array_like or pandas object, optional
        Cost of equity in stable growth; defaults to ``cost_of_equity``.

    Returns
    -------
    float, ndarray or pandas object
        Price over current book value of equity.

    Raises
    ------
    ValueError
        As :func:`pe_two_stage`, and if the payout ratio is derived and
        ``roe <= 0`` under the ``"raise"`` policy.

    See Also
    --------
    pbv_stable : The stable-growth PBV.
    pe_two_stage : The same model per unit of earnings.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 19, "PBV ratio for a high-growth firm".

    Examples
    --------
    Book illustration 19.3: a 25 % ROE with 20 % growth for five years (so
    a 20 % payout), then 8 % growth and a 68 % payout, cost of equity
    11.5 %:

    >>> from investval.multiples import pbv_two_stage
    >>> round(pbv_two_stage(0.25, 0.20, 5, 0.115, 0.08, stable_payout_ratio=0.68), 2)
    7.89

    If the ROE falls to 12 % (illustration 19.5), growth falls to
    :math:`0.8 \times 12 \% = 9.6 \%` and the stable payout to
    :math:`1 - 8 / 12`:

    >>> round(pbv_two_stage(0.12, 0.096, 5, 0.115, 0.08, stable_roe=0.12), 2)
    1.25
    """
    r, g, n, ke, gn, p, pn, roe_n, ke_st = prepare_inputs(
        roe=roe,
        high_growth=high_growth,
        n_years=n_years,
        cost_of_equity=cost_of_equity,
        stable_growth=stable_growth,
        payout_ratio=payout_ratio,
        stable_payout_ratio=stable_payout_ratio,
        stable_roe=stable_roe,
        stable_cost_of_equity=stable_cost_of_equity,
    )
    payout = _fundamental_payout(p, g, r)
    stable_payout = _stable_payout(pn, roe_n, gn)
    return _two_stage_multiple(
        r,
        payout,
        g,
        n,
        ke,
        stable_payout,
        gn,
        ke if ke_st is None else ke_st,
        "stable_cost_of_equity",
    )


# ---------------------------------------------------------------------------
# Price to sales and enterprise value to sales (ch. 20)
# ---------------------------------------------------------------------------


def ps_stable(
    net_margin: FloatLike,
    payout_ratio: FloatLike,
    cost_of_equity: FloatLike,
    growth: FloatLike,
    *,
    forward: bool = False,
) -> Any:
    r"""Fundamental price-to-sales ratio of a firm in stable growth.

    With the net margin defined on current figures,
    :math:`EPS_0 / \text{Sales}_0`, the Gordon growth model divided by
    sales gives (ch. 20)

    .. math::

        \frac{P_0}{\text{Sales}_0} =
        \frac{\text{net margin} \times \text{payout ratio} \times (1 + g_n)}
             {k_e - g_n}.

    The multiple rises with the margin, the payout ratio and growth and
    falls with risk; the margin is its companion variable.

    Parameters
    ----------
    net_margin : float, array_like or pandas object
        Net income over revenue.
    payout_ratio : float, array_like or pandas object
        Payout ratio.
    cost_of_equity : float, array_like or pandas object
        Cost of equity.
    growth : float, array_like or pandas object
        Stable growth rate, forever; must be below the cost of equity.
    forward : bool, default False
        False: the book's formula, on current margin and sales. True: price
        over next year's sales (no factor :math:`1 + g_n`).

    Returns
    -------
    float, ndarray or pandas object
        Price (market value of equity) over sales.

    Raises
    ------
    ValueError
        If ``cost_of_equity <= growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    ps_two_stage : PS of a high-growth firm.
    ev_to_sales_stable : The firm-value counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Price-to-sales ratio for a stable firm".

    Examples
    --------
    A 5 % net margin, a 60 % payout, 3 % growth and an 8 % cost of equity:

    >>> from investval.multiples import ps_stable
    >>> round(ps_stable(0.05, 0.60, 0.08, 0.03), 4)
    0.618
    """
    m, p, ke, g = prepare_inputs(
        net_margin=net_margin,
        payout_ratio=payout_ratio,
        cost_of_equity=cost_of_equity,
        growth=growth,
    )
    return _stable_ratio(m, p, ke, g, forward, "cost_of_equity")


def ps_two_stage(
    net_margin: FloatLike,
    high_growth: FloatLike,
    n_years: FloatLike,
    cost_of_equity: FloatLike,
    stable_growth: FloatLike,
    *,
    payout_ratio: FloatLike,
    stable_payout_ratio: FloatLike | None = None,
    stable_roe: FloatLike | None = None,
    stable_cost_of_equity: FloatLike | None = None,
) -> Any:
    r"""Fundamental price-to-sales ratio of a high-growth firm (two-stage model).

    Writing current earnings as :math:`EPS_0 = \text{Sales}_0 \times
    \text{net margin}` in the two-stage dividend discount model gives the
    two-stage PE times the current net margin (ch. 20):

    .. math::

        \frac{P_0}{\text{Sales}_0} = \text{margin} \left\{
        \frac{\Pi (1 + g)\left[1 - \frac{(1 + g)^n}{(1 + k_{e,hg})^n}\right]}
             {k_{e,hg} - g}
        + \frac{\Pi_n (1 + g)^n (1 + g_n)}{(k_{e,st} - g_n)(1 + k_{e,hg})^n}
        \right\}.

    The current margin multiplies both terms; a different margin in stable
    growth matters only through the stable payout ratio (via the stable
    return on equity, margin times sales over book value). A lower margin
    lowers the multiple twice: directly, and through lower growth, since
    growth is retention times margin times sales over book value.

    Parameters
    ----------
    net_margin : float, array_like or pandas object
        Current net income over current revenue.
    high_growth : float, array_like or pandas object
        Growth rate of earnings during the high-growth period.
    n_years : float, array_like or pandas object
        Length of the high-growth period in years.
    cost_of_equity : float, array_like or pandas object
        Cost of equity during the high-growth period.
    stable_growth : float, array_like or pandas object
        Growth rate after year *n*; must be below the stable cost of equity.
    payout_ratio : float, array_like or pandas object
        Payout ratio (or FCFE over earnings) during high growth.
    stable_payout_ratio : float, array_like or pandas object, optional
        Payout ratio in stable growth. Give this or ``stable_roe``.
    stable_roe : float, array_like or pandas object, optional
        Return on equity in stable growth (payout :math:`1 - g_n / ROE_n`).
    stable_cost_of_equity : float, array_like or pandas object, optional
        Cost of equity in stable growth; defaults to ``cost_of_equity``.

    Returns
    -------
    float, ndarray or pandas object
        Price (market value of equity) over current sales.

    Raises
    ------
    ValueError
        As :func:`pe_two_stage`.

    See Also
    --------
    ps_stable : The stable-growth PS.
    ev_to_sales_two_stage : The firm-value counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Price-to-sales ratio for a high-growth firm".

    Examples
    --------
    Book illustration 20.1: a 10 % net margin, 20 % growth and a 20 %
    payout for five years, then 8 % growth and a 50 % payout, cost of
    equity 11.5 %:

    >>> from investval.multiples import ps_two_stage
    >>> round(
    ...     ps_two_stage(
    ...         0.10, 0.20, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
    ...     ),
    ...     2,
    ... )
    2.35

    If the margin halves to 5 % (illustration 20.4), growth falls to 10 %
    and the multiple to:

    >>> round(
    ...     ps_two_stage(
    ...         0.05, 0.10, 5, 0.115, 0.08, payout_ratio=0.20, stable_payout_ratio=0.50
    ...     ),
    ...     2,
    ... )
    0.77
    """
    m, g, n, ke, gn, p, pn, roe_n, ke_st = prepare_inputs(
        net_margin=net_margin,
        high_growth=high_growth,
        n_years=n_years,
        cost_of_equity=cost_of_equity,
        stable_growth=stable_growth,
        payout_ratio=payout_ratio,
        stable_payout_ratio=stable_payout_ratio,
        stable_roe=stable_roe,
        stable_cost_of_equity=stable_cost_of_equity,
    )
    stable_payout = _stable_payout(pn, roe_n, gn)
    return _two_stage_multiple(
        m,
        p,
        g,
        n,
        ke,
        stable_payout,
        gn,
        ke if ke_st is None else ke_st,
        "stable_cost_of_equity",
    )


def ev_to_sales_stable(
    after_tax_operating_margin: FloatLike,
    reinvestment_rate: FloatLike,
    cost_of_capital: FloatLike,
    growth: FloatLike,
    *,
    forward: bool = True,
) -> Any:
    r"""Fundamental enterprise value to sales of a firm in stable growth.

    The stable-growth firm valuation model, :math:`EV_0 = EBIT_1 (1 - t)
    (1 - RIR) / (k_c - g_n)`, divided by sales (ch. 20):

    .. math::

        \frac{EV_0}{\text{Sales}} =
        \frac{\text{after-tax operating margin} \times (1 - RIR)}{k_c - g_n}.

    The multiple rises with the after-tax operating margin (its companion
    variable), falls with the reinvestment rate needed for a given growth
    and with the cost of capital.

    Parameters
    ----------
    after_tax_operating_margin : float, array_like or pandas object
        :math:`EBIT (1 - t) / \text{Sales}`.
    reinvestment_rate : float, array_like or pandas object
        Share of after-tax operating income reinvested; consistent with
        stable growth at :math:`g_n / ROC`
        (:func:`investval.dcf.stable_reinvestment_rate`).
    cost_of_capital : float, array_like or pandas object
        Cost of capital.
    growth : float, array_like or pandas object
        Stable growth rate; must be below the cost of capital.
    forward : bool, default True
        True: the formula as the book prints it, enterprise value over next
        year's sales (the margin applied to next year's operating income).
        False: over current sales, a factor :math:`1 + g_n` higher, the
        convention of :func:`ev_to_sales_two_stage`.

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value over sales.

    Raises
    ------
    ValueError
        If ``cost_of_capital <= growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    ev_to_sales_two_stage : EV/sales of a high-growth firm.
    ps_stable : The equity counterpart.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Determinants of value-to-sales ratios".

    Examples
    --------
    A 12 % after-tax operating margin, a 3.5 % growth rate sustained by a
    12 % return on capital (reinvestment rate 29.17 %), and a 7.74 % cost
    of capital, the stable period of Coca-Cola in illustration 20.3:

    >>> from investval.multiples import ev_to_sales_stable
    >>> round(ev_to_sales_stable(0.12, 0.035 / 0.12, 0.0774, 0.035), 2)
    2.0
    """
    m, rir, kc, g = prepare_inputs(
        after_tax_operating_margin=after_tax_operating_margin,
        reinvestment_rate=reinvestment_rate,
        cost_of_capital=cost_of_capital,
        growth=growth,
    )
    return _stable_ratio(m, 1.0 - rir, kc, g, forward, "cost_of_capital")


def ev_to_sales_two_stage(
    after_tax_operating_margin: FloatLike,
    high_growth: FloatLike,
    n_years: FloatLike,
    cost_of_capital: FloatLike,
    stable_growth: FloatLike,
    *,
    reinvestment_rate: FloatLike,
    stable_reinvestment_rate: FloatLike | None = None,
    stable_roc: FloatLike | None = None,
    stable_cost_of_capital: FloatLike | None = None,
) -> Any:
    r"""Fundamental enterprise value to sales of a high-growth firm (two-stage).

    The two-stage firm valuation model divided by current sales (ch. 20):

    .. math::

        \frac{EV_0}{\text{Sales}_0} = \text{margin} \left\{
        \frac{(1 - RIR)(1 + g)\left[1 - \frac{(1 + g)^n}{(1 + k_{c,hg})^n}
        \right]}{k_{c,hg} - g}
        + \frac{(1 - RIR_n)(1 + g)^n (1 + g_n)}{(k_{c,st} - g_n)(1 + k_{c,hg})^n}
        \right\},

    where the margin is the current after-tax operating margin,
    :math:`EBIT_0 (1 - t) / \text{Sales}_0`, and growth comes from
    reinvestment, :math:`g = RIR \times ROC` with
    :math:`ROC = \text{margin} \times \text{Sales} / \text{invested capital}`.
    As in the book, the current margin multiplies both terms; the stable
    margin and return on capital matter through :math:`RIR_n = g_n / ROC_n`.

    Parameters
    ----------
    after_tax_operating_margin : float, array_like or pandas object
        Current after-tax operating margin.
    high_growth : float, array_like or pandas object
        Growth rate of operating income during the high-growth period.
    n_years : float, array_like or pandas object
        Length of the high-growth period in years.
    cost_of_capital : float, array_like or pandas object
        Cost of capital during the high-growth period.
    stable_growth : float, array_like or pandas object
        Growth rate after year *n*; must be below the stable cost of capital.
    reinvestment_rate : float, array_like or pandas object
        Reinvestment rate during high growth.
    stable_reinvestment_rate : float, array_like or pandas object, optional
        Reinvestment rate in stable growth. Give this or ``stable_roc``.
    stable_roc : float, array_like or pandas object, optional
        Return on capital in stable growth; sets the stable reinvestment
        rate to :math:`g_n / ROC_n`.
    stable_cost_of_capital : float, array_like or pandas object, optional
        Cost of capital in stable growth; defaults to ``cost_of_capital``.

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value over current sales.

    Raises
    ------
    ValueError
        If not exactly one of ``stable_reinvestment_rate`` and
        ``stable_roc`` is given, or (``invalid`` option ``"raise"``) the
        stable cost of capital is not above the stable growth rate,
        ``n_years`` is negative or a rate is at or below -100 %.

    See Also
    --------
    ev_to_sales_stable : The stable-growth EV/sales.
    brand_value : Value of a brand from two EV/sales ratios.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Determinants of value-to-sales ratios".

    Examples
    --------
    Coca-Cola (book illustration 20.3): after-tax operating margin 14.43 %,
    9.6 % growth from a 60 % reinvestment rate for ten years and an 8.03 %
    cost of capital; then 3.5 % growth with a 12 % return on capital and a
    7.74 % cost of capital:

    >>> from investval.multiples import ev_to_sales_two_stage
    >>> round(
    ...     ev_to_sales_two_stage(
    ...         0.1443,
    ...         0.096,
    ...         10,
    ...         0.0803,
    ...         0.035,
    ...         reinvestment_rate=0.60,
    ...         stable_roc=0.12,
    ...         stable_cost_of_capital=0.0774,
    ...     ),
    ...     2,
    ... )
    3.51
    """
    m, g, n, kc, gn, rir, rir_n, roc_n, kc_st = prepare_inputs(
        after_tax_operating_margin=after_tax_operating_margin,
        high_growth=high_growth,
        n_years=n_years,
        cost_of_capital=cost_of_capital,
        stable_growth=stable_growth,
        reinvestment_rate=reinvestment_rate,
        stable_reinvestment_rate=stable_reinvestment_rate,
        stable_roc=stable_roc,
        stable_cost_of_capital=stable_cost_of_capital,
    )
    stable_rir = _stable_reinvestment(rir_n, roc_n, gn)
    return _two_stage_multiple(
        m,
        1.0 - rir,
        g,
        n,
        kc,
        1.0 - stable_rir,
        gn,
        kc if kc_st is None else kc_st,
        "stable_cost_of_capital",
    )


def brand_value(
    revenue: FloatLike, branded_multiple: FloatLike, generic_multiple: FloatLike
) -> Any:
    r"""Value of a brand name from the value-to-sales ratios with and without it.

    A brand lets a firm charge higher prices for the same product, which
    shows up as a higher operating margin (and often a higher return on
    capital). Valuing the firm twice - with its own margin and with the
    margin of a firm selling a generic product - and taking the difference
    measures the brand (ch. 20):

    .. math::

        \text{value of brand} = \left[\left(\frac{V}{S}\right)_b
        - \left(\frac{V}{S}\right)_g\right] \times \text{Sales}.

    Compute the two ratios with :func:`ev_to_sales_two_stage` (or
    :func:`ev_to_sales_stable`), changing only the margin, the return on
    capital and the growth they imply. The book warns against adding a
    brand premium to a discounted cash flow value: the brand is already in
    the margins and the cash flows.

    Parameters
    ----------
    revenue : float, array_like or pandas object
        Revenue of the branded firm.
    branded_multiple : float, array_like or pandas object
        Value to sales with the firm's own margin.
    generic_multiple : float, array_like or pandas object
        Value to sales with a generic competitor's margin.

    Returns
    -------
    float, ndarray or pandas object
        Value of the brand name, in the currency of ``revenue``.

    See Also
    --------
    ev_to_sales_two_stage : The value-to-sales ratios.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 20, "Value of brand name".

    Examples
    --------
    Famous Inc. and NoFrills (book illustration 20.7): a 10 % against a 5 %
    after-tax operating margin with the same sales to capital of 2.5, so
    growth of 20 % against 10 % from an 80 % reinvestment rate; $2.5
    billion of sales:

    >>> from investval.multiples import brand_value, ev_to_sales_two_stage
    >>> famous = ev_to_sales_two_stage(
    ...     0.10,
    ...     0.20,
    ...     5,
    ...     0.115,
    ...     0.08,
    ...     reinvestment_rate=0.8,
    ...     stable_reinvestment_rate=0.5,
    ... )
    >>> generic = ev_to_sales_two_stage(
    ...     0.05,
    ...     0.10,
    ...     5,
    ...     0.115,
    ...     0.08,
    ...     reinvestment_rate=0.8,
    ...     stable_reinvestment_rate=0.5,
    ... )
    >>> round(famous, 2), round(generic, 2), round(brand_value(2500, famous, generic))
    (2.35, 0.77, 3960)
    """
    s, b, g = prepare_inputs(
        revenue=revenue,
        branded_multiple=branded_multiple,
        generic_multiple=generic_multiple,
    )
    return finalize((b - g) * s)


# ---------------------------------------------------------------------------
# Enterprise value to invested capital (ch. 19)
# ---------------------------------------------------------------------------


def _fundamental_reinvestment(reinvestment_rate: Any, growth: Any, roc: Any) -> Any:
    """Reinvestment rate, or :math:`g / ROC` when it is not given."""
    if reinvestment_rate is not None:
        return reinvestment_rate
    return _stable_reinvestment_rate(growth, roc)


def ev_to_invested_capital_stable(
    roc: FloatLike,
    cost_of_capital: FloatLike,
    growth: FloatLike,
    *,
    reinvestment_rate: FloatLike | None = None,
    forward: bool = True,
) -> Any:
    r"""Fundamental enterprise value to invested capital in stable growth.

    With the return on capital defined as next year's after-tax operating
    income over current invested capital (book value of debt and equity
    net of cash), the stable firm valuation model divided by invested
    capital gives (ch. 19)

    .. math::

        \frac{EV_0}{IC_0} = \frac{ROC \times (1 - RIR)}{k_c - g_n}
                          = \frac{ROC - g_n}{k_c - g_n},

    the second form when the reinvestment rate is the one stable growth
    requires, :math:`g_n / ROC`. A firm is worth more than the capital
    invested in it exactly when it earns more than its cost of capital
    (positive excess returns, positive economic value added).

    Parameters
    ----------
    roc : float, array_like or pandas object
        After-tax return on capital.
    cost_of_capital : float, array_like or pandas object
        Cost of capital.
    growth : float, array_like or pandas object
        Stable growth rate; must be below the cost of capital.
    reinvestment_rate : float, array_like or pandas object, optional
        Reinvestment rate; ``None`` uses :math:`g_n / ROC`.
    forward : bool, default True
        True: ROC on next year's operating income, the book's formula.
        False: ROC on current operating income, which adds a factor
        :math:`1 + g_n` (footnote to the book's derivation, and the
        convention of :func:`ev_to_invested_capital_two_stage`).

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value over invested capital.

    Raises
    ------
    ValueError
        If ``cost_of_capital <= growth``, or the reinvestment rate is
        derived and ``roc <= 0``, under the ``"raise"`` policy.

    See Also
    --------
    ev_to_invested_capital_two_stage : The high-growth version.
    tobins_q : Market value over replacement cost.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 19, "Value-to-book ratios".

    Examples
    --------
    A 12 % return on capital, 4 % growth and a 10 % cost of capital:

    >>> from investval.multiples import ev_to_invested_capital_stable
    >>> round(ev_to_invested_capital_stable(0.12, 0.10, 0.04), 4)
    1.3333
    """
    r, kc, g, rir = prepare_inputs(
        roc=roc,
        cost_of_capital=cost_of_capital,
        growth=growth,
        reinvestment_rate=reinvestment_rate,
    )
    rir = _fundamental_reinvestment(rir, g, r)
    return _stable_ratio(r, 1.0 - rir, kc, g, forward, "cost_of_capital")


def ev_to_invested_capital_two_stage(
    roc: FloatLike,
    high_growth: FloatLike,
    n_years: FloatLike,
    cost_of_capital: FloatLike,
    stable_growth: FloatLike,
    *,
    reinvestment_rate: FloatLike | None = None,
    stable_reinvestment_rate: FloatLike | None = None,
    stable_roc: FloatLike | None = None,
    stable_cost_of_capital: FloatLike | None = None,
) -> Any:
    r"""Fundamental enterprise value to invested capital, high-growth firm.

    The two-stage firm valuation model divided by invested capital
    (ch. 19):

    .. math::

        \frac{EV_0}{IC_0} = ROC \left\{
        \frac{(1 - RIR)(1 + g)\left[1 - \frac{(1 + g)^n}{(1 + k_{c,hg})^n}
        \right]}{k_{c,hg} - g}
        + \frac{(1 - RIR_n)(1 + g)^n (1 + g_n)}{(k_{c,st} - g_n)(1 + k_{c,hg})^n}
        \right\},

    with ROC the current after-tax return on capital, which multiplies both
    terms; the stable return on capital enters through
    :math:`RIR_n = g_n / ROC_n`. Multiplied by invested capital it values a
    firm from its return on capital alone, which is how the book values a
    brand by giving a firm a generic competitor's return on capital
    (illustration 20.8).

    Parameters
    ----------
    roc : float, array_like or pandas object
        Current after-tax return on capital.
    high_growth : float, array_like or pandas object
        Growth rate of operating income during the high-growth period.
    n_years : float, array_like or pandas object
        Length of the high-growth period in years.
    cost_of_capital : float, array_like or pandas object
        Cost of capital during the high-growth period.
    stable_growth : float, array_like or pandas object
        Growth rate after year *n*; must be below the stable cost of
        capital.
    reinvestment_rate : float, array_like or pandas object, optional
        Reinvestment rate during high growth; ``None`` uses :math:`g / ROC`.
    stable_reinvestment_rate : float, array_like or pandas object, optional
        Reinvestment rate in stable growth. Give this or ``stable_roc``.
    stable_roc : float, array_like or pandas object, optional
        Return on capital in stable growth (:math:`RIR_n = g_n / ROC_n`).
    stable_cost_of_capital : float, array_like or pandas object, optional
        Cost of capital in stable growth; defaults to ``cost_of_capital``.

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value over current invested capital.

    Raises
    ------
    ValueError
        As :func:`ev_to_sales_two_stage`, and if the reinvestment rate is
        derived and ``roc <= 0``.

    See Also
    --------
    ev_to_invested_capital_stable : The stable-growth version.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 19, "Value-to-book ratios".

    Examples
    --------
    A 15 % return on capital and 12 % growth for ten years with a 10 % cost
    of capital, then 4 % growth, a 12 % return on capital and a 9 % cost of
    capital:

    >>> from investval.multiples import ev_to_invested_capital_two_stage
    >>> round(
    ...     ev_to_invested_capital_two_stage(
    ...         0.15, 0.12, 10, 0.10, 0.04, stable_roc=0.12, stable_cost_of_capital=0.09
    ...     ),
    ...     2,
    ... )
    2.82
    """
    r, g, n, kc, gn, rir, rir_n, roc_n, kc_st = prepare_inputs(
        roc=roc,
        high_growth=high_growth,
        n_years=n_years,
        cost_of_capital=cost_of_capital,
        stable_growth=stable_growth,
        reinvestment_rate=reinvestment_rate,
        stable_reinvestment_rate=stable_reinvestment_rate,
        stable_roc=stable_roc,
        stable_cost_of_capital=stable_cost_of_capital,
    )
    rir = _fundamental_reinvestment(rir, g, r)
    stable_rir = _stable_reinvestment(rir_n, roc_n, gn)
    return _two_stage_multiple(
        r,
        1.0 - rir,
        g,
        n,
        kc,
        1.0 - stable_rir,
        gn,
        kc if kc_st is None else kc_st,
        "stable_cost_of_capital",
    )


# ---------------------------------------------------------------------------
# Enterprise value to operating earnings (ch. 17-18)
# ---------------------------------------------------------------------------


def ev_to_fcff_stable(
    cost_of_capital: FloatLike, growth: FloatLike, *, forward: bool = True
) -> Any:
    r"""Enterprise value over free cash flow to the firm, stable growth.

    .. math::

        \frac{EV_0}{FCFF_1} = \frac{1}{k_c - g_n}.

    Dividing the stable firm valuation model by the free cash flow to the
    firm leaves only the cost of capital and growth (ch. 17-18).

    Parameters
    ----------
    cost_of_capital : float, array_like or pandas object
        Cost of capital.
    growth : float, array_like or pandas object
        Stable growth rate; must be below the cost of capital.
    forward : bool, default True
        True: over next year's FCFF, as in the book. False: over current
        FCFF (a factor :math:`1 + g_n` higher).

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value over FCFF.

    Raises
    ------
    ValueError
        If ``cost_of_capital <= growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    ev_to_after_tax_ebit_stable : Over after-tax operating income.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Analytical tests"; ch. 18, "Value multiples: variants".

    Examples
    --------
    >>> from investval.multiples import ev_to_fcff_stable
    >>> round(ev_to_fcff_stable(0.10, 0.05), 6)
    20.0
    """
    kc, g = prepare_inputs(cost_of_capital=cost_of_capital, growth=growth)
    return _stable_ratio(1.0, 1.0, kc, g, forward, "cost_of_capital")


def ev_to_after_tax_ebit_stable(
    reinvestment_rate: FloatLike,
    cost_of_capital: FloatLike,
    growth: FloatLike,
    *,
    forward: bool = True,
) -> Any:
    r"""Enterprise value over after-tax operating income, stable growth.

    .. math::

        \frac{EV_0}{EBIT_1 (1 - t)} = \frac{1 - RIR}{k_c - g_n}.

    A higher reinvestment rate for the same growth (a lower return on
    capital) lowers the multiple (ch. 18, box "Value multiples: variants").

    Parameters
    ----------
    reinvestment_rate : float, array_like or pandas object
        Share of after-tax operating income reinvested.
    cost_of_capital : float, array_like or pandas object
        Cost of capital.
    growth : float, array_like or pandas object
        Stable growth rate; must be below the cost of capital.
    forward : bool, default True
        True: over next year's after-tax operating income, as in the book.
        False: over the current year's.

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value over after-tax operating income.

    Raises
    ------
    ValueError
        If ``cost_of_capital <= growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    ev_to_ebit_stable : Over pre-tax operating income.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "Value multiples: variants".

    Examples
    --------
    >>> from investval.multiples import ev_to_after_tax_ebit_stable
    >>> round(ev_to_after_tax_ebit_stable(0.40, 0.10, 0.05), 6)
    12.0
    """
    rir, kc, g = prepare_inputs(
        reinvestment_rate=reinvestment_rate,
        cost_of_capital=cost_of_capital,
        growth=growth,
    )
    return _stable_ratio(1.0, 1.0 - rir, kc, g, forward, "cost_of_capital")


def ev_to_ebit_stable(
    tax_rate: FloatLike,
    reinvestment_rate: FloatLike,
    cost_of_capital: FloatLike,
    growth: FloatLike,
    *,
    forward: bool = True,
) -> Any:
    r"""Enterprise value over operating income (EBIT), stable growth.

    .. math::

        \frac{EV_0}{EBIT_1} = \frac{(1 - t)(1 - RIR)}{k_c - g_n}.

    Unlike the after-tax variants, this multiple also falls with the tax
    rate (ch. 18, box "Value multiples: variants").

    Parameters
    ----------
    tax_rate : float, array_like or pandas object
        Tax rate on operating income.
    reinvestment_rate : float, array_like or pandas object
        Share of after-tax operating income reinvested.
    cost_of_capital : float, array_like or pandas object
        Cost of capital.
    growth : float, array_like or pandas object
        Stable growth rate; must be below the cost of capital.
    forward : bool, default True
        True: over next year's EBIT, as in the book. False: over the
        current year's.

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value over EBIT.

    Raises
    ------
    ValueError
        If ``cost_of_capital <= growth`` and the ``invalid`` option is
        ``"raise"``.

    See Also
    --------
    ev_to_ebitda_stable : Over EBITDA.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "Value multiples: variants".

    Examples
    --------
    >>> from investval.multiples import ev_to_ebit_stable
    >>> round(ev_to_ebit_stable(0.40, 0.40, 0.10, 0.05), 6)
    7.2
    """
    t, rir, kc, g = prepare_inputs(
        tax_rate=tax_rate,
        reinvestment_rate=reinvestment_rate,
        cost_of_capital=cost_of_capital,
        growth=growth,
    )
    return _stable_ratio(1.0 - t, 1.0 - rir, kc, g, forward, "cost_of_capital")


def ev_to_ebitda_stable(
    tax_rate: FloatLike,
    depreciation_to_ebitda: FloatLike,
    cost_of_capital: FloatLike,
    growth: FloatLike,
    *,
    reinvestment_to_ebitda: FloatLike | None = None,
    roc: FloatLike | None = None,
    forward: bool = True,
) -> Any:
    r"""Fundamental enterprise value to EBITDA of a firm in stable growth.

    Writing the free cash flow to the firm as
    :math:`EBITDA (1 - t) - DA (1 - t) - \text{reinvestment}` in the stable
    firm valuation model and dividing by EBITDA gives (ch. 18)

    .. math::

        \frac{EV_0}{EBITDA_1} = \frac{(1 - t) - \frac{DA}{EBITDA}(1 - t)
        - \frac{\text{Reinvestment}}{EBITDA}}{k_c - g_n}.

    Five drivers: the tax rate, the share of EBITDA that is depreciation and
    amortisation, the reinvestment needed for growth, the cost of capital
    and growth. When growth comes from a return on capital, reinvestment is
    :math:`(g / ROC)` of after-tax operating income, and the multiple is
    :math:`(1 - t)(1 - DA/EBITDA)(1 - g/ROC) / (k_c - g_n)`.

    Parameters
    ----------
    tax_rate : float, array_like or pandas object
        Tax rate on operating income.
    depreciation_to_ebitda : float, array_like or pandas object
        Depreciation and amortisation over EBITDA.
    cost_of_capital : float, array_like or pandas object
        Cost of capital.
    growth : float, array_like or pandas object
        Stable growth rate; must be below the cost of capital.
    reinvestment_to_ebitda : float, array_like or pandas object, optional
        Net capital expenditure plus the change in working capital, over
        EBITDA (capital expenditure over EBITDA minus depreciation over
        EBITDA plus working capital over EBITDA). Give this or ``roc``.
    roc : float, array_like or pandas object, optional
        After-tax return on capital on new investment; sets reinvestment to
        :math:`(g / ROC)` of after-tax operating income.
    forward : bool, default True
        True: over next year's EBITDA, as the book derives it. False: over
        the current year's (a factor :math:`1 + g_n` higher).

    Returns
    -------
    float, ndarray or pandas object
        Enterprise value over EBITDA.

    Raises
    ------
    ValueError
        If not exactly one of ``reinvestment_to_ebitda`` and ``roc`` is
        given, or (``invalid`` option ``"raise"``) ``cost_of_capital <=
        growth`` or ``roc <= 0``.

    See Also
    --------
    ev_to_ebit_stable : Over EBIT.
    investval.multiples.ev_to_ebitda_cross_holdings : The observed multiple
        of a firm with cross holdings.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 18, "Enterprise value to EBITDA multiple: determinants".

    Examples
    --------
    Castillo Cable (book illustration 18.15): tax rate 36 %, capital
    expenditure 45 % and depreciation 20 % of EBITDA, no working capital,
    5 % growth and a 10 % cost of capital:

    >>> from investval.multiples import ev_to_ebitda_stable
    >>> round(
    ...     ev_to_ebitda_stable(
    ...         0.36, 0.20, 0.10, 0.05, reinvestment_to_ebitda=0.45 - 0.20
    ...     ),
    ...     2,
    ... )
    5.24

    The same multiple from the return on capital that growth implies,
    10.24 %:

    >>> round(ev_to_ebitda_stable(0.36, 0.20, 0.10, 0.05, roc=0.1024), 2)
    5.24
    """
    if (reinvestment_to_ebitda is None) == (roc is None):
        raise ValueError("give exactly one of reinvestment_to_ebitda and roc")
    t, da, kc, g, reinvestment, r = prepare_inputs(
        tax_rate=tax_rate,
        depreciation_to_ebitda=depreciation_to_ebitda,
        cost_of_capital=cost_of_capital,
        growth=growth,
        reinvestment_to_ebitda=reinvestment_to_ebitda,
        roc=roc,
    )
    after_tax_ebit = (1.0 - t) * (1.0 - da)
    if reinvestment is None:
        cash_flow = after_tax_ebit * (1.0 - _stable_reinvestment_rate(g, r))
    else:
        cash_flow = after_tax_ebit - reinvestment
    return _stable_ratio(1.0, cash_flow, kc, g, forward, "cost_of_capital")
