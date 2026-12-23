r"""Binomial option pricing (book chapter 5).

The binomial model values an option by building, at every node of a price
tree, a *replicating portfolio* of :math:`\Delta` units of the underlying
asset and :math:`B` of risk-free borrowing that has the same payoffs as the
option one period later. Working backwards from expiration gives the value
today. Unlike Black-Scholes it handles early exercise directly, which is why
the book prefers it for American options and for real options (ch. 28-30).

Two ways of building the tree are offered:

* :func:`binomial_tree_from_prices` takes the price at every node, as in the
  book's two-period illustration 5.1;
* :func:`binomial_tree` and :func:`binomial_option_value` derive the up and
  down moves from the annualised volatility of the Black-Scholes model
  (:func:`binomial_moves`, the book's "From Black-Scholes to binomial").
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._typing import FloatLike
from .._validation import (
    apply_mask,
    check_option,
    combine_masks,
    domain_check,
    finalize,
    is_pandas,
    prepare,
    wrap_like,
)
from ._pricing import _align_pandas, _discount, _dividend_schedule

__all__ = [
    "BinomialMovesResult",
    "BinomialTreeResult",
    "binomial_moves",
    "binomial_option_value",
    "binomial_tree",
    "binomial_tree_from_prices",
]

_KINDS = ("call", "put")
_STYLES = ("european", "american")
_TREES = ("jarrow-rudd", "cox-ross-rubinstein")
_COMPOUNDING = ("continuous", "discrete")
# Largest log move kept in a tree (exp(700) is close to the float maximum).
_MAX_EXPONENT = 700.0


@dataclass(frozen=True, repr=False)
class BinomialMovesResult(Result):
    """Up and down moves of a binomial tree.

    Attributes
    ----------
    up : float, ndarray or pandas object
        Gross up move per period, :math:`u`: the price is multiplied by
        :math:`u` after an up move.
    down : float, ndarray or pandas object
        Gross down move per period, :math:`d`.
    """

    up: Any
    down: Any


@dataclass(frozen=True, repr=False)
class BinomialTreeResult(Result):
    """Binomial tree of prices, option values and replicating portfolios.

    Every table has one column per time step (``step`` 0 is today) and one
    row per node, labelled by the number of down moves needed to reach it
    (``down_moves`` 0 is the top of the tree), so the tables print like the
    trees in the book. Cells that do not exist at a step are ``nan``.

    Attributes
    ----------
    value : float
        Value of the option today.
    n_steps : int
        Number of periods in the tree.
    dt : float
        Length of one period in years; ``nan`` for a tree given node by
        node.
    up, down : float
        Gross up and down moves per period; ``nan`` for a tree given node by
        node.
    probability : float
        Risk-neutral probability of an up move implied by the replicating
        portfolio; ``nan`` for a tree given node by node, where it differs
        from node to node.
    prices : pandas.DataFrame
        Price of the underlying asset at every node (cum-dividend for
        discrete dividends paid later in the option's life).
    option_values : pandas.DataFrame
        Value of the option at every node, after any early exercise.
    delta : pandas.DataFrame
        Units of the underlying held in the replicating portfolio at every
        node before expiration (negative for puts).
    borrowing : pandas.DataFrame
        Amount borrowed in the replicating portfolio, so that the
        continuation value is ``delta * price - borrowing``; negative values
        mean lending (puts).
    exercise : pandas.DataFrame
        True where the option is exercised: at expiration when it is in the
        money, before expiration when early exercise beats holding
        (American options).
    """

    value: float
    n_steps: int
    dt: float
    up: float
    down: float
    probability: float
    prices: pd.DataFrame
    option_values: pd.DataFrame
    delta: pd.DataFrame
    borrowing: pd.DataFrame
    exercise: pd.DataFrame


def _check_n_steps(n_steps: Any) -> int:
    if isinstance(n_steps, bool) or not isinstance(n_steps, numbers.Integral):
        raise TypeError(f"n_steps must be an integer; got {n_steps!r}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1; got {n_steps}")
    return int(n_steps)


def _moves(sigma: Any, r: Any, y: Any, dt: Any, tree: str) -> tuple[Any, Any]:
    root = sigma * np.sqrt(dt)
    if tree == "jarrow-rudd":
        drift = (r - y - 0.5 * sigma**2) * dt
        return np.exp(drift + root), np.exp(drift - root)
    return np.exp(root), np.exp(-root)


def _growth(rate: Any, dt: Any, compounding: str) -> Any:
    """Growth factor of one unit over ``dt`` years at ``rate``."""
    if compounding == "continuous":
        return np.exp(rate * dt)
    return (1.0 + rate) ** dt


def binomial_moves(
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    dt: FloatLike = 1.0,
    tree: str = "jarrow-rudd",
) -> BinomialMovesResult:
    r"""Up and down moves of a binomial tree from Black-Scholes inputs.

    Converts the annualised standard deviation of the Black-Scholes model
    into the moves of a multiplicative binomial tree with periods of
    ``dt`` years. The book's formula (ch. 5 and ch. 28) is the
    equal-probability tree of Jarrow and Rudd,

    .. math::

        u = e^{\sigma \sqrt{dt} + (r - y - \sigma^2/2)\, dt}, \qquad
        d = e^{-\sigma \sqrt{dt} + (r - y - \sigma^2/2)\, dt};

    ``tree="cox-ross-rubinstein"`` gives the symmetric tree
    :math:`u = e^{\sigma\sqrt{dt}}`, :math:`d = 1/u`.

    Parameters
    ----------
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the underlying,
        :math:`\sigma`.
    riskfree_rate : float, array_like or pandas object
        Annual risk-free rate, :math:`r`.
    dividend_yield : float, array_like or pandas object, default 0.0
        Annual dividend yield or, for real options, cost of delay,
        :math:`y`.
    dt : float, array_like or pandas object, default 1.0
        Length of one period in years (``1 / 12`` for monthly periods). The
        Russian edition calls it "the number of periods in each year" on
        p. 159; p. 1082 gives the correct ``1 / number of periods``.
    tree : {"jarrow-rudd", "cox-ross-rubinstein"}, default "jarrow-rudd"
        Parameterisation of the moves; the book uses Jarrow-Rudd.

    Returns
    -------
    BinomialMovesResult
        ``up`` and ``down``, each the same kind as the inputs.

    Raises
    ------
    ValueError
        If ``tree`` is unknown, or (under the default ``invalid="raise"``
        policy) if the volatility is negative or ``dt`` is not positive.

    See Also
    --------
    binomial_tree : The whole tree built from these moves.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "From Black-Scholes to binomial", and ch. 28, "Option pricing
       models".
    .. [2] R. Jarrow and A. Rudd, *Option Pricing* (Irwin, 1983).

    Examples
    --------
    The book's box: an asset with a 40 % standard deviation, a 5 % riskless
    rate and one-year periods:

    >>> from investval.options import binomial_moves
    >>> moves = binomial_moves(0.40, 0.05, dt=1.0)
    >>> round(moves.up, 4), round(moves.down, 4)
    (1.4477, 0.6505)
    """
    check_option(tree, "tree", _TREES)
    sigma, r, y, step = prepare(volatility, riskfree_rate, dividend_yield, dt)
    mask = combine_masks(
        domain_check(sigma < 0.0, "volatility must be non-negative"),
        domain_check(step <= 0.0, "dt must be positive"),
    )
    with np.errstate(invalid="ignore", over="ignore"):
        up, down = _moves(sigma, r, y, step, tree)
    if tree == "cox-ross-rubinstein":
        # The symmetric moves do not involve r and y; keep their labels.
        up = up + 0.0 * (r + y + step)
        down = down + 0.0 * (r + y + step)
    return BinomialMovesResult(
        up=finalize(apply_mask(up, mask)), down=finalize(apply_mask(down, mask))
    )


def _remaining_dividends_pv(
    r: np.ndarray,
    t: np.ndarray,
    n: int,
    amounts: np.ndarray,
    times: np.ndarray,
    compounding: str,
) -> np.ndarray:
    """PV at every step of the dividends still to be paid before expiry."""
    step_times = t[:, None] * np.arange(n + 1) / n
    pv = np.zeros_like(step_times)
    for amount, tau in zip(amounts, times, strict=True):
        alive = (step_times < tau) & (tau <= t[:, None])
        with np.errstate(over="ignore", invalid="ignore"):
            factor = _discount(r[:, None], tau - step_times, compounding)
        pv += np.where(alive, amount * factor, 0.0)
    return pv


def _intrinsic(prices: np.ndarray, strike: Any, kind: str, cap: Any) -> Any:
    if kind == "call":
        effective = prices if cap is None else np.minimum(prices, cap)
        return np.maximum(effective - strike, 0.0)
    return np.maximum(strike - prices, 0.0)


@dataclass
class _Lattice:
    values: np.ndarray
    up: np.ndarray
    down: np.ndarray
    probability: np.ndarray
    dt: np.ndarray
    tables: dict[str, np.ndarray] | None = None


def _lattice(
    s: np.ndarray,
    k: np.ndarray,
    t: np.ndarray,
    sigma: np.ndarray,
    r: np.ndarray,
    y: np.ndarray,
    n: int,
    *,
    kind: str,
    style: str,
    tree: str,
    compounding: str,
    amounts: np.ndarray,
    times: np.ndarray,
    cap: np.ndarray | None = None,
    keep: bool = False,
) -> _Lattice:
    """Backward induction on 1-D arrays of broadcast inputs."""
    dt = t / n
    up, down = _moves(sigma, r, y, dt, tree)
    growth_r = _growth(r, dt, compounding)
    growth_y = _growth(y, dt, compounding)
    probability = (growth_r / growth_y - down) / (up - down)
    discount = 1.0 / growth_r
    pv_rem = _remaining_dividends_pv(r, t, n, amounts, times, compounding)
    s_star = s - pv_rem[:, 0]
    cap2 = None if cap is None else cap[:, None]

    log_up, log_down = np.log(up)[:, None], np.log(down)[:, None]

    def prices_at(i: int) -> np.ndarray:
        ups = np.arange(i, -1, -1)  # row 0 = top of the tree (no down moves)
        # Log space avoids u**j overflowing in long fine trees; nodes beyond
        # e**700 lie hundreds of standard deviations out and carry no weight.
        exponent = np.minimum(ups * log_up + (i - ups) * log_down, _MAX_EXPONENT)
        return s_star[:, None] * np.exp(exponent) + pv_rem[:, i][:, None]

    prices = prices_at(n)
    values = _intrinsic(prices, k[:, None], kind, cap2)
    tables = None
    if keep:
        shape = (n + 1, n + 1)
        tables = {
            name: np.full(shape, np.nan)
            for name in ("prices", "option_values", "delta", "borrowing")
        }
        tables["exercise"] = np.zeros(shape, dtype=bool)
        tables["prices"][:, n] = prices[0]
        tables["option_values"][:, n] = values[0]
        tables["exercise"][:, n] = values[0] > 0.0
    p = probability[:, None]
    disc = discount[:, None]
    for i in range(n - 1, -1, -1):
        child_prices = prices
        prices = prices_at(i)
        hold = disc * (p * values[:, :-1] + (1.0 - p) * values[:, 1:])
        exercised = np.zeros_like(hold, dtype=bool)
        if style == "american":
            exercise_value = _intrinsic(prices, k[:, None], kind, cap2)
            exercised = exercise_value > hold
            new_values = np.where(exercised, exercise_value, hold)
        else:
            new_values = hold
        if keep:
            assert tables is not None
            spread = child_prices[:, :-1] - child_prices[:, 1:]
            delta = (values[:, :-1] - values[:, 1:]) / (spread * growth_y[:, None])
            tables["prices"][: i + 1, i] = prices[0]
            tables["option_values"][: i + 1, i] = new_values[0]
            tables["delta"][: i + 1, i] = delta[0]
            tables["borrowing"][: i + 1, i] = (delta * prices - hold)[0]
            tables["exercise"][: i + 1, i] = exercised[0]
        values = new_values
    return _Lattice(values[:, 0], up, down, probability, dt, tables)


def _prepare_lattice_inputs(
    underlying: Any,
    strike: Any,
    maturity: Any,
    volatility: Any,
    riskfree_rate: Any,
    dividend_yield: Any,
    *,
    kind: str,
    style: str,
    tree: str,
    compounding: str,
    dividends: Any,
    dividend_times: Any,
) -> tuple[tuple[Any, ...], Any, tuple[np.ndarray, np.ndarray]]:
    check_option(kind, "kind", _KINDS)
    check_option(style, "style", _STYLES)
    check_option(tree, "tree", _TREES)
    check_option(compounding, "compounding", _COMPOUNDING)
    schedule = _dividend_schedule(dividends, dividend_times)
    inputs = prepare(
        *_align_pandas(
            underlying, strike, maturity, volatility, riskfree_rate, dividend_yield
        )
    )
    s, k, t, sigma, _, _ = inputs
    mask = combine_masks(
        domain_check(s < 0.0, "underlying must be non-negative"),
        domain_check(k < 0.0, "strike must be non-negative"),
        domain_check(t <= 0.0, "maturity must be positive"),
        domain_check(sigma <= 0.0, "volatility must be positive"),
    )
    return inputs, mask, schedule


def _run(
    inputs: tuple[Any, ...],
    mask: Any,
    n: int,
    schedule: tuple[np.ndarray, np.ndarray],
    *,
    kind: str,
    style: str,
    tree: str,
    compounding: str,
    cap: Any = None,
    keep: bool = False,
) -> tuple[_Lattice, Any, tuple[int, ...]]:
    arrays = [np.asarray(x, dtype=np.float64) for x in inputs]
    if cap is not None:
        arrays.append(np.asarray(cap, dtype=np.float64))
    arrays = list(np.broadcast_arrays(*arrays))
    shape = arrays[0].shape
    flat = [a.reshape(-1) for a in arrays]
    s, k, t, sigma, r, y = flat[:6]
    flat_cap = flat[6] if cap is not None else None
    amounts, times = schedule
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        lattice = _lattice(
            s,
            k,
            t,
            sigma,
            r,
            y,
            n,
            kind=kind,
            style=style,
            tree=tree,
            compounding=compounding,
            amounts=amounts,
            times=times,
            cap=flat_cap,
            keep=keep,
        )
        pv_dividends = _remaining_dividends_pv(r, t, n, amounts, times, compounding)[
            :, 0
        ]
    finite = np.isfinite(lattice.probability)
    bad_probability = finite & (
        (lattice.probability < 0.0) | (lattice.probability > 1.0)
    )
    bad_dividends = (pv_dividends > 0.0) & (s - pv_dividends <= 0.0)
    mask = combine_masks(
        mask,
        domain_check(
            bad_probability.reshape(shape),
            "risk-neutral probability outside [0, 1]: the up and down moves "
            "admit arbitrage; use more n_steps or the Jarrow-Rudd tree",
        ),
        domain_check(
            bad_dividends.reshape(shape),
            "dividends: their present value must be below the underlying",
        ),
    )
    return lattice, mask, shape


def binomial_option_value(
    underlying: FloatLike,
    strike: FloatLike,
    maturity: FloatLike,
    volatility: FloatLike,
    riskfree_rate: FloatLike,
    dividend_yield: FloatLike = 0.0,
    *,
    n_steps: int,
    kind: str = "call",
    style: str = "european",
    tree: str = "jarrow-rudd",
    compounding: str = "continuous",
    dividends: Sequence[float] | None = None,
    dividend_times: Sequence[float] | None = None,
) -> Any:
    r"""Value of a European or American option in a binomial tree.

    The tree has ``n_steps`` periods of :math:`dt = t / n` years; the moves
    come from :func:`binomial_moves`. At each node the option is worth its
    replicating portfolio, which is the expectation of the next-period
    values under the risk-neutral probability

    .. math::

        p = \frac{g - d}{u - d}, \qquad g = e^{(r - y)\, dt}
        \quad\text{or}\quad g = \left(\frac{1 + r}{1 + y}\right)^{dt},

    discounted at :math:`e^{-r\,dt}` (continuous compounding, the
    Black-Scholes convention) or :math:`(1 + r)^{-dt}` (discrete
    compounding, as in the book's illustrations 5.1 and 29.1). An American
    option is worth the larger of this continuation value and its exercise
    value at every node.

    Discrete cash dividends (the book's "approach 2" to early exercise) use
    the escrowed-dividend tree: the volatility drives the price net of the
    present value of the dividends still to be paid during the option's
    life, and that present value is added back at each node, so the price
    drops by the dividend on its ex-date and early exercise just before an
    ex-dividend date is captured.

    Parameters
    ----------
    underlying : float, array_like or pandas object
        Current value of the underlying asset, :math:`S`; for real options,
        the present value of the project's cash flows.
    strike : float, array_like or pandas object
        Exercise price, :math:`K`.
    maturity : float, array_like or pandas object
        Time to expiration in years, :math:`t`.
    volatility : float, array_like or pandas object
        Annualised standard deviation of the log value of the underlying.
    riskfree_rate : float, array_like or pandas object
        Annual risk-free rate.
    dividend_yield : float, array_like or pandas object, default 0.0
        Continuous (or, with ``compounding="discrete"``, annual) dividend
        yield; for real options, the cost of delay.
    n_steps : int
        Number of periods in the tree. More steps approach the
        Black-Scholes value for European options.
    kind : {"call", "put"}, default "call"
        Option type.
    style : {"european", "american"}, default "european"
        Exercise at expiration only, or at any node.
    tree : {"jarrow-rudd", "cox-ross-rubinstein"}, default "jarrow-rudd"
        Parameterisation of the moves (see :func:`binomial_moves`).
    compounding : {"continuous", "discrete"}, default "continuous"
        How the risk-free rate (and the dividend yield) grow over a period.
    dividends : sequence of float, optional
        Cash dividends per unit of the underlying.
    dividend_times : sequence of float, optional
        Ex-dividend times in years, one per dividend. Dividends after the
        maturity are ignored.

    Returns
    -------
    float, ndarray or pandas object
        Value of the option, the same kind as the inputs.

    Raises
    ------
    TypeError
        If ``n_steps`` is not an integer.
    ValueError
        For unknown option strings, inconsistent dividend sequences, and
        (under the default ``invalid="raise"`` policy) a negative
        underlying or strike, a non-positive maturity or volatility,
        dividends worth more than the underlying, or moves that imply a
        risk-neutral probability outside [0, 1].

    See Also
    --------
    binomial_tree : The same valuation with all node values.
    binomial_moves : The up and down moves.
    black_scholes_call : The continuous-time limit for European calls.

    Notes
    -----
    The Jarrow-Rudd moves include the drift :math:`r - y - \sigma^2/2`, so
    the risk-neutral probability is close to, but not exactly, one half.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "The binomial model" and "Early exercise"; ch. 28, "Option
       pricing models".
    .. [2] J. Cox, S. Ross and M. Rubinstein, "Option pricing: a simplified
       approach", *Journal of Financial Economics* 7(3), 1979.

    Examples
    --------
    Ambev's option to expand (book illustration 29.1): the US expansion is
    worth $750 million today, costs $1 billion, the decision can wait five
    years, the standard deviation is 35 % and the riskless rate 5 %. With
    one-year periods and the book's discrete-rate replication:

    >>> from investval.options import binomial_option_value
    >>> round(
    ...     binomial_option_value(
    ...         750.0, 1000.0, 5.0, 0.35, 0.05, n_steps=5, compounding="discrete"
    ...     ),
    ...     1,
    ... )
    202.5

    An American put is worth more than its European twin:

    >>> european = binomial_option_value(
    ...     40.0, 45.0, 2.0, 0.3, 0.08, n_steps=300, kind="put"
    ... )
    >>> american = binomial_option_value(
    ...     40.0, 45.0, 2.0, 0.3, 0.08, n_steps=300, kind="put", style="american"
    ... )
    >>> bool(american > european)
    True
    """
    n = _check_n_steps(n_steps)
    inputs, mask, schedule = _prepare_lattice_inputs(
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        kind=kind,
        style=style,
        tree=tree,
        compounding=compounding,
        dividends=dividends,
        dividend_times=dividend_times,
    )
    lattice, mask, shape = _run(
        inputs,
        mask,
        n,
        schedule,
        kind=kind,
        style=style,
        tree=tree,
        compounding=compounding,
    )
    value = wrap_like(lattice.values.reshape(shape), *inputs)
    return finalize(apply_mask(value, mask))


def _tables(raw: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    n1 = raw["prices"].shape[0]
    index = pd.RangeIndex(n1, name="down_moves")
    columns = pd.RangeIndex(n1, name="step")
    out = {}
    for name, data in raw.items():
        frame = pd.DataFrame(data, index=index, columns=columns)
        if name in ("delta", "borrowing"):  # no portfolio at expiration
            frame = frame.iloc[:-1, :-1]
        out[name] = frame
    return out


def binomial_tree(
    underlying: float,
    strike: float,
    maturity: float,
    volatility: float,
    riskfree_rate: float,
    dividend_yield: float = 0.0,
    *,
    n_steps: int,
    kind: str = "call",
    style: str = "european",
    tree: str = "jarrow-rudd",
    compounding: str = "continuous",
    dividends: Sequence[float] | None = None,
    dividend_times: Sequence[float] | None = None,
) -> BinomialTreeResult:
    """Binomial tree with prices, option values and replicating portfolios.

    The same valuation as :func:`binomial_option_value` for one option,
    returning every node so the tree can be inspected or printed like the
    trees of the book.

    Parameters
    ----------
    underlying : float
        Current value of the underlying asset.
    strike : float
        Exercise price.
    maturity : float
        Time to expiration in years.
    volatility : float
        Annualised standard deviation of the log value of the underlying.
    riskfree_rate : float
        Annual risk-free rate.
    dividend_yield : float, default 0.0
        Dividend yield or, for real options, cost of delay.
    n_steps : int
        Number of periods.
    kind : {"call", "put"}, default "call"
        Option type.
    style : {"european", "american"}, default "european"
        Exercise at expiration only, or at any node.
    tree : {"jarrow-rudd", "cox-ross-rubinstein"}, default "jarrow-rudd"
        Parameterisation of the moves.
    compounding : {"continuous", "discrete"}, default "continuous"
        How the risk-free rate grows over a period.
    dividends : sequence of float, optional
        Cash dividends per unit of the underlying.
    dividend_times : sequence of float, optional
        Ex-dividend times in years.

    Returns
    -------
    BinomialTreeResult
        Value, moves, risk-neutral probability and the node tables.

    Raises
    ------
    ValueError
        If an input is not a scalar, and in the cases listed for
        :func:`binomial_option_value`.

    See Also
    --------
    binomial_option_value : Vectorised values only.
    binomial_tree_from_prices : A tree given node by node.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "The binomial model", and ch. 28, figure 28.2.

    Examples
    --------
    The option to delay of book illustration 28.1 in binomial form
    (figure 28.2): present value $33.5 million, standard deviation 42 %,
    riskless rate 5 %, cost of delay 20 %, five one-year periods:

    >>> from investval.options import binomial_tree
    >>> res = binomial_tree(33.5, 50.0, 5.0, 0.42, 0.05, 0.20, n_steps=5)
    >>> res.prices.round(2).iloc[:3, :3]
    step           0      1      2
    down_moves
    0           33.5  40.18  48.19
    1            NaN  17.35  20.80
    2            NaN    NaN   8.98
    """
    for name, x in (
        ("underlying", underlying),
        ("strike", strike),
        ("maturity", maturity),
        ("volatility", volatility),
        ("riskfree_rate", riskfree_rate),
        ("dividend_yield", dividend_yield),
    ):
        if is_pandas(x) or np.ndim(x) != 0:
            raise ValueError(
                f"binomial_tree takes scalar inputs; {name} is not a scalar "
                "(use binomial_option_value for arrays)"
            )
    n = _check_n_steps(n_steps)
    inputs, mask, schedule = _prepare_lattice_inputs(
        underlying,
        strike,
        maturity,
        volatility,
        riskfree_rate,
        dividend_yield,
        kind=kind,
        style=style,
        tree=tree,
        compounding=compounding,
        dividends=dividends,
        dividend_times=dividend_times,
    )
    lattice, mask, _ = _run(
        inputs,
        mask,
        n,
        schedule,
        kind=kind,
        style=style,
        tree=tree,
        compounding=compounding,
        keep=True,
    )
    value = finalize(apply_mask(lattice.values.reshape(()), mask))
    assert lattice.tables is not None
    raw = lattice.tables
    scalars = [lattice.dt[0], lattice.up[0], lattice.down[0], lattice.probability[0]]
    if mask is not None and bool(np.any(mask)):
        # Invalid inputs under the "warn"/"nan" policy: show no numbers.
        raw = {
            name: np.zeros_like(table) if name == "exercise" else table * np.nan
            for name, table in raw.items()
        }
        scalars = [np.nan] * 4
    return BinomialTreeResult(
        value=float(value),
        n_steps=n,
        dt=float(scalars[0]),
        up=float(scalars[1]),
        down=float(scalars[2]),
        probability=float(scalars[3]),
        **_tables(raw),
    )


def binomial_tree_from_prices(
    prices: Sequence[Sequence[float]],
    strike: float,
    rate: float,
    *,
    kind: str = "call",
    style: str = "european",
) -> BinomialTreeResult:
    r"""Value an option on a binomial tree given node by node.

    At each node the option is replicated with :math:`\Delta` units of the
    underlying and borrowing :math:`B` (ch. 5):

    .. math::

        \Delta = \frac{C_u - C_d}{S_u - S_d}, \qquad
        B = \frac{\Delta S_u - C_u}{1 + r}, \qquad
        C = \Delta S - B,

    working backwards from expiration. The tree must recombine: the node
    reached by an up move and then a down move is the node reached by a
    down move and then an up move.

    Parameters
    ----------
    prices : sequence of sequences of float
        Price of the underlying at every node, one sequence per period:
        ``prices[i]`` holds the ``i + 1`` prices after ``i`` periods,
        ordered from the top of the tree (all up moves) to the bottom, as
        printed in the book.
    strike : float
        Exercise price.
    rate : float
        Risk-free rate per period, compounded once per period.
    kind : {"call", "put"}, default "call"
        Option type.
    style : {"european", "american"}, default "european"
        Exercise at expiration only, or at any node.

    Returns
    -------
    BinomialTreeResult
        Value and node tables; ``dt``, ``up``, ``down`` and ``probability``
        are ``nan`` because they vary from node to node.

    Raises
    ------
    ValueError
        If ``prices`` does not have ``i + 1`` prices at level ``i``, for
        unknown option strings, and (under the default ``invalid="raise"``
        policy) if a node admits arbitrage (the riskless return is not
        between the down and up returns) or a price is negative.

    See Also
    --------
    binomial_tree : Moves derived from a volatility.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 5, "The binomial model", illustration 5.1.

    Examples
    --------
    Book illustration 5.1: a $50 stock that moves to $70 or $35 and then to
    $100, $50 or $25; a two-period call with a $50 strike; 11 % a period:

    >>> from investval.options import binomial_tree_from_prices
    >>> res = binomial_tree_from_prices(
    ...     [[50.0], [70.0, 35.0], [100.0, 50.0, 25.0]], 50.0, 0.11
    ... )
    >>> print(round(res.delta.loc[0, 0], 4), round(res.borrowing.loc[0, 0], 2))
    0.713 22.48
    >>> round(res.value, 2)
    13.17

    The book rounds the call at the $70 node to $25 and the borrowing to
    $22.50, which gives its $13.21.
    """
    check_option(kind, "kind", _KINDS)
    check_option(style, "style", _STYLES)
    levels = [np.atleast_1d(np.asarray(level, dtype=np.float64)) for level in prices]
    if not levels:
        raise ValueError("prices must contain at least two levels")
    for i, level in enumerate(levels):
        if level.ndim != 1 or level.size != i + 1:
            raise ValueError(
                f"level {i} of prices must hold {i + 1} prices; got {level.size}"
            )
    n = len(levels) - 1
    if n < 1:
        raise ValueError("prices must contain at least two levels")
    k = float(strike)
    growth = 1.0 + float(rate)
    shape = (n + 1, n + 1)
    tables = {
        name: np.full(shape, np.nan)
        for name in ("prices", "option_values", "delta", "borrowing")
    }
    tables["exercise"] = np.zeros(shape, dtype=bool)
    negative = any(bool(np.any(level < 0.0)) for level in levels)
    arbitrage = False
    values = _intrinsic(levels[n], k, kind, None)
    tables["prices"][:, n] = levels[n]
    tables["option_values"][:, n] = values
    tables["exercise"][:, n] = values > 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(n - 1, -1, -1):
            s, s_up, s_down = levels[i], levels[i + 1][:-1], levels[i + 1][1:]
            # Where both successors coincide the node is riskless: it must
            # earn the riskless rate, and the option needs no shares.
            riskless = s_up == s_down
            probability = np.where(
                riskless, 0.5, (growth * s - s_down) / (s_up - s_down)
            )
            arbitrage |= bool(
                np.any(~((probability >= 0.0) & (probability <= 1.0)))
                or np.any(riskless & ~np.isclose(growth * s, s_up))
            )
            hold = (
                probability * values[:-1] + (1.0 - probability) * values[1:]
            ) / growth
            delta = np.where(
                riskless, 0.0, (values[:-1] - values[1:]) / (s_up - s_down)
            )
            exercised = np.zeros_like(hold, dtype=bool)
            if style == "american":
                exercise_value = _intrinsic(s, k, kind, None)
                exercised = exercise_value > hold
                new_values = np.where(exercised, exercise_value, hold)
            else:
                new_values = hold
            tables["prices"][: i + 1, i] = s
            tables["option_values"][: i + 1, i] = new_values
            tables["delta"][: i + 1, i] = delta
            tables["borrowing"][: i + 1, i] = delta * s - hold
            tables["exercise"][: i + 1, i] = exercised
            values = new_values
    mask = combine_masks(
        domain_check(negative, "prices must be non-negative"),
        domain_check(
            arbitrage,
            "the tree admits arbitrage: at some node the riskless return is "
            "not between the down and up returns",
        ),
    )
    value = float(apply_mask(np.float64(values[0]), mask))
    return BinomialTreeResult(
        value=value,
        n_steps=n,
        dt=float("nan"),
        up=float("nan"),
        down=float("nan"),
        probability=float("nan"),
        **_tables(tables),
    )
