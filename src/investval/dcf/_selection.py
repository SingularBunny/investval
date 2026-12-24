"""Choosing the valuation approach and model (book chapter 34).

The problem in valuation is not a shortage of models but a surplus of them,
and choosing the right one matters as much as knowing how to use it. The
book's closing chapter reviews the four approaches it covers (figure 34.1):

* **asset-based valuation**: what the assets would fetch if liquidated
  today, or what it would cost to replace them;
* **discounted cash flow (DCF) valuation**: dividends or free cash flows to
  equity discounted at the cost of equity, or free cash flows to the firm
  discounted at the cost of capital (or the adjusted present value), with
  stable, two-stage or three-stage (n-stage) growth and current or
  normalized earnings;
* **relative valuation**: multiples of earnings, book value or revenue of
  comparable firms in the sector or the whole market;
* **contingent claim (option pricing) models**: the options to delay
  (patents, undeveloped reserves), to expand (young firms, undeveloped land)
  and to liquidate (equity in troubled firms).

:func:`choose_approach` weighs the characteristics of the asset (are its
assets marketable, does it generate cash flows, is it unique?) and of the
analyst (horizon, reason for the valuation, beliefs about markets), as in
figures 34.2-34.7. :func:`choose_dcf_model` walks the decision tree of
figure 34.8: which cash flows to discount, which earnings to start from and
which growth pattern to assume. :func:`choose_multiple` picks the multiple
(table 34.1, or the highest R-squared of sector regressions) and the
comparables. :func:`choose_management_case` answers whether to value the
firm as it is run or under optimal management, and :func:`valuation_signal`
reads a DCF and a relative valuation together, as in the book's Amazon
example.

Each function returns a frozen result with the recommendation and its
``reasons``: one sentence per rule that fired, citing the figure, table or
page. Recommended investval functions are given as public paths (for
example ``"investval.dcf.fcff_two_stage"``). Page numbers are those of the
Russian edition (Альпина Паблишер, 2025); figure and table numbers are the
same in the original.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 34,
   "Overview and conclusion".
"""

from __future__ import annotations

import html
import math
import numbers
import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import pandas as pd

from .._results import Result
from .._validation import check_option

__all__ = [
    "ApproachChoiceResult",
    "DCFModelChoiceResult",
    "ManagementCaseResult",
    "MultipleChoiceResult",
    "ValuationSignalResult",
    "choose_approach",
    "choose_dcf_model",
    "choose_management_case",
    "choose_multiple",
    "valuation_signal",
]

#: Approaches in the order that breaks ties between equal votes: discounted
#: cash flow, relative valuation, option pricing (contingent claims) and
#: asset-based valuation (liquidation or replacement value).
APPROACHES = ("dcf", "relative", "option_pricing", "liquidation")

#: Excess of growth over the nominal growth of the economy up to which growth
#: counts as moderate. The book's rule of thumb is growth "within 8-10 %" of
#: the economy's growth rate (ch. 34, "Growth patterns", p. 1272 of the
#: Russian edition), read as percentage points; the default takes the upper
#: end.
MODERATE_GROWTH_MARGIN = 0.10

#: Most widely used multiples by sector and the book's reasons for them:
#: table 34.1, p. 1278 of the Russian edition (ch. 34, "Choosing the right
#: relative valuation model"). ``alternative`` is the other multiple the table
#: names; for retail it is the one to use when leverage differs across firms.
#: EV/EBITDA and EV/Sales are the table's V/EBITDA and VS (value of the firm).
SECTOR_MULTIPLES = pd.DataFrame(
    {
        "description": [
            "cyclical manufacturing firms",
            "high-tech, high-growth firms",
            "high-growth firms with negative earnings",
            "infrastructure firms",
            "real estate investment trusts (REIT)",
            "financial service firms",
            "retailers",
        ],
        "multiple": ["PE", "PEG", "PS", "EV/EBITDA", "P/CF", "PBV", "PS"],
        "alternative": ["relative PE", "", "EV/Sales", "", "", "", "EV/Sales"],
        "rationale": [
            "it is often computed with normalized earnings",
            "big differences in growth across firms make PE ratios hard to compare",
            "it assumes that future margins will be positive",
            "firms in the sector have losses in early years, and reported "
            "earnings vary with the depreciation method",
            "restrictions on investment policy and large depreciation charges "
            "make cash flows a better measure than equity earnings",
            "book value is often marked to market",
            "PS if leverage is similar across firms, EV/Sales if it differs",
        ],
    },
    index=pd.Index(
        [
            "cyclical",
            "high_tech_growth",
            "high_growth_negative_earnings",
            "infrastructure",
            "reit",
            "financial_services",
            "retail",
        ],
        name="sector",
    ),
)

# Slack in comparisons of growth rates, so that growth exactly at the edge of
# the moderate band (0.14 - 0.04 = 0.10000000000000002) counts as moderate.
_TOLERANCE = 1e-12

# Figures 34.2-34.7 (pp. 1264-1268 of the Russian edition): for each factor,
# answer -> (approaches it points to, reason).
_FACTORS: dict[str, dict[Any, tuple[tuple[str, ...], str]]] = {
    "separable_assets": {
        True: (
            ("liquidation",),
            "The assets are separable and marketable (those of mature firms, "
            "a real estate company whose properties can be sold one by one, a "
            "closed-end fund), so they can be valued at what they would "
            "fetch: liquidation or replacement value (fig. 34.2, p. 1264).",
        ),
        False: (
            ("dcf", "relative", "option_pricing"),
            "The assets are linked and hard to sell separately (a brand shared "
            "by several businesses, the growth assets of a growing firm), so "
            "liquidation and replacement value say little about their worth: "
            "use another approach (fig. 34.2, p. 1264).",
        ),
    },
    "cash_flows": {
        "current": (
            ("dcf", "relative"),
            "The asset generates cash flows now or soon, as most publicly "
            "traded firms do (young firms with negative cash flows included), "
            "so discounted cash flow or relative valuation models apply "
            "(fig. 34.3, pp. 1264-1265).",
        ),
        "contingent": (
            ("option_pricing",),
            "The asset generates cash flows only if a contingency occurs (a "
            "drug patent, a promising technology, undeveloped reserves or "
            "land): value it with option pricing models, since probability-"
            "weighted discounted cash flows risk undervaluing it (fig. 34.3, "
            "pp. 1264-1265).",
        ),
        "none": (
            ("relative",),
            "The asset will never generate cash flows (an owner-occupied home, "
            "a baseball card collection, art), so it can be valued only with "
            "relative valuation models (fig. 34.3, pp. 1264-1265).",
        ),
    },
    "unique": {
        True: (
            ("dcf", "option_pricing"),
            "The asset or firm is unique and has no close comparables, so "
            "discounted cash flow or option pricing models give much better "
            "estimates of value (fig. 34.4, pp. 1265-1266).",
        ),
        False: (
            ("relative",),
            "The asset belongs to a large group of similar assets with market "
            "prices, which makes comparables easy to find and differences easy "
            "to control for: relative valuation (fig. 34.4, pp. 1265-1266).",
        ),
    },
    "horizon": {
        "very_short": (
            ("liquidation",),
            "A very short horizon assumes the firm stops operating now: "
            "liquidation value (fig. 34.5, p. 1266).",
        ),
        "short": (
            ("relative",),
            "A short horizon, as in equity research and portfolio management, "
            "favours relative valuation (fig. 34.5, p. 1266).",
        ),
        "medium": (
            ("relative", "option_pricing"),
            "A medium horizon lies between liquidation now and a going concern "
            "that lasts forever, where relative valuation and option pricing "
            "models stand (fig. 34.5, p. 1266).",
        ),
        "long": (
            ("dcf",),
            "A long horizon, as when a firm is valued for an acquisition, "
            "treats the firm as a going concern that lasts forever: discounted "
            "cash flow valuation (fig. 34.5, p. 1266).",
        ),
    },
    "purpose": {
        "relative": (
            ("relative",),
            "An analyst who is market-neutral and judged on a relative basis, "
            "like a steel analyst who must find the most under- and "
            "overvalued firms of the sector, is served by multiples "
            "(fig. 34.6, p. 1267).",
        ),
        "intrinsic": (
            ("dcf", "option_pricing"),
            "An investor who can take a view on the market and is judged on an "
            "absolute basis, like an individual saving for retirement or the "
            "buyer of a private business, needs intrinsic value: discounted "
            "cash flow or option pricing models (fig. 34.6, p. 1267).",
        ),
    },
    "market_view": {
        "right_on_average": (
            ("relative",),
            "Relative valuation assumes that markets are right on average and "
            "err only on individual assets (fig. 34.7, pp. 1267-1268).",
        ),
        "assets_diverge": (
            ("liquidation",),
            "Asset-based valuation assumes that the markets for real and "
            "financial assets can diverge and that the gap can be exploited "
            "(fig. 34.7, pp. 1267-1268).",
        ),
        "corrects": (
            ("dcf", "option_pricing"),
            "Discounted cash flow valuation assumes that prices stray from "
            "value and correct over long periods, and option pricing that "
            "markets misprice the flexibility of firms (fig. 34.7, "
            "pp. 1267-1268).",
        ),
    },
}

_HARD_RULES = {
    "contingent": (
        "option_pricing",
        "Hard rule: assets with contingent cash flows are valued with option "
        "pricing models whatever the other answers (p. 1265)",
    ),
    "none": (
        "relative",
        "Hard rule: only relative valuation can value an asset that never "
        "generates cash flows, whatever the other answers (p. 1265)",
    ),
}

_OPTION_CAUTIONS = (
    "Use option pricing sparingly, where it makes the biggest difference (small "
    "firms that get most of their value from option-like assets); remember "
    "that an opportunity is an option only when the firm has some exclusivity, "
    "from legal protection or a significant competitive advantage; and do not "
    "count an option twice by adding its value to a discounted cash flow "
    "valuation whose growth already reflects it (p. 1280)."
)

# Investval entry points of each approach (public paths). The relative
# valuation package (chapters 17-20) is not public yet: name the chapters.
_APPROACH_FUNCTIONS = {
    "dcf": (
        "investval.dcf.choose_dcf_model",
        "investval.dcf.ddm_gordon",
        "investval.dcf.ddm_two_stage",
        "investval.dcf.ddm_three_stage",
        "investval.dcf.ddm_n_stage",
        "investval.dcf.fcfe_stable",
        "investval.dcf.fcfe_two_stage",
        "investval.dcf.fcfe_three_stage",
        "investval.dcf.fcfe_n_stage",
        "investval.dcf.fcff_stable",
        "investval.dcf.fcff_two_stage",
        "investval.dcf.fcff_three_stage",
        "investval.dcf.fcff_n_stage",
        "investval.dcf.apv",
    ),
    "relative": (
        "investval.dcf.choose_multiple",
        "relative valuation (chapters 17-20)",
    ),
    "option_pricing": (
        "investval.options.option_to_delay",
        "investval.options.option_to_expand",
        "investval.options.equity_as_call",
    ),
    "liquidation": (
        "investval.dcf.liquidation_value_book",
        "investval.dcf.liquidation_value_cash_flows",
    ),
}

# Model of each cash flow and growth pattern (figure 34.8).
_DCF_FUNCTIONS = {
    ("dividends", "stable"): "investval.dcf.ddm_gordon",
    ("dividends", "two_stage"): "investval.dcf.ddm_two_stage",
    ("dividends", "three_stage"): "investval.dcf.ddm_three_stage",
    ("fcfe", "stable"): "investval.dcf.fcfe_stable",
    ("fcfe", "two_stage"): "investval.dcf.fcfe_two_stage",
    ("fcfe", "three_stage"): "investval.dcf.fcfe_three_stage",
    ("fcff", "stable"): "investval.dcf.fcff_stable",
    ("fcff", "two_stage"): "investval.dcf.fcff_two_stage",
    ("fcff", "three_stage"): "investval.dcf.fcff_three_stage",
}
_N_STAGE_FUNCTIONS = {
    "dividends": "investval.dcf.ddm_n_stage",
    "fcfe": "investval.dcf.fcfe_n_stage",
    "fcff": "investval.dcf.fcff_n_stage",
}

_COMPARABLES_REASONS = {
    "sector": (
        "Comparables from the same sector answer whether the firm is cheap or "
        "expensive given how the market prices its peers; keep the group "
        "narrow when adjusting for differences subjectively and broad when "
        "controlling for them statistically, as with a regression (p. 1278)."
    ),
    "market": (
        "Comparing the firm with the whole market finds under- or overvalued "
        "stocks across sectors: a firm can be cheap relative to its sector but "
        "expensive relative to the market when the whole sector is mispriced "
        "(pp. 1278-1279)."
    ),
}

_MANAGEMENT_REASONS = {
    "acquirer": (
        "optimal",
        "An acquirer that intends to change how the firm is run should value it "
        "under optimal management; whether it pays that value depends on its "
        "bargaining power and on how long the change will take (box, p. 1275).",
    ),
    "small_investor": (
        "status_quo",
        "A small investor cannot replace management, and where removing "
        "incumbent managers is difficult the firm should be valued with "
        "existing management (box, p. 1275).",
    ),
    "institutional": (
        "between",
        "An institutional investor lies between the two extremes: it may not "
        "intend to take over the firm, but it can help bring the change in "
        "management about (box, p. 1275).",
    ),
}

_STRONG_GOVERNANCE_REASON = (
    "A small investor cannot replace management, but with strong corporate "
    "governance (hostile takeovers common, bad managers replaced quickly) "
    "value can be expected to move quickly to its optimal level, so a premium "
    "for the chance of a change may be paid (box, p. 1275)."
)


def _flag(value: Any, name: str, *, optional: bool = False) -> bool | None:
    """Return a yes/no answer as a bool (or None if ``optional``) or raise.

    ``check_option`` would accept 1 and 0, since ``1 == True``.
    """
    if value is None and optional:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    allowed = (True, False, None) if optional else (True, False)
    raise ValueError(f"{name} must be one of {allowed!r}; got {value!r}")


def _real(value: Any, name: str) -> float:
    """Return ``value`` as a finite Python float or raise."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {number!r}")
    return number


def _percent(x: float) -> str:
    return f"{100.0 * x:.4g} %"


def _points(x: float) -> str:
    return f"{100.0 * x:.4g} percentage points"


def _amount(x: float) -> str:
    return f"{x:,.6g}"


# A citation such as "fig. 34.8" or "pp. 1268-1269" stays on one line.
_CITATION = re.compile(r"\b(fig|pp|p)\. ")


def _wrap(text: str) -> str:
    """Wrap one list item of a summary at 79 characters."""
    protected = _CITATION.sub(lambda m: m.group(0)[:-1] + "\0", text)
    wrapped = textwrap.fill(
        protected,
        width=79,
        initial_indent="- ",
        subsequent_indent="  ",
        break_long_words=False,
        break_on_hyphens=False,
    )
    return wrapped.replace("\0", " ")


@dataclass(frozen=True, repr=False)
class _ChoiceResult(Result):
    """Result whose tuple fields (reasons, alternatives) are shown in reports."""

    def summary(self) -> str:
        """Return a plain-text report: scalar fields, tables, then the lists.

        Returns
        -------
        str
            The report of :meth:`investval._results.Result.summary` followed
            by each non-empty tuple field (alternatives, reasons, functions),
            one item per line.
        """
        lines = [super().summary()]
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, tuple) or not value:
                continue
            lines.extend(["", f"{field.name}:"])
            lines.extend(_wrap(str(item)) for item in value)
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        parts = [super()._repr_html_()]
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, tuple) or not value:
                continue
            items = "".join(f"<li>{html.escape(str(item))}</li>" for item in value)
            parts.append(f"<p><code>{field.name}</code></p><ul>{items}</ul>")
        return "\n".join(parts)


@dataclass(frozen=True, repr=False)
class ApproachChoiceResult(_ChoiceResult):
    """Recommended valuation approach and the votes behind it.

    Attributes
    ----------
    approach : str
        Recommended approach: ``"dcf"``, ``"relative"``, ``"option_pricing"``
        or ``"liquidation"`` (asset-based: liquidation or replacement value).
    alternatives : tuple of str
        The other approaches with at least one vote, most votes first (ties
        in the order of ``APPROACHES``); empty when only relative valuation
        can value the asset.
    votes : pandas.Series
        Number of factors, out of six, pointing to each approach, indexed by
        approach in the order of ``APPROACHES``.
    reasons : tuple of str
        One sentence per factor and rule that fired, citing the figure and
        page.
    functions : tuple of str
        Investval entry points for the recommended approach, as public paths
        (relative valuation names the book's chapters instead).
    """

    approach: str
    alternatives: tuple[str, ...]
    votes: pd.Series
    reasons: tuple[str, ...]
    functions: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class DCFModelChoiceResult(_ChoiceResult):
    """Recommended discounted cash flow model (figure 34.8).

    Attributes
    ----------
    cash_flow : str
        Cash flow to discount: ``"dividends"``, ``"fcfe"`` (free cash flows to
        equity), ``"fcff"`` (free cash flows to the firm, cost of capital
        approach) or ``"apv"`` (adjusted present value).
    earnings : str
        Earnings to start from: ``"current"``, ``"normalized"``,
        ``"restore_margins"`` (margins moved gradually back to health),
        ``"equity_as_option"`` (equity valued as an option to liquidate) or
        ``"liquidation"`` (liquidation value).
    growth_pattern : str or None
        ``"stable"``, ``"two_stage"`` or ``"three_stage"`` (three-stage or
        n-stage); ``None`` when the firm is valued as an option or at its
        liquidation value.
    function : str
        Investval function to use, as a public path such as
        ``"investval.dcf.fcfe_two_stage"``.
    reasons : tuple of str
        One sentence per rule that fired, citing the figure and page.
    """

    cash_flow: str
    earnings: str
    growth_pattern: str | None
    function: str
    reasons: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class MultipleChoiceResult(_ChoiceResult):
    """Recommended multiple and comparables for a relative valuation.

    Attributes
    ----------
    multiple : str
        Recommended multiple, such as ``"PE"``, ``"PEG"``, ``"PS"``,
        ``"EV/Sales"``, ``"EV/EBITDA"``, ``"P/CF"`` or ``"PBV"``, or the label
        of the multiple with the highest R-squared.
    alternatives : tuple of str
        Other multiples worth checking, best first.
    comparables : str
        ``"sector"`` or ``"market"``: the firms the multiple is compared with.
    reasons : tuple of str
        One sentence per rule that fired, citing the table and page.
    """

    multiple: str
    alternatives: tuple[str, ...]
    comparables: str
    reasons: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class ManagementCaseResult(_ChoiceResult):
    """Whether to value the firm under existing or optimal management.

    Attributes
    ----------
    case : str
        ``"optimal"`` (value under optimal management), ``"status_quo"``
        (value with existing management) or ``"between"``.
    reasons : tuple of str
        The rule of the book's box that fired, with its page.
    """

    case: str
    reasons: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class ValuationSignalResult(_ChoiceResult):
    """What a DCF value and a relative value say about a price.

    Attributes
    ----------
    dcf_signal : str
        ``"undervalued"`` if the DCF value is above the price,
        ``"overvalued"`` if below, ``"fairly_valued"`` if equal.
    relative_signal : str
        The same for the relative value.
    sector_view : str or None
        ``"overvalued"`` or ``"undervalued"``: the sector's pricing relative to
        its fundamentals implied by signals that disagree; ``None`` when they
        agree.
    buy : bool
        True if the firm is undervalued by both approaches.
    reasons : tuple of str
        One sentence per rule that fired, with its page.
    """

    dcf_signal: str
    relative_signal: str
    sector_view: str | None
    buy: bool
    reasons: tuple[str, ...]


def choose_approach(
    *,
    cash_flows: str = "current",
    unique: bool = False,
    separable_assets: bool = False,
    horizon: str = "long",
    purpose: str = "intrinsic",
    market_view: str = "corrects",
) -> ApproachChoiceResult:
    """Recommend a valuation approach from the asset and the analyst.

    The approach depends partly on the asset (are its assets marketable,
    does it generate cash flows, is it unique?) and partly on the analyst
    (horizon, reason for the valuation, beliefs about markets). Each of these
    six factors votes for the approaches at its end of the book's scale
    (figures 34.2-34.7); the approach with the most votes wins, and ties go to
    the approach listed first in ``APPROACHES`` (DCF, relative, option
    pricing, liquidation). Two answers are hard rules (p. 1265): an asset that
    never generates cash flows can be valued only relative to similar assets,
    and an asset whose cash flows depend on a contingency is valued with
    option pricing models.

    Parameters
    ----------
    cash_flows : {"current", "contingent", "none"}, default "current"
        Does the asset generate cash flows? ``"current"``: now or in the near
        future (most publicly traded firms, including young firms with
        negative cash flows); ``"contingent"``: only if some contingency
        occurs (patents, promising technologies, undeveloped reserves or
        land); ``"none"``: never (owner-occupied homes, collectibles, art).
    unique : bool, default False
        Is the asset or firm unique, with no large group of similar assets
        that have market prices?
    separable_assets : bool, default False
        Can the assets be separated and sold one by one, as is typical of
        mature firms (the properties of a real estate company, the holdings
        of a closed-end fund)? False for linked or intangible assets (a brand
        shared by several businesses) and the growth assets of growing firms.
    horizon : {"very_short", "short", "medium", "long"}, default "long"
        Time horizon of the valuation: ``"very_short"`` treats the firm as
        liquidated now, ``"long"`` as a going concern that lasts forever (an
        acquisition); equity research and portfolio management work with
        short horizons.
    purpose : {"relative", "intrinsic"}, default "intrinsic"
        ``"relative"`` for an analyst who stays market-neutral and is judged
        on a relative basis (picking the most under- and overvalued firms of
        a sector); ``"intrinsic"`` for an investor who can take a view on the
        market and is judged on an absolute basis (an individual investor, a
        buyer of a business).
    market_view : {"corrects", "right_on_average", "assets_diverge"}, \
default "corrects"
        Beliefs about markets: ``"corrects"``, markets make mistakes but
        correct them over time; ``"right_on_average"``, markets are right on
        average but err on individual assets; ``"assets_diverge"``, the
        markets for real and financial assets can diverge.

    Returns
    -------
    ApproachChoiceResult
        The approach, the alternatives, the votes per approach, the reasons
        and the investval functions to use.

    Raises
    ------
    ValueError
        If an answer is not one of the allowed values.

    See Also
    --------
    choose_dcf_model : The next step of a discounted cash flow valuation.
    choose_multiple : The next step of a relative valuation.

    Notes
    -----
    The votes of figures 34.2-34.7 (pp. 1264-1268 of the Russian edition):

    * marketability: separable assets, liquidation; linked assets, DCF,
      relative and option pricing;
    * cash flows: current, DCF and relative; contingent, option pricing;
      none, relative;
    * uniqueness: unique, DCF and option pricing; many similar assets,
      relative;
    * horizon: very short, liquidation; short, relative; medium, relative
      and option pricing; long, DCF;
    * purpose: relative, relative; intrinsic, DCF and option pricing;
    * market view: right on average, relative; assets diverge, liquidation;
      markets correct, DCF and option pricing.

    When option pricing is recommended the reasons add the book's cautions
    (p. 1280): use options sparingly, an opportunity is an option only when
    the firm has some exclusivity, and an option already reflected in the
    growth of a DCF valuation must not be added again.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 34, "Which approach should you use?".

    Examples
    --------
    A listed firm with cash flows, valued by a long-term investor who
    expects markets to correct their mistakes:

    >>> from investval.dcf import choose_approach
    >>> choice = choose_approach()
    >>> choice.approach, choice.alternatives
    ('dcf', ('relative', 'option_pricing'))
    >>> choice.votes.to_dict()
    {'dcf': 5, 'relative': 3, 'option_pricing': 3, 'liquidation': 0}

    An undeveloped oil reserve, whose cash flows depend on the price of oil:

    >>> choice = choose_approach(cash_flows="contingent", unique=True)
    >>> choice.approach
    'option_pricing'
    >>> choice.functions[0]
    'investval.options.option_to_delay'
    """
    answers = {
        "separable_assets": _flag(separable_assets, "separable_assets"),
        "cash_flows": check_option(
            cash_flows, "cash_flows", tuple(_FACTORS["cash_flows"])
        ),
        "unique": _flag(unique, "unique"),
        "horizon": check_option(horizon, "horizon", tuple(_FACTORS["horizon"])),
        "purpose": check_option(purpose, "purpose", tuple(_FACTORS["purpose"])),
        "market_view": check_option(
            market_view, "market_view", tuple(_FACTORS["market_view"])
        ),
    }
    votes = dict.fromkeys(APPROACHES, 0)
    reasons = []
    for factor, answer in answers.items():
        approaches, reason = _FACTORS[factor][answer]
        for approach in approaches:
            votes[approach] += 1
        reasons.append(reason)
    # A stable sort keeps the order of APPROACHES among equal votes.
    ranked = sorted(APPROACHES, key=lambda a: -votes[a])
    leader = ranked[0]
    if cash_flows in _HARD_RULES:
        approach, rule = _HARD_RULES[cash_flows]
        if leader != approach:
            rule += (
                f"; by votes alone {leader} would lead, backed by "
                f"{votes[leader]} of the {len(_FACTORS)} factors"
            )
        reasons.append(rule + ".")
        if cash_flows == "none":
            alternatives: tuple[str, ...] = ()
        else:
            alternatives = tuple(a for a in ranked if a != approach and votes[a])
    else:
        approach = leader
        alternatives = tuple(a for a in ranked[1:] if votes[a])
        tied = [a for a in APPROACHES if a != approach and votes[a] == votes[approach]]
        text = (
            f"Most votes across figures 34.2-34.7: {approach}, backed by "
            f"{votes[approach]} of the {len(_FACTORS)} factors"
        )
        if tied:
            text += (
                f", tied with {', '.join(tied)} and placed first in the order "
                f"{', '.join(APPROACHES)}"
            )
        if alternatives:
            text += "; then " + ", ".join(f"{a} ({votes[a]})" for a in alternatives)
        reasons.append(text + ".")
    if approach == "option_pricing":
        reasons.append(_OPTION_CAUTIONS)
    return ApproachChoiceResult(
        approach=approach,
        alternatives=alternatives,
        votes=pd.Series(
            votes,
            name="votes",
            dtype="int64",
            index=pd.Index(APPROACHES, name="approach"),
        ),
        reasons=tuple(reasons),
        functions=_APPROACH_FUNCTIONS[approach],
    )


def choose_dcf_model(
    *,
    growth: float,
    economy_growth: float,
    cash_flows_estimable: bool = True,
    dividends_only: bool = False,
    stable_leverage: bool = True,
    dollar_debt: bool = False,
    earnings_positive_normal: bool = True,
    temporary: bool | None = None,
    survival_likely: bool | None = None,
    high_debt: bool | None = None,
    time_limited_advantage: bool | None = None,
    moderate_growth_margin: float = MODERATE_GROWTH_MARGIN,
) -> DCFModelChoiceResult:
    """Choose the discounted cash flow model that fits the firm (figure 34.8).

    There is no best model, only a model that fits the characteristics of
    the firm. The book's decision tree asks three independent questions:
    which cash flows can be discounted (dividends, free cash flows to equity
    or to the firm), which earnings the forecast can start from (current,
    normalized, or none because the firm will not survive), and which growth
    pattern the firm follows (stable, two-stage, three-stage or n-stage).

    Parameters
    ----------
    growth : float
        Current growth rate of the firm's earnings and revenues, as a
        decimal; may be negative.
    economy_growth : float
        Nominal growth rate of the economy the firm operates in, in the
        currency of the valuation; the risk-free rate is a proxy.
    cash_flows_estimable : bool, default True
        Can free cash flows be estimated with reasonable precision? False
        when there is no reliable information on debt payments and
        reinvestment, or no clear definition of debt, as for financial
        service firms.
    dividends_only : bool, default False
        True when significant restrictions on buybacks and other returns of
        cash, and practically no control over management, make dividends the
        only cash flow equity investors can expect.
    stable_leverage : bool, default True
        Will the debt ratio stay roughly constant over the valuation period?
        False for a firm with too much or too little debt that will move to
        an optimal or target ratio.
    dollar_debt : bool, default False
        With unstable leverage, True to forecast debt in dollars rather than
        as a ratio (adjusted present value). Ignored when leverage is stable
        or dividends are discounted.
    earnings_positive_normal : bool, default True
        Are current earnings positive and normal, that is, in line with the
        firm's own history?
    temporary : bool, optional
        Needed when ``earnings_positive_normal`` is False: is the cause
        temporary (a cyclical downturn, one-off charges, a restructuring)?
    survival_likely : bool, optional
        Needed when ``temporary`` is False: is the firm likely to survive?
        Answer True also for infrastructure firms and young firms whose low
        earnings reflect investments that take time to pay off.
    high_debt : bool, optional
        Needed when ``survival_likely`` is False: does the firm have a lot of
        debt?
    time_limited_advantage : bool, optional
        Used when ``growth`` exceeds ``economy_growth``: do the firm's
        competitive advantages have a time limit (legal barriers to entry
        such as patents or licences)? ``None`` decides on the momentum of
        growth alone.
    moderate_growth_margin : float, default 0.10
        Excess of ``growth`` over ``economy_growth`` (percentage points as a
        decimal) up to which growth counts as moderate. The default is the
        upper end of the book's rule of thumb, "within 8-10 %" of the
        economy's growth rate (p. 1272 of the Russian edition); must be
        non-negative.

    Returns
    -------
    DCFModelChoiceResult
        The cash flow to discount, the earnings to start from, the growth
        pattern, the investval function to use and the reasons.

    Raises
    ------
    TypeError
        If ``growth``, ``economy_growth`` or ``moderate_growth_margin`` is not
        a real number.
    ValueError
        If one of them is nan or infinite, if ``moderate_growth_margin`` is
        negative, if a flag is not a bool (or None for the optional
        answers), or if an answer the branch taken needs is None.

    See Also
    --------
    choose_approach : Whether a discounted cash flow valuation fits at all.
    investval.dcf.stable_growth_checks : Checks of the stable period.
    investval.accounting.normalized_earnings : Earnings cleaned of one-time
        items.
    investval.options.equity_as_call : Equity as an option to liquidate.

    Notes
    -----
    The three questions of figure 34.8 (p. 1274 of the Russian edition):

    1. *Can you estimate cash flows?* No: dividend discount model (also when
       only dividends can be expected, p. 1270). Yes: is leverage stable?
       Stable: free cash flows to equity; unstable: free cash flows to the
       firm, or the adjusted present value with dollar debt assumptions
       (pp. 1268-1269).
    2. *Are current earnings positive and normal?* Yes: use them. No: is the
       cause temporary? Yes: normalized earnings. No: is the firm likely to
       survive? Yes: move its margins gradually back to health. No: does it
       have a lot of debt? Yes: value equity as an option to liquidate; no:
       estimate the liquidation value (pp. 1270-1272).
    3. *How fast is the firm growing?* At or below the growth of the economy:
       stable growth model. Above it: do the competitive advantages have a
       time limit? Yes: two-stage model, since growth drops abruptly when the
       legal barrier expires. Otherwise the momentum of growth decides
       (p. 1272): moderate growth, within ``moderate_growth_margin`` of the
       economy's, two-stage; high growth, three-stage or n-stage, since
       general advantages (brand, economies of scale) erode gradually.

    Figure 34.8 of the Russian edition has two misprints: both leverage
    branches end in "FCFE", and both answers to "Does the firm have a lot of
    debt?" end in liquidation value. The text (pp. 1268-1269 and p. 1271)
    and the original edition send unstable leverage to the firm model (FCFF)
    and a highly levered firm to the option to liquidate; this function
    follows the text.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 34, "Choosing the right discounted cash flow model".

    Examples
    --------
    A drug firm growing 25 % a year behind its patents, with stable
    leverage, in an economy growing 4 % a year in nominal terms:

    >>> from investval.dcf import choose_dcf_model
    >>> choice = choose_dcf_model(
    ...     growth=0.25, economy_growth=0.04, time_limited_advantage=True
    ... )
    >>> choice.cash_flow, choice.earnings, choice.growth_pattern
    ('fcfe', 'current', 'two_stage')
    >>> choice.function
    'investval.dcf.fcfe_two_stage'

    A firm that is unlikely to survive and has a lot of debt:

    >>> choose_dcf_model(
    ...     growth=-0.10,
    ...     economy_growth=0.04,
    ...     earnings_positive_normal=False,
    ...     temporary=False,
    ...     survival_likely=False,
    ...     high_debt=True,
    ... ).function
    'investval.options.equity_as_call'
    """
    g = _real(growth, "growth")
    g_economy = _real(economy_growth, "economy_growth")
    margin = _real(moderate_growth_margin, "moderate_growth_margin")
    if margin < 0.0:
        raise ValueError(f"moderate_growth_margin must be non-negative; got {margin}")
    cash_flows_estimable = bool(_flag(cash_flows_estimable, "cash_flows_estimable"))
    dividends_only = bool(_flag(dividends_only, "dividends_only"))
    stable_leverage = bool(_flag(stable_leverage, "stable_leverage"))
    dollar_debt = bool(_flag(dollar_debt, "dollar_debt"))
    earnings_positive_normal = bool(
        _flag(earnings_positive_normal, "earnings_positive_normal")
    )
    temporary = _flag(temporary, "temporary", optional=True)
    survival_likely = _flag(survival_likely, "survival_likely", optional=True)
    high_debt = _flag(high_debt, "high_debt", optional=True)
    time_limited_advantage = _flag(
        time_limited_advantage, "time_limited_advantage", optional=True
    )

    reasons = []

    # Cash flows to discount (pp. 1268-1270).
    if not cash_flows_estimable:
        reasons.append(
            "Cash flows cannot be estimated with reasonable precision (no "
            "reliable information on debt payments and reinvestment, or no "
            "clear definition of debt, as for financial service firms): "
            "discount dividends (fig. 34.8, pp. 1269-1270)."
        )
    if dividends_only:
        reasons.append(
            "Significant restrictions on buybacks and other returns of cash, "
            "and practically no control over management, leave the dividends "
            "managers choose to pay as the only cash flow equity investors can "
            "expect: discount dividends (p. 1270)."
        )
    if not cash_flows_estimable or dividends_only:
        cash_flow = "dividends"
    elif stable_leverage:
        cash_flow = "fcfe"
        reasons.append(
            "Leverage is stable, so the equity and firm approaches need much "
            "the same inputs: value equity directly with free cash flows to "
            "equity, which can be higher or lower than dividends (fig. 34.8, "
            "pp. 1268-1270)."
        )
    elif dollar_debt:
        cash_flow = "apv"
        reasons.append(
            "Leverage will change (too much or too little debt, moving to a "
            "target) and debt is to be forecast in dollars rather than as a "
            "ratio: value the firm with the adjusted present value approach, "
            "the unlevered firm plus the tax benefits of debt less expected "
            "bankruptcy costs (pp. 1268-1269)."
        )
    else:
        # Figure 34.8 of the Russian edition (p. 1274) prints "FCFE" under
        # "Нестабильный рычаг" as well; the text (pp. 1268-1269) and the
        # original edition send unstable leverage to the firm model.
        cash_flow = "fcff"
        reasons.append(
            "Leverage will change (too much or too little debt, moving to an "
            "optimal or target ratio): value the firm with free cash flows to "
            "the firm and the cost of capital, which needs no forecast of "
            "interest and principal payments and is much less sensitive to "
            "errors in the change of leverage (fig. 34.8, pp. 1268-1269)."
        )

    # Earnings (pp. 1270-1272).
    if earnings_positive_normal:
        earnings = "current"
        reasons.append(
            "The current earnings are positive and normal (in line with the "
            "firm's own history): use them as the base of the forecast "
            "(fig. 34.8, p. 1270)."
        )
    elif temporary is None:
        raise ValueError(
            "temporary is required when earnings_positive_normal is False: is "
            "the cause of the negative or abnormal earnings temporary "
            "(figure 34.8)?"
        )
    elif temporary:
        earnings = "normalized"
        reasons.append(
            "The earnings are negative or abnormal for a temporary reason (a "
            "cyclical downturn, one-off charges, a restructuring): replace "
            "them with normalized earnings from the firm's history or "
            "industry averages (fig. 34.8, pp. 1270-1271)."
        )
    elif survival_likely is None:
        raise ValueError(
            "survival_likely is required when temporary is False: is the firm "
            "likely to survive (figure 34.8)?"
        )
    elif survival_likely:
        earnings = "restore_margins"
        reasons.append(
            "Earnings will stay low for long, but the firm is likely to "
            "survive: move its operating margins gradually to healthy levels "
            "and value it on the expected cash flows, as for infrastructure "
            "firms and young firms whose margins rise as their investments pay "
            "off (fig. 34.8, pp. 1271-1272)."
        )
    elif high_debt is None:
        raise ValueError(
            "high_debt is required when survival_likely is False: does the "
            "firm have a lot of debt (figure 34.8)?"
        )
    elif high_debt:
        # Figure 34.8 of the Russian edition prints "Оцените ликвидационную
        # стоимость" under both answers to "У фирмы крупный долг?"; the text
        # (p. 1271) and the original edition give the option to liquidate.
        earnings = "equity_as_option"
        reasons.append(
            "The firm is unlikely to survive and has a lot of debt: value its "
            "equity as an option to liquidate, a call on the firm with the "
            "face value of the debt as the strike (fig. 34.8, p. 1271)."
        )
    else:
        earnings = "liquidation"
        reasons.append(
            "The firm is unlikely to survive and has little debt: estimate "
            "its liquidation value (fig. 34.8, p. 1271)."
        )
    if earnings == "equity_as_option":
        return DCFModelChoiceResult(
            cash_flow=cash_flow,
            earnings=earnings,
            growth_pattern=None,
            function="investval.options.equity_as_call",
            reasons=tuple(reasons),
        )
    if earnings == "liquidation":
        return DCFModelChoiceResult(
            cash_flow=cash_flow,
            earnings=earnings,
            growth_pattern=None,
            function="investval.dcf.liquidation_value_book",
            reasons=tuple(reasons),
        )

    # Growth pattern (pp. 1272-1273).
    if g <= g_economy:
        growth_pattern = "stable"
        reasons.append(
            f"Growth of {_percent(g)} is at or below the nominal growth rate of "
            f"the economy ({_percent(g_economy)}; the risk-free rate is a "
            "proxy): a stable growth model (fig. 34.8, p. 1272)."
        )
    elif time_limited_advantage:
        growth_pattern = "two_stage"
        reasons.append(
            f"Growth of {_percent(g)}, above the economy's {_percent(g_economy)}, "
            "comes from advantages with a time limit (legal barriers to entry "
            "such as patents or licences) and will drop abruptly to the stable "
            "rate when they expire: a two-stage model (fig. 34.8, "
            "pp. 1272-1273)."
        )
    else:
        excess = g - g_economy
        if excess <= margin + _TOLERANCE:
            growth_pattern = "two_stage"
            reasons.append(
                f"Growth of {_percent(g)} exceeds the economy's "
                f"{_percent(g_economy)} by {_points(excess)}, within the "
                f"{_points(margin)} that count as moderate growth (the book's "
                "rule of thumb is 8-10 %): a two-stage model gives enough "
                "flexibility (p. 1272)."
            )
        else:
            growth_pattern = "three_stage"
            n_stage = _N_STAGE_FUNCTIONS.get(cash_flow)
            model = "a three-stage model"
            if n_stage is not None:
                model += f", or an n-stage model such as {n_stage}"
            reasons.append(
                f"Growth of {_percent(g)} exceeds the economy's "
                f"{_percent(g_economy)} by {_points(excess)}, more than the "
                f"{_points(margin)} that count as moderate growth: high growth "
                f"needs a longer transition to stable growth, {model} "
                "(p. 1272)."
            )
        if time_limited_advantage is False:
            reasons.append(
                "The competitive advantages have no time limit (a brand, "
                "economies of scale): they will erode gradually as competitors "
                "enter rather than vanish when a legal barrier expires "
                "(fig. 34.8, pp. 1272-1273)."
            )
        if growth_pattern == "three_stage" or time_limited_advantage is False:
            reasons.append(
                "How fast the firm's competitive advantages erode, and so how "
                "long its growth stays above the economy's, depends on the "
                "nature of the advantage (a consumer brand erodes more slowly "
                "than a first-mover advantage), the competence of management "
                "and the ease of entry into the business (p. 1273)."
            )
    if cash_flow == "apv":
        function = "investval.dcf.apv"
    else:
        function = _DCF_FUNCTIONS[cash_flow, growth_pattern]
    return DCFModelChoiceResult(
        cash_flow=cash_flow,
        earnings=earnings,
        growth_pattern=growth_pattern,
        function=function,
        reasons=tuple(reasons),
    )


def choose_multiple(
    *,
    sector: str | None = None,
    r_squared: Mapping[str, float] | pd.Series | None = None,
    leverage_similar: bool = True,
    comparables_scope: str = "sector",
) -> MultipleChoiceResult:
    """Choose the multiple and the comparables of a relative valuation.

    Different multiples give different values, so the choice matters. The
    book's preferred way is the single multiple best suited to the firm: the
    one whose sector regression on its fundamentals has the highest
    R-squared (``r_squared``), or else the one conventionally used in the
    sector (``sector``, table 34.1). The comparables are the firm's sector
    or the whole market.

    Parameters
    ----------
    sector : {"cyclical", "high_tech_growth", "high_growth_negative_earnings", \
"infrastructure", "reit", "financial_services", "retail"}, optional
        Sector of table 34.1: cyclical manufacturing; high technology with
        high growth; high growth with negative earnings; infrastructure; real
        estate investment trusts; financial services; retail.
    r_squared : mapping or pandas.Series, optional
        Multiple name to the R-squared of the sector regression of that
        multiple on its fundamentals. Takes precedence over ``sector``;
        equal values keep the order given.
    leverage_similar : bool, default True
        For retail: is leverage similar across the firms (price to sales) or
        different (value of the firm to sales)?
    comparables_scope : {"sector", "market"}, default "sector"
        Compare the firm with its sector, to find the most under- and
        overvalued firms within it, or with the whole market, to find under-
        and overvalued stocks across sectors.

    Returns
    -------
    MultipleChoiceResult
        The multiple, the alternatives worth checking, the comparables and
        the reasons.

    Raises
    ------
    TypeError
        If ``r_squared`` is not a mapping or a Series.
    ValueError
        If neither ``sector`` nor ``r_squared`` is given, if an option is not
        one of the allowed values, or if ``r_squared`` is empty or holds
        values that are not finite numbers.

    See Also
    --------
    choose_approach : Whether a relative valuation fits at all.

    Notes
    -----
    The book names three ways to pick a multiple (pp. 1275-1277). The
    *cynical* approach uses whichever multiple suits your purpose, the one
    giving the highest value when you sell and the lowest when you buy; to
    guard against it, take part in choosing the multiple and the comparables,
    and check the value an alternative multiple gives. The *total* approach
    values the firm with a dozen multiples and reports a range (usually too
    wide to be useful), a simple average (equal weights for precise and
    imprecise multiples) or a weighted average (weights reflecting
    precision, chosen subjectively or from the standard errors of regression
    predictions). The book prefers the *best multiple*, found from the
    fundamentals most correlated with value, from the highest R-squared of
    sector regressions, or from the multiple conventionally used in the
    sector. In an ideal world the three agree; a conventional multiple that
    does not reflect fundamentals, as can happen in a sector in transition,
    is likely to give misleading values.

    Table 34.1 (p. 1278 of the Russian edition) is in ``SECTOR_MULTIPLES``.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 34, "Choosing the right relative valuation model".

    Examples
    --------
    >>> from investval.dcf import choose_multiple
    >>> choose_multiple(sector="financial_services").multiple
    'PBV'
    >>> choice = choose_multiple(r_squared={"PE": 0.32, "PBV": 0.65, "PS": 0.18})
    >>> choice.multiple, choice.alternatives
    ('PBV', ('PE', 'PS'))
    """
    if sector is not None:
        check_option(sector, "sector", tuple(SECTOR_MULTIPLES.index))
    leverage_similar = bool(_flag(leverage_similar, "leverage_similar"))
    check_option(comparables_scope, "comparables_scope", ("sector", "market"))
    if sector is None and r_squared is None:
        raise ValueError(
            "choose_multiple needs sector (table 34.1) or r_squared (the "
            "statistical approach)"
        )

    conventional = None
    also: tuple[str, ...] = ()
    description = sector_reason = ""
    reasons = []
    if sector is not None:
        row = SECTOR_MULTIPLES.loc[sector]
        description = str(row["description"])
        conventional = str(row["multiple"])
        alternative = str(row["alternative"])
        also = (alternative,) if alternative else ()
        if sector == "retail" and leverage_similar:
            sector_reason = (
                f"For {description} the most widely used multiple is "
                f"{conventional}, as leverage is similar across the firms; "
                f"{alternative} would be used if leverage differed (table 34.1, "
                "p. 1278)."
            )
        elif sector == "retail":
            # Table 34.1: the value-to-sales multiple when leverage differs.
            sector_reason = (
                f"For {description} whose leverage differs the most widely used "
                f"multiple is {alternative} rather than {conventional} "
                "(table 34.1, p. 1278)."
            )
            conventional, also = alternative, ()
        else:
            named = (
                f"{conventional} (or {alternative})" if alternative else conventional
            )
            sector_reason = (
                f"For {description} the most widely used multiple is {named}: "
                f"{row['rationale']} (table 34.1, p. 1278)."
            )

    if r_squared is not None:
        scores = _r_squared_scores(r_squared)
        ranked = scores.sort_values(ascending=False, kind="stable")
        multiple = str(ranked.index[0])
        alternatives = [str(m) for m in ranked.index[1:]]
        others = ", ".join(f"{v:.2f} for {m}" for m, v in ranked.iloc[1:].items())
        reasons.append(
            f"Statistical approach: the sector regression of {multiple} on its "
            f"fundamentals has the highest R-squared, {ranked.iloc[0]:.2f}"
            + (f" (against {others})" if others else "")
            + ", so it explains differences in value best (p. 1277)."
        )
        if conventional is not None:
            if conventional == multiple:
                reasons.append(
                    f"It agrees with the multiple most widely used for "
                    f"{description} (table 34.1, p. 1278), as the fundamental, "
                    "statistical and conventional approaches should in an "
                    "ideal world (p. 1277)."
                )
            else:
                if conventional not in alternatives:
                    alternatives.append(conventional)
                reasons.append(
                    f"The multiple most widely used for {description} is "
                    f"{conventional} (table 34.1, p. 1278); a conventional "
                    "multiple that does not reflect fundamentals, as can happen "
                    "in a sector in transition, is likely to mislead "
                    "(p. 1277)."
                )
        chosen = (multiple, tuple(alternatives))
    else:
        reasons.append(sector_reason)
        chosen = (str(conventional), also)
    reasons.append(_COMPARABLES_REASONS[comparables_scope])
    return MultipleChoiceResult(
        multiple=chosen[0],
        alternatives=chosen[1],
        comparables=comparables_scope,
        reasons=tuple(reasons),
    )


def _r_squared_scores(r_squared: Any) -> pd.Series:
    """Return the R-squared values as a float Series or raise."""
    if not isinstance(r_squared, (Mapping, pd.Series)):
        raise TypeError(
            "r_squared must be a mapping or a pandas Series of multiple name to "
            f"R-squared; got {type(r_squared).__name__}"
        )
    try:
        scores = pd.Series(r_squared, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("r_squared values must be numbers") from exc
    if scores.empty:
        raise ValueError("r_squared must not be empty")
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("r_squared values must be finite numbers")
    return scores


def choose_management_case(
    *, investor: str, strong_governance: bool = False
) -> ManagementCaseResult:
    """Choose between valuing the firm as it is run and under optimal management.

    A firm can be worth much more under optimal management than under its
    existing managers. Which value to use depends on who values the firm and
    on how easily its managers can be replaced (box on the status quo and
    optimal management, p. 1275 of the Russian edition).

    Parameters
    ----------
    investor : {"acquirer", "small_investor", "institutional"}
        Who values the firm: an acquirer that intends to change management, a
        small investor buying shares, or an institutional investor.
    strong_governance : bool, default False
        Are corporate governance mechanisms strong, with hostile takeovers
        common and bad managers replaced quickly? Matters for small
        investors.

    Returns
    -------
    ManagementCaseResult
        ``case`` is ``"optimal"``, ``"status_quo"`` or ``"between"``; the
        reasons quote the book's rule.

    Raises
    ------
    ValueError
        If ``investor`` or ``strong_governance`` is not one of the allowed
        values.

    See Also
    --------
    choose_approach : The valuation approach.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 34, box on the status quo and optimal management.

    Examples
    --------
    >>> from investval.dcf import choose_management_case
    >>> choose_management_case(investor="small_investor").case
    'status_quo'
    >>> choose_management_case(investor="small_investor", strong_governance=True).case
    'optimal'
    """
    check_option(investor, "investor", tuple(_MANAGEMENT_REASONS))
    strong_governance = bool(_flag(strong_governance, "strong_governance"))
    case, reason = _MANAGEMENT_REASONS[investor]
    if investor == "small_investor" and strong_governance:
        case, reason = "optimal", _STRONG_GOVERNANCE_REASON
    return ManagementCaseResult(case=case, reasons=(reason,))


def _signal(value: float, price: float) -> str:
    if value > price:
        return "undervalued"
    if value < price:
        return "overvalued"
    return "fairly_valued"


def valuation_signal(
    *, price: float, dcf_value: float, relative_value: float
) -> ValuationSignalResult:
    """Read a DCF value and a relative value against the price.

    A firm can look undervalued by one approach and overvalued by the other.
    Overvalued by discounted cash flows but cheap relative to its peers
    usually means that the whole sector is overvalued relative to its
    fundamentals; the opposite means that the sector is undervalued. The
    best buys are undervalued by both approaches: they gain from market
    corrections both over time and across firms (box on firms undervalued
    and overvalued at the same time, p. 1279 of the Russian edition).

    Parameters
    ----------
    price : float
        Market price per share (or market value of equity); must be
        positive.
    dcf_value : float
        Value from a discounted cash flow valuation, on the same basis.
    relative_value : float
        Value from a relative valuation against comparable firms, on the
        same basis.

    Returns
    -------
    ValuationSignalResult
        The signal of each approach, the view of the sector they imply,
        whether to buy, and the reasons.

    Raises
    ------
    TypeError
        If an input is not a real number; arrays and pandas objects are not
        accepted.
    ValueError
        If an input is nan or infinite, or ``price`` is not positive.

    See Also
    --------
    choose_approach : The valuation approach.

    Notes
    -----
    Each approach says ``"undervalued"`` when its value is above the price,
    ``"overvalued"`` when below and ``"fairly_valued"`` when equal. When the
    signals differ, the relative value is compared with the DCF value: peers
    priced above what the fundamentals justify (relative value above DCF
    value) point to an overvalued sector, peers priced below them to an
    undervalued one. This reproduces the book's two cases and extends them
    to a fairly valued signal.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 34, box "Can a firm be undervalued and overvalued at the same
       time?".

    Examples
    --------
    Amazon in March 2000: a DCF value of $30 a share against a price of $70,
    yet cheap next to other internet firms (the book prints no relative
    value; $80 stands for any value above the price):

    >>> from investval.dcf import valuation_signal
    >>> signal = valuation_signal(price=70.0, dcf_value=30.0, relative_value=80.0)
    >>> signal.dcf_signal, signal.relative_signal, signal.sector_view
    ('overvalued', 'undervalued', 'overvalued')
    >>> signal.buy
    False
    """
    p = _real(price, "price")
    v_dcf = _real(dcf_value, "dcf_value")
    v_rel = _real(relative_value, "relative_value")
    if p <= 0.0:
        raise ValueError(f"price must be positive; got {p}")
    dcf_signal = _signal(v_dcf, p)
    relative_signal = _signal(v_rel, p)
    words = {
        "undervalued": ("above", "undervalued"),
        "overvalued": ("below", "overvalued"),
    }
    if dcf_signal == "fairly_valued":
        dcf_reason = (
            f"The DCF value equals the price ({_amount(p)}): fairly valued on "
            "its fundamentals (p. 1279)."
        )
    else:
        where, verdict = words[dcf_signal]
        dcf_reason = (
            f"The DCF value ({_amount(v_dcf)}) is {where} the price "
            f"({_amount(p)}): {verdict} on its fundamentals (p. 1279)."
        )
    if relative_signal == "fairly_valued":
        relative_reason = (
            f"The relative value equals the price ({_amount(p)}): fairly valued "
            "relative to comparable firms (p. 1279)."
        )
    else:
        where, verdict = words[relative_signal]
        relative_reason = (
            f"The relative value ({_amount(v_rel)}) is {where} the price: "
            f"{verdict} relative to comparable firms (p. 1279)."
        )
    reasons = [dcf_reason, relative_reason]
    sector_view = None
    if dcf_signal != relative_signal:
        if v_rel > v_dcf:
            sector_view = "overvalued"
            reasons.append(
                "The peers are priced above what the firm's fundamentals "
                f"justify (relative value {_amount(v_rel)} against a DCF value "
                f"of {_amount(v_dcf)}): the sector is likely overvalued "
                "relative to its fundamentals, as when Amazon was overvalued "
                "by DCF but cheap next to other internet firms in March 2000 "
                "(box, p. 1279)."
            )
        else:
            sector_view = "undervalued"
            reasons.append(
                "The peers are priced below what the firm's fundamentals "
                f"justify (relative value {_amount(v_rel)} against a DCF value "
                f"of {_amount(v_dcf)}): the sector is likely undervalued, as "
                "for Amazon in March 2001, after internet stocks had lost "
                "almost 90 % (box, p. 1279)."
            )
    buy = dcf_signal == relative_signal == "undervalued"
    if buy:
        reasons.append(
            "Undervalued by both approaches: the best buy, which gains from "
            "market corrections both over time and across firms (box, "
            "p. 1279)."
        )
    else:
        reasons.append(
            "Not undervalued by both approaches, so not one of the best buys, "
            "which are undervalued on both (box, p. 1279)."
        )
    return ValuationSignalResult(
        dcf_signal=dcf_signal,
        relative_signal=relative_signal,
        sector_view=sector_view,
        buy=buy,
        reasons=tuple(reasons),
    )
