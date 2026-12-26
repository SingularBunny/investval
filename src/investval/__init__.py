"""investval: the valuation methods of Aswath Damodaran's *Investment Valuation*.

The package turns the models of the book into tested, documented Python
functions that work on floats, NumPy arrays and pandas objects alike::

    import investval as iv

    iv.cost_of_capital.capm_cost_of_equity(0.035, beta=0.8, equity_risk_premium=0.05)

Submodules follow the structure of the book; see the user guide for the map
from chapters to modules.
"""

from importlib.metadata import PackageNotFoundError, version

from . import (
    accounting,
    acquisitions,
    auctions,
    base,
    cashflows,
    cost_of_capital,
    datasets,
    dcf,
    efficiency,
    enhancement,
    exceptions,
    financial_services,
    growth,
    intervals,
    multiples,
    negative_earnings,
    options,
    other_assets,
    private_firms,
    probabilistic,
    rates,
    ratio_study,
    real_estate,
    risk,
    stats,
    survival,
    tax,
    tvm,
    young_firms,
)
from ._config import config_context, get_config, set_config

try:
    __version__ = version("investval")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "accounting",
    "acquisitions",
    "auctions",
    "base",
    "cashflows",
    "config_context",
    "cost_of_capital",
    "datasets",
    "dcf",
    "efficiency",
    "enhancement",
    "exceptions",
    "financial_services",
    "get_config",
    "growth",
    "intervals",
    "multiples",
    "negative_earnings",
    "options",
    "other_assets",
    "private_firms",
    "probabilistic",
    "rates",
    "ratio_study",
    "real_estate",
    "risk",
    "set_config",
    "stats",
    "survival",
    "tax",
    "tvm",
    "young_firms",
]
