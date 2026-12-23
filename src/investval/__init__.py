"""investval: the valuation methods of Aswath Damodaran's *Investment Valuation*.

The package turns the models of the book into tested, documented Python
functions that work on floats, NumPy arrays and pandas objects alike::

    import investval as iv

    iv.cost_of_capital.capm_cost_of_equity(0.035, beta=0.8, equity_risk_premium=0.05)

Submodules follow the structure of the book; see the user guide for the map
from chapters to modules.
"""

from importlib.metadata import PackageNotFoundError, version

from . import base, cost_of_capital, datasets, dcf, exceptions, options, tvm
from ._config import config_context, get_config, set_config

try:
    __version__ = version("investval")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "base",
    "config_context",
    "cost_of_capital",
    "datasets",
    "dcf",
    "exceptions",
    "get_config",
    "options",
    "set_config",
    "tvm",
]
