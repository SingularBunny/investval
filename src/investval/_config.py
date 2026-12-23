"""Global configuration, modelled on :func:`sklearn.set_config`.

The configuration is thread-local: every thread starts from a copy of the
process-wide defaults, so a :func:`config_context` block in one thread does
not leak into another.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["config_context", "get_config", "set_config"]

_INVALID_POLICIES = ("raise", "warn", "nan")

_global_config: dict[str, Any] = {
    "invalid": "raise",
}
_threadlocal = threading.local()


def _get_threadlocal_config() -> dict[str, Any]:
    if not hasattr(_threadlocal, "global_config"):
        _threadlocal.global_config = _global_config.copy()
    config: dict[str, Any] = _threadlocal.global_config
    return config


def get_config() -> dict[str, Any]:
    """Return a copy of the current configuration.

    Returns
    -------
    dict
        Mapping of option name to value. Currently the only option is
        ``"invalid"``; see :func:`set_config`.

    See Also
    --------
    set_config : Change the configuration.
    config_context : Change the configuration temporarily.

    Examples
    --------
    >>> import investval as iv
    >>> iv.get_config()["invalid"]
    'raise'
    """
    return _get_threadlocal_config().copy()


def set_config(invalid: str | None = None) -> None:
    """Change the global configuration.

    Parameters
    ----------
    invalid : {"raise", "warn", "nan"}, optional
        What a function does when some inputs fall outside the domain of its
        formula, for example a stable growth rate that is not below the
        discount rate in the Gordon growth model:

        * ``"raise"`` (default) raises :class:`ValueError`. This is the safe
          choice for a single valuation: a wrong number is worse than an
          error.
        * ``"warn"`` emits :class:`~investval.exceptions.InvalidInputWarning`
          and returns ``nan`` for the offending elements. Useful for
          sensitivity grids where some cells are economically meaningless.
        * ``"nan"`` silently returns ``nan`` for the offending elements.

        ``None`` leaves the option unchanged.

    See Also
    --------
    get_config : Read the configuration.
    config_context : Change the configuration temporarily.

    Examples
    --------
    >>> import investval as iv
    >>> iv.set_config(invalid="nan")
    >>> iv.get_config()["invalid"]
    'nan'
    >>> iv.set_config(invalid="raise")
    """
    local_config = _get_threadlocal_config()
    if invalid is not None:
        if invalid not in _INVALID_POLICIES:
            raise ValueError(
                f"invalid must be one of {_INVALID_POLICIES}; got {invalid!r}"
            )
        local_config["invalid"] = invalid


@contextmanager
def config_context(*, invalid: str | None = None) -> Iterator[None]:
    """Temporarily change the configuration inside a ``with`` block.

    Parameters
    ----------
    invalid : {"raise", "warn", "nan"}, optional
        See :func:`set_config`.

    Yields
    ------
    None

    See Also
    --------
    set_config : Change the configuration permanently.

    Examples
    --------
    >>> import numpy as np
    >>> import investval as iv
    >>> with iv.config_context(invalid="nan"):
    ...     iv.tvm.growing_perpetuity_present_value(
    ...         1.0, rate=0.08, growth=np.array([0.02, 0.09])
    ...     )
    array([16.66666667,         nan])
    """
    old_config = get_config()
    set_config(invalid=invalid)
    try:
        yield
    finally:
        set_config(**old_config)
