"""Exceptions and warnings raised by investval.

All warnings derive from :class:`InvestvalWarning`, so they can be filtered
in one line::

    import warnings
    from investval.exceptions import InvestvalWarning

    warnings.simplefilter("ignore", InvestvalWarning)
"""

from __future__ import annotations

__all__ = [
    "ConvergenceError",
    "InvalidInputWarning",
    "InvestvalWarning",
    "NotFittedError",
]


class InvestvalWarning(UserWarning):
    """Base class for all warnings emitted by investval."""


class InvalidInputWarning(InvestvalWarning):
    """Inputs outside a formula's domain were replaced by ``nan``.

    Emitted only when the ``invalid`` option is ``"warn"``; see
    :func:`investval.set_config`.
    """


class NotFittedError(ValueError, AttributeError):
    """An estimator was used before :meth:`fit` was called.

    Inherits from both :class:`ValueError` and :class:`AttributeError`, the
    same way :class:`sklearn.exceptions.NotFittedError` does, so code written
    for scikit-learn keeps working.
    """


class ConvergenceError(RuntimeError):
    """A numerical solver (IRR, implied rate, fixed point) did not converge."""
