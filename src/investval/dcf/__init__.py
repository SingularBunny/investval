"""Discounted cash flow valuation (book chapters 12-16 and 34).

The building block is :func:`discount_cash_flows`, which discounts an
explicit forecast and a terminal value. The model families of the book are
built on top of it: dividend discount models, free cash flow to equity
models, free cash flow to the firm models (cost of capital and adjusted
present value approaches), terminal value estimators and the bridge from
firm value to value per share.
"""

from ._engine import DCFResult, discount_cash_flows

__all__ = ["DCFResult", "discount_cash_flows"]
