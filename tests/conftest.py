"""Shared fixtures for the test suite."""

from __future__ import annotations

import pytest

import investval as iv


@pytest.fixture(autouse=True)
def _reset_config():
    """Keep the global configuration from leaking between tests."""
    saved = iv.get_config()
    yield
    iv.set_config(**saved)
