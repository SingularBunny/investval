"""Checks every public object of the package against the conventions.

The checks mirror what NumPy and pandas run in CI (numpydoc validation)
and what scikit-learn runs for estimators (``check_estimator``), scaled
down to this package. They run over whatever modules exist, so new modules
are checked automatically.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import pkgutil

import numpy as np
import pytest
from numpydoc.validate import validate

import investval
from investval._results import Result
from investval.base import BaseEstimator, clone
from investval.exceptions import NotFittedError

# numpydoc checks that every public function must pass.
FUNCTION_CHECKS = {"GL08", "SS01", "PR01", "PR02", "RT01", "EX01"}
CLASS_CHECKS = {"GL08", "SS01", "PR01", "PR02"}
RESULT_CHECKS = {"GL08", "SS01"}  # dataclass fields are documented as Attributes


def _public_modules():
    yield investval
    for info in pkgutil.walk_packages(investval.__path__, prefix="investval."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        yield importlib.import_module(info.name)


def _public_objects():
    seen = set()
    for module in _public_modules():
        for name in getattr(module, "__all__", []):
            obj = getattr(module, name)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            if not getattr(obj, "__module__", "").startswith("investval"):
                continue
            key = f"{obj.__module__}.{obj.__qualname__}"
            if key in seen:
                continue
            seen.add(key)
            yield key, obj


PUBLIC = sorted(_public_objects())
ESTIMATORS = [
    (name, obj)
    for name, obj in PUBLIC
    if inspect.isclass(obj)
    and issubclass(obj, BaseEstimator)
    and obj is not BaseEstimator
]


def test_every_public_module_defines_all():
    for module in _public_modules():
        assert hasattr(module, "__all__"), module.__name__
        for name in module.__all__:
            assert hasattr(module, name), f"{module.__name__}.{name} listed but missing"


@pytest.mark.parametrize(("name", "obj"), PUBLIC, ids=[n for n, _ in PUBLIC])
def test_docstring(name, obj):
    if inspect.isclass(obj) and issubclass(obj, Result):
        checks = RESULT_CHECKS
    elif inspect.isclass(obj):
        if issubclass(obj, Warning | Exception):
            checks = {"GL08", "SS01"}
        elif dataclasses.is_dataclass(obj):
            checks = RESULT_CHECKS
        else:
            checks = CLASS_CHECKS
    else:
        checks = FUNCTION_CHECKS
    report = validate(name)
    errors = [f"{code}: {msg}" for code, msg in report["errors"] if code in checks]
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize(("name", "klass"), ESTIMATORS, ids=[n for n, _ in ESTIMATORS])
def test_estimator_api(name, klass):
    est = klass()
    params = est.get_params(deep=False)
    signature = inspect.signature(klass.__init__)
    expected = sorted(p for p in signature.parameters if p != "self")
    assert sorted(params) == expected
    for key, value in params.items():  # __init__ stores parameters unchanged
        assert getattr(est, key) is value
    assert est.set_params(**params) is est
    copy = clone(est)
    assert copy.get_params(deep=False).keys() == params.keys()
    assert isinstance(repr(est), str)
    for method in ("predict", "transform", "score"):
        if hasattr(est, method):
            with pytest.raises(NotFittedError):
                if method == "score":
                    getattr(est, method)(np.zeros((2, 1)), np.zeros(2))
                else:
                    getattr(est, method)(np.zeros((2, 1)))


def test_top_level_namespace():
    assert isinstance(investval.__version__, str)
    for name in investval.__all__:
        assert hasattr(investval, name)
