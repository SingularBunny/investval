"""Validate the numpydoc docstrings of the public names of some modules.

Usage::

    uv run python tools/check_docstrings.py investval.tvm investval.dcf._ddm

Runs the same checks as ``tests/test_common.py`` but on the modules you
name, including private implementation modules that are not exported yet.
Exits with status 1 if any check fails.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import sys

from numpydoc.validate import validate

from investval._results import Result

FUNCTION_CHECKS = {"GL08", "SS01", "PR01", "PR02", "RT01", "EX01"}
CLASS_CHECKS = {"GL08", "SS01", "PR01", "PR02"}
RESULT_CHECKS = {"GL08", "SS01"}


def _checks_for(obj: object) -> set[str]:
    if inspect.isclass(obj):
        if issubclass(obj, Result) or dataclasses.is_dataclass(obj):
            return RESULT_CHECKS
        if issubclass(obj, Warning | Exception):
            return {"GL08", "SS01"}
        return CLASS_CHECKS
    return FUNCTION_CHECKS


def main(module_names: list[str]) -> int:
    """Validate the modules and return the process exit status."""
    failures = 0
    for module_name in module_names:
        module = importlib.import_module(module_name)
        names = getattr(module, "__all__", None)
        if names is None:
            print(f"{module_name}: no __all__")
            failures += 1
            continue
        for name in names:
            obj = getattr(module, name)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            path = f"{obj.__module__}.{obj.__qualname__}"
            checks = _checks_for(obj)
            errors = [
                f"  {code}: {msg}"
                for code, msg in validate(path)["errors"]
                if code in checks
            ]
            if errors:
                failures += 1
                print(path)
                print("\n".join(errors))
    if failures:
        print(f"{failures} object(s) with docstring problems")
        return 1
    print("all docstrings OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
