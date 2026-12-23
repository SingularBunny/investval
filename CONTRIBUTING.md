# Contributing to investval

The full guide is in the documentation:

- [Design decisions](docs/development/design.rst) — why the library looks the way it does;
- [Coding conventions](docs/development/conventions.rst) — the contract every module follows
  (parameter names, pandas handling, invalid inputs, docstrings, tests);
- [Contributing](docs/development/contributing.rst) — environment and everyday commands.

In short:

```bash
uv sync                                   # environment with all dev tools
uv run pytest                             # tests + docstring and docs examples
uv run ruff check . && uv run ruff format .
uv run sphinx-build -W docs docs/_build/html
```

Every new method starts with a test that reproduces the book's worked illustration and cites
the page.
