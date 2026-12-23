.. _contributing:

============
Contributing
============

Setting up
==========

The project uses `uv <https://docs.astral.sh/uv/>`_ to manage the
environment::

    git clone <repository> investval
    cd investval
    uv sync                 # .venv with the package (editable) and dev tools

PyCharm picks up ``.venv`` automatically; mark ``src`` as a sources root if
it does not.

Everyday commands
=================

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Command
     - What it does
   * - ``uv run pytest``
     - tests, docstring examples and the examples in ``docs/*.rst``
   * - ``uv run pytest -m book``
     - only the reproductions of the book's illustrations
   * - ``uv run pytest --cov``
     - tests with a coverage report
   * - ``uv run ruff check . && uv run ruff format .``
     - lint and format
   * - ``uv run mypy``
     - type check
   * - ``uv run python tools/check_docstrings.py M``
     - numpydoc checks for module ``M``
   * - ``uv run sphinx-build -W docs docs/_build``
     - build the documentation (HTML)

Adding a method
===============

1. Find the chapter and section of the book; read the worked illustration.
2. Write the test first: reproduce the illustration with
   ``@pytest.mark.book`` and cite the page (see :ref:`conventions`).
3. Implement the formula in the module that covers the chapter, following
   the parameter vocabulary and the same-kind-in-same-kind-out rule.
4. Write the docstring (numpydoc, with the formula, a runnable example and
   the reference) and, for a new topic, a user-guide page.
5. Run the commands above; all must pass.

Commit messages are in English, in the imperative mood ("Add the H-model"),
and describe what changed and why.
