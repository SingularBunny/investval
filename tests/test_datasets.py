from __future__ import annotations

import numpy as np
import pytest

from investval.datasets import load_rating_table


@pytest.mark.parametrize("kind", ["small", "large"])
def test_rating_table_shape_and_order(kind):
    table = load_rating_table(kind)
    assert list(table.columns) == [
        "min_coverage",
        "max_coverage",
        "rating",
        "default_spread",
    ]
    assert len(table) == 14
    assert table["rating"].iloc[0] == "AAA" and table["rating"].iloc[-1] == "D"
    assert table["min_coverage"].is_monotonic_decreasing
    assert table["default_spread"].is_monotonic_increasing
    assert np.isinf(table["max_coverage"].iloc[0]) and np.isinf(
        table["min_coverage"].iloc[-1]
    )
    # contiguous intervals
    assert (
        table["min_coverage"].iloc[:-1].to_numpy()
        == table["max_coverage"].iloc[1:].to_numpy()
    ).all()
    assert table.attrs["as_of"] == "2011-01"
    assert "table" in table.attrs["source"]


def test_unknown_kind():
    with pytest.raises(ValueError):
        load_rating_table("huge")
