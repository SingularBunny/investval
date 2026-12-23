from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from investval._results import Result


@dataclasses.dataclass(frozen=True, repr=False)
class Sample(Result):
    value: float
    label: str
    flows: np.ndarray
    table: pd.DataFrame


@pytest.fixture
def sample():
    return Sample(
        value=12.3456789,
        label="base",
        flows=np.array([1.0, 2.0]),
        table=pd.DataFrame({"cf": [1.0, 2.0]}),
    )


def test_to_dict(sample):
    assert list(sample.to_dict()) == ["value", "label", "flows", "table"]


def test_to_series_keeps_scalars_only(sample):
    s = sample.to_series()
    assert list(s.index) == ["value", "label"]
    assert s.name == "Sample"


def test_repr(sample):
    text = repr(sample)
    assert text.startswith("Sample(")
    assert "value=12.3457" in text
    assert "<DataFrame: 2 rows x 1 columns>" in text


def test_summary_and_html(sample):
    assert "table:" in sample.summary()
    assert "<strong>Sample</strong>" in sample._repr_html_()


def test_frozen(sample):
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.value = 1.0
