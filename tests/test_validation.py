from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest

import investval as iv
from investval import _validation as v
from investval.exceptions import InvalidInputWarning


class TestConfig:
    def test_default(self):
        assert iv.get_config() == {"invalid": "raise"}

    def test_set_and_context(self):
        with iv.config_context(invalid="nan"):
            assert iv.get_config()["invalid"] == "nan"
        assert iv.get_config()["invalid"] == "raise"

    def test_rejects_unknown_policy(self):
        with pytest.raises(ValueError, match="invalid must be one of"):
            iv.set_config(invalid="ignore")

    def test_context_restores_after_exception(self):
        with pytest.raises(RuntimeError), iv.config_context(invalid="warn"):
            raise RuntimeError
        assert iv.get_config()["invalid"] == "raise"

    def test_thread_local(self):
        seen = {}
        iv.set_config(invalid="nan")

        def worker():
            seen["value"] = iv.get_config()["invalid"]

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert seen["value"] == "raise"


class TestPrepareFinalize:
    def test_prepare_kinds(self):
        s = pd.Series([1.0])
        a, b, c, d = v.prepare(1, [1, 2], s, None)
        assert isinstance(a, np.float64)
        assert b.dtype == np.float64
        assert c is s
        assert d is None

    def test_prepare_rejects_text(self):
        with pytest.raises(TypeError, match="rate must be a number"):
            v.prepare("abc", names=["rate"])

    def test_finalize(self):
        assert type(v.finalize(np.float64(1.5))) is float
        assert type(v.finalize(np.array(2.0))) is float
        arr = np.array([1.0])
        assert v.finalize(arr) is arr

    def test_wrap_like(self):
        s = pd.Series([1.0, 2.0], index=["a", "b"], name="x")
        out = v.wrap_like(np.array([3.0, 4.0]), 1.0, s)
        assert list(out.index) == ["a", "b"] and out.name == "x"
        df = pd.DataFrame({"a": [1.0]})
        assert isinstance(v.wrap_like(np.array([[2.0]]), df), pd.DataFrame)
        assert v.wrap_like(np.array(5.0), s) == 5.0

    def test_as_1d(self):
        values, index = v.as_1d(pd.Series([1, 2], index=[2025, 2026]), "cf")
        assert values.tolist() == [1.0, 2.0] and list(index) == [2025, 2026]
        values, index = v.as_1d(3.0, "cf")
        assert values.tolist() == [3.0] and index is None
        with pytest.raises(ValueError, match="one-dimensional"):
            v.as_1d([[1.0]], "cf")
        with pytest.raises(TypeError):
            v.as_1d(["x"], "cf")


class TestDomainCheck:
    def test_nothing_invalid(self):
        assert v.domain_check(np.array([False, False]), "msg") is None

    def test_raise(self):
        with pytest.raises(ValueError, match="msg"):
            v.domain_check(True, "msg")

    def test_warn(self):
        with (
            iv.config_context(invalid="warn"),
            pytest.warns(InvalidInputWarning, match="msg"),
        ):
            mask = v.domain_check(np.array([True, False]), "msg")
        assert mask.tolist() == [True, False]

    def test_apply_mask_kinds(self):
        assert v.apply_mask(1.0, None) == 1.0
        out = v.apply_mask(np.array([1.0, 2.0]), np.array([False, True]))
        assert np.isnan(out[1])
        s = pd.Series([1.0, 2.0])
        assert np.isnan(v.apply_mask(s, s > 1.5).iloc[1])
        assert np.isnan(v.apply_mask(s, np.array([True, False])).iloc[0])

    def test_combine_masks(self):
        assert v.combine_masks(None, None) is None
        m = v.combine_masks(None, np.array([True, False]), np.array([False, True]))
        assert m.tolist() == [True, True]
        s = pd.Series([True, False])
        assert v.combine_masks(s, np.array([False, True])).tolist() == [True, True]


class TestAlignPandas:
    def test_same_labels_pass_through(self):
        a = pd.Series([1.0, 2.0], index=["x", "y"])
        b = pd.Series([3.0, 4.0], index=["x", "y"])
        out_a, out_b, c = v.align_pandas(a, b, 5.0)
        assert out_a is a and out_b is b and c == 5.0

    def test_reordered_labels_pair_by_label(self):
        a = pd.Series([1.0, 2.0], index=["x", "y"])
        b = pd.Series([40.0, 30.0], index=["y", "x"])
        out_a, out_b = v.align_pandas(a, b)
        assert out_a["x"] == 1.0 and out_b["x"] == 30.0
        assert list(out_a.index) == list(out_b.index)

    def test_outer_join_gives_nan(self):
        a = pd.Series([1.0], index=["x"])
        b = pd.Series([2.0], index=["y"])
        out_a, out_b = v.align_pandas(a, b)
        assert list(out_a.index) == ["x", "y"]
        assert np.isnan(out_a["y"]) and np.isnan(out_b["x"])

    def test_dataframes(self):
        a = pd.DataFrame({"c1": [1.0]}, index=["r1"])
        b = pd.DataFrame({"c2": [2.0]}, index=["r1"])
        out_a, _ = v.align_pandas(a, b)
        assert list(out_a.columns) == ["c1", "c2"] and np.isnan(out_a.loc["r1", "c2"])

    def test_series_next_to_a_dataframe_are_left_alone(self):
        frame = pd.DataFrame({"A": [0.02, 0.01]}, index=["d1", "d2"])
        per_row = pd.Series([0.01, -0.01], index=["d1", "d2"])
        per_column = pd.Series({"A": 1.0})
        out = v.align_pandas(frame, per_row, per_column)
        assert out[1] is per_row and out[2] is per_column

    def test_prepare_and_apply_elementwise_align(self):
        a = pd.Series([1.0, 2.0], index=["x", "y"])
        b = pd.Series([20.0, 10.0], index=["y", "x"])
        pa, pb = v.prepare(a, b)
        assert pb["x"] == 10.0 and list(pa.index) == list(pb.index)
        out = v.apply_elementwise(lambda p, q: p + q, a, b)
        assert out["x"] == 11.0 and out["y"] == 22.0


class TestPandasDtypesAndMasks:
    def test_prepare_converts_nullable_and_integer_dtypes(self):
        s = pd.Series([1.5, pd.NA], dtype="Float64", index=["a", "b"])
        i = pd.Series([1, 2], dtype="Int64", index=["a", "b"])
        df = pd.DataFrame({"x": pd.array([1, None], dtype="Int64")})
        ps, pi, pdf = v.prepare(s, i, df)
        assert ps.dtype == np.float64 and np.isnan(ps["b"])
        assert pi.dtype == np.float64 and list(pi.index) == ["a", "b"]
        assert (pdf.dtypes == np.float64).all() and np.isnan(pdf.loc[1, "x"])

    def test_prepare_rejects_text_columns(self):
        with pytest.raises(TypeError, match="rate must hold numbers"):
            v.prepare(pd.Series(["x", "y"]), names=["rate"])

    def test_domain_check_tolerates_pandas_na(self):
        flags = pd.Series([True, pd.NA], dtype="boolean")
        with iv.config_context(invalid="nan"):
            mask = v.domain_check(flags, "msg")
        assert mask is not None
        assert v.domain_check(pd.Series([False, pd.NA], dtype="boolean"), "m") is None

    def test_series_mask_on_dataframe_masks_columns(self):
        # pandas arithmetic aligns a Series with the columns of a DataFrame.
        result = pd.DataFrame({"X": [1.0, 2.0], "Y": [3.0, 4.0]}, index=["r1", "r2"])
        out = v.apply_mask(result, pd.Series({"X": False, "Y": True}))
        assert out["X"].tolist() == [1.0, 2.0]
        assert out["Y"].isna().all()

    def test_series_mask_on_dataframe_by_row_labels(self):
        result = pd.DataFrame({"X": [1.0, 2.0], "Y": [3.0, 4.0]}, index=["r1", "r2"])
        out = v.apply_mask(result, pd.Series({"r1": True, "r2": False}))
        assert out.loc["r1"].isna().all()
        assert out.loc["r2"].tolist() == [2.0, 4.0]

    def test_pandas_mask_on_array_result(self):
        out = v.apply_mask(
            np.array([1.0, 2.0]), pd.Series([True, pd.NA], dtype="boolean")
        )
        assert np.isnan(out[0]) and out[1] == 2.0


def test_check_option():
    assert v.check_option("a", "kind", ["a", "b"]) == "a"
    with pytest.raises(ValueError, match="kind must be one of"):
        v.check_option("c", "kind", ["a", "b"])


def test_apply_elementwise_keeps_labels():
    s = pd.Series([1.0, 4.0], index=["x", "y"])
    out = v.apply_elementwise(lambda a, b: a + b, s, 1.0)
    assert list(out.index) == ["x", "y"] and out.tolist() == [2.0, 5.0]
    assert v.apply_elementwise(lambda a: a * 2, 3.0) == 6.0


def test_check_random_state():
    assert isinstance(v.check_random_state(None), np.random.Generator)
    a = v.check_random_state(42).random()
    b = v.check_random_state(42).random()
    assert a == b
    gen = np.random.default_rng(0)
    assert v.check_random_state(gen) is gen
    assert isinstance(
        v.check_random_state(np.random.RandomState(0)), np.random.Generator
    )
    with pytest.raises(TypeError):
        v.check_random_state("seed")
