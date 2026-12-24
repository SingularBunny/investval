from __future__ import annotations

import numpy as np
import pytest

from investval.base import BaseEstimator, RegressorMixin, check_is_fitted, clone
from investval.exceptions import NotFittedError


class Toy(RegressorMixin, BaseEstimator):
    def __init__(self, slope=1.0, intercept=0.0, inner=None):
        self.slope = slope
        self.intercept = intercept
        self.inner = inner

    def fit(self, X, y=None):
        self.coef_ = self.slope
        return self

    def predict(self, X):
        check_is_fitted(self)
        return self.intercept + self.coef_ * np.asarray(X, dtype=float).ravel()


class Bad(BaseEstimator):
    def __init__(self, *args):
        self.args = args


def test_get_params_lists_init_arguments():
    assert Toy().get_params(deep=False) == {
        "inner": None,
        "intercept": 0.0,
        "slope": 1.0,
    }


def test_set_params_returns_self_and_updates():
    est = Toy()
    assert est.set_params(slope=2.0) is est
    assert est.slope == 2.0


def test_set_params_rejects_unknown_names():
    with pytest.raises(ValueError, match="Invalid parameter 'nope'"):
        Toy().set_params(nope=1)


def test_nested_params():
    est = Toy(inner=Toy(slope=3.0))
    params = est.get_params()
    assert params["inner__slope"] == 3.0
    est.set_params(inner__slope=4.0)
    assert est.inner.slope == 4.0


def test_repr_shows_only_changed_params():
    assert repr(Toy()) == "Toy()"
    assert repr(Toy(slope=2.0)) == "Toy(slope=2.0)"


def test_var_positional_init_is_rejected():
    with pytest.raises(RuntimeError, match=r"\*args"):
        Bad().get_params()


def test_not_fitted_error():
    with pytest.raises(NotFittedError):
        Toy().predict([1.0])
    assert issubclass(NotFittedError, ValueError)
    assert issubclass(NotFittedError, AttributeError)


def test_check_is_fitted_with_attributes():
    est = Toy().fit(None)
    check_is_fitted(est, ["coef_"])
    with pytest.raises(NotFittedError):
        check_is_fitted(est, ["missing_"])


def test_clone_returns_unfitted_copy():
    est = Toy(slope=2.0).fit(None)
    copy = clone(est)
    assert copy is not est
    assert copy.get_params() == est.get_params()
    assert not hasattr(copy, "coef_")


def test_clone_collections_and_plain_values():
    ests = [Toy(slope=1.0), Toy(slope=2.0)]
    cloned = clone(ests)
    assert [e.slope for e in cloned] == [1.0, 2.0]
    assert clone({"a": 1}) == {"a": 1}


def test_score_is_r2():
    est = Toy(slope=2.0).fit(None)
    X = np.array([1.0, 2.0, 3.0])
    assert est.score(X, 2.0 * X) == pytest.approx(1.0)
    assert est.score(X, np.array([2.0, 2.0, 2.0])) == pytest.approx(0.0)
    assert est.score(X, 2.0 * X + 1.0) < 1.0


def test_sklearn_clone_compatibility():
    sklearn_base = pytest.importorskip("sklearn.base")
    est = Toy(slope=5.0)
    assert sklearn_base.clone(est).slope == 5.0


def test_score_matches_a_reordered_y_by_label():
    pd = pytest.importorskip("pandas")

    class Linear(RegressorMixin, BaseEstimator):
        def fit(self, X, y=None):
            self.coef_ = 2.0
            return self

        def predict(self, X):
            check_is_fitted(self)
            return pd.Series(2.0 * X["x"].to_numpy(), index=X.index)

    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}, index=list("abcd"))
    y = pd.Series([2.1, 3.9, 6.2, 7.8], index=list("abcd"))
    est = Linear().fit(X, y)
    assert est.score(X, y.sample(frac=1.0, random_state=1)) == pytest.approx(
        est.score(X, y)
    )
    with pytest.raises(ValueError, match="same periods"):
        est.score(X, y.set_axis(list("abcz")))


def test_sklearn_cross_validation_and_pipelines():
    # The estimators claim to work with scikit-learn tools without depending
    # on scikit-learn; check it whenever scikit-learn is installed.
    pytest.importorskip("sklearn")
    pd = pytest.importorskip("pandas")
    from sklearn.base import is_regressor
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from investval.multiples import MultiplesRegression

    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {"growth": rng.uniform(0, 0.3, 60), "payout": rng.uniform(0.1, 0.9, 60)}
    )
    y = 8 + 40 * X["growth"] + 5 * X["payout"] + rng.normal(0, 1, 60)
    assert is_regressor(MultiplesRegression())
    scores = cross_val_score(
        MultiplesRegression(), X, y, cv=KFold(5, shuffle=True, random_state=0)
    )
    assert scores.shape == (5,) and (scores > 0.5).all()
    pipe = make_pipeline(StandardScaler(), MultiplesRegression()).fit(
        X.to_numpy(), y.to_numpy()
    )
    assert pipe.score(X.to_numpy(), y.to_numpy()) > 0.5
