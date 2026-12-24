"""Base classes for estimators, compatible with the scikit-learn API.

Some methods in the book *learn* parameters from data: a regression beta
from stock and market returns (ch. 8), a sector regression of PE ratios on
growth, payout and risk (ch. 18-20), a historical growth rate from an
earnings series (ch. 11). investval exposes them as estimators that follow
the scikit-learn conventions [1]_ [2]_, so they behave the way users of scikit-learn
expect and work with :func:`sklearn.base.clone`, pipelines and
cross-validation without investval depending on scikit-learn:

* hyper-parameters are set in ``__init__`` and stored unchanged, with no
  validation or computation there;
* :meth:`fit` learns from data, stores the results in attributes whose names
  end with an underscore (``beta_``, ``coef_``) and returns ``self``;
* :meth:`get_params` and :meth:`set_params` read and change
  hyper-parameters;
* using an estimator before ``fit`` raises
  :class:`~investval.exceptions.NotFittedError`.

References
----------
.. [1] L. Buitinck et al., "API design for machine learning software:
   experiences from the scikit-learn project", 2013,
   https://arxiv.org/abs/1309.0238
.. [2] scikit-learn developers, "Developing scikit-learn estimators",
   https://scikit-learn.org/stable/developers/develop.html
"""

from __future__ import annotations

import copy
import inspect
from typing import Any

import numpy as np

from ._validation import align_periods
from .exceptions import NotFittedError

__all__ = ["BaseEstimator", "RegressorMixin", "check_is_fitted", "clone"]


class BaseEstimator:
    """Base class for all estimators in investval.

    Subclasses must list every hyper-parameter as an explicit keyword
    argument of ``__init__`` (no ``*args`` or ``**kwargs``) and store it under
    the same attribute name.

    Examples
    --------
    >>> from investval.base import BaseEstimator
    >>> class Smoother(BaseEstimator):
    ...     def __init__(self, weight=0.5):
    ...         self.weight = weight
    >>> Smoother(weight=0.7)
    Smoother(weight=0.7)
    >>> Smoother().set_params(weight=0.9).get_params()
    {'weight': 0.9}
    """

    @classmethod
    def _get_param_names(cls) -> list[str]:
        init = cls.__init__
        if init is object.__init__:
            return []
        signature = inspect.signature(init)
        names = []
        for p in signature.parameters.values():
            if p.name == "self" or p.kind == p.VAR_KEYWORD:
                continue
            if p.kind == p.VAR_POSITIONAL:
                raise RuntimeError(
                    f"{cls.__name__}.__init__ must not take *args; estimators "
                    "list their hyper-parameters explicitly"
                )
            names.append(p.name)
        return sorted(names)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get the hyper-parameters of this estimator.

        Parameters
        ----------
        deep : bool, default True
            Also return the parameters of nested estimators, as
            ``<component>__<parameter>``.

        Returns
        -------
        dict
            Parameter name to value.
        """
        out: dict[str, Any] = {}
        for key in self._get_param_names():
            value = getattr(self, key)
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                for sub_key, sub_value in value.get_params().items():
                    out[f"{key}__{sub_key}"] = sub_value
            out[key] = value
        return out

    def set_params(self, **params: Any) -> BaseEstimator:
        """Set hyper-parameters of this estimator.

        Parameters
        ----------
        **params : dict
            New parameter values. Nested estimators are addressed as
            ``<component>__<parameter>``.

        Returns
        -------
        self : BaseEstimator
            The estimator itself, to allow chaining.

        Raises
        ------
        ValueError
            If a parameter name is not a hyper-parameter of the estimator.
        """
        if not params:
            return self
        valid = self.get_params(deep=True)
        nested: dict[str, dict[str, Any]] = {}
        for key, value in params.items():
            head, sep, sub_key = key.partition("__")
            if head not in valid:
                raise ValueError(
                    f"Invalid parameter {head!r} for estimator {type(self).__name__}. "
                    f"Valid parameters are: {sorted(self._get_param_names())!r}."
                )
            if sep:
                nested.setdefault(head, {})[sub_key] = value
            else:
                setattr(self, head, value)
                valid[head] = value
        for head, sub_params in nested.items():
            valid[head].set_params(**sub_params)
        return self

    def __repr__(self) -> str:
        defaults = {
            p.name: p.default
            for p in inspect.signature(type(self).__init__).parameters.values()
            if p.default is not inspect.Parameter.empty
        }
        changed = []
        for key in self._get_param_names():
            value = getattr(self, key)
            default = defaults.get(key, inspect.Parameter.empty)
            if default is inspect.Parameter.empty or not _equal(value, default):
                changed.append(f"{key}={value!r}")
        return f"{type(self).__name__}({', '.join(changed)})"

    def _check_is_fitted(self) -> None:
        check_is_fitted(self)

    def __sklearn_tags__(self) -> Any:
        """Describe the estimator to scikit-learn 1.6 or newer.

        scikit-learn calls this method itself (in cross-validation, for
        example), so the import below only runs when scikit-learn is
        installed; investval does not depend on it.
        """
        from sklearn.utils import Tags, TargetTags

        return Tags(
            estimator_type=None,
            target_tags=TargetTags(required=False),
            transformer_tags=None,
            regressor_tags=None,
            classifier_tags=None,
        )


def _equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        result = a == b
        if isinstance(result, np.ndarray):
            return bool(result.all())
        return bool(result)
    except Exception:  # comparison of exotic objects; treat as changed
        return False


def check_is_fitted(estimator: Any, attributes: list[str] | None = None) -> None:
    """Raise :class:`~investval.exceptions.NotFittedError` if not fitted.

    An estimator counts as fitted when it has at least one attribute whose
    name ends with an underscore and does not start with one, the rule used
    by scikit-learn.

    Parameters
    ----------
    estimator : BaseEstimator
        Estimator to check.
    attributes : list of str, optional
        Require these specific attributes instead.

    Raises
    ------
    NotFittedError
        If the estimator has not been fitted.

    Examples
    --------
    >>> from investval.base import BaseEstimator, check_is_fitted
    >>> class Model(BaseEstimator):
    ...     def fit(self):
    ...         self.coef_ = 1.0
    ...         return self
    >>> check_is_fitted(Model().fit())
    >>> try:
    ...     check_is_fitted(Model())
    ... except Exception as exc:
    ...     print(type(exc).__name__)
    NotFittedError
    """
    if attributes is not None:
        fitted = all(hasattr(estimator, attr) for attr in attributes)
    else:
        fitted = any(k.endswith("_") and not k.startswith("_") for k in vars(estimator))
    if not fitted:
        raise NotFittedError(
            f"This {type(estimator).__name__} instance is not fitted yet. "
            "Call 'fit' with appropriate arguments before using this estimator."
        )


def clone(estimator: Any) -> Any:
    """Construct a new unfitted estimator with the same hyper-parameters.

    Equivalent to :func:`sklearn.base.clone` for investval estimators;
    lists, tuples and sets of estimators are cloned element by element.

    Parameters
    ----------
    estimator : BaseEstimator or collection of them
        Estimator to copy.

    Returns
    -------
    BaseEstimator
        A fresh, unfitted copy.

    Examples
    --------
    >>> from investval.base import BaseEstimator, clone
    >>> class Model(BaseEstimator):
    ...     def __init__(self, alpha=1.0):
    ...         self.alpha = alpha
    >>> clone(Model(alpha=2.0))
    Model(alpha=2.0)
    """
    if isinstance(estimator, (list, tuple, set, frozenset)):
        return type(estimator)(clone(e) for e in estimator)
    if not hasattr(estimator, "get_params") or isinstance(estimator, type):
        return copy.deepcopy(estimator)
    params = estimator.get_params(deep=False)
    new_params = {k: clone(v) for k, v in params.items()}
    return type(estimator)(**new_params)


class RegressorMixin:
    """Mixin adding :meth:`score` (coefficient of determination) to regressors."""

    # Read by scikit-learn before version 1.6.
    _estimator_type = "regressor"

    def __sklearn_tags__(self) -> Any:
        """Describe the estimator to scikit-learn 1.6 or newer as a regressor."""
        from sklearn.utils import RegressorTags

        tags = super().__sklearn_tags__()  # type: ignore[misc]
        tags.estimator_type = "regressor"
        tags.regressor_tags = RegressorTags()
        tags.target_tags.required = True
        return tags

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Return the coefficient of determination :math:`R^2` of the prediction.

        Parameters
        ----------
        X : array_like or pandas.DataFrame of shape (n_samples, n_features)
            Test samples.
        y : array_like or pandas.Series of shape (n_samples,)
            True values. When both ``y`` and the predictions are Series
            (the estimator was given a DataFrame), they are matched by
            label, so a reordered ``y`` scores the same.
        sample_weight : array_like or pandas.Series of shape (n_samples,), optional
            Sample weights; a Series is matched by label like ``y``.

        Returns
        -------
        float
            :math:`R^2 = 1 - SS_{res} / SS_{tot}`; 1.0 is a perfect fit.

        Raises
        ------
        ValueError
            If ``y`` and the predictions are Series with different labels.
        """
        predictions = self.predict(X)  # type: ignore[attr-defined]
        y = align_periods(predictions, y, ("the predictions", "y"))
        sample_weight = align_periods(
            predictions, sample_weight, ("the predictions", "sample_weight")
        )
        y_true = np.asarray(y, dtype=np.float64).ravel()
        y_pred = np.asarray(predictions, dtype=np.float64).ravel()
        w = (
            np.ones_like(y_true)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        mean = np.average(y_true, weights=w)
        ss_res = float(np.sum(w * (y_true - y_pred) ** 2))
        ss_tot = float(np.sum(w * (y_true - mean) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - ss_res / ss_tot
