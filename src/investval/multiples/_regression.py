r"""Sector and market regressions of multiples on fundamentals (ch. 17-20).

When comparable firms differ on more than one fundamental, a multiple can
be regressed on those fundamentals across firms; the fitted equation gives
each firm the multiple its growth, risk and payout justify, and a firm that
trades below (above) its predicted multiple is cheap (expensive) relative
to the group (ch. 17, "Sector regressions" and "Market regressions"). The
same regression over the whole market lets a firm be compared with firms
outside its sector and tells whether a whole sector is over- or
undervalued.

:class:`MultiplesRegression` estimates such an equation by ordinary least
squares and reports what the book prints next to every regression: the
coefficients, their t-statistics and the R-squared.

The regressions the book prints are available by name
(:func:`published_regression`, :func:`published_regressions`) and can be
evaluated for a firm with :func:`predicted_multiple`. They describe the
markets of their dates (mostly 2000-2011) and reproduce the book's
examples; re-estimate them on current data for real work.

References
----------
.. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012), ch. 17,
   "Statistical techniques"; ch. 18-20, "Market regressions".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .._results import Result
from .._validation import check_option, finalize
from ..base import BaseEstimator, RegressorMixin, check_is_fitted
from ._inputs import prepare_inputs

__all__ = [
    "MultiplesRegression",
    "PublishedRegression",
    "predicted_multiple",
    "published_regression",
    "published_regressions",
]


def _design(X: Any) -> tuple[pd.DataFrame, bool]:
    """Return ``X`` as a DataFrame and whether it carried column names."""
    if isinstance(X, pd.DataFrame):
        frame = X.copy()
        frame.columns = [str(c) for c in frame.columns]
        return frame, True
    if isinstance(X, pd.Series):
        name = "x0" if X.name is None else str(X.name)
        return X.to_frame(name), X.name is not None
    try:
        values = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("X must contain numbers") from exc
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError(f"X must be two-dimensional; got shape {values.shape}")
    columns = [f"x{j}" for j in range(values.shape[1])]
    return pd.DataFrame(values, columns=columns), False


def _target(y: Any) -> pd.Series:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y must be one-dimensional (one multiple per firm)")
        y = y.iloc[:, 0]
    if isinstance(y, pd.Series):
        return y.astype(np.float64)
    try:
        values = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("y must contain numbers") from exc
    if values.ndim != 1:
        raise ValueError("y must be one-dimensional (one multiple per firm)")
    return pd.Series(values)


class MultiplesRegression(RegressorMixin, BaseEstimator):
    r"""Cross-sectional regression of a multiple on its fundamentals.

    Fits :math:`M_i = a + b_1 X_{1i} + \dots + b_k X_{ki} + \varepsilon_i`
    across firms by ordinary least squares, where :math:`M` is a multiple
    (PE, PBV, PS, EV/EBITDA, ...) and :math:`X_j` are the fundamentals that
    drive it: expected growth, payout, risk (beta or the standard deviation
    of returns), return on equity, margins. Applied to the firms of one
    sector it is the book's *sector regression*; applied to the whole
    market, the *market regression* (ch. 17-20). The prediction for a firm
    is the multiple justified by its fundamentals; comparing it with the
    actual multiple (:meth:`mispricing`) flags over- and undervalued firms.

    Parameters
    ----------
    fit_intercept : bool, default True
        Estimate an intercept.
    missing : {"drop", "raise"}, default "drop"
        What :meth:`fit` does with firms that have a missing or infinite
        value (a multiple that is not meaningful, an unknown fundamental):
        ``"drop"`` leaves them out, ``"raise"`` raises ``ValueError``.

    Attributes
    ----------
    coef_ : pandas.Series
        Slope on each fundamental, indexed by the feature names (the
        columns of ``X``, or ``x0``, ``x1``, ... for an array).
    intercept_ : float
        Intercept; 0.0 when ``fit_intercept`` is False.
    coef_standard_error_ : pandas.Series
        Standard errors of the slopes.
    intercept_standard_error_ : float
        Standard error of the intercept; ``nan`` without an intercept.
    coef_t_statistic_ : pandas.Series
        t-statistics of the slopes (the numbers in brackets under the
        book's regressions; a magnitude above about 2 means the relation is
        statistically significant).
    intercept_t_statistic_ : float
        t-statistic of the intercept; ``nan`` without an intercept.
    r2_ : float
        Coefficient of determination: the share of the differences in the
        multiple across firms explained by the fundamentals.
    adjusted_r2_ : float
        R-squared adjusted for the number of fundamentals.
    residual_std_ : float
        Standard error of the regression (residual standard deviation with
        :math:`n - p` degrees of freedom).
    residuals_ : pandas.Series
        Actual minus fitted multiple of each firm used in the fit, with the
        firm labels of ``y`` (or of ``X``).
    n_observations_ : int
        Number of firms used.
    degrees_of_freedom_ : int
        Residual degrees of freedom, :math:`n - p`.
    n_features_in_ : int
        Number of fundamentals.
    feature_names_in_ : ndarray of str
        Names of the fundamentals, when ``X`` was a DataFrame or a named
        Series.

    See Also
    --------
    investval.risk.FactorRegression : The same least squares for factor
        models.

    Notes
    -----
    Standard errors come from :math:`s^2 (D^\top D)^{-1}`, with :math:`D`
    the design matrix and :math:`s^2` the residual variance; p-values from
    the t distribution with :math:`n - p` degrees of freedom.

    The book's caveats: the fundamentals are often correlated with each
    other (multicollinearity makes individual coefficients unreliable even
    when the R-squared is high), the relation between a multiple and its
    fundamentals is rarely linear (regressing on the logarithm of growth
    often gives better residuals) and the coefficients drift from year to
    year, so a regression must be re-estimated with current data.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Sector regressions" and "Market regressions"; ch. 18,
       "PE ratios: cross-sectional regressions".

    Examples
    --------
    Beverage firms in 2001 (book illustration 17.2): trailing PE regressed
    on the standard deviation of stock prices and expected EPS growth.

    >>> import pandas as pd
    >>> from investval.multiples import MultiplesRegression
    >>> firms = pd.DataFrame(
    ...     {
    ...         "pe": [
    ...             29.18,
    ...             43.65,
    ...             24.31,
    ...             16.24,
    ...             21.76,
    ...             8.96,
    ...             8.94,
    ...             10.07,
    ...             23.02,
    ...             33.00,
    ...             44.33,
    ...             10.59,
    ...             25.19,
    ...             16.47,
    ...             37.14,
    ...             9.70,
    ...         ],
    ...         "standard_deviation": [
    ...             0.2058,
    ...             0.2188,
    ...             0.2292,
    ...             0.2366,
    ...             0.2408,
    ...             0.2470,
    ...             0.2574,
    ...             0.2943,
    ...             0.2952,
    ...             0.3135,
    ...             0.3551,
    ...             0.3958,
    ...             0.4426,
    ...             0.4584,
    ...             0.5134,
    ...             0.6245,
    ...         ],
    ...         "growth": [
    ...             0.095,
    ...             0.155,
    ...             0.11,
    ...             0.075,
    ...             0.14,
    ...             0.035,
    ...             0.03,
    ...             0.115,
    ...             0.10,
    ...             0.105,
    ...             0.19,
    ...             0.1713,
    ...             0.115,
    ...             0.14,
    ...             0.27,
    ...             0.17,
    ...         ],
    ...     }
    ... )
    >>> est = MultiplesRegression().fit(
    ...     firms[["standard_deviation", "growth"]], firms["pe"]
    ... )
    >>> round(est.intercept_, 2), est.coef_.round(2).to_dict(), round(est.r2_, 2)
    (20.88, {'standard_deviation': -63.98, 'growth': 183.24}, 0.51)
    >>> est.summary()["t_statistic"].round(2)
    intercept             3.01
    standard_deviation   -2.63
    growth                3.66
    Name: t_statistic, dtype: float64

    The PE justified for Coca-Cola (standard deviation 35.51 %, growth
    19 %), against an actual PE of 44.33:

    >>> round(est.predict({"standard_deviation": 0.3551, "growth": 0.19}), 2)
    32.97
    """

    def __init__(self, *, fit_intercept: bool = True, missing: str = "drop") -> None:
        self.fit_intercept = fit_intercept
        self.missing = missing

    def fit(self, X: Any, y: Any) -> MultiplesRegression:
        """Estimate the regression by ordinary least squares.

        Parameters
        ----------
        X : pandas.DataFrame, pandas.Series or array_like
            Fundamentals, one row per firm and one column per fundamental
            (a Series or 1-D array is a single fundamental). Use decimals
            for rates (0.19 for 19 % growth), as the book's regressions do.
        y : pandas.Series or array_like of shape (n_firms,)
            The multiple of each firm. With pandas inputs ``X`` and ``y``
            are aligned on their index (firm labels).

        Returns
        -------
        self : MultiplesRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``missing`` is not an option, the numbers of firms differ, a
            value is missing and ``missing="raise"``, there are not more
            firms than parameters, or the fundamentals are collinear.
        TypeError
            If the inputs are not numeric.
        """
        check_option(self.missing, "missing", ("drop", "raise"))
        frame, named = _design(X)
        target = _target(y)
        pandas_pair = isinstance(X, (pd.DataFrame, pd.Series)) and isinstance(
            y, (pd.Series, pd.DataFrame)
        )
        if pandas_pair:
            frame, target = frame.align(target, join="outer", axis=0)
        else:
            if frame.shape[0] != target.shape[0]:
                raise ValueError(
                    "X and y must have the same number of firms; got "
                    f"{frame.shape[0]} and {target.shape[0]}"
                )
            if isinstance(X, (pd.DataFrame, pd.Series)):
                target.index = frame.index
            else:
                frame.index = target.index
        try:
            values = frame.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError("X must contain numbers") from exc
        response = target.to_numpy(dtype=np.float64)
        finite = np.isfinite(response) & np.all(np.isfinite(values), axis=1)
        if not finite.all():
            if self.missing == "raise":
                raise ValueError(
                    f"{int((~finite).sum())} firm(s) have missing or infinite "
                    "values; drop them or use missing='drop'"
                )
            values, response = values[finite], response[finite]
        index = target.index[finite]
        n, k = values.shape
        design = np.column_stack([np.ones(n), values]) if self.fit_intercept else values
        p = design.shape[1]
        if n <= p:
            raise ValueError(
                f"need more observations ({n}) than parameters ({p}) to estimate "
                "standard errors"
            )
        coef, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
        if rank < p:
            raise ValueError(
                "the fundamentals are collinear (rank-deficient design matrix)"
            )
        fitted = design @ coef
        residuals = response - fitted
        ss_res = float(residuals @ residuals)
        dof = n - p
        s2 = ss_res / dof
        se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(design.T @ design)), 0.0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = coef / se
        names = list(frame.columns)
        slopes = slice(1, None) if self.fit_intercept else slice(None)
        self.coef_ = pd.Series(coef[slopes], index=names, name="coef")
        self.coef_standard_error_ = pd.Series(
            se[slopes], index=names, name="standard_error"
        )
        self.coef_t_statistic_ = pd.Series(t[slopes], index=names, name="t_statistic")
        if self.fit_intercept:
            self.intercept_ = float(coef[0])
            self.intercept_standard_error_ = float(se[0])
            self.intercept_t_statistic_ = float(t[0])
        else:
            self.intercept_ = 0.0
            self.intercept_standard_error_ = float("nan")
            self.intercept_t_statistic_ = float("nan")
        centre = response.mean() if self.fit_intercept else 0.0
        ss_tot = float(np.sum((response - centre) ** 2))
        if ss_tot == 0.0:
            self.r2_ = 1.0 if ss_res == 0.0 else 0.0
        else:
            self.r2_ = 1.0 - ss_res / ss_tot
        df_total = n - 1 if self.fit_intercept else n
        self.adjusted_r2_ = 1.0 - (1.0 - self.r2_) * df_total / dof
        self.residual_std_ = float(np.sqrt(s2))
        self.residuals_ = pd.Series(residuals, index=index, name="residual")
        self.n_observations_ = int(n)
        self.degrees_of_freedom_ = int(dof)
        self.n_features_in_ = int(k)
        if named:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def _names(self) -> list[str]:
        return list(self.coef_.index)

    def predict(self, X: Any) -> Any:
        r"""Multiple justified by the fundamentals.

        Parameters
        ----------
        X : pandas.DataFrame, pandas.Series, mapping, float or array_like
            Fundamentals of the firms to price. A DataFrame needs the
            columns seen during :meth:`fit` (selected by name, in any
            order; other columns are ignored). A mapping, or a Series whose
            index contains every feature name (a row of such a table),
            describes a single firm; other entries are ignored. With a
            single fundamental, any other Series, a 1-D array or a list
            gives its value across firms and a number its value for one
            firm. With several fundamentals, a 1-D array of length
            ``n_features_in_`` is one firm.

        Returns
        -------
        float, ndarray or pandas.Series
            :math:`a + \sum_j b_j X_j`: a float for a single firm, a Series
            with the index of a DataFrame (or of a Series of firms), an
            array otherwise.

        Raises
        ------
        ValueError
            If fundamentals seen during :meth:`fit` are missing or the
            number of columns differs.
        """
        check_is_fitted(self)
        names = self._names()
        coef = self.coef_.to_numpy()
        if isinstance(X, Mapping):
            firm = {str(key): value for key, value in X.items()}
            missing = [name for name in names if name not in firm]
            if missing:
                raise ValueError(f"missing fundamentals: {missing}")
            row = np.array([float(firm[name]) for name in names])
            return float(self.intercept_ + row @ coef)
        if isinstance(X, pd.Series):
            labelled = X.set_axis([str(key) for key in X.index])
            if set(names) <= set(labelled.index):
                one = labelled[names].to_numpy(dtype=np.float64, na_value=np.nan)
                return float(self.intercept_ + one @ coef)
            if self.n_features_in_ != 1:
                missing = [name for name in names if name not in labelled.index]
                raise ValueError(
                    "a Series is one firm, indexed by the feature names "
                    f"(or one fundamental across firms for a model with a single "
                    f"fundamental); X lacks the fundamentals {missing}"
                )
            across = X.to_numpy(dtype=np.float64, na_value=np.nan)
            return pd.Series(self.intercept_ + across * coef[0], index=X.index)
        if isinstance(X, pd.DataFrame):
            columns = [str(c) for c in X.columns]
            missing = [name for name in names if name not in columns]
            if missing:
                if hasattr(self, "feature_names_in_"):
                    raise ValueError(f"X lacks the fundamentals {missing}")
                if X.shape[1] != self.n_features_in_:
                    raise ValueError(
                        f"X has {X.shape[1]} columns, but MultiplesRegression was "
                        f"fitted with {self.n_features_in_}"
                    )
                table = X.to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                renamed = X.set_axis(columns, axis=1)
                table = renamed[names].to_numpy(dtype=np.float64, na_value=np.nan)
            return pd.Series(self.intercept_ + table @ coef, index=X.index)
        values = np.asarray(X, dtype=np.float64)
        if values.ndim == 0:
            if self.n_features_in_ == 1:
                return float(self.intercept_ + float(values) * coef[0])
            raise ValueError(
                "X is a single number, but MultiplesRegression was fitted with "
                f"{self.n_features_in_} fundamentals"
            )
        if values.ndim == 1:
            if self.n_features_in_ == 1:
                return self.intercept_ + values * coef[0]
            if values.shape[0] == self.n_features_in_:
                return float(self.intercept_ + values @ coef)
            raise ValueError(
                f"X has {values.shape[0]} values, but MultiplesRegression was "
                f"fitted with {self.n_features_in_} fundamentals"
            )
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have {self.n_features_in_} columns; got shape {values.shape}"
            )
        return self.intercept_ + values @ coef

    def summary(self) -> pd.DataFrame:
        """Coefficient table: estimates, standard errors, t-statistics, p-values.

        Returns
        -------
        pandas.DataFrame
            One row for the intercept (when fitted) and one per fundamental;
            columns ``coefficient``, ``standard_error``, ``t_statistic`` and
            ``p_value`` (two-sided).
        """
        check_is_fitted(self)
        coef = self.coef_.to_numpy()
        se = self.coef_standard_error_.to_numpy()
        index = self._names()
        if self.fit_intercept:
            coef = np.concatenate([[self.intercept_], coef])
            se = np.concatenate([[self.intercept_standard_error_], se])
            index = ["intercept", *index]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = coef / se
        p_value = 2.0 * stats.t.sf(np.abs(t), self.degrees_of_freedom_)
        return pd.DataFrame(
            {
                "coefficient": coef,
                "standard_error": se,
                "t_statistic": t,
                "p_value": p_value,
            },
            index=index,
        )

    def mispricing(self, X: Any, y: Any) -> pd.DataFrame:
        """Actual against predicted multiples: who is cheap, who is expensive.

        A firm whose actual multiple is below the one its fundamentals
        justify is undervalued relative to the group used in the regression
        (ch. 17, "Market regressions"); the conclusion holds only as far as
        the group is priced correctly on average.

        Parameters
        ----------
        X : pandas.DataFrame, pandas.Series, mapping or array_like
            Fundamentals of the firms, in any form :meth:`predict` accepts.
        y : pandas.Series, float or array_like
            Actual multiples of the same firms: aligned on the index when
            ``X`` gives a Series of predictions (a DataFrame or a Series of
            firms) and ``y`` is a pandas object, paired by position
            otherwise.

        Returns
        -------
        pandas.DataFrame
            Columns ``actual``, ``predicted``, ``difference`` (actual minus
            predicted; positive means overvalued) and
            ``relative_difference`` (actual over predicted, minus one;
            ``nan`` when the predicted multiple is not positive, which the
            book reports as not meaningful). The index holds the firm labels
            of ``X``, else those of ``y`` (as in :meth:`fit`), else positions.

        Raises
        ------
        ValueError
            If ``X`` and ``y`` pair by position and differ in length, or
            as :meth:`predict`.
        """
        check_is_fitted(self)
        predicted = self.predict(X)
        target = _target(np.reshape(y, 1) if np.ndim(y) == 0 else y)
        if isinstance(predicted, pd.Series):
            if isinstance(y, (pd.Series, pd.DataFrame)):
                predicted, target = predicted.align(target, join="outer")
            elif len(target) == len(predicted):
                target.index = predicted.index
        fitted = np.atleast_1d(np.asarray(predicted, dtype=np.float64))
        if fitted.shape != target.shape:
            raise ValueError(
                "X and y must have the same number of firms; got "
                f"{fitted.size} and {target.size}"
            )
        actual = target.to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(fitted > 0.0, actual / fitted - 1.0, np.nan)
        return pd.DataFrame(
            {
                "actual": actual,
                "predicted": fitted,
                "difference": actual - fitted,
                "relative_difference": relative,
            },
            index=target.index,
        )


# ---------------------------------------------------------------------------
# Regressions printed in the book
# ---------------------------------------------------------------------------

_BOOK = "A. Damodaran, Investment Valuation, 3rd ed. (Wiley, 2012)"

# Every regression of a multiple on fundamentals printed in chapters 17-20,
# in the library's units: rates, margins, ratios and growth as decimals.
# t-statistics carry the sign of their coefficient (the book prints them
# unsigned); None where the book prints none. Pages are those of the
# Russian edition (Альпина Паблишер, 2025).
_PUBLISHED: dict[str, dict[str, Any]] = {
    "pe_beverages_2001": {
        "multiple": "pe",
        "coefficients": {
            "intercept": 20.87,
            "standard_deviation": -63.98,
            "growth": 183.24,
        },
        "t_statistics": {
            "intercept": 3.01,
            "standard_deviation": -2.63,
            "growth": 3.66,
        },
        "r2": 0.51,
        "n_observations": 16,
        "sample": "16 beverage firms (Value Line)",
        "as_of": "2001",
        "source": "ch. 17, illustration 17.2, p. 646",
        "note": "trailing PE; standard deviation of stock prices; expected EPS "
        "growth 2002-2006",
    },
    "earnings_yield_sp500_1960_2010": {
        "multiple": "earnings_yield",
        "coefficients": {
            "intercept": 0.0261,
            "treasury_bond_rate": 0.6869,
            "term_spread": -0.3655,
        },
        "t_statistics": {
            "intercept": 3.28,
            "treasury_bond_rate": 6.41,
            "term_spread": -1.50,
        },
        "r2": 0.478,
        "n_observations": 51,
        "sample": "S&P 500 index, year ends",
        "as_of": "1960-2010",
        "source": "ch. 18, illustration 18.4, p. 663",
        "note": "earnings yield E/P = 1/PE; term_spread is the T-bond rate minus "
        "the T-bill rate (the book's forecast plugs the T-bill rate itself into "
        "this term)",
    },
    "pe_developed_markets_2000": {
        "multiple": "pe",
        "coefficients": {
            "intercept": 42.62,
            "long_term_rate": -360.9,
            "term_spread": 846.61,
        },
        "t_statistics": {
            "intercept": 2.78,
            "long_term_rate": -1.41,
            "term_spread": 1.08,
        },
        "r2": 0.59,
        "n_observations": 12,
        "sample": "12 developed equity markets",
        "as_of": "July 2000",
        "source": "ch. 18, illustration 18.6, pp. 665-666",
        "note": "long_term_rate: 10-year government bond rate; term_spread: "
        "10-year minus 2-year rate; the printed data give a t-statistic of 1.42 "
        "for the long-term rate (printed 1.41)",
    },
    "pe_emerging_markets_2000": {
        "multiple": "pe",
        "coefficients": {
            "intercept": 16.16,
            "interest_rate": -7.94,
            "real_growth": 154.40,
            "country_risk": -0.112,
        },
        "t_statistics": {
            "intercept": 3.61,
            "interest_rate": -0.52,
            "real_growth": 2.38,
            "country_risk": -1.78,
        },
        "r2": 0.74,
        "n_observations": 16,
        "sample": "16 emerging equity markets",
        "as_of": "end of 2000",
        "source": "ch. 18, illustration 18.7, pp. 666-667",
        "note": "country_risk: sovereign risk score of The Economist, 0 (safest) "
        "to 100; real_growth: expected real GDP growth",
    },
    "pe_telecom_adr_2000": {
        "multiple": "pe",
        "coefficients": {
            "intercept": 13.12,
            "growth": 121.22,
            "emerging_market": -13.85,
        },
        "t_statistics": {"intercept": 3.78, "growth": 6.29, "emerging_market": -3.84},
        "r2": 0.66,
        "n_observations": 25,
        "sample": "25 telecommunication firms listed as ADRs in the US",
        "as_of": "September 2000",
        "source": "ch. 18, illustration 18.8, pp. 667-669",
        "note": "trailing PE; growth: analysts' expected EPS growth, next five "
        "years; emerging_market: 1 for a firm from an emerging market, else 0",
    },
    "pe_us_2011": {
        "multiple": "pe",
        "coefficients": {
            "intercept": -6.37,
            "growth": 83.56,
            "beta": 5.06,
            "payout_ratio": 5.83,
        },
        "t_statistics": {
            "intercept": -5.85,
            "growth": 16.93,
            "beta": 8.18,
            "payout_ratio": 4.29,
        },
        "r2": 0.198,
        "n_observations": 1608,
        "sample": "all US firms (Compustat, betas from CRSP)",
        "as_of": "January 2011",
        "source": "ch. 18, p. 671",
        "note": "growth: expected, next five years; beta: past five years; payout: "
        "last four quarters. Illustration 18.9 applies it with +6.37, a beta "
        "coefficient of 16.44 and the beta and payout coefficients swapped",
    },
    "peg_us_2011": {
        "multiple": "peg",
        "coefficients": {
            "intercept": -1.07,
            "log_growth": -1.18,
            "beta": 0.57,
            "payout_ratio": 0.54,
        },
        "t_statistics": {
            "intercept": -6.53,
            "log_growth": -18.51,
            "beta": 8.55,
            "payout_ratio": 3.57,
        },
        "r2": 0.251,
        "n_observations": 1608,
        "sample": "all US firms",
        "as_of": "January 2011",
        "source": "ch. 18, p. 684",
        "note": "log_growth: natural logarithm of expected growth as a decimal "
        "(the text calls it a PE regression)",
    },
    "peg_beverages_2001": {
        "multiple": "peg",
        "coefficients": {
            "intercept": 3.61,
            "growth": -2.86,
            "standard_deviation": -3.75,
        },
        "t_statistics": {
            "intercept": 6.86,
            "growth": -0.75,
            "standard_deviation": -2.04,
        },
        "r2": None,
        "n_observations": 16,
        "sample": "16 beverage firms (Value Line)",
        "as_of": "2001",
        "source": "ch. 18, illustration 18.11, p. 685",
        "note": "the book prints -3.38 for the standard deviation; re-estimating "
        "on its printed data gives -3.75 with the printed intercept, growth "
        "coefficient and t-statistics (R-squared 0.447, not printed)",
    },
    "ev_to_ebitda_steel_2001": {
        "multiple": "ev_to_ebitda",
        "coefficients": {
            "intercept": 8.65,
            "tax_rate": -8.08,
            "depreciation_to_ebitda": -7.20,
        },
        "t_statistics": {
            "intercept": None,
            "tax_rate": None,
            "depreciation_to_ebitda": None,
        },
        "r2": 0.30,
        "n_observations": 27,
        "sample": "27 US steel firms",
        "as_of": "March 2001",
        "source": "ch. 18, illustration 18.16, pp. 699-700",
        "note": "the book prints -7.2 on the tax rate and -8.08 on D&A / EBITDA; "
        "its printed data give 8.644 - 8.070 tax - 7.194 D&A/EBITDA, so the "
        "labels are swapped; 30 % is the adjusted R-squared (0.351 unadjusted)",
    },
    "pe_value_line_1993": {
        "multiple": "pe",
        "coefficients": {
            "intercept": 18.69,
            "growth": 6.95,
            "beta": -0.5082,
            "payout_ratio": -0.4262,
        },
        "t_statistics": {
            "intercept": None,
            "growth": None,
            "beta": None,
            "payout_ratio": None,
        },
        "r2": 0.35,
        "n_observations": None,
        "sample": "Value Line firms",
        "as_of": "April 1993",
        "source": "ch. 18, review question 7, p. 705",
        "note": "the book's growth coefficient 0.0695 is per percentage point of "
        "growth; stored per unit of decimal growth",
    },
    "pbv_oil_2000": {
        "multiple": "pbv",
        "coefficients": {"intercept": 1.043, "roe": 10.24},
        "t_statistics": {"intercept": 2.97, "roe": 4.46},
        "r2": 0.486,
        "n_observations": 23,
        "sample": "23 integrated oil companies",
        "as_of": "September 2000",
        "source": "ch. 19, illustration 19.6, p. 726",
        "note": "",
    },
    "pbv_oil_2000_risk": {
        "multiple": "pbv",
        "coefficients": {"intercept": 2.21, "roe": 8.22, "standard_deviation": -2.63},
        "t_statistics": {"intercept": 2.16, "roe": 2.92, "standard_deviation": -1.21},
        "r2": 0.52,
        "n_observations": 23,
        "sample": "23 integrated oil companies",
        "as_of": "September 2000",
        "source": "ch. 19, illustration 19.6, p. 726",
        "note": "standard deviation of stock prices",
    },
    "pbv_us_2011": {
        "multiple": "pbv",
        "coefficients": {
            "intercept": -0.06,
            "roe": 11.58,
            "payout_ratio": 0.61,
            "beta": 0.29,
            "growth": 8.85,
        },
        "t_statistics": {
            "intercept": -0.45,
            "roe": 39.61,
            "payout_ratio": 4.09,
            "beta": 4.29,
            "growth": 17.60,
        },
        "r2": 0.432,
        "n_observations": None,
        "sample": "all US firms",
        "as_of": "January 2011",
        "source": "ch. 19, p. 729",
        "note": "growth: analysts' expected growth, next five years",
    },
    "pbv_europe_2011": {
        "multiple": "pbv",
        "coefficients": {
            "intercept": 1.49,
            "growth": 0.98,
            "payout_ratio": 0.32,
            "beta": -0.55,
            "roe": 7.89,
        },
        "t_statistics": None,
        "r2": 0.44,
        "n_observations": None,
        "sample": "European firms",
        "as_of": "January 2011",
        "source": "ch. 19, table 19.1, p. 730",
        "note": "only statistically significant variables kept",
    },
    "pbv_japan_2011": {
        "multiple": "pbv",
        "coefficients": {"intercept": 0.87, "roe": 6.09},
        "t_statistics": None,
        "r2": 0.282,
        "n_observations": None,
        "sample": "Japanese firms",
        "as_of": "January 2011",
        "source": "ch. 19, table 19.1, p. 730",
        "note": "only statistically significant variables kept",
    },
    "pbv_emerging_markets_2011": {
        "multiple": "pbv",
        "coefficients": {
            "intercept": 0.87,
            "growth": 1.17,
            "payout_ratio": 0.57,
            "roe": 7.20,
        },
        "t_statistics": None,
        "r2": 0.281,
        "n_observations": None,
        "sample": "emerging market firms",
        "as_of": "January 2011",
        "source": "ch. 19, table 19.1, p. 730",
        "note": "only statistically significant variables kept",
    },
    "log_pbv_wilcox_1981": {
        "multiple": "log10_pbv",
        "coefficients": {"intercept": -1.0, "roe": 7.51},
        "t_statistics": None,
        "r2": None,
        "n_observations": 949,
        "sample": "Value Line stocks (J. Wilcox, 1984)",
        "as_of": "1981",
        "source": "ch. 19, p. 728",
        "note": "dependent variable: base-10 logarithm of the PBV",
    },
    "pbv_review_question_19_6": {
        "multiple": "pbv",
        "coefficients": {
            "intercept": 0.88,
            "payout_ratio": 0.82,
            "growth": 7.79,
            "beta": -0.41,
            "roe": 13.81,
        },
        "t_statistics": None,
        "r2": 0.65,
        "n_observations": None,
        "sample": "not stated",
        "as_of": "not stated",
        "source": "ch. 19, review question 6, pp. 747-748",
        "note": "",
    },
    "ev_to_invested_capital_us_2011": {
        "multiple": "ev_to_invested_capital",
        "coefficients": {
            "intercept": 1.48,
            "revenue_growth": 7.20,
            "debt_to_capital": -2.31,
            "roc": 6.99,
        },
        "t_statistics": {
            "intercept": 13.04,
            "revenue_growth": 7.96,
            "debt_to_capital": -12.32,
            "roc": 23.55,
        },
        "r2": 0.57,
        "n_observations": None,
        "sample": "all US firms",
        "as_of": "January 2011",
        "source": "ch. 19, p. 741",
        "note": "debt_to_capital: total debt over total debt plus market value of "
        "equity; roc: return on invested capital",
    },
    "ev_to_sales_specialty_retailers_2000": {
        "multiple": "ev_to_sales",
        "coefficients": {"intercept": 0.0563, "after_tax_operating_margin": 6.6287},
        "t_statistics": {"intercept": 0.72, "after_tax_operating_margin": 10.39},
        "r2": 0.399,
        "n_observations": 162,
        "sample": "162 US specialty retailers",
        "as_of": "July 2000",
        "source": "ch. 20, illustration 20.11, p. 777",
        "note": "",
    },
    "ev_to_sales_specialty_retailers_2000_log": {
        "multiple": "ev_to_sales",
        "coefficients": {"intercept": 1.8313, "log_after_tax_operating_margin": 0.4339},
        "t_statistics": {"intercept": 10.76, "log_after_tax_operating_margin": 6.89},
        "r2": 0.224,
        "n_observations": None,
        "sample": "US specialty retailers",
        "as_of": "July 2000",
        "source": "ch. 20, illustration 20.11, p. 777",
        "note": "log_after_tax_operating_margin: natural logarithm of the margin as "
        "a decimal",
    },
    "ev_to_sales_specialty_retailers_2000_risk": {
        "multiple": "ev_to_sales",
        "coefficients": {
            "intercept": -0.6209,
            "after_tax_operating_margin": 7.21,
            "operating_income_volatility": -0.0209,
            "growth": 3.1460,
        },
        "t_statistics": {
            "intercept": -3.47,
            "after_tax_operating_margin": 10.34,
            "operating_income_volatility": -0.22,
            "growth": 4.91,
        },
        "r2": 0.5009,
        "n_observations": 124,
        "sample": "124 US specialty retailers",
        "as_of": "July 2000",
        "source": "ch. 20, illustration 20.11, p. 777",
        "note": "operating_income_volatility: standard deviation of operating "
        "income over the previous five years (units not stated); growth: "
        "expected earnings growth, next five years",
    },
    "ps_internet_retailers_2000": {
        "multiple": "ps",
        "coefficients": {"intercept": 44.4495, "net_margin": -0.7331},
        "t_statistics": {"intercept": 4.39, "net_margin": -1.20},
        "r2": 0.0022,
        "n_observations": None,
        "sample": "US internet retailers",
        "as_of": "2000",
        "source": "ch. 20, illustration 20.12, p. 777",
        "note": "units of the net margin not stated; the margin explains almost "
        "nothing for these money-losing firms",
    },
    "ps_internet_retailers_2000_revenue": {
        "multiple": "ps",
        "coefficients": {
            "intercept": 37.18,
            "log_revenue": -4.34,
            "cash_to_ebitda": 0.75,
            "revenue_growth": 8.37,
        },
        "t_statistics": {
            "intercept": 1.85,
            "log_revenue": -0.95,
            "cash_to_ebitda": 4.18,
            "revenue_growth": 1.06,
        },
        "r2": 0.1383,
        "n_observations": 117,
        "sample": "117 US internet retailers",
        "as_of": "2000",
        "source": "ch. 20, illustration 20.12, p. 778",
        "note": "log_revenue: natural logarithm of revenue in $ million (the "
        "book's example writes ln(1.92) for revenue of $1.92 billion); "
        "cash_to_ebitda: cash over the absolute value of EBITDA",
    },
    "ps_grocery_2007": {
        "multiple": "ps",
        "coefficients": {"intercept": -0.16, "net_margin": 33.26},
        "t_statistics": None,
        "r2": 0.5947,
        "n_observations": None,
        "sample": "US grocery firms",
        "as_of": "January 2007",
        "source": "ch. 20, illustration 20.13, p. 779",
        "note": "",
    },
    "ps_grocery_2009": {
        "multiple": "ps",
        "coefficients": {"intercept": 0.07, "net_margin": 10.49},
        "t_statistics": None,
        "r2": 0.801,
        "n_observations": None,
        "sample": "US grocery firms",
        "as_of": "January 2009",
        "source": "ch. 20, illustration 20.13, p. 780",
        "note": "",
    },
    "ps_grocery_2010": {
        "multiple": "ps",
        "coefficients": {"intercept": 0.06, "net_margin": 11.43},
        "t_statistics": None,
        "r2": 0.638,
        "n_observations": None,
        "sample": "US grocery firms",
        "as_of": "January 2010",
        "source": "ch. 20, illustration 20.13, p. 780",
        "note": "",
    },
    "ps_grocery_2011": {
        "multiple": "ps",
        "coefficients": {"intercept": 0.304, "net_margin": 12.6},
        "t_statistics": None,
        "r2": 0.276,
        "n_observations": None,
        "sample": "US grocery firms",
        "as_of": "May 2011",
        "source": "ch. 20, illustration 20.13, p. 781",
        "note": "printed as 0.126 per percentage point of margin (figure 20.9); "
        "the book's example plugs 0.273 for a 2.73 % margin",
    },
    "ps_us_2011": {
        "multiple": "ps",
        "coefficients": {
            "intercept": -0.413,
            "growth": 7.27,
            "payout_ratio": 0.16,
            "beta": 0.42,
            "net_margin": 14.44,
        },
        "t_statistics": {
            "intercept": -2.99,
            "growth": 14.10,
            "payout_ratio": 1.02,
            "beta": 5.86,
            "net_margin": 35.90,
        },
        "r2": 0.49,
        "n_observations": None,
        "sample": "all US firms",
        "as_of": "May 2011",
        "source": "ch. 20, p. 782",
        "note": "growth: expected EPS growth",
    },
    "ev_to_sales_us_2011": {
        "multiple": "ev_to_sales",
        "coefficients": {
            "intercept": 0.74,
            "revenue_growth": 10.19,
            "debt_to_capital": -1.03,
            "tax_rate": -2.25,
            "operating_margin": 8.06,
        },
        "t_statistics": {
            "intercept": 4.91,
            "revenue_growth": 10.07,
            "debt_to_capital": -4.38,
            "tax_rate": -6.59,
            "operating_margin": 32.73,
        },
        "r2": 0.59,
        "n_observations": None,
        "sample": "all US firms",
        "as_of": "May 2011",
        "source": "ch. 20, pp. 782-783",
        "note": "operating_margin: pre-tax operating margin; debt_to_capital: "
        "market debt to capital",
    },
    "ev_to_sales_europe_2010": {
        "multiple": "ev_to_sales",
        "coefficients": {
            "intercept": 0.38,
            "revenue_growth": 3.20,
            "operating_margin": 12.74,
            "tax_rate": -2.50,
            "reinvestment_rate": 0.13,
        },
        "t_statistics": None,
        "r2": 0.734,
        "n_observations": None,
        "sample": "European firms",
        "as_of": "January 2010",
        "source": "ch. 20, p. 783",
        "note": "operating_margin: pre-tax operating margin",
    },
    "ev_to_sales_japan_2010": {
        "multiple": "ev_to_sales",
        "coefficients": {
            "intercept": 0.01,
            "operating_margin": 6.72,
            "tax_rate": -1.99,
            "debt_to_capital": 5.58,
        },
        "t_statistics": None,
        "r2": 0.264,
        "n_observations": None,
        "sample": "Japanese firms",
        "as_of": "January 2010",
        "source": "ch. 20, p. 783",
        "note": "operating_margin: pre-tax operating margin",
    },
    "ev_to_sales_emerging_markets_2010": {
        "multiple": "ev_to_sales",
        "coefficients": {
            "intercept": 2.15,
            "tax_rate": -3.50,
            "operating_margin": 10.09,
            "debt_to_capital": -2.01,
            "reinvestment_rate": 0.16,
        },
        "t_statistics": None,
        "r2": 0.407,
        "n_observations": None,
        "sample": "emerging market firms",
        "as_of": "January 2010",
        "source": "ch. 20, p. 783",
        "note": "operating_margin: pre-tax operating margin",
    },
    "ps_nyse_1994": {
        "multiple": "ps",
        "coefficients": {
            "intercept": 0.42,
            "payout_ratio": 0.33,
            "growth": 0.73,
            "beta": -0.43,
            "net_margin": 7.91,
        },
        "t_statistics": None,
        "r2": None,
        "n_observations": None,
        "sample": "NYSE firms",
        "as_of": "1994",
        "source": "ch. 20, review question 6, p. 796",
        "note": "",
    },
}


@dataclass(frozen=True, repr=False)
class PublishedRegression(Result):
    """A regression of a multiple on fundamentals printed in the book.

    Attributes
    ----------
    name : str
        Key of the regression in :func:`published_regressions`.
    multiple : str
        Dependent variable (``"pe"``, ``"peg"``, ``"pbv"``, ``"ps"``,
        ``"ev_to_sales"``, ``"ev_to_ebitda"``, ``"ev_to_invested_capital"``,
        ``"earnings_yield"`` or ``"log10_pbv"``).
    coefficients : pandas.Series
        Intercept (``"intercept"``) and slopes, indexed by the name of each
        fundamental; rates and margins as decimals.
    t_statistics : pandas.Series
        t-statistics with the sign of their coefficient; ``nan`` where the
        book prints none.
    r2 : float
        R-squared as printed (``nan`` if not printed).
    n_observations : float
        Number of firms or periods (``nan`` if not printed).
    sample : str
        Firms or markets in the regression.
    as_of : str
        Date of the data.
    source : str
        Chapter, illustration and page of the Russian edition.
    note : str
        Definitions of the variables and corrections of misprints.
    """

    name: str
    multiple: str
    coefficients: pd.Series
    t_statistics: pd.Series
    r2: float
    n_observations: float
    sample: str
    as_of: str
    source: str
    note: str

    def predict(self, fundamentals: Any = None, /, **kwargs: Any) -> Any:
        """Multiple predicted for given fundamentals.

        Parameters
        ----------
        fundamentals : mapping, pandas.Series or pandas.DataFrame, optional
            Values of the fundamentals, by name: one firm (a mapping or a
            Series) or one row per firm (a DataFrame).
        **kwargs : float, array_like or pandas object
            Values of the fundamentals as keyword arguments.

        Returns
        -------
        float, ndarray or pandas object
            See :func:`predicted_multiple`.
        """
        return predicted_multiple(self.coefficients, fundamentals, **kwargs)


def _nan_if_none(value: Any) -> float:
    return float("nan") if value is None else float(value)


def published_regression(name: str) -> PublishedRegression:
    """One of the regressions of multiples printed in the book, by name.

    Parameters
    ----------
    name : str
        Key of the regression; :func:`published_regressions` lists them.

    Returns
    -------
    PublishedRegression
        Coefficients, t-statistics, R-squared, sample, date, source and
        notes. Use :meth:`PublishedRegression.predict` (or
        :func:`predicted_multiple`) to apply it to a firm.

    Raises
    ------
    KeyError
        If no regression has this name.

    See Also
    --------
    published_regressions : The list of all of them.
    MultiplesRegression : Estimate a regression on current data.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17-20, "Market regressions".

    Examples
    --------
    The market regression of PE ratios on growth, beta and payout for all
    US firms in January 2011 (ch. 18), applied to Procter & Gamble (beta
    0.90, payout 50 %, expected growth 10 %):

    >>> from investval.multiples import published_regression
    >>> reg = published_regression("pe_us_2011")
    >>> reg.coefficients
    intercept      -6.37
    growth         83.56
    beta            5.06
    payout_ratio    5.83
    dtype: float64
    >>> round(reg.predict(growth=0.10, beta=0.90, payout_ratio=0.50), 3)
    9.455

    The book's illustration 18.9 prints 22.50 for the same firm: it flips
    the sign of the intercept and pairs the coefficients with the wrong
    variables. At its actual PE of 18, P&G is expensive relative to the
    market, not cheap.
    """
    try:
        entry = _PUBLISHED[name]
    except KeyError:
        raise KeyError(
            f"no published regression named {name!r}; see published_regressions()"
        ) from None
    coefficients = pd.Series(entry["coefficients"], dtype=np.float64)
    t_values = entry["t_statistics"] or {}
    t_statistics = pd.Series(
        [_nan_if_none(t_values.get(term)) for term in coefficients.index],
        index=coefficients.index,
        dtype=np.float64,
    )
    return PublishedRegression(
        name=name,
        multiple=entry["multiple"],
        coefficients=coefficients,
        t_statistics=t_statistics,
        r2=_nan_if_none(entry["r2"]),
        n_observations=_nan_if_none(entry["n_observations"]),
        sample=entry["sample"],
        as_of=entry["as_of"],
        source=f"{_BOOK}, {entry['source']} (Russian ed.)",
        note=entry["note"],
    )


def published_regressions() -> pd.DataFrame:
    """List of the regressions of multiples printed in the book.

    Returns
    -------
    pandas.DataFrame
        One row per regression, indexed by name, with columns
        ``multiple``, ``regressors`` (comma-separated names), ``r2``,
        ``n_observations``, ``sample``, ``as_of`` and ``source``.
        ``attrs["source"]`` names the book. A new copy is returned on every
        call.

    See Also
    --------
    published_regression : One regression with its coefficients.

    Notes
    -----
    The book also quotes older regressions whose units it does not state
    (Kisor and Whitbeck, 1963; Malkiel and Cragg, 1970; annual PE, PBV and
    PS regressions of 1987-1991 from its first edition, whose PBV
    coefficients the translation scales by 100). They are left out.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17-20.

    Examples
    --------
    >>> from investval.multiples import published_regressions
    >>> table = published_regressions()
    >>> table.loc["pbv_us_2011", "regressors"]
    'roe, payout_ratio, beta, growth'
    >>> float(table.loc["pbv_us_2011", "r2"])
    0.432
    """
    rows = []
    for name in _PUBLISHED:
        reg = published_regression(name)
        rows.append(
            {
                "name": name,
                "multiple": reg.multiple,
                "regressors": ", ".join(
                    term for term in reg.coefficients.index if term != "intercept"
                ),
                "r2": reg.r2,
                "n_observations": reg.n_observations,
                "sample": reg.sample,
                "as_of": reg.as_of,
                "source": _PUBLISHED[name]["source"],
            }
        )
    frame = pd.DataFrame(rows).set_index("name")
    frame.attrs["source"] = (
        f"{_BOOK}, ch. 17-20 (pages of the Russian edition, Альпина Паблишер, 2025)"
    )
    return frame


def predicted_multiple(
    coefficients: Any, fundamentals: Any = None, /, **kwargs: Any
) -> Any:
    r"""Evaluate a regression of a multiple at given fundamentals.

    .. math::

        \hat M = a + \sum_j b_j X_j.

    The fundamentals must be measured as in the regression (same
    definitions, decimals for rates); the book stresses that a market
    regression is only as good as the consistency of the inputs with the
    data it was estimated on.

    Parameters
    ----------
    coefficients : str, PublishedRegression, mapping or pandas.Series
        The regression: the name of a regression printed in the book (see
        :func:`published_regressions`), a :class:`PublishedRegression`, or
        coefficients by name with an optional ``"intercept"``.
    fundamentals : mapping, pandas.Series or pandas.DataFrame, optional
        Values of the fundamentals by name: a mapping or a Series (one firm,
        such as a row of a table of firms) or a DataFrame (one row per
        firm). Entries and columns that are not variables of the regression
        are ignored.
    **kwargs : float, array_like or pandas object
        Values of the fundamentals as keyword arguments (combined with
        ``fundamentals``); pandas objects are paired by label, as in the
        formulas of :mod:`investval.multiples`.

    Returns
    -------
    float, ndarray or pandas object
        Predicted multiple, vectorised over the fundamentals; a Series with
        the index of a DataFrame of firms.

    Raises
    ------
    TypeError
        If a fundamental of the regression is missing, or a keyword names a
        variable the regression does not have.
    ValueError
        If an array does not broadcast to the shape of the pandas inputs.

    See Also
    --------
    MultiplesRegression.predict : The same for an estimated regression.

    References
    ----------
    .. [1] A. Damodaran, *Investment Valuation*, 3rd ed. (Wiley, 2012),
       ch. 17, "Market regressions".

    Examples
    --------
    The beverage regression of illustration 17.2 for Coca-Cola (standard
    deviation 35.51 %, growth 19 %); the book truncates the result to 32.9:

    >>> from investval.multiples import predicted_multiple
    >>> coef = {"intercept": 20.87, "standard_deviation": -63.98, "growth": 183.24}
    >>> round(predicted_multiple(coef, standard_deviation=0.3551, growth=0.19), 2)
    32.97
    """
    if isinstance(coefficients, str):
        coefficients = published_regression(coefficients).coefficients
    elif isinstance(coefficients, PublishedRegression):
        coefficients = coefficients.coefficients
    coef = pd.Series(coefficients, dtype=np.float64)
    intercept = float(coef.get("intercept", 0.0))
    terms = [term for term in coef.index if term != "intercept"]
    values: dict[str, Any] = {}
    frame_index = None
    if fundamentals is not None:
        if isinstance(fundamentals, pd.DataFrame):
            frame_index = fundamentals.index
            values.update({str(c): fundamentals[c] for c in fundamentals.columns})
        elif isinstance(fundamentals, Mapping | pd.Series):
            values.update({str(k): v for k, v in fundamentals.items()})
        else:
            raise TypeError(
                "fundamentals must be a mapping, a pandas Series or a DataFrame"
            )
    unknown = [name for name in kwargs if name not in terms]
    if unknown:
        raise TypeError(
            f"the regression has no variable(s) {unknown}; its variables are {terms}"
        )
    values.update(kwargs)
    missing = [term for term in terms if term not in values]
    if missing:
        raise TypeError(f"missing fundamentals: {missing}")
    prepared = prepare_inputs(**{term: values[term] for term in terms})
    result: Any = np.float64(intercept)
    for term, value in zip(terms, prepared, strict=True):
        result = result + coef[term] * value
    if frame_index is not None:
        if isinstance(result, pd.Series):
            # The columns of the table come in as Series named after a
            # fundamental; the prediction is not that fundamental.
            result = result.rename(None)
        elif not isinstance(result, pd.DataFrame):
            result = pd.Series(
                np.broadcast_to(result, (len(frame_index),)), index=frame_index
            )
    return finalize(result)
