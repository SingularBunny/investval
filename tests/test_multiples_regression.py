from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

from investval.base import clone
from investval.exceptions import NotFittedError
from investval.multiples import (
    MultiplesRegression,
    PublishedRegression,
    mismatch_quadrant,
    peg_ratio,
    predicted_multiple,
    published_regression,
    published_regressions,
)

# Illustrations 17.1 and 17.2 (pp. 644-646, Russian ed.): beverage firms in
# 2001 - trailing PE, expected EPS growth for 2002-2006 and the standard
# deviation of stock prices (Value Line). Percentages stored as decimals.
BEVERAGES = pd.DataFrame(
    [
        ("Coca-Cola Bottling", 29.18, 9.50, 20.58),
        ("Molson Inc. Ltd. 'A'", 43.65, 15.50, 21.88),
        ("Anheuser-Busch", 24.31, 11.00, 22.92),
        ("Corby Distilleries Ltd.", 16.24, 7.50, 23.66),
        ("Chalone Wine Group Ltd.", 21.76, 14.00, 24.08),
        ("Andres Wines Ltd. 'A'", 8.96, 3.50, 24.70),
        ("Todhunter Int'l", 8.94, 3.00, 25.74),
        ("Brown-Forman 'B'", 10.07, 11.50, 29.43),
        ("Coors (Adolph) 'B'", 23.02, 10.00, 29.52),
        ("PepsiCo, Inc.", 33.00, 10.50, 31.35),
        ("Coca-Cola", 44.33, 19.00, 35.51),
        ("Boston Beer 'A'", 10.59, 17.13, 39.58),
        ("Whitman Corp.", 25.19, 11.50, 44.26),
        ("Mondavi (Robert) 'A'", 16.47, 14.00, 45.84),
        ("Coca-Cola Enterprises", 37.14, 27.00, 51.34),
        ("Hansen Natural Corp.", 9.70, 17.00, 62.45),
    ],
    columns=["firm", "pe", "growth", "standard_deviation"],
).set_index("firm")
BEVERAGES[["growth", "standard_deviation"]] /= 100.0


@pytest.fixture
def beverage_regression():
    X = BEVERAGES[["standard_deviation", "growth"]]
    return MultiplesRegression().fit(X, BEVERAGES["pe"])


@pytest.mark.book
def test_beverage_sector_regression(beverage_regression):
    # Illustration 17.2 (p. 646, Russian ed.): PE = 20.87 - 63.98 sd + 183.24 g,
    # t-statistics [3.01] [2.63] [3.66], R^2 = 51 %. The book estimated the
    # regression on unrounded data; from the printed (rounded) table the
    # intercept is 20.875, so it gets rel=5e-3; all other numbers match to
    # half a unit of the last printed digit.
    est = beverage_regression
    assert est.intercept_ == pytest.approx(20.87, rel=5e-3)
    assert est.coef_["standard_deviation"] == pytest.approx(-63.98, abs=0.005)
    assert est.coef_["growth"] == pytest.approx(183.24, abs=0.005)
    assert est.intercept_t_statistic_ == pytest.approx(3.01, abs=0.005)
    assert est.coef_t_statistic_["standard_deviation"] == pytest.approx(
        -2.63, abs=0.005
    )
    assert est.coef_t_statistic_["growth"] == pytest.approx(3.66, abs=0.005)
    assert est.r2_ == pytest.approx(0.51, abs=0.005)
    assert est.n_observations_ == 16
    assert list(est.feature_names_in_) == ["standard_deviation", "growth"]


@pytest.mark.book
def test_beverage_prediction_for_coca_cola(beverage_regression):
    # Illustration 17.2 (p. 646, Russian ed.): predicted PE for Coca-Cola with
    # a standard deviation of 35.51 % and growth of 19 %. From the printed
    # coefficients 20.87 - 63.98(0.3551) + 183.24(0.19) = 32.966; the book
    # prints 32.9 (truncated, not rounded).
    firm = pd.Series({"standard_deviation": 0.3551, "growth": 0.19})
    assert beverage_regression.predict(firm) == pytest.approx(32.97, abs=0.005)
    table = beverage_regression.mispricing(
        BEVERAGES[["standard_deviation", "growth"]], BEVERAGES["pe"]
    )
    # Actual 44.33 against a predicted ~33: overvalued relative to the sector.
    assert table.loc["Coca-Cola", "actual"] == 44.33
    assert table.loc["Coca-Cola", "difference"] > 0


def test_summary_table(beverage_regression):
    table = beverage_regression.summary()
    assert list(table.index) == ["intercept", "standard_deviation", "growth"]
    assert list(table.columns) == [
        "coefficient",
        "standard_error",
        "t_statistic",
        "p_value",
    ]
    assert_allclose(
        table["t_statistic"], table["coefficient"] / table["standard_error"]
    )
    assert (table["p_value"] < 0.05).all()


def test_residuals_keep_firm_labels(beverage_regression):
    est = beverage_regression
    assert list(est.residuals_.index) == list(BEVERAGES.index)
    fitted = est.predict(BEVERAGES[["standard_deviation", "growth"]])
    assert_allclose(est.residuals_, BEVERAGES["pe"] - fitted)
    assert est.score(
        BEVERAGES[["standard_deviation", "growth"]], BEVERAGES["pe"]
    ) == pytest.approx(est.r2_)


def test_predict_selects_columns_by_name(beverage_regression):
    swapped = BEVERAGES[["growth", "standard_deviation"]]
    assert_allclose(
        beverage_regression.predict(swapped),
        beverage_regression.predict(BEVERAGES[["standard_deviation", "growth"]]),
    )
    with pytest.raises(ValueError, match="growth"):
        beverage_regression.predict(BEVERAGES[["standard_deviation"]])


def test_predict_mapping_and_array_for_one_firm(beverage_regression):
    expected = beverage_regression.predict(
        pd.Series({"growth": 0.19, "standard_deviation": 0.3551})
    )
    assert isinstance(expected, float)
    assert beverage_regression.predict(
        {"standard_deviation": 0.3551, "growth": 0.19}
    ) == pytest.approx(expected)
    assert beverage_regression.predict(np.array([0.3551, 0.19])) == pytest.approx(
        expected
    )


def test_numpy_inputs_get_generic_feature_names():
    X = BEVERAGES[["standard_deviation", "growth"]].to_numpy()
    est = MultiplesRegression().fit(X, BEVERAGES["pe"].to_numpy())
    assert list(est.coef_.index) == ["x0", "x1"]
    assert not hasattr(est, "feature_names_in_")
    out = est.predict(X)
    assert isinstance(out, np.ndarray)
    assert out.shape == (16,)


def test_single_feature_series():
    est = MultiplesRegression().fit(BEVERAGES["growth"], BEVERAGES["pe"])
    assert list(est.coef_.index) == ["growth"]
    slope = np.polyfit(BEVERAGES["growth"], BEVERAGES["pe"], 1)[0]
    assert est.coef_["growth"] == pytest.approx(slope)
    assert isinstance(est.predict(BEVERAGES["growth"]), pd.Series)


def test_missing_values_dropped_or_raise():
    X = BEVERAGES[["standard_deviation", "growth"]].copy()
    y = BEVERAGES["pe"].copy()
    y.iloc[0] = np.nan
    est = MultiplesRegression().fit(X, y)
    assert est.n_observations_ == 15
    assert BEVERAGES.index[0] not in est.residuals_.index
    with pytest.raises(ValueError, match="missing"):
        MultiplesRegression(missing="raise").fit(X, y)


def test_pandas_inputs_align_on_labels(beverage_regression):
    X = BEVERAGES[["standard_deviation", "growth"]]
    shuffled = BEVERAGES["pe"].iloc[::-1]
    est = MultiplesRegression().fit(X, shuffled)
    assert_allclose(est.coef_, beverage_regression.coef_)


def test_mispricing_keeps_the_labels_of_y_for_array_fundamentals():
    # Regression: fit labels the residuals with the firms of y when X is an
    # array, but mispricing replaced them with the positions 0, 1, ...
    X = BEVERAGES[["standard_deviation", "growth"]].to_numpy()
    est = MultiplesRegression().fit(X, BEVERAGES["pe"])
    table = est.mispricing(X, BEVERAGES["pe"])
    assert list(table.index) == list(est.residuals_.index) == list(BEVERAGES.index)
    assert_allclose(table["difference"], est.residuals_)


def test_mispricing_accepts_what_predict_accepts(beverage_regression):
    # Regression: mispricing renamed array columns x0, x1, ... and then
    # raised "X lacks the fundamentals" for a model fitted on a DataFrame.
    X = BEVERAGES[["standard_deviation", "growth"]]
    expected = beverage_regression.mispricing(X, BEVERAGES["pe"])
    table = beverage_regression.mispricing(X.to_numpy(), BEVERAGES["pe"].to_numpy())
    assert list(table.index) == list(range(len(X)))
    assert_allclose(table.to_numpy(), expected.to_numpy())
    single = MultiplesRegression().fit(BEVERAGES["growth"], BEVERAGES["pe"])
    reference = single.mispricing(BEVERAGES["growth"], BEVERAGES["pe"])
    unnamed = pd.Series(BEVERAGES["growth"].to_numpy(), index=BEVERAGES.index)
    for X1, y1 in (
        (unnamed, BEVERAGES["pe"]),
        (BEVERAGES[["growth"]], BEVERAGES["pe"]),
        (BEVERAGES["growth"].to_numpy(), BEVERAGES["pe"].to_numpy()),
    ):
        assert_allclose(single.mispricing(X1, y1).to_numpy(), reference.to_numpy())
    # One firm, as a mapping, and its actual multiple.
    one = beverage_regression.mispricing(
        {"standard_deviation": 0.3551, "growth": 0.19}, 44.33
    )
    assert one.shape == (1, 4)
    assert one["predicted"].iloc[0] == pytest.approx(32.97, abs=0.005)


def test_series_with_the_feature_names_is_one_firm(beverage_regression):
    # Regression: a firm given as a row of a table (feature names plus other
    # fields) was read as one fundamental across firms by a model with a
    # single fundamental, and rejected by a model with two.
    row = BEVERAGES.loc["Coca-Cola"]
    assert list(row.index) == ["pe", "growth", "standard_deviation"]
    expected = beverage_regression.predict(row.to_dict())
    assert beverage_regression.predict(row) == pytest.approx(expected)
    single = MultiplesRegression().fit(BEVERAGES[["growth"]], BEVERAGES["pe"])
    out = single.predict(row)
    assert isinstance(out, float)
    assert out == pytest.approx(single.intercept_ + single.coef_["growth"] * 0.19)
    # A single number is one firm for a model with one fundamental.
    assert single.predict(0.19) == pytest.approx(out)
    assert isinstance(single.predict(0.19), float)
    with pytest.raises(ValueError, match="2 fundamentals"):
        beverage_regression.predict(0.19)
    with pytest.raises(ValueError, match="standard_deviation"):
        beverage_regression.predict(pd.Series({"growth": 0.19, "pe": 40.0}))


def test_predict_nullable_dtypes(beverage_regression):
    X = BEVERAGES[["standard_deviation", "growth"]].astype("Float64")
    X.iloc[0, 0] = pd.NA
    out = beverage_regression.predict(X)
    assert out.dtype == np.float64
    assert np.isnan(out.iloc[0]) and np.isfinite(out.iloc[1:]).all()
    row = X.iloc[1]
    assert beverage_regression.predict(row) == pytest.approx(out.iloc[1])


def test_no_intercept():
    X = BEVERAGES[["growth"]]
    est = MultiplesRegression(fit_intercept=False).fit(X, BEVERAGES["pe"])
    x = X["growth"].to_numpy()
    assert est.intercept_ == 0.0
    assert est.coef_["growth"] == pytest.approx(x @ BEVERAGES["pe"] / (x @ x))
    assert np.isnan(est.intercept_standard_error_)
    assert list(est.summary().index) == ["growth"]


def test_structural_errors():
    X = BEVERAGES[["standard_deviation", "growth"]]
    with pytest.raises(ValueError, match="missing"):
        MultiplesRegression(missing="ignore").fit(X, BEVERAGES["pe"])
    with pytest.raises(ValueError, match="observations"):
        MultiplesRegression().fit(X.iloc[:3], BEVERAGES["pe"].iloc[:3])
    collinear = X.assign(double=2.0 * X["growth"])
    with pytest.raises(ValueError, match="collinear"):
        MultiplesRegression().fit(collinear, BEVERAGES["pe"])
    with pytest.raises(ValueError, match="same number"):
        MultiplesRegression().fit(X.to_numpy(), BEVERAGES["pe"].to_numpy()[:10])


def test_not_fitted_and_clone():
    est = MultiplesRegression(fit_intercept=False)
    with pytest.raises(NotFittedError):
        est.predict(BEVERAGES[["growth"]])
    copy = clone(est)
    assert copy.get_params() == {"fit_intercept": False, "missing": "drop"}
    assert repr(copy) == "MultiplesRegression(fit_intercept=False)"


@settings(deadline=None, max_examples=25)
@given(
    intercept=st.floats(-10, 10),
    slope_a=st.floats(-50, 50),
    slope_b=st.floats(-50, 50),
)
def test_exact_linear_relation_is_recovered(intercept, slope_a, slope_b):
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.uniform(0, 1, size=(12, 2)), columns=["a", "b"])
    y = intercept + slope_a * X["a"] + slope_b * X["b"]
    est = MultiplesRegression().fit(X, y)
    assert est.intercept_ == pytest.approx(intercept, abs=1e-8)
    assert_allclose(est.coef_, [slope_a, slope_b], atol=1e-8)


def _close_to_printed(computed, printed, abs_tol=0.005, rel_tol=5e-3):
    """Each value within half a unit of the printed digit or within rel_tol."""
    diff = np.abs(np.asarray(computed, dtype=float) - np.asarray(printed, dtype=float))
    ok = (diff <= abs_tol) | (
        diff <= rel_tol * np.abs(np.asarray(printed, dtype=float))
    )
    assert ok.all(), (computed, printed)


# Illustration 18.6 (pp. 665-666, Russian ed.): developed markets, July 2000 -
# PE, 10-year and 2-year rates (%), printed predicted PE and over- or
# undervaluation (%).
DEVELOPED_MARKETS = pd.DataFrame(
    [
        ("UK", 22.02, 5.93, 5.85, 20.83, 5.71),
        ("Germany", 26.33, 5.06, 5.32, 25.62, 2.76),
        ("France", 29.04, 5.11, 5.48, 25.98, 11.80),
        ("Switzerland", 19.60, 3.62, 3.83, 30.58, -35.90),
        ("Belgium", 14.74, 5.15, 5.70, 26.71, -44.81),
        ("Italy", 28.23, 5.27, 5.70, 25.69, 9.89),
        ("Sweden", 32.39, 4.67, 5.26, 28.63, 13.12),
        ("Netherlands", 21.10, 5.10, 5.47, 26.01, -18.88),
        ("Australia", 21.69, 6.29, 6.25, 19.73, 9.96),
        ("Japan", 52.25, 0.58, 1.85, 46.70, 11.89),
        ("US", 25.14, 6.05, 5.85, 19.81, 26.88),
        ("Canada", 26.14, 5.70, 5.77, 22.39, 16.75),
    ],
    columns=["country", "pe", "two_year", "ten_year", "predicted", "mispricing"],
).set_index("country")


@pytest.mark.book
def test_developed_markets_regression():
    # PE = 42.62 - 360.9 x 10-year rate + 846.61 x (10-year - 2-year),
    # t-statistics [2.78] [1.41] [1.08], R^2 = 59 %. The data give a
    # t-statistic of 1.418 for the 10-year rate (printed 1.41). Predictions
    # and over/undervaluation (PE / predicted - 1) match the printed columns.
    data = DEVELOPED_MARKETS
    X = pd.DataFrame(
        {
            "long_term_rate": data["ten_year"] / 100,
            "term_spread": (data["ten_year"] - data["two_year"]) / 100,
        }
    )
    est = MultiplesRegression().fit(X, data["pe"])
    assert est.intercept_ == pytest.approx(42.62, abs=0.005)
    assert est.coef_["long_term_rate"] == pytest.approx(-360.9, abs=0.05)
    assert est.coef_["term_spread"] == pytest.approx(846.61, abs=0.005)
    t = est.summary()["t_statistic"]
    assert t["intercept"] == pytest.approx(2.78, abs=0.005)
    assert t["long_term_rate"] == pytest.approx(-1.418, abs=0.0005)
    assert t["term_spread"] == pytest.approx(1.08, abs=0.005)
    assert est.r2_ == pytest.approx(0.59, abs=0.005)
    table = est.mispricing(X, data["pe"])
    assert_allclose(table["predicted"], data["predicted"], atol=0.005)
    assert_allclose(table["relative_difference"] * 100, data["mispricing"], atol=0.005)
    # The published coefficients give nearly the same predictions.
    published = predicted_multiple("pe_developed_markets_2000", X)
    assert_allclose(published, data["predicted"], atol=0.02)


# Illustration 18.7 (pp. 666-667, Russian ed.): emerging markets, end of 2000 -
# PE, interest rate (%), expected real GDP growth (%), sovereign risk score.
EMERGING_MARKETS = pd.DataFrame(
    [
        ("Argentina", 14, 18.00, 2.50, 45),
        ("Brazil", 21, 14.00, 4.80, 35),
        ("Chile", 25, 9.50, 5.50, 15),
        ("Hong Kong", 20, 8.00, 6.00, 15),
        ("India", 17, 11.48, 4.20, 25),
        ("Indonesia", 15, 21.00, 4.00, 50),
        ("Malaysia", 14, 5.67, 3.00, 40),
        ("Mexico", 19, 11.50, 5.50, 30),
        ("Pakistan", 14, 19.00, 3.00, 45),
        ("Peru", 15, 18.00, 4.90, 50),
        ("Philippines", 15, 17.00, 3.80, 45),
        ("Singapore", 24, 6.50, 5.20, 5),
        ("South Korea", 21, 10.00, 4.80, 25),
        ("Thailand", 21, 12.75, 5.50, 25),
        ("Turkey", 12, 25.00, 2.00, 35),
        ("Venezuela", 20, 15.00, 3.50, 45),
    ],
    columns=["country", "pe", "interest_rate", "real_growth", "country_risk"],
).set_index("country")


@pytest.mark.book
def test_emerging_markets_regression():
    # PE = 16.16 - 7.94 rate + 154.40 growth - 0.112 risk, t-statistics
    # [3.61] [0.52] [2.38] [1.78], R^2 = 74 %; Turkey's predicted PE 13.354
    # (the book's unrounded coefficients; the rounded ones give 13.343).
    data = EMERGING_MARKETS.copy()
    data[["interest_rate", "real_growth"]] /= 100
    X = data[["interest_rate", "real_growth", "country_risk"]]
    est = MultiplesRegression().fit(X, data["pe"])
    assert est.intercept_ == pytest.approx(16.16, abs=0.005)
    assert est.coef_["interest_rate"] == pytest.approx(-7.94, abs=0.005)
    assert est.coef_["real_growth"] == pytest.approx(154.40, abs=0.005)
    assert est.coef_["country_risk"] == pytest.approx(-0.112, abs=0.0005)
    assert_allclose(
        est.summary()["t_statistic"], [3.61, -0.52, 2.38, -1.78], atol=0.005
    )
    assert est.r2_ == pytest.approx(0.74, abs=0.005)
    assert est.predict(X.loc["Turkey"]) == pytest.approx(13.354, abs=0.0005)
    assert predicted_multiple(
        "pe_emerging_markets_2000",
        interest_rate=0.25,
        real_growth=0.02,
        country_risk=35,
    ) == pytest.approx(13.343, abs=0.0005)


# Illustration 18.8 (pp. 667-669, Russian ed.): telecom ADRs, September 2000 -
# trailing PE, expected growth (%), emerging-market dummy, printed predicted
# PE and over/undervaluation (%).
TELECOMS = pd.DataFrame(
    [
        ("APT Satellite", 31.00, 33, 1, 39.27, -21.05),
        ("Asia Satellite", 19.60, 16, 1, 18.66, 5.05),
        ("British Telecom", 25.70, 7, 0, 21.60, 18.98),
        ("Cable & Wireless", 29.80, 14, 0, 30.09, -0.95),
        ("Deutsche Telekom", 24.60, 11, 0, 26.45, -6.99),
        ("France Telecom", 45.20, 19, 0, 36.15, 25.04),
        ("Gilat", 22.70, 31, 1, 36.84, -38.38),
        ("Hellenic Telecom", 12.80, 12, 1, 13.81, -7.31),
        ("Korea Telecom", 71.30, 44, 1, 52.60, 35.55),
        ("Matav", 21.50, 22, 1, 25.93, -17.09),
        ("NTT", 44.30, 20, 0, 37.36, 18.58),
        ("Portugal Telecom", 20.80, 13, 0, 28.87, -27.96),
        ("PT Indosat", 7.80, 6, 1, 6.54, 19.35),
        ("Royal KPN", 35.70, 13, 0, 28.87, 23.64),
        ("Swisscom", 18.30, 11, 0, 26.45, -30.81),
        ("Tele Danmark", 27.00, 9, 0, 24.03, 12.38),
        ("Telebras", 8.90, 7.5, 1, 8.35, 6.54),
        ("Telecom Argentina", 12.50, 8, 1, 8.96, 39.51),
        ("Telecom New Zealand", 11.20, 11, 0, 26.45, -57.66),
        ("Telecom Italia", 42.20, 14, 0, 30.09, 40.26),
        ("Telecom Chile", 16.60, 8, 1, 8.96, 85.27),
        ("Telefonica", 32.50, 18, 0, 34.94, -6.97),
        ("Telmex", 21.10, 14, 1, 16.23, 29.98),
        ("Telkom Indonesia", 28.40, 32, 1, 38.05, -25.37),
        ("Telstra", 21.70, 12, 0, 27.66, -21.55),
    ],
    columns=["firm", "pe", "growth", "emerging_market", "predicted", "mispricing"],
).set_index("firm")


@pytest.mark.book
def test_telecom_regression():
    # PE = 13.12 + 121.22 growth - 13.85 emerging market, t-statistics [3.78]
    # [6.29] [3.84], R^2 = 66 %; all 25 predictions and over/undervaluations
    # match (the book computes them with unrounded coefficients).
    data = TELECOMS.copy()
    data["growth"] /= 100
    X = data[["growth", "emerging_market"]]
    est = MultiplesRegression().fit(X, data["pe"])
    assert est.intercept_ == pytest.approx(13.12, abs=0.005)
    assert est.coef_["growth"] == pytest.approx(121.22, abs=0.005)
    assert est.coef_["emerging_market"] == pytest.approx(-13.85, abs=0.005)
    assert_allclose(est.summary()["t_statistic"], [3.78, 6.29, -3.84], atol=0.005)
    assert est.r2_ == pytest.approx(0.66, abs=0.005)
    table = est.mispricing(X, data["pe"])
    assert_allclose(table["predicted"], data["predicted"], atol=0.005)
    assert_allclose(table["relative_difference"] * 100, data["mispricing"], atol=0.005)


@pytest.mark.book
def test_beverage_peg_regression():
    # Illustration 18.11 (p. 685, Russian ed.): PEG = 3.61 - 2.86 growth -
    # 3.38 standard deviation, t-statistics [6.86] [0.75] [2.04]. The printed
    # data reproduce the intercept, the growth coefficient and all three
    # t-statistics, but give -3.75 for the standard deviation (misprint), so
    # Hansen Natural's predicted PEG is 0.78, not the printed 1.01 (which the
    # misprinted coefficient gives). The table's "average" row prints growth
    # 13.00 % and standard deviation 33.00 % for the 12.60 % and 33.30 % of
    # illustration 17.1.
    peg = peg_ratio(BEVERAGES["pe"], BEVERAGES["growth"])
    est = MultiplesRegression().fit(BEVERAGES[["growth", "standard_deviation"]], peg)
    assert est.intercept_ == pytest.approx(3.61, abs=0.005)
    assert est.coef_["growth"] == pytest.approx(-2.86, abs=0.005)
    assert est.coef_["standard_deviation"] == pytest.approx(-3.75, abs=0.005)
    assert_allclose(est.summary()["t_statistic"], [6.86, -0.75, -2.04], atol=0.005)
    hansen = {"growth": 0.17, "standard_deviation": 0.6245}
    assert est.predict(hansen) == pytest.approx(0.777, abs=0.0005)
    book_arithmetic = 3.61 - 2.86 * 0.17 - 3.38 * 0.6245
    assert book_arithmetic == pytest.approx(1.01, abs=0.005)
    assert predicted_multiple("peg_beverages_2001", hansen) == pytest.approx(
        0.78, abs=0.005
    )


# Illustration 18.16 (pp. 699-700, Russian ed.): US steel firms, March 2001 -
# EV/EBITDA, tax rate (%), net capital expenditure / EBITDA (%),
# depreciation / EBITDA (%).
STEEL = pd.DataFrame(
    [
        ("Ampco-Pittsburgh", 2.74, 26.21, 15.72, 20.05),
        ("Bayou Steel", 5.21, 0.00, 12.9, 41.01),
        ("Birmingham Steel", 5.60, 0.00, -28.64, 51.92),
        ("Carpenter Technology", 5.05, 33.29, 15.51, 28.87),
        ("Castle (A.M.)", 9.26, 0.00, 9.44, 27.22),
        ("Cleveland-Cliffs", 5.14, 0.00, 51.84, 26.33),
        ("Commercial Metals", 2.40, 36.86, 1.19, 26.44),
        ("Harris Steel", 4.26, 37.18, 3.23, 4.92),
        ("Huntco", 5.40, 0.00, -48.84, 53.02),
        ("IPSCO", 5.06, 23.87, 50.57, 16.88),
        ("Kentucky Elec. Steel", 1.72, 37.26, -25.51, 38.78),
        ("National Steel", 2.30, 0.00, 68.49, 53.84),
        ("NN Inc.", 6.00, 34.35, -15.04, 24.8),
        ("Northwest Pipe", 5.14, 39.47, 8.73, 17.22),
        ("Nucor", 3.88, 35.00, 15.66, 26.04),
        ("Olympic Steel", 4.46, 37.93, -3.75, 26.62),
        ("Oregon Steel Mills", 5.32, 0.00, -31.77, 49.57),
        ("Quanex", 2.90, 34.39, -3.45, 29.50),
        ("Ryerson Tull", 7.73, 0.00, 3.50, 38.36),
        ("Samuel Manu-Tech", 3.13, 31.88, -2.91, 21.27),
        ("Schnitzer Steel", 4.60, 8.70, -16.21, 38.74),
        ("Slater STL", 4.48, 26.00, 0.80, 27.96),
        ("Steel Dynamics", 5.83, 36.33, 33.13, 23.14),
        ("Steel Technologies", 3.75, 36.87, 11.95, 27.69),
        ("Steel-General", 4.14, 38.37, 21.69, 28.75),
        ("Unvl. Stainless", 4.28, 37.52, 12.73, 15.15),
        ("Worthington", 4.80, 37.50, 0.16, 22.79),
    ],
    columns=["firm", "ev_to_ebitda", "tax_rate", "net_capex", "depreciation"],
).set_index("firm")


@pytest.mark.book
def test_steel_regression():
    # The book prints EV/EBITDA = 8.65 - 7.2 tax rate - 8.08 D&A/EBITDA with
    # R^2 = 30 %. The printed data give 8.644 - 8.070 tax - 7.194 D&A: the two
    # slope labels are swapped, and 30 % is the adjusted R-squared (0.351
    # unadjusted). Birmingham Steel's prediction is therefore 4.91, not the
    # printed 4.45 (still below its actual 5.60: overvalued).
    data = STEEL / [1, 100, 100, 100]
    X = data[["tax_rate", "depreciation"]].rename(
        columns={"depreciation": "depreciation_to_ebitda"}
    )
    est = MultiplesRegression().fit(X, data["ev_to_ebitda"])
    assert est.intercept_ == pytest.approx(8.644, abs=0.0005)
    assert est.coef_["tax_rate"] == pytest.approx(-8.070, abs=0.0005)
    assert est.coef_["depreciation_to_ebitda"] == pytest.approx(-7.194, abs=0.0005)
    assert est.adjusted_r2_ == pytest.approx(0.30, abs=0.005)
    assert est.r2_ == pytest.approx(0.351, abs=0.0005)
    birmingham = X.loc["Birmingham Steel"]
    assert est.predict(birmingham) == pytest.approx(4.91, abs=0.005)
    book_arithmetic = 8.65 - 7.20 * 0.0 - 8.08 * 0.5192
    assert book_arithmetic == pytest.approx(4.45, abs=0.005)
    assert est.predict(birmingham) < data.loc["Birmingham Steel", "ev_to_ebitda"]


# Illustration 19.6 (pp. 725-727, Russian ed.): integrated oil companies,
# September 2000 - PBV, ROE (%), standard deviation of stock prices (%),
# printed predicted PBV and mispricing (%; None where the book prints "not
# meaningful").
OIL = pd.DataFrame(
    [
        ("CNPA", 0.29, -14.60, 59.36, -0.56, None),
        ("GI", 0.54, 7.47, 38.87, 1.80, -69.74),
        ("HEC", 0.64, -5.83, 56.51, 0.24, 166.59),
        ("GPM", 0.95, 6.26, 58.34, 1.19, -19.67),
        ("PZL", 0.95, 3.99, 51.06, 1.19, -19.93),
        ("ASH", 1.13, 10.27, 21.77, 2.48, -54.28),
        ("SC", 1.45, 13.41, 31.61, 2.48, -41.56),
        ("MRO", 1.59, 13.42, 45.31, 2.12, -25.11),
        ("LHP", 1.72, 13.28, 19.56, 2.78, -38.03),
        ("AHC", 1.77, 16.69, 26.89, 2.87, -38.33),
        ("TOS", 1.95, 15.44, 34.51, 2.57, -24.09),
        ("OXY", 2.15, 16.68, 39.47, 2.54, -15.27),
        ("RD", 2.33, 13.41, 29.81, 2.52, -7.66),
        ("MUR", 2.40, 14.49, 27.80, 2.67, -10.07),
        ("TX", 2.44, 13.77, 27.78, 2.61, -6.47),
        ("P", 2.64, 17.92, 29.51, 2.90, -9.17),
        ("CHV", 3.03, 15.69, 26.44, 2.80, 8.20),
        ("REP", 3.24, 13.43, 26.82, 2.60, 24.53),
        ("UCL", 3.53, 10.67, 34.90, 2.17, 63.05),
        ("KMG", 3.59, 28.88, 42.47, 3.46, 3.70),
        ("XOM", 4.22, 11.20, 19.22, 2.62, 60.99),
        ("BPA", 4.66, 14.34, 27.00, 2.67, 74.03),
        ("CWEI", 5.57, 31.02, 26.31, 4.06, 36.92),
    ],
    columns=["ticker", "pbv", "roe", "standard_deviation", "predicted", "mispricing"],
).set_index("ticker")
OIL[["roe", "standard_deviation"]] /= 100.0


@pytest.mark.book
def test_oil_regressions():
    # PBV = 1.043 + 10.24 ROE, t [2.97] [4.46], R^2 = 48.6 %; and
    # PBV = 2.21 + 8.22 ROE - 2.63 sd, t [2.16] [2.92] [1.21], R^2 = 52 %.
    # The book estimated them on unrounded data; from the printed two-decimal
    # data the coefficients differ by up to 0.3 %, hence rel=5e-3 where the
    # half-unit tolerance fails. The printed sector average PBV of 2.30 is
    # 2.2948 from the rows.
    assert OIL["pbv"].mean() == pytest.approx(2.2948, abs=0.00005)
    assert OIL["roe"].mean() == pytest.approx(0.1223, abs=0.00005)
    one = MultiplesRegression().fit(OIL[["roe"]], OIL["pbv"])
    assert one.intercept_ == pytest.approx(1.043, rel=5e-3)
    assert one.coef_["roe"] == pytest.approx(10.24, rel=5e-3)
    t1 = one.summary()["t_statistic"]
    assert t1["intercept"] == pytest.approx(2.97, rel=5e-3)
    assert t1["roe"] == pytest.approx(4.46, abs=0.005)
    assert one.r2_ == pytest.approx(0.486, abs=0.0005)
    two = MultiplesRegression().fit(OIL[["roe", "standard_deviation"]], OIL["pbv"])
    assert two.intercept_ == pytest.approx(2.21, rel=5e-3)
    assert two.coef_["roe"] == pytest.approx(8.22, rel=5e-3)
    assert two.coef_["standard_deviation"] == pytest.approx(-2.63, abs=0.005)
    assert_allclose(two.summary()["t_statistic"][1:], [2.92, -1.21], atol=0.005)
    assert two.summary()["t_statistic"]["intercept"] == pytest.approx(2.16, rel=5e-3)
    assert two.r2_ == pytest.approx(0.52, abs=0.005)
    # Predicted PBV (two-variable regression) to the printed precision or 0.5 %.
    table = two.mispricing(OIL[["roe", "standard_deviation"]], OIL["pbv"])
    _close_to_printed(table["predicted"], OIL["predicted"])
    # Crown Central's predicted PBV is negative: no meaningful mispricing.
    assert np.isnan(table.loc["CNPA", "relative_difference"])
    # Same signs as the printed column, and the book's extremes: Giant the
    # most undervalued, Harken the most overvalued.
    printed = OIL["mispricing"].dropna().astype(float)
    assert (
        np.sign(table.loc[printed.index, "relative_difference"]) == np.sign(printed)
    ).all()
    assert table["relative_difference"].idxmin() == "GI"
    assert table["relative_difference"].idxmax() == "HEC"


@pytest.mark.book
def test_oil_mismatch_matrix():
    # Figure 19.6 (p. 726, Russian ed.): the book draws no lines; with the
    # printed sector averages (PBV 2.30, ROE 12.23 %) as cutoffs, Unocal and
    # Exxon fall in the overvalued quadrant and six firms in the undervalued
    # one. (The text's reading - no overvalued firm; Pennzoil, Occidental,
    # Amerada Hess and Murphy undervalued - matches no single pair of lines.)
    quadrant = mismatch_quadrant(
        OIL["pbv"], OIL["roe"], multiple_cutoff=2.30, fundamental_cutoff=0.1223
    )
    assert sorted(quadrant[quadrant == "overvalued"].index) == ["UCL", "XOM"]
    assert sorted(quadrant[quadrant == "undervalued"].index) == sorted(
        ["SC", "MRO", "LHP", "AHC", "TOS", "OXY"]
    )
    medians = mismatch_quadrant(OIL["pbv"].to_numpy(), OIL["roe"].to_numpy())
    assert isinstance(medians, np.ndarray)
    assert set(medians) <= {
        "undervalued",
        "overvalued",
        "high multiple, high fundamental",
        "low multiple, low fundamental",
    }


def test_mismatch_quadrant_missing_and_errors():
    out = mismatch_quadrant(pd.Series([1.0, np.nan, 3.0]), pd.Series([0.1, 0.2, 0.05]))
    assert out.iloc[1] is None
    with pytest.raises(ValueError, match="same length"):
        mismatch_quadrant([1.0, 2.0], [0.1])
    with pytest.raises(ValueError, match="one-dimensional"):
        mismatch_quadrant(np.ones((2, 2)), np.ones((2, 2)))


class TestPublishedRegressions:
    def test_registry(self):
        table = published_regressions()
        assert {
            "pe_us_2011",
            "pbv_us_2011",
            "ps_us_2011",
            "ev_to_sales_us_2011",
        } <= set(table.index)
        assert table.attrs["source"].startswith("A. Damodaran")
        reg = published_regression("pbv_us_2011")
        assert isinstance(reg, PublishedRegression)
        assert reg.multiple == "pbv"
        assert reg.t_statistics["roe"] == 39.61
        assert "p. 729" in reg.source
        assert np.isnan(published_regression("pbv_japan_2011").t_statistics["roe"])
        with pytest.raises(KeyError, match="no published regression"):
            published_regression("pe_mars_2050")

    def test_every_entry_evaluates(self):
        for name in published_regressions().index:
            reg = published_regression(name)
            terms = [t for t in reg.coefficients.index if t != "intercept"]
            value = reg.predict(dict.fromkeys(terms, 0.0))
            assert value == pytest.approx(reg.coefficients["intercept"])

    @pytest.mark.book
    def test_sp500_earnings_yield(self):
        # Illustration 18.4 (p. 663, Russian ed.): EP = 0.0261 + 0.6869 T-bond
        # - 0.3655 (T-bond - T-bill), T-bond 3.29 %, T-bill 0.13 %. The book
        # plugs the T-bill rate into the spread term (and 0.026 for the
        # intercept): 0.026 + 0.6869(0.0329) - 0.3655(0.0013) = 0.0481, PE
        # "20.77" (1/0.0481 = 20.79). With the spread, EP = 0.0371 and PE 26.92.
        book_arithmetic = 0.026 + 0.6869 * 0.0329 - 0.3655 * 0.0013
        assert book_arithmetic == pytest.approx(0.0481, abs=0.00005)
        ep = predicted_multiple(
            "earnings_yield_sp500_1960_2010",
            treasury_bond_rate=0.0329,
            term_spread=0.0329 - 0.0013,
        )
        assert ep == pytest.approx(0.0371, abs=0.00005)
        assert 1 / ep == pytest.approx(26.92, abs=0.005)

    @pytest.mark.book
    def test_procter_and_gamble(self):
        # Illustration 18.9 (p. 674, Russian ed.): beta 0.90, payout 50 %,
        # growth 10 %. With the regression of p. 671 the predicted PE is 9.46
        # (P&G at 18 is overvalued); the book's arithmetic, 6.37 + 83.56(0.10)
        # + 5.83(0.90) + 5.06(0.50) = 22.50, flips the intercept and swaps the
        # beta and payout coefficients.
        pe = predicted_multiple("pe_us_2011", growth=0.10, beta=0.90, payout_ratio=0.50)
        assert pe == pytest.approx(9.455, abs=0.0005)
        book_arithmetic = 6.37 + 83.56 * 0.10 + 5.83 * 0.90 + 5.06 * 0.50
        assert book_arithmetic == pytest.approx(22.50, abs=0.005)

    @pytest.mark.book
    def test_value_line_review_question(self):
        # Review question 7 of ch. 18 (p. 705, Russian ed.): 18.69 + 0.0695 x 20
        # - 0.5082 x 1.15 - 0.4262 x 0.40 = 19.33 (growth in percent there).
        pe = predicted_multiple(
            "pe_value_line_1993", growth=0.20, beta=1.15, payout_ratio=0.40
        )
        assert pe == pytest.approx(19.33, abs=0.005)

    @pytest.mark.book
    def test_coca_cola_pbv(self):
        # Illustration 19.7 (pp. 729-730, Russian ed.): ROE 30 %, payout 50 %,
        # beta 0.90, growth 10 %: PBV -0.06 + 11.58(0.30) + 0.61(0.50) +
        # 0.29(0.90) + 8.85(0.10) = 4.865 ("4.87"); price 14.11 x 4.865 =
        # $68.645 (printed $68.64, i.e. truncated; 14.11 x 4.87 would be 68.72).
        pbv = predicted_multiple(
            "pbv_us_2011", roe=0.30, payout_ratio=0.50, beta=0.90, growth=0.10
        )
        assert pbv == pytest.approx(4.87, abs=0.005)
        assert 14.11 * pbv == pytest.approx(68.645, abs=0.0005)

    @pytest.mark.book
    def test_pbv_review_question(self):
        # Review question 6 of ch. 19 (pp. 747-748, Russian ed.).
        pbv = predicted_multiple(
            "pbv_review_question_19_6",
            payout_ratio=0.4,
            growth=0.15,
            beta=1.25,
            roe=0.25,
        )
        assert pbv == pytest.approx(5.3165, abs=0.00005)

    @pytest.mark.book
    def test_talbots(self):
        # Illustration 20.11 (pp. 776-777, Russian ed.): after-tax operating
        # margin 11.22 %, actual EV/S 1.27: predicted 0.80, and 0.88 with the
        # volatility of operating income (0.7391) and growth (22.5 %).
        first = predicted_multiple(
            "ev_to_sales_specialty_retailers_2000", after_tax_operating_margin=0.1122
        )
        assert first == pytest.approx(0.80, abs=0.005)
        second = predicted_multiple(
            "ev_to_sales_specialty_retailers_2000_risk",
            after_tax_operating_margin=0.1122,
            operating_income_volatility=0.7391,
            growth=0.225,
        )
        assert second == pytest.approx(0.88, abs=0.005)

    @pytest.mark.book
    def test_amazon(self):
        # Illustration 20.12 (pp. 777-778, Russian ed.): revenue of almost $2
        # billion, cash / |EBITDA| 2.12, revenue growth 148.1 %: PS 18.364
        # (actual 6.69). The regression needs ln(revenue in $ million); the
        # printed ln(1.92) gives 48.33. With $1,920 million the PS is 18.355;
        # the printed 18.364 implies $1,916 million, hence rel=5e-3.
        literal = 37.18 - 4.34 * np.log(1.92) + 0.75 * 2.12 + 8.37 * 1.481
        assert literal == pytest.approx(48.33, abs=0.005)
        ps = predicted_multiple(
            "ps_internet_retailers_2000_revenue",
            log_revenue=np.log(1920.0),
            cash_to_ebitda=2.12,
            revenue_growth=1.481,
        )
        assert ps == pytest.approx(18.364, rel=5e-3)

    @pytest.mark.book
    def test_whole_foods_grocery_regressions(self):
        # Illustration 20.13 (pp. 778-781, Russian ed.): Whole Foods' predicted
        # PS from the grocery regressions: 0.97 (2007, margin 3.41 %), 0.36
        # (2009, 2.77 %), 0.22 (2010, 1.44 %). For May 2011 the margin is in
        # percent in the regression (figure 20.9): 0.304 + 0.126 x 2.73 = 0.648;
        # the book plugs 0.273 and prints 0.34.
        assert predicted_multiple("ps_grocery_2007", net_margin=0.0341) == (
            pytest.approx(0.97, abs=0.005)
        )
        assert predicted_multiple("ps_grocery_2009", net_margin=0.0277) == (
            pytest.approx(0.36, abs=0.005)
        )
        assert predicted_multiple("ps_grocery_2010", net_margin=0.0144) == (
            pytest.approx(0.22, abs=0.005)
        )
        assert predicted_multiple("ps_grocery_2011", net_margin=0.0273) == (
            pytest.approx(0.648, abs=0.0005)
        )
        book_arithmetic = 0.304 + 0.126 * 0.273
        assert book_arithmetic == pytest.approx(0.34, abs=0.005)

    @pytest.mark.book
    def test_market_regressions_whole_foods_and_coca_cola(self):
        # Illustration 20.14 (pp. 783-784, Russian ed.): Whole Foods' PS 1.17
        # (actual 1.11); Coca-Cola's EV/S 2.68 (actual 159,080 / 35,119 = 4.53).
        ps = predicted_multiple(
            "ps_us_2011",
            growth=0.10,
            payout_ratio=0.2312,
            beta=1.00,
            net_margin=0.0273,
        )
        assert ps == pytest.approx(1.17, abs=0.005)
        ev_s = predicted_multiple(
            "ev_to_sales_us_2011",
            revenue_growth=0.096,
            debt_to_capital=0.0723,
            tax_rate=0.40,
            operating_margin=0.2406,
        )
        assert ev_s == pytest.approx(2.68, abs=0.005)
        actual_ev_to_sales = 159080 / 35119
        assert actual_ev_to_sales == pytest.approx(4.53, abs=0.005)

    @pytest.mark.book
    def test_nyse_review_question(self):
        # Review question 6 of ch. 20 (p. 796, Russian ed.): 0.8985.
        ps = predicted_multiple(
            "ps_nyse_1994", payout_ratio=0.35, growth=0.15, beta=1.25, net_margin=0.10
        )
        assert ps == pytest.approx(0.8985, abs=0.00005)

    def test_predicted_multiple_kinds(self):
        coef = {"intercept": 1.0, "roe": 10.0}
        firms = pd.DataFrame({"roe": [0.1, 0.2], "beta": [1.0, 1.2]}, index=["a", "b"])
        out = predicted_multiple(coef, firms)
        assert out.to_dict() == {"a": 2.0, "b": 3.0}
        grid = predicted_multiple(coef, roe=np.array([0.1, 0.2]))
        assert_allclose(grid, [2.0, 3.0])
        series = predicted_multiple(pd.Series(coef), roe=pd.Series([0.3], index=["z"]))
        assert series.to_dict() == {"z": 4.0}
        assert predicted_multiple({"roe": 10.0}, roe=0.1) == pytest.approx(1.0)
        constant = predicted_multiple(
            {"intercept": 2.0}, pd.DataFrame(index=["p", "q"])
        )
        assert constant.to_dict() == {"p": 2.0, "q": 2.0}

    def test_predicted_multiple_for_a_table_of_firms(self):
        # Regression: the prediction for a DataFrame of firms was named after
        # one of its columns ("roe"), and a firm given as a Series (a row of
        # such a table) was rejected.
        coef = {"intercept": 1.0, "roe": 10.0, "beta": 2.0}
        firms = pd.DataFrame({"roe": [0.1, 0.2], "beta": [1.0, 1.2]}, index=["a", "b"])
        for out in (
            predicted_multiple(coef, firms, beta=[2.0, 1.0]),
            published_regression("pbv_oil_2000").predict(firms),
        ):
            assert out.name is None
            assert list(out.index) == ["a", "b"]
        reordered = predicted_multiple(
            coef, firms, beta=pd.Series({"b": 2.0, "a": 1.0})
        )
        assert reordered.to_dict() == pytest.approx({"a": 4.0, "b": 7.0})
        assert predicted_multiple(coef, firms.loc["b"]) == pytest.approx(5.4)
        with pytest.raises(ValueError, match="beta has shape"):
            predicted_multiple(coef, firms, beta=np.ones((3, 1)))

    def test_registry_is_not_shared(self):
        # The objects returned are copies: changing them leaves the registry
        # (and later calls) unchanged.
        reg = published_regression("pe_us_2011")
        reg.coefficients["growth"] = 0.0
        reg.t_statistics.iloc[:] = 0.0
        table = published_regressions()
        table.loc["pe_us_2011", "r2"] = 0.0
        fresh = published_regression("pe_us_2011")
        assert fresh.coefficients["growth"] == 83.56
        assert fresh.t_statistics["growth"] == 16.93
        assert published_regressions().loc["pe_us_2011", "r2"] == fresh.r2

    def test_predicted_multiple_errors(self):
        with pytest.raises(TypeError, match="missing"):
            predicted_multiple({"intercept": 1.0, "roe": 10.0})
        with pytest.raises(TypeError, match="no variable"):
            predicted_multiple({"intercept": 1.0, "roe": 10.0}, roe=0.1, beta=1.0)
        with pytest.raises(TypeError, match="mapping"):
            predicted_multiple({"intercept": 1.0, "roe": 10.0}, [0.1])


def test_mismatch_quadrant_all_missing():
    out = mismatch_quadrant([np.nan, 1.0], [0.1, np.nan])
    assert list(out) == [None, None]


def test_mismatch_quadrant_missing_cutoff():
    # Regression: a nan cutoff compared False with every multiple and put
    # every firm in a "low multiple" quadrant; a missing cutoff leaves the
    # quadrants unknown (None), as missing values do.
    pbv = pd.Series({"A": 0.8, "B": 3.0, "C": 2.5, "D": 1.0})
    roe = pd.Series({"D": 0.05, "C": 0.20, "B": 0.06, "A": 0.18})
    out = mismatch_quadrant(pbv, roe, multiple_cutoff=float("nan"))
    assert list(out.index) == ["A", "B", "C", "D"]
    assert out.isna().all()
    out = mismatch_quadrant(pbv, roe, fundamental_cutoff=np.nan)
    assert out.isna().all()
