from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose

import investval as iv
from investval import ratio_study as rs
from investval.exceptions import InvalidInputWarning

# ---------------------------------------------------------------------------
# Published examples
# ---------------------------------------------------------------------------

# IAAO, Standard on Ratio Studies (approved September 2026), Table 10.1:
# assessed value and sale price of 54 residential sales. Table 10.2 reports the
# statistics of this sample.
IAAO_2026_AV = [
    240_000, 144_000, 392_000, 199_200, 340_800, 472_000, 336_000, 284_800,
    436_000, 191_200, 225_000, 194_000, 481_600, 338_400, 164_800, 252_800,
    945_000, 280_000, 407_000, 423_000, 306_800, 236_800, 361_000, 290_400,
    235_200, 415_000, 381_000, 380_000, 875_000, 680_000, 329_000, 457_000,
    516_000, 295_200, 580_000, 840_000, 640_000, 660_000, 354_000, 800_000,
    390_000, 800_000, 469_000, 1_000_000, 920_000, 527_000, 800_000, 786_000,
    496_000, 1_000_000, 320_000, 960_000, 952_000, 327_200,
]  # fmt: skip
IAAO_2026_SP = [
    690_000, 296_250, 787_500, 372_000, 574_500, 795_000, 559_500, 465_000,
    693_600, 298_500, 350_000, 295_000, 732_000, 495_000, 237_000, 352_500,
    1_289_000, 379_000, 540_000, 560_000, 390_000, 300_000, 450_000, 345_000,
    277_500, 485_000, 442_000, 435_000, 998_000, 772_500, 365_000, 487_000,
    547_500, 300_000, 580_000, 840_000, 622_500, 637_500, 340_000, 750_000,
    352_500, 705_000, 410_000, 859_500, 787_500, 440_000, 648_000, 630_000,
    388_500, 765_000, 243_750, 720_000, 705_000, 240_000,
]  # fmt: skip

# IAAO, Standard on Ratio Studies (approved April 2013), Appendix D, Table D-1:
# illustration of the PRB on 25 sales.
IAAO_2013_AV = [
    116_700, 130_300, 130_200, 145_500, 134_100, 153_900, 143_400, 156_900,
    169_000, 149_200, 160_100, 191_400, 177_200, 205_500, 206_500, 243_800,
    211_600, 242_500, 258_400, 265_900, 305_700, 291_600, 312_800, 352_200,
    354_900,
]  # fmt: skip
IAAO_2013_SP = [
    114_500, 121_000, 133_900, 139_000, 145_000, 156_500, 161_100, 169_500,
    175_000, 181_000, 188_900, 205_000, 216_150, 219_000, 235_000, 249_000,
    258_900, 263_000, 305_900, 312_500, 336_000, 360_000, 399_900, 418_500,
    459_000,
]  # fmt: skip


def _pairs(n, bias=0.0, noise=0.02, seed=0):
    """Estimates and prices; ``bias`` makes the error grow with the price.

    With ``bias = 0`` the estimate is unbiased: the ratio does not depend on
    the price. A positive value makes expensive objects estimated relatively
    higher than cheap ones (progressivity).
    """
    rng = np.random.default_rng(seed)
    price = rng.uniform(1_000_000, 8_000_000, n)
    ratio = 1.0 + bias * (price / 4_000_000 - 1) + rng.normal(0, noise, n)
    return price * ratio, price


class TestPublishedExamples:
    def test_iaao_2026_table_10_2(self):
        # Table 10.2 of the 2026 standard, 90 % two-tailed confidence intervals.
        res = rs.ratio_study(IAAO_2026_AV, IAAO_2026_SP, confidence=0.90)
        assert res.n_observations == 54
        assert res.n_excluded == 0
        assert res.mean_ratio == pytest.approx(0.8938, abs=5e-5)
        assert res.median_ratio == pytest.approx(0.8678, abs=5e-5)
        assert res.weighted_mean_ratio == pytest.approx(0.9003, abs=5e-5)
        assert res.cod == pytest.approx(24.65, abs=5e-3)
        assert res.prd == pytest.approx(0.993, abs=5e-4)
        assert res.prb == pytest.approx(0.1871, abs=5e-5)
        assert res.prb / res.prb_standard_error == pytest.approx(3.113, abs=5e-4)
        # The lower bound 0.086457 is printed as 0.0864 (truncated rather than
        # rounded), hence a tolerance of one unit of the last digit.
        assert res.prb_lower == pytest.approx(0.0864, abs=1e-4)
        assert res.prb_upper == pytest.approx(0.2878, abs=5e-5)
        # 90 % median confidence interval (0.7867, 0.9840), Appendix D.2.
        assert res.median_ratio_lower == pytest.approx(0.7867, abs=5e-5)
        assert res.median_ratio_upper == pytest.approx(0.9840, abs=5e-5)

    def test_iaao_2013_table_d1(self):
        # Table D-1 of the 2013 standard: PRB -0.120, standard error 0.025,
        # t-value -4.721, 95 % interval -0.172 to -0.067; median 0.910,
        # mean 0.903, weighted mean 0.879, PRD 1.027, COD 7.5.
        # The standard divides ln(value) by 0.693 instead of ln 2, which moves
        # the slope by 2e-4 relative; the printed digits are unaffected.
        res = rs.ratio_study(IAAO_2013_AV, IAAO_2013_SP, min_sample=20)
        assert res.median_ratio == pytest.approx(0.910, abs=5e-4)
        assert res.mean_ratio == pytest.approx(0.903, abs=5e-4)
        assert res.weighted_mean_ratio == pytest.approx(0.879, abs=5e-4)
        assert res.prd == pytest.approx(1.027, abs=5e-4)
        assert res.cod == pytest.approx(7.5, abs=0.05)
        assert res.prb == pytest.approx(-0.120, abs=5e-4)
        assert res.prb_standard_error == pytest.approx(0.025, abs=5e-4)
        assert res.prb / res.prb_standard_error == pytest.approx(-4.721, abs=5e-3)
        assert res.prb_lower == pytest.approx(-0.172, abs=5e-4)
        assert res.prb_upper == pytest.approx(-0.067, abs=5e-4)
        # The 2013 rule: the 95 % interval lies outside +-0.05 but not entirely
        # outside +-0.10, so the bias is significant but not proven unacceptable.
        assert res.prb_verdict == "watch"
        assert res.bias_direction == "regressive"

    @pytest.mark.parametrize(
        ("n", "lower", "upper"),
        [
            (5, (0.8800, 0.1200), (0.8800, 0.1200)),
            (6, (0.6333, 0.3667), (0.6333, 0.3667)),
            (7, (0.2286, 0.7714), (0.2286, 0.7714)),
            (16, (0.8261, 0.1739), (0.8261, 0.1739)),
            (30, (0.9876, 0.0124), (0.9876, 0.0124)),
        ],
    )
    def test_small_sample_median_interval_matches_table_d41(self, n, lower, upper):
        # Table D.4.1 of the 2026 standard: 90 % median interval as a weighted
        # average of two adjacent order statistics R_k and R_k+1. With ratios
        # equal to their ranks the bound is the interpolated rank itself.
        ranks = np.arange(1.0, n + 1)
        lo, hi = rs.median_confidence_interval(ranks, confidence=0.90)
        table = {
            5: (1, 5),
            6: (1, 6),
            7: (1, 7),
            16: (5, 12),
            30: (11, 20),
        }
        k_low, k_high = table[n]
        expected_lo = lower[0] * k_low + lower[1] * (k_low + 1)
        expected_hi = upper[0] * k_high + upper[1] * (k_high - 1)
        assert lo == pytest.approx(expected_lo, abs=5e-4)
        assert hi == pytest.approx(expected_hi, abs=5e-4)


# ---------------------------------------------------------------------------
# Measures and their decisions
# ---------------------------------------------------------------------------


class TestRatioStudy:
    def test_thin_sample_is_refused(self):
        """Median and slope on two dozen pairs rest on a few sales."""
        est, price = _pairs(rs.MIN_SAMPLE - 1)
        with pytest.raises(ValueError, match="at least 30"):
            rs.ratio_study(est, price)

    def test_thin_sample_under_nan_policy(self):
        est, price = _pairs(rs.MIN_SAMPLE - 1)
        with iv.config_context(invalid="nan"):
            res = rs.ratio_study(est, price)
        assert res.n_observations == rs.MIN_SAMPLE - 1
        assert np.isnan(res.median_ratio) and np.isnan(res.prb)
        assert res.prb_verdict is None and res.bias_direction is None

    def test_thin_sample_under_warn_policy(self):
        est, price = _pairs(rs.MIN_SAMPLE - 1)
        with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
            res = rs.ratio_study(est, price)
        assert np.isnan(res.cod)

    def test_enough_pairs_compute(self):
        res = rs.ratio_study(*_pairs(rs.MIN_SAMPLE + 20))
        assert res.n_observations == rs.MIN_SAMPLE + 20

    def test_unusable_pairs_are_dropped_not_repaired(self):
        """A zero or a missing price is not replaced by an average."""
        est, price = _pairs(rs.MIN_SAMPLE + 5)
        price[0], price[1], est[2] = 0.0, np.nan, np.nan
        est[3] = -5.0
        res = rs.ratio_study(est, price)
        assert res.n_observations == len(price) - 4
        assert res.n_excluded == 4

    def test_degenerate_prices_raise(self):
        """All sales at one price: the slope on value is undefined."""
        with pytest.raises(ValueError, match="value proxy"):
            rs.ratio_study([2_000_000.0] * 40, [2_000_000.0] * 40)

    def test_degenerate_prices_under_nan_policy(self):
        with iv.config_context(invalid="nan"):
            res = rs.ratio_study([2_000_000.0] * 40, [2_000_000.0] * 40)
        assert res.median_ratio == 1.0
        assert np.isnan(res.prb)
        assert res.prb_verdict is None

    def test_unbiased_estimate_passes(self):
        res = rs.ratio_study(*_pairs(200, bias=0.0, noise=0.02))
        assert abs(res.prb) <= rs.PRB_ACCEPTABLE
        assert res.prb_verdict == "acceptable"
        assert res.bias_direction == "none"

    def test_bias_with_value_is_caught(self):
        res = rs.ratio_study(*_pairs(200, bias=0.30, noise=0.02))
        assert res.prb > rs.PRB_UNACCEPTABLE
        assert res.prb_verdict == "unacceptable"
        assert res.bias_direction == "progressive"

    def test_sign_of_bias(self):
        up = rs.ratio_study(*_pairs(200, bias=0.30, seed=1))
        down = rs.ratio_study(*_pairs(200, bias=-0.30, seed=1))
        assert up.prb > 0 > down.prb
        assert down.bias_direction == "regressive"

    def test_share_within_counts_from_one(self):
        # The share answers "how far from the price", not "from our median".
        est = np.array([1.05, 1.15, 0.85, 1.3, 0.5] * 8) * 100.0
        price = np.full(est.shape, 100.0) * np.linspace(1.0, 1.0001, est.size)
        res = rs.ratio_study(est, price)
        assert res.share_within.loc[0.10] == pytest.approx(0.2)
        assert res.share_within.loc[0.20] == pytest.approx(0.6)
        assert list(res.share_within.index) == [0.10, 0.20]

    def test_custom_tolerances(self):
        res = rs.ratio_study(*_pairs(100), tolerances=[0.05, 0.15, 0.25])
        assert list(res.share_within.index) == [0.05, 0.15, 0.25]
        assert res.share_within.is_monotonic_increasing

    def test_cod_verdict_needs_a_range(self):
        """The standard sets COD by property class; no class, no verdict."""
        res = rs.ratio_study(*_pairs(100, noise=0.02))
        assert res.cod_verdict is None
        res = rs.ratio_study(*_pairs(100, noise=0.02), cod_range=(5.0, 15.0))
        assert res.cod_verdict == "watch"  # below 5: suspiciously uniform
        res = rs.ratio_study(*_pairs(100, noise=0.10), cod_range=(5.0, 15.0))
        assert res.cod_verdict == "acceptable"
        res = rs.ratio_study(*_pairs(100, noise=0.40), cod_range=(5.0, 15.0))
        assert res.cod_verdict == "unacceptable"

    def test_cod_ranges_table(self):
        # Table 11.1 of the 2026 standard.
        assert rs.COD_RANGES["residential"] == (5.0, 15.0)
        assert rs.COD_RANGES["residential, newer or homogeneous"] == (4.0, 10.0)
        assert rs.COD_RANGES["commercial"] == (10.0, 25.0)
        assert rs.COD_RANGES["vacant land"] == (10.0, 20.0)

    def test_pandas_inputs_align_on_labels(self):
        est, price = _pairs(60)
        idx = [f"lot{i}" for i in range(60)]
        s_est = pd.Series(est, index=idx)
        s_price = pd.Series(price, index=idx).iloc[::-1]
        res = rs.ratio_study(s_est, s_price)
        ref = rs.ratio_study(est, price)
        assert res.prb == pytest.approx(ref.prb)
        assert res.cod == pytest.approx(ref.cod)
        # A label present in one Series only is a missing pair, excluded.
        res = rs.ratio_study(s_est.iloc[1:], s_price)
        assert res.n_observations == 59 and res.n_excluded == 1

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same number"):
            rs.ratio_study([1.0, 2.0], [1.0, 2.0, 3.0])

    def test_two_dimensional_input_raises(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            rs.ratio_study(np.ones((40, 2)), np.ones((40, 2)))

    def test_bad_confidence_raises(self):
        with pytest.raises(ValueError, match="confidence"):
            rs.ratio_study(*_pairs(60), confidence=1.5)

    def test_result_is_frozen_and_printable(self):
        res = rs.ratio_study(*_pairs(60))
        with pytest.raises(AttributeError):
            res.cod = 1.0  # type: ignore[misc]
        assert "RatioStudyResult" in res.summary()
        assert "prb" in res.to_series().index

    @settings(max_examples=50, deadline=None)
    @given(
        st.floats(0.5, 2.0),
        st.floats(0.1, 10.0),
        st.integers(0, 10_000),
    )
    def test_scale_invariance(self, level, currency, seed):
        """Measures do not depend on the currency; level moves only the level."""
        est, price = _pairs(60, bias=0.1, noise=0.1, seed=seed)
        base = rs.ratio_study(est, price)
        scaled = rs.ratio_study(est * level * currency, price * currency)
        assert scaled.median_ratio == pytest.approx(base.median_ratio * level)
        assert scaled.cod == pytest.approx(base.cod)
        assert scaled.prd == pytest.approx(base.prd)
        assert scaled.prb == pytest.approx(base.prb, abs=1e-9)


class TestVerdicts:
    @pytest.mark.parametrize(
        ("prb", "expected"),
        [
            (0.0, "acceptable"),
            (0.05, "acceptable"),
            (-0.05, "acceptable"),
            (0.08, "watch"),
            (-0.099, "watch"),
            (0.11, "unacceptable"),
            (-0.5, "unacceptable"),
        ],
    )
    def test_prb_point_thresholds_match_the_standard(self, prb, expected):
        """+-0.05 acceptable, beyond +-0.10 unacceptable (IAAO 2013)."""
        assert rs.prb_verdict(prb) == expected

    def test_prb_interval_rule(self):
        # Point beyond 0.10, but the interval reaches back inside: not proven.
        assert rs.prb_verdict(0.12, lower=0.07, upper=0.17) == "watch"
        assert rs.prb_verdict(0.12, lower=0.105, upper=0.135) == "unacceptable"
        assert rs.prb_verdict(0.04, lower=-0.01, upper=0.09) == "acceptable"

    def test_prb_verdict_2026_edition(self):
        # The 2026 edition keeps only the +-0.05 band.
        assert rs.prb_verdict(0.08, unacceptable=0.05) == "unacceptable"

    def test_prb_verdict_kinds(self):
        out = rs.prb_verdict(np.array([[0.0, 0.08], [0.2, -0.01]]))
        assert out.shape == (2, 2)
        assert out.tolist() == [["acceptable", "watch"], ["unacceptable", "acceptable"]]
        s = rs.prb_verdict(pd.Series([0.0, 0.3], index=["a", "b"]))
        assert list(s.index) == ["a", "b"] and s["b"] == "unacceptable"
        assert rs.prb_verdict(float("nan")) is None

    def test_prb_verdict_bad_thresholds(self):
        with pytest.raises(ValueError, match="acceptable"):
            rs.prb_verdict(0.0, acceptable=0.2, unacceptable=0.1)

    def test_level_verdict(self):
        assert rs.level_verdict(1.0) == "acceptable"
        assert rs.level_verdict(1.12, lower=1.05, upper=1.2) == "watch"
        assert rs.level_verdict(1.2, lower=1.12, upper=1.3) == "unacceptable"
        assert rs.level_verdict(0.85) == "unacceptable"
        assert rs.level_verdict(0.95, level_range=(0.97, 1.03)) == "unacceptable"

    def test_prd_verdict(self):
        assert rs.prd_verdict(1.0) == "acceptable"
        assert rs.prd_verdict(1.03) == "acceptable"
        assert rs.prd_verdict(1.08) == "unacceptable"
        assert rs.prd_verdict(0.97) == "unacceptable"
        assert rs.prd_verdict(np.array([1.0, 1.1])).tolist() == [
            "acceptable",
            "unacceptable",
        ]

    def test_cod_verdict(self):
        assert rs.cod_verdict(10.0, cod_range=(5.0, 15.0)) == "acceptable"
        assert rs.cod_verdict(3.0, cod_range=(5.0, 15.0)) == "watch"
        assert rs.cod_verdict(20.0, cod_range=(5.0, 15.0)) == "unacceptable"

    def test_bad_range_raises(self):
        with pytest.raises(ValueError, match="level_range"):
            rs.level_verdict(1.0, level_range=(1.1, 0.9))


class TestBiasDirection:
    """Which side is biased, and when the data cannot say."""

    def test_prd_and_prb_disagree_means_undetermined(self):
        # PRD above 1.03 says "cheap objects estimated high", a positive PRB
        # says "expensive ones": the direction is not established.
        assert rs.bias_direction(0.12, prd=1.08) == "undetermined"
        assert rs.bias_direction(-0.06, prd=0.95) == "undetermined"

    def test_agreeing_measures_name_the_side(self):
        assert rs.bias_direction(-0.2, prd=1.12) == "regressive"
        assert rs.bias_direction(0.4, prd=0.95) == "progressive"
        assert rs.bias_direction(0.4) == "progressive"

    def test_acceptable_bias_has_no_direction(self):
        assert rs.bias_direction(0.02, prd=1.2) == "none"

    def test_nan(self):
        assert rs.bias_direction(float("nan")) is None


def _noisy_pairs(n, *, estimate_noise, price_noise, slope=0.0, seed=0):
    """Pairs around a true value with independent noise on both sides.

    ``slope`` is the true vertical bias: ln(estimate / value) grows by
    ``slope`` per unit of ln(value / its mean).
    """
    rng = np.random.default_rng(seed)
    log_value = rng.normal(np.log(3e6), 0.5, n)
    centred = log_value - log_value.mean()
    estimate = np.exp(log_value + slope * centred + rng.normal(0, estimate_noise, n))
    price = np.exp(log_value + rng.normal(0, price_noise, n))
    second_look = np.exp(log_value + rng.normal(0, price_noise, n))
    return estimate, price, second_look, np.exp(log_value)


class TestVerticalBias:
    def test_noise_makes_the_two_proxies_disagree(self):
        """Unbiased noisy estimate: regressive on price, progressive on estimate."""
        est, price, _, _ = _noisy_pairs(800, estimate_noise=0.3, price_noise=0.3)
        res = rs.vertical_bias(est, price)
        assert res.slopes.loc["price", "prb"] < 0 < res.slopes.loc["estimate", "prb"]
        assert res.measures_disagree
        assert res.direction == "undetermined"
        assert 0.0 < res.log_correlation < 1.0

    def test_independent_measure_establishes_the_direction(self):
        est, price, second, _ = _noisy_pairs(
            800, estimate_noise=0.2, price_noise=0.2, slope=-0.3, seed=3
        )
        res = rs.vertical_bias(est, price, value=second)
        assert res.slopes.loc["value", "upper"] < 0
        assert res.direction == "regressive"

    def test_independent_measure_without_bias_is_undetermined(self):
        est, price, second, _ = _noisy_pairs(
            400, estimate_noise=0.3, price_noise=0.3, seed=5
        )
        res = rs.vertical_bias(est, price, value=second)
        lo, hi = res.slopes.loc["value", ["lower", "upper"]]
        assert lo < 0 < hi
        assert res.direction == "undetermined"

    def test_real_bias_shows_on_both_proxies(self):
        est, price, _, _ = _noisy_pairs(
            800, estimate_noise=0.02, price_noise=0.02, slope=0.4, seed=2
        )
        res = rs.vertical_bias(est, price)
        assert not res.measures_disagree
        assert res.direction == "progressive"

    def test_slopes_table(self):
        est, price, second, _ = _noisy_pairs(200, estimate_noise=0.2, price_noise=0.2)
        res = rs.vertical_bias(est, price)
        assert list(res.slopes.index) == ["price", "estimate", "iaao"]
        assert list(res.slopes.columns) == [
            "prb",
            "standard_error",
            "lower",
            "upper",
            "n_observations",
        ]
        res = rs.vertical_bias(est, price, value=second)
        assert list(res.slopes.index) == ["price", "estimate", "iaao", "value"]
        iaao = rs.price_related_bias(est, price)
        assert res.slopes.loc["iaao", "prb"] == pytest.approx(iaao.prb)


class TestPriceRelatedBias:
    def test_matches_ratio_study(self):
        res = rs.price_related_bias(IAAO_2026_AV, IAAO_2026_SP, confidence=0.90)
        assert res.prb == pytest.approx(0.1871, abs=5e-5)
        assert (res.lower, res.upper) == pytest.approx((0.0864, 0.2878), abs=1e-4)
        assert res.proxy == "iaao" and res.method == "ols"
        assert res.n_observations == 54

    def test_proxies(self):
        est, price, second, _ = _noisy_pairs(300, estimate_noise=0.3, price_noise=0.3)
        by_price = rs.price_related_bias(est, price, proxy="price")
        by_estimate = rs.price_related_bias(est, price, proxy="estimate")
        by_value = rs.price_related_bias(est, price, value=second)
        assert by_price.prb < 0 < by_estimate.prb
        assert by_value.proxy == "value"

    def test_value_with_other_proxy_raises(self):
        with pytest.raises(ValueError, match="proxy"):
            rs.price_related_bias(
                [1.0] * 40, [1.0] * 40, value=[1.0] * 40, proxy="price"
            )

    def test_unknown_proxy_raises(self):
        with pytest.raises(ValueError, match="proxy"):
            rs.price_related_bias([1.0] * 40, [1.0] * 40, proxy="cadastre")

    def test_cluster_bootstrap(self):
        """Objects of one building are not independent: resample buildings."""
        est, price, second, _ = _noisy_pairs(300, estimate_noise=0.2, price_noise=0.2)
        buildings = np.repeat(np.arange(60), 5)
        res = rs.price_related_bias(
            est, price, value=second, groups=buildings, random_state=0
        )
        assert res.method == "cluster bootstrap"
        assert res.lower < res.prb < res.upper
        again = rs.price_related_bias(
            est, price, value=second, groups=buildings, random_state=0
        )
        assert (again.lower, again.upper) == (res.lower, res.upper)
        ols = rs.price_related_bias(est, price, value=second)
        assert res.prb == pytest.approx(ols.prb)

    def test_groups_length_mismatch(self):
        with pytest.raises(ValueError, match="groups"):
            rs.price_related_bias([1.0, 2.0] * 20, [1.0, 2.0] * 20, groups=[1, 2])

    def test_value_pairs_by_label(self):
        est, price, second, _ = _noisy_pairs(100, estimate_noise=0.2, price_noise=0.2)
        idx = pd.Index(range(100)) * 10
        a = rs.price_related_bias(
            pd.Series(est, idx),
            pd.Series(price, idx),
            value=pd.Series(second, idx)[::-1],
        )
        b = rs.price_related_bias(est, price, value=second)
        assert a.prb == pytest.approx(b.prb)

    def test_ols_formula_against_numpy(self):
        est, price = _pairs(120, bias=0.1, noise=0.1, seed=9)
        r = est / price
        m = np.median(r)
        x = np.log2(0.5 * price + 0.5 * est / m)
        y = (r - m) / m
        slope = np.polyfit(x, y, 1)[0]
        assert_allclose(rs.price_related_bias(est, price).prb, slope)
