from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from scipy import stats

import investval as iv
from investval import auctions as au
from investval.exceptions import InvalidInputWarning

# ---------------------------------------------------------------------------
# Synthetic closed auctions with a known answer
# ---------------------------------------------------------------------------

# 50 auctions on 10 days: 30 lots sold at the start price (one bidder), 20
# contested lots with premia 5 %, 10 %, ..., 100 % over the start.
CONTESTED = [0.05 * k for k in range(1, 21)]
PREMIA = [0.0] * 30 + CONTESTED
START = 1_000_000.0


def _sample(premia=None, n_days=10, start=START):
    premia = PREMIA if premia is None else premia
    starts = [start] * len(premia)
    finals = [start * (1.0 + p) for p in premia]
    days = [f"2026-06-{1 + i % n_days:02d}" for i in range(len(premia))]
    return starts, finals, days


def _fit(**kwargs):
    starts, finals, days = _sample()
    return au.premium_distribution(starts, finals, groups=days, **kwargs)


# ---------------------------------------------------------------------------
# Fitting: the effective sample is the number of auction days
# ---------------------------------------------------------------------------


def test_fit_counts_and_shares():
    dist = _fit()
    assert dist.n_observations == 50
    assert dist.n_excluded == 0
    assert dist.n_groups == 10
    assert dist.share_at_start == pytest.approx(0.6)
    assert dist.share_above_start == pytest.approx(0.4)
    assert dist.method == "empirical"


def test_mean_premium_counts_contested_lots_only():
    # Over all lots the mean premium is 0.21, an outcome no lot had.
    dist = _fit()
    assert dist.mean_premium_when_contested == pytest.approx(0.525)
    assert dist.median_premium_when_contested == pytest.approx(0.525)
    assert dist.mean_premium == pytest.approx(0.21)


def test_too_few_groups_refuses_even_with_many_observations():
    # Outcomes cluster within an auction day: 50 lots from 4 days are four
    # observations of the market, not fifty.
    starts, finals, days = _sample(n_days=4)
    with pytest.raises(ValueError, match="groups"):
        au.premium_distribution(starts, finals, groups=days)


def test_too_few_observations_refuses_even_with_many_groups():
    few = [0.0, 0.2, 0.4] * 3
    starts, finals, days = _sample(few, n_days=9)
    with pytest.raises(ValueError, match="observations"):
        au.premium_distribution(starts, finals, groups=days)


def test_missing_group_labels_form_one_group():
    # Undated auctions must not inflate the number of days: together they are
    # one group, so all-undated data has one group and is refused.
    starts, finals, _ = _sample()
    with pytest.raises(ValueError, match="groups"):
        au.premium_distribution(starts, finals, groups=[None] * len(starts))
    dist = au.premium_distribution(
        starts, finals, groups=[None] * 40 + list(range(10)), min_groups=5
    )
    assert dist.n_groups == 11


def test_without_groups_every_auction_is_its_own_group():
    starts, finals, _ = _sample()
    dist = au.premium_distribution(starts, finals)
    assert dist.n_groups == 50


def test_refusal_under_nan_and_warn_policies():
    starts, finals, days = _sample(n_days=4)
    with iv.config_context(invalid="nan"):
        dist = au.premium_distribution(starts, finals, groups=days)
        assert np.isnan(dist.share_at_start)
        assert dist.quantiles.isna().all()
        assert np.isnan(au.win_probability(START, START, dist))
        assert np.isnan(au.sufficient_bid(START, dist))
        assert np.isnan(au.expected_purchase_price(START, dist))
        assert np.isnan(au.expected_auction_npv(1.5 * START, START, dist))
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
        dist = au.premium_distribution(starts, finals, groups=days)
    assert dist.n_observations == 50 and dist.n_groups == 4


def test_unusable_pairs_are_dropped_and_counted():
    starts, finals, days = _sample()
    starts = [*starts, np.nan, 0.0, -1.0, START]
    finals = [*finals, START, START, START, np.nan]
    days = [*days, "a", "b", "c", "d"]
    dist = au.premium_distribution(starts, finals, groups=days)
    assert dist.n_observations == 50
    assert dist.n_excluded == 4
    assert dist.n_groups == 10


def test_rounding_within_tolerance_counts_as_the_start_price():
    premia = [0.0004] * 30 + CONTESTED
    starts, finals, days = _sample(premia)
    dist = au.premium_distribution(starts, finals, groups=days)
    assert dist.share_at_start == pytest.approx(0.6)
    assert au.win_probability(START, START, dist) == pytest.approx(0.6)
    exact = au.premium_distribution(starts, finals, groups=days, tolerance=0.0)
    assert exact.share_at_start == 0.0


def test_below_start_prices_count_as_the_start_price():
    premia = [-0.1] * 5 + [0.0] * 25 + CONTESTED
    starts, finals, days = _sample(premia)
    dist = au.premium_distribution(starts, finals, groups=days)
    assert dist.share_at_start == pytest.approx(0.6)
    assert dist.premiums.min() == 0.0


def test_quantiles_table():
    dist = _fit()
    assert dist.quantiles.index.name == "probability"
    assert list(dist.quantiles.index) == [0.5, 0.8, 0.9, 0.95]
    # Inverse of the empirical distribution: the smallest premium with at
    # least the given share of auctions at or below it.
    assert_allclose(dist.quantiles.to_numpy(), [0.0, 0.5, 0.75, 0.9])
    assert dist.quantiles[0.8] > dist.quantiles[0.5]


def test_share_interval_widens_when_outcomes_cluster_by_day():
    # Day 1-6: every lot at the start; days 7-10: every lot contested. Per
    # lot the sample looks like 50 independent draws; per day it is 10.
    premia = [0.0] * 30 + CONTESTED
    starts, finals, _ = _sample(premia)
    days = [i // 5 for i in range(50)]
    clustered = au.premium_distribution(starts, finals, groups=days)
    independent = au.premium_distribution(starts, finals)
    assert clustered.share_above_start == independent.share_above_start
    width_c = clustered.share_above_start_upper - clustered.share_above_start_lower
    width_i = independent.share_above_start_upper - independent.share_above_start_lower
    assert width_c > 1.5 * width_i
    lower = independent.share_above_start_lower
    assert 0.0 <= lower < 0.4 < independent.share_above_start_upper <= 1.0


def test_share_interval_formula_without_groups():
    n, p = 50, 0.4
    se = np.sqrt(p * (1 - p) / (n - 1))
    t = stats.t.ppf(0.975, n - 1)
    starts, finals, _ = _sample()
    dist = au.premium_distribution(starts, finals)
    assert dist.share_above_start_standard_error == pytest.approx(se)
    assert dist.share_above_start_lower == pytest.approx(p - t * se)
    assert dist.share_above_start_upper == pytest.approx(p + t * se)


def test_result_is_frozen():
    dist = _fit()
    with pytest.raises(dataclasses.FrozenInstanceError):
        dist.share_at_start = 0.5
    with pytest.raises(ValueError, match="read-only"):
        dist.premiums[0] = 1.0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"method": "kernel"}, ValueError),
        ({"min_groups": 2.5}, TypeError),
        ({"min_groups": 0}, ValueError),
        ({"min_observations": 1}, ValueError),
        ({"tolerance": -0.01}, ValueError),
        ({"confidence": 1.0}, ValueError),
        ({"quantiles": [0.5, 1.0]}, ValueError),
    ],
)
def test_invalid_options_raise(kwargs, error):
    with pytest.raises(error):
        _fit(**kwargs)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same number"):
        au.premium_distribution([1.0, 2.0], [1.0])
    starts, finals, days = _sample()
    with pytest.raises(ValueError, match="groups"):
        au.premium_distribution(starts, finals, groups=days[:-1])


# ---------------------------------------------------------------------------
# Win probability and the sufficient bid
# ---------------------------------------------------------------------------


def test_win_probability_values():
    dist = _fit()
    assert au.win_probability(START, START, dist) == pytest.approx(0.6)
    assert au.win_probability(1.5 * START, START, dist) == pytest.approx(0.8)
    assert au.win_probability(3.0 * START, START, dist) == 1.0
    assert au.win_probability(0.9 * START, START, dist) == 0.0
    assert isinstance(au.win_probability(START, START, dist), float)


def test_win_probability_rises_with_the_bid():
    dist = _fit()
    modest = au.win_probability(2_000_000.0, 2_000_000.0, dist)
    generous = au.win_probability(3_000_000.0, 2_000_000.0, dist)
    assert modest < generous


def test_sufficient_bid_values():
    dist = _fit()
    assert au.sufficient_bid(START, dist) == pytest.approx(1.5 * START)
    assert au.sufficient_bid(START, dist, probability=0.5) == pytest.approx(START)
    assert au.sufficient_bid(START, dist) > START


@pytest.mark.parametrize("probability", [0.0, 1.0, -0.5, 2.0])
def test_sufficient_bid_rejects_probability_outside_unit_interval(probability):
    dist = _fit()
    with pytest.raises(ValueError, match="probability"):
        au.sufficient_bid(START, dist, probability=probability)
    with iv.config_context(invalid="nan"):
        assert np.isnan(au.sufficient_bid(START, dist, probability=probability))


@pytest.mark.parametrize(("bid", "start"), [(2e6, 0.0), (2e6, -1.0), (0.0, 2e6)])
def test_win_probability_rejects_non_positive_prices(bid, start):
    dist = _fit()
    with pytest.raises(ValueError, match="positive"):
        au.win_probability(bid, start, dist)
    with iv.config_context(invalid="nan"):
        assert np.isnan(au.win_probability(bid, start, dist))
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
        au.win_probability(bid, start, dist)


def test_missing_prices_give_nan_not_zero():
    # Zero would mean "you will certainly lose"; a missing price means "unknown".
    dist = _fit()
    assert np.isnan(au.win_probability(np.nan, START, dist))
    assert np.isnan(au.win_probability(START, np.nan, dist))
    assert np.isnan(au.sufficient_bid(np.nan, dist))


def test_distribution_argument_must_be_a_fitted_distribution():
    with pytest.raises(TypeError, match="PremiumDistributionResult"):
        au.win_probability(2e6, 2e6, None)
    with pytest.raises(TypeError, match="PremiumDistributionResult"):
        au.sufficient_bid(2e6, {"share_at_start": 0.5})


# ---------------------------------------------------------------------------
# Expected purchase price and NPV
# ---------------------------------------------------------------------------


def test_expected_purchase_price_values():
    dist = _fit()
    # Unconditional: start x (1 + mean premium) = start x 1.21.
    assert au.expected_purchase_price(START, dist) == pytest.approx(1.21 * START)
    # Given a maximum price of 1.5 x start, the lots won cost 1.06875 x start.
    capped = au.expected_purchase_price(START, dist, max_price=1.5 * START)
    assert capped == pytest.approx(1.06875 * START)
    assert START < capped < au.expected_purchase_price(START, dist)


def test_expected_npv_values():
    dist = _fit()
    value = 1.6 * START
    naive = value - START
    expected = au.expected_auction_npv(value, START, dist, max_price=1.5 * START)
    assert expected == pytest.approx(425_000.0)
    at_value = au.expected_auction_npv(value, START, dist, max_price=value)
    assert at_value == pytest.approx(426_000.0)
    uncapped = au.expected_auction_npv(value, START, dist)
    assert uncapped == pytest.approx(value - 1.21 * START)
    assert naive > at_value > expected
    assert at_value > uncapped


def test_expected_purchase_price_undefined_when_nothing_cleared():
    dist = _fit()
    with pytest.raises(ValueError, match="max_price"):
        au.expected_purchase_price(START, dist, max_price=0.5 * START)
    with iv.config_context(invalid="nan"):
        assert np.isnan(au.expected_purchase_price(START, dist, max_price=0.5 * START))
    # The NPV is defined: never winning earns nothing.
    assert au.expected_auction_npv(2 * START, START, dist, max_price=0.5 * START) == 0


def test_expected_npv_rejects_non_positive_max_price():
    dist = _fit()
    with pytest.raises(ValueError, match="positive"):
        au.expected_auction_npv(2 * START, START, dist, max_price=0.0)


# ---------------------------------------------------------------------------
# Lognormal tail
# ---------------------------------------------------------------------------


def _lognormal_sample(seed=0, n=2_000, share=0.5, mu=-1.0, sigma=0.5):
    rng = np.random.default_rng(seed)
    contested = rng.random(n) >= share
    premia = np.where(contested, rng.lognormal(mu, sigma, n), 0.0)
    days = np.arange(n) % 40
    return np.full(n, START), START * (1 + premia), days, premia


def test_lognormal_recovers_parameters():
    starts, finals, days, premia = _lognormal_sample()
    dist = au.premium_distribution(starts, finals, groups=days, method="lognormal")
    positive = premia[premia > 0.001]
    assert dist.lognormal_mu == pytest.approx(np.log(positive).mean())
    assert dist.lognormal_sigma == pytest.approx(np.log(positive).std())
    assert dist.lognormal_mu == pytest.approx(-1.0, abs=0.05)
    assert dist.lognormal_sigma == pytest.approx(0.5, abs=0.05)


def test_lognormal_formulas_match_scipy():
    starts, finals, days, _ = _lognormal_sample()
    dist = au.premium_distribution(starts, finals, groups=days, method="lognormal")
    s, mu, sigma = dist.share_at_start, dist.lognormal_mu, dist.lognormal_sigma
    tail = stats.lognorm(sigma, scale=np.exp(mu))
    bid = 1.4 * START
    expected_w = s + (1 - s) * tail.cdf(0.4)
    assert au.win_probability(bid, START, dist) == pytest.approx(expected_w)
    q = 0.9
    expected_bid = START * (1 + tail.ppf((q - s) / (1 - s)))
    assert au.sufficient_bid(START, dist, probability=q) == pytest.approx(expected_bid)
    assert au.sufficient_bid(START, dist, probability=s / 2) == pytest.approx(START)
    # Partial expectation by numerical integration.
    partial = tail.expect(lambda x: x, lb=0, ub=0.4)
    value = 1.5 * START
    expected_npv = value * expected_w - START * (expected_w + (1 - s) * partial)
    npv = au.expected_auction_npv(value, START, dist, max_price=bid)
    assert npv == pytest.approx(expected_npv, rel=1e-6)
    mean = (1 - s) * tail.mean()
    assert dist.mean_premium == pytest.approx(mean)
    assert au.expected_purchase_price(START, dist) == pytest.approx(START * (1 + mean))


def test_lognormal_needs_spread_in_contested_premia():
    premia = [0.0] * 30 + [0.2] * 20
    starts, finals, days = _sample(premia)
    with pytest.raises(ValueError, match="lognormal"):
        au.premium_distribution(starts, finals, groups=days, method="lognormal")


# ---------------------------------------------------------------------------
# Identities
# ---------------------------------------------------------------------------

_premia = st.lists(
    st.one_of(st.just(0.0), st.floats(0.01, 2.0)), min_size=20, max_size=60
)


@settings(max_examples=60, deadline=None)
@given(premia=_premia, q=st.floats(0.01, 0.99))
def test_sufficient_bid_is_the_smallest_bid_winning_share_q(premia, q):
    starts, finals, _ = _sample(premia)
    dist = au.premium_distribution(starts, finals)
    bid = au.sufficient_bid(START, dist, probability=q)
    assert au.win_probability(bid, START, dist) >= q - 1e-12
    lower = dist.premiums[dist.premiums < bid / START - 1.0 - 1e-9]
    if lower.size:
        below = START * (1.0 + lower.max())
        assert au.win_probability(below, START, dist) < q


@settings(max_examples=60, deadline=None)
@given(premia=_premia)
def test_win_probability_at_start_is_share_at_start(premia):
    starts, finals, _ = _sample(premia)
    dist = au.premium_distribution(starts, finals)
    assert au.win_probability(START, START, dist) == pytest.approx(dist.share_at_start)


@settings(max_examples=60, deadline=None)
@given(
    premia=_premia,
    value_ratio=st.floats(0.8, 3.0),
    cap_ratio=st.floats(0.5, 4.0),
    method=st.sampled_from(["empirical", "lognormal"]),
)
def test_bidding_up_to_the_value_maximises_expected_npv(
    premia, value_ratio, cap_ratio, method
):
    # In an ascending auction a bidder who pays the clearing price does best by
    # staying in up to their own value (Krishna, Auction Theory, ch. 2).
    starts, finals, _ = _sample(premia)
    contested = [p for p in premia if p > 0.001]
    if method == "lognormal" and (len(contested) < 2 or np.ptp(contested) == 0):
        return
    dist = au.premium_distribution(starts, finals, method=method)
    value = value_ratio * START
    best = au.expected_auction_npv(value, START, dist, max_price=value)
    other = au.expected_auction_npv(value, START, dist, max_price=cap_ratio * START)
    assert best >= other - 1e-6 * START
    assert best >= 0.0


@settings(max_examples=60, deadline=None)
@given(premia=_premia, value_ratio=st.floats(0.5, 3.0), cap=st.floats(1.0, 3.0))
def test_npv_is_win_probability_times_conditional_margin(premia, value_ratio, cap):
    starts, finals, _ = _sample(premia)
    dist = au.premium_distribution(starts, finals)
    value, max_price = value_ratio * START, cap * START
    w = au.win_probability(max_price, START, dist)
    if w == 0.0:
        return
    price = au.expected_purchase_price(START, dist, max_price=max_price)
    npv = au.expected_auction_npv(value, START, dist, max_price=max_price)
    assert npv == pytest.approx(w * (value - price), abs=1e-6 * START)
    # Ranking by the start price overstates the expected NPV.
    assert npv <= max(value - START, 0.0) + 1e-6 * START


# ---------------------------------------------------------------------------
# Kinds: pandas and broadcasting
# ---------------------------------------------------------------------------


def test_pandas_inputs_keep_labels():
    starts, finals, days = _sample()
    index = [f"lot{i}" for i in range(50)]
    s = pd.Series(starts, index=index)
    f = pd.Series(finals, index=index).sample(frac=1.0, random_state=0)
    g = pd.Series(days, index=index).sample(frac=1.0, random_state=1)
    dist = au.premium_distribution(s, f, groups=g)
    assert dist.share_at_start == pytest.approx(0.6)
    assert dist.n_groups == 10

    bids = pd.Series([1.0e6, 1.5e6, 3.0e6], index=["a", "b", "c"], name="bid")
    out = au.win_probability(bids, START, dist)
    assert isinstance(out, pd.Series)
    assert list(out.index) == ["a", "b", "c"]
    assert_allclose(out.to_numpy(), [0.6, 0.8, 1.0])

    lots = pd.Series([1.0e6, 2.0e6], index=["x", "y"])
    assert_allclose(au.sufficient_bid(lots, dist).to_numpy(), [1.5e6, 3.0e6])
    npv = au.expected_auction_npv(lots * 1.6, lots, dist, max_price=lots * 1.5)
    assert list(npv.index) == ["x", "y"]
    assert_allclose(npv.to_numpy(), [425_000.0, 850_000.0])
    price = au.expected_purchase_price(lots, dist)
    assert list(price.index) == ["x", "y"]


def test_pandas_mask_follows_labels():
    dist = _fit()
    starts = pd.Series([START, 0.0], index=["ok", "bad"])
    with iv.config_context(invalid="nan"):
        out = au.win_probability(
            pd.Series([START, START], index=["bad", "ok"]), starts, dist
        )
    assert out["ok"] == pytest.approx(0.6)
    assert np.isnan(out["bad"])


def test_arrays_broadcast():
    dist = _fit()
    bids = np.array([1.0, 1.5, 3.0])[:, None] * START
    starts = np.array([START, 2 * START])
    out = au.win_probability(bids, starts, dist)
    assert out.shape == (3, 2)
    assert_allclose(out[:, 0], [0.6, 0.8, 1.0])
    assert_allclose(out[:, 1], [0.0, 0.0, 0.8])

    table = au.sufficient_bid(starts[:, None], dist, probability=[0.5, 0.8, 0.9])
    assert table.shape == (2, 3)
    assert_allclose(table[0], [1.0e6, 1.5e6, 1.75e6])

    caps = np.array([1.0, 1.5, 1.6]) * START
    npv = au.expected_auction_npv(1.6 * START, START, dist, max_price=caps)
    assert npv.shape == (3,)
    assert_allclose(npv[1:], [425_000.0, 426_000.0])
