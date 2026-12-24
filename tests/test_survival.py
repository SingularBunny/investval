"""Tests of :mod:`investval.survival`.

Published examples: the remission times of the 6-mercaptopurine trial of
Freireich et al. (1963), the data Cox (1972) used, with the Kaplan-Meier
table of Klein and Moeschberger (2003, Table 4.1A) and the Breslow Cox fit
printed by Kleinbaum and Klein (2012, ch. 3). The other tests are synthetic
data with a known answer.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import investval as iv
from investval.exceptions import ConvergenceError, InvalidInputWarning
from investval.survival import (
    MISSED_OBSERVATIONS,
    CoxProportionalHazards,
    KaplanMeierResult,
    ListingDurationsResult,
    RestrictedMeanResult,
    kaplan_meier,
    listing_durations,
    rent_cut_breakeven,
    rent_cut_net_gain,
    restricted_mean_survival_time,
)

# Freireich et al. (1963), weeks in remission; 0 marks a censored time.
MP_TIME = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35]
MP_EVENT = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
PLACEBO_TIME = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]


def _exponential_sample(n, hazard_ratio, seed=42, base_rate=1 / 60):
    """Exponential durations; odd rows have the hazard multiplied."""
    rng = np.random.default_rng(seed)
    x = (np.arange(n) % 2).astype(float)
    rate = base_rate * np.where(x == 1, hazard_ratio, 1.0)
    return x, rng.exponential(1 / rate)


# ---------------------------------------------------------------------------
# Kaplan-Meier: published example
# ---------------------------------------------------------------------------


def test_kaplan_meier_reproduces_the_published_6mp_table():
    # Klein and Moeschberger, Survival Analysis, 2nd ed., Table 4.1A:
    # survival to three digits, Greenwood standard error to four.
    km = kaplan_meier(MP_TIME, MP_EVENT)
    assert isinstance(km, KaplanMeierResult)
    table = km.table
    assert list(table.index) == [6, 7, 10, 13, 16, 22, 23]
    assert list(table["at_risk"]) == [21, 17, 15, 12, 11, 7, 6]
    assert list(table["events"]) == [3, 1, 1, 1, 1, 1, 1]
    printed_s = [0.857, 0.807, 0.753, 0.690, 0.627, 0.538, 0.448]
    printed_se = [0.0764, 0.0869, 0.0963, 0.1068, 0.1141, 0.1282, 0.1346]
    np.testing.assert_allclose(table["survival"], printed_s, atol=5e-4)
    np.testing.assert_allclose(table["standard_error"], printed_se, atol=5e-5)


def test_median_and_its_interval_on_the_6mp_trial():
    # Medians 23 weeks (6-MP) and 8 weeks (placebo), as printed in Freireich
    # et al. and every survival textbook since. The Brookmeyer-Crowley bounds
    # on the log(-log) scale agree with lifelines 0.30.3: [13, not reached]
    # and [4, 11].
    km = kaplan_meier(MP_TIME, MP_EVENT)
    assert km.median == 23
    assert km.median_lower == 13
    assert math.isinf(km.median_upper)
    assert km.at_risk_at_median == 6
    placebo = kaplan_meier(PLACEBO_TIME)
    assert (placebo.median, placebo.median_lower, placebo.median_upper) == (8, 4, 11)


def test_log_log_bounds_match_the_textbook_formula():
    km = kaplan_meier(MP_TIME, MP_EVENT)
    first = km.table.iloc[0]
    # Kalbfleisch-Prentice interval at t = 6: S^exp(+-z sigma / log S).
    theta = 1.959964 * math.sqrt(3 / (21 * 18)) / abs(math.log(18 / 21))
    assert first["lower"] == pytest.approx((18 / 21) ** math.exp(theta))
    assert first["upper"] == pytest.approx((18 / 21) ** math.exp(-theta))


# ---------------------------------------------------------------------------
# Kaplan-Meier: the decisions the method stands on
# ---------------------------------------------------------------------------


def test_censored_observation_counts_as_survivor_not_dropped():
    # A listing still on the market after 40 days says the time is at least
    # 40. Dropping it would make the market look faster than it is.
    km = kaplan_meier([10, 40], [1, 0])
    assert km.n_observations == 2
    assert km.survival_at(10.0) == pytest.approx(0.5)
    assert km.survival_at(39.0) == pytest.approx(0.5)


def test_left_truncation_does_not_credit_unobserved_time():
    # A listing first seen at the age of 300 days says nothing about the
    # tenth day of anyone's life: it is not at risk there.
    km = kaplan_meier([340, 10], [0, 1], entry=[300, 0])
    assert list(km.table.index) == [10]
    assert km.table["at_risk"].iloc[0] == 1
    assert km.table["survival"].iloc[0] == 0.0


def test_curve_is_not_extrapolated_to_the_median():
    # A quarter removed: the time for half is unknown, and saying so is the
    # answer.
    km = kaplan_meier([9] * 20 + [52] * 200, [1] * 20 + [0] * 200)
    assert math.isinf(km.median)
    assert math.isinf(km.median_upper)
    assert km.at_risk_at_median is None


def test_median_when_half_is_removed():
    km = kaplan_meier([7] * 30 + [50] * 20)
    assert km.median == 7
    assert km.n_events == 50


def test_censoring_at_last_sighting_can_lengthen_but_never_shorten():
    # Observations lost from view are censored where they were last seen:
    # they can make the answer more cautious, never more optimistic.
    events = list(range(9, 49))
    lost = [40] * 5
    without = kaplan_meier(events)
    with_lost = kaplan_meier(events + lost, [1] * 40 + [0] * 5)
    assert with_lost.median >= without.median


def test_median_read_where_few_are_at_risk_reports_it():
    # 22 removals of 100 on day 10, 70 lost on day 20, 4 removals of the 8
    # left on day 100: the median falls where eight are watched.
    durations = [10] * 22 + [20] * 70 + [100] * 4 + [250] * 4
    events = [1] * 22 + [0] * 70 + [1] * 4 + [0] * 4
    km = kaplan_meier(durations, events)
    assert km.median == 100
    assert km.at_risk_at_median == 8
    assert km.median_lower <= km.median


def test_interval_widens_towards_the_tail():
    durations = [40, 70, 100, 130, 160, 190] * 5 + [250] * 100
    events = [1] * 30 + [0] * 100
    table = kaplan_meier(durations, events).table
    width = table["upper"] - table["lower"]
    assert width.iloc[-1] > width.iloc[0]


def test_exhausted_risk_set_gives_the_whole_unit_interval():
    km = kaplan_meier([1, 2, 3])
    last = km.table.iloc[-1]
    assert last["survival"] == 0.0
    assert (last["lower"], last["upper"]) == (0.0, 1.0)
    assert math.isnan(last["standard_error"])


def test_zero_length_observation_is_excluded_not_an_error():
    # First seen on the day it was removed: no time under observation.
    km = kaplan_meier([5, 10, 12], [1, 1, 0], entry=[5, 0, 0])
    assert km.n_observations == 2
    assert km.n_excluded == 1


@pytest.mark.parametrize("conf_type", ["log-log", "log", "plain"])
def test_bounds_stay_within_unit_interval(conf_type):
    rng = np.random.default_rng(1)
    durations = rng.exponential(30, 60).round()
    events = rng.random(60) < 0.7
    table = kaplan_meier(durations, events, conf_type=conf_type).table
    assert (table["lower"] >= 0).all() and (table["upper"] <= 1).all()
    assert (table["lower"] <= table["survival"] + 1e-12).all()
    assert (table["survival"] <= table["upper"] + 1e-12).all()


# ---------------------------------------------------------------------------
# Kaplan-Meier: identities
# ---------------------------------------------------------------------------

durations_strategy = st.lists(st.integers(1, 60), min_size=1, max_size=40)


@settings(max_examples=60, deadline=None)
@given(durations_strategy)
def test_without_censoring_the_curve_is_the_empirical_survival(durations):
    km = kaplan_meier(durations)
    d = np.asarray(durations, dtype=float)
    for t in km.table.index:
        assert km.survival_at(float(t)) == pytest.approx(float(np.mean(d > t)))


@settings(max_examples=60, deadline=None)
@given(durations_strategy, st.data())
def test_zero_entry_is_no_truncation(durations, data):
    events = data.draw(
        st.lists(st.booleans(), min_size=len(durations), max_size=len(durations))
    )
    plain = kaplan_meier(durations, events)
    entered = kaplan_meier(durations, events, entry=np.zeros(len(durations)))
    pd.testing.assert_frame_equal(plain.table, entered.table)


@settings(max_examples=40, deadline=None)
@given(durations_strategy, st.floats(0.1, 10.0))
def test_rescaling_time_rescales_the_curve(durations, scale):
    km = kaplan_meier(durations)
    scaled = kaplan_meier(np.asarray(durations) * scale)
    np.testing.assert_allclose(scaled.table.index, km.table.index * scale)
    np.testing.assert_allclose(scaled.table["survival"], km.table["survival"])


# ---------------------------------------------------------------------------
# Kaplan-Meier: kinds
# ---------------------------------------------------------------------------


def test_kaplan_meier_aligns_series_on_labels():
    index = [f"l{i}" for i in range(len(MP_TIME))]
    durations = pd.Series(MP_TIME, index=index)
    events = pd.Series(MP_EVENT, index=index).iloc[::-1]  # reversed order
    km = kaplan_meier(durations, events)
    pd.testing.assert_frame_equal(km.table, kaplan_meier(MP_TIME, MP_EVENT).table)


def test_survival_at_keeps_the_kind_of_its_input():
    km = kaplan_meier(MP_TIME, MP_EVENT)
    assert isinstance(km.survival_at(10.0), float)
    assert km.survival_at(0.0) == 1.0
    times = pd.Series([5.0, 6.0, 23.0], index=["a", "b", "c"])
    out = km.survival_at(times)
    assert isinstance(out, pd.Series) and list(out.index) == ["a", "b", "c"]
    assert out["b"] == pytest.approx(18 / 21)
    grid = km.survival_at(np.array([[1.0, 6.0], [22.0, 30.0]]))
    assert grid.shape == (2, 2)
    assert grid[1, 1] == pytest.approx(0.448, abs=5e-4)
    assert isinstance(km.survival_function, pd.Series)
    # Past the last follow-up the curve is not drawn on.
    assert math.isnan(km.survival_at(40.0))
    assert kaplan_meier([1.0, 2.0]).survival_at(40.0) == 0.0


def test_result_views():
    km = kaplan_meier(MP_TIME, MP_EVENT)
    assert km.to_series()["median"] == 23
    assert "table:" in km.summary()


# ---------------------------------------------------------------------------
# Kaplan-Meier: invalid input
# ---------------------------------------------------------------------------


def test_negative_duration_under_each_policy():
    with pytest.raises(ValueError, match="durations"):
        kaplan_meier([-1, 5, 6])
    with iv.config_context(invalid="nan"):
        km = kaplan_meier([-1, 5, 6])
    assert km.n_observations == 2 and km.n_excluded == 1
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
        kaplan_meier([-1, 5, 6])


def test_entry_after_duration_under_each_policy():
    with pytest.raises(ValueError, match="entry"):
        kaplan_meier([5, 6], entry=[7, 0])
    with iv.config_context(invalid="nan"):
        assert kaplan_meier([5, 6], entry=[7, 0]).n_excluded == 1


def test_missing_values_are_dropped_and_counted():
    km = kaplan_meier([5, np.nan, 6], [1, 1, np.nan])
    assert km.n_observations == 1 and km.n_excluded == 2


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"durations": [1, 2], "events": [1, 2]}, ValueError),
        ({"durations": [1, 2], "events": [1]}, ValueError),
        ({"durations": [1, 2], "entry": [0]}, ValueError),
        ({"durations": [[1, 2]]}, ValueError),
        ({"durations": [1, 2], "conf_type": "arcsine"}, ValueError),
        ({"durations": [1, 2], "confidence": 1.5}, ValueError),
    ],
)
def test_structural_errors_raise(kwargs, error):
    with pytest.raises(error):
        kaplan_meier(**kwargs)


# ---------------------------------------------------------------------------
# Restricted mean: expected time on the market within a horizon
# ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(durations_strategy, st.integers(1, 80))
def test_restricted_mean_without_censoring_is_the_mean_of_capped_times(
    durations, horizon
):
    km = kaplan_meier(durations)
    assume(horizon <= max(durations))
    rmst = restricted_mean_survival_time(km, horizon)
    expected = np.minimum(np.asarray(durations, dtype=float), horizon).mean()
    assert rmst.mean == pytest.approx(expected)


def test_restricted_mean_on_the_6mp_trial():
    # Area under the step curve to week 23, by hand:
    # 6 + 0.857*1 + 0.807*3 + 0.753*3 + 0.690*3 + 0.627*6 + 0.538*1.
    km = kaplan_meier(MP_TIME, MP_EVENT)
    rmst = restricted_mean_survival_time(km, 23)
    assert isinstance(rmst, RestrictedMeanResult)
    s = km.table["survival"].to_numpy()
    by_hand = 6 + s[0] * 1 + s[1] * 3 + s[2] * 3 + s[3] * 3 + s[4] * 6 + s[5] * 1
    assert rmst.mean == pytest.approx(by_hand)
    assert rmst.lower < rmst.mean < rmst.upper
    assert rmst.standard_error > 0


def test_restricted_mean_beyond_follow_up_under_each_policy():
    km = kaplan_meier([5, 10, 30], [1, 0, 0])
    with pytest.raises(ValueError, match="horizon"):
        restricted_mean_survival_time(km, 40)
    with iv.config_context(invalid="nan"):
        assert math.isnan(restricted_mean_survival_time(km, 40).mean)
    # After the curve reaches zero any horizon is fine.
    done = kaplan_meier([5, 10])
    assert restricted_mean_survival_time(done, 100).mean == pytest.approx(7.5)


def test_restricted_mean_needs_positive_horizon():
    with pytest.raises(ValueError):
        restricted_mean_survival_time(kaplan_meier([5, 10]), 0)


# ---------------------------------------------------------------------------
# Does a rent cut pay back
# ---------------------------------------------------------------------------

RENT = 20_000.0


def test_breakeven_is_the_cut_over_the_lease_in_months_of_rent():
    # 2000 x 11 / 20000 = 1.1 months of vacancy.
    assert rent_cut_breakeven(RENT, 2_000.0, 11) == pytest.approx(1.1)
    assert isinstance(rent_cut_breakeven(RENT, 2_000.0, 11), float)


def test_short_lease_makes_a_cut_cheap():
    # The cut is paid on every month of the lease; the vacancy saved is won
    # once. A monthly lease needs far less saved vacancy than a yearly one.
    assert rent_cut_breakeven(RENT, 2_000.0, 1) < rent_cut_breakeven(RENT, 2_000.0, 11)


def test_reletting_cost_raises_the_threshold():
    base = rent_cut_breakeven(RENT, 2_000.0, 11)
    assert rent_cut_breakeven(RENT, 2_000.0, 11, relet_cost=20_000.0) > base


def test_quarter_cut_on_a_monthly_lease_does_not_pay():
    # A cut of a quarter that saves six days (0.2 months): 4000 won once
    # against 5000 lost over the lease.
    assert rent_cut_net_gain(RENT, 5_000.0, 1, 0.2) == pytest.approx(-1_000.0)


def test_long_lease_makes_the_same_cut_worse_not_better():
    monthly = rent_cut_net_gain(RENT, 5_000.0, 1, 0.2)
    yearly = rent_cut_net_gain(RENT, 5_000.0, 11, 0.2)
    assert yearly == pytest.approx(0.2 * RENT - 11 * 5_000.0)
    assert yearly < monthly < 0


@settings(max_examples=80, deadline=None)
@given(
    st.floats(1_000, 1e6),
    st.floats(0.01, 0.99),
    st.integers(1, 60),
    st.floats(0, 1e5),
)
def test_net_gain_is_zero_at_the_breakeven(rent, share, lease, relet):
    cut = rent * share
    saved = rent_cut_breakeven(rent, cut, lease, relet_cost=relet)
    gain = rent_cut_net_gain(rent, cut, lease, saved, relet_cost=relet)
    assert gain == pytest.approx(0.0, abs=1e-6 * (cut * lease + relet))


def test_rent_cut_broadcasts_and_keeps_labels():
    leases = np.array([[1.0], [11.0]])
    table = rent_cut_breakeven(np.array([10_000.0, 20_000.0]), 1_000.0, leases)
    assert table.shape == (2, 2)
    assert table[1, 0] == pytest.approx(1.1)
    rents = pd.Series([10_000.0, 20_000.0], index=["a", "b"])
    out = rent_cut_net_gain(rents, 1_000.0, 1, 0.5)
    assert isinstance(out, pd.Series) and list(out.index) == ["a", "b"]


@pytest.mark.parametrize("cut", [0.0, -100.0, RENT, RENT * 2])
def test_meaningless_cut_under_each_policy(cut):
    with pytest.raises(ValueError, match="cut"):
        rent_cut_breakeven(RENT, cut, 11)
    with iv.config_context(invalid="nan"):
        assert math.isnan(rent_cut_breakeven(RENT, cut, 11))
    with iv.config_context(invalid="warn"), pytest.warns(InvalidInputWarning):
        rent_cut_breakeven(RENT, cut, 11)


@pytest.mark.parametrize("lease", [0, -1])
def test_lease_length_must_be_positive(lease):
    with pytest.raises(ValueError, match="lease_months"):
        rent_cut_breakeven(RENT, 2_000.0, lease)
    with iv.config_context(invalid="nan"):
        assert math.isnan(rent_cut_net_gain(RENT, 2_000.0, lease, 1.0))


def test_negative_reletting_cost_is_invalid():
    with pytest.raises(ValueError, match="relet_cost"):
        rent_cut_breakeven(RENT, 2_000.0, 11, relet_cost=-1.0)


# ---------------------------------------------------------------------------
# From listing observations to durations
# ---------------------------------------------------------------------------


def _presence(rows, times=None):
    times = list(range(len(rows[0]))) if times is None else times
    data = {f"l{i}": row for i, row in enumerate(rows)}
    return pd.DataFrame.from_dict(data, orient="index", columns=times, dtype=float)


T, F, N = 1.0, 0.0, np.nan


def test_default_rule_is_three_missed_observations():
    assert MISSED_OBSERVATIONS == 3
    res = listing_durations(_presence([[T, T, F, F, F], [T, T, T, F, F]]))
    assert isinstance(res, ListingDurationsResult)
    assert list(res.events) == [True, False]
    assert res.n_events == 1 and res.n_listings == 2


def test_censored_at_last_sighting_not_at_end_of_record():
    # A listing the crawl stopped visiting is not "on the market until
    # today": it is censored where it was last seen.
    res = listing_durations(_presence([[T, T, T, N, N, N, N]]), event_time="last_seen")
    assert not res.events.iloc[0]
    assert res.durations.iloc[0] == 2.0


def test_unobserved_cells_are_neither_sightings_nor_misses():
    res = listing_durations(_presence([[T, F, N, F, N], [T, F, N, F, F]]))
    assert list(res.events) == [False, True]


def test_reappearance_after_a_run_is_counted_as_false_removal():
    res = listing_durations(_presence([[T, F, F, F, T, T]]))
    assert not res.events.iloc[0]
    assert res.n_false_removals == 1
    assert res.durations.iloc[0] == 5.0


@pytest.mark.parametrize(
    ("event_time", "expected"),
    [("last_seen", 1.0), ("midpoint", 1.5), ("first_missed", 2.0), ("detected", 4.0)],
)
def test_event_time_conventions(event_time, expected):
    res = listing_durations(_presence([[T, T, F, F, F]]), event_time=event_time)
    assert res.durations.iloc[0] == expected
    assert res.table["interval_width"].iloc[0] == 1.0


def test_duration_counts_from_listing_date_with_entry():
    # Listed 22 May, first seen 20 August, last seen 22 August: 92 days on
    # the market, 90 of them before observation began.
    days = pd.date_range("2026-08-20", periods=6, freq="D")
    presence = _presence([[T, T, T, F, F, F]], times=list(days))
    res = listing_durations(
        presence,
        listed_at=pd.Series([pd.Timestamp("2026-05-22")], index=["l0"]),
        event_time="last_seen",
    )
    assert res.durations.iloc[0] == 92.0
    assert res.entry.iloc[0] == 90.0
    assert res.events.iloc[0]


def test_missing_listing_date_falls_back_to_first_sighting():
    presence = _presence([[T, T, F, F, F], [N, T, T, T, T]])
    res = listing_durations(presence, listed_at=[np.nan, -3.0])
    assert list(res.entry) == [0.0, 4.0]
    assert res.n_without_listing_time == 1


def test_never_seen_listings_are_left_out():
    res = listing_durations(_presence([[F, F, F, F], [T, T, F, T]]))
    assert res.n_listings == 1 and res.n_never_seen == 1
    assert list(res.durations.index) == ["l1"]


def test_durations_feed_kaplan_meier():
    rows = [[T] * (k + 1) + [F] * (8 - k) for k in range(1, 6)] + [[T] * 9] * 3
    res = listing_durations(_presence(rows))
    km = kaplan_meier(res.durations, res.events, entry=res.entry)
    assert km.n_events == 5 and km.n_observations == 8


def test_array_input_needs_times():
    presence = np.array([[T, T, F, F, F]])
    res = listing_durations(
        presence, times=[0.0, 7.0, 14.0, 21.0, 28.0], event_time="first_missed"
    )
    assert res.durations.iloc[0] == 14.0
    with pytest.raises(ValueError, match="times"):
        listing_durations(presence)


@settings(max_examples=80, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=15), st.integers(1, 5))
def test_event_iff_trailing_misses_reach_k(seen, k):
    assume(any(seen))
    row = [T if s else F for s in seen]
    first = seen.index(True)
    tail = seen[first:]
    # No interior run of k misses, so the rule only decides the trailing run.
    runs, current = [], 0
    for s in tail:
        current = 0 if s else current + 1
        runs.append(current)
    trailing = len(tail) - (max(i for i, s in enumerate(tail) if s) + 1)
    assume(all(r < k for r in runs[: len(tail) - trailing]))
    res = listing_durations(_presence([row]), missed_observations=k)
    assert bool(res.events.iloc[0]) == (trailing >= k)


@pytest.mark.parametrize("k", [0, -1])
def test_missed_observations_must_be_positive(k):
    with pytest.raises(ValueError):
        listing_durations(_presence([[T, F]]), missed_observations=k)


def test_missed_observations_must_be_integer():
    with pytest.raises(TypeError):
        listing_durations(_presence([[T, F]]), missed_observations=1.5)


def test_unsorted_or_bad_presence_raises():
    with pytest.raises(ValueError, match="increasing"):
        listing_durations(_presence([[T, F]], times=[5.0, 1.0]))
    with pytest.raises(ValueError, match="presence"):
        listing_durations(_presence([[T, 2.0]]))
    with pytest.raises(ValueError, match="event_time"):
        listing_durations(_presence([[T, F]]), event_time="whenever")


def test_listing_date_after_first_sighting_under_each_policy():
    presence = _presence([[T, T, F, F, F], [T, T, T, T, T]])
    with pytest.raises(ValueError, match="listed_at"):
        listing_durations(presence, listed_at=[0.5, 0.0])
    with iv.config_context(invalid="nan"):
        res = listing_durations(presence, listed_at=[0.5, 0.0])
    assert list(res.durations.index) == ["l1"]


# ---------------------------------------------------------------------------
# Cox proportional hazards
# ---------------------------------------------------------------------------


def _freireich_frame():
    x = pd.DataFrame({"placebo": [0.0] * 21 + [1.0] * 21})
    durations = pd.Series(MP_TIME + PLACEBO_TIME, dtype=float)
    events = pd.Series(MP_EVENT + [1] * 21)
    return x, durations, events


def test_cox_breslow_reproduces_the_published_fit():
    # Kleinbaum and Klein, Survival Analysis: A Self-Learning Text, 3rd ed.,
    # ch. 3, remission data, Breslow ties: coefficient 1.509, standard error
    # 0.410, hazard ratio 4.523, 95 % interval 2.027 to 10.094.
    x, durations, events = _freireich_frame()
    model = CoxProportionalHazards(ties="breslow").fit(x, durations, events)
    assert model.coef_[0] == pytest.approx(1.509, abs=5e-4)
    assert model.standard_errors_[0] == pytest.approx(0.410, abs=5e-4)
    assert model.hazard_ratios_[0] == pytest.approx(4.523, abs=5e-4)
    assert model.confidence_intervals_[0, 0] == pytest.approx(2.027, abs=5e-4)
    assert model.confidence_intervals_[0, 1] == pytest.approx(10.094, abs=5e-4)


def test_cox_efron_matches_r_and_lifelines():
    # R survival::coxph and lifelines (Efron ties, both): 1.572, 0.412;
    # lifelines 0.30.3 gives a log partial likelihood of -85.008.
    x, durations, events = _freireich_frame()
    model = CoxProportionalHazards().fit(x, durations, events)
    assert model.coef_[0] == pytest.approx(1.572, abs=5e-4)
    assert model.standard_errors_[0] == pytest.approx(0.412, abs=5e-4)
    assert model.log_likelihood_ == pytest.approx(-85.008, abs=5e-4)
    assert model.log_likelihood_ > model.log_likelihood_null_
    assert list(model.summary_.index) == ["placebo"]


def test_cox_recovers_a_known_hazard_ratio():
    x, durations = _exponential_sample(400, hazard_ratio=2.0)
    model = CoxProportionalHazards().fit(x[:, None], durations)
    low, high = model.confidence_intervals_[0]
    assert 1.6 < model.hazard_ratios_[0] < 2.5
    assert low < 2.0 < high


def test_cox_does_not_find_an_effect_that_is_not_there():
    x, durations = _exponential_sample(400, hazard_ratio=1.0)
    model = CoxProportionalHazards().fit(x[:, None], durations)
    low, high = model.confidence_intervals_[0]
    assert low < 1.0 < high


def test_cox_with_delayed_entry_recovers_the_effect():
    # Objects are seen only if still on the market at a random age; the
    # entry age keeps the estimate on target.
    rng = np.random.default_rng(7)
    n = 3000
    x = rng.integers(0, 2, n).astype(float)
    durations = rng.exponential(60 / np.where(x == 1, 2.0, 1.0))
    entry = rng.uniform(0, 90, n)
    kept = durations > entry
    model = CoxProportionalHazards().fit(
        x[kept, None], durations[kept], entry=entry[kept]
    )
    assert model.hazard_ratios_[0] == pytest.approx(2.0, rel=0.15)
    assert model.n_observations_ == int(kept.sum())


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.2, 5.0), st.floats(0.0, 30.0))
def test_cox_depends_on_time_only_through_order(seed, scale, shift):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(40, 2))
    durations = rng.exponential(10, 40) + 1
    events = rng.random(40) < 0.8
    assume(events.sum() >= 5)
    a = CoxProportionalHazards().fit(x, durations, events)
    b = CoxProportionalHazards().fit(x, durations * scale + shift, events)
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-6, atol=1e-8)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.floats(-5.0, 5.0), st.floats(0.5, 4.0))
def test_cox_coefficients_follow_shifts_and_scales_of_features(seed, shift, scale):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(50, 1))
    durations = rng.exponential(10, 50)
    a = CoxProportionalHazards().fit(x, durations)
    b = CoxProportionalHazards().fit(x * scale + shift, durations)
    assert b.coef_[0] == pytest.approx(a.coef_[0] / scale, rel=1e-6, abs=1e-9)


def test_cox_with_pandas_keeps_names_and_labels():
    x, durations = _exponential_sample(200, hazard_ratio=2.0)
    index = [f"l{i}" for i in range(200)]
    frame = pd.DataFrame({"photos": x}, index=index)
    shuffled = pd.Series(durations, index=index).sample(frac=1.0, random_state=0)
    model = CoxProportionalHazards().fit(frame, shuffled)
    reference = CoxProportionalHazards().fit(x[:, None], durations)
    np.testing.assert_allclose(model.coef_, reference.coef_)
    assert list(model.feature_names_in_) == ["photos"]
    prediction = model.predict(frame.iloc[:3])
    assert isinstance(prediction, pd.Series) and list(prediction.index) == index[:3]
    assert prediction.iloc[1] == pytest.approx(model.hazard_ratios_[0])


def test_cox_predict_on_arrays():
    x, durations = _exponential_sample(200, hazard_ratio=2.0)
    model = CoxProportionalHazards().fit(x[:, None], durations)
    out = model.predict(np.array([[0.0], [1.0]]))
    np.testing.assert_allclose(out, [1.0, model.hazard_ratios_[0]])


def test_cox_score_is_concordance():
    x, durations = _exponential_sample(400, hazard_ratio=3.0)
    model = CoxProportionalHazards().fit(x[:, None], durations)
    c = model.score(x[:, None], durations)
    assert 0.5 < c < 1.0
    # A perfect ranking: the higher the feature, the sooner the event.
    z = np.arange(10.0)[:, None]
    assert model.score(z, 20.0 - z[:, 0]) == pytest.approx(1.0)
    assert model.score(z, 1.0 + z[:, 0]) == pytest.approx(0.0)


def test_proportionality_test_passes_proportional_data():
    x, durations = _exponential_sample(600, hazard_ratio=2.0, seed=3)
    model = CoxProportionalHazards().fit(x[:, None], durations)
    test = model.proportional_hazards_test_
    assert list(test.columns) == ["statistic", "p_value"]
    assert test["p_value"].iloc[0] > 0.05


def _reversing_effect(early_scale, late_scale, switch, seed=5, n=1500):
    """The feature speeds removal before ``switch`` and slows it after."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n).astype(float)
    early = rng.exponential(np.where(x == 1, *early_scale))
    late = switch + rng.exponential(np.where(x == 1, *late_scale))
    return x, np.where(early < switch, early, late)


def test_proportionality_test_catches_an_effect_that_reverses():
    # Four times faster before day 15, almost seven times slower after it.
    x, durations = _reversing_effect((15.0, 60.0), (100.0, 15.0), 15.0)
    model = CoxProportionalHazards().fit(x[:, None], durations)
    assert model.proportional_hazards_test_["p_value"].iloc[0] < 1e-6


@pytest.mark.parametrize(
    ("transform", "statistic"),
    [("rank", 4.3236), ("identity", 14.7606), ("log", 4.3193), ("km", 4.3236)],
)
def test_proportionality_statistic_agrees_with_lifelines(transform, statistic):
    # lifelines 0.30.3, proportional_hazard_test on the same sample (no tied
    # times, so average and sequential ranks coincide).
    x, durations = _reversing_effect((5.0, 20.0), (80.0, 20.0), 20.0)
    model = CoxProportionalHazards(ph_time_transform=transform)
    model.fit(x[:, None], durations)
    assert model.coef_[0] == pytest.approx(1.257151, abs=5e-6)
    assert model.proportional_hazards_test_["statistic"].iloc[0] == pytest.approx(
        statistic, abs=5e-5
    )


@pytest.mark.parametrize("transform", ["rank", "identity", "log", "km"])
def test_proportionality_transforms(transform):
    x, durations = _exponential_sample(300, hazard_ratio=2.0, seed=4)
    model = CoxProportionalHazards(ph_time_transform=transform)
    model.fit(x[:, None], durations)
    assert np.isfinite(model.proportional_hazards_test_["statistic"]).all()


def test_cox_constant_feature_raises():
    with pytest.raises(ValueError, match="variation"):
        CoxProportionalHazards().fit(np.ones((10, 1)), np.arange(1.0, 11.0))


def test_cox_structural_errors():
    x = np.zeros((4, 1))
    x[:2] = 1
    with pytest.raises(ValueError):
        CoxProportionalHazards().fit(x, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="ties"):
        CoxProportionalHazards(ties="exact").fit(x, [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="event"):
        CoxProportionalHazards().fit(x, [1.0, 2.0, 3.0, 4.0], [0, 0, 0, 0])


def test_cox_negative_durations_under_each_policy():
    x = np.array([[0.0], [1.0], [0.0], [1.0], [1.0]])
    durations = [-1.0, 2.0, 3.0, 4.0, 1.5]
    with pytest.raises(ValueError, match="durations"):
        CoxProportionalHazards().fit(x, durations)
    with iv.config_context(invalid="nan"):
        model = CoxProportionalHazards().fit(x, durations)
    assert model.n_observations_ == 4 and model.n_excluded_ == 1


def test_cox_refuses_an_infinite_hazard_ratio():
    # Every object with the feature leaves before every object without it.
    x = np.r_[np.zeros(10), np.ones(10)][:, None]
    durations = np.r_[np.arange(11.0, 21.0), np.arange(1.0, 11.0)]
    with pytest.raises(ConvergenceError, match="infinite"):
        CoxProportionalHazards().fit(x, durations)


def test_cox_reports_non_convergence():
    x, durations = _exponential_sample(100, hazard_ratio=2.0)
    with pytest.raises(ConvergenceError):
        CoxProportionalHazards(max_iter=1).fit(x[:, None], durations)
