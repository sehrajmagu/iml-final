"""Check the processed laps table.  Run:  python -m pytest"""

import json

import pandas as pd
import pytest

from src import config, preprocess
from src.race_data import load_race

pytestmark = pytest.mark.skipif(
    not preprocess.LAPS_PATH.exists(), reason="run python -m src.preprocess first")

FEATURES = config.NUMERIC_FEATURES + config.BINARY_FEATURES + config.CATEGORICAL_FEATURES


@pytest.fixture(scope="module")
def table():
    return pd.read_parquet(preprocess.LAPS_PATH)


@pytest.fixture(scope="module")
def fitted():
    return json.loads(preprocess.FITTED_PATH.read_text())


def lap(table, year, rnd, driver, number):
    row = table[(table["year"] == year) & (table["round"] == rnd)
                & (table["driver_code"] == driver) & (table["lap_number"] == number)]
    return row.iloc[0]


def test_features_are_complete_and_exclude_the_target(table):
    assert table[FEATURES].notna().all().all()
    assert config.TARGET not in FEATURES
    assert table[config.TARGET].between(1, 20).all()


def test_fitted_values_do_not_depend_on_later_seasons(fitted):
    """Fitting again on 2022 alone must give exactly the saved values."""
    only_2022 = pd.concat([preprocess.build_race(2022, r) for r in range(1, 23)],
                          ignore_index=True)
    assert preprocess.fit(only_2022) == fitted


@pytest.mark.parametrize("year, rnd, cutoff_lap", [
    (2022, 7, 39), (2022, 15, 57), (2023, 3, 29), (2023, 9, 8), (2023, 13, 36),
    (2023, 16, 27), (2024, 8, 8), (2024, 21, 35), (2024, 23, 43)])
def test_features_use_nothing_after_the_lap_end(monkeypatch, year, rnd, cutoff_lap):
    """Deleting everything after a cutoff must not change any earlier feature."""
    laps, results, meta = load_race(year, rnd)
    full = preprocess.build_race(year, rnd)
    cutoff = laps.loc[laps["LapNumber"] == cutoff_lap, "Time"].min()
    known = laps[laps["Time"] <= cutoff].reset_index(drop=True)
    monkeypatch.setattr(preprocess, "load_race", lambda *_: (known, results, meta))
    partial = preprocess.build_race(year, rnd)

    expected = full[full["lap_end"] <= cutoff].reset_index(drop=True)
    assert len(partial) > 100
    assert set(config.NUMERIC_FEATURES + config.BINARY_FEATURES) <= set(partial.columns)
    pd.testing.assert_frame_equal(partial, expected)


def test_unrepresentative_laps_have_no_lap_time(table):
    perez = lap(table, 2023, 16, "PER", 14)  # retired, rejoined 40 minutes later
    assert perez["lap_time_missing"] == 1 and pd.isna(perez["lap_time"])
    assert lap(table, 2024, 8, "LEC", 1)["lap_time_missing"] == 1  # red flag
    assert ((table["lap_time_missing"] == 1) == table["lap_time"].isna()).all()


def test_red_flag_tyre_change_is_not_a_pit_stop(table):
    assert lap(table, 2024, 8, "LEC", 2)["pit_stops"] == 0


def test_yellow_flags_are_ignored(table):
    raw, _, _ = load_race(2022, 1)
    yellow = raw[raw["TrackStatus"].isin(["2", "12", "21"])].iloc[0]
    assert lap(table, 2022, 1, yellow["Driver"], yellow["LapNumber"])["sc_flag"] == 0


def test_gaps(table, fitted):
    # Cars that cross the line together: the one with a gap ahead of it comes first.
    done = table[table["lap_completed"]].sort_values(
        ["gap_to_leader", "gap_ahead"], ascending=[True, False])
    lap_key = ["year", "round", "lap_number"]
    assert (done.groupby(lap_key)["gap_to_leader"].min() == 0).all()
    assert (done["gap_ahead"] >= 0).all()
    # Without capped values, the gaps to the car ahead add up to the gap to the leader.
    capped = (done["gap_ahead"] >= fitted["gap_cap"]["gap_ahead"]) | (
        done["gap_to_leader"] >= fitted["gap_cap"]["gap_to_leader"])
    clean = done[~capped.groupby([done[k] for k in lap_key]).transform("any")]
    added = clean.groupby(lap_key)["gap_ahead"].cumsum()
    assert len(clean) > 1000
    assert (added - clean["gap_to_leader"]).abs().max() < 0.01


def test_position_changes_add_up(table):
    """Grid position minus all places gained is the current position."""
    table = table.sort_values(["year", "round", "driver_code", "lap_number"])
    gained = table.groupby(["year", "round", "driver_code"])["pos_change"].cumsum()
    assert (table["grid_position"] - gained == table["track_position"]).all()


def test_sector_fractions(table):
    known = table[table["sector_missing"] == 0]
    total = known[["s1_frac", "s2_frac", "s3_frac"]].sum(axis=1)
    assert ((total - 1).abs() < 0.002).all()
    assert table[["s1_frac", "s2_frac", "s3_frac"]].stack().between(0, 1).all()
    assert (table.loc[table["lap_number"] == 1, "sector_missing"] == 1).all()
    assert (table.loc[table["lap_time_missing"] == 1, "sector_missing"] == 1).all()


def test_stints_and_stops(table):
    """Red-flag tyre changes add a stint but no stop."""
    assert (table["stint_number"] >= 1).all()
    leclerc = lap(table, 2024, 8, "LEC", 2)
    assert leclerc["stint_number"] == 2 and leclerc["pit_stops"] == 0
    assert lap(table, 2023, 9, "VER", 3)["stint_number"] == 1  # drive-through


def test_renamed_teams_keep_their_id(table, fitted):
    teams = table.groupby("team_name")["team"].unique()
    assert {"rb", "sauber"} <= set(fitted["vocabulary"]["team"])
    assert (table["team"] > 0).all() and (teams.map(len) == 1).all()
