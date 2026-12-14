"""Check that the FastF1 and OpenF1 files are interchangeable.

Run:  python -m pytest
"""

import pandas as pd
import pytest

from src import config
from src.extract import LAP_COLUMNS, RESULT_COLUMNS
from src.openf1_api import official_results
from src.race_data import load_race, pit_stop_out_laps, saved_rounds

RACES = [(y, r) for y in config.YEARS for r in saved_rounds(y)]
pytestmark = pytest.mark.skipif(not RACES, reason="run the extract scripts first")

LAP_KEY = ["Driver", "LapNumber"]


@pytest.fixture(scope="module")
def races():
    """All races as {(year, round): (laps, results, meta)}, as saved on disk."""
    return {race: load_race(*race, keep_non_starters=True) for race in RACES}


@pytest.fixture(params=RACES, ids=lambda race: f"{race[0]}-{race[1]}")
def race(request, races):
    return races[request.param]


# --- Same format --------------------------------------------------------------

def test_all_races_are_present():
    assert {y: len(saved_rounds(y)) for y in config.YEARS} == {2022: 22, 2023: 22, 2024: 24}


def test_columns_and_types_match_2022(race, races):
    laps, results, meta = race
    laps_2022, results_2022, meta_2022 = races[(2022, 1)]
    assert list(laps.columns) == LAP_COLUMNS
    assert list(results.columns) == RESULT_COLUMNS
    assert list(meta) == list(meta_2022)
    pd.testing.assert_series_equal(laps.dtypes, laps_2022.dtypes)
    pd.testing.assert_series_equal(results.dtypes, results_2022.dtypes)


def test_source_is_recorded(races):
    for (year, _), (_, _, meta) in races.items():
        assert meta["source"] == ("fastf1" if year in config.FASTF1_YEARS else "openf1")


# --- Same meaning -------------------------------------------------------------

def test_one_row_per_driver_and_lap(race):
    laps = race[0]
    assert not laps.duplicated(LAP_KEY).any()


def test_laps_have_an_end_after_their_start(race):
    """The stage cutoff compares Time, so it must never be missing."""
    laps = race[0]
    assert laps["Time"].notna().all() and laps["LapStartTime"].notna().all()
    assert (laps["Time"] > laps["LapStartTime"]).all()


def test_laps_of_a_driver_are_in_time_order(race):
    laps = race[0].sort_values(LAP_KEY)
    steps = laps.groupby("Driver")["Time"].diff().dropna()
    assert (steps > 0).all()


def test_lap_times_are_in_seconds(race):
    median = race[0]["LapTime"].median()
    assert 60 < median < 150


def test_tyre_life_counts_up_by_one_within_a_stint(race):
    laps = race[0].sort_values(LAP_KEY)
    stint = laps.groupby(["Driver", "Stint"])
    consecutive = stint["LapNumber"].diff() == 1
    steps = stint["TyreLife"].diff()[consecutive].dropna()
    assert (steps == 1).all()
    assert laps["TyreLife"].min() >= 1  # the current lap is included


def test_new_stints_start_on_the_pit_out_lap(races):
    """At most 1% of stint changes per season may be on another lap."""
    for year in config.YEARS:
        changes = off = 0
        for (y, _), (laps, _, _) in races.items():
            if y == year:
                laps = laps.sort_values(LAP_KEY)
                new = laps.groupby("Driver")["Stint"].diff() > 0
                changes += new.sum()
                off += (new & laps["PitOutTime"].isna()).sum()
        assert off / changes < 0.01


def test_codes_are_known(race):
    laps = race[0]
    assert set(laps["Compound"].dropna()) <= {
        "SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}
    assert set("".join(laps["TrackStatus"])) <= set("124567")


def test_finishing_positions_are_complete(race):
    """Targets: 1, 2, 3, ... without gaps; only non-starters have none."""
    results = race[1]
    ranked = results["Position"].dropna().sort_values().tolist()
    assert ranked == list(range(1, len(ranked) + 1))
    assert (results.loc[results["Position"].isna(), "ClassifiedPosition"] == "W").all()


def test_lap_count_fits_the_race_distance(race):
    laps, _, meta = race
    assert meta["winner_laps"] <= meta["scheduled_laps"]
    assert laps["LapNumber"].max() <= meta["scheduled_laps"]


def test_openf1_winners_completed_the_scheduled_distance(races):
    """Guards the race distances typed into config.py by hand."""
    wrong = [meta for (year, _), (_, _, meta) in races.items()
             if year in config.OPENF1_YEARS
             and meta["winner_laps"] != meta["scheduled_laps"]]
    assert wrong == []


def test_track_status_mapping_agrees_with_fastf1():
    """Both sources must flag the same laps (see src/check_track_status.py)."""
    check = pd.read_csv(config.RESULTS_DIR / "track_status_check.csv")
    differ = check["only_fastf1"].sum() + check["only_mapping"].sum()
    assert len(check) == 22 and differ / check["laps"].sum() < 0.002


@pytest.mark.parametrize("year, rnd", RACES)
def test_grid_and_finishing_order_are_official(year, rnd):
    _, results, _ = load_race(year, rnd)
    merged = results.merge(official_results(year, rnd), on="Abbreviation", how="left")
    assert (merged["GridPosition"] == merged["official_grid"]).all()
    assert (merged["Position"] == merged["official_position"].rank()).all()


@pytest.mark.parametrize("year, rnd, lap", [
    (2022, 10, 1), (2022, 18, 2), (2023, 13, 64), (2023, 20, 2), (2024, 4, 1),
    (2024, 8, 1)])
def test_red_flag_tyre_changes_are_not_pit_stops(year, rnd, lap):
    """In these races the red flag came on this lap, for every car still racing."""
    laps, _, _ = load_race(year, rnd)
    out = laps["PitOutTime"].notna() & (laps["LapNumber"] == lap + 1)
    assert out.sum() > 10
    assert not pit_stop_out_laps(laps)[out].any()


@pytest.mark.parametrize("year, rnd, lap", [(2023, 9, 3), (2023, 20, 2), (2024, 23, 38)])
def test_following_the_safety_car_through_the_pits_is_not_a_stop(year, rnd, lap):
    laps, _, _ = load_race(year, rnd)
    out = laps["PitOutTime"].notna() & (laps["LapNumber"] == lap)
    assert out.sum() > 10
    assert pit_stop_out_laps(laps)[out].sum() <= 3  # a few cars did change tyres


# --- Non-starters -------------------------------------------------------------

def test_non_starters_are_dropped():
    _, results, _ = load_race(2022, 2)
    assert "MSC" not in set(results["Abbreviation"])


@pytest.mark.parametrize("year, rnd", RACES)
def test_every_sample_has_laps_and_a_target(year, rnd):
    laps, results, _ = load_race(year, rnd)
    assert set(laps["Driver"]) == set(results["Abbreviation"])
    assert results["Position"].notna().all()
