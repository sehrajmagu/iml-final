"""Load saved races. Every later step should read races through this file."""

import json

import pandas as pd

from src.extract import race_paths


def saved_rounds(year):
    """Return the round numbers saved for a season, in order."""
    folder = race_paths(year, 1)[2].parent
    return sorted(int(p.name.split("_")[1]) for p in folder.glob(f"{year}_*_meta.json"))


def is_non_starter(results, laps):
    """Flag drivers who never started: classified "W", or without any lap.

    A driver who crashed on lap 1 did start, and has one (unfinished) lap.
    """
    return (results["ClassifiedPosition"] == "W") | ~results["Abbreviation"].isin(
        laps["Driver"])


def keeps_tyres(laps):
    """Flag laps on the same set of tyres as the driver's lap before.

    Same compound and one lap older. Both sources sometimes start a new stint
    when a car only drives through the pit lane.
    """
    laps = laps.sort_values(["Driver", "LapNumber"])
    previous = laps.groupby("Driver")[["Compound", "TyreLife"]].shift()
    same = ((laps["Compound"] == previous["Compound"])
            & (laps["TyreLife"] == previous["TyreLife"] + 1))
    return same.sort_index()


def stint_numbers(laps):
    """Count the sets of tyres a driver has used so far, starting at 1."""
    laps = laps.sort_values(["Driver", "LapNumber"])
    new_stint = laps.groupby("Driver")["Stint"].diff() > 0
    new_set = new_stint & ~keeps_tyres(laps)
    return (1 + new_set.groupby(laps["Driver"]).cumsum()).sort_index()


def pit_stop_in_laps(laps, drive_through_laps=()):
    """Flag laps at the end of which the car entered the pits for a stop.

    Left out: laps during a red flag, and laps on which the safety car led the
    field through the pit lane.
    """
    laps = laps.sort_values(["Driver", "LapNumber"])
    red = laps["TrackStatus"].str.contains("5")
    previous_red = red.groupby(laps["Driver"]).shift(1, fill_value=False)
    waiting_lap = laps["LapTime"].isna() & previous_red  # see pit_stop_out_laps
    is_in = (laps["PitInTime"].notna() & ~red & ~waiting_lap
             & ~laps["LapNumber"].isin(drive_through_laps))
    return is_in.sort_index()


def pit_stop_out_laps(laps):
    """Flag the first lap after each real pit stop.

    Not a stop: a tyre change during a red flag (TrackStatus code 5 on the lap
    before), and a drive through the pit lane on the same tyres.
    """
    laps = laps.sort_values(["Driver", "LapNumber"])
    by_driver = laps.groupby("Driver")
    red = laps["TrackStatus"].str.contains("5")
    not_lap_1 = by_driver["LapNumber"].shift().notna()
    previous_red = red.groupby(laps["Driver"]).shift(1, fill_value=False)
    # A car can also cross the line inside the pit lane while waiting for the
    # restart. That adds a short lap without LapTime after the red-flagged one.
    waiting_lap = (by_driver["LapTime"].shift().isna()
                   & red.groupby(laps["Driver"]).shift(2, fill_value=False))
    is_stop = (laps["PitOutTime"].notna() & not_lap_1 & ~previous_red & ~waiting_lap
               & ~keeps_tyres(laps))
    return is_stop.sort_index()


def load_race(year, rnd, keep_non_starters=False):
    """Return (laps, results, meta) of one race, without non-starters."""
    laps_path, results_path, meta_path = race_paths(year, rnd)
    laps = pd.read_parquet(laps_path)
    results = pd.read_parquet(results_path)
    meta = json.loads(meta_path.read_text())
    if not keep_non_starters:
        results = results[~is_non_starter(results, laps)].reset_index(drop=True)
        laps = laps[laps["Driver"].isin(results["Abbreviation"])].reset_index(drop=True)
    return laps, results, meta
