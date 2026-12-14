"""Download every 2023-2024 Grand Prix from OpenF1 and save it to data/raw/.

Run both seasons:  python -m src.extract_openf1
Run one race:      python -m src.extract_openf1 --year 2023 --round 1

Writes the same three files per race as src/extract.py (FastF1, 2022), with the
same columns, units and meaning. Raw API responses are cached, so a rerun only
rebuilds the files and needs no internet.
"""

import argparse
import json
import re

import numpy as np
import pandas as pd

from src import config
from src.extract import (
    LAP_COLUMNS, RESULT_COLUMNS, log_row, print_summary, race_paths, save_log,
)
from src.openf1_api import fetch, official_results

# FastF1's rule when a car stops on track: assume its last lap took 150 seconds.
ASSUMED_LAST_LAP_SECONDS = 150

# Cars can cross the line in the pit lane shortly before the official restart.
RESTART_MARGIN_SECONDS = 60


# --- Reading the API -----------------------------------------------------------

def list_races(year):
    """Return the season's Grands Prix in date order, so index + 1 = round."""
    # session_name "Race" excludes sprints. Cancelled races (Imola 2023) are
    # still listed by OpenF1 and would shift every later round by one.
    races = [s for s in fetch("sessions", year=year, session_name="Race")
             if not s["is_cancelled"]]
    return sorted(races, key=lambda s: s["date_start"])


def load_table(endpoint, columns, **params):
    """Fetch an endpoint as a DataFrame that has its columns even if empty."""
    return pd.DataFrame(fetch(endpoint, **params), columns=columns)


def race_events(race_control, to_seconds):
    """Return the times of session starts, red flags and the finish."""
    status = race_control[race_control["category"] == "SessionStatus"]
    times = to_seconds(status["date"])
    started = times[status["message"] == "SESSION STARTED"].tolist()
    aborted = times[status["message"] == "SESSION ABORTED"].tolist()
    # Pair each red flag with the first restart after it.
    stoppages = [(a, min(s for s in started if s > a))
                 for a in aborted if any(s > a for s in started)]
    return started, aborted, stoppages


# --- Laps ----------------------------------------------------------------------

def add_lap_times(raw, events):
    """Add LapStartTime, Time (lap end) and LapTime, as FastF1 defines them."""
    started, aborted, stoppages = events
    laps = raw.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
    driver = laps["driver_number"]
    laps["LapTime"] = laps["lap_duration"]

    # Lap end = start + duration. Without a duration, use the next lap's start:
    # FastF1 always knows when a lap ended, even if it has no LapTime.
    first = laps["lap_number"] == 1
    end = laps["start"] + laps["lap_duration"]
    end[first] = np.nan  # lap 1's start can be wrong, see below
    laps["Time"] = end.fillna(laps["start"].groupby(driver).shift(-1))

    # Lap 1 starts at the race start for everyone. OpenF1's own value can be
    # missing, or overwritten by a later restart (Suzuka and Monaco 2024).
    race_start = started[0] if started else laps.loc[first, "start"].min()
    laps["LapStartTime"] = laps["start"].mask(first, race_start)
    laps["Time"] = laps["Time"].fillna(laps["LapStartTime"] + laps["lap_duration"])

    # Red flags: OpenF1 counts the stoppage as lap time. Like FastF1, remove the
    # LapTime of a lap that contains a restart. If the lap began in the pit lane
    # during the stoppage, it really starts at the restart.
    for abort, restart in stoppages:
        before = laps["LapStartTime"] < restart
        stopped = before & (laps["Time"] > restart - RESTART_MARGIN_SECONDS)
        laps.loc[stopped, "LapTime"] = np.nan
        from_pits = before & (laps["Time"] > restart) & (laps["LapStartTime"] > abort)
        laps.loc[from_pits, "LapStartTime"] = restart

    # A lap that never finished: the car retired on track. Like FastF1, assume
    # it ended at the red flag if one came next, otherwise after 150 seconds.
    laps["assumed_end"] = laps["Time"].isna()
    for i in laps.index[laps["assumed_end"]]:
        start = laps.at[i, "LapStartTime"]
        next_abort = min((a for a in aborted if a > start), default=np.inf)
        next_start = min((s for s in started if s > start), default=np.inf)
        laps.at[i, "Time"] = (next_abort if next_abort < next_start and next_abort < np.inf
                              else start + ASSUMED_LAST_LAP_SECONDS)
    return laps


def add_pits(laps, pit):
    """Add PitInTime and PitOutTime (only whether they are null matters later)."""
    # No pit-out on lap 1: FastF1 removes the drive from the garage to the grid.
    is_out = laps["is_pit_out_lap"].eq(True) & (laps["lap_number"] > 1)
    if len(pit):
        keys = set(zip(pit["driver_number"], pit["lap_number"]))
        is_in = pd.Series(
            [k in keys for k in zip(laps["driver_number"], laps["lap_number"])],
            index=laps.index)
    else:
        # OpenF1 has no pit data for some early 2023 races. A car that leaves
        # the pits on lap n + 1 entered them on lap n.
        is_in = is_out.groupby(laps["driver_number"]).shift(-1, fill_value=False)
    laps["PitInTime"] = laps["Time"].where(is_in)
    laps["PitOutTime"] = laps["LapStartTime"].where(is_out)
    return laps


def align_stints(stints, laps):
    """Make every new stint start on the pit-out lap, as in FastF1.

    In six races OpenF1 starts all new stints one lap early, on the in-lap. Use
    whichever shift (0 or 1 lap) makes most stint starts match a pit-out lap.
    """
    out = laps[laps["PitOutTime"].notna()]
    out_laps = set(zip(out["driver_number"], out["lap_number"]))
    new = stints["stint_number"] > 1

    def matches(shift):
        starts = zip(stints.loc[new, "driver_number"],
                     stints.loc[new, "lap_start"] + shift)
        return sum(start in out_laps for start in starts)

    stints = stints.copy()
    if matches(1) > matches(0):
        stints.loc[new, "lap_start"] += 1
    return stints


def add_tyres(laps, stints):
    """Add Stint, Compound, TyreLife and FreshTyre from the stint of each lap."""
    stints = align_stints(stints, laps)
    # For every lap take the driver's latest stint with lap_start <= lap_number.
    stints = stints.sort_values(["lap_start", "stint_number"])
    laps = pd.merge_asof(
        laps.sort_values("lap_number"), stints, left_on="lap_number",
        right_on="lap_start", by="driver_number",
    )
    laps["Stint"] = laps["stint_number"].astype("float64")
    known = laps["compound"].isin(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"])
    laps["Compound"] = laps["compound"].where(known)
    # FastF1's TyreLife counts the laps on this set INCLUDING the current one:
    #     TyreLife = tyre_age_at_start + (lap_number - lap_start) + 1
    # so a new set has TyreLife 1 on its first lap, and a set with 3 laps on it
    # starts at 4.
    laps["TyreLife"] = (laps["tyre_age_at_start"]
                        + laps["lap_number"] - laps["lap_start"] + 1)
    laps["FreshTyre"] = laps["tyre_age_at_start"] == 0
    return laps


def add_positions(laps, position):
    """Add Position: the latest position record at or before the lap end."""
    position = position.sort_values("time")[["time", "driver_number", "position"]]
    laps = pd.merge_asof(
        laps.sort_values("Time"), position, left_on="Time", right_on="time",
        by="driver_number",
    )
    # FastF1 gives no Position to a lap that was never completed.
    laps["Position"] = laps["position"].astype("float64").mask(laps["assumed_end"])
    return laps


def track_status_changes(race_control, restarts, to_seconds):
    """Return [(time, code), ...], starting from '1' (track clear)."""
    codes = {
        "SAFETY CAR DEPLOYED": "4",
        "RED FLAG": "5",
        "VIRTUAL SAFETY CAR DEPLOYED": "6",
        "VIRTUAL SAFETY CAR ENDING": "7",
        "TRACK CLEAR": "1",
    }
    rows = race_control[race_control["message"].isin(codes)]
    changes = list(zip(to_seconds(rows["date"]), rows["message"].map(codes)))
    changes += [(t, "1") for t in restarts]
    return [(-np.inf, "1"), *sorted(changes)]


def add_track_status(laps, changes):
    """Join the codes active at any point of each lap in order, e.g. '14'."""
    ends = [t for t, _ in changes[1:]] + [np.inf]
    status = pd.Series("", index=laps.index)
    for (start, code), end in zip(changes, ends):
        overlaps = (laps["LapStartTime"] < end) & (laps["Time"] >= start)
        new = overlaps & ~status.str.contains(code)
        status[new] += code
    laps["TrackStatus"] = status
    return laps


def add_deleted(laps, race_control):
    """Flag lap times deleted by race control, using FastF1's message pattern."""
    deleted, reinstated = set(), set()
    for message in race_control["message"].dropna():
        match = re.match(r"CAR (\d{1,2}) .* TIME (\d):(\d\d\.\d\d\d) (.*)", message)
        if match:
            lap_time = round(int(match[2]) * 60 + float(match[3]), 3)
            key = (int(match[1]), lap_time)
            if "REINSTATED" in match[4]:
                reinstated.add(key)
            elif match[4].startswith("DELETED"):
                deleted.add(key)
    keys = zip(laps["driver_number"], laps["LapTime"].round(3))
    laps["Deleted"] = [k in deleted - reinstated for k in keys]
    return laps


def add_is_accurate(laps):
    """Apply FastF1's IsAccurate rule: a normal, complete, undisturbed lap."""
    laps = laps.sort_values(["driver_number", "lap_number"])
    sectors = laps[["Sector1Time", "Sector2Time", "Sector3Time"]]
    previous_status = laps.groupby("driver_number")["TrackStatus"].shift()
    laps["IsAccurate"] = (
        laps["PitInTime"].isna() & laps["PitOutTime"].isna()
        & (laps["TrackStatus"] == "1") & (previous_status != "4")
        # skipna=False: a missing sector makes the sum, and so the check, fail.
        & ((sectors.sum(axis=1, skipna=False) - laps["LapTime"]).abs() <= 0.0035)
    )
    return laps


def build_laps(session_key, drivers, non_starters):
    """Build the laps table of one race with exactly FastF1's columns."""
    raw = pd.DataFrame(fetch("laps", session_key=session_key))
    raw = raw[~raw["driver_number"].isin(non_starters)]
    position = pd.DataFrame(fetch("position", session_key=session_key))
    race_control = pd.DataFrame(fetch("race_control", session_key=session_key))
    stints = pd.DataFrame(fetch("stints", session_key=session_key))
    pit = load_table("pit", ["driver_number", "lap_number"], session_key=session_key)

    # FastF1 times are seconds since its data feed started, about an hour before
    # the race. OpenF1's position feed starts then too, so use it as time zero.
    zero = pd.to_datetime(position["date"], format="ISO8601", utc=True).min()

    def to_seconds(dates):
        times = pd.to_datetime(dates, format="ISO8601", utc=True)
        return (times - zero).dt.total_seconds()

    raw["start"] = to_seconds(raw["date_start"])
    position["time"] = to_seconds(position["date"])
    events = race_events(race_control, to_seconds)

    laps = add_lap_times(raw, events)

    # Some races have an extra "lap" for the drive back after the finish. Real
    # laps start before the winner finishes and are not beyond the last lap.
    complete = laps[~laps["assumed_end"]]
    last_lap = complete["lap_number"].max()
    finish = complete.loc[complete["lap_number"] == last_lap, "Time"].min()
    laps = laps[(laps["LapStartTime"] < finish)
                & (laps["lap_number"] <= last_lap)].copy()

    laps = add_pits(laps, pit)
    # A car that retired in the pits has no lap after its in-lap in FastF1.
    after_in_lap = laps.groupby("driver_number")["PitInTime"].shift().notna()
    laps = laps[~(laps["assumed_end"] & after_in_lap & laps["PitOutTime"].isna())]

    laps = laps.rename(columns={f"duration_sector_{i}": f"Sector{i}Time"
                                for i in (1, 2, 3)})
    laps.loc[laps["lap_number"] == 1, "Sector1Time"] = np.nan  # as in FastF1

    laps = add_tyres(laps, stints)
    laps = add_positions(laps, position)
    laps = add_track_status(
        laps, track_status_changes(race_control, [r for _, r in events[2]], to_seconds))
    laps = add_deleted(laps, race_control)
    laps = add_is_accurate(laps)

    laps["Driver"] = laps["driver_number"].map(drivers["name_acronym"])
    laps["Team"] = laps["driver_number"].map(drivers["team_name"])
    laps["DriverNumber"] = laps["driver_number"].astype(str)
    laps["LapNumber"] = laps["lap_number"].astype("float64")
    # Same row order as FastF1: by driver number as text, then lap.
    laps = laps.sort_values(["DriverNumber", "LapNumber"])
    number_columns = ["LapTime", "Time", "LapStartTime", "PitInTime", "PitOutTime",
                      "Sector1Time", "Sector2Time", "Sector3Time", "TyreLife"]
    laps[number_columns] = laps[number_columns].astype("float64").round(3)
    laps["Compound"] = laps["Compound"].astype("str")
    return laps[LAP_COLUMNS].reset_index(drop=True)


# --- Results (TARGET labels) -----------------------------------------------------

def build_results(session_key, official, drivers):
    """Build the results table of one race with exactly FastF1's columns."""
    res = pd.DataFrame(fetch("session_result", session_key=session_key))
    res["Laps"] = res["number_of_laps"].fillna(0).astype("float64")

    # OpenF1 leaves position empty for unclassified drivers. FastF1 ranks them:
    # classified, then retired by laps completed, then disqualified.
    # Austin 2023 marks its disqualified drivers with no flag at all.
    classified = res["position"].notna()
    res["code"] = np.select(
        [classified, res["dns"], res["dnf"]], ["", "W", "R"], default="D")
    group = res["code"].map({"": 0, "R": 1, "D": 2, "W": 3})
    res = (res.assign(group=group)
           .sort_values(["group", "position", "Laps"], ascending=[True, True, False])
           .reset_index(drop=True))
    rank = pd.Series(np.arange(1, len(res) + 1), index=res.index, dtype="float64")
    res["Position"] = rank.mask(res["code"] == "W")  # non-starters have none
    res["ClassifiedPosition"] = np.where(
        res["code"] == "", rank.astype(int).astype(str), res["code"])

    behind = (res["Laps"].iloc[0] - res["Laps"]).astype(int)
    lapped = "+" + behind.astype(str) + np.where(behind == 1, " Lap", " Laps")
    res["Status"] = np.select(
        [res["code"] == "R", res["code"] == "D", res["code"] == "W", behind == 0],
        ["Retired", "Disqualified", "Withdrew", "Finished"], default=lapped)

    # The grid comes from Jolpica, as in FastF1. OpenF1's own grid does not mark
    # all pit lane starts (0).
    res["Abbreviation"] = res["driver_number"].map(drivers["name_acronym"])
    grid = official.set_index("Abbreviation")["official_grid"]
    res["GridPosition"] = res["Abbreviation"].map(grid)
    if res["GridPosition"].isna().any():
        raise ValueError("a driver is missing from the official grid")

    res["TeamName"] = res["driver_number"].map(drivers["team_name"])
    non_starters = set(res.loc[res["code"] == "W", "driver_number"])
    return res[RESULT_COLUMNS], non_starters


# --- One race, then all races ------------------------------------------------------

def extract_race(year, rnd, session, event_name):
    """Build and save the three files of one race."""
    key = session["session_key"]
    drivers = pd.DataFrame(fetch("drivers", session_key=key)).set_index("driver_number")
    results, non_starters = build_results(key, official_results(year, rnd), drivers)
    laps = build_laps(key, drivers, non_starters)

    scheduled = config.REDUCED_DISTANCE.get(
        (year, event_name), config.SCHEDULED_LAPS[event_name])
    winner_laps = int(results["Laps"].iloc[0])
    if winner_laps != scheduled:
        raise ValueError(f"winner did {winner_laps} laps, expected {scheduled}")
    meta = {
        "year": year,
        "round": rnd,
        "event": event_name,
        "source": "openf1",
        "total_laps": scheduled,  # OpenF1 has no total_laps of its own
        "winner_laps": winner_laps,
        "scheduled_laps": scheduled,
    }
    laps_path, results_path, meta_path = race_paths(year, rnd)
    laps.to_parquet(laps_path, index=False)
    results.to_parquet(results_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, choices=config.OPENF1_YEARS)
    parser.add_argument("--round", type=int)
    args = parser.parse_args()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    log = None
    for year in [args.year] if args.year else config.OPENF1_YEARS:
        names = {m["meeting_key"]: m["meeting_name"]
                 for m in fetch("meetings", year=year)}
        for rnd, session in enumerate(list_races(year), start=1):
            if args.round and rnd != args.round:
                continue
            meeting = session["meeting_key"]
            print(f"{year} round {rnd} {names[meeting]}", flush=True)
            error = None
            try:
                extract_race(year, rnd, session, names[meeting])
            except Exception as exc:  # one bad race must not stop the run
                error = f"{type(exc).__name__}: {exc}"
                print(f"  failed: {error}")
            log = save_log(log_row(year, rnd, names[meeting], error))

    if log is None:
        parser.error("no race matches the given --year / --round")
    print_summary(log)


if __name__ == "__main__":
    main()
