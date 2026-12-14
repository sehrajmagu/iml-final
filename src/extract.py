"""Download every 2022 Grand Prix with FastF1 and save it to data/raw/.

2023 and 2024 come from src/extract_openf1.py, which writes the same files.

Run the season:   python -m src.extract
Run one race:      python -m src.extract --year 2022 --round 1

Each race produces three files:
    <year>_<round>_laps.parquet     one row per driver per lap
    <year>_<round>_results.parquet  one row per driver (TARGET labels live here)
    <year>_<round>_meta.json        event name, lap counts and data source
"""

import argparse
import json
import time

import fastf1
import pandas as pd
from fastf1.exceptions import RateLimitExceededError

from src import config

LAP_COLUMNS = [
    "Time", "Driver", "DriverNumber", "LapTime", "LapNumber", "Stint",
    "PitOutTime", "PitInTime", "Sector1Time", "Sector2Time", "Sector3Time",
    "Compound", "TyreLife", "FreshTyre", "Team", "LapStartTime", "TrackStatus",
    "Position", "Deleted", "IsAccurate",
]
RESULT_COLUMNS = [
    "Abbreviation", "TeamName", "Position", "ClassifiedPosition",
    "GridPosition", "Status", "Laps",
]
LOG_PATH = config.DATA_DIR / "extraction_log.csv"
MAX_RETRIES = 3       # retries after the first attempt
BACKOFF_SECONDS = 5   # wait 5s, 10s, 20s between attempts
RATE_LIMIT_WAIT = 600 # FastF1 allows 500 requests/hour: check again every 10 min


def race_paths(year, rnd):
    """Return the laps, results and meta file paths of one race."""
    stem = f"{year}_{rnd}"
    return (
        config.RAW_DIR / f"{stem}_laps.parquet",
        config.RAW_DIR / f"{stem}_results.parquet",
        config.RAW_DIR / f"{stem}_meta.json",
    )


def timedeltas_to_seconds(df):
    """Convert every timedelta column to float seconds (missing stays NaN)."""
    df = df.copy()
    for col in df.select_dtypes("timedelta").columns:
        df[col] = df[col].dt.total_seconds()
    return df


def download_race(year, rnd, event):
    """Load one Grand Prix, check that it is complete, and save its files."""
    event_name = event["EventName"]
    session = event.get_session("R")  # "R" = Grand Prix, not sprint
    session.load(laps=True, telemetry=False, weather=False, messages=True)

    # Plain DataFrames: FastF1's own classes are not needed after this point.
    laps = timedeltas_to_seconds(pd.DataFrame(session.laps)[LAP_COLUMNS])
    results = pd.DataFrame(session.results)[RESULT_COLUMNS]

    # FastF1 only warns when a source is unavailable, so check for missing data
    # here. Raising makes the race retry instead of being saved incomplete.
    if laps.empty:
        raise ValueError("no laps returned")
    # Drivers who withdrew before the start ("W") rightly have no Position.
    no_position = results["Position"].isna() & (results["ClassifiedPosition"] != "W")
    if no_position.any() or (results["ClassifiedPosition"] == "").any():
        raise ValueError("official results are incomplete")
    if session.total_laps is None:
        raise ValueError("total_laps is missing")

    winner = results[results["Position"] == 1].iloc[0]
    total_laps = int(session.total_laps)
    meta = {
        "year": year,
        "round": rnd,
        "event": event_name,
        "source": "fastf1",
        "total_laps": total_laps,
        "winner_laps": int(winner["Laps"]),
        # Use the manual correction if there is one, otherwise total_laps.
        "scheduled_laps": config.SCHEDULED_LAPS_OVERRIDE.get(
            (year, event_name), total_laps
        ),
    }

    laps_path, results_path, meta_path = race_paths(year, rnd)
    laps.to_parquet(laps_path, index=False)
    results.to_parquet(results_path, index=False)
    # Written last: if the meta file exists, the other two are complete.
    meta_path.write_text(json.dumps(meta, indent=2))


def download_with_retries(year, rnd, event):
    """Try a race up to 1 + MAX_RETRIES times. Return None, or the last error."""
    attempt = 0
    while attempt <= MAX_RETRIES:
        try:
            download_race(year, rnd, event)
            return None
        except RateLimitExceededError:
            # Not a fault of this race: wait, without using up an attempt.
            print("  hourly request limit reached, waiting 10 minutes", flush=True)
            time.sleep(RATE_LIMIT_WAIT)
        except Exception as error:  # any failure: one race must not stop the run
            message = f"{type(error).__name__}: {error}"
            print(f"  attempt {attempt + 1} failed: {message}")
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_SECONDS * 2**attempt)
            attempt += 1
    return message


def log_row(year, rnd, event_name, error):
    """Build one log row, reading the counts back from the saved files."""
    row = {"year": year, "round": rnd, "event": event_name}
    if error is not None:
        return {**row, "status": f"failed: {error}"}

    laps_path, results_path, meta_path = race_paths(year, rnd)
    laps = pd.read_parquet(laps_path)
    results = pd.read_parquet(results_path)
    meta = json.loads(meta_path.read_text())
    return {
        **row,
        "source": meta["source"],
        "status": "ok",
        "lap_rows": len(laps),
        "drivers": laps["Driver"].nunique(),
        "result_rows": len(results),
        "total_laps": meta["total_laps"],
        "winner_laps": meta["winner_laps"],
        "scheduled_laps": meta["scheduled_laps"],
    }


def save_log(row):
    """Add one race to the log file, replacing its earlier row if it has one."""
    log = pd.DataFrame([row])
    if LOG_PATH.exists():
        log = pd.concat([pd.read_csv(LOG_PATH), log])
        log = log.drop_duplicates(["year", "round"], keep="last")
    log = log.sort_values(["year", "round"])
    # Int64 is an integer type that allows missing values (failed races).
    counts = ["lap_rows", "drivers", "result_rows",
              "total_laps", "winner_laps", "scheduled_laps"]
    log = log.reindex(columns=["year", "round", "event", "source", "status", *counts])
    log[counts] = log[counts].astype("Int64")
    log.to_csv(LOG_PATH, index=False)
    return log


def print_summary(log):
    """Print totals per season and the races with mismatched lap counts."""
    log = log.assign(ok=log["status"] == "ok")
    print("\nTotals per season")
    print(log.groupby("year").agg(
        races=("round", "size"), ok=("ok", "sum"), lap_rows=("lap_rows", "sum"),
        result_rows=("result_rows", "sum"),
    ).to_string())

    failed = log[~log["ok"]]
    print(f"\nFailed races: {len(failed)}")
    if len(failed):
        print(failed[["year", "round", "event", "status"]].to_string(index=False))

    ok = log[log["ok"]]
    mismatch = ok[ok["total_laps"] != ok["winner_laps"]]
    print(f"\nRaces where total_laps != winner_laps: {len(mismatch)}")
    if len(mismatch):
        print(mismatch[["year", "round", "event", "total_laps", "winner_laps",
                        "scheduled_laps"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, choices=config.FASTF1_YEARS)
    parser.add_argument("--round", type=int)
    args = parser.parse_args()

    config.CACHE_DIR.mkdir(exist_ok=True)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(config.CACHE_DIR))
    fastf1.set_log_level("ERROR")  # hide per-request messages

    log = None
    for year in [args.year] if args.year else config.FASTF1_YEARS:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, event in schedule.iterrows():
            rnd, event_name = int(event["RoundNumber"]), event["EventName"]
            if args.round and rnd != args.round:
                continue
            if race_paths(year, rnd)[2].exists():
                print(f"{year} round {rnd} {event_name}: already saved, skipping")
                error = None
            else:
                print(f"{year} round {rnd} {event_name}: downloading", flush=True)
                error = download_with_retries(year, rnd, event)
            # Saved after every race, so an interrupted run keeps its log.
            log = save_log(log_row(year, rnd, event_name, error))

    if log is None:
        parser.error("no race matches the given --year / --round")
    print_summary(log)


if __name__ == "__main__":
    main()
