"""Test the OpenF1 track status mapping on the 2022 races, where FastF1 has both.

Run:  python -m src.check_track_status

FastF1's TrackStatus comes from F1's own track status feed. For OpenF1 we rebuild
it from race control messages. Here the same rebuilding is applied to the 2022
messages (from FastF1's cache) and compared with FastF1's codes lap by lap.
Writes results/track_status_check.csv.
"""

import fastf1
import pandas as pd

from src import config
from src.extract_openf1 import add_track_status, track_status_changes
from src.race_data import load_race

OUTPUT_PATH = config.RESULTS_DIR / "track_status_check.csv"
ACTIVE = "[4567]"  # safety car, red flag, VSC deployed, VSC ending
MESSAGES = {"4": "SAFETY CAR DEPLOYED", "5": "RED FLAG",
            "6": "VIRTUAL SAFETY CAR DEPLOYED"}


def clock_offset(messages, feed):
    """Return the date that is second 0 of FastF1's session time.

    Messages carry a date, the status feed carries seconds. Match every message
    to every feed entry with the same code; the right offset is the one that the
    most pairs agree on (to 5 seconds).
    """
    offsets = []
    for code, text in MESSAGES.items():
        for date in messages.loc[messages["message"] == text, "date"]:
            for seconds in feed.loc[feed["Status"] == code, "Time"]:
                offsets.append(date - seconds)
    if not offsets:
        return None
    offsets = pd.Series(offsets)
    votes = [(abs(offsets - o) < pd.Timedelta(5, "s")).sum() for o in offsets]
    best = offsets[votes.index(max(votes))]
    return offsets[abs(offsets - best) < pd.Timedelta(5, "s")].median()


def compare_race(event):
    """Count the laps of one 2022 race flagged by each method."""
    rnd = int(event["RoundNumber"])
    session = event.get_session("R")
    session.load(laps=True, telemetry=False, weather=False, messages=True)
    raw = session.race_control_messages
    messages = pd.DataFrame({"message": raw["Message"], "date": pd.to_datetime(raw["Time"])})
    laps, _, _ = load_race(2022, rnd)
    fastf1_flag = laps["TrackStatus"].str.contains(ACTIVE)

    zero = clock_offset(messages, session.track_status)
    if zero is None:  # no safety car, VSC or red flag message in this race
        mapped_flag = pd.Series(False, index=laps.index)
    else:
        status = session.session_status
        seconds = status["Time"].dt.total_seconds()
        starts = seconds[status["Status"] == "Started"].tolist()
        red_flags = seconds[status["Status"] == "Aborted"].tolist()
        restarts = [min(s for s in starts if s > r)
                    for r in red_flags if any(s > r for s in starts)]
        changes = track_status_changes(
            messages, restarts,
            lambda dates: (pd.to_datetime(dates) - zero).dt.total_seconds())
        mapped = add_track_status(laps.copy(), changes)
        mapped_flag = mapped["TrackStatus"].str.contains(ACTIVE)
    return {
        "round": rnd, "event": event["EventName"], "laps": len(laps),
        "flagged_fastf1": int(fastf1_flag.sum()),
        "flagged_mapping": int(mapped_flag.sum()),
        "only_fastf1": int((fastf1_flag & ~mapped_flag).sum()),
        "only_mapping": int((mapped_flag & ~fastf1_flag).sum()),
    }


def main():
    fastf1.Cache.configure(cache_dir=str(config.CACHE_DIR))
    fastf1.set_log_level("ERROR")
    schedule = fastf1.get_event_schedule(2022, include_testing=False)
    table = pd.DataFrame([compare_race(event) for _, event in schedule.iterrows()])
    config.RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(OUTPUT_PATH, index=False)
    print(table.to_string(index=False))
    print(table.drop(columns=["round", "event"]).sum().to_string())


if __name__ == "__main__":
    main()
