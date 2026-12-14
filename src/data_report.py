"""Compare the FastF1 (2022) and OpenF1 (2023, 2024) data.

Run:  python -m src.data_report
Writes results/source_consistency.md. Every number in it is computed here.
"""

import pandas as pd

from src import config
from src.openf1_api import official_results
from src.race_data import (
    is_non_starter, load_race, pit_stop_out_laps, saved_rounds,
)

REPORT_PATH = config.RESULTS_DIR / "source_consistency.md"
FLAG_MISSING_POINTS = 1.0  # flag columns whose missing share differs by more


def load_seasons():
    """Return all laps, all results and one summary row per race."""
    laps_list, results_list, races = [], [], []
    for year in config.YEARS:
        for rnd in saved_rounds(year):
            laps, results, meta = load_race(year, rnd, keep_non_starters=True)
            results["NonStarter"] = is_non_starter(results, laps)
            laps_list.append(laps.assign(
                year=year, round=rnd, pit_stop=pit_stop_out_laps(laps)))
            results_list.append(results.assign(year=year, round=rnd, event=meta["event"]))
            races.append({**meta, "lap_rows": len(laps), "drivers": laps["Driver"].nunique()})
    return (pd.concat(laps_list, ignore_index=True),
            pd.concat(results_list, ignore_index=True), pd.DataFrame(races))


def table(df, decimals=2):
    """Format a DataFrame (with its index) as a markdown table."""
    def text(value):
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.{decimals}f}"
        return str(value)
    df = df.reset_index()
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    lines += ["| " + " | ".join(text(v) for v in row) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)


def missing_table(laps):
    """% missing per column and season, flagging 2022 vs 2023 differences."""
    columns = [c for c in laps.columns if c not in ("year", "round", "pit_stop")]
    out = laps.groupby("year")[columns].agg(lambda s: 100 * s.isna().mean()).T
    out = out[out.max(axis=1) > 0]
    out["2022 vs 2023"] = [
        "differs" if abs(a - b) > FLAG_MISSING_POINTS else ""
        for a, b in zip(out[2022], out[2023])]
    return out.rename_axis("column")


def describe_by_year(values, years):
    """Quantiles of a column for each season."""
    stats = values.groupby(years).describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    return stats.drop(columns="std").assign(count=stats["count"].astype(int))


def pit_stops_per_driver(laps):
    """Number of real pit stops, for every driver in every race."""
    return laps.groupby(["year", "round", "Driver"])["pit_stop"].sum()


def crossing_agreement(laps):
    """% of laps where Position equals the order of crossing the line."""
    done = laps[laps["Position"].notna()]
    rank = done.groupby(["year", "round", "LapNumber"])["Time"].rank(method="first")
    return 100 * (rank == done["Position"]).groupby(done["year"]).mean()


def check_results(results):
    """Add the official Jolpica position and grid of every driver who started."""
    started = results[~results["NonStarter"]]
    checked = pd.concat([
        race.merge(official_results(year, rnd), on="Abbreviation", how="left")
        for (year, rnd), race in started.groupby(["year", "round"])], ignore_index=True)
    # Jolpica also ranks non-starters, so compare the order of the starters.
    checked["official_rank"] = (
        checked.groupby(["year", "round"])["official_position"].rank())
    return checked


def build_report():
    laps, results, races = load_seasons()
    year = laps["year"]

    # Circuits differ in length, so also compare lap times relative to the
    # median lap of the same race.
    race_median = laps.groupby(["year", "round"])["LapTime"].transform("median")
    stops = pit_stops_per_driver(laps)
    stop_share = (stops.clip(upper=5).groupby("year").value_counts(normalize=True)
                  .mul(100).unstack("year").fillna(0).sort_index().rename_axis("pit stops"))
    stop_share.index = [str(i) if i < 5 else "5 or more" for i in stop_share.index]
    stop_share = stop_share.rename_axis("pit stops")

    share = {code: 100 * laps["TrackStatus"].str.contains(code).groupby(year).mean()
             for code in "24567"}
    status = pd.DataFrame(share).T.rename(index={
        "2": "2 yellow flag", "4": "4 safety car", "5": "5 red flag",
        "6": "6 VSC deployed", "7": "7 VSC ending"}).rename_axis("code")

    agree = crossing_agreement(laps)
    longest = laps.loc[laps["LapTime"].idxmax()]
    longest = longest.to_dict() | {"event": races.loc[
        (races["year"] == longest["year"]) & (races["round"] == longest["round"]),
        "event"].item()}
    other = pd.DataFrame({
        "IsAccurate": 100 * laps.groupby("year")["IsAccurate"].mean(),
        "Deleted": 100 * laps.groupby("year")["Deleted"].mean(),
        "FreshTyre": 100 * laps.groupby("year")["FreshTyre"].mean(),
        "Position = crossing order": agree,
    }).T.rename_axis("% of laps")

    checked = check_results(results)
    wrong = int((checked["Position"] != checked["official_rank"]).sum())
    grid_wrong = int((checked["GridPosition"] != checked["official_grid"]).sum())
    is_last = laps["LapNumber"] == laps.groupby(
        ["year", "round", "Driver"])["LapNumber"].transform("max")
    garage = (laps["PitInTime"].notna() & is_last).groupby(year).sum()
    red_changes = (laps["PitOutTime"].notna() & (laps["LapNumber"] > 1)
                   & ~laps["pit_stop"]).groupby(year).sum()

    non_starters = results.loc[results["NonStarter"], [
        "year", "round", "event", "Abbreviation", "ClassifiedPosition", "Status"]]
    mismatch = races[races["total_laps"] != races["winner_laps"]]
    lap1_out = laps[laps["LapNumber"] == 1].groupby("year")["PitOutTime"].count()
    totals = races.groupby("year").agg(
        source=("source", "first"), races=("round", "size"), lap_rows=("lap_rows", "sum"),
        rows_per_race=("lap_rows", "mean")).round(1)
    totals["result_rows"] = results.groupby("year").size()

    return f"""# Data consistency: FastF1 (2022) vs OpenF1 (2023, 2024)

Generated by `python -m src.data_report`. The main comparison is 2022 against
2023; 2024 is shown only as a data check and not used for any decision.

## Summary

{table(totals, 1)}

- All files have the same columns, order, data types and units. The tests in
  `tests/test_source_consistency.py` check this.
- Official results are those of Jolpica, which FastF1 also uses. `GridPosition`
  comes from Jolpica in all seasons: {grid_wrong} of {len(checked)} values differ.
- The finishing order (the target) comes from Jolpica in 2022 and from OpenF1 in
  2023 and 2024. Checked against Jolpica: {wrong} of {len(checked)} positions differ.

## Differences in definition

These come from the source, not from the racing. A model could use them to tell
the seasons apart, so they must not be used as features.

| Field | 2022 (FastF1) | 2023 and 2024 (OpenF1) | What to do |
|---|---|---|---|
| `TrackStatus` | Includes code 2 (yellow flag), on {share["2"][2022]:.1f}% of laps | Built from race control messages, never has code 2 | Use only codes 4-7 |
| `Position` | Order of crossing the line on that lap ({agree[2022]:.1f}% by construction) | Latest position record at the lap end; equals the crossing order on {agree[2023]:.1f}% (2023) and {agree[2024]:.1f}% (2024) of laps | Safe to use |
| `Time`, `LapStartTime` | Zero is the start of FastF1's data feed | Zero is the first position record | Compare times only within a race |
| `PitInTime`, `PitOutTime` | Measured at the pit entry and exit | Set to the end or start of the lap. A car that retires in the garage has no `PitInTime` ({garage[2022]} such laps in 2022, {garage[2023]} in 2023, {garage[2024]} in 2024) | Use only whether they are missing |
| `PitOutTime` on lap 1 | Set on {lap1_out[2022]} laps | Always missing | Ignore on lap 1 |
| `Compound` | Missing on {100 * laps[year == 2022]["Compound"].isna().mean():.1f}% of laps | Almost never missing | Give missing its own category |
| `Status` (results) | Detailed reason, e.g. "Gearbox" | Only "Retired" | Not an input in any case |
| `scheduled_laps` | `total_laps` from the F1 feed, which includes late changes (Monaco 77) | Published distance, or the official reduced distance after an aborted start (Italy 2023, São Paulo 2024) | Same meaning: the distance known when the race began |

## Corrections made to the OpenF1 data

- Cancelled races (Imola 2023) are removed before numbering the rounds.
- Laps interrupted by a red flag have no `LapTime`, as in FastF1. OpenF1 counts
  the stoppage as lap time.
- Lap 1 starts at the official race start. OpenF1 overwrites it after a restart.
- In six races the new tyre stints are moved one lap later, to the pit-out lap.
- Where OpenF1 has no pit data (early 2023), the in-lap is the lap before the
  pit-out lap.
- Extra laps recorded after the finish are removed.
- `Sector1Time` is empty on lap 1, and a car that stops on track gets an assumed
  lap end, both as in FastF1.

## Missing values (% of laps)

Columns not listed are never missing. "differs" means a gap between 2022 and
2023 of more than {FLAG_MISSING_POINTS:.0f} percentage point.

{table(missing_table(laps))}

## Lap time (seconds)

{table(describe_by_year(laps["LapTime"], year))}

The longest lap is {longest["Driver"]}, {longest["event"]} {longest["year"]}, lap {int(longest["LapNumber"])}, which lasted
{longest["LapTime"]:.0f} seconds. Clip lap times before scaling them.

Divided by the median lap of the same race, which removes circuit length:

{table(describe_by_year(laps["LapTime"] / race_median, year), 3)}

## Tyre life (laps, including the current one)

{table(describe_by_year(laps["TyreLife"], year), 1)}

## Pit stops per driver and race

Counted on the lap after the stop. Tyre changes during a red flag and drives
through the pit lane on the same tyres are not stops;
{red_changes[2022]} (2022), {red_changes[2023]} (2023) and {red_changes[2024]} (2024) were left out.

{table(describe_by_year(stops, stops.index.get_level_values("year")), 2)}

Share of drivers (%) by number of stops:

{table(stop_share, 1)}

## Track status (% of laps touched by each code)

{table(status, 2)}

## Other flags

{table(other, 1)}

## Non-starters, dropped from all samples

Classified "W", or no laps at all. `src/race_data.py` removes them.

{table(non_starters.set_index("year"))}

## Races where total_laps and winner_laps differ

{table(mismatch.set_index("year")[["round", "event", "total_laps", "winner_laps", "scheduled_laps"]])}

## Rows per race

{table(races.set_index("year")[["round", "event", "source", "lap_rows", "drivers"]])}
"""


if __name__ == "__main__":
    config.RESULTS_DIR.mkdir(exist_ok=True)
    REPORT_PATH.write_text(build_report())
    print(REPORT_PATH.read_text())
