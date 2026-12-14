"""Turn the raw race files into one model-ready table with one row per lap.

Run:  python -m src.preprocess

Writes to data/processed/:
    laps.parquet      features, target and the columns needed for the cutoff
    preprocess.json   every value fitted on 2022 (medians, scaler, vocabularies)
    data_report.md    what was done, with counts per season

Two rules hold everywhere:
  * Every feature of a lap uses only laps that had finished by the end of that
    lap, so applying a stage cutoff later cannot leak information.
  * Every fitted value comes from 2022 only.
"""

import json

import pandas as pd

from src import config
from src.race_data import (
    load_race, pit_stop_in_laps, pit_stop_out_laps, saved_rounds, stint_numbers,
)

LAPS_PATH = config.PROCESSED_DIR / "laps.parquet"
FITTED_PATH = config.PROCESSED_DIR / "preprocess.json"
REPORT_PATH = config.PROCESSED_DIR / "data_report.md"

FIT_YEARS = config.SPLITS["train"]   # 2022
SLOW_LAP_FACTOR = 2.0                # slower than 2x the driver's median
GAPS = ["gap_to_leader", "gap_ahead"]
GAP_CAP_QUANTILE = 0.995             # gaps are capped at this 2022 quantile
SECTORS = ["s1_frac", "s2_frac", "s3_frac"]
TRACK_STATUS_CHECK = config.RESULTS_DIR / "track_status_check.csv"
LAST_ON_GRID = 20                    # replaces grid 0, a pit lane start
MISSING_COMPOUND = "MISSING"


# --- Features within one race ----------------------------------------------------

def clean_lap_time(laps):
    """Return lap times without laps that say nothing about pace, and the reason.

    The driver's median is taken over his EARLIER laps only. The median of the
    whole race would use laps after the cutoff.
    """
    reason = pd.Series("", index=laps.index)
    reason[laps["LapTime"].isna()] = "no lap time in source"
    reason[laps["LapTime"].notna() & laps["TrackStatus"].str.contains("5")] = "red flag"

    lap_time = laps["LapTime"].where(reason == "")
    median_before = lap_time.groupby(laps["Driver"]).transform(
        lambda s: s.expanding().median().shift())
    reason[lap_time > SLOW_LAP_FACTOR * median_before] = "over 2x driver median"
    return laps["LapTime"].where(reason == ""), reason


def relative_lap_time(laps, lap_time):
    """Divide by the median of all laps finished so far in this race.

    This removes the length of the circuit: 1.0 is a typical lap of this race.
    """
    by_end = pd.DataFrame({"end": laps["Time"], "lap_time": lap_time}).sort_values("end")
    median_so_far = by_end["lap_time"].expanding().median()
    # Laps that end at the same moment all get the same median.
    median_so_far = median_so_far.groupby(by_end["end"]).transform("last")
    return lap_time / median_so_far.reindex(laps.index)


def sector_fractions(laps, lap_time):
    """Return each sector's share of the lap time, missing if the lap time is."""
    sectors = laps[["Sector1Time", "Sector2Time", "Sector3Time"]]
    # The sectors must add up to the lap (0.05 s tolerance), or stay below it if
    # one is unknown. Otherwise a sector time is wrong and none is used.
    too_much = sectors.sum(axis=1) - laps["LapTime"]
    all_known = sectors.notna().all(axis=1)
    wrong = (too_much > 0.05) | (all_known & (too_much < -0.05))
    fractions = sectors.div(lap_time, axis=0).mask(wrong)
    fractions.columns = SECTORS
    return fractions


def fill_tyres(laps):
    """Fill missing Compound and TyreLife from other laps of the same stint."""
    stint = [laps["Driver"], laps["Stint"]]
    compound = laps.groupby(stint)["Compound"].transform(lambda s: s.ffill().bfill())
    # TyreLife grows by one per lap, so fill the constant part (life - lap).
    offset = (laps["TyreLife"] - laps["LapNumber"]).groupby(stint).transform(
        lambda s: s.ffill().bfill())
    return compound, offset + laps["LapNumber"]


def build_race(year, rnd):
    """Return one race as a table of features, before any fitted step."""
    laps, results, meta = load_race(year, rnd)  # already without non-starters
    laps = laps.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    driver = laps["Driver"]
    result = results.set_index("Abbreviation")

    out = pd.DataFrame({
        # identifiers, and what the stage cutoff needs
        "year": year,
        "round": rnd,
        "event": meta["event"],
        "driver_code": driver,
        "lap_number": laps["LapNumber"].astype(int),
        "lap_end": laps["Time"],  # seconds, comparable only within this race
        "lap_completed": laps["Position"].notna(),
        "scheduled_laps": meta["scheduled_laps"],
        "winner_laps": meta["winner_laps"],
        config.TARGET: driver.map(result["Position"]).astype(int),
    })
    out["race_progress"] = out["lap_number"] / meta["scheduled_laps"]

    # Lap time
    out["lap_time"], out["lap_time_reason"] = clean_lap_time(laps)
    out["lap_time_missing"] = out["lap_time"].isna().astype(int)
    out["lap_time_rel"] = relative_lap_time(laps, out["lap_time"])
    out[SECTORS] = sector_fractions(laps, out["lap_time"])
    out["sector_missing"] = out[SECTORS].isna().any(axis=1).astype(int)

    # Position and gap. A lap the car did not complete (it stopped on track) has
    # neither, so it keeps the values of the lap before.
    grid = driver.map(result["GridPosition"]).replace(0, LAST_ON_GRID)
    out["grid_position"] = grid
    out["track_position"] = laps["Position"].groupby(driver).ffill().fillna(grid)
    completed_end = laps["Time"].where(out["lap_completed"])
    leader_end = completed_end.groupby(laps["LapNumber"]).transform("min")
    out["gap_to_leader"] = (completed_end - leader_end).groupby(driver).ffill()
    # The car ahead crossed the line before this one, so its time is known.
    in_order = completed_end.sort_values(kind="stable")
    gap_ahead = in_order.groupby(laps["LapNumber"]).diff().reindex(laps.index)
    gap_ahead = gap_ahead.mask(completed_end == leader_end, 0.0)  # nobody ahead
    out["gap_ahead"] = gap_ahead.groupby(driver).ffill()
    position_before = out["track_position"].groupby(driver).shift().fillna(grid)
    out["pos_change"] = position_before - out["track_position"]

    # Tyres and pit stops
    compound, tyre_life = fill_tyres(laps)
    out["tyre_filled"] = ((laps["Compound"].isna() & compound.notna())
                          | (laps["TyreLife"].isna() & tyre_life.notna()))
    out["tyre_missing"] = (compound.isna() | tyre_life.isna()).astype(int)
    out["tyre_life"] = tyre_life
    stop = pit_stop_out_laps(laps)
    drive_through = config.PIT_LANE_SAFETY_CAR_LAPS.get((year, meta["event"]), [])
    out["pit_in_lap"] = pit_stop_in_laps(laps, drive_through).astype(int)
    out["pit_out_lap"] = stop.astype(int)
    out["stint_number"] = stint_numbers(laps)
    out["pit_stops"] = stop.groupby(driver).cumsum().astype(int)

    # 1 if a safety car (4), red flag (5) or VSC (6, 7) was active at any moment
    # of the lap. Yellow flags (2) are ignored: only the 2022 source has them.
    out["sc_flag"] = laps["TrackStatus"].str.contains("[4567]").astype(int)

    out["driver_name"] = driver
    out["team_name"] = laps["Team"].replace(config.TEAM_LINEAGE)
    out["compound_name"] = compound.fillna(MISSING_COMPOUND)
    return out


# --- Values fitted on 2022 ---------------------------------------------------------

def fit(table):
    """Compute every fitted value from the 2022 laps."""
    train = table[table["year"].isin(FIT_YEARS)]
    fitted = {"gap_cap": train[GAPS].quantile(GAP_CAP_QUANTILE).to_dict()}
    train = train.assign(**{g: train[g].clip(upper=fitted["gap_cap"][g]) for g in GAPS})

    numeric = train[config.NUMERIC_FEATURES]
    fitted["median"] = numeric.median().to_dict()
    filled = numeric.fillna(fitted["median"])
    fitted["mean"] = filled.mean().to_dict()
    fitted["std"] = filled.std(ddof=0).to_dict()
    # IDs start at 1; 0 is kept for values that do not occur in 2022.
    fitted["vocabulary"] = {
        name: {value: i for i, value in enumerate(sorted(train[f"{name}_name"].unique()), 1)}
        for name in config.CATEGORICAL_FEATURES}
    return fitted


def apply_fitted(table, fitted):
    """Cap gaps, fill the remaining gaps in the features and add integer IDs.

    Features stay in their own units. The model code standardises them with the
    saved mean and std.
    """
    table = table.copy()
    for gap in GAPS:
        table[gap] = table[gap].clip(upper=fitted["gap_cap"][gap])
    for name in config.NUMERIC_FEATURES:
        table[name] = table[name].astype("float64").fillna(fitted["median"][name])
    for name in config.CATEGORICAL_FEATURES:
        ids = table[f"{name}_name"].map(fitted["vocabulary"][name])
        table[name] = ids.fillna(0).astype(int)
    return table


# --- Report ------------------------------------------------------------------------

def markdown(df, decimals=2):
    """Format a DataFrame (with its index) as a markdown table."""
    def text(value):
        return f"{value:.{decimals}f}" if isinstance(value, float) else str(value)
    df = df.reset_index()
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    lines += ["| " + " | ".join(text(v) for v in row) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)


def build_report(before, after, fitted):
    """Describe the data. `before` is the table before the fitted steps."""
    year = after["year"]
    samples = after.drop_duplicates(["year", "round", "driver_code"])
    overview = after.groupby("year").agg(races=("round", "nunique"), laps=("round", "size"))
    overview["driver_races"] = samples.groupby("year").size()
    overview["split"] = [s for y in overview.index
                         for s, years in config.SPLITS.items() if y in years]

    dropped = []
    for y in config.YEARS:
        for rnd in saved_rounds(y):
            _, everyone, meta = load_race(y, rnd, keep_non_starters=True)
            started = set(load_race(y, rnd)[1]["Abbreviation"])
            dropped += [{"year": y, "event": meta["event"], "driver": d}
                        for d in everyone["Abbreviation"] if d not in started]
    dropped = pd.DataFrame(dropped).set_index("year")

    reasons = (after[after["lap_time_missing"] == 1]
               .groupby(["lap_time_reason", "year"]).size().unstack(fill_value=0))
    reasons.loc["total"] = reasons.sum()
    share = (100 * reasons.loc["total"] / year.value_counts()).round(2)
    reasons = reasons.astype(object)  # keep counts as whole numbers
    reasons.loc["% of laps"] = share
    slow = (after[after["lap_time_reason"] == "over 2x driver median"]
            .groupby(["year", "event"])["driver_code"]
            .agg(["size", lambda s: ", ".join(sorted(set(s)))]))
    slow.columns = ["laps", "drivers"]

    tyres = after.groupby("year").agg(
        filled_within_stint=("tyre_filled", "sum"), still_missing=("tyre_missing", "sum"))

    imputed = before[config.NUMERIC_FEATURES].isna().groupby(year).sum().T
    imputed = imputed[imputed.sum(axis=1) > 0].rename_axis("feature")
    imputed["2022 median used"] = [fitted["median"][f] for f in imputed.index]
    caps = pd.DataFrame({g: (before[g] > fitted["gap_cap"][g]).groupby(year).sum()
                         for g in GAPS}).T.rename_axis("laps capped")
    caps.insert(0, "cap (seconds)", [fitted["gap_cap"][g] for g in GAPS])

    # Safety car comparison: shares, races affected, and the 2022 cross-check
    flagged = after.groupby(["year", "round"])["sc_flag"].mean()
    sc_share = pd.DataFrame({
        "% of laps flagged": 100 * after.groupby("year")["sc_flag"].mean(),
        "races with a flagged lap": (flagged > 0).groupby("year").sum(),
        "races": flagged.groupby("year").size()})
    check = pd.read_csv(TRACK_STATUS_CHECK)
    check_total = check.drop(columns=["round", "event"]).sum()
    check_differ = check[(check["only_fastf1"] > 0) | (check["only_mapping"] > 0)]

    distances = after.drop_duplicates(["year", "round"]).set_index("year")[
        ["event", "scheduled_laps", "winner_laps"]]
    cut_short = distances[distances["scheduled_laps"] != distances["winner_laps"]]
    reduced = pd.DataFrame([
        {"year": y, "event": e, "published": config.SCHEDULED_LAPS[e],
         "official (scheduled_laps)": laps}
        for (y, e), laps in config.REDUCED_DISTANCE.items()]).set_index("year")

    last_lap = after.groupby(["year", "round", "driver_code"])["lap_number"].transform("max")
    in_without_out = ((after["pit_in_lap"] == 1)
                      & (after["lap_number"] == last_lap)).groupby(year).sum()

    numeric = pd.DataFrame({
        (f, y): {"mean": g[f].mean(), "std": g[f].std(ddof=0), "min": g[f].min(),
                 "median": g[f].median(), "max": g[f].max()}
        for f in config.NUMERIC_FEATURES for y, g in after.groupby("year")}).T
    numeric.index.names = ["feature", "year"]
    binary = (100 * after.groupby("year")[config.BINARY_FEATURES].mean()).T.rename_axis(
        "% of laps equal to 1")
    unknown = pd.DataFrame({
        f: 100 * (after[f] == 0).groupby(year).mean()
        for f in config.CATEGORICAL_FEATURES}).T.rename_axis("% of laps with ID 0")
    new_names = {f: {y: sorted(g.loc[g[f] == 0, f"{f}_name"].unique())
                     for y, g in after.groupby("year") if (g[f] == 0).any()}
                 for f in config.CATEGORICAL_FEATURES}
    new_lines = "\n".join(
        f"- {f}, {y}: {', '.join(names)}"
        for f, by_year in new_names.items() for y, names in by_year.items())
    lineage = ", ".join(f"{old} = {new}" for old, new in config.TEAM_LINEAGE.items())
    sizes = ", ".join(f"{f} {len(v)}" for f, v in fitted["vocabulary"].items())

    return f"""# Processed data report

Generated by `python -m src.preprocess`. One row is one lap of one driver.

## Overview

{markdown(overview)}

`driver_races` counts the drivers who started, over all races.

## Non-starters (dropped)

{markdown(dropped)}

## Scheduled laps

`scheduled_laps` is the distance known when the race began. After an aborted
start the official distance is reduced before the race, so these use the reduced
distance:

{markdown(reduced)}

These races were cut short while running, so they keep the distance they set out
to run. Stages whose cutoff lap was never reached are dropped later.

{markdown(cut_short)}

In every other race the winner completed `scheduled_laps`.

## Lap times set to missing

These laps have `lap_time_missing = 1`. The driver's median uses only his
earlier laps of the same race, so a lap is never judged with later data.

{markdown(reasons)}

Laps over {SLOW_LAP_FACTOR:.0f}x the driver's median:

{markdown(slow)}

## Sector times

`s1_frac`, `s2_frac` and `s3_frac` are sector time / lap time. They are missing
when the lap time is missing or a sector is unknown, then `sector_missing = 1`.
Sector 1 is never known on lap 1, so every first lap is flagged. The three add up
to 1 on a complete lap, and their usual values differ between circuits.

## Pit stops and stints

`pit_in_lap` and `pit_out_lap` mark the laps before and after a stop. Tyre changes
during a red flag, and laps where the safety car led the field through the pit
lane, are not stops. `stint_number` counts sets of tyres, so a red-flag change
does increase it.

A car that retires in the garage has `pit_in_lap = 1` in 2022 only, because
OpenF1 does not record that pit entry: {in_without_out[2022]} laps in 2022, {in_without_out[2023]} in 2023 and {in_without_out[2024]} in 2024.

## Safety car flag

`sc_flag = 1` if a safety car, VSC or red flag was active at any moment of the
lap, in both sources:

- FastF1 (2022): `TrackStatus` lists every code of F1's track status feed that was
  active during the lap. Flagged if it contains 4, 5, 6 or 7.
- OpenF1 (2023, 2024): the same codes rebuilt from race control messages. A code is
  active from its message ("SAFETY CAR DEPLOYED", "RED FLAG", "VIRTUAL SAFETY CAR
  DEPLOYED", "VIRTUAL SAFETY CAR ENDING") until the next one, "TRACK CLEAR" or a
  restart. A lap gets every code active between its start and end.

{markdown(sc_share, 1)}

The higher share in 2022 is real. The OpenF1 method was applied to the 2022 race
control messages (`src/check_track_status.py`): FastF1 flags {check_total["flagged_fastf1"]} of {check_total["laps"]}
laps, the OpenF1 method {check_total["flagged_mapping"]}. The flags differ on {check_total["only_fastf1"] + check_total["only_mapping"]} laps:

{markdown(check_differ.set_index("round"))}

Monaco 2022 began behind the safety car, for which there is no message.

## Tyres

Missing compound and tyre life are filled from other laps of the same stint.
Tyre life grows by one per lap when filled. Laps still unknown get
`tyre_missing = 1`. A count of 0 filled laps means that the value is missing for
the whole stint, so there is nothing to copy from.

{markdown(tyres)}

## Values filled with the 2022 median

{markdown(imputed, 3)}

Gaps are capped at the {100 * GAP_CAP_QUANTILE:.1f}th percentile of 2022:

{markdown(caps, 1)}

## Numeric features (after filling, before scaling)

{markdown(numeric)}

## Binary features

{markdown(binary)}

## Categorical features

Renamed teams share one ID: {lineage}.
Vocabulary sizes from 2022: {sizes}. ID 0 means the value does not occur in 2022.

{markdown(unknown, 1)}

{new_lines}
"""


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    before = pd.concat([build_race(y, r) for y in config.YEARS for r in saved_rounds(y)],
                       ignore_index=True)
    fitted = fit(before)
    after = apply_fitted(before, fitted)

    after.drop(columns=["driver_name"]).to_parquet(LAPS_PATH, index=False)
    FITTED_PATH.write_text(json.dumps(fitted, indent=2, ensure_ascii=False))
    REPORT_PATH.write_text(build_report(before, after, fitted))
    print(f"laps table: {after.shape[0]} rows x {after.shape[1] - 1} columns")
    print(REPORT_PATH.read_text())


if __name__ == "__main__":
    main()
