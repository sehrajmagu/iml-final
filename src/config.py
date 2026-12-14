"""Central project settings. Every other script imports its constants from here."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
# Built from this file's location, so scripts work from any working directory.
ROOT = Path(__file__).resolve().parent.parent

CACHE_DIR = ROOT / "cache"        # FastF1 download cache (git-ignored)
DATA_DIR = ROOT / "data"          # processed datasets
RAW_DIR = DATA_DIR / "raw"        # raw data exported from FastF1 (git-ignored)
RESULTS_DIR = ROOT / "results"    # metrics written by scripts
PROCESSED_DIR = DATA_DIR / "processed"  # model-ready data from src/preprocess.py
FIGURES_DIR = ROOT / "figures"    # plots written by scripts

# --- Seasons and splits ------------------------------------------------------
YEARS = [2022, 2023, 2024]

# FastF1's archive needs a paid F1TV account since October 2026, so later
# seasons come from the free OpenF1 API, which starts in 2023.
FASTF1_YEARS = [2022]         # src/extract.py
OPENF1_YEARS = [2023, 2024]   # src/extract_openf1.py

# We split by whole season, so no race appears in more than one split.
SPLITS = {
    "train": [2022],  # fit the model and ALL preprocessing
    "val": [2023],    # choose hyperparameters
    "test": [2024],   # final evaluation only
}

# --- Prediction stages -------------------------------------------------------
# For stage p, the cutoff is the session time when the leader completes lap
# ceil(p * scheduled_laps). Only laps that end at or before it may be used.
STAGES = [0.10, 0.25, 0.50, 0.75]

# Scheduled race distance in laps, for shortened races where FastF1's total_laps
# may not be the scheduled distance. Key: (year, FastF1 EventName).
SCHEDULED_LAPS_OVERRIDE = {
    (2022, "Japanese Grand Prix"): 53,  # stopped after 28 laps
}

# Published race distance in laps for 2023 and 2024 (the same in both seasons).
# OpenF1 does not provide it, so it is listed here by hand.
SCHEDULED_LAPS = {
    "Bahrain Grand Prix": 57,
    "Saudi Arabian Grand Prix": 50,
    "Australian Grand Prix": 58,
    "Japanese Grand Prix": 53,
    "Chinese Grand Prix": 56,
    "Azerbaijan Grand Prix": 51,
    "Miami Grand Prix": 57,
    "Emilia Romagna Grand Prix": 63,
    "Monaco Grand Prix": 78,
    "Spanish Grand Prix": 66,
    "Canadian Grand Prix": 70,
    "Austrian Grand Prix": 71,
    "British Grand Prix": 52,
    "Hungarian Grand Prix": 70,
    "Belgian Grand Prix": 44,
    "Dutch Grand Prix": 72,
    "Italian Grand Prix": 53,
    "Singapore Grand Prix": 62,
    "Qatar Grand Prix": 57,
    "United States Grand Prix": 56,
    "Mexico City Grand Prix": 71,
    "São Paulo Grand Prix": 71,
    "Las Vegas Grand Prix": 50,
    "Abu Dhabi Grand Prix": 58,
}

# Official distance of races that were shortened BEFORE they began, after an
# aborted start. It was known at the start, so it is the scheduled distance.
# (Monaco, Singapore and Japan 2022 were cut short DURING the race, by the time
# limit, so they keep the distance they set out to run.)
# The extract step stops if any other 2023 or 2024 race does not match.
REDUCED_DISTANCE = {
    (2023, "Italian Grand Prix"): 51,
    (2024, "São Paulo Grand Prix"): 69,
}

# --- Known race facts ----------------------------------------------------------
# Laps on which the safety car led the field through the pit lane (race control
# message "SAFETY CAR THROUGH THE PIT LANE"). Entering the pits then is no stop.
PIT_LANE_SAFETY_CAR_LAPS = {
    (2022, "Dutch Grand Prix"): [56, 57],
    (2023, "Austrian Grand Prix"): [2],
    (2023, "São Paulo Grand Prix"): [1],
    (2024, "Qatar Grand Prix"): [36, 37],
}

# Teams that only changed their name keep one ID across seasons.
TEAM_LINEAGE = {
    "AlphaTauri": "rb",
    "RB": "rb",
    "Alfa Romeo": "sauber",
    "Kick Sauber": "sauber",
}

# --- Reproducibility ---------------------------------------------------------
SEED = 42  # used for random, numpy and torch

# --- Features ----------------------------------------------------------------
# One value per driver and lap, built in src/preprocess.py. Each uses only what is
# known when that lap ends. The finishing position is the TARGET and must never
# appear in these lists.
TARGET = "finish_position"

NUMERIC_FEATURES = [      # standardised with the 2022 mean and std
    "race_progress",      # lap number / scheduled laps
    "lap_time_rel",       # lap time / median lap time in this race so far
    "s1_frac",            # sector 1 time / lap time
    "s2_frac",            # sector 2 time / lap time
    "s3_frac",            # sector 3 time / lap time
    "gap_to_leader",      # seconds behind the first car to finish this lap
    "gap_ahead",          # seconds behind the car that finished this lap before it
    "track_position",     # position on track at the end of this lap
    "pos_change",         # places gained since the lap before (lap 1: since the grid)
    "grid_position",      # starting position (pit lane start = last)
    "tyre_life",          # laps on this set of tyres, including this one
    "pit_stops",          # pit stops so far, without red-flag tyre changes
    "stint_number",       # sets of tyres used so far, with red-flag tyre changes
]
BINARY_FEATURES = [       # 0 or 1, not scaled
    "lap_time_missing",   # no lap time, or not representative of pace
    "sector_missing",     # at least one sector time unknown (always on lap 1)
    "tyre_missing",       # compound or tyre life unknown
    "sc_flag",            # safety car, VSC or red flag during this lap
    "pit_in_lap",         # the car entered the pits at the end of this lap
    "pit_out_lap",        # first lap after a pit stop
]
CATEGORICAL_FEATURES = [  # stored as integer IDs, 0 = not seen in 2022
    "driver",
    "team",
    "compound",
]

# One value per driver and sample (not per lap), built in src/dataset.py.
STATIC_FEATURES = [
    "grid_position",      # taken out of the lap sequence, where it never changes
    "laps_down",          # laps the leader has completed minus the driver's laps
    "retired_flag",       # 1 if the driver has stopped completing laps
]

# Removed from the model input in the RQ3 ablation (use_tyre_pit=False).
TYRE_PIT_FEATURES = [
    "compound", "tyre_life", "tyre_missing", "pit_in_lap", "pit_out_lap",
    "pit_stops", "stint_number",
]

# Random training cutoffs, drawn again every epoch next to the fixed STAGES.
RANDOM_CUTOFFS_PER_RACE = 4
RANDOM_CUTOFF_RANGE = (0.05, 0.90)
