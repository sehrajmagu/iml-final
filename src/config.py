"""Central project settings. Every other script imports its constants from here."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
# Built from this file's location, so scripts work from any working directory.
ROOT = Path(__file__).resolve().parent.parent

CACHE_DIR = ROOT / "cache"        # FastF1 download cache (git-ignored)
DATA_DIR = ROOT / "data"          # processed datasets
RAW_DIR = DATA_DIR / "raw"        # raw data exported from FastF1 (git-ignored)
RESULTS_DIR = ROOT / "results"    # metrics written by scripts
FIGURES_DIR = ROOT / "figures"    # plots written by scripts

# --- Seasons and splits ------------------------------------------------------
YEARS = [2022, 2023, 2024]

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

# --- Reproducibility ---------------------------------------------------------
SEED = 42  # used for random, numpy and torch

# --- Features ----------------------------------------------------------------
# The final race Position is the TARGET and must never appear in these lists.
# TODO: fill in at the preprocessing step.
NUMERIC_FEATURES = []      # TODO: per-lap numeric inputs (scaler fitted on 2022)
CATEGORICAL_FEATURES = []  # TODO: ID-like inputs (vocabularies fitted on 2022)
