"""RQ3 ablations: the frozen model with less input, seeds 0, 1, 2.

Run:  python -m src.ablations

    A  full features, all laps        (the frozen model, already trained)
    B  no tyre/pit features, all laps
    C  full features, last 10 laps only
    D  full features, last 5 laps only

Every run trains on 2022 and stops early on 2023. Writes results/ablations_val.csv.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src import config
from src.tune_final import PARALLEL_RUNS, one_run

FINAL_CONFIG = config.RESULTS_DIR / "final_config.json"
OUTPUT_PATH = config.RESULTS_DIR / "ablations_val.csv"
SEEDS = [0, 1, 2]
VARIANTS = {  # flags added to the frozen configuration
    "A": [],
    "B": ["--features", "no_tyre_pit"],
    "C": ["--seq_len", "10"],
    "D": ["--seq_len", "5"],
}
DESCRIPTIONS = {"A": "full features, all laps", "B": "no tyre/pit features, all laps",
                "C": "full features, last 10 laps", "D": "full features, last 5 laps"}


def frozen_flags():
    return json.loads(FINAL_CONFIG.read_text())["flags"]


def main():
    # A was trained in src/tune_final.py with the same flags, so it is not run again.
    jobs = [(name, [*frozen_flags(), *flags], seed)
            for name, flags in VARIANTS.items() if name != "A" for seed in SEEDS]
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        rows = list(pool.map(one_run, jobs))
    runs = pd.DataFrame(rows).rename(columns={"setting": "variant"})
    runs.round(4).to_csv(OUTPUT_PATH, index=False)
    print(runs.groupby("variant")[["mae_mean", "best_epoch"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
