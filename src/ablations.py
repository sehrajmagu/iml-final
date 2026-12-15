"""RQ3 ablations: the frozen model with less input, seeds 0, 1, 2.

Run:  python -m src.ablations
      python -m src.ablations --include-a    (also retrain A, e.g. from scratch)

    A  full features, all laps        (the frozen model, already trained)
    B  no tyre/pit features, all laps
    C  full features, last 10 laps only
    D  full features, last 5 laps only

Every run trains on 2022 and stops early on 2023. Writes results/ablations_val.csv.
"""

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--include-a", action="store_true",
                        help="also train A (normally trained by src/tune_final.py)")
    include_a = parser.parse_args().include_a
    jobs = [(name, [*frozen_flags(), *flags], seed)
            for name, flags in VARIANTS.items() if include_a or name != "A"
            for seed in SEEDS]
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        rows = list(pool.map(one_run, jobs))
    runs = pd.DataFrame(rows).rename(columns={"setting": "variant"})
    runs = runs[runs["variant"] != "A"]  # the file has always held B, C and D
    runs.round(4).to_csv(OUTPUT_PATH, index=False)
    print(runs.groupby("variant")[["mae_mean", "best_epoch"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
