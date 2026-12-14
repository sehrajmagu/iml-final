"""Try 8 model settings with one seed and compare them on 2023.

Run:  python -m src.tune       (run python -m src.baselines first)

Writes results/tuning_val.csv: validation MAE and Spearman per stage for every
run, next to the tuned trees and the current order. 2024 is not touched.
"""

from itertools import product

import pandas as pd

from src import config
from src.baselines import OUTPUT_PATH as BASELINES_PATH
from src.train import parse_args, run_name, train

TUNING_PATH = config.RESULTS_DIR / "tuning_val.csv"
SEED = 0


def flatten(table):
    """Turn a metrics table (one row per stage) into one row."""
    row = {f"{metric}_{stage:.2f}": table.loc[stage, metric]
           for metric in ("mae", "spearman") for stage in config.STAGES}
    row["mae_mean"] = table["mae"].mean()
    row["spearman_mean"] = table["spearman"].mean()
    row["win_accuracy_mean"] = table["win_accuracy"].mean()
    row["win_log_loss_mean"] = table["win_log_loss"].mean()
    return row


def main():
    rows = {}
    for hidden, residual, lambda_win in product([32, 64], [True, False], [0.25, 1.0]):
        flags = ["--hidden", str(hidden), "--lambda_win", str(lambda_win),
                 "--seed", str(SEED)] + (["--residual"] if residual else [])
        args = parse_args(flags)
        print(f"\n=== {run_name(args)}")
        rows[run_name(args)] = flatten(train(args))

    runs = pd.DataFrame(rows).T.sort_values("mae_mean")
    baselines = pd.read_csv(BASELINES_PATH).set_index(["model", "stage"])
    others = pd.DataFrame({name: flatten(baselines.loc[name])
                           for name in ("boosted_trees", "current_order")}).T
    table = pd.concat([runs, others]).rename_axis("run")
    table.round(4).to_csv(TUNING_PATH)

    print("\n2023 validation, best run first, then the baselines")
    for metric in ("mae", "spearman"):
        columns = [c for c in table if c.startswith(metric)]
        print(table[columns].round(3).to_string(), "\n")
    print(table[["win_accuracy_mean", "win_log_loss_mean"]].round(3).to_string())


if __name__ == "__main__":
    main()
