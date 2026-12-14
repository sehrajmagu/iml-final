"""Last tuning round on 2023: 8 settings with 3 seeds each, then pick one.

Run:  python -m src.tune_final       (run python -m src.baselines first)

Writes:
    results/tuning_final_runs.csv   one row per run (setting and seed)
    results/tuning_final.csv        mean and std over the seeds, with baselines
    results/final_config.json       the chosen setting and the reason

2024 is not touched.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from itertools import product

import pandas as pd

from src import config
from src.baselines import OUTPUT_PATH as BASELINES_PATH
from src.train import parse_args, run_name, train
from src.tune import flatten

RUNS_PATH = config.RESULTS_DIR / "tuning_final_runs.csv"
SUMMARY_PATH = config.RESULTS_DIR / "tuning_final.csv"
CHOICE_PATH = config.RESULTS_DIR / "final_config.json"

SEEDS = [0, 1, 2]
TIE = 0.02           # settings this close to the best MAE count as equal
PARALLEL_RUNS = 4
REFERENCE = "reference (round 1 best)"

# Shared by all 8 settings: more augmentation, more regularisation, faster beta.
NEW_FLAGS = ["--cutoffs_per_race", "16", "--weight_decay", "1e-3", "--dropout", "0.3",
             "--lr", "5e-4", "--beta_lr", "1e-2"]
MAE_COLUMNS = [f"mae_{p:.2f}" for p in config.STAGES]


def settings():
    """Return {name: command line flags without the seed}."""
    grid = {}
    for ids, hidden, lambda_win in product([True, False], [32, 64], [0.5, 1.0]):
        name = f"{'ids' if ids else 'no ids'}, hidden {hidden}, lambda {lambda_win:g}"
        grid[name] = ["--hidden", str(hidden), "--lambda_win", str(lambda_win),
                      *NEW_FLAGS, *([] if ids else ["--no_ids"])]
    grid[REFERENCE] = ["--hidden", "64", "--lambda_win", "1.0"]
    return grid


def one_run(job):
    """Train one setting with one seed. Return its validation results as a row."""
    name, flags, seed = job
    args = parse_args([*flags, "--seed", str(seed)])
    with redirect_stdout(StringIO()):  # 4 runs at once would mix their output
        table = train(args)
    folder = config.RESULTS_DIR / "runs" / run_name(args)
    info = json.loads((folder / "config.json").read_text())
    return {"setting": name, "seed": seed, **flatten(table),
            "best_epoch": info["best_epoch"], "beta": info["beta"], "run": folder.name}


def choose(summary, grid):
    """Pick the simplest setting among those within TIE of the lowest mean MAE.

    Simpler means: no IDs first, then the smaller hidden size, then lower MAE.
    """
    mean = summary["mae_mean", "mean"].drop(REFERENCE)
    tied = mean[mean <= mean.min() + TIE]

    def complexity(name):
        args = parse_args(grid[name])
        return (not args.no_ids, args.hidden, mean[name])

    return min(tied.index, key=complexity), mean.idxmin(), tied


def main():
    grid = settings()
    jobs = [(name, flags, seed) for name, flags in grid.items() for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        for row in pool.map(one_run, jobs):
            rows.append(row)
            print(f"{row['setting']:<28} seed {row['seed']}  MAE {row['mae_mean']:.3f}  "
                  f"best epoch {row['best_epoch']:>2}  beta {row['beta']:.1f}", flush=True)
    runs = pd.DataFrame(rows)
    runs.round(4).to_csv(RUNS_PATH, index=False)

    columns = [*MAE_COLUMNS, "mae_mean", "spearman_mean", "win_accuracy_mean",
               "win_log_loss_mean"]
    summary = runs.groupby("setting")[columns].agg(["mean", "std"])
    summary = summary.sort_values(("mae_mean", "mean"))
    chosen, best, tied = choose(summary, grid)

    baselines = pd.read_csv(BASELINES_PATH).set_index(["model", "stage"])
    for name in ("boosted_trees", "current_order"):
        row = flatten(baselines.loc[name])
        for c in columns:  # one fitted model, so there is no std
            summary.loc[name, (c, "mean")] = row[c]
    summary.round(4).to_csv(SUMMARY_PATH)

    print("\n2023 validation, mean ± std over seeds 0, 1, 2")
    shown = pd.DataFrame({c: [
        f"{m:.3f}" if pd.isna(s) else f"{m:.3f} ± {s:.3f}"
        for m, s in zip(summary[c, "mean"], summary[c, "std"])] for c in columns},
        index=summary.index)
    print(shown.to_string())

    mae = summary["mae_mean", "mean"]
    reason = (
        f"Lowest mean validation MAE: {best} ({mae[best]:.3f}). Settings within {TIE} "
        f"of it: {'; '.join(f'{n} ({m:.3f})' for n, m in tied.items())}. Among these the "
        f"simplest was chosen (no IDs before IDs, then the smaller hidden size): "
        f"{chosen}, with MAE {mae[chosen]:.3f} ± {summary.loc[chosen, ('mae_mean', 'std')]:.3f} "
        f"over {len(SEEDS)} seeds. For comparison: tuned trees {mae['boosted_trees']:.3f}, "
        f"current order {mae['current_order']:.3f}, {REFERENCE} {mae[REFERENCE]:.3f}.")
    args = {k: v for k, v in vars(parse_args(grid[chosen])).items()
            if k not in ("seed", "debug")}
    CHOICE_PATH.write_text(json.dumps(
        {"setting": chosen, "args": args, "flags": grid[chosen], "seeds": SEEDS,
         "reason": reason}, indent=2))
    print(f"\n{reason}")


if __name__ == "__main__":
    main()
