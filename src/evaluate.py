"""The one-time test on 2024 (RQ1, RQ2, RQ3).

Run:  python -m src.evaluate --check    dry run on 2023: must reproduce the saved
                                        validation numbers; writes nothing
      python -m src.evaluate            the 2024 test, run once

The test writes:
    results/metrics_test.csv           mean over races, per run, seed and stage
    results/metrics_test_per_race.csv  every race, for the paired comparisons
    results/metrics_val_ablation.csv   the same for A-D on 2023
    results/summary_test.md            tables for RQ1-RQ3
    figures/rq2_*.png, figures/rq3_ablation.png

Nothing is fitted or chosen here: the models were trained on 2022, chosen on
2023 and are only loaded. The baselines are refitted on 2022 exactly as in
src/baselines.py.
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")  # draw into files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from src import baselines, config
from src.ablations import DESCRIPTIONS, SEEDS, VARIANTS, frozen_flags
from src.dataset import RaceDataset
from src.metrics import METRICS, evaluate, ranks_from_scores, softmax
from src.train import make_dataset, make_model, parse_args, predict_all, run_name

RUNS_DIR = config.RESULTS_DIR / "runs"
BOOTSTRAP_SAMPLES = 10_000
STAGE_NAMES = {p: f"{p:.0%}" for p in config.STAGES}
CSV_NAMES = {"win_accuracy": "win_acc", "win_log_loss": "win_logloss"}
COLUMNS = [CSV_NAMES.get(m, m) for m in METRICS]  # metric names in the output files

# Chart colours: one per model, the same in every figure.
COLOURS = {"GRU (A)": "#257de0", "current order": "#f47230", "tuned trees": "#00b894",
           "grid order": "#f2a600", "leader-winner": "#ee7fac"}
VARIANT_COLOURS = dict(zip(VARIANTS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


# --- Scoring -------------------------------------------------------------------------

def gru_predictor(flags, seed, split):
    """Load one trained GRU. Return (dataset, predict) for one split."""
    
    # Rebuild the model with the frozen settings (plus the variant's flags) and
    # load the weights of its best epoch. Nothing is trained here.
    args = parse_args([*frozen_flags(), *flags, "--seed", str(seed)])
    data = make_dataset(split, args)
    model = make_model(args, data.preprocess)
    model.load_state_dict(torch.load(RUNS_DIR / run_name(args) / "best.pt"))
    
    # Scores of every race and stage; predict() turns one of them into ranks and
    # winning probabilities when evaluate() asks for it.
    scores, _ = predict_all(model, data, args.lambda_win)
    beta = model.beta.item()

    def predict(_, index):
        return ranks_from_scores(scores[index]), softmax(-beta * scores[index])

    return data, predict


def score_gru(variant, seed, split):
    """Per-race metrics of one trained GRU on one split."""
   
    # A is the frozen model; B, C and D are the RQ3 ablations.
    data, predict = gru_predictor(VARIANTS[variant], seed, split)
    return evaluate(predict, data).assign(
        run=f"GRU ({variant})" if variant == "A" else variant,
        config=f"{variant}: {DESCRIPTIONS[variant]}", seed=seed)


def baseline_predictors(split):
    """Refit the four baselines on 2022. Return (dataset, {name: predict})."""
    train, data = RaceDataset("train"), RaceDataset(split)
    leader = baselines.LeaderWinner().fit(train)
    # The tree settings were chosen on 2023 (trees_tuning.csv); here the trees are
    # only refitted on 2022 with those settings.
    tuning = pd.read_csv(baselines.TUNING_PATH)
    chosen = tuning[tuning["chosen"]].iloc[0]
    trees = baselines.BoostedTrees(
        max_depth=None if pd.isna(chosen["max_depth"]) else int(chosen["max_depth"]),
        max_leaf_nodes=int(chosen["max_leaf_nodes"]),
        learning_rate=float(chosen["learning_rate"]),
        use_ids=bool(chosen["use_ids"])).fit(train).fit_beta()
    models = {"current order": baselines.predict_current_order,
              "grid order": baselines.predict_grid_order,
              "leader-winner": leader.predict, "tuned trees": trees.predict}
    return data, models


def score_baselines(split):
    """Per-race metrics of the four baselines, refitted on 2022."""
    data, models = baseline_predictors(split)
    return pd.concat([evaluate(predict, data).assign(run=name, config=name, seed=np.nan)
                      for name, predict in models.items()], ignore_index=True)


def per_stage(per_race):
    """Mean over races for every run, seed and stage."""
    keys = ["run", "config", "seed", "stage"]
    # dropna=False keeps the baselines, whose seed is empty (NaN).
    table = per_race.groupby(keys, dropna=False)[METRICS].mean()
    table["n_races"] = per_race.groupby(keys, dropna=False).size()
    return table.reset_index().rename(columns=CSV_NAMES)


def over_seeds(table):
    """Mean and std over seeds (the std is empty for the baselines)."""
    return table.groupby(["run", "stage"])[COLUMNS].agg(["mean", "std"])


# --- RQ1: paired comparison per race ---------------------------------------------------

def paired_differences(per_race, baseline):
    """GRU (A) MAE minus baseline MAE for every race and stage.

    The GRU MAE of a race is the mean over the three seeds.
    """
    # Average the GRU over its seeds, then subtract the baseline race by race.
    gru = (per_race[per_race["run"] == "GRU (A)"]
           .groupby(["event", "stage"])["mae"].mean())
    other = per_race[per_race["run"] == baseline].set_index(["event", "stage"])["mae"]
    return (gru - other).rename("difference").reset_index()


def bootstrap_ci(values, rng):
    """95% interval of the mean, resampling races with replacement."""
    values = np.asarray(values)
    
    # Each row of picks is one resample: as many races as we have, drawn with
    # replacement. The interval is the 2.5% and 97.5% points of their means.
    picks = rng.integers(0, len(values), size=(BOOTSTRAP_SAMPLES, len(values)))
    return np.percentile(values[picks].mean(axis=1), [2.5, 97.5])


def rq1_table(per_race):
    """Mean MAE difference with bootstrap CI and Wilcoxon p, per stage and pooled."""
    rng = np.random.default_rng(config.SEED)  # fixed seed: the same intervals every run
    rows = []
    for baseline in ("current order", "tuned trees"):
        diff = paired_differences(per_race, baseline)
        
        # Pooled: first average the stages of each race, so a race is one unit.
        groups = [*((STAGE_NAMES[p], diff[diff["stage"] == p]["difference"])
                    for p in config.STAGES),
                  ("pooled", diff.groupby("event")["difference"].mean())]
        for name, values in groups:
            low, high = bootstrap_ci(values, rng)
            
            # Wilcoxon signed-rank: are the per-race differences centred on 0?
            # It does not assume a normal distribution, which matters with 24 races.
            rows.append({"comparison": f"GRU minus {baseline}", "stage": name,
                         "races": len(values), "mean difference": values.mean(),
                         "95% CI low": low, "95% CI high": high,
                         "GRU better in races": int((values < 0).sum()),
                         "Wilcoxon p": wilcoxon(values).pvalue})
    return pd.DataFrame(rows)


# --- Tables for the summary -------------------------------------------------------------

def mean_std(mean, std, digits=3):
    # "2.238 ± 0.109" for the GRU (3 seeds), "1.993" for a baseline (one fit).
    return f"{mean:.{digits}f}" if pd.isna(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def pooled_over_stages(table):
    """Mean of the four stages per run and seed, then mean and std over seeds."""
    per_seed = table.groupby(["run", "seed"], dropna=False)[COLUMNS].mean()
    return per_seed.groupby("run").agg(["mean", "std"])


def metric_table(summary, pooled, metric, runs):
    """Rows = runs, columns = stages and pooled, cells = mean ± std over seeds."""
    rows = {run: {**{STAGE_NAMES[p]: mean_std(*summary.loc[(run, p), metric])
                     for p in config.STAGES},
                  "pooled": mean_std(*pooled.loc[run, metric])}
            for run in runs}
    return pd.DataFrame(rows).T.rename_axis(metric)


def markdown(df, digits=3):
    # Write a DataFrame as a Markdown table, for summary_test.md.
    def text(v):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    df = df.reset_index()
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    lines += ["| " + " | ".join(text(v) for v in row) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)


# --- Figures ----------------------------------------------------------------------------

def style(ax, ylabel):
    ax.set_xticks(range(len(config.STAGES)), [STAGE_NAMES[p] for p in config.STAGES])
    ax.set_xlabel("stage of the race (share of laps run)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def line_panel(ax, summary, metric, runs, ylabel, title):
    """One line per model over the stages; the GRU gets a ±std band over seeds."""
    x = np.arange(len(config.STAGES))
    ends = []
    for run in runs:
        values = summary.loc[run][metric]
        mean, std = values["mean"].to_numpy(), values["std"].to_numpy()
        colour = COLOURS[run]
        if not np.isnan(std).all():
            ax.fill_between(x, mean - std, mean + std, color=colour, alpha=0.15, lw=0)
        ax.plot(x, mean, color=colour, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ends.append([mean[-1], run, colour])
    # Name every line at its right end, spread out so the names do not overlap.
    ends.sort()
    low, high = ax.get_ylim()
    gap = 0.065 * (high - low)
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, run, colour in ends:
        ax.annotate(run, (x[-1], y), xytext=(10, 0), textcoords="offset points",
                    va="center", color=INK)
        ax.plot([x[-1] + 0.03, x[-1] + 0.1], [y, y], color=colour, lw=2, clip_on=False)
    ax.set_xlim(-0.2, len(x) - 0.4)
    style(ax, ylabel)
    ax.set_title(title, loc="left", color=INK)


def save(fig, name):
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_figures(summary):
    lines = ["GRU (A)", "current order", "tuned trees", "grid order"]
    for metric, ylabel, name, title in (
            ("mae", "MAE in places (lower is better)", "rq2_stage_mae.png",
             "Error of the predicted order, 2024"),
            ("spearman", "Spearman correlation (higher is better)", "rq2_stage_spearman.png",
             "Agreement of the predicted order, 2024")):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        line_panel(ax, summary, metric, lines, ylabel, title)
        save(fig, name)

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
    line_panel(left, summary, "win_acc", ["GRU (A)", "current order", "tuned trees",
                                          "grid order"],
               "share of races (higher is better)", "Winner predicted correctly, 2024")
    left.set_ylim(top=1.02)
    line_panel(right, summary, "win_logloss", ["GRU (A)", "leader-winner", "tuned trees"],
               "log loss (lower is better)", "Probability given to the winner, 2024")
    save(fig, "rq2_winner.png")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.18
    for k, variant in enumerate(VARIANTS):
        run = "GRU (A)" if variant == "A" else variant
        values = summary.loc[run]["mae"]
        x = np.arange(len(config.STAGES)) + (k - 1.5) * (width + 0.02)
        ax.bar(x, values["mean"], width, color=VARIANT_COLOURS[variant],
               label=f"{variant}: {DESCRIPTIONS[variant]}")
        ax.errorbar(x, values["mean"], yerr=values["std"], fmt="none", ecolor=INK,
                    elinewidth=1, capsize=3)
    style(ax, "MAE in places (lower is better)")
    ax.set_title("Ablations on 2024: mean ± std over 3 seeds", loc="left", color=INK)
    ax.legend(frameon=False, labelcolor=INK, loc="upper right")
    save(fig, "rq3_ablation.png")


# --- Main --------------------------------------------------------------------------------

def collect(split):
    # Per-race metrics of every GRU (A-D, all seeds) and every baseline on one split.
    gru = [score_gru(v, s, split) for v in VARIANTS for s in SEEDS]
    return pd.concat([*gru, score_baselines(split)], ignore_index=True)


def check():
    """Score 2023 and compare with the numbers saved during training and tuning."""
    
    # Dry run on 2023. If the loaded models and refitted baselines do not give the
    # numbers saved during training and tuning, something has changed since, and
    # the 2024 test must not be run.
    per_race = collect("val")
    table = per_stage(per_race)
    worst = 0.0
    for variant in VARIANTS:
        for seed in SEEDS:
            args = parse_args([*frozen_flags(), *VARIANTS[variant], "--seed", str(seed)])
            saved = pd.read_csv(RUNS_DIR / run_name(args) / "val_metrics.csv",
                                index_col="stage")
            run = "GRU (A)" if variant == "A" else variant
            mine = table[(table["run"] == run) & (table["seed"] == seed)].set_index("stage")
            worst = max(worst, (mine["mae"] - saved["mae"]).abs().max())
    saved = pd.read_csv(baselines.OUTPUT_PATH).set_index(["model", "stage"])
    for name, saved_name in (("current order", "current_order"), ("grid order", "grid_order"),
                             ("leader-winner", "leader_winner"),
                             ("tuned trees", "boosted_trees")):
        mine = table[table["run"] == name].set_index("stage")
        for metric in METRICS:
            difference = (mine[CSV_NAMES.get(metric, metric)]
                          - saved.loc[saved_name][metric]).abs().max()
            worst = max(worst, difference)
    print(f"largest difference from the saved 2023 numbers: {worst:.5f}")
    print("OK" if worst < 1e-3 else "MISMATCH: do not run the test")


def main():
    # The one-time test: score every model on 2024 (and the ablations on 2023),
    # save the tables, then write summary_test.md and the figures.
    per_race_test = collect("test")
    per_race_val = pd.concat([score_gru(v, s, "val") for v in VARIANTS for s in SEEDS],
                             ignore_index=True)
    table_test, table_val = per_stage(per_race_test), per_stage(per_race_val)
    table_test.round(4).to_csv(config.RESULTS_DIR / "metrics_test.csv", index=False)
    per_race_test.round(4).to_csv(config.RESULTS_DIR / "metrics_test_per_race.csv",
                                  index=False)
    table_val.round(4).to_csv(config.RESULTS_DIR / "metrics_val_ablation.csv", index=False)

    summary, summary_val = over_seeds(table_test), over_seeds(table_val)
    pooled, pooled_val = pooled_over_stages(table_test), pooled_over_stages(table_val)

    rq1 = rq1_table(per_race_test)
    make_figures(summary)
    models = ["GRU (A)", "current order", "tuned trees", "leader-winner", "grid order"]
    variants = ["GRU (A)", "B", "C", "D"]

    def section(metric, runs, season="test"):
        source = (summary, pooled) if season == "test" else (summary_val, pooled_val)
        return markdown(metric_table(*source, metric, runs))

    test_races = per_race_test["event"].nunique()
    report = f"""# 2024 test results

Generated once by `python -m src.evaluate`. All models were trained on 2022 and
chosen on 2023 (`results/final_config.json`); 2024 was not used before. The GRU
rows give mean ± std over seeds {", ".join(map(str, SEEDS))}; the baselines have a
single fit. Each value is a mean over the {test_races} races of 2024. "pooled" is the
mean of the four stages. Leader-winner ranks exactly like the current order, so it
differs only in the winner probabilities.

## RQ1: does the GRU beat the baselines?

MAE in places (lower is better):

{section("mae", models)}

Spearman correlation (higher is better):

{section("spearman", models)}

Paired comparison per race: GRU (A) MAE, averaged over the seeds, minus the
baseline's MAE. Negative means the GRU is better. The interval is a 95% bootstrap
over races ({BOOTSTRAP_SAMPLES} resamples); the p-value is a Wilcoxon signed-rank
test. "pooled" first averages the four stages of each race, so that a race counts
once. No correction for multiple tests is applied.

{markdown(rq1.set_index("comparison"))}

## RQ2: how does accuracy change with the stage of the race?

![MAE per stage](../figures/rq2_stage_mae.png)

![Spearman per stage](../figures/rq2_stage_spearman.png)

![Winner per stage](../figures/rq2_winner.png)

Winner predicted correctly (share of races):

{section("win_acc", models)}

Winner log loss (lower is better). Current order and grid order give probability
1 to their first car, so one wrong winner costs {-np.log(1e-6):.1f}:

{section("win_logloss", models)}

## RQ3: which inputs matter?

| Variant | Input |
|---|---|
{chr(10).join(f"| {v} | {DESCRIPTIONS[v]} |" for v in VARIANTS)}

![Ablation](../figures/rq3_ablation.png)

MAE on 2024:

{section("mae", variants)}

MAE on 2023 (validation, where the early stopping happened):

{section("mae", variants, season="val")}

Spearman on 2024:

{section("spearman", variants)}

At 10% the cutoff lap is at most {max_laps_at(0.10)} in every race, so no driver
has 10 laps yet: A and C get exactly the same input there, and any difference comes
from training only. D sees at most 5 of those laps.
"""
    (config.RESULTS_DIR / "summary_test.md").write_text(report)
    print(report)


def max_laps_at(stage):
    # Longest sequence at a stage of 2024, quoted in the summary to explain why A
    # and C get the same input at 10%.
    data = RaceDataset("test")
    return max(len(seq) for k, (_, p) in enumerate(data.fixed) if p == stage
               for seq in data.sample(k)["sequences"])


if __name__ == "__main__":
    # --check runs the 2023 dry run; without it, the one-time 2024 test.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="reproduce the saved 2023 numbers; touches no 2024 data")
    check() if parser.parse_args().check else main()
