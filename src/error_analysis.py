"""Diagnostic error analysis of the 2024 test. Changes no result.

Run:  python -m src.error_analysis

Reads the trained models and refits the baselines on 2022 exactly as
src/evaluate.py does. The frozen results in results/summary_test.md stay as they
are. Writes results/error_analysis.md and figures/err_*.png.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.ablations import SEEDS
from src.dataset import LAPS_PATH, current_ranks, cutoff_time
from src.evaluate import (
    INK, MUTED, GRID, STAGE_NAMES, baseline_predictors, gru_predictor, markdown,
    mean_std, save,
)
from src.metrics import METRICS, score_race
from src.race_data import load_race
from src.tune_final import SUMMARY_PATH as TUNING_PATH

REPORT_PATH = config.RESULTS_DIR / "error_analysis.md"
VERSTAPPEN = "VER"
GRU, NO_ID, CURRENT, TREES = ("GRU (A)", "no-ID GRU (post-hoc)", "current order",
                              "tuned trees")
COLOURS = {GRU: "#257de0", CURRENT: "#f47230", TREES: "#00b894", NO_ID: "#6a4ce2"}
MAIN_MODELS = [GRU, CURRENT, TREES]
BUCKETS = {"P1-3": (1, 3), "P4-10": (4, 10), "P11-20": (11, 20)}
SEASONS = {"train": "2022 (training)", "val": "2023 (validation)", "test": "2024 (test)"}


# --- Predictions for every driver ------------------------------------------------------

def driver_rows(data, predict, model, seed, split):
    """One row per driver, race and stage, with the prediction and the facts."""
    rows = []
    for k, (i, stage) in enumerate(data.fixed):
        race, sample = data.races[i], data.sample(k)
        static = sample["static"]
        rank, win_prob = predict(data, k)
        _, results, _ = load_race(race.year, race.round)
        classified = results.set_index("Abbreviation")["ClassifiedPosition"].str.isdigit()
        rows.append(pd.DataFrame({
            "split": split, "model": model, "seed": seed, "round": race.round,
            "event": race.event, "stage": stage, "cutoff": sample["cutoff"],
            "driver": static["driver_code"], "rank": rank, "win_prob": win_prob,
            "current_rank": current_ranks(sample),
            "final_position": static["final_position"],
            "stopped_at_cutoff": static["retired_flag"],
            "classified": static["driver_code"].map(classified).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def collect():
    frames = []
    for split in SEASONS:
        for seed in SEEDS:
            frames.append(driver_rows(*gru_predictor([], seed, split), GRU, seed, split))
    for seed in SEEDS:  # the no-ID model, trained and chosen without 2024
        data, predict = gru_predictor(["--no_ids"], seed, "test")
        frames.append(driver_rows(data, predict, NO_ID, seed, "test"))
    data, models = baseline_predictors("test")
    for name in (CURRENT, TREES):
        frames.append(driver_rows(data, models[name], name, np.nan, "test"))
    rows = pd.concat(frames, ignore_index=True)
    rows["error"] = (rows["rank"] - rows["final_position"]).abs()
    rows["signed_error"] = rows["rank"] - rows["final_position"]
    return rows


def race_scores(rows):
    """Metrics per model, seed, race and stage."""
    keys = ["split", "model", "seed", "round", "event", "stage"]
    scores = rows.groupby(keys, dropna=False).apply(
        lambda g: pd.Series(score_race(g["rank"], g["win_prob"], g["final_position"])),
        include_groups=False)
    return scores.reset_index()


def seeds_mean_std(table, column, by, how="mean", digits=3):
    """Combine `column` within each seed and group (mean or sum), then show the
    mean ± std over seeds as text, one value per group.
    """
    per_seed = table.groupby([by, "seed"], dropna=False)[column].agg(how)
    stats = per_seed.groupby(by).agg(["mean", "std"])
    return stats.apply(lambda r: mean_std(r["mean"], r["std"], digits), axis=1)


def over_seeds(values, digits=3):
    """mean ± std of one value per seed."""
    return mean_std(values.mean(), values.std(), digits)


# --- 1. Distribution shift: Verstappen ----------------------------------------------------

def picks(rows):
    """One row per model, seed, race and stage: who was picked, who led, who won."""
    first = rows[rows["rank"] == 1].set_index(["split", "model", "seed", "event", "stage"])
    leader = rows[rows["current_rank"] == 1].set_index(first.index.names)["driver"]
    winner = rows[rows["final_position"] == 1].set_index(first.index.names)["driver"]
    return pd.DataFrame({"pick": first["driver"], "leader": leader,
                         "winner": winner}).reset_index()


def shift_section(rows, scores):
    p = picks(rows[rows["model"] == GRU])
    p["picked_ver"] = 100.0 * (p["pick"] == VERSTAPPEN)  # in %
    p["override"] = (p["pick"] == VERSTAPPEN) & (p["leader"] != VERSTAPPEN)
    p["override_won"] = p["override"] & (p["winner"] == VERSTAPPEN)
    one_seed = p[p["seed"] == SEEDS[0]]  # the facts are the same for every seed
    table = pd.DataFrame({
        "race-stages": one_seed.groupby("split").size(),
        "won by VER (%)": 100 * (one_seed["winner"] == VERSTAPPEN).groupby(
            one_seed["split"]).mean(),
        "GRU picked VER (%)": seeds_mean_std(p, "picked_ver", "split", digits=1),
        "overrides per seed": seeds_mean_std(p, "override", "split", how="sum", digits=1),
        "overrides where VER won, per seed": seeds_mean_std(p, "override_won", "split",
                                                            how="sum", digits=1),
    }).reindex(list(SEASONS)).rename(index=SEASONS).rename_axis("season")

    test = scores[(scores["model"] == GRU) & (scores["split"] == "test")]
    flagged = p[p["split"] == "test"].set_index(["seed", "event", "stage"])["override"]
    test = test.join(flagged, on=["seed", "event", "stage"])
    without = pd.DataFrame({
        label: {"race-stages per seed": over_seeds(part.groupby("seed").size(), 1),
                "win accuracy": over_seeds(part.groupby("seed")["win_accuracy"].mean()),
                "win log loss": over_seeds(part.groupby("seed")["win_log_loss"].mean())}
        for label, part in (("all race-stages", test),
                            ("without the overrides", test[~test["override"]]))
    }).T.rename_axis("GRU (A) on 2024")

    shares = pd.DataFrame({
        "Verstappen won": table["won by VER (%)"],
        "GRU picked Verstappen": p.groupby("split")["picked_ver"].mean()
        .rename(index=SEASONS)}).reindex(list(SEASONS.values()))
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(shares))
    for k, (name, colour) in enumerate((("Verstappen won", "#00b894"),
                                        ("GRU picked Verstappen", COLOURS[GRU]))):
        bars = ax.bar(x + (k - 0.5) * 0.3, shares[name], 0.28, color=colour, label=name)
        ax.bar_label(bars, fmt="%.0f%%", padding=3, color=INK)
    style_bars(ax, list(shares.index), "% of race-stages (all four stages)")
    ax.set_title("Who wins, and whom the GRU (A) picks", loc="left", color=INK)
    ax.legend(frameon=False, labelcolor=INK, loc="upper right")
    ax.set_ylim(0, 105)
    save(fig, "err_shift.png")
    return table, without


# --- 2. Post-hoc: the no-ID model -------------------------------------------------------------

def no_id_section(rows, scores):
    test = scores[scores["split"] == "test"]
    columns = {}
    for model in (GRU, NO_ID, CURRENT, TREES):
        part = test[test["model"] == model]
        for metric in METRICS:
            stage_means = part.groupby(["seed", "stage"], dropna=False)[metric].mean()
            for p in config.STAGES:
                values = stage_means.xs(p, level="stage")
                columns.setdefault((metric, STAGE_NAMES[p]), {})[model] = mean_std(
                    values.mean(), values.std())
            pooled = stage_means.groupby("seed", dropna=False).mean()
            columns.setdefault((metric, "pooled"), {})[model] = mean_std(
                pooled.mean(), pooled.std())
    tables = {metric: pd.DataFrame({stage: columns[(metric, stage)]
                                    for stage in [*STAGE_NAMES.values(), "pooled"]})
              .rename_axis(metric) for metric in METRICS}
    p = picks(rows[(rows["split"] == "test") & rows["model"].isin([GRU, NO_ID])])
    ver = seeds_mean_std(p.assign(picked_ver=100.0 * (p["pick"] == VERSTAPPEN)),
                         "picked_ver", "model", digits=1)
    return tables, ver


# --- 3-5. Errors by group ----------------------------------------------------------------------

def group_table(rows, group, order):
    """MAE (and count) per group for the three main models, pooled over stages."""
    test = rows[(rows["split"] == "test") & rows["model"].isin(MAIN_MODELS)]
    table = pd.DataFrame({model: seeds_mean_std(test[test["model"] == model], "error", group)
                          for model in MAIN_MODELS})
    one = test[(test["model"] == CURRENT)]
    table.insert(0, "drivers x stages", one.groupby(group).size())
    return table.reindex(order).rename_axis(group)


def bucket_section(rows):
    rows = rows.assign(bucket=pd.cut(rows["final_position"], [0, 3, 10, 20],
                                     labels=list(BUCKETS)).astype(str))
    test = rows[(rows["split"] == "test") & rows["model"].isin(MAIN_MODELS)]
    mae = group_table(rows, "bucket", list(BUCKETS))
    bias = pd.DataFrame({
        model: seeds_mean_std(test[test["model"] == model], "signed_error", "bucket")
        for model in MAIN_MODELS}).reindex(list(BUCKETS)).rename_axis("bucket")
    plot_groups(test, "bucket", list(BUCKETS), "true finishing position",
                "Error by true finishing position, 2024", "err_buckets.png")
    return mae, bias


def retired_section(rows):
    def kind(r):
        if r["classified"]:
            return "classified"
        return "not classified, stopped by the cutoff" if r["stopped_at_cutoff"] else \
            "not classified, still running at the cutoff"
    rows = rows.assign(group=rows.apply(kind, axis=1))
    order = ["classified", "not classified, stopped by the cutoff",
             "not classified, still running at the cutoff"]
    test = rows[(rows["split"] == "test") & rows["model"].isin(MAIN_MODELS)]
    plot_groups(test, "group", order, "", "Error of classified and not classified drivers, "
                "2024", "err_retired.png", labels=["classified", "not classified,\nstopped "
                                                   "by the cutoff", "not classified,\nstill "
                                                   "running at the cutoff"])
    return group_table(rows, "group", order)


def safety_car_after(rows):
    """For each 2024 race and stage: was a SC, VSC or red flag active after the cutoff?"""
    laps = pd.read_parquet(LAPS_PATH, columns=["year", "round", "lap_end", "sc_flag"])
    laps = laps[laps["year"] == 2024]
    stages = rows[rows["split"] == "test"][["round", "stage", "cutoff"]].drop_duplicates()
    flags = []
    for r in stages.itertuples():
        race = laps[laps["round"] == r.round]
        flags.append(bool(((race["lap_end"] > r.cutoff) & (race["sc_flag"] == 1)).any()))
    return stages.assign(sc_after=flags)


def safety_car_section(rows, scores):
    sc = safety_car_after(rows)
    test = scores[(scores["split"] == "test") & scores["model"].isin(MAIN_MODELS)]
    test = test.merge(sc[["round", "stage", "sc_after"]], on=["round", "stage"])
    test["group"] = np.where(test["sc_after"], "yes", "no")
    table = pd.DataFrame({model: seeds_mean_std(test[test["model"] == model], "mae", "group")
                          for model in MAIN_MODELS})
    table.insert(0, "race-stages", sc.assign(group=np.where(sc["sc_after"], "yes", "no"))
                 .groupby("group").size())
    per_stage = sc.groupby("stage")["sc_after"].sum().rename(index=STAGE_NAMES)
    plot_groups(test.rename(columns={"mae": "error"}), "group", ["no", "yes"],
                "safety car, VSC or red flag after the cutoff",
                "Error with and without a neutralisation later on, 2024",
                "err_safety_car.png")
    return table.reindex(["no", "yes"]).rename_axis("SC/VSC/red after cutoff"), per_stage, sc


# --- 6. The worst races ---------------------------------------------------------------------------

def worst_races(rows, scores, sc, n=5, stage=0.50):
    test = scores[(scores["split"] == "test") & (scores["stage"] == stage)]
    mae = test.groupby(["model", "event"])["mae"].mean().unstack("model")
    worst = mae.sort_values(GRU, ascending=False).head(n)
    p = picks(rows[(rows["split"] == "test") & (rows["model"] == GRU)
                   & (rows["stage"] == stage)])
    one = rows[(rows["split"] == "test") & (rows["model"] == CURRENT) & (rows["stage"] == stage)]
    lines = []
    for event in worst.index:
        race = one[one["event"] == event]
        leader = race.loc[race["current_rank"] == 1, "driver"].item()
        winner = race.loc[race["final_position"] == 1, "driver"].item()
        late_stops = sorted(race.loc[~race["classified"] & (race["stopped_at_cutoff"] == 0),
                                     "driver"])
        gru_picks = sorted(set(p.loc[p["event"] == event, "pick"]))
        round_ = race["round"].iloc[0]
        neutralised = sc.loc[(sc["round"] == round_) & (sc["stage"] == stage), "sc_after"].item()
        facts = []
        if neutralised:
            facts.append("safety car, VSC or red flag after the cutoff")
        if late_stops:
            facts.append(f"{len(late_stops)} driver(s) not classified who were still running "
                         f"at the cutoff ({', '.join(late_stops)})")
        if leader != winner:
            facts.append(f"leader at the cutoff ({leader}) did not win ({winner} did)")
        if winner not in gru_picks:
            facts.append(f"GRU picked {', '.join(gru_picks)} as winner, {winner} won")
        if not facts:
            facts.append("none of the above; the order changed in the midfield")
        lines.append({"race": event, "GRU (A) MAE": worst.loc[event, GRU],
                      "current order MAE": worst.loc[event, CURRENT],
                      "trees MAE": worst.loc[event, TREES], "facts from the data":
                      "; ".join(facts)})
    return pd.DataFrame(lines).set_index("race")


# --- 7. One example race ----------------------------------------------------------------------------

def example_race(rows, scores):
    """Plot the race whose pooled GRU MAE is the median of 2024 (rule, not hand-picked)."""
    test = scores[(scores["split"] == "test") & (scores["model"] == GRU)]
    pooled = test.groupby("event")["mae"].mean().sort_values()
    event = pooled.index[len(pooled) // 2]
    race = rows[(rows["split"] == "test") & (rows["model"] == GRU) & (rows["event"] == event)]
    mean_rank = race.groupby(["driver", "stage"])["rank"].mean().unstack("stage")
    final = race.groupby("driver")["final_position"].first()

    fig, ax = plt.subplots(figsize=(8, 7.5))
    x = list(range(len(config.STAGES) + 1))
    podium = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
    for driver in final.sort_values(ascending=False).index:
        y = [*mean_rank.loc[driver, config.STAGES], final[driver]]
        colour = podium.get(final[driver], "#b3b3b3")
        width = 2.5 if final[driver] in podium else 1.2
        ax.plot(x, y, color=colour, lw=width, marker="o", ms=4 if colour == "#b3b3b3" else 6)
        ax.annotate(f"{driver}  P{final[driver]}", (x[-1], final[driver]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xticks(x, [*STAGE_NAMES.values(), "final\nresult"])
    ax.set_yticks(range(1, len(final) + 1))
    ax.invert_yaxis()
    ax.set_ylabel("predicted rank (mean of 3 seeds); 1 = first", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[:].set_visible(False)
    ax.set_title(f"{event} 2024: GRU (A) prediction at each stage\n"
                 f"podium in colour; this race has the median error of 2024",
                 loc="left", color=INK)
    save(fig, "err_example_race.png")
    return event, pooled[event], mean_rank, final


# --- Figures and main -----------------------------------------------------------------------------------

def style_bars(ax, labels, ylabel):
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def plot_groups(test, group, order, xlabel, title, name, labels=None):
    """Grouped bars: MAE per group for the three main models (GRU ± std over seeds)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, model in enumerate(MAIN_MODELS):
        part = test[test["model"] == model]
        per_seed = part.groupby([group, "seed"], dropna=False)["error"].mean()
        stats = per_seed.groupby(group).agg(["mean", "std"]).reindex(order)
        x = np.arange(len(order)) + (k - 1) * 0.26
        ax.bar(x, stats["mean"], 0.24, color=COLOURS[model], label=model)
        top = stats["mean"]
        if model == GRU:
            ax.errorbar(x, stats["mean"], yerr=stats["std"], fmt="none", ecolor=INK,
                        elinewidth=1, capsize=3)
            top = stats["mean"] + stats["std"]  # write the value above the error bar
        for xi, yi, value in zip(x, top, stats["mean"]):
            ax.annotate(f"{value:.2f}", (xi, yi), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", color=INK, fontsize=8)
    style_bars(ax, labels or order, "MAE in places (lower is better)")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK)
    ax.legend(frameon=False, labelcolor=INK)
    save(fig, name)


def main():
    rows = collect()
    scores = race_scores(rows)
    shift, without = shift_section(rows, scores)
    no_id, ver = no_id_section(rows, scores)
    buckets, bias = bucket_section(rows)
    retired = retired_section(rows)
    sc_table, sc_per_stage, sc = safety_car_section(rows, scores)
    worst = worst_races(rows, scores, sc)
    event, event_mae, mean_rank, final = example_race(rows, scores)
    gru_test = scores[(scores["model"] == GRU) & (scores["split"] == "test")]
    headline = gru_test.groupby("seed")["mae"].mean()
    tuning = pd.read_csv(TUNING_PATH, header=[0, 1], index_col=0)["mae_mean"]["mean"]
    gap = tuning["no ids, hidden 64, lambda 0.5"] - tuning["ids, hidden 64, lambda 0.5"]

    report = f"""# Error analysis of the 2024 test (diagnostic)

**Everything in this file is diagnostic.** It explains the frozen results in
`results/summary_test.md` and changes none of them; model A stays the reported
model. Generated by `python -m src.error_analysis` from the saved models; the
baselines are refitted on 2022 exactly as in `src/evaluate.py`. GRU values are
mean ± std over seeds {", ".join(map(str, SEEDS))}. Check: the pooled 2024 MAE of
GRU (A) here is {headline.mean():.3f}, as in the summary.

## 1. Distribution shift: Verstappen

A race-stage is one race at one stage (four per race). An override is a race-stage
where the GRU ranked Verstappen first although someone else led at the cutoff.
2022 is the training season, so its numbers are in-sample.

{markdown(shift, 1)}

![Verstappen](../figures/err_shift.png)

Winner metrics of GRU (A) on 2024, with and without its overrides (removing
race-stages after the fact is for diagnosis only):

{markdown(without)}

## 2. Without driver and team IDs (post-hoc, not used for model selection)

The no-ID GRU (no IDs, hidden 64, lambda 0.5, otherwise the frozen settings) was
trained and stopped early in the final tuning round, without any 2024 input. Its
2023 MAE was {gap:.3f} above that of model A, so it was not chosen. It is evaluated here on 2024 **post-hoc,
not used for model selection**; it does not replace model A.

MAE:

{markdown(no_id["mae"])}

Spearman:

{markdown(no_id["spearman"])}

Win accuracy:

{markdown(no_id["win_accuracy"])}

Win log loss:

{markdown(no_id["win_log_loss"])}

Share of 2024 race-stages where the model ranked Verstappen first (%):
{", ".join(f"{m}: {v}" for m, v in ver.items())}.

## 3. Error by true finishing position

MAE in places for drivers who finished in each group, all four stages pooled:

{markdown(buckets)}

Mean signed error (predicted minus true position; positive = predicted too far
back):

{markdown(bias)}

![Buckets](../figures/err_buckets.png)

## 4. Classified and not classified drivers

"Not classified" means retired or disqualified in the official result. A car that
stopped before the cutoff is known to have stopped (`retired_flag`); a car still
running at the cutoff stops later.

{markdown(retired)}

![Retired](../figures/err_retired.png)

## 5. Safety car, VSC or red flag after the cutoff

"Yes" if any lap ending after the cutoff was touched by a safety car, VSC or red
flag (including one that was already active at the cutoff). Race-stages with "yes"
per stage: {", ".join(f"{k}: {v}" for k, v in sc_per_stage.items())}.

{markdown(sc_table)}

![Safety car](../figures/err_safety_car.png)

## 6. The 5 worst 2024 races at 50% for GRU (A)

Ranked by GRU (A) MAE (mean of the seeds). The facts are read from the data; they
are possible reasons, not proven causes.

{markdown(worst)}

## 7. Example race: {event}

Chosen by rule: the race with the median pooled GRU (A) MAE of 2024
({event_mae:.2f}). Lines show each driver's predicted rank at the four stages
(mean of the seeds) and the final result.

![Example race](../figures/err_example_race.png)

{markdown(mean_rank.rename(columns=STAGE_NAMES).assign(final=final)
          .sort_values("final").rename_axis("driver"), 1)}
"""
    REPORT_PATH.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
