"""Four simple baselines that the GRU has to beat, evaluated on 2023.

Run:  python -m src.baselines       (writes results/baselines_val.csv)

(a) current_order    the race ends in the order it has at the cutoff
(b) grid_order       the race ends in the order it started
(c) leader_winner    order of (a), win probability falls with the current rank
(d) boosted_trees    non-sequential model that sees only each driver's last lap

Everything fitted uses 2022 only. 2024 is not touched here.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from src import config
from src.dataset import RaceDataset
from src.metrics import (
    evaluate, ranks_from_scores, softmax, summarise, winner_log_loss,
)

OUTPUT_PATH = config.RESULTS_DIR / "baselines_val.csv"
TREE_EPOCHS = 10    # epochs of random cutoffs used as training data for (d)
FOLDS = 5           # cross-validation over 2022 races, to fit beta


# --- Orders known at the cutoff -----------------------------------------------------

def current_ranks(sample):
    """Rank by laps completed, then by position. Retired drivers go to the back."""
    static = sample["static"]
    order = static.assign(
        # only to separate cars with the same laps and the same position
        last_end=[s["lap_end"].max() if len(s) else np.inf for s in sample["sequences"]]
    ).sort_values(["retired_flag", "laps_down", "position_at_cutoff", "last_end"],
                  kind="stable").index
    ranks = np.empty(len(static), dtype=int)
    ranks[order] = np.arange(1, len(static) + 1)
    return ranks


def certain(rank):
    """Give probability 1 to the driver ranked first."""
    return (np.asarray(rank) == 1).astype(float)


def predict_current_order(dataset, index):
    rank = current_ranks(dataset.sample(index))
    return rank, certain(rank)


def predict_grid_order(dataset, index):
    rank = ranks_from_scores(dataset.sample(index)["static"]["grid_position"])
    return rank, certain(rank)


def fit_sharpness(scores, labels):
    """Return k > 0 that minimises the mean winner log loss of softmax(-k * score).

    scores, labels: one array per race item. A large k means trusting the best
    score more. Used for alpha (c) and beta (d).
    """
    def loss(log_k):
        return np.mean([winner_log_loss(softmax(-np.exp(log_k) * s), y)
                        for s, y in zip(scores, labels)])
    return float(np.exp(minimize_scalar(loss, bounds=(-5, 7), method="bounded").x))


class LeaderWinner:
    """(c) P(win) proportional to exp(-alpha * (current_rank - 1))."""

    def fit(self, train):
        ranks = [current_ranks(train.sample(k)) - 1 for k in range(len(train))]
        self.alpha = fit_sharpness(ranks, [train[k]["y"].numpy() for k in range(len(train))])
        return self

    def predict(self, dataset, index):
        rank = current_ranks(dataset.sample(index))
        return rank, softmax(-self.alpha * (rank - 1))


# --- Boosted trees on a snapshot ------------------------------------------------------

def snapshot(item):
    """Return one row per driver: last lap, static features, driver and team ID.

    These are the inputs of the GRU, but only the last step of each sequence, so
    the model has no history. Shape [drivers, F + S + 2].
    """
    last_lap = np.stack([seq[-1].numpy() for seq in item["x_seq"]])
    ids = np.stack([item["driver_id"].numpy(), item["team_id"].numpy()], axis=1)
    return np.concatenate([last_lap, item["static"].numpy(), ids], axis=1)


def normalised_position(y):
    """Map final positions 1..N to 0..1, as races have 18 to 20 starters."""
    return (y - 1) / (len(y) - 1)


class BoostedTrees:
    """(d) HistGradientBoostingRegressor that predicts the normalised position."""

    def new_model(self, n_columns):
        return HistGradientBoostingRegressor(
            categorical_features=[n_columns - 2, n_columns - 1],  # the two IDs
            early_stopping=False, random_state=config.SEED)

    def fit(self, train):
        x, y, race = [], [], []
        for epoch in range(TREE_EPOCHS):
            train.set_epoch(epoch)  # the cutoffs the GRU sees in this epoch
            for k, (i, _) in enumerate(train.items):
                x.append(snapshot(train[k]))
                y.append(train[k]["y"].numpy())
                race.append(i)
        train.set_epoch(0)
        target = [normalised_position(v) for v in y]
        n_columns = x[0].shape[1]
        race = np.array(race)

        # beta: the trees know their own training races too well, so predict every
        # 2022 race with a model that has not seen it, and fit beta on those.
        held_out = [None] * len(x)
        for fit_items, test_items in GroupKFold(FOLDS).split(race, groups=race):
            model = self.new_model(n_columns).fit(
                np.concatenate([x[k] for k in fit_items]),
                np.concatenate([target[k] for k in fit_items]))
            for k in test_items:
                held_out[k] = model.predict(x[k])
        self.beta = fit_sharpness(held_out, y)

        self.model = self.new_model(n_columns).fit(np.concatenate(x), np.concatenate(target))
        self.n_rows = sum(map(len, x))
        return self

    def predict(self, dataset, index):
        score = self.model.predict(snapshot(dataset[index]))
        # the trees can give two drivers the same score: use the current order then
        rank = ranks_from_scores(score, current_ranks(dataset.sample(index)))
        return rank, softmax(-self.beta * score)


# --- Evaluation ----------------------------------------------------------------------

def sanity_checks(table):
    """Return the expected relations and whether they hold."""
    mae = table["mae"]
    checks = {
        f"current order beats grid at {p:.0%}":
            mae["current_order", p] < mae["grid_order", p] for p in (0.50, 0.75)}
    for name in ("current_order", "boosted_trees"):
        checks[f"MAE of {name} falls at every stage"] = bool(
            mae[name].sort_index().is_monotonic_decreasing)
    return checks


def main():
    train, val = RaceDataset("train"), RaceDataset("val")
    leader = LeaderWinner().fit(train)
    trees = BoostedTrees().fit(train)
    print(f"fitted on 2022: alpha = {leader.alpha:.3f}, beta = {trees.beta:.2f}, "
          f"trees trained on {trees.n_rows} driver snapshots")

    models = {"current_order": predict_current_order, "grid_order": predict_grid_order,
              "leader_winner": leader.predict, "boosted_trees": trees.predict}
    table = pd.concat({name: summarise(evaluate(predict, val))
                       for name, predict in models.items()}, names=["model"])
    config.RESULTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(OUTPUT_PATH)

    print("\n2023 validation, mean over races")
    print(table.round(3).to_string())
    print("\nSanity checks")
    for text, holds in sanity_checks(table).items():
        print(f"  {'ok  ' if holds else 'FAIL'} {text}")


if __name__ == "__main__":
    main()
