"""Four simple baselines that the GRU has to beat, evaluated on 2023.

Run:  python -m src.baselines

Writes results/baselines_val.csv and results/trees_tuning.csv.

(a) current_order    the race ends in the order it has at the cutoff
(b) grid_order       the race ends in the order it started
(c) leader_winner    order of (a), win probability falls with the current rank
(d) boosted_trees    non-sequential model that sees only each driver's last lap

Everything fitted uses 2022 only. The settings of (d) are chosen on 2023, like
those of the GRU. 2024 is not touched here.
"""

from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from src import config
from src.dataset import RaceDataset, current_ranks
from src.metrics import (
    evaluate, ranks_from_scores, softmax, summarise, winner_log_loss,
)

OUTPUT_PATH = config.RESULTS_DIR / "baselines_val.csv"
TREE_EPOCHS = 10    # epochs of random cutoffs used as training data for (d)
FOLDS = 5           # cross-validation over 2022 races, to fit beta

TUNING_PATH = config.RESULTS_DIR / "trees_tuning.csv"
TREE_SIZES = [{"max_depth": 3, "max_leaf_nodes": 8},       # small trees
              {"max_depth": None, "max_leaf_nodes": 31}]   # sklearn default
TREE_GRID = [{**size, "learning_rate": rate, "use_ids": ids}  # 8 settings
             for size, rate, ids in product(TREE_SIZES, [0.03, 0.1], [True, False])]


# --- Orders known at the cutoff -----------------------------------------------------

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
    """(c) P(win) proportional to exp(-alpha * (current_rank - 1)).

    There is one alpha per stage: late in the race the leader is a safer bet.
    """

    def fit(self, train):
        self.alpha = {}
        for stage in config.STAGES:
            items = [k for k, (_, p) in enumerate(train.fixed) if p == stage]
            self.alpha[stage] = fit_sharpness(
                [current_ranks(train.sample(k)) - 1 for k in items],
                [train[k]["y"].numpy() for k in items])
        return self

    def predict(self, dataset, index):
        _, stage = dataset.items[index]
        rank = current_ranks(dataset.sample(index))
        return rank, softmax(-self.alpha[stage] * (rank - 1))


# --- Boosted trees on a snapshot ------------------------------------------------------

def snapshot(item, use_ids=True):
    """Return one row per driver: last lap, static features, driver and team ID.

    These are the inputs of the GRU, but only the last step of each sequence, so
    the model has no history. Shape [drivers, F + S + 2], or F + S without IDs.
    """
    last_lap = np.stack([seq[-1].numpy() for seq in item["x_seq"]])
    if not use_ids:
        return np.concatenate([last_lap, item["static"].numpy()], axis=1)
    ids = np.stack([item["driver_id"].numpy(), item["team_id"].numpy()], axis=1)
    return np.concatenate([last_lap, item["static"].numpy(), ids], axis=1)


def normalised_position(y):
    """Map final positions 1..N to 0..1, as races have 18 to 20 starters."""
    return (y - 1) / (len(y) - 1)


class BoostedTrees:
    """(d) HistGradientBoostingRegressor that predicts the normalised position."""

    def __init__(self, max_depth, max_leaf_nodes, learning_rate, use_ids):
        self.settings = {"max_depth": max_depth, "max_leaf_nodes": max_leaf_nodes,
                         "learning_rate": learning_rate}
        self.use_ids = use_ids
        self.beta = 1.0  # changes only the probabilities, see fit_beta

    def train_model(self, x, target):
        n = x[0].shape[1]
        model = HistGradientBoostingRegressor(
            # the last two columns are the driver and team IDs
            categorical_features=[n - 2, n - 1] if self.use_ids else None,
            early_stopping=False, random_state=config.SEED, **self.settings)
        return model.fit(np.concatenate(x), np.concatenate(target))

    def fit(self, train):
        self.x, self.y, race = [], [], []
        for epoch in range(TREE_EPOCHS):
            train.set_epoch(epoch)  # the cutoffs the GRU sees in this epoch
            for k, (i, _) in enumerate(train.items):
                self.x.append(snapshot(train[k], self.use_ids))
                self.y.append(train[k]["y"].numpy())
                race.append(i)
        train.set_epoch(0)
        self.race = np.array(race)
        self.target = [normalised_position(y) for y in self.y]
        self.model = self.train_model(self.x, self.target)
        return self

    def fit_beta(self):
        """Fit beta on 2022 races that the predicting model has not seen.

        The trees know their own training races too well, which would make the
        winner probabilities far too confident.
        """
        held_out = [None] * len(self.x)
        for fit_items, test_items in GroupKFold(FOLDS).split(self.race, groups=self.race):
            model = self.train_model([self.x[k] for k in fit_items],
                                     [self.target[k] for k in fit_items])
            for k in test_items:
                held_out[k] = model.predict(self.x[k])
        self.beta = fit_sharpness(held_out, self.y)
        return self

    def predict(self, dataset, index):
        score = self.model.predict(snapshot(dataset[index], self.use_ids))
        # the trees can give two drivers the same score: use the current order then
        rank = ranks_from_scores(score, current_ranks(dataset.sample(index)))
        return rank, softmax(-self.beta * score)


def tune_trees(train, val):
    """Try every setting; return the model with the lowest mean 2023 MAE."""
    rows, models = [], []
    for settings in TREE_GRID:
        model = BoostedTrees(**settings).fit(train)
        mae = summarise(evaluate(model.predict, val))["mae"]
        models.append(model)
        rows.append({**settings, **{f"mae_{p:.2f}": mae[p] for p in config.STAGES},
                     "mae_mean": mae.mean()})
    table = pd.DataFrame(rows)
    best = int(table["mae_mean"].idxmin())
    table["chosen"] = table.index == best
    return models[best].fit_beta(), table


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
    trees, tuning = tune_trees(train, val)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    tuning.round(4).to_csv(TUNING_PATH, index=False)
    print("\nTree settings, MAE on 2023 (trees trained on 2022)")
    print(tuning.round(3).to_string(index=False))
    alphas = ", ".join(f"{a:.2f} at {p:.0%}" for p, a in leader.alpha.items())
    print(f"\nfitted on 2022: alpha = {alphas}; beta = {trees.beta:.2f}")

    models = {"current_order": predict_current_order, "grid_order": predict_grid_order,
              "leader_winner": leader.predict, "boosted_trees": trees.predict}
    table = pd.concat({name: summarise(evaluate(predict, val))
                       for name, predict in models.items()}, names=["model"])
    table.round(4).to_csv(OUTPUT_PATH)

    print("\n2023 validation, mean over races")
    print(table.round(3).to_string())
    print("\nSanity checks")
    for text, holds in sanity_checks(table).items():
        print(f"  {'ok  ' if holds else 'FAIL'} {text}")


if __name__ == "__main__":
    main()
