"""Evaluation metrics, shared by the baselines and the GRU.

Every metric is computed for one race at one stage, then averaged over races, so
every race counts the same.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROBABILITY_CLIP = 1e-6  # smallest probability in the log loss, so log(0) never happens
METRICS = ["mae", "spearman", "win_accuracy", "win_log_loss"]  # order of every table


def ranks_from_scores(scores, tie_break=None):
    """Turn scores into ranks 1..N, where the lowest score gets rank 1 (best).

    Equal scores are ordered by tie_break (lowest first), then by row.
    """
    scores = np.asarray(scores, dtype=float)
    second = np.zeros(len(scores)) if tie_break is None else np.asarray(tie_break)
    order = np.lexsort((second, scores))  # the last key is the main one
    # order[k] is the driver with the k-th lowest score; he gets rank k + 1.
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def softmax(logits):
    """Turn numbers into probabilities that add up to 1."""
    logits = np.asarray(logits, dtype=float)
    exp = np.exp(logits - logits.max())  # subtracting the max avoids overflow
    return exp / exp.sum()


def winner_log_loss(win_prob, final_position):
    """Return -log(probability given to the driver who really won)."""
    # Probability the model gave to the real winner, clipped so log(0) never happens.
    p = np.asarray(win_prob)[np.asarray(final_position) == 1].item()
    return float(-np.log(np.clip(p, PROBABILITY_CLIP, 1.0)))


def score_race(rank, win_prob, final_position):
    """Compute all metrics for one race at one stage. Inputs have length N."""
    rank, final_position = np.asarray(rank), np.asarray(final_position)
    # Check the inputs: a valid ranking 1..N and probabilities that add up to 1.
    assert sorted(rank) == list(range(1, len(rank) + 1)), "ranks must be 1..N"
    assert np.isclose(np.sum(win_prob), 1.0), "probabilities must add up to 1"
    return {
        # average number of places the prediction is wrong
        "mae": float(np.abs(rank - final_position).mean()),
        # 1 = same order, 0 = unrelated, -1 = reversed
        "spearman": float(spearmanr(rank, final_position).statistic),
        # 1 if the driver ranked first really won
        "win_accuracy": float(final_position[rank == 1].item() == 1),
        # -log(probability of the real winner): lower is better
        "win_log_loss": winner_log_loss(win_prob, final_position),
    }


def evaluate(predict, dataset):
    """Score a model on the fixed stages of a dataset, one row per race and stage.

    predict(dataset, index) must return (rank, win_prob) for the drivers of that
    item, in the dataset's driver order.
    """
    # One row per race and stage: ask the model for its prediction, then compare
    # it with the true finishing positions. Every model is scored by this code.
    rows = []
    for index, (i, stage) in enumerate(dataset.fixed):  # items start with these
        rank, win_prob = predict(dataset, index)
        final_position = dataset[index]["y"].numpy()
        race = dataset.races[i]
        rows.append({"year": race.year, "event": race.event, "stage": stage,
                     **score_race(rank, win_prob, final_position)})
    return pd.DataFrame(rows)


def summarise(scores):
    """Average the per-race scores for each stage."""
    # Mean over races for each stage, plus how many races each mean is based on.
    table = scores.groupby("stage")[METRICS].mean()
    table.insert(0, "races", scores.groupby("stage").size())
    return table
