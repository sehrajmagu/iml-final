"""Check the metrics and baselines.  Run:  python -m pytest"""

import numpy as np
import pandas as pd
import pytest

from src import baselines, config, dataset, metrics
from src.dataset import RaceDataset

needs_data = pytest.mark.skipif(
    not dataset.LAPS_PATH.exists(), reason="run python -m src.preprocess first")


# --- Metrics, with answers worked out by hand ------------------------------------

def test_perfect_prediction():
    score = metrics.score_race([1, 2, 3], [1.0, 0.0, 0.0], [1, 2, 3])
    assert score == {"mae": 0, "spearman": pytest.approx(1), "win_accuracy": 1,
                     "win_log_loss": 0}


def test_reversed_prediction():
    score = metrics.score_race([3, 2, 1], [0.2, 0.3, 0.5], [1, 2, 3])
    assert score["mae"] == pytest.approx(4 / 3)       # errors 2, 0, 2
    assert score["spearman"] == pytest.approx(-1)
    assert score["win_accuracy"] == 0
    assert score["win_log_loss"] == pytest.approx(-np.log(0.2))


def test_log_loss_is_clipped():
    assert metrics.winner_log_loss([0.0, 1.0], [1, 2]) == pytest.approx(-np.log(1e-6))


def test_ranks_from_scores():
    assert metrics.ranks_from_scores([0.3, 0.1, 0.2]).tolist() == [3, 1, 2]
    assert metrics.ranks_from_scores([0.5, 0.5], tie_break=[2, 1]).tolist() == [2, 1]


def test_averages_count_every_race_once():
    scores = pd.DataFrame({"stage": [0.1, 0.1, 0.5], "mae": [1.0, 3.0, 5.0],
                           "spearman": 0.0, "win_accuracy": 0.0, "win_log_loss": 0.0})
    table = metrics.summarise(scores)
    assert table["mae"].tolist() == [2.0, 5.0] and table["races"].tolist() == [2, 1]


# --- Baselines ----------------------------------------------------------------------

def test_current_order_rule():
    """Laps first, then position; a retired car goes last even with more laps."""
    static = pd.DataFrame({
        "retired_flag": [1, 0, 0, 0], "laps_down": [4, 9, 1, 1],
        "position_at_cutoff": [1.0, 2.0, 4.0, 3.0]})
    laps = [pd.DataFrame({"lap_end": [1.0]})] * 4
    ranks = baselines.current_ranks({"static": static, "sequences": laps})
    assert ranks.tolist() == [4, 3, 2, 1]


def test_fit_sharpness_finds_the_best_value():
    """The better score wins 3 of 4 times: the best probability is 0.75."""
    scores = [np.array([0.0, 1.0])] * 4
    labels = [np.array([1, 2])] * 3 + [np.array([2, 1])]
    k = baselines.fit_sharpness(scores, labels)
    assert metrics.softmax(-k * scores[0])[0] == pytest.approx(0.75, abs=1e-3)


@needs_data
def test_evaluation_uses_exactly_the_dataset_items():
    val = RaceDataset("val")
    scores = metrics.evaluate(baselines.predict_current_order, val)
    expected = [(val.races[i].event, p) for i, p in val.items]
    assert list(zip(scores["event"], scores["stage"])) == expected


@needs_data
def test_leader_is_first_and_retired_cars_are_last():
    val = RaceDataset("val")
    for k in range(len(val)):
        sample = val.sample(k)
        static, rank = sample["static"], baselines.current_ranks(sample)
        assert static["laps_down"][rank == 1].item() == 0
        retired = (static["retired_flag"] == 1).to_numpy()
        if retired.any():
            assert rank[retired].min() > rank[~retired].max()


@needs_data
def test_leader_winner_ranks_like_current_order():
    val = RaceDataset("val")
    model = baselines.LeaderWinner()
    model.alpha = dict.fromkeys(config.STAGES, 0.7)
    for k in range(len(val)):
        rank, prob = model.predict(val, k)
        assert (rank == baselines.predict_current_order(val, k)[0]).all()
        assert prob.argmax() == (rank == 1).argmax() and prob.sum() == pytest.approx(1)


@needs_data
def test_snapshot_is_the_last_step_of_the_sequence():
    val = RaceDataset("val")
    item = val[0]
    rows = baselines.snapshot(item)
    features = len(val.preprocess.feature_names())
    assert rows.shape == (20, features + len(config.STATIC_FEATURES) + 2)
    assert (rows[3, :features] == item["x_seq"][3][-1].numpy()).all()
    assert (baselines.snapshot(item, use_ids=False) == rows[:, :-2]).all()
