"""Check the statistics of the test evaluation.  Run:  python -m pytest"""

import numpy as np
import pandas as pd

from src import evaluate


def test_bootstrap_interval_contains_the_mean_and_shrinks_with_more_races():
    rng = np.random.default_rng(0)
    few = rng.normal(0.5, 1, 10)
    many = np.tile(few, 10)
    low, high = evaluate.bootstrap_ci(few, np.random.default_rng(1))
    assert low < few.mean() < high
    low2, high2 = evaluate.bootstrap_ci(many, np.random.default_rng(1))
    assert high2 - low2 < high - low


def test_paired_differences_average_the_gru_seeds_first():
    rows = [("GRU (A)", s, "Bahrain", 0.1, mae) for s, mae in [(0, 2.0), (1, 3.0), (2, 4.0)]]
    rows += [("current order", np.nan, "Bahrain", 0.1, 2.5)]
    per_race = pd.DataFrame(rows, columns=["run", "seed", "event", "stage", "mae"])
    diff = evaluate.paired_differences(per_race, "current order")
    assert diff["difference"].tolist() == [0.5]  # mean(2, 3, 4) - 2.5


def test_pooled_value_is_the_mean_of_the_stages_per_seed():
    table = pd.DataFrame({"run": "GRU (A)", "seed": [0, 0, 1, 1], "stage": [0.1, 0.5] * 2,
                          **{c: [1.0, 3.0, 2.0, 4.0] for c in evaluate.COLUMNS}})
    pooled = evaluate.pooled_over_stages(table)
    assert pooled.loc["GRU (A)", ("mae", "mean")] == 2.5      # mean of 2 and 3
    assert np.isclose(pooled.loc["GRU (A)", ("mae", "std")], np.std([2, 3], ddof=1))
