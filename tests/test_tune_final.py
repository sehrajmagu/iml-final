"""Check the rule that picks the final setting.  Run:  python -m pytest"""

import pandas as pd

from src import tune_final


def pick(**mae):
    """Give every setting MAE 3.0 except those named by their key below."""
    grid = tune_final.settings()
    names = {"ids64": "ids, hidden 64, lambda 1", "noids64": "no ids, hidden 64, lambda 1",
             "noids32": "no ids, hidden 32, lambda 1", "ids32": "ids, hidden 32, lambda 1",
             "noids32b": "no ids, hidden 32, lambda 0.5", "ref": tune_final.REFERENCE}
    values = pd.Series(3.0, index=list(grid))
    for key, value in mae.items():
        values[names[key]] = value
    summary = pd.DataFrame({("mae_mean", "mean"): values})
    return tune_final.choose(summary, grid)[0]


def test_grid_has_8_settings_and_a_reference():
    assert len(tune_final.settings()) == 9


def test_a_clear_winner_is_chosen_even_if_complex():
    assert pick(ids64=2.30, noids32=2.33) == "ids, hidden 64, lambda 1"


def test_ties_go_to_the_simpler_setting():
    assert pick(ids64=2.30, noids64=2.31) == "no ids, hidden 64, lambda 1"
    assert pick(ids32=2.30, noids64=2.31) == "no ids, hidden 64, lambda 1"  # IDs first
    assert pick(noids64=2.30, noids32=2.31) == "no ids, hidden 32, lambda 1"
    assert pick(noids32=2.31, noids32b=2.30) == "no ids, hidden 32, lambda 0.5"


def test_the_reference_is_never_chosen():
    assert pick(ref=2.0, noids32=2.5) == "no ids, hidden 32, lambda 1"
