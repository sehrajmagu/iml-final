"""Check the samples and batches.  Run:  python -m pytest"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src import config, dataset
from src.dataset import RaceDataset, build_sample, collate_fn, cutoff_lap, cutoff_time
from src.race_data import load_race

pytestmark = pytest.mark.skipif(
    not dataset.LAPS_PATH.exists(), reason="run python -m src.preprocess first")

SPLITS = list(config.SPLITS)


@pytest.fixture(scope="module")
def data():
    return {split: RaceDataset(split) for split in SPLITS}


def raw_laps(race, cutoff):
    """The completed laps known at the cutoff, straight from the raw files."""
    laps, _, _ = load_race(race.year, race.round)
    return laps[(laps["Time"] <= cutoff) & laps["Position"].notna()]


# --- Cutoff ---------------------------------------------------------------------

@pytest.mark.parametrize("split", SPLITS)
def test_cutoff_is_when_the_first_car_completes_the_lap(data, split):
    for race in data[split].races:
        laps, _, _ = load_race(race.year, race.round)
        laps = laps[laps["Position"].notna()]
        for p in config.STAGES:
            on_lap = laps[laps["LapNumber"] == cutoff_lap(race, p)]
            expected = None if on_lap.empty else on_lap["Time"].min()
            assert cutoff_time(race, p) == expected


def test_only_unreached_stages_are_skipped(data):
    skipped = [(s["year"], s["event"], s["stage"])
               for split in SPLITS for s in data[split].skipped]
    assert skipped == [(2022, "Japanese Grand Prix", 0.75)]


@pytest.mark.parametrize("split", SPLITS)
def test_no_lap_after_the_cutoff(data, split):
    """Compare every sample with the raw files: nothing later, nothing missing."""
    for index, (i, p) in enumerate(data[split].items):
        race = data[split].races[i]
        sample = data[split].sample(index)
        raw = raw_laps(race, sample["cutoff"])
        assert raw["LapNumber"].max() == cutoff_lap(race, p)
        counts = raw.groupby("Driver").size()
        for code, laps in zip(sample["static"]["driver_code"], sample["sequences"]):
            assert (laps["lap_end"] <= sample["cutoff"]).all()
            assert len(laps) == counts.get(code, 0)


def test_changing_the_future_does_not_change_a_sample(data):
    """Scramble everything after the cutoff: the sample must stay the same."""
    for race in data["val"].races:
        cutoff = cutoff_time(race, 0.5)
        before = build_sample(race, cutoff)
        laps = race.laps.copy()
        later = laps["lap_end"] > cutoff
        laps.loc[later, ["track_position", "gap_to_leader", "lap_time_rel"]] = 99.0
        changed = dataset.Race(race.year, race.round, race.event, race.scheduled_laps,
                               laps, race.drivers)
        after = build_sample(changed, cutoff)
        assert before["static"].equals(after["static"])
        assert all(a.equals(b) for a, b in zip(before["sequences"], after["sequences"]))


# --- Contents of a sample ---------------------------------------------------------

@pytest.mark.parametrize("split", SPLITS)
def test_position_at_cutoff_is_that_of_the_last_kept_lap(data, split):
    for index, (i, _) in enumerate(data[split].items):
        sample = data[split].sample(index)
        raw = raw_laps(data[split].races[i], sample["cutoff"])
        last = raw.sort_values("LapNumber").groupby("Driver")["Position"].last()
        for row, laps in zip(sample["static"].itertuples(), sample["sequences"]):
            if len(laps):
                assert row.position_at_cutoff == laps["track_position"].iloc[-1]
                assert row.position_at_cutoff == last[row.driver_code]
            else:
                assert row.position_at_cutoff == row.grid_position


def test_every_starter_is_present_with_the_right_label(data):
    for split in SPLITS:
        for index, (i, _) in enumerate(data[split].items):
            race = data[split].races[i]
            _, results, _ = load_race(race.year, race.round)
            label = results.set_index("Abbreviation")["Position"]
            static = data[split].sample(index)["static"].set_index("driver_code")
            assert set(static.index) == set(label.index)
            assert (static["final_position"] == label[static.index]).all()


def test_retired_drivers(data):
    """Bahrain 2023: Leclerc stopped after 39 laps, Piastri after 13."""
    race = data["val"].races[0]
    at = {p: build_sample(race, cutoff_time(race, p))["static"].set_index("driver_code")
          for p in config.STAGES}
    assert at[0.25]["retired_flag"].sum() == 0                  # lap 15
    assert at[0.50]["retired_flag"].to_dict()["PIA"] == 1       # lap 29
    assert at[0.50]["retired_flag"].to_dict()["LEC"] == 0
    assert at[0.75]["retired_flag"].to_dict()["LEC"] == 1       # lap 43
    assert at[0.50]["laps_down"].to_dict()["PIA"] == 29 - 13


def test_driver_without_a_lap_gets_one_zero_step(data):
    """Monaco 2024: four cars crashed on lap 1."""
    test = data["test"]
    index = next(k for k, (i, p) in enumerate(test.items)
                 if test.races[i].event == "Monaco Grand Prix" and p == 0.25)
    static = test.sample(index)["static"]
    empty = [k for k, s in enumerate(test.sample(index)["sequences"]) if s.empty]
    assert set(static.loc[empty, "driver_code"]) == {"PER", "MAG", "HUL", "OCO"}
    assert (static.loc[empty, "retired_flag"] == 1).all()
    for k in empty:
        assert test[index]["x_seq"][k].shape[0] == 1
        assert (test[index]["x_seq"][k] == 0).all()


def test_seq_len_keeps_the_last_laps(data):
    race = data["val"].races[0]
    cutoff = cutoff_time(race, 0.5)
    full, short = build_sample(race, cutoff), build_sample(race, cutoff, seq_len=5)
    for a, b in zip(full["sequences"], short["sequences"]):
        assert len(b) == min(5, len(a)) and b.equals(a.tail(5))
    assert full["static"].equals(short["static"])  # laps_down still uses all laps


# --- Tyre and pit ablation -----------------------------------------------------------

def test_ablation_removes_all_seven_tyre_and_pit_columns(data):
    assert set(config.TYRE_PIT_FEATURES) == {
        "compound", "tyre_life", "tyre_missing", "pit_in_lap", "pit_out_lap",
        "pit_stops", "stint_number"}
    full, reduced = data["val"], RaceDataset("val", use_tyre_pit=False)
    names = full.preprocess.feature_names(True)
    kept = full.preprocess.feature_names(False)

    removed = set(names) - set(kept)
    compounds = {n for n in names if n.startswith("compound_")}
    assert removed == compounds | (set(config.TYRE_PIT_FEATURES) - {"compound"})
    assert not any(n.startswith(("compound", "tyre", "pit", "stint")) for n in kept)
    for frame in reduced.sample(0)["sequences"]:
        assert not set(frame.columns) & {*config.TYRE_PIT_FEATURES, "compound_name"}

    # The other columns are unchanged.
    columns = [names.index(n) for n in kept]
    for a, b in zip(full[2]["x_seq"], reduced[2]["x_seq"]):
        assert b.shape[1] == len(kept) and torch.equal(a[:, columns], b)
    assert torch.equal(full[2]["static"], reduced[2]["static"])


# --- Preprocessor and dataset ------------------------------------------------------------

def test_unknown_drivers_get_id_0(data):
    """Piastri, Sargeant and Lawson did not race in 2022."""
    static = data["val"].sample(0)["static"].set_index("driver_code")
    assert static.loc["PIA", "driver_id"] == 0 and static.loc["VER", "driver_id"] > 0
    pre = data["val"].preprocess
    for split in SPLITS:
        for item in data[split]:
            assert 0 <= item["driver_id"].min() and item["driver_id"].max() < pre.num_drivers
            assert 0 < item["team_id"].min() and item["team_id"].max() < pre.num_teams


def test_number_of_items(data):
    n_train, n_val, n_test = (len(data[s].races) for s in SPLITS)
    assert len(data["train"]) == n_train * 8 - 1  # Japan 2022 has no 75% stage
    assert len(data["val"]) == n_val * 4 and len(data["test"]) == n_test * 4
    assert {p for _, p in data["val"].items} == set(config.STAGES)


def test_random_cutoffs_change_by_epoch_and_are_reproducible():
    train, again = RaceDataset("train"), RaceDataset("train")
    first = list(train.items)
    train.set_epoch(1)
    assert train.items != first
    again.set_epoch(1)
    assert train.items == again.items
    low, high = config.RANDOM_CUTOFF_RANGE
    for i, p in train.items:
        assert cutoff_time(train.races[i], p) is not None and low <= p <= high


# --- Shapes ---------------------------------------------------------------------------------

@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("use_tyre_pit", [True, False])
def test_batch_shapes(split, use_tyre_pit):
    data = RaceDataset(split, use_tyre_pit=use_tyre_pit)
    features = len(data.preprocess.feature_names(use_tyre_pit))
    start = 0
    for batch in DataLoader(data, batch_size=2, collate_fn=collate_fn):
        items = data.items[start:start + 2]
        start += 2
        b = sum(len(data.races[i].drivers) for i, _ in items)
        t = int(batch["lengths"].max())
        assert batch["x_seq"].shape == (b, t, features)
        assert batch["static"].shape == (b, len(config.STATIC_FEATURES))
        for name in ("lengths", "driver_id", "team_id", "current_rank_norm", "y",
                     "race_index"):
            assert batch[name].shape == (b,)
        assert batch["lengths"].min() >= 1
        assert batch["race_index"].unique().tolist() == list(range(len(items)))
        assert torch.isfinite(batch["x_seq"]).all() and torch.isfinite(batch["static"]).all()
        # everything after a driver's last lap is padding
        padding = torch.arange(t)[None, :] >= batch["lengths"][:, None]
        assert (batch["x_seq"][padding] == 0).all()


def test_each_race_keeps_its_own_labels():
    """Within a race, the labels are the positions 1 to the number of starters."""
    batch = next(iter(DataLoader(RaceDataset("val"), batch_size=2, collate_fn=collate_fn)))
    for race in batch["race_index"].unique():
        y = np.sort(batch["y"][batch["race_index"] == race].numpy())
        assert y.tolist() == list(range(1, len(y) + 1))
