"""Build model inputs: one item is one race, cut off at one moment.

Run:  python -m src.dataset     (prints the tensor shapes of one batch)

Steps, from table to tensors:
    load_races     processed laps table     -> one Race object per Grand Prix
    cutoff_time    race and p               -> the moment in seconds
    build_sample   race and cutoff          -> laps known at that moment, per driver
    Preprocessor   readable values          -> scaled numbers and integer IDs
    RaceDataset    chooses the races and cutoffs
    collate_fn     several races            -> one padded batch
"""

import json
from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src import config

LAPS_PATH = config.PROCESSED_DIR / "laps.parquet"
FITTED_PATH = config.PROCESSED_DIR / "preprocess.json"
SKIPPED_PATH = config.RESULTS_DIR / "skipped_stages.csv"

# A driver counts as retired once the leader has completed this many laps since
# the driver's last one. A car that is only being lapped reaches 2 (2022 data).
RETIRED_AFTER_LEADER_LAPS = 3


# --- Races and cutoffs -----------------------------------------------------------

@dataclass
class Race:
    """One Grand Prix from the processed table."""
    year: int
    round: int
    event: str
    scheduled_laps: int
    laps: pd.DataFrame      # completed laps only, by driver and lap
    drivers: pd.DataFrame   # one row per starter: driver, team, grid, final position


def load_races(years):
    """Return the races of some seasons. Non-starters were dropped earlier."""
    table = pd.read_parquet(LAPS_PATH)
    table = table[table["year"].isin(years)]
    races = []
    for (year, rnd), laps in table.groupby(["year", "round"]):
        # Take the drivers before removing unfinished laps, so that a car that
        # crashed on lap 1 is still in the race.
        drivers = laps.drop_duplicates("driver_code")[
            ["driver_code", "driver", "team", "grid_position", config.TARGET]]
        # An unfinished lap has an assumed end time and no position: leave it out.
        completed = laps[laps["lap_completed"]]
        races.append(Race(year, rnd, laps["event"].iloc[0],
                          int(laps["scheduled_laps"].iloc[0]),
                          completed.reset_index(drop=True),
                          drivers.reset_index(drop=True)))
    return races


def cutoff_lap(race, p):
    """Return the lap that the leader must complete for stage p."""
    return ceil(p * race.scheduled_laps)


def cutoff_time(race, p):
    """Return when the leader completes the cutoff lap, or None if nobody does."""
    ends = race.laps.loc[race.laps["lap_number"] == cutoff_lap(race, p), "lap_end"]
    return None if ends.empty else float(ends.min())


# --- One sample --------------------------------------------------------------------

def sequence_features(use_tyre_pit=True):
    """Return the per-lap columns: (numeric, binary, whether compound is used)."""
    removed = set() if use_tyre_pit else set(config.TYRE_PIT_FEATURES)
    numeric = [f for f in config.NUMERIC_FEATURES
               if f not in config.STATIC_FEATURES and f not in removed]
    binary = [f for f in config.BINARY_FEATURES if f not in removed]
    return numeric, binary, "compound" not in removed


def build_sample(race, cutoff, seq_len=None, use_tyre_pit=True):
    """Return what is known about every starter at the cutoff, in readable units.

    sequences: one DataFrame per driver with the laps that ended by the cutoff
               (only the last seq_len laps if given). It can be empty.
    static:    one row per driver, in the same order, with the static features,
               the label final_position and, for checks and baselines only,
               position_at_cutoff.
    """
    known = race.laps[race.laps["lap_end"] <= cutoff]
    leader_ends = known.groupby("lap_number")["lap_end"].min()
    numeric, binary, use_compound = sequence_features(use_tyre_pit)
    columns = numeric + binary + (["compound_name"] if use_compound else [])

    by_driver = dict(tuple(known.groupby("driver_code")))
    sequences, rows = [], []
    for driver in race.drivers.itertuples():
        laps = by_driver.get(driver.driver_code, known.iloc[:0])
        last_end = laps["lap_end"].max() if len(laps) else -np.inf
        # How many laps has the leader finished since this driver's last one?
        leader_laps_since = int((leader_ends > last_end).sum())
        rows.append({
            "driver_code": driver.driver_code,
            "driver_id": driver.driver,
            "team_id": driver.team,
            "grid_position": driver.grid_position,
            "laps_down": len(leader_ends) - len(laps),
            "retired_flag": int(leader_laps_since >= RETIRED_AFTER_LEADER_LAPS),
            "position_at_cutoff": (laps["track_position"].iloc[-1] if len(laps)
                                   else driver.grid_position),
            "final_position": getattr(driver, config.TARGET),
        })
        kept = laps if seq_len is None else laps.tail(seq_len)
        sequences.append(kept[["lap_number", "lap_end", *columns]])
    return {"sequences": sequences, "static": pd.DataFrame(rows),
            "cutoff": cutoff, "use_tyre_pit": use_tyre_pit}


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


class Preprocessor:
    """Turn a readable sample into tensors, using only values fitted on 2022."""

    def __init__(self, path=FITTED_PATH):
        fitted = json.loads(path.read_text())
        self.mean, self.std = fitted["mean"], fitted["std"]
        self.vocabulary = fitted["vocabulary"]
        self.compounds = list(self.vocabulary["compound"])  # one column each
        # Sizes for the embedding layers: all 2022 IDs plus 0 for unknown (UNK).
        self.num_drivers = len(self.vocabulary["driver"]) + 1
        self.num_teams = len(self.vocabulary["team"]) + 1

    def feature_names(self, use_tyre_pit=True):
        """Return the names of the F columns of x_seq, in order."""
        numeric, binary, use_compound = sequence_features(use_tyre_pit)
        one_hot = [f"compound_{c}" for c in self.compounds] if use_compound else []
        return numeric + binary + one_hot

    def standardise(self, values, names):
        """Subtract the 2022 mean and divide by the 2022 std, per column."""
        mean = np.array([self.mean[n] for n in names])
        std = np.array([self.std[n] for n in names])
        return (values - mean) / std

    def encode_laps(self, laps, use_tyre_pit):
        """Turn one driver's laps into an array [number of laps, F]."""
        numeric, binary, use_compound = sequence_features(use_tyre_pit)
        if laps.empty:  # no completed lap yet: one step of zeros, so length >= 1
            return np.zeros((1, len(self.feature_names(use_tyre_pit))))
        parts = [self.standardise(laps[numeric].to_numpy(float), numeric),
                 laps[binary].to_numpy(float)]
        if use_compound:  # one-hot: a 1 in the column of the fitted tyre
            names = laps["compound_name"].to_numpy()
            parts.append(np.stack([names == c for c in self.compounds], axis=1))
        return np.concatenate(parts, axis=1)

    def __call__(self, sample):
        static = sample["static"]
        grid = self.standardise(static[["grid_position"]].to_numpy(float),
                                ["grid_position"])[:, 0]
        # log(1 + x) shrinks the huge values of cars that retired long ago. It
        # needs no fitted value.
        laps_down = np.log1p(static["laps_down"].to_numpy(float))
        static_array = np.stack(
            [grid, laps_down, static["retired_flag"].to_numpy(float)], axis=1)
        return {
            "x_seq": [torch.tensor(self.encode_laps(s, sample["use_tyre_pit"]),
                                   dtype=torch.float32) for s in sample["sequences"]],
            "driver_id": torch.tensor(static["driver_id"].to_numpy(), dtype=torch.long),
            "team_id": torch.tensor(static["team_id"].to_numpy(), dtype=torch.long),
            "static": torch.tensor(static_array, dtype=torch.float32),
            # current order as 0 (first) .. 1 (last), on the same scale as the target
            "current_rank_norm": torch.tensor(
                (current_ranks(sample) - 1) / (len(static) - 1), dtype=torch.float32),
            "y": torch.tensor(static["final_position"].to_numpy(), dtype=torch.float32),
        }


# --- Dataset and batches -------------------------------------------------------------

class RaceDataset(Dataset):
    """One item = all starters of one race at one cutoff.

    Validation and test use exactly the fixed stages. Training adds random
    cutoffs; call set_epoch(epoch) before every epoch to draw new ones.
    """

    def __init__(self, split, seq_len=None, use_tyre_pit=True, seed=config.SEED,
                 cutoffs_per_race=config.RANDOM_CUTOFFS_PER_RACE):
        self.split, self.seq_len, self.use_tyre_pit = split, seq_len, use_tyre_pit
        self.seed, self.cutoffs_per_race = seed, cutoffs_per_race
        self.races = load_races(config.SPLITS[split])
        self.preprocess = Preprocessor()
        self.cache = {}  # (race number, cutoff) -> encoded sample

        self.fixed, self.skipped = [], []
        for i, race in enumerate(self.races):
            for p in config.STAGES:
                if cutoff_time(race, p) is not None:
                    self.fixed.append((i, p))
                else:
                    self.skipped.append({
                        "split": split, "year": race.year, "event": race.event,
                        "stage": p, "cutoff_lap": cutoff_lap(race, p),
                        "laps_run": int(race.laps["lap_number"].max())})
        for s in self.skipped:
            print(f"skipped: {s['event']} {s['year']} at {s['stage']:.0%}: leader "
                  f"completed {s['laps_run']} laps, needs {s['cutoff_lap']}")
        self.set_epoch(0)

    def set_epoch(self, epoch):
        """Choose the (race, p) items. The same seed and epoch give the same items."""
        self.items = list(self.fixed)
        if self.split == "train":
            rng = np.random.default_rng([self.seed, epoch])
            for i, race in enumerate(self.races):
                drawn = 0
                while drawn < self.cutoffs_per_race:
                    p = rng.uniform(*config.RANDOM_CUTOFF_RANGE)
                    if cutoff_time(race, p) is not None:  # otherwise draw again
                        self.items.append((i, p))
                        drawn += 1

    def __len__(self):
        return len(self.items)

    def sample(self, index):
        """Return item `index` in readable units, for checks and baselines."""
        i, p = self.items[index]
        race = self.races[i]
        return build_sample(race, cutoff_time(race, p), self.seq_len, self.use_tyre_pit)

    def __getitem__(self, index):
        i, p = self.items[index]
        key = (i, cutoff_time(self.races[i], p))
        if key not in self.cache:
            self.cache[key] = self.preprocess(self.sample(index))
        return self.cache[key]


def collate_fn(items):
    """Join several races into one batch. B = total number of drivers in them."""
    sequences = [seq for item in items for seq in item["x_seq"]]  # B tensors [laps, F]
    sizes = torch.tensor([len(item["y"]) for item in items])      # drivers per race
    return {
        # Zeros are added after the last lap of the shorter sequences, so that the
        # batch fits in one tensor [B, T, F]. The model packs the sequences using
        # `lengths`, so the GRU never reads these zeros.
        "x_seq": pad_sequence(sequences, batch_first=True),        # [B, T, F]
        "lengths": torch.tensor([len(seq) for seq in sequences]),  # [B]
        "driver_id": torch.cat([item["driver_id"] for item in items]),  # [B]
        "team_id": torch.cat([item["team_id"] for item in items]),      # [B]
        "static": torch.cat([item["static"] for item in items]),        # [B, S]
        "current_rank_norm": torch.cat(
            [item["current_rank_norm"] for item in items]),              # [B]
        "y": torch.cat([item["y"] for item in items]),                  # [B]
        # which race each driver belongs to: 0, 0, ..., 1, 1, ...
        "race_index": torch.repeat_interleave(torch.arange(len(items)), sizes),  # [B]
    }


def main():
    datasets = {split: RaceDataset(split) for split in config.SPLITS}
    for split, data in datasets.items():
        print(f"{split}: {len(data.races)} races, {len(data)} items per epoch")
    skipped = pd.DataFrame([s for d in datasets.values() for s in d.skipped])
    config.RESULTS_DIR.mkdir(exist_ok=True)
    skipped.to_csv(SKIPPED_PATH, index=False)

    data = datasets["val"]
    # The first two validation races at the 50% stage.
    chosen = [k for k, (_, p) in enumerate(data.items) if p == 0.50][:2]
    batch = collate_fn([data[k] for k in chosen])
    print("\nOne batch of 2 races:")
    for i, p in (data.items[k] for k in chosen):
        race = data.races[i]
        print(f"  {race.event} {race.year} at {p:.0%}, cutoff lap {cutoff_lap(race, p)}, "
              f"{len(race.drivers)} drivers")
    for name, tensor in batch.items():
        print(f"  {name:<18}{str(list(tensor.shape)):<14}{tensor.dtype}")
    print("  lengths:   ", batch["lengths"].tolist())
    print("  race_index:", batch["race_index"].tolist())
    for flag in (True, False):
        names = data.preprocess.feature_names(flag)
        print(f"\nF with use_tyre_pit={flag}: {len(names)}\n  {', '.join(names)}")
    print(f"S: {len(config.STATIC_FEATURES)}\n  {', '.join(config.STATIC_FEATURES)}")


if __name__ == "__main__":
    main()
