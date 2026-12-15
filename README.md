# Predicting F1 finishing positions from partial races

An Intro to ML final project. A GRU reads every driver's laps up to a moment in a
Formula 1 race (10%, 25%, 50% or 75% of the distance) and predicts the final
finishing order. It is compared with simple baselines: the current race order, the
grid order, a leader-wins probability model and gradient-boosted trees. The model
is trained on the 2022 season, tuned on 2023 and tested once on 2024. The results
and their discussion are in [REPORT.md](REPORT.md).

## Setup

Python 3.12 is needed (the macOS system Python 3.9 is too old for FastF1).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # exact versions are pinned
```

## Data sources

In October 2026 Formula 1 put the timing archive that FastF1 downloads from behind
a paid F1TV account. This project uses free sources only:

| Season | Role | Source |
|---|---|---|
| 2022 | training | FastF1, whose free mirror still holds 2022 (`src/extract.py`) |
| 2023 | validation | OpenF1 API, converted to FastF1's format (`src/extract_openf1.py`) |
| 2024 | test | OpenF1 API, same converter |

Grid positions come from Jolpica (the successor of the Ergast API) in all three
seasons; it is also the source of FastF1's results. Both extractors write the same
files with the same columns, units and meaning. The remaining differences are
listed in [results/source_consistency.md](results/source_consistency.md) and
checked by `tests/test_source_consistency.py`.

`data/raw/`, `cache/` and model weights (`*.pt`) are not in git. A fresh copy of
the repository needs the extraction step once and retrains the models.

## Running everything

```bash
./run_all.sh                  # from scratch, including the downloads
./run_all.sh --skip-extract   # start from the files in data/raw/
```

The script stops at the first error and prints the expected time of each step.
It trains no new settings: the GRU settings are read from
`results/final_config.json` (frozen) and the tree settings from
`results/trees_tuning.csv`. A full run with `--skip-extract` took 374 s on a
laptop and reproduced every file in `results/` and `figures/` byte for byte.

## Running single steps

| Step | Command | Time |
|---|---|---|
| Download 2022 | `python -m src.extract` | about 5 min the first time |
| Download 2023-2024 | `python -m src.extract_openf1` | about 15 min the first time (throttled to stay under OpenF1's rate limit); seconds afterwards |
| Check the safety car mapping on 2022 | `python -m src.check_track_status` | about 25 s |
| Source consistency report | `python -m src.data_report` | seconds |
| Features | `python -m src.preprocess` | seconds |
| Samples and skipped stages | `python -m src.dataset` | seconds |
| Baselines on 2023 | `python -m src.baselines` | about 25 s |
| Train one model | `python -m src.train [flags]` | 1-2 min |
| Show tensor shapes | `python -m src.train --debug` | seconds |
| Tuning rounds (history only) | `python -m src.tune`, `python -m src.tune_final` | about 3 and 10 min |
| RQ3 ablations | `python -m src.ablations --include-a` | about 4 min |
| Check on 2023, then 2024 test | `python -m src.evaluate --check`, `python -m src.evaluate` | about 30 s each |
| Error analysis | `python -m src.error_analysis` | about 35 s |

Training flags: `--features full|no_tyre_pit`, `--seq_len all|10|5`,
`--model gru|lstm`, `--residual`, `--hidden`, `--lambda_win`, `--no_ids`,
`--cutoffs_per_race`, `--weight_decay`, `--dropout`, `--lr`, `--beta_lr`,
`--seed`, `--debug`. Each run writes `results/runs/<run name>/` with the best
weights, its settings, the loss curves and the validation metrics.

## Tests

```bash
python -m pytest -q    # 842 tests, about 30 s
```

They check, among other things, that the two sources give identical columns and
meaning, that no feature uses a lap after the cutoff (by deleting the future and
comparing), that red-flag tyre changes are not counted as pit stops, the tensor
shapes of every batch, and the metrics against hand-computed values.

## Folder layout

```
CLAUDE.md            project rules (leakage, splits, reproducibility)
run_all.sh           rebuilds everything
src/
  config.py          paths, seasons, stages, feature lists, race facts
  extract.py         2022 from FastF1        -> data/raw/
  extract_openf1.py  2023-2024 from OpenF1   -> data/raw/  (uses openf1_api.py)
  race_data.py       loads a race, drops non-starters, pit stop rules
  check_track_status.py, data_report.py      source consistency checks
  preprocess.py      per-lap features, values fitted on 2022 -> data/processed/
  dataset.py         cutoffs, samples, scaling, padding, batches
  model.py           GRURanker and the loss
  train.py           training with early stopping on 2023
  metrics.py         MAE, Spearman, winner accuracy and log loss
  baselines.py       current order, grid, leader-winner, boosted trees
  tune.py, tune_final.py   the two tuning rounds on 2023
  ablations.py       RQ3 runs
  evaluate.py        the one-time 2024 test (RQ1-RQ3)
  error_analysis.py  diagnostic analysis of the 2024 errors
tests/               pytest suite
data/raw/            one laps, results and meta file per race (not in git)
data/processed/      laps.parquet, preprocess.json, data_report.md
results/             every table and report; runs/ holds the training runs
figures/             RQ and error analysis figures
```

## From raw laps to scores: tensor shapes

This is the output of `python -m src.train --debug` with the frozen settings
(seed 0) on one training batch of 4 races, with the path that leads to it.

1. **Raw laps.** `data/raw/<year>_<round>_laps.parquet` has one row per driver and
   lap: lap and sector times, tyres, pit entry and exit, track status, position.
2. **Features.** `src/preprocess.py` turns each row into numbers that use only laps
   finished by then, e.g. lap time divided by the race's median so far, gap to the
   leader, tyre life, safety car flag. One table, one row per driver and lap.
3. **Cutoff.** For stage p the cutoff is the moment the leader completes lap
   ceil(p x scheduled laps). Every driver keeps only the laps that ended by then.
4. **Encoding.** Numeric features are standardised with the 2022 mean and std, the
   tyre compound is one-hot encoded, and driver and team become integer IDs (0 =
   not seen in 2022). One driver becomes a matrix [laps, F] with F = 24.
5. **Batch.** `collate_fn` puts all drivers of the 4 races in one batch and pads the
   shorter sequences with zeros:

```
x_seq             [80, 43, 24]  [B, T, F] laps of every driver, zero-padded
lengths           [80]          [B] number of real laps per driver
packed.data       [1775, 24]    [sum of lengths, F] only the real laps
final state       [2, 80, 64]   [layers, B, H] state after each driver's last lap
hidden            [80, 64]      [B, H] top layer only: summary of the race so far
driver embedding  [80, 4]       [B, E] learned numbers for the driver ID
team embedding    [80, 4]       [B, E] learned numbers for the team ID
static            [80, 3]       [B, S] grid position, laps down, retired
current_rank_norm [80]          [B] current order, 0 = first, 1 = last
joined            [80, 76]      [B, H + (E + E) + S + 1] everything about one driver
score             [80]          [B] one number per driver, lowest = predicted winner
loss 2.281 = mse 0.429 + 0.5 x winner 3.703
47370 trainable parameters
```

- **B = 80** drivers: 4 races of 20 drivers. `race_index` (not shown) says which
  race each driver belongs to, so drivers are only ranked against their own race.
- **T = 43** laps: the longest sequence in this batch. Shorter ones are padded.
- **Packing** removes the padding, so the GRU reads exactly `lengths` laps per
  driver (1775 real laps in total) and the padding cannot change any score.
- **joined** is 64 + 4 + 4 + 3 + 1 = 76 numbers per driver, which a small MLP turns
  into one **score**. Sorting the scores of a race gives the predicted order, and
  softmax(-beta x score) gives each driver's probability of winning.
