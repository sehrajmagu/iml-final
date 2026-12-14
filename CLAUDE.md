# F1 finishing-position prediction (Intro to ML final project)

Predict Formula 1 finishing positions from partial lap sequences with a
sequential model (GRU), using lap data for the 2022-2024 Grand Prix races.

Split by season: train on 2022, validate on 2023, test on 2024.

## Project rules

### Data sources
- 2022 comes from FastF1 (`src/extract.py`). Keep it as is.
- 2023 and 2024 come from the free OpenF1 API (`src/extract_openf1.py`), because
  F1 put FastF1's timing archive behind a paid F1TV account in October 2026.
- Both write the same files with the same columns, units and meaning. The source
  is recorded in the meta files and the extraction log, never as a feature.
- Known differences in definition are listed in `results/source_consistency.md`.
  Do not build features on them: use only codes 4-7 of `TrackStatus`, never use
  raw `Time` values or result `Status` as inputs.

- `GridPosition` comes from Jolpica (the source behind FastF1) in all seasons, and
  the finishing order is checked against it.

### Features
- `src/preprocess.py` builds all features; the lists are in `src/config.py`.
- A feature of a lap may only use laps that ended by the end of that lap. Compute
  everything within a race and never compare `Time` between races.
- Laps that do not show pace (red flag, over 2x the driver's median so far) get a
  missing lap time and `lap_time_missing = 1`. Do not clip them.
- Tyre changes during a red flag, and following the safety car through the pit
  lane, are not pit stops (`pit_stop_in_laps`, `pit_stop_out_laps`).
- `sc_flag` is 1 if a safety car, VSC or red flag was active at any moment of the lap.
- Renamed teams share one ID (`TEAM_LINEAGE`).

### Samples
- `src/dataset.py` builds all samples: one item is one race at one cutoff. Only
  completed laps enter a sequence.
- A driver is flagged as retired once the leader has completed 3 laps since the
  driver's last one (chosen on 2022). Never use the result `Status` for this.

### Non-starters
- Drop drivers who did not start (classified "W", or no laps at all) from all
  samples. Load races with `src/race_data.py`, which does this.

### Targets
- Race results (final `Position`) are TARGET labels only, never input features.

### Stage cutoff
- For stage p in {0.10, 0.25, 0.50, 0.75}, the cutoff is the session time when
  the leader completes lap `ceil(p * scheduled_laps)`.
- For every driver, only laps whose end time is <= the cutoff may be used.
- Nothing after the cutoff may be used, including current position.
- If the leader never completes the cutoff lap (race stopped early), drop that
  race-stage combination and log it.
- The same rule applies to random training cutoffs: only sample p where
  `ceil(p * scheduled_laps)` <= laps completed by the winner.

### Scheduled laps
- `scheduled_laps` must be the scheduled distance, not the laps actually run.
- For 2023 and 2024 it is the published distance in `SCHEDULED_LAPS` in
  `src/config.py`, because OpenF1 does not provide it.
- A race shortened before it began, after an aborted start, uses the official
  reduced distance in `REDUCED_DISTANCE` (Italy 2023 = 51, São Paulo 2024 = 69).
  A race cut short while running keeps its scheduled distance.
- The extract step logs `total_laps` vs winner laps for every race.
- Shortened races whose `total_laps` is wrong are corrected in
  `SCHEDULED_LAPS_OVERRIDE` in `src/config.py` (2022 Japan = 53).

### Preprocessing
- All preprocessing (scalers, imputation values, ID vocabularies, any fitted
  baseline parameter) is fitted on 2022 only.

### Model selection and evaluation
- Hyperparameters are chosen on 2023.
- 2024 is only used for final evaluation.

### Reproducibility
- Set seeds (`random`, `numpy`, `torch`) everywhere.
- Never invent or hard-code results; every number in docs comes from a script
  output.

### Code style
- Keep code simple and commented: the author must explain tensor shapes,
  training, inference and evaluation in a viva.
- Print tensor shapes in debug mode.

### Git
- Never run `git commit`: the author makes all commits. At the end of each task,
  give the git commands to commit it.
