# F1 finishing-position prediction (Intro to ML final project)

Predict Formula 1 finishing positions from partial lap sequences with a
sequential model (GRU), using FastF1 data for the 2022-2024 Grand Prix races.

Split by season: train on 2022, validate on 2023, test on 2024.

## Project rules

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
