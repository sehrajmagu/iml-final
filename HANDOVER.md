# Handover: F1 race outcome prediction (IML final project, Option 1)

Status as of 15 Dec 2026. Data, preprocessing, sequence dataset, baselines, model and tuning are **done**. What's left is the one-time 2024 test (answers RQ1–RQ3), error analysis, and the README/report.

## 1. The project in one paragraph

Predict each driver's final finishing position from the laps seen so far in a Formula 1 race, with a sequential model (GRU), and update the prediction as the race goes on. Train on 2022, validate/tune on 2023, test on 2024. Metrics: MAE and Spearman of predicted rank (main), plus winner accuracy and log loss (secondary).

**Research questions (they build on each other):**

1. **RQ1:** Does the sequence model beat simple baselines (current race order, grid order, a non-sequential model)?
2. **RQ2:** How does performance change at 10%, 25%, 50% and 75% of race distance? (Same models, split by stage.)
3. **RQ3:** How do sequence length and tyre/pit features matter? (Controlled ablations of the same model.)

## 2. Ground rules (also in `CLAUDE.md`)

- **Race results are labels only**, never input features.
- **Stage cutoff:** for stage p, the cutoff is the session time when the leader completes lap ceil(p × scheduled_laps). Only laps that ended at or before it are used, for every driver and every feature. If the leader never reached that lap (Japan 2022 at 75%), the race-stage is skipped and logged in `results/skipped_stages.csv`.
- **Everything fitted uses 2022 only** (scalers, vocabularies, medians, thresholds, baseline parameters).
- **2023 is for tuning; 2024 is opened exactly once**, for the final evaluation. Nothing (model, features, thresholds) changes after seeing 2024 numbers. If something looks broken, stop and discuss rather than "fixing" it.
- **The model config is frozen** in `results/final_config.json`.
- **Commits:** Claude Code never commits. It ends each task by printing the git commands, and the person working runs them.

## 3. Workflow

All code is written by Claude Code inside VS Code, from prompts. Open the repo folder in VS Code, activate the venv, and paste the next prompt into Claude Code.

```bash
python3.12 -m venv .venv          # first time only; needs Python 3.12 (system 3.9 is too old)
source .venv/bin/activate
pip install -r requirements.txt
pytest -q                          # ~840 tests should pass
```

The raw data is **not in git** (`data/raw/`, `cache/` are ignored), and neither are model weights (`*.pt`). On a fresh machine you need to re-run extraction (about 15–30 min, throttled for OpenF1) and retrain with the saved flags (each run is about 1–2 minutes). Ask Claude Code to "rebuild the data and retrain the frozen config and RQ3 runs from the saved flags" if needed.

## 4. Data sources (important)

Since mid-October 2026, F1's timing archive (which FastF1 downloads from) requires a paid F1TV login: `curl https://livetiming.formula1.com/static/2023/Index.json` returns 401. We chose the free route:

| Season | Role | Source | Races | Lap rows |
|---|---|---|---|---|
| 2022 | train | FastF1 (free mirror still has 2022) | 22 | 23,577 |
| 2023 | val | OpenF1 API, converted to the FastF1 schema (`src/extract_openf1.py`) | 22 | 24,439 |
| 2024 | test | OpenF1 API, same converter | 24 | 26,625 |

Total 74,641 driver-laps. Grid positions come from Jolpica (Ergast successor) for all seasons. Source consistency is tested in `tests/test_source_consistency.py`, with a report in `results/source_consistency.md`. The source mix is a limitation to mention in the report.

Data decisions worth knowing:
- Non-starters (8 drivers) are dropped via `src/race_data.py`. Always load races through it.
- Italy 2023 and São Paulo 2024 use reduced distances (51, 69) after aborted starts.
- Red-flag laps and laps over 2× the driver's earlier median are set to missing (flagged), not clipped.
- Red-flag tyre changes and safety-car pit-lane passes are not counted as pit stops.
- `sc_flag` uses track status codes 4–7 only (SC, red, VSC). The 2022 vs 2023/24 difference is real (more interruptions in 2022), verified by running the OpenF1 method on 2022.
- Renamed teams share an ID (AlphaTauri/RB -> `rb`, Alfa Romeo/Kick Sauber -> `sauber`).

## 5. What's built

| File | What it does |
|---|---|
| `src/extract.py`, `src/extract_openf1.py`, `src/openf1_api.py` | Download 2022 (FastF1) and 2023–24 (OpenF1) into one raw format |
| `src/race_data.py` | Loads races, drops non-starters |
| `src/preprocess.py` | Cleaning and 22 per-lap features, fitted on 2022 (`preprocess.json`) |
| `src/dataset.py` | Cutoffs, sequences, padding; `x_seq [B, T, 24]`, `lengths [B]`, `driver_id/team_id [B]`, `static [B, 3]`, `y [B]`, `race_index [B]` |
| `src/metrics.py`, `src/baselines.py` | MAE, Spearman, win accuracy, log loss; 4 baselines |
| `src/model.py`, `src/train.py` | GRU ranker, training, `--debug` prints tensor shapes |

**Model:** 2-layer GRU over each driver's lap sequence (packed, so padding is skipped), concatenated with small driver/team embeddings and static features, then an MLP giving one score per driver. Loss = MSE on normalised final position + λ × softmax cross-entropy on the winner within each race (learnable temperature β).

**Frozen config:** IDs on, hidden 64, λ = 0.5, AdamW lr 5e-4, weight decay 1e-3, GRU dropout 0.3, 16 random training cutoffs per race per epoch, early stopping on 2023 mean MAE. Chosen by a selection rule fixed in code before seeing results (lowest mean MAE over 3 seeds; ties within 0.02 go to the simpler model).

## 6. Validation results so far (2023, mean over 3 seeds)

| Model | MAE 10% | 25% | 50% | 75% | Mean | Winner log loss |
|---|---|---|---|---|---|---|
| GRU (frozen) | 3.19 | 2.69 | 2.09 | 1.71 | 2.418 | 0.66 |
| Tuned trees (no IDs, last-lap snapshot) | 3.13 | 2.70 | 2.01 | 1.49 | 2.333 | 0.73 |
| Current order | 3.16 | 2.84 | 2.05 | 1.46 | 2.378 | 2.04 |

Reading so far: the GRU helps early in the race (beats current order at 25%) and gives better winner probabilities, but late in the race the current order is very hard to beat. A tie is a legitimate result; don't tune further to chase a win. Note 2023 is an odd validation year (Red Bull won 21 of 22 races), so winner metrics there are nearly trivial.

## 7. Next prompt to paste (2024 test + RQ3)

```text
The config in results/final_config.json is frozen. No more changes to it after this point.
Step 1, RQ3 ablations (train on 2022, early stop on 2023, same frozen hyperparameters, seeds 0, 1, 2):
  A: full features, all laps (the frozen model, reuse the existing runs)
  B: no tyre/pit features, all laps
  C: full features, last 10 laps only
  D: full features, last 5 laps only
Step 2, the one-time 2024 test. Write src/evaluate.py and evaluate in one pass on 2024: A, B, C, D (mean ± std over 3 seeds) and all baselines (current order, grid, leader-winner, tuned trees), at 10/25/50/75%. Also include 2023 val numbers for B, C, D so the ablations can be compared on both seasons.
- Save results/metrics_test.csv (run, config, seed, stage, mae, spearman, win_acc, win_logloss, n_races) and results/summary_test.md.
- RQ1: table pooled over stages + per stage, GRU (A) vs each baseline, with a per-race paired bootstrap 95% CI of the MAE difference (GRU minus current order, GRU minus trees) and a Wilcoxon signed-rank p-value per stage.
- RQ2: figures/rq2_stage_mae.png and figures/rq2_stage_spearman.png (x = stage, GRU mean with ±std band vs baselines), figures/rq2_winner.png (win accuracy and log loss vs stage).
- RQ3: figures/rq3_ablation.png (grouped bars of MAE per stage for A-D with std error bars) and a table. Note in the summary that at 10% most drivers have fewer than 10 laps, so C and A are nearly identical there.
Do not change any model, feature or threshold after seeing 2024 numbers; if something looks broken, stop and tell me instead of fixing it. Then give me the commit commands.
```

## 8. Remaining steps after that

1. **Error analysis** (`src/error_analysis.py`, 2024, frozen GRU): error by true finishing bucket (P1–3, P4–10, P11–20); retired vs finished drivers; races with a safety car or red flag after the cutoff vs without; the 5 worst races at 50% with a likely reason; one example race showing predictions updating across the 4 stages. Summary in `results/error_analysis.md`.
2. **`run_all.sh`** that reruns extract, preprocess, train (frozen + ablations), evaluate, error analysis and plots.
3. **`README.md`**: setup, how to run each step, runtime, folder layout, and a tensor-shape walkthrough (raw laps -> `x_seq [B, T, F]` -> scores `[B]`).
4. **`REPORT.md`** (concise, using only numbers from results files): data and cleaning with exact counts, data-source change, leakage prevention, model/loss/hyperparameter justification, RQ1 table, RQ2 curves, RQ3 ablation, error analysis, limitations, and how RQ1 -> RQ2 -> RQ3 connect.

## 9. Limitations to mention in the report

- Only 22 training races; the GRU overfits within a few epochs.
- Mixed sources (FastF1 2022, OpenF1 2023–24), with tested but not perfect consistency (e.g. `pit_in_lap` for in-garage retirements, `tyre_missing` only in 2022).
- New drivers in 2023/24 fall back to an unknown-driver embedding (about 11–12% of laps).
- Safety cars and retirements after the cutoff are largely unpredictable.
- The RQ3 tyre/pit ablation removes *explicit* tyre/pit information only; a stop still shows up as a slow lap and lost places.
