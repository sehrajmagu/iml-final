# Predicting Formula 1 finishing positions from partial races

Intro to ML final project. Every number in this report is copied from a file in
`results/` or `data/processed/`, which is named next to it; the scripts that write
these files are listed in the README.

## 1. Introduction and task

During a Formula 1 race the order changes through pit stops, tyre wear, safety
cars and retirements. The task is to predict, at a given moment of a race, the
final finishing position of every driver who started. A prediction is made at four
stages: when the leader has completed 10%, 25%, 50% and 75% of the scheduled
laps. The output is a ranking of the drivers of one race, so the main metrics are
the mean absolute error (MAE) between predicted rank and true position, in places,
and the Spearman correlation between the two. The secondary metrics concern the
winner: the share of races where the driver ranked first won, and the log loss of
the predicted winning probabilities.

The model is a GRU that reads each driver's lap sequence up to the cutoff. Three
research questions build on each other:

- **RQ1:** does the sequence model beat simple baselines (the current race order,
  the grid order, a leader-wins probability model and a non-sequential model)?
- **RQ2:** given the answer, how does accuracy change from 10% to 75% of the race?
  This shows *when* the history helps or hurts.
- **RQ3:** which inputs carry the signal? Controlled ablations of the same model
  remove the tyre and pit features or shorten the history to 10 or 5 laps.

The data is split by season: training on 2022, validation and tuning on 2023, and
a single test on 2024.

## 2. Data

### Sources, and why they were mixed

FastF1 downloads timing data from Formula 1's archive, which has required a paid
F1TV account since October 2026 ([FastF1 issue #978](https://github.com/theOehrly/Fast-F1/issues/978)). FastF1's free mirror still holds 2022, so 2022
comes from FastF1. 2023 and 2024 come from the free OpenF1 API, converted to
exactly the same files: same columns, units and meaning. Grid positions come from
Jolpica, the source behind FastF1's results, in all three seasons.

| Season | Role | Source | Races | Raw lap rows | Raw result rows | Starters (driver-races) |
|---|---|---|---|---|---|---|
| 2022 | train | FastF1 | 22 | 23577 | 440 | 438 |
| 2023 | validation | OpenF1 | 22 | 24439 | 439 | 436 |
| 2024 | test | OpenF1 | 24 | 26625 | 479 | 476 |

*Sources: `results/source_consistency.md` (races, raw rows),
`data/processed/data_report.md` (laps, starters).*

The processed table has the same number of laps as the raw files; one row is one
driver's lap.

### Consistency checks

Because the training and the test data come from different sources, the
conversion was checked wherever the two can be compared
(`results/source_consistency.md`, `data/processed/data_report.md`):

- Grid positions match Jolpica in all seasons (0 of 1350 differ), and so does the
  finishing order used as the target (0 of 1350 differ).
- OpenF1's position at the end of a lap equals the order of crossing the line,
  which is FastF1's definition, on 99.6% (2023) and 99.4% (2024) of laps.
- The safety car flag is rebuilt from race control messages for OpenF1. Applied to
  the 2022 messages, this method flags 2338 laps against FastF1's 2360, out of
  23577; all 22 differences are at Monaco 2022, which began behind the safety car
  without a message. The flag is therefore treated as having the same meaning; the
  higher share in 2022 (10.0% of laps, against 5.8% in 2023 and 4.9% in 2024) is a
  real difference between the seasons.
- Known differences in definition remain and are kept out of the features: only
  2022 has yellow-flag codes (on 7.2% of laps), only FastF1 records a pit entry of
  a car that retires in the garage (32 laps in 2022), and raw session times have
  different zero points, so time is only ever compared within a race.

Several OpenF1 problems were corrected: a cancelled race (Imola 2023) is removed
before numbering the rounds, red-flag stoppages are no longer counted as lap time,
lap 1 starts at the race start, stints in six races are moved to the pit-out lap,
missing pit data in early 2023 is derived from the pit-out laps, and laps recorded
after the finish are removed.

### Missing values

| % of raw laps missing | 2022 | 2023 | 2024 |
|---|---|---|---|
| Lap time | 0.44 | 0.73 | 0.44 |
| Sector 1 time | 2.15 | 2.39 | 2.27 |
| Compound | 1.42 | 0.00 | 0.01 |
| Tyre life | 2.21 | 0.00 | 0.00 |

*Source: `results/source_consistency.md`.*

Laps that do not show pace are set to missing with a flag rather than clipped:
red-flag laps and laps slower than twice the median of the driver's earlier laps.
In total 139 (2022), 269 (2023) and 157 (2024) lap times are missing after this,
0.59%, 1.10% and 0.59% of laps (`data_report.md`). Tyre data missing for a whole
stint is flagged on 586 laps in 2022, 0 in 2023 and 2 in 2024.

### Non-starters, retirements and skipped stages

Eight drivers who did not start are dropped from all samples: Tsunoda and
Schumacher (Saudi Arabia 2022); Tsunoda (Italy 2023), Sainz (Qatar 2023) and
Leclerc (São Paulo 2023); Gasly (Britain 2024), Albon and Stroll (São Paulo 2024).
Drivers who retire stay in, with their true classification as the target. A
driver is flagged as retired at the cutoff once the leader has completed three
laps since the driver's last one. In the 2024 test, 101 driver-stages concern a
driver who was not classified and had already stopped by the cutoff, and 79 a
driver who was not classified but still running at the cutoff
(`results/error_analysis.md`).

Two races were shortened before they began, after an aborted start, and use the
official reduced distance: Italy 2023 (53 to 51 laps) and São Paulo 2024 (71 to
69). Three 2022 races were cut short while running and keep their distance:
Monaco (64 of 77 laps run), Singapore (59 of 61) and Japan (28 of 53)
(`data_report.md`). In Japan the leader never reached the 75% cutoff
(ceil(0.75 x 53) = 40 laps), so that race-stage is skipped and logged.

## 3. Preventing leakage

- **One cutoff per race-stage.** The cutoff is the session time at which the
  leader completes lap ceil(p x scheduled laps). Every driver keeps only the laps
  that *ended* by then, so a lapped car contributes its laps up to that same
  moment, not up to its own lap number.
- **Causal features.** Every feature of a lap uses only laps that had finished by
  the end of that lap, e.g. the median used to scale lap times is the median of
  the laps so far. A test deletes everything after a cutoff and checks that no
  feature changes.
- **2022 only for fitting.** Scalers, filling values, ID vocabularies, gap caps,
  the retirement threshold and all baseline parameters are fitted on 2022.
- **2023 only for choices.** All hyperparameters and the tree settings were chosen
  on 2023.
- **2024 opened once.** The final setting was chosen by a rule written in code
  before the final tuning round: lowest mean validation MAE over three seeds,
  with settings within 0.02 counted as equal and the simplest one preferred. It
  picked IDs on, hidden size 64, lambda 0.5 with a validation MAE of 2.418 ±
  0.040 (`results/final_config.json`). That configuration was frozen before the
  2024 data was evaluated, and nothing was changed afterwards.
- **Targets are never inputs.** The final position only enters the loss.

## 4. Model

**GRURanker.** Each driver's laps (24 numbers per lap: relative lap time, sector
shares, gaps to the leader and the car ahead, position and position change, tyre
life, pit stops, stint, missing-value flags, safety car flag and a one-hot tyre
compound) are read by a two-layer GRU. The sequences are packed, so padding never
reaches the GRU. The last hidden state of the top layer is joined with small
driver and team embeddings, three static features (grid position, laps down,
retired flag) and the driver's current rank, and a small MLP turns this into one
score per driver. Sorting the scores of one race gives the predicted order, and
softmax(-beta x score) gives the winning probabilities.

**Reading a sequence.** For one driver, lap t has a feature vector x_t (24
numbers). The GRU keeps a hidden state h_t of 64 numbers and updates it once per
lap from the previous state and the new lap (PyTorch's formulation, sigma = the
logistic function, ⊙ = element-wise product):

$$
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) && \text{update gate} \\
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) && \text{reset gate} \\
n_t &= \tanh\big(W_n x_t + r_t \odot (U_n h_{t-1}) + b_n\big) && \text{candidate state} \\
h_t &= (1 - z_t) \odot n_t + z_t \odot h_{t-1}
\end{aligned}
$$

The update gate decides how much of the old state is kept, the reset gate how much
of it is used to build the candidate. The second layer runs the same update on the
first layer's h_t. Because every h_t depends only on h_{t-1} and lap t, the last
state h_T is a summary of the whole race of that driver up to the cutoff, and
nothing later. Sequences have different lengths, so a batch is padded with zeros;
packing (`pack_padded_sequence`) hands the GRU only the real laps of each driver,
so h_T is taken after the driver's own last lap and padded steps are never read.

**Why a GRU.** An LSTM has one more gate and a separate cell state, so about a
third more recurrent parameters, which matters with 22 training races. The code
supports `--model lstm`, but the LSTM was not tuned or evaluated. A Transformer
learns which laps to attend to from data and usually needs far more sequences than
the 438 driver-races of 2022. Whether a sequence model is needed at all is
what the tree baseline tests: it sees only the last lap.

**Tensor shapes** for one batch (B = drivers of all races in the batch, T = laps of
the longest sequence; from `python -m src.train --debug`):

- `x_seq [B, T, 24]`: the laps of every driver, zero-padded to T.
- `lengths [B]`: the number of real laps of each driver, used for packing.
- `driver_id, team_id [B]`: integer IDs for the embeddings (0 = unknown).
- `static [B, 3]`: grid position, laps down, retired flag.
- `hidden [B, 64]`: the top layer's last state h_T of each driver.
- `score [B]`: one number per driver; lowest = predicted winner.

**Loss.** The mean squared error between the score and the final position scaled
to 0 (winner) .. 1 (last), plus lambda times the cross-entropy of the winning
probabilities within each race against the real winner. Beta is a learnable
positive temperature (softplus) with its own learning rate.

**Hyperparameters** (`results/final_config.json`): hidden size 64, lambda 0.5,
AdamW with learning rate 5e-4 and weight decay 1e-3 (1e-2 for beta), dropout 0.3
between the GRU layers, and 16 random training cutoffs per race and epoch on top
of the four fixed stages. With only 22 training races the model overfits quickly
(training curve of the frozen model, seed 0, below). The validation loss is lowest
at epoch 1 and then rises, because the winner term grows (0.253 at epoch 1, 0.819
at epoch 23) while the MSE term keeps falling (0.057 to 0.036); the validation MAE
is best at epoch 23 (2.383), which early stopping on MAE keeps. The choices
therefore aim at regularisation: small embeddings, ID dropout to
the unknown ID during training (which also trains the embedding used for drivers
who did not race in 2022), strong weight decay, many random cutoffs as data
augmentation, and early stopping on the 2023 MAE. Lambda 0.5 and hidden size 64
were chosen on 2023, IDs on over IDs off by the rule above.

![Training curve of the frozen model, seed 0](figures/train_curves.png)

## 5. Baselines

- **Current order.** Rank by laps completed, then by position at the cutoff;
  drivers flagged as retired go to the back.
- **Grid order.** The starting grid.
- **Leader-winner.** The order of the current-order baseline, with
  P(win) proportional to exp(-alpha x (current rank - 1)), alpha fitted per stage
  on 2022 by minimising the winner log loss.
- **Tuned trees.** A HistGradientBoostingRegressor on a single snapshot per driver:
  the last lap's features and the static features, without history. It was trained
  on 2022 with the same random cutoffs as the GRU, its settings were chosen on 2023
  (the chosen one uses no driver or team IDs), and its winner probabilities come
  from softmax(-beta x prediction) with beta fitted on held-out 2022 races.

On 2023 (`results/baselines_val.csv`), current order reaches an MAE of 3.164,
2.843, 2.051 and 1.455 at 10%, 25%, 50% and 75%, the trees 3.130, 2.699, 2.008
and 1.494, and the grid 3.687 at every stage. The chosen GRU's validation MAE
(2.418) was higher than that of the trees (2.333) and the current order (2.378)
already before the test (`results/final_config.json`).

## 6. Results on 2024

All GRU values are the mean ± standard deviation over seeds 0, 1 and 2; the
baselines have one fit. Each value is a mean over the 24 races of 2024
(`results/summary_test.md`, `results/metrics_test.csv`).

### RQ1: does the GRU beat the baselines?

| MAE (places) | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 2.766 ± 0.092 | 2.541 ± 0.154 | 2.017 ± 0.094 | 1.630 ± 0.113 | 2.238 ± 0.109 |
| current order | 2.481 | 2.581 | 1.783 | 1.126 | 1.993 |
| tuned trees | 2.472 | 2.402 | 1.693 | 1.280 | 1.962 |
| grid order | 2.858 | 2.858 | 2.858 | 2.858 | 2.858 |

| Spearman | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 0.768 ± 0.012 | 0.796 ± 0.016 | 0.856 ± 0.011 | 0.896 ± 0.011 | 0.829 ± 0.010 |
| current order | 0.791 | 0.783 | 0.871 | 0.922 | 0.842 |
| tuned trees | 0.796 | 0.804 | 0.883 | 0.921 | 0.851 |
| grid order | 0.733 | 0.733 | 0.733 | 0.733 | 0.733 |

Paired per race: GRU MAE (mean of the seeds) minus the baseline's MAE; negative
favours the GRU. 95% bootstrap interval over races (10000 resamples) and Wilcoxon
signed-rank p-value; "pooled" averages the four stages of each race first.

| GRU minus | stage | mean difference | 95% CI | GRU better in | Wilcoxon p |
|---|---|---|---|---|---|
| current order | 10% | 0.285 | 0.094 to 0.473 | 7 of 24 | 0.010 |
| current order | 25% | -0.039 | -0.226 to 0.144 | 12 of 24 | 0.808 |
| current order | 50% | 0.234 | 0.033 to 0.444 | 6 of 24 | 0.031 |
| current order | 75% | 0.503 | 0.339 to 0.671 | 2 of 24 | 0.000 |
| current order | pooled | 0.246 | 0.118 to 0.373 | 5 of 24 | 0.001 |
| tuned trees | 10% | 0.294 | 0.132 to 0.457 | 5 of 24 | 0.002 |
| tuned trees | 25% | 0.139 | -0.035 to 0.306 | 8 of 24 | 0.104 |
| tuned trees | 50% | 0.324 | 0.152 to 0.508 | 4 of 24 | 0.002 |
| tuned trees | 75% | 0.350 | 0.210 to 0.489 | 4 of 24 | 0.000 |
| tuned trees | pooled | 0.277 | 0.171 to 0.380 | 4 of 24 | 0.000 |

**Answer to RQ1: no.** The GRU beats the grid order but is worse than the current
order and the trees by about a quarter of a place, and the pooled intervals exclude
zero. The only stage without a clear difference is 25%, where the GRU is level
with the current order (-0.039, p = 0.808) and the interval against the trees
still includes zero.

### RQ2: how does accuracy change with the stage?

![MAE per stage](figures/rq2_stage_mae.png)

![Spearman per stage](figures/rq2_stage_spearman.png)

Every model except the grid order improves from 25% onwards. The current order
dips between 10% and 25% (MAE 2.481 to 2.581), then improves fastest: its MAE
falls to 1.126 at 75%, while the GRU's falls from 2.766 at 10% to 1.630. The
GRU's disadvantage against the current order is therefore largest at 75% (0.503
places). It comes closest at 25%, the one stage where it is level with the
current order, partly because the current order is at its worst there.

![Winner per stage](figures/rq2_winner.png)

| Winner | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) accuracy | 0.444 ± 0.024 | 0.514 ± 0.024 | 0.611 ± 0.048 | 0.694 ± 0.064 | 0.566 ± 0.032 |
| current order accuracy | 0.625 | 0.583 | 0.792 | 0.833 | 0.708 |
| GRU (A) log loss | 3.110 ± 0.229 | 2.856 ± 0.277 | 1.761 ± 0.097 | 1.313 ± 0.102 | 2.260 ± 0.137 |
| leader-winner log loss | 1.280 | 1.231 | 0.807 | 0.567 | 0.971 |
| tuned trees log loss | 1.262 | 1.397 | 0.861 | 0.803 | 1.081 |

At every stage the GRU picks the winner less often than the current order and the
trees, and its log loss is higher than that of the leader-winner model and the
trees. Section 7 shows why.

### RQ3: which inputs matter?

| MAE, pooled over stages | 2023 (validation) | 2024 (test) |
|---|---|---|
| A: full features, all laps | 2.418 ± 0.040 | 2.238 ± 0.109 |
| B: no tyre/pit features, all laps | 2.424 ± 0.012 | 2.281 ± 0.136 |
| C: full features, last 10 laps | 2.393 ± 0.058 | 2.236 ± 0.045 |
| D: full features, last 5 laps | 2.375 ± 0.045 | 2.254 ± 0.128 |

![Ablation](figures/rq3_ablation.png)

The variants differ by at most 0.049 places on 2023 (2.424 against 2.375) and
0.045 on 2024 (2.281 against 2.236), the same size as the spread over seeds
(standard deviations up to 0.058 and 0.136). Removing the tyre and pit features
costs 0.043 places on 2024, less than the spread over seeds of A and B, and
keeping only the last 10 or 5 laps is as good as the whole history. At 10% the cutoff lap is at most 8, so A and C receive identical
input there and differ only through training. **Answer to RQ3:** with this amount
of data, neither the explicit tyre and pit information nor the history beyond the
last few laps makes a measurable difference. This fits RQ1 and RQ2: a snapshot of
the current state (the trees, the current order) does as well as or better than
the sequence.

## 7. Error analysis (diagnostic)

Everything in this section explains the frozen results and changes none of them
(`results/error_analysis.md`).

**Distribution shift: Verstappen.** In 2022 Verstappen won 67.8% of race-stages
and in 2023 86.4%; in 2024 only 37.5%. The GRU ranked him first in 68.2%, 89.4%
and 63.9% of race-stages. In 2024 it ranked him first although someone else led
at the cutoff in 25.7 ± 3.2 race-stages per seed; he won 3.0 of those. Without
these race-stages, which is a hindsight filter used only for diagnosis, the
GRU's 2024 winner accuracy would be 0.730 instead of 0.566. The driver and team
IDs let the model learn "Verstappen wins", which validation on 2023 rewarded.

![Who wins and whom the GRU picks](figures/err_shift.png)

**Without IDs (post-hoc, not used for model selection).** The no-ID GRU with the
same settings, trained and stopped early without any 2024 input, lost the 2023
selection by 0.023. Evaluated on 2024 afterwards it reaches a pooled MAE of 1.987
± 0.042, Spearman 0.847 ± 0.004 and winner accuracy 0.660 ± 0.016, and ranks
Verstappen first in 37.2% of race-stages. That is level with the current order
(1.993) and the trees (1.962). This is a diagnostic only: the reported model
remains A.

**Error by true finishing position.** The GRU's error is largest relative to the
baselines for the top three: MAE 1.389 ± 0.078 against 0.878 (current order) and
1.003 (trees), and it places them 1.148 ± 0.091 places too far back on average.

![Error by true position](figures/err_buckets.png)

**Retirements.** Drivers who had stopped by the cutoff are easy for the current
order (MAE 0.030), which puts them at the back by rule; the GRU misplaces them by
0.776 ± 0.047. Drivers who retire *after* the cutoff are misplaced by all models
by about five places (GRU 5.241 ± 0.165, current order 5.000, trees 5.025):
nothing at the cutoff announces them.

![Retirements](figures/err_retired.png)

**Late safety cars.** In 29 of 96 race-stages a safety car, VSC or red flag was
active after the cutoff. The error of every model rises by about one place there
(GRU 1.960 ± 0.125 to 2.881 ± 0.082, current order 1.687 to 2.698, trees 1.639 to
2.707), and the GRU's gap to the baselines stays about the same.

![Late safety cars](figures/err_safety_car.png)

**Worst races at 50%.** Austria (GRU MAE 3.267), Azerbaijan (3.200), Qatar
(3.100), Britain (2.947) and Canada (2.533). Four had a safety car, VSC or red
flag after the cutoff, three had retirements after the cutoff, and in Austria and
Britain the leader at the cutoff did not win; in Austria the GRU picked Verstappen
and Russell won.

**Example race.** Mexico City 2024 has the median GRU error of 2024 (2.18) and
was chosen by that rule. The GRU ranks Verstappen first at 10% and 25% (he
finished sixth) and moves the winner, Sainz, from 2.7 to first by 50%.

![Example race](figures/err_example_race.png)

## 8. Limitations

- **Little training data.** 22 races; the GRU overfits within a few epochs and its
  results vary between seeds (the pooled 2024 MAE has a standard deviation of
  0.109).
- **Mixed sources.** 2022 comes from FastF1 and 2023-2024 from OpenF1. The
  conversion is tested, but definitions still differ in places, e.g. pit entries
  of cars retiring in the garage (32 laps, 2022 only) and missing tyre data (586
  laps, 2022 only).
- **Unknown drivers.** Drivers who did not race in 2022 share one unknown-driver
  embedding.
- **Unpredictable late events.** Safety cars and retirements after the cutoff
  raise every model's error, and no input at the cutoff can foresee them.
- **The tyre/pit ablation is partial.** It removes the explicit tyre and pit
  columns only; a stop still shows as a slow lap and lost places.
- **Multiple tests.** The per-stage p-values are not corrected for multiple
  comparisons; the pooled comparison is the main test.
- **Validation season.** 2023 rewarded a "Verstappen wins" prior, so selection on
  it favoured the model with IDs.

## 9. Conclusion

The GRU did not beat simple baselines on 2024. Its pooled MAE (2.238) is 0.246
places worse than keeping the current order and 0.277 worse than gradient-boosted
trees on a one-lap snapshot, with intervals that exclude zero. It is level with
the current order only at 25% of the race. The error analysis points to a
distribution shift rather than a bug: the driver and team IDs taught the model
that Verstappen wins, which held in 2022 and 2023 but not in 2024. The same GRU
without IDs, evaluated post-hoc, is level with the baselines. The ablations show
that neither the tyre and pit features nor a long history added measurable value
with 22 training races.

Future work: drop the driver and team IDs or make them season-aware (e.g. a
recent-form feature instead of a fixed identity); place drivers who have already
stopped at the back by rule, as the current order does, and let the network order
only the running cars; and train on more seasons so that one dominant driver does
not shape the model.
