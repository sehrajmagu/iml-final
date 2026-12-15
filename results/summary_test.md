# 2024 test results

Generated once by `python -m src.evaluate`. All models were trained on 2022 and
chosen on 2023 (`results/final_config.json`); 2024 was not used before. The GRU
rows give mean ± std over seeds 0, 1, 2; the baselines have a
single fit. Each value is a mean over the 24 races of 2024. "pooled" is the
mean of the four stages. Leader-winner ranks exactly like the current order, so it
differs only in the winner probabilities.

## RQ1: does the GRU beat the baselines?

MAE in places (lower is better):

| mae | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 2.766 ± 0.092 | 2.541 ± 0.154 | 2.017 ± 0.094 | 1.630 ± 0.113 | 2.238 ± 0.109 |
| current order | 2.481 | 2.581 | 1.783 | 1.126 | 1.993 |
| tuned trees | 2.472 | 2.402 | 1.693 | 1.280 | 1.962 |
| leader-winner | 2.481 | 2.581 | 1.783 | 1.126 | 1.993 |
| grid order | 2.858 | 2.858 | 2.858 | 2.858 | 2.858 |

Spearman correlation (higher is better):

| spearman | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 0.768 ± 0.012 | 0.796 ± 0.016 | 0.856 ± 0.011 | 0.896 ± 0.011 | 0.829 ± 0.010 |
| current order | 0.791 | 0.783 | 0.871 | 0.922 | 0.842 |
| tuned trees | 0.796 | 0.804 | 0.883 | 0.921 | 0.851 |
| leader-winner | 0.791 | 0.783 | 0.871 | 0.922 | 0.842 |
| grid order | 0.733 | 0.733 | 0.733 | 0.733 | 0.733 |

Paired comparison per race: GRU (A) MAE, averaged over the seeds, minus the
baseline's MAE. Negative means the GRU is better. The interval is a 95% bootstrap
over races (10000 resamples); the p-value is a Wilcoxon signed-rank
test. "pooled" first averages the four stages of each race, so that a race counts
once. No correction for multiple tests is applied.

| comparison | stage | races | mean difference | 95% CI low | 95% CI high | GRU better in races | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| GRU minus current order | 10% | 24 | 0.285 | 0.094 | 0.473 | 7 | 0.010 |
| GRU minus current order | 25% | 24 | -0.039 | -0.226 | 0.144 | 12 | 0.808 |
| GRU minus current order | 50% | 24 | 0.234 | 0.033 | 0.444 | 6 | 0.031 |
| GRU minus current order | 75% | 24 | 0.503 | 0.339 | 0.671 | 2 | 0.000 |
| GRU minus current order | pooled | 24 | 0.246 | 0.118 | 0.373 | 5 | 0.001 |
| GRU minus tuned trees | 10% | 24 | 0.294 | 0.132 | 0.457 | 5 | 0.002 |
| GRU minus tuned trees | 25% | 24 | 0.139 | -0.035 | 0.306 | 8 | 0.104 |
| GRU minus tuned trees | 50% | 24 | 0.324 | 0.152 | 0.508 | 4 | 0.002 |
| GRU minus tuned trees | 75% | 24 | 0.350 | 0.210 | 0.489 | 4 | 0.000 |
| GRU minus tuned trees | pooled | 24 | 0.277 | 0.171 | 0.380 | 4 | 0.000 |

## RQ2: how does accuracy change with the stage of the race?

![MAE per stage](../figures/rq2_stage_mae.png)

![Spearman per stage](../figures/rq2_stage_spearman.png)

![Winner per stage](../figures/rq2_winner.png)

Winner predicted correctly (share of races):

| win_acc | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 0.444 ± 0.024 | 0.514 ± 0.024 | 0.611 ± 0.048 | 0.694 ± 0.064 | 0.566 ± 0.032 |
| current order | 0.625 | 0.583 | 0.792 | 0.833 | 0.708 |
| tuned trees | 0.625 | 0.542 | 0.750 | 0.833 | 0.688 |
| leader-winner | 0.625 | 0.583 | 0.792 | 0.833 | 0.708 |
| grid order | 0.458 | 0.458 | 0.458 | 0.458 | 0.458 |

Winner log loss (lower is better). Current order and grid order give probability
1 to their first car, so one wrong winner costs 13.8:

| win_logloss | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 3.110 ± 0.229 | 2.856 ± 0.277 | 1.761 ± 0.097 | 1.313 ± 0.102 | 2.260 ± 0.137 |
| current order | 5.181 | 5.756 | 2.878 | 2.303 | 4.030 |
| tuned trees | 1.262 | 1.397 | 0.861 | 0.803 | 1.081 |
| leader-winner | 1.280 | 1.231 | 0.807 | 0.567 | 0.971 |
| grid order | 7.483 | 7.483 | 7.483 | 7.483 | 7.483 |

## RQ3: which inputs matter?

| Variant | Input |
|---|---|
| A | full features, all laps |
| B | no tyre/pit features, all laps |
| C | full features, last 10 laps |
| D | full features, last 5 laps |

![Ablation](../figures/rq3_ablation.png)

MAE on 2024:

| mae | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 2.766 ± 0.092 | 2.541 ± 0.154 | 2.017 ± 0.094 | 1.630 ± 0.113 | 2.238 ± 0.109 |
| B | 2.808 ± 0.096 | 2.578 ± 0.126 | 2.059 ± 0.125 | 1.677 ± 0.206 | 2.281 ± 0.136 |
| C | 2.732 ± 0.038 | 2.613 ± 0.097 | 2.027 ± 0.021 | 1.573 ± 0.120 | 2.236 ± 0.045 |
| D | 2.752 ± 0.103 | 2.636 ± 0.118 | 2.033 ± 0.118 | 1.595 ± 0.188 | 2.254 ± 0.128 |

MAE on 2023 (validation, where the early stopping happened):

| mae | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 3.191 ± 0.125 | 2.685 ± 0.045 | 2.087 ± 0.022 | 1.707 ± 0.013 | 2.418 ± 0.040 |
| B | 3.218 ± 0.062 | 2.669 ± 0.078 | 2.087 ± 0.059 | 1.723 ± 0.023 | 2.424 ± 0.012 |
| C | 3.097 ± 0.171 | 2.682 ± 0.004 | 2.134 ± 0.035 | 1.659 ± 0.063 | 2.393 ± 0.058 |
| D | 3.068 ± 0.082 | 2.675 ± 0.055 | 2.106 ± 0.110 | 1.652 ± 0.065 | 2.375 ± 0.045 |

Spearman on 2024:

| spearman | 10% | 25% | 50% | 75% | pooled |
|---|---|---|---|---|---|
| GRU (A) | 0.768 ± 0.012 | 0.796 ± 0.016 | 0.856 ± 0.011 | 0.896 ± 0.011 | 0.829 ± 0.010 |
| B | 0.764 ± 0.018 | 0.789 ± 0.016 | 0.850 ± 0.008 | 0.890 ± 0.016 | 0.823 ± 0.014 |
| C | 0.776 ± 0.006 | 0.791 ± 0.009 | 0.858 ± 0.003 | 0.904 ± 0.012 | 0.832 ± 0.005 |
| D | 0.772 ± 0.017 | 0.785 ± 0.017 | 0.855 ± 0.013 | 0.900 ± 0.012 | 0.828 ± 0.014 |

At 10% the cutoff lap is at most 8 in every race, so no driver
has 10 laps yet: A and C get exactly the same input there, and any difference comes
from training only. D sees at most 5 of those laps.
