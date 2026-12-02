# How often does a cell get a warning before nuclear condensation?

A model using nuclear area and Hoechst intensity issued a timely first warning for **201 of 527 measured crossings (38.1%)** across held-out wells. For 155 cells the first alert came 30 minutes ahead. For 46 it came 60 minutes ahead. It also issued **99 confirmed false alerts (3.62 per 100 tracked cells)** and 26 whose one-hour outcome could not be verified. Two of the 60-minute warnings had a missing intermediate measurement, so their lead times refer to the first *measured* crossing.

## Biological baseline and replay

The target was the first live frame where nuclear area fell below half the cell's baseline and mean nuclear Hoechst rose above twice its baseline. A transient crossing counts. Both quantities can be measured in the observed images. Each cell could receive a first alert at a measured frame from 0 to 5 h, provided its baseline was available and it had no previous measured crossing. Follow-up ended at 6 h. A cell could reenter the replay after a missed measurement.

| Method | Mean within-well average precision | Events warned 30 min ahead | Events warned 60 min ahead | Confirmed false alerts | Unverifiable |
|---|---:|---:|---:|---:|---:|
| Straight-line extrapolation of both markers | 0.333 | 129 | 33 | 116 | 28 |
| Fitted two-marker model | 0.375 | **155** | **46** | 99 | 26 |
| Two-marker model plus nine other measurements | 0.382 | 127 | 35 | 88 | 21 |
| Original morphology-history model | 0.370 | 115 | 36 | 94 | 29 |

The extrapolation rule expresses each marker's distance from its threshold in log2 units. For each of the next two frames it projects both distances using the last measured rate of change, accounting for elapsed time across gaps. The weaker of the two projected margins determines the crossing score at each future frame. The rule takes the higher of those two scores. Before a second observation the slope is zero.

The fitted two-marker model is a regularized logistic regression using the margins, rates of change, current limiting margin, extrapolated score, observed area and Hoechst measurements and their changes, dose, and observation time. The augmented model adds the other nine measurements and their history to the identical inputs. The original model is the comparator from the [observed-frame experiments](observed_forecasts.md). All fitted models used the same complete training windows. For window-ranking metrics, all four methods were scored on the same 22,832 complete windows in 12 wells.

Adding the nine measurements changed average precision by **+0.007** (paired 95% interval −0.002 to +0.016). At the thresholds selected on training wells, it warned **39 fewer events** and issued 11 fewer confirmed false alerts. The sensitivity difference was −7.4 percentage points (−9.8 to −5.1). The models operated at different realized alert burdens, so these results support carrying the simpler model forward without establishing superiority at every threshold. Intervals resample the three wells per dose with replacement, with fixed out-of-fold predictions and thresholds (2,000 replicates, seed 42). [Within-well ranking](../results/tables/alert_window_ranking.csv) · [Paired effects](../results/tables/alert_paired_effects.csv)

## What the chosen alert budget delivered

The training budget was **at most five false or unverifiable first alerts per 100 tracked cells**. Each outer split held out one plate row, comprising a well at each of four doses. Within the other two rows, each fitted model trained on one row and scored the other in both directions. Each method selected its threshold from those inner predictions to maximize the number of timely first alerts under the budget. The search used 401 score quantiles and an abstain option. Ties favored fewer false or unverifiable alerts and then the higher threshold. Fitted models were refit on both training rows and evaluated once on their held-out row at the locked threshold.

Only the first alert per cell counted. An alert more than an hour ahead used up that cell's alert. A measured crossing one or two frames after an alert counted as timely. Otherwise, two measured negative follow-up frames verified a false alert. A missing follow-up made the outcome unverifiable and counted against the training budget.

| Held-out row | Tracked cells | All crossings | Two-marker timely alerts | Confirmed false | Unverifiable | False + unverifiable per 100 |
|---|---:|---:|---:|---:|---:|---:|
| C | 822 | 190 | 69 | 31 | 9 | 4.87 |
| D | 1,097 | 212 | 81 | 47 | 9 | 5.10 |
| E | 816 | 125 | 51 | 21 | 8 | 3.55 |
| **All** | **2,735** | **527** | **201** | **99** | **26** | **4.57** |

Row D exceeded the training budget. Across all rows the two-marker model issued 326 first alerts. Of these, 201 (61.7%) preceded a measured crossing within one hour. [All methods and splits](../results/tables/alert_replay.csv) · [Locked thresholds](../results/tables/alert_thresholds.csv)

## Why the original window evaluation covered 408 crossings

The original calculation required uninterrupted measurements from baseline through the end of the forecast window. Exactly 119 crossings lacked a qualifying positive window. The following counts are mutually exclusive. We first checked for an observed cutoff 30 or 60 minutes before the event, then for a complete follow-up at any such cutoff, then for a complete earlier history.

| Reason | Crossings |
|---|---:|
| An earlier tracking gap excluded the window despite a complete follow-up | 63 |
| A cutoff had complete history but incomplete follow-up | 23 |
| Available cutoffs had both earlier and follow-up gaps | 5 |
| Neither eligible warning time had an observed cutoff | 28 |
| **Total** | **119** |

Allowing forecasts after gaps gave **91** previously excluded events a decision opportunity. The two-marker model actually warned **29** of them. The 28 events without a measured decision frame remained in the denominator of 527. This is a retrospective result for endpoint-tracked cells from one plate. Validation of the same alert rule and its operating budget on an independent plate remains open. [Coverage by dose and held-out row](../results/tables/alert_coverage.csv)

The subsequent study applied both frozen models to all eligible tracks on the plate and examined the cost of recalibration at new doses. [Warning transfer and terminal Annexin V](warning_transfer.md)

## Reproduction

The command below reads the saved tabular cohort. It runs on CPU and requires neither image decoding nor a model checkpoint.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --offline --frozen scripts/54_alert_replay.py
```

Per-cell first alerts, per-track coverage and paired window scores are written to `results/observed/alerts/`. The five summary tables are written to `results/tables/`.
