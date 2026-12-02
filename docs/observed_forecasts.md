# Updating cell forecasts with real observations

Measurements from earlier frames improved one-hour warning of a visible nuclear change. Across 12 held-out wells on one plate, average precision rose from **0.184** with the latest image to **0.370** with measurement history. The paired difference was **+0.186** (95% well-bootstrap interval +0.159 to +0.214). In the video experiment, later observations improved generated trajectories, but a copy of the latest image still had the lowest average error.

![One-hour warning, nuclear area error and imaging-budget results](../results/figures/observed_forecasts.png)

## One-hour warning

At each 30-minute observation from 0 to 5 h, the question was whether a nucleus would first cross both morphology thresholds in the next hour. Its area had to fall below half its starting area and mean nuclear Hoechst had to exceed twice its starting intensity. The analysis included cells with measured area and intensity throughout the prefix and scoring window and excluded cells that had already crossed. A transient crossing counts. This target differs from the sustained onset in the [original label audit](report.md) and from the endpoint AnnexinV call. Area and Hoechst are both predictors and components of the future target. The experiment measures advance warning of that visible threshold.

The cohort contained 2,735 endpoint-tracked cells in 35 fields at four doses. One entire plate row, comprising a well at each dose, was held out in turn. Logistic regression received dose and time plus either the latest measurements or the same measurements and changes from baseline and the preceding frame. Imputation and standardization were fitted on training wells. Each metric was evaluated within well and then averaged equally over wells.

| Inputs | Average precision ↑ | AUROC ↑ | Brier error ↓ |
|---|---:|---:|---:|
| Dose and time | 0.064 | 0.672 | 0.0324 |
| Latest measurements, dose and time | 0.184 | 0.794 | 0.0308 |
| Measurement history, dose and time | **0.370** | **0.849** | **0.0258** |

Repeated cutoffs from one track stayed together. Confidence intervals resample wells within dose with fixed out-of-fold predictions (2,000 replicates, seed 42). The intervals describe variation on this plate. Tracking to the endpoint selects which cells enter the analysis. [Prediction comparisons](../results/tables/observed_warning.csv)

The follow-up benchmark counts the first alert for each cell and compares the full model with a rule based on nuclear area and Hoechst alone. [One-hour alert replay](alert_replay.md)

## Forecasting the same future from 0, 1 and 2 h

Each field's first image set its intensity scale for all later times. At each cutoff, a three-class classifier trained on C/D wells used observed measurements and dose to assign fate probabilities. Its sampled class and the latest real image conditioned the original video generator. The recorded endpoint class was hidden for held-out cells. All comparisons used identical random noise and class quantiles across cutoffs, with two draws per cell, guidance 2 and 20 Euler steps. The model generated the seven frames from 3 to 6 h jointly.

Six cells per field were randomly selected without using the outcome, giving 72 cells in the 12 row-E fields (seed 4). Each cell was compared with its own real future at the same seven target times. Values below average over cells, target times and draws. Nuclear area uses the central Otsu object in each crop and color uses the log2 green/red ratio in its surrounding ring. For identity, the central 64 pixels on each side were pooled to an 8 × 8 grid per channel. The cell's real future was ranked against real cells at the same dose and time. Zero is best and chance is about 0.5.

| Latest observation | Generated area MAE (pixels) | Copy area MAE | Generated identity rank | Copy identity rank |
|---|---:|---:|---:|---:|
| 0 h | 1,032 | 905 | 0.390 | 0.273 |
| 1 h | 909 | 762 | 0.361 | 0.259 |
| 2 h | 867 | **665** | 0.314 | **0.226** |

At 2 h the generated-minus-copy area error was **+202 pixels** (95% paired interval +79 to +306). The same comparison favored copying for color and identity. The 6 h probability of crossing the nuclear rule was also estimated directly from the observed history. At the 2 h cutoff its Brier error was **0.082**. A fixed equal-weight blend with the generated marker frequency scored **0.093**, and the generated frequency alone scored **0.125**. Two samples give a coarse probability. The generated marker uses crop segmentation and first-frame-scaled intensities, while the reference marker uses whole-field measurements in raw intensities. This comparison tests that particular way of reading the generated movies. The original checkpoint was trained on full-movie-scaled crops, so switching to first-frame scaling also changes its input distribution. [Paired video comparisons](../results/tables/observed_video.csv)

## History and motion in the generator

The generator and autoencoder weights were frozen for two matched adapter experiments. Each adapter used 276 training tracks, 120 flow-matching minibatches of four, learning rate 0.0003 and seed 4. Evaluation used the same 72 cells, sampled classes, noise and 2 h cutoff. Paired intervals resample fields within the four held-out wells. They exclude training-seed and plate-to-plate variation.

- A zero-initialized residual adapter combined the latest latent with differences from every available earlier frame. A matched adapter saw the latest latent alone. History reduced area MAE by **7.8 pixels** (95% interval 2.2–13.7 pixels of improvement) and reduced mean identity rank by 0.0016. Both area errors remained above 850 pixels. Color error changed by +0.002 log2 units.
- At the second encoder stage, a residual attention block could read a **3 × 3 neighborhood** in the preceding and following feature maps. The matched center-only block had the same trainable projections. The local window changed area error by **+1.6 pixels** (95% interval −2.6 to +5.7) and identity rank by +0.00035. The tracked nucleus was already centered. Among the 35 test cells with median neighbor displacement of at least eight native pixels per frame relative to the focal nucleus, the local window changed area error by +3.1 pixels (−3.7 to +10.1). This pilot gives little reason to adopt this block.

A follow-up measured which cell actually occupied each patch on two treatments. It separates the effect of tracking the focal nucleus from the effect of an additional local match on neighboring tissue. [Patch alignment on annotated fields](patch_alignment.md)

We also steered the frozen neighborhood adapter using displacements measured before generation. [Matched video comparisons and the half-hour neighbor-position test](generator_motion.md)

## Adapting V-JEPA 2

Eight observed images through 3.5 h were used to forecast a first crossing by 4.5 h. The test sets contained 1,829 eligible cells and 105 crossings across the three held-out rows. The model used native 128-pixel crops. Its rotary position grid was configured for 8 × 8 spatial tokens (16-pixel patches). The original frozen benchmark passed 128-pixel images to a checkpoint configured for 256-pixel images. The prospective scaling, target, grid and splits all differ from that benchmark.

Frozen global pooling, frozen central pooling over the middle 4 × 4 tokens, and central pooling with rank-4 LoRA in the final block's query and value projections were compared. The adapters trained for three epochs at learning rate 0.0001, seeds 0–2. The same logistic readout protocol was fitted to each resulting representation. Eleven wells contained both classes at this cutoff.

| Representation | Mean within-well AUROC |
|---|---:|
| V-JEPA 2, frozen global | 0.611 |
| V-JEPA 2, frozen center | 0.631 |
| V-JEPA 2, center plus LoRA | 0.632 across all three seeds |
| Handcrafted morphology history | **0.862** |

Center pooling improved mean AUROC by 0.020, with an interval spanning −0.035 to +0.084. Its average precision and Brier score were worse than global pooling. LoRA's AUROC gain over frozen center pooling was below 0.001 for each seed. The handcrafted measurements directly describe the marker being forecast. [Effects, including average precision and Brier error](../results/tables/observed_warning.csv)

## A field-selection agent

All fields were initially visible. At each of the 12 later times, a policy could acquire four fields. A detection counted when a selected image showed a crossing within 30 minutes of its first measured occurrence in the full movie. Only selected images updated the policy's observations. A linear policy trained with REINFORCE on the other two rows for 240 replay episodes. Its inputs were time since the field's last acquisition, mean cell risk, mean uncertainty and remaining tracked-cell count. Risk estimates used to train the policy were themselves computed on separate wells.

| Held-out row | Events | Round-robin captures | Learned policy captures | Dose-based scheduling with revisit time |
|---|---:|---:|---:|---:|
| C | 190 | 121.7 | 144.7 | **149.0** |
| D | 212 | 121.7 | 151.3 | **152.4** |
| E | 125 | 73.9 | 76.3 | **87.0** |

Values average three training seeds and 20 tie-breaking or starting orders at the same budget of 48 follow-up field acquisitions. The simple scheduler multiplies the training event rate at the field's dose by its baseline cohort size and the time since its last acquisition. It had the highest average yield on every held-out row. This is retrospective replay with identities supplied by tracking the full movie. Live use would require tracking cells across skipped acquisitions and measuring the effect of altered imaging frequency. [All seven policies and training seeds](../results/tables/observed_acquisition.csv)

## Reproduction and compute

The local measurements and per-cell predictions are under `results/observed/`. With those present, the following CPU command refreshes the tables and figure in seconds.

```sh
uv run --offline --frozen scripts/53_observed_summary.py
```

For a new run, script 49 first builds the four-dose cohort from the raw TIFFs and track tables. A complete cohort is reused on subsequent calls. Script 52 runs the one-hour classifiers and scheduling replay on CPU. The model experiments below are suitable for a Kaggle GPU session with the project environment, scaled cohort, original three-class generator plus its autoencoder, and cached V-JEPA weights available there.

```sh
uv run scripts/49_observed_crops.py
uv run scripts/52_observation_policy.py
uv run scripts/50_vjepa_adapt.py --device cuda --rows C D E
uv run scripts/51_observed_video.py --device cuda
for variant in center neighbors latest history
do
  uv run scripts/51_observed_video.py --device cuda --variant "$variant" --cutoffs 4
done
uv run scripts/53_observed_summary.py
```

`STATIC2FATE_DATA` can point at a mounted processed-data directory containing `observed/` and `tracks/`. Script 50 accepts a mounted V-JEPA directory via `--encoder`. Script 51 accepts a generator directory via `--checkpoint`. Model reruns can save LoRA weights, video adapter weights and example images. The measured comparisons above are reproducible from the saved numerical outputs alone.
