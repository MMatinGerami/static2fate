# How far does the one-hour warning transfer?

The two-marker model warned of 279 of 783 measured nuclear-condensation crossings in 7,083 additional cells from the original-dose wells. At the two highest doses, the same model warned of 1,143 of 2,350 crossings, but produced 17.10 false or unverifiable alerts per 100 cells against a budget of five. A separate model trained directly on terminal Annexin V ranked that stain more accurately than the condensation warning. All measurements here come from one plate.

![Alert burden and sensitivity across six high-dose wells, and terminal Annexin V ranking at six held-out doses](../results/figures/warning_transfer.png)

## Applying the frozen models

At each observed 30-minute frame, the primary model uses the cell’s area, raw mean nuclear Hoechst, their changes, time and dose. It can issue one alert through hour five. A timely alert precedes the first **measured** frame with area below half the cell’s baseline and nuclear Hoechst above twice baseline by 30 or 60 minutes. A transient crossing counts. A negative outcome requires observations at both follow-up frames. Missing follow-up leaves an otherwise unconfirmed alert unverifiable and uses up the same budget as a confirmed false alert. Sensitivity uses measured crossings. Crossings after permanent track loss cannot be counted. [Alert definition and original row-held-out results](alert_replay.md)

The protocol and both model artifacts were committed at `2017b43` before scoring these additional cohorts. Training used 22,832 complete windows from 2,735 development cells at 4.88–39.06 nM. Threshold selection used out-of-row predictions on those cells. The primary threshold was 0.449513. The comparison model used time and relative marker changes and had threshold 0.452587. [Locked protocol](locked_warning_protocol.md) · [Primary model](../models/two_marker_v1.json) · [Relative-marker model](../models/relative_markers_v1.json)

The plate contained 23,902 baseline nuclei across 119 fields and 30 wells. The table excludes the 2,735 fitted cells. Each remaining cell appears once, including cells lost before six hours.

| Cohort | Wells | Baseline cells | Measured at 6 h | Measured crossings | Timely at 30 / 60 min | Sensitivity | False / unverifiable | Combined per 100 cells |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Additional cells, original-dose wells | 12 | 7,083 | 2,260 | 783 | 215 / 64 | 35.6% | 195 / 150 | 4.87 |
| Vehicle | 3 | 2,281 | 975 | 102 | 6 / 6 | 11.8% | 17 / 17 | 1.49 |
| 0.61, 1.22 and 2.44 nM | 9 | 7,282 | 3,456 | 516 | 63 / 14 | 14.9% | 79 / 61 | 1.92 |
| 78.13 and 156.25 nM | 6 | 4,521 | 2,563 | 2,350 | 856 / 287 | 48.6% | 496 / 277 | 17.10 |

Pooling the original-dose wells conceals a burden of 9.75 per 100 additional cells at 39.06 nM. The vehicle wells also had 102 measured crossings. These features identify a change of nuclear morphology with a measurable background in untreated cells. [All counts by dose and model](../results/tables/locked_warning_transfer.csv)

At the two highest doses the relative-marker model warned of 984 of 2,350 events and produced 12.87 false or unverifiable alerts per 100 cells. Relative to the primary model this was **6.77 percentage points lower sensitivity** (paired 95% interval 6.09 to 7.65 points lower) and **4.22 fewer** false or unverifiable alerts per 100 cells (3.86 to 4.56 fewer). Intervals resampled wells within dose with fixed predictions and thresholds, 2,000 replicates and seed 42. Each high dose had three wells. [Paired effects](../results/tables/locked_warning_effects.csv)

A numerical rescaling exposed another transfer issue. Halving or doubling every raw Hoechst measurement preserved all crossing labels but changed the primary model’s first-alert decision or timing in 619 or 579 of 23,902 cells, respectively. Neither rescaling changed any relative-model alert. This check simulates a change of units. Optical noise, illumination gradients and changes in segmentation require real acquisitions. [Gain experiment](../results/tables/locked_warning_gain.csv)

## How much does local threshold calibration cost?

After seeing the high-dose result, we kept the classifier fixed and used two wells at each new dose to set a threshold for the third. We retained the original threshold whenever the two calibration wells met the budget. Otherwise we searched thresholds at or above the frozen value for the most timely warnings within budget. Each held-out well contributed only to its own evaluation and to calibration for the other two wells. This was an exploratory follow-up on the same acquisition.

| High-dose result | Original threshold | Calibrated on two other wells |
|---|---:|---:|
| Timely warnings / 2,350 measured crossings | 1,143 (48.6%) | 490 (20.9%) |
| Warned at 30 / 60 min | 856 / 287 | 404 / 86 |
| Confirmed false / unverifiable | 496 / 277 | 124 / 91 |
| False + unverifiable per 100 baseline cells | 17.10 | 4.76 |
| Held-out wells exceeding five per 100 | 6 of 6 | 3 of 6 |

The calibrated burden ranged from 3.78 to 6.53 per 100 across the six wells. Calibration eliminated 558 false or unverifiable alerts and lost 653 timely warnings. It retained the original threshold for every vehicle and lower-dose well. A two-well calibration is insufficient evidence for a reliable per-well budget. [Individual thresholds and held-out counts](../results/tables/locked_warning_calibration.csv)

## Does a two-hour forecast predict the terminal stain?

We compared five scores at two hours in the unused-dose wells. Eligibility required baseline, a measured two-hour frame and no observed crossing through two hours. An observed cell remained eligible after an earlier tracking gap. The endpoint was the terminal cytoplasmic Annexin V call from the existing label audit, scored on its own. Its threshold is the 90th percentile of vehicle controls. The 15 treated wells contributed 8,300 eligible cells, of which 3,069 had an endpoint reading and 1,127 were positive. Ranking cells within each well prevents differences between doses from inflating discrimination. [Endpoint construction and limitations](report.md) · [Per-well results](../results/tables/locked_warning_annexin_wells.csv)

| Two-hour ranking method | Mean within-well AUROC | Mean within-well average precision |
|---|---:|---:|
| Distance of the limiting nuclear marker from its threshold | 0.495 | 0.388 |
| Locked condensation-warning score | 0.506 | 0.400 |
| Annexin V model, two nuclear markers and their history | 0.557 | 0.434 |
| Annexin V model, all 11 measurements at baseline | 0.578 | 0.402 |
| Annexin V model, all 11 measurements through two hours | **0.610** | **0.480** |

The three endpoint-specific logistic regressions fitted only the 2,559 eligible, labelled development cells. They used the same training-only imputation, scaling, regularization and dose covariate. The history models used the latest measurements and changes from baseline and the preceding frame. Inputs included nuclear shape, Hoechst and ChromaLIVE intensities. No terminal image entered the predictors. Results are exploratory. Each mixed-class well had equal weight, and its own positive fraction provides its average-precision baseline (mean 0.338).

The full history model gained 0.031 AUROC over baseline measurements (paired 95% interval +0.017 to +0.046) and 0.104 over the locked condensation score (+0.087 to +0.121). Its mean AUROC at the two high doses was only 0.545 and 0.530, respectively. In vehicle wells it reached 0.713, so aspects of the stain are predictable even without drug exposure. Stain prediction alone cannot establish that the model recognizes drug-induced death. [Well-level summary and paired intervals](../results/tables/locked_warning_annexin.csv)

As an imaging control, we also ranked cells within a single field, averaged mixed-class fields per well and then weighted wells equally. Forty-five of 59 treated fields had both endpoint classes. History scored 0.607 AUROC (95% interval 0.572 to 0.647). Its increment over baseline was +0.021 (−0.016 to +0.054). The smaller, uncertain increment limits the claim that two hours of change adds information beyond initial appearance. These intervals resample wells within dose with fixed fitted predictions. They do not measure variation across plates or training runs. [Per-field measurements](../results/tables/locked_warning_annexin_fields.csv)

## Independent acquisition

The authors list an October 4 six-hour acquisition sampled every 30 minutes and a September 20 acquisition sampled every ten minutes. The public BioImage Archive accession contains 6,480 images corresponding to the October 17 development plate. The archived processing release includes the acquisition catalog and metadata. The linked six-hour image manifest names the October 17 plate. The public analysis release includes well-level summaries. We found no downloadable raw nuclear images or single-cell area and Hoechst tracks for either independent acquisition in those sources. Independent-plate sensitivity and alert burden remain unmeasured. [Acquisition catalog](https://github.com/WayScience/live_cell_timelapse_apoptosis/blob/v0.0.1/data/README.md) · [BioImage Archive, DOI 10.6019/S-BIAD2515](https://doi.org/10.6019/S-BIAD2515) · [Processing release, DOI 10.5281/zenodo.17419422](https://doi.org/10.5281/zenodo.17419422) · [Analysis release, DOI 10.5281/zenodo.17419412](https://doi.org/10.5281/zenodo.17419412)

The next discriminating experiment is a frozen replay on an independently acquired plate. A small table suffices for the condensation warning. It needs one row per observed cell and time, with `plate, well, field, track, minute, dose_nM, area, hoechst_nuc_mean`. Preserve the same track ID through gaps. Use area in pixels at the development pixel scale and positive raw nuclear intensities in comparable units. Identify exposure start and select the 0–360 minute grid at 30-minute intervals. Include cells lost during tracking. Leave missing measurements empty. An Annexin V stain and the additional live channels are needed only to repeat the separate terminal-stain experiment.

An independent prostate-cell collection subsequently enabled a cross-laboratory test under a different microscope and dose. The specific question of transfer to a second HeLa acquisition remains open. [External replay and death timing](external_warning.md) · [Original-plate field audit](annexin_field_audit.md)

## Reproduction

The following commands run on CPU from the repository root using the existing processed track tables, labels, cohort and upstream platemap. The figure can also be regenerated using just the committed CSVs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --offline --frozen scripts/55_freeze_warning.py
uv run --offline --frozen scripts/55_freeze_warning.py --relative
uv run --offline --frozen scripts/57_warning_transfer.py
uv run --offline --frozen scripts/58_warning_calibration.py
uv run --offline --frozen scripts/59_warning_annexin.py
uv run --offline --frozen scripts/60_warning_figure.py
```

To score a compatible new plate with the primary model, provide its track table and a new output directory. CSV and Parquet are supported. The scorer exports per-cell first alerts, per-observation risk scores and plate/dose summaries that contain the model hash. Use `--model models/relative_markers_v1.json` in a separate output directory for the prespecified comparator.

```sh
uv run --offline --frozen scripts/56_validate_warning.py tracks.csv --out results/observed/new_plate
```
