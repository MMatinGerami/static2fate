# Does a new observation improve the forecast for the same cell?

**The six-hour nuclear and shape measurements failed to improve on the two-hour forecast for the same cells.** After holding out each cell line in turn, the AUROC difference was −0.022 (95% field-bootstrap interval −0.099 to +0.053). The frozen whole-cell shape model also transferred poorly to a second drug. Two hours of nuclear measurements remain a useful research baseline for this endpoint. An absolute probability issued to a new cell line can be seriously misleading. [Prespecified comparisons](dynamic_timing_protocol.md) · [Held-line estimates](../results/tables/timing_st_effects.csv) · [Held-drug estimates](../results/tables/timing_do_effects.csv)

![Within-field AUROC at four observation times and the change in two-hour AUROC from adding the caspase reporter](../results/figures/dynamic_timing.png)

Left, the same 506 staurosporine-treated cells were observed at all four times and died after six hours. The curves average AUROC first over mixed-class fields, then over the three held-out cell lines. Right, each point compares shape plus caspase-3/7 with shape alone on the same cells at two hours, with at least two hours left before annotated death. Bars show paired 95% field-bootstrap intervals.

## What was predicted

The target was a documented death by 12 hours from the first recorded image among cells with a verified subsequent death. A death after hour 12 supplies the other timing class. Code 3 combines survival and ambiguity and was excluded from evaluation. Staurosporine contributed 601 baseline-matched tracks across DU-145, LNCaP and PNT1A. Doxorubicin contributed 756 baseline tracks in the same three lines. Each treatment had seven fields per line. The dose, eligibility criteria and cell mix differed between the two treatments. [Staurosporine coverage](../results/tables/timing_st_coverage.csv) · [Doxorubicin coverage](../results/tables/timing_do_coverage.csv) · [Vicar et al., DOI 10.1038/s41598-020-58474-w](https://doi.org/10.1038/s41598-020-58474-w)

At each half hour through hour six, a model could use measurements from the current and earlier images. Nuclear inputs were area and mean Hoechst intensity. Whole-cell inputs were area, eccentricity, solidity and circularity. Each measurement contributed its current value, change from baseline and change since the preceding scheduled observation. Missing intermediate observations used past values. A score required complete baseline and current measurements. Each staurosporine test line was held out of model fitting, imputation and scaling. The two-hour nuclear scores reproduced the preceding experiment for all 535 eligible cells. [Earlier benchmark](external_warning.md) · [Landmark scores](../results/tables/timing_st_landmarks.csv)

## Six hours versus retaining the two-hour forecast

| Same-cell comparison | Cells in mixed fields | Fields | AUROC difference (95% interval) |
|---|---:|---:|---:|
| Staurosporine, six-hour versus retained two-hour nuclear + shape forecast | 486 | 19 | −0.022 (−0.099 to +0.053) |
| Same comparison, both models refitted on identical training cells | 486 | 19 | −0.012 (−0.077 to +0.061) |
| Staurosporine, adding whole-cell shape to six-hour nuclear history | 486 | 19 | −0.043 (−0.093 to +0.012) |
| Doxorubicin, six-hour versus retained two-hour frozen shape forecast | 418 | 13 | −0.002 (−0.098 to +0.087) |

In the main paired comparison, 515 cells had both measurements and a documented death after six hours. Of these, 486 shared a field with cells on both sides of the 12-hour endpoint. On the fixed 506-cell cohort shown in the figure, the two-hour nuclear model reached 0.608 AUROC and the six-hour nuclear model reached 0.511. Fixed-cohort estimates also require observations at baseline and four hours. [Paired effects](../results/tables/timing_st_effects.csv) · [Fixed and available cohorts](../results/tables/timing_st_landmarks.csv)

The six-hour combined model also missed the observed frequency of early deaths in every held-out line. This table includes all eligible cells, including single-class fields. The point estimates below apply only within the selected population with documented deaths. [Calibration and Brier errors](../results/tables/timing_st_landmarks.csv)

| Test line | Deaths by 12 h / eligible | Observed fraction | Mean prediction |
|---|---:|---:|---:|
| DU-145 | 19 / 226 | 8.4% | 37.8% |
| LNCaP | 40 / 151 | 26.5% | 64.5% |
| PNT1A | 145 / 156 | 92.9% | 20.7% |

## Transfer to doxorubicin and retaining earlier ranks

We froze 13 whole-cell shape models fitted on all three staurosporine lines, then evaluated the same 12-hour endpoint under doxorubicin. Six-hour within-field AUROC was 0.429 for DU-145, 0.424 for LNCaP and 0.416 for PNT1A. The time-order concordance difference between six-hour and retained two-hour scores was +0.007 (−0.037 to +0.049) across 499 comparable cells in 19 fields. Concordance credits a higher score for the earlier of two documented deaths in the same field, counts tied scores as half and excludes tied death times. [Held-drug results](../results/tables/timing_do_landmarks.csv) · [Paired differences](../results/tables/timing_do_effects.csv)

After the first held-line result, we compared two ways to preserve information across decisions. A pairwise model learned to rank a death by hour 12 above a later death from the same field. A running score averaged each cell’s historical percentiles among all visible peers in its field. The ranking calculation used only field membership, observation times and issued scores. On staurosporine, combining both changes moved six-hour nuclear + shape AUROC by −0.002 (−0.094 to +0.091). On doxorubicin the six-hour shape model gained +0.036 (−0.041 to +0.103). One secondary comparison favored updating the pairwise running rank for ordering exact doxorubicin death times, +0.079 (+0.002 to +0.198) versus retaining its two-hour value. The corresponding change in AUROC was +0.018 (−0.135 to +0.137), and six-hour AUROCs varied from 0.382 to 0.522. This leaves little evidence for making rank averaging the default. [Staurosporine rank comparisons](../results/tables/timing_st_rank_effects.csv) · [Doxorubicin rank comparisons](../results/tables/timing_do_rank_effects.csv)

## Early caspase-3/7

We measured green fluorescence in the published whole-cell masks at each available half-hour observation. Each cell contributed its mean and 90th percentile after subtracting the same frame’s median intensity outside the published masks and flooring negative values at zero. At both the two- and six-hour decisions, the shape-only and reporter models used identical training and test cells. Training used all verified deaths after each decision. The advance-warning evaluation required at least two further hours until the annotated death, including exactly two hours. That restriction uses outcome information only during evaluation. [Measurement archive, DOI 10.5281/zenodo.4531900](https://doi.org/10.5281/zenodo.4531900) · [Analysis protocol](dynamic_timing_protocol.md)

| Two-hour comparison | Deaths by 12 h / eligible | Cells in mixed fields | Shape AUROC | Shape + caspase AUROC | Paired difference (95% interval) |
|---|---:|---:|---:|---:|---:|
| Staurosporine, held-out cell lines | 202 / 532 | 502 in 19 fields | 0.500 | 0.459 | −0.041 (−0.100 to +0.018) |
| Doxorubicin, frozen staurosporine model | 173 / 506 | 424 in 13 fields | 0.429 | 0.519 | +0.091 (+0.019 to +0.160) |

Under doxorubicin, LNCaP rose from 0.441 to 0.662 AUROC in three mixed fields (78 cells). The changes in DU-145 and PNT1A were +0.041 and +0.010. At six hours the addition of caspase changed mean AUROC by −0.087 (−0.138 to −0.037) on staurosporine and +0.073 (−0.028 to +0.173) on doxorubicin. Updating the reporter forecast from two to six hours changed AUROC by −0.127 (−0.216 to −0.034) and −0.017 (−0.100 to +0.051), respectively. [Staurosporine reporter scores](../results/tables/timing_st_reporter.csv) · [Doxorubicin reporter scores](../results/tables/timing_do_reporter.csv)

Death morphotype changed the available sample. At two hours on doxorubicin, 16 of 212 apoptotic cases and 157 of 294 lytic cases died by hour 12. Within morphotype, adding the reporter changed AUROC by +0.071 (−0.007 to +0.148) for apoptotic cases and +0.063 (+0.004 to +0.135) for lytic cases. The corresponding staurosporine counts were 35 of 187 and 167 of 345, with differences of −0.070 (−0.202 to +0.053) and −0.029 (−0.079 to +0.018). Each estimate uses only fields with both timing classes for that morphotype. [Staurosporine paired effects](../results/tables/timing_st_reporter_effects.csv) · [Doxorubicin paired effects](../results/tables/timing_do_reporter_effects.csv)

A supplementary two-sided test flipped the signs of paired field effects (19,999 draws, seed 42). For the two-hour doxorubicin gain, the unadjusted p-value was 0.155. After Benjamini–Yekutieli correction, all 14 reporter comparisons had adjusted p-values of at least 0.846. The field bootstrap estimates uncertainty around observed effects, while the sign-flip test assesses a symmetric zero-effect null. In the doxorubicin LNCaP result, just three informative fields supply one-third of the average. The positive estimate merits independent replication before interpreting it as evidence for a transferable marker. [Multiplicity audit](../results/tables/timing_reporter_multiplicity.csv)

**Project decision.** Retain the two-hour nuclear model as the reference for annotated death timing. Keep the shape and reporter fits as reproducible research comparators. For a live warning claim, the next milestone is a separate acquisition with all baseline cells accounted for, tracking that uses only images available at each decision, and an endpoint that separates survival from unresolvable outcomes. The earlier experiments already compared generation, LoRA, local attention and an acquisition agent on the HeLa data. Their results favor forecasting from measured frames and keeping the simple field scheduler. [Generation and acquisition experiments](observed_forecasts.md)

## Interpretation and limits

A paired difference uses exactly the same cells for both scores. Each mixed-class field contributes one AUROC, and each cell line contributes equally to the three-line result. The 95% intervals resample paired fields within each line 2,000 times using fixed predictions (seed 42 with a distinct stream per line). They describe variation over the sampled fields. They omit model-refitting uncertainty, new experimental batches and between-laboratory variation. Some fields contain very few early or late deaths. Unadjusted intervals on secondary metrics are descriptive. [Staurosporine field coverage](../results/tables/timing_st_coverage.csv) · [Doxorubicin field coverage](../results/tables/timing_do_coverage.csv)

Vicar et al. annotated complete tracks. Their published filter scans the movie for identities that appear or disappear and removes flagged identities across the sequence. A cell can qualify for this retrospective sample because of what happens after its forecast. The annotator also used caspase-3/7, propidium iodide and morphology when assigning death time and morphotype. The two-hour minimum lead separates measurement and recorded death in time, but the reporter is related to the reference annotation. The held-drug experiment shares cell lines and a laboratory with the fit. Doxorubicin shape outcomes were already known when the reporter extension was designed. These results establish performance only for retrospective timing among trackable cells with documented deaths. [Source study, PMID 32005874](https://pubmed.ncbi.nlm.nih.gov/32005874/) · [Authors’ tracking filter](https://github.com/tomasvicar/CellDeathDetect/blob/master/tracking/mask_filtration_5.m)

## Reproduce or score another movie

The follow-up started from raw Hoechst pixels and issued scores before joining outcomes. It evaluated the two-hour nuclear reference on two held-out treatments and measured how often an opening nucleus could be tracked to a new observation. [Independent tracking and treatment transfer](online_nuclear.md)

From the repository root, scripts 61 and 62 supply the earlier staurosporine nuclear matching and source masks. Remaining commands reproduce the sequential experiment. Scripts 67 and 71 fetch selected fields by byte range on the first run. All fits and replays are CPU workloads. The first held-line reporter fit used 207 MiB maximum resident memory and took 1.2 seconds with BLAS limited to one thread on the development Mac. The raw doxorubicin mask and label cache occupies 1.9 MiB. [Earlier preparation](external_warning.md#reproduction) · [Frozen research models](../models/)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --frozen scripts/61_vicar_subset.py
uv run --offline --frozen scripts/62_vicar_replay.py
uv run --frozen scripts/67_vicar_shapes.py st
uv run --frozen scripts/67_vicar_shapes.py do
uv run --offline --frozen scripts/68_timing_updates.py
for condition in st do; do
  uv run --offline --frozen scripts/69_timing_replay.py "$condition"
  uv run --offline --frozen scripts/70_rank_updates.py "$condition"
  uv run --frozen scripts/71_vicar_reporter.py "$condition"
  uv run --offline --frozen scripts/72_reporter_timing.py "$condition"
done
uv run --offline --frozen scripts/74_timing_figure.py
uv run --offline --frozen scripts/75_reporter_multiplicity.py
uv run --offline --frozen pytest -q
```

The scoring command accepts a CSV or Parquet with one row per observed cell and time, identified by `plate`, `well`, `field`, `track` and `minute`. Use the 0–360 minute grid in 30-minute steps. Each model requires baseline and current measurements. Outcomes are optional and ignored. Include all visible peers to reproduce field percentiles.

| Frozen model | Measurements | Forecast issued |
|---|---|---|
| Two-hour nuclear reference | `area` (nuclear area in equivalent 0.325 µm pixels, computed as area in µm² divided by 0.325²), `hoechst_nuc_mean` (native nuclear Hoechst intensity) | 120 min |
| Whole-cell shape logistic or pairwise model | `cell_area_um2`, `eccentricity`, `solidity`, `circularity` | Every 30 min through six hours |
| Shape plus caspase | All four shape columns plus `caspase_mean`, `caspase_p90` in the same assay and intensity units as training | 120 and 360 min |

The example applies the reference refitted on all eligible staurosporine lines to unlabelled measurement columns. Running the all-line fit on the source population is a scoring demonstration. The performance estimates above used separate models that excluded the whole test line.

```sh
uv run --offline --frozen scripts/73_score_timing.py \
  results/observed/vicar/from_0h/tracks_overlap60.parquet \
  --model models/vicar_nuclear_timing_2h_v1.json \
  --out results/observed/vicar/two_hour_nuclear_scores.parquet
```

Each output row contains a model score, its percentile in the visible field, the track’s running mean percentile and count of issued updates, plus the model schema and SHA-256. The nuclear, shape and caspase logistic scores target the conditional 12-hour endpoint. The pairwise model emits an unbounded ranking score. A new output path preserves earlier predictions.
