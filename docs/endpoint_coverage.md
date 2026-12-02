# How missing terminal stains affect the two-hour forecast

Of 8,300 cells that received an opening and a two-hour forecast, 3,069 had an original terminal Annexin V call. On those cells the two-hour history gave better estimated ranking and slightly lower probability error. Across all 8,300, the observed data allow either model to have lower probability error. This remains true even if the missing cells have the same positivity rate as the measured cells in their field, to the nearest whole cell. [Analysis decisions and their timing](endpoint_coverage_protocol.md) · [Frozen models and source cohort](neighbor_fate.md)

![Endpoint counts and ranges of possible differences in probability error between two-hour and opening forecasts](../results/figures/endpoint_coverage.png)

The three ranges on the right are attainable limits for this cohort, given the data and the assumptions in each row. Negative values favor the two-hour forecast. Sampling intervals for performance on the measured cells appear separately below.

## Where the 5,231 missing calls went

| Status at the endpoint | Forecasts | Share of uncertainty in the all-cell Brier difference |
|---|---:|---:|
| Original label available | 3,069 | 0% |
| Registered field, track absent at the last live frame | 2,176 | 43.2% |
| No registered terminal image for the field | 1,976 | 37.3% |
| Finite stain reading at the last live mask, without confirmed terminal identity | 848 | 16.8% |
| Track present at the last live frame, no finite mask reading | 231 | 2.7% |

The 1,976 cells came from 14 fields. Another 45 fields supplied all the original endpoint labels. The last column accounts for both the size of each group and the amount by which the two models disagree about its cells. Together, field registration and loss of track identity account for 80.5% of the width. [Counts and contributions by microscope field](../results/tables/endpoint_coverage.csv)

We reconstructed all 3,069 original calls from the registered image measurements using the existing vehicle-control threshold. We then checked the nuclear positions in the last live and fixed images. A geometric match required the nuclei to be each other's closest neighbor within eight native pixels, with at least eight pixels of separation from the next candidate in both images. Of 1,563 original cases meeting this geometric criterion, 1,528 (97.8%) agreed with the original tracker’s identity. This is agreement between methods on a selected subset.

Among the 848 additional mask readings, 25 met the position criterion. In every case the terminal nucleus already belonged to a track observed before fixation. Zero additional readings met the full identity rule. The original endpoint set therefore stays at 3,069. As a sensitivity check, 130 of the 848 extra mask readings (15.3%) were above the stain threshold, compared with 1,127 of 3,069 original calls (36.7%). A cell that moved or detached can leave a low reading at its former position. [Original endpoint definition](../scripts/04_fate_labels.py) · [Identity and measurement audit](../scripts/101_endpoint_coverage.py)

## What changes in the forecast comparison?

| Cells used for scoring | Opening AUROC | Two-hour AUROC | Two-hour minus opening AUROC, 95% interval | Two-hour minus opening Brier error, 95% interval |
|---|---:|---:|---:|---:|
| 3,069 original labels | 0.586 | 0.607 | +0.021 (−0.016 to +0.054) | −0.00081 (−0.00218 to +0.00062) |
| 3,917 including mask-only readings | 0.569 | 0.601 | +0.033 (+0.014 to +0.051) | +0.00295 (+0.00169 to +0.00415) |

Including the mask readings preserved the estimated ranking advantage and reversed the probability-error comparison. The cell population and the reliability of the readout both change in that comparison. These descriptive intervals resample paired wells within dose (2,000 draws, seed 42). Fields are averaged equally within well and the 15 wells equally overall. [Measured-case comparisons](../results/tables/endpoint_measured.csv)

## What can all 8,300 forecasts establish?

For each cell with a missing outcome, compute the change in Brier error for both possible stain calls. Taking the smaller value for every unknown gives the best possible result for the two-hour update. Taking the larger gives the worst. Both limits use the same label for the two forecasts on each cell and include every issued recipient in the field and well weights. This calculation assumes a binary stain outcome can meaningfully be assigned even to cells that disappeared.

| Population and assumption | Possible two-hour minus opening Brier error |
|---|---:|
| All 8,300, original endpoints only | −0.02204 to +0.02053 |
| 6,324 in fields with a registered terminal image, original endpoints only | −0.01857 to +0.01649 |
| All 8,300, accepting all 848 extra mask readings as labels | −0.01717 to +0.01827 |
| All 8,300, original labels and fixed local positive counts for missing cells | −0.01443 to +0.01392 |

The final row assigns the missing cells their field's observed positivity rate, rounded to the nearest count. For the 1,976 cells in fields without labels, it uses their well’s observed rate. This assumption adds exactly 1,860 positives among the 5,231 missing cells. Even at those fixed counts, changing *which* cells are positive can favor either model. Random assignment within field at those counts gives an expected difference of +0.00134 under that additional assumption. [Unrestricted bounds](../results/tables/endpoint_bounds.csv) · [Fixed-count analysis](../results/tables/endpoint_prevalence.csv) · [Field counts](../results/tables/endpoint_prevalence_fields.csv)

## Independent validation and reuse

The next acquisition should preserve cell identity through fixation and provide a registered terminal image for every live field. In the analyzed plate, those two gaps contribute most to the ambiguity. Freeze predictions at two hours, record which eligible cells receive a stain call, and report both measured-case performance and the all-recipient error bounds.

A BioStudies metadata search for `ChromaLIVE` returned the original S-BIAD2515 accession. The Way lab catalog explicitly pairs the October 17 development plate with terminal Annexin V. The ChromaLive section of the Static2Dynamic supplement attributes its movies to the same Lippincott study. I found no verified independent plate with the matching channels and registered endpoint in these sources. [BioImage Archive, DOI 10.6019/S-BIAD2515](https://doi.org/10.6019/S-BIAD2515) · [Acquisition catalog](https://github.com/WayScience/live_cell_timelapse_apoptosis/blob/main/data/README.md) · [Lippincott et al., DOI 10.1101/2025.10.23.684203](https://doi.org/10.1101/2025.10.23.684203) · [Static2Dynamic supplement](https://biocompibens.github.io/static2dynamic/) · [Boyer et al., DOI 10.64898/2026.05.18.725860](https://doi.org/10.64898/2026.05.18.725860)

Run the new bounds command on the forecasts and endpoint file produced for any compatible plate. Leave unknown outcomes empty or omit their rows. Output is one row per plate and treated or vehicle group. Positive Brier differences favor the opening forecast. [Input schema and commands to issue forecasts](neighbor_fate.md#next-experiment-on-an-independent-plate)

```sh
uv run --offline --frozen scripts/100_annexin_validation.py bounds issued.parquet endpoints.parquet --out bounds.csv
```

The source-plate audit uses the original processed track tables and field registration metadata, per-cell terminal intensities, original labels, and the saved two-hour held-well cohort from script 98. The figure uses only the aggregate CSVs. Both steps run on CPU.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --offline --frozen scripts/101_endpoint_coverage.py
uv run --offline --frozen scripts/102_endpoint_coverage_figure.py
```
