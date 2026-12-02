# Does a moving neighbor improve a cell's fate forecast?

Keep the individual cell’s two-hour history as the reference for terminal Annexin V positivity. Neighbor motion helped predict short-term position in an earlier experiment. Here we tested whether it improved a different prediction on the same HeLa plate. The best observed within-field ranking used the focal cell’s own measurements. [Position experiment](generator_motion.md) · [Protocol fixed before fitting](neighbor_fate_protocol.md)

## Held-out wells

We fitted all four models on the same 2,559 endpoint-labelled development cells across four doses. At two hours we issued forecasts for 8,300 eligible cells in 15 wells at five other treated doses. Only 3,069 had a registered terminal stain, of which 1,127 were positive. These cells came from 45 fields with both endpoint classes. Each model saw measured frames only through two hours. [Coverage by field](../results/tables/neighbor_fate_coverage.csv)

| Two-hour model | Within-field AUROC ↑ | Brier error ↓ |
|---|---:|---:|
| Cell history and dose | **0.6070** | 0.16616 |
| Add the cell’s own movement | 0.6064 | **0.16610** |
| Also add nearby cells’ measurements | 0.5974 | 0.16730 |
| Also add their relative motion | 0.5902 | 0.16742 |

We averaged fields within well, then gave each well equal weight. The full model changed AUROC by −0.0168 against cell history (paired 95% well-bootstrap interval −0.0323 to −0.0022) and increased Brier error by 0.00127 (0.00078 to 0.00178). Exact paired sign-flip tests adjusted across four primary contrasts gave q = 0.501 and 0.070 respectively. Adding neighbor motion to a model that already knew local measurements changed AUROC by −0.0072 (−0.0194 to +0.0031). The comparisons did not meet the prespecified criterion for adopting the extra features. [Paired comparisons](../results/tables/neighbor_fate_effects.csv) · [Model scores](../results/tables/neighbor_fate_summary.csv)

Of 8,300 recipients, 3,290 had a neighbor within 64 native pixels and 2,392 had at least one measurable relative step. Only 787 of those 2,392 had a measured endpoint. Within that subset, history and the full model gave AUROCs of 0.613 and 0.578 across 40 mixed-class fields. Keeping each cell’s own features fixed and shuffling the neighbor contribution 199 times within field and predecessor-availability group gave a mean full-model AUROC of 0.593 (central 95% of shuffles 0.572–0.614). The observed 0.590 lies within this range. These estimates apply to the cells with registered stains on this plate. [Shuffle distribution](../results/tables/neighbor_fate_shuffles.csv) · [Field-level results](../results/tables/neighbor_fate_fields.csv)

The follow-up traced the 5,231 missing labels and bounded the opening-versus-history comparison over all 8,300 recipients. [Endpoint coverage and sensitivity](endpoint_coverage.md)

## Next experiment on an independent plate

Use one independently acquired HeLa staurosporine plate with matched live fluorescence, vehicle controls and a registered terminal Annexin V stain following the six-hour movie. The validation question is whether a two-hour forecast beats the opening-image forecast for the same cells on a new acquisition. The authors’ public catalog explicitly pairs the October 17 development acquisition with terminal Annexin V. It lists October 4 and September 20 as time-lapse acquisitions. We have yet to identify a second compatible public plate with matched endpoint labels. [Way lab acquisition catalog](https://github.com/WayScience/live_cell_timelapse_apoptosis/blob/main/data/README.md) · [Source plate, DOI 10.6019/S-BIAD2515](https://doi.org/10.6019/S-BIAD2515) · [Processing release, DOI 10.5281/zenodo.17419422](https://doi.org/10.5281/zenodo.17419422)

1. Prepare an observation table with one row per observed cell per time. Include all opening tracks, including cells subsequently lost. Use stable IDs for `plate`, `well`, `field`, `track`, plus `dose_nM` and `minute` (0, 30, 60, 90, 120 from exposure). Supply `area`, `eccentricity`, `solidity`, and the eight columns formed by combining `hoechst`, `cl488a`, `cl488b`, `cl561` with `_nuc_mean` and `_ring_mean`. Match native nuclear area in pixels, channel identity, raw fluorescence scale and the eight-pixel perinuclear ring. Leave missing observations or measurements missing. [Measurement implementation](../src/static2fate/fields.py)
2. Run `issue` with the endpoint table held back. The two frozen models use identical recipients and record the coefficient-file SHA-256 with each score. Eligibility requires area and nuclear Hoechst at opening and two hours, with no observed simultaneous area drop below half and intensity rise above twice baseline. Each opening track has either two probabilities or an explicit reason for withholding them. [Frozen reference models](../models/hela_annexin_2h_v1.json)
3. After saving the forecasts, match terminal labels to the same four ID columns. Use `annexin_positive` = 1 or 0 for measured endpoints and leave unavailable calls missing. For the source endpoint definition, each complete, registered track has a terminal cytoplasmic 90th-percentile Annexin V value. A positive call exceeds the 90th percentile of this measurement among complete vehicle-control tracks on the plate. Fix the registration and label rules before inspecting predictions. [Endpoint implementation](../scripts/04_fate_labels.py)
4. Run `evaluate`. Compare the two scores within fields on paired recipients, with separate summaries by plate and for treated and vehicle wells. Inspect endpoint coverage alongside AUROC and Brier error. Single-class fields contribute to Brier. The paired intervals resample wells within dose (2,000 draws, seed 42) and require at least two contributing wells per represented dose. They describe within-plate uncertainty.

Both commands accept CSV or Parquet and require a fresh output path. They run on CPU from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --offline --frozen scripts/100_annexin_validation.py issue observations.parquet --out issued.parquet
uv run --offline --frozen scripts/100_annexin_validation.py evaluate issued.parquet endpoints.parquet --out audit.csv
```

**Reference replay.** Using those two commands on the original 15 held-out wells gave 11,803 opening tracks, 8,300 issued forecasts, 3,150 tracks missing two-hour markers and 353 with a prior observed crossing. All 8,300 history probabilities matched the fitted model to an absolute tolerance of 10⁻¹². Among the 3,069 measured recipients, AUROC was 0.586 at opening and 0.607 at two hours, a change of +0.021 (95% interval −0.016 to +0.054). Brier error changed from 0.16696 to 0.16616. This same-plate replay checks the scoring pipeline. Independent-plate performance remains unknown. [Replay results](../results/tables/annexin_reference_replay.csv)

To reproduce the neighbor experiment with the project’s processed tracks, cohort, platemap and original endpoint table, use the same thread limits and run the following commands.

```sh
uv run --offline --frozen scripts/98_neighbor_fate.py
uv run --offline --frozen scripts/99_neighbor_fate_audit.py
```
