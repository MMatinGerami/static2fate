# Can fluorescence normalization improve a two-hour forecast?

Keep the native opening-image score as the reference for death timing on a new treatment. Ranking nuclei by Hoechst brightness within each microscope image made the two-hour model insensitive to a simulated change in brightness. It also improved its ranking estimates on two treatments. Neither treatment established a ranking advantage over the opening image, and the opening score had lower probability error on both. The new forecasts are available as a research option in the raw TIFF scorer. [Experiment protocol and order of decisions](field_normalization_protocol.md)

![Paired differences between two-hour forecasts and opening-image scores, with 95% intervals](../results/figures/field_forecast_updates.png)

Each point compares scores issued to the same nuclei. The dashed line marks equal performance. Intervals resample fields within cell line for the death-timing endpoint, and wells within dose for the HeLa assay.

## Death timing on two treatments

The target was death by hour 12 among cells with a documented death at hour four or later. Each tracked nucleus received a forecast from its opening image and an update if its track reached two hours. Doxorubicin had 1,371 updates from 1,589 opening nuclei. Black phosphorus had 842 from 1,008. All 21 field identities per treatment were verified. Documented outcomes and the required lead time left 419 and 376 eligible updated cells. Mortality risk among all opening nuclei remains unknown. [Raw-movie experiment](online_nuclear.md) · [Vicar study, PMID 32005874](https://pubmed.ncbi.nlm.nih.gov/32005874/)

Both normalized models learned from the same 535 staurosporine cases as the two native models. For each frame, the detector ranked all nuclei by mean Hoechst before selecting baseline identities, tracked cells or annotated outcomes. The models used nuclear area and the midpoint percentile of brightness. The two-hour models also used changes since opening and since the preceding scheduled observation. All fitted coefficients were frozen before this transfer comparison. [Frozen two-hour head](../models/vicar_field_nuclear_2h_v1.json) · [Frozen opening head](../models/vicar_field_nuclear_opening_v1.json)

| Forecast | Doxorubicin AUROC ↑ | Doxorubicin Brier ↓ | Black phosphorus AUROC ↑ | Black phosphorus Brier ↓ |
|---|---:|---:|---:|---:|
| Native opening | 0.626 | 0.205 | 0.526 | 0.212 |
| Native two-hour update | 0.592 | 0.295 | 0.455 | 0.476 |
| Field-normalized opening | 0.458 | 0.199 | 0.512 | 0.385 |
| Field-normalized two-hour update | 0.634 | 0.230 | 0.608 | 0.405 |
| Two-hour update preserving the native opening mean | 0.634 | 0.212 | 0.608 | 0.215 |
| Constant native opening mean within field | 0.500 | 0.219 | 0.500 | 0.212 |

AUROC measures how often the score ranks an earlier death above a later one in the same field. Brier error is the mean squared difference between a probability and the observed binary outcome. We weighted fields equally within each cell line and the three lines equally overall. For AUROC, 13 doxorubicin fields (353 cells) and 12 black-phosphorus fields (242 cells) contained both classes. Brier included all 20 fields with eligible cases per treatment. [Results by field and cell line](../results/tables/field_normalization_summary.csv) · [Paired follow-up scores](../results/tables/field_update_summary.csv)

Against the native opening, the normalized update changed AUROC by +0.008 on doxorubicin (95% field-bootstrap interval −0.214 to +0.208) and +0.082 on black phosphorus (−0.260 to +0.428). Against the native two-hour model, it reduced doxorubicin Brier error by 0.065 (95% interval 0.039 to 0.090, multiplicity-adjusted p = 0.010). Against the native opening, it increased black-phosphorus Brier error by 0.194 (0.100 to 0.272, adjusted p = 0.046). The eight primary tests used field sign flips and Benjamini–Yekutieli correction. All four adjusted ranking p-values were 1.00. [Primary tests](../results/tables/field_normalization_tests.csv) · [Paired intervals](../results/tables/field_normalization_effects.csv)

Averaging field and cell-line frequencies, 77.5% of eligible black-phosphorus cases died by hour 12. The normalized model predicted 38.9% on average, close to the 38.3% training frequency. The native opening predicted 95.9%. On doxorubicin the observed proportion was 26.0% and the normalized update averaged 43.3%. On staurosporine itself, holding out each cell line in turn gave AUROC 0.601 for the native update and 0.493 for the normalized update across 532 cases with sufficient lead. Ranking fluorescence within a field removes absolute brightness information, including any treatment-wide or population-wide signal it carried. [Condition and cell-line breakdown](../results/tables/field_normalization_summary.csv)

## Does feedback fix probability error?

**Without target outcomes.** After seeing the two-treatment comparison, we specified one follow-up. For every field, shift the normalized update logits so the mean probability among all reached nuclei equals their average native opening forecast. This computation includes unlabelled nuclei. Unreachable nuclei retain the opening score. The rule preserved each field mean and kept the same within-field ranking in these data. On black phosphorus it reduced error from 0.405 to 0.215, close to the opening score’s 0.212. The paired Brier differences against opening were +0.007 (−0.019 to +0.033) on doxorubicin and +0.004 (−0.003 to +0.010) on black phosphorus. An average over the labelled subset can differ from the mean preserved over all recipients. These comparisons are exploratory because target-treatment results motivated the rule. [Paired estimates and intervals](../results/tables/field_update_effects.csv)

**With resolved local outcomes.** We also calibrated a single intercept using labelled cases from fields 1 and 2 of each treatment and cell line. On the disjoint fields 3–7, the calibrated normalized update had Brier error 0.271 against 0.255 for predicting just the local event frequency on doxorubicin (340 cases), and 0.311 against 0.156 on black phosphorus (247 cases). Across the 21 possible pairs of calibration fields, the update beat that constant in 11 pairs on doxorubicin and four on black phosphorus. Update-minus-constant Brier differences ranged from −0.018 to +0.016 and −0.017 to +0.156 respectively. The pairs overlap. The original split’s intervals condition on its calibration fields. [Field-pair sensitivity](../results/tables/field_normalization_calibration_splits.csv) · [Fitted offsets and calibration counts](../results/tables/field_normalization_offsets.csv)

## Independent HeLa assay

We scored the original 15 held-out treated wells in S-BIAD2515. Of 8,300 eligible cells, 3,069 had terminal Annexin V measurements and 1,127 were positive. We ranked within 45 mixed-class fields, averaged fields within well, then gave wells equal weight. The native opening reached AUROC 0.542 (95% interval 0.494–0.586). The native two-hour update reached 0.496 and the field-normalized update reached 0.482 (0.449–0.520). The paired normalized-update difference against opening was −0.061 (−0.094 to −0.024). The field-mean correction gave the same ranking. For context, the existing HeLa model trained on 2,559 development cells with this endpoint reached 0.607 (0.572–0.647). It also had access to additional markers and dose. This plate tests ranking for terminal stain positivity. Independent replication of the hour-12 death-timing endpoint still requires another dataset. [HeLa experiment and eligibility](warning_transfer.md) · [All estimates and paired well intervals](../results/tables/field_update_annexin.csv)

## Brightness perturbation

We replayed field 1 of all three cell lines on all three Vicar treatments. At the five observation times, we applied gains of 2, 1.5, 0.5, 3 and 1.25, with offsets of 20, 40, 120, 0 and 60, in floating point without clipping. With fixed detection regions the field percentiles and both normalized scores were identical. Repeating segmentation and tracking on the altered pixels changed one labelled pixel across 45 frames. All 449 opening regions matched exactly and all 365 paired two-hour normalized scores were identical. The largest absolute change in a native two-hour probability was 0.99997. This checks global gain and offset under the tested conditions. Sensor saturation, spatially uneven illumination and segmentation failures require separate evidence. [Nine-field replay](../results/tables/field_gain_replay.csv)

## Reproduction and raw TIFF use

Use the cached staurosporine source records, the 42 verified treatment fields and the HeLa track tables from the earlier experiments. The runs below need only CPU. On the development Mac, the slowest individual experiment took 7.1 seconds and the largest process used 485 MiB resident memory. [Input preparation](online_nuclear.md#reproduce-the-study) · [HeLa benchmark](warning_transfer.md)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
for action in fit do bp; do
  uv run --offline --frozen scripts/83_field_normalization.py "$action"
done
uv run --offline --frozen scripts/84_field_normalization_audit.py
uv run --offline --frozen scripts/85_field_update_controls.py
uv run --offline --frozen scripts/86_field_gain_replay.py
uv run --offline --frozen scripts/87_field_forecast_figure.py
uv run --offline --frozen pytest -q
```

For a single-field, single-plane grayscale Hoechst time series at the Vicar calibration of 1.59 pixels/µm, request the additional predictions with the command below. The transfer evaluation used 30-minute observations. The output includes both normalized scores, their model hashes, the shared opening mean among reached nuclei, the mean-preserving update and its fallback.

```sh
uv run --offline --frozen scripts/77_online_nuclear.py movie field.tif \
  --interval 30 --cadence 30 --field-normalized --out field_scores.parquet
```
