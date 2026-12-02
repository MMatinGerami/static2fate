# Can an independently tracked nucleus improve its own death-timing forecast?

**On doxorubicin, the two-hour update reached 86% of opening nuclei and ranked early versus late deaths slightly worse than the opening image.** On the same recipients, average within-field AUROC moved from 0.626 to 0.592. The paired change was −0.033 (95% interval −0.151 to +0.089). An acquisition policy using ten times the sampling frequency also lost more baseline tracks. Only 419 of the 1,371 updated nuclei had a verified death time that met the two-hour advance-warning requirement. [Protocol and decision timeline](online_nuclear_protocol.md) · [Doxorubicin effects](../results/tables/online_do_effects.csv)

![Coverage from the opening cohort and the change in AUROC for the paired two-hour update](../results/figures/online_nuclear.png)

The coverage bars include every opening detection in all 21 fields per treatment, including detections without a source identity. The forest plot compares the opening and two-hour scores on the same cells with a verified subsequent death at least two hours after the decision. It uses 30-minute tracking and paired 95% field-bootstrap intervals. The black-phosphorus points describe the 19 fields that passed the initial image-to-mask identity check.

A follow-up tested field-relative Hoechst intensity and calibration against the opening forecast on both treatments and in a second laboratory. [Field normalization and probability error](field_normalization.md)

## The test

The model predicts whether a **documented subsequent death** occurs by hour 12 from the first recorded image. In the main evaluation, the earliest qualifying death is at hour four. Codes 1 and 2 provide verified death times. Unmatched detections, ambiguous or surviving cells under code 3, and missing death times have no usable timing label. Rates among verified deaths cannot establish a mortality probability for all detected cells. [Source study, PMID 32005874](https://pubmed.ncbi.nlm.nih.gov/32005874/) · [Masks and timing labels, DOI 10.5281/zenodo.2601562](https://doi.org/10.5281/zenodo.2601562)

The frozen two-hour model consumed the same two nuclear measurements as in the staurosporine study. The opening-image comparator used baseline nuclear area and native mean Hoechst. Both were fitted on the same 535 staurosporine cases available for the two-hour forecast. A third candidate kept only the changes from baseline and the preceding half-hour. Its four log-scale features reduce sensitivity to absolute size and intensity. Each set of coefficients was fixed before linking forecasts to outcomes in either transfer condition. Previous work had already inspected doxorubicin outcomes with other inputs. Black phosphorus was newly examined in this experiment. Both conditions come from the Vicar laboratory and share cell lines with training. [Earlier benchmark](dynamic_timing.md) · [Fluorescence archive, DOI 10.5281/zenodo.4531900](https://doi.org/10.5281/zenodo.4531900)

In each microscope field, the classical segmenter detected nuclei from the Hoechst image alone. A constant-velocity tracker linked centroids using only images through the decision. Every opening detection received an initial score. It received a two-hour update only when its track reached a current nucleus. Otherwise the fallback policy retained its opening score. Tracker identities and predictions were written before reading reference masks and death annotations. Later switches were charged to the opening identity. A truncated replay at one hour and again at 90 minutes reproduced all preceding assignments and measurements in all 42 fields at both cadences (168 prefix checks).

## Coverage and timing

| Condition and tracking interval | Opening nuclei | Two-hour updates | Updated with an eligible documented death | Within-field AUROC, opening → update |
|---|---:|---:|---:|---:|
| Doxorubicin, 30 min | 1,589 | 1,371 (86.3%) | 419 | 0.626 → 0.592 |
| Doxorubicin, 3 min | 1,589 | 837 (52.7%) | 306 | See matched-cadence comparison below |
| Black phosphorus, 30 min | 1,008 | 842 (83.5%) | 375 | 0.526 → 0.455 in the initially verified subset |
| Black phosphorus, 3 min | 1,008 | 606 (60.1%) | 308 | See matched-cadence comparison below |

A unique reference match covered 671 of 1,589 doxorubicin opening detections. Of those, 452 had a verified death meeting the minimum lead. Among the 419 updated and eligible cells, 353 occurred in 13 fields with deaths on both sides of hour 12 and therefore informed AUROC. The initially verified black-phosphorus fields supplied 506 opening matches, 403 eligible deaths, and 242 updated cases in 12 mixed fields. The 1,008 opening nuclei and both update counts for this condition include the two fields without initially verified identity. [Doxorubicin denominators](../results/tables/online_do_coverage.csv) · [Black-phosphorus denominators](../results/tables/online_bp_coverage.csv)

| Test line | Doxorubicin, opening → update | Black phosphorus, opening → update, 19-field subset |
|---|---:|---:|
| DU-145 | 0.640 → 0.552 | 0.470 → 0.440 |
| LNCaP | 0.679 → 0.610 | 0.607 → 0.460 |
| PNT1A | 0.558 → 0.616 | 0.500 → 0.464 |
| Equal-line mean | 0.626 → 0.592 | 0.526 → 0.455 |

The black-phosphorus subset's paired difference was −0.071 (−0.338 to +0.202). Calibration also shifted. In PNT1A, 169 of 173 eligible updated cells died by hour 12 (97.7%). Their average two-hour score was 9.2%. Retaining the opening score when tracking failed changed doxorubicin AUROC by −0.031 (−0.154 to +0.102) across all eligible baseline cases in mixed fields. The changes-only model moved doxorubicin AUROC by −0.004 (−0.011 to +0.002) versus the frozen two-hour model. The observed performance gives little reason to adopt this candidate. [Doxorubicin field metrics](../results/tables/online_do_fields.csv) · [Black-phosphorus field metrics](../results/tables/online_bp_fields.csv) · [Black-phosphorus effects](../results/tables/online_bp_effects.csv)

## Tracking, movement and the acquisition decision

Both cadences supplied the classifier with the same half-hour measurement grid. The denser policy used the intermediate images only to link nuclei. At 30-minute spacing the tracker allowed a 36.2-pixel search radius and two missing observations. At three minutes the radius was 11.4 pixels and two missed observations represented six minutes. Both policies used the same predicted-motion objective. A linear assignment solver handled crowded groups under the original squared-distance and lost-track penalties. Radius, elapsed gap allowance and acquisition count all differ between these policies.

At 30-minute cadence under doxorubicin, 628 updated cells had an identifiable opening nucleus. Reference masks confirmed the same identity at hour two for 575, identified 5 switches, and left 48 unresolved. Another 743 updated nuclei lacked an identifiable reference at baseline. Among the 328 comparable cells in mixed fields scored both ways, assigning identity using reference masks changed AUROC by about 0.010 in favor of the supplied identities. Identity verification is limited to the archive's selected tracks. [Coverage and switches](../results/tables/online_do_coverage.csv) · [Paired reference-assisted comparison](../results/tables/online_do_effects.csv)

The strongest apparent gain from frequent acquisition illustrates selection. Among black-phosphorus recipients of the three-minute policy the update gained 0.193 AUROC (0.059 to 0.354) over their opening scores. On the **same 161 cells in mixed fields** that both policies retained, each gained 0.189 and their ranking difference was zero. In doxorubicin, their updated scores differed by −0.010 (−0.030 to 0.000) on 253 common recipients. The extra images and tighter tracking policy selected a different population. These replays also cannot estimate how changing the actual exposure frequency would affect living cells. [Paired cadence comparisons](../results/tables/online_bp_effects.csv) · [Doxorubicin controls](../results/tables/online_do_effects.csv)

## Checking the archive's field identities

The metadata names three treatments. The fluorescence ZIPs label the third condition’s blue movies `Fluo`, while the tracking archive labels its masks `bp`. Before using the annotations, we compared the nuclear foreground of each movie with all seven same-line candidate cell masks at zero and two hours. All 21 named doxorubicin controls passed. Nineteen black-phosphorus fields passed. The correct number ranked first for DU-145 fields 5 and 7, but their margins over the best other field were only 0.015 and 0.032. The predeclared minimum was 0.05, with a second minimum of 0.10 for the matched correlation. Their timing annotations were withheld from the original ranking analysis. [Doxorubicin registration](../results/tables/online_do_registration.csv) · [Black-phosphorus registration](../results/tables/online_bp_registration.csv)

The original full-condition black-phosphorus primary test is unestimable under that gate. For doxorubicin, the two-sided paired sign-flip p-value was 0.636 for updating and 0.246 for the secondary changes-only comparison. Benjamini–Yekutieli correction across the two planned treatments within each family gave 1.000 and 0.737, respectively, counting the unestimable condition as one for adjustment. Intervals use 2,000 paired field bootstraps within line and fixed scores. Sign-flip tests use 19,999 draws (seed 42). Fields within the same acquisition do not measure variation between laboratories or independent experimental batches. [Planned tests](../results/tables/online_nuclear_tests.csv)

Raw phase images independently resolved the two fields. We compared each DU-145 blue image against all seven original quantitative-phase fields at both times, using high-pass filtered pixel-rank correlation. All seven explicitly named doxorubicin fields passed. For black-phosphorus fields 5 and 7 the identically numbered match ranked first in both directions at both times, with mean correlations of 0.422 and 0.477 and margins of 0.321 and 0.401. In the **separate 21-field sensitivity analysis**, the two recovered fields added five baseline matches and just one additional eligible updated cell. Neither supplied an additional mixed field. The opening and updated AUROCs were again 0.526 and 0.455 (paired difference −0.071, −0.338 to +0.202). This independently resolves the source identity while keeping the original test separate from the post hoc recovery. [Raw phase pairing](../results/tables/online_phase_registration.csv) · [Expanded coverage](../results/tables/online_bp_phase_coverage.csv) · [Expanded effects](../results/tables/online_bp_phase_effects.csv)

## Why the scores shifted

A post hoc input audit compared the measured features of every two-hour recipient with the 535 staurosporine training cases. The training 1st and 99th percentiles of mean nuclear Hoechst at two hours were 195 and 346 native intensity units. Every one of the 842 black-phosphorus updates had a two-hour intensity outside that interval. Median intensity by line ranged from 713 to 1,145. On doxorubicin, 605 of 1,371 updates (44.1%) fell outside the same interval, ranging from 8% in DU-145 to 68% in PNT1A. These comparisons describe a shift in the inputs. The design cannot distinguish acquisition settings, staining, cell state and selection as causes. [Feature distributions and frozen coefficients’ contributions](../results/tables/online_nuclear_input_shift.csv)

The largest downward contribution to the average two-hour log odds in black-phosphorus PNT1A came from the change in Hoechst since the preceding half-hour. Its median log change was −0.064, versus +0.024 in the staurosporine training cases. On the 395 updated PNT1A nuclei, this one feature contributed −2.99 to the average log odds. Removing absolute marker values leaves this changing feature in the model, which helps explain why the changes-only comparator also needs independent validation. We verified the feature calculation by reconstructing all issued two-hour model scores. [Input audit](../results/tables/online_nuclear_input_shift.csv)

**Project decision.** Keep the opening-image forecast as the required comparator for a new treatment. The frozen two-hour update can be reproduced from raw pixels and evaluated on the same cells. The measured cross-treatment performance does not support using its output as a calibrated alert or spending an imaging budget on the tested three-minute tracking policy for this endpoint.

## Score a raw movie

Use native grayscale Hoechst images from a single field and focal plane, sampled at 3 or 30 minutes per TIFF page. The model assumes the Vicar pixel scale of 1.59 pixels/µm and native fluorescence counts. The command needs images from the opening through two hours and reads only the selected acquisition pages in that interval. Channel-interleaved and multi-plane series must first be separated into the intended time series. The default tracking interval is 30 minutes. Use a new CSV or Parquet path to preserve earlier forecasts.

```sh
uv run --offline --frozen scripts/77_online_nuclear.py movie field.tif \
  --interval 3 --cadence 30 --plate experiment --well A01 --field 1 \
  --out results/observed/my_field_scores.csv
```

Each row represents one opening nucleus. `track` is its opening segmentation label. `opening` is the first-image score, `updated` is the two-hour score, and `changes` is the secondary within-cell model score. A missing update leaves `fallback` equal to the opening score. The output records the SHA-256 of each fitted model. For each update it also returns the measured two-hour Hoechst intensity, the first and 99th training percentiles, and a flag when the value falls outside them. Cells without an update have a missing flag. The reference comes solely from the 535 training cases and has its own SHA-256. The percentile flag describes one input and has no effect on the score. The raw TIFF command reproduced all 32 opening scores and 24 updates in one real doxorubicin field, plus all 55 opening scores and 40 updates in a black-phosphorus field. [Scoring implementation](../scripts/77_online_nuclear.py)

## Reproduce the study

In a checkout with the project environment available, the frozen models can score both treatments without access to the staurosporine training set. For the optional comparator refit and input audit, first generate the earlier staurosporine measurements with scripts 61 and 62. The public downloaders use bounded byte ranges and cache small field prefixes. The two-treatment raw prefix cache including the phase checks occupied 658 MiB. On the development Mac, a 21-field scoring run took about 25–26 seconds, used at most 318 MiB maximum resident memory and ran on CPU with one numerical thread. [Earlier source preparation](external_warning.md#reproduction)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --offline --frozen scripts/77_online_nuclear.py fit
for condition in do bp; do
  uv run --frozen scripts/76_vicar_two_hours.py "$condition"
  uv run --offline --frozen scripts/77_online_nuclear.py "$condition"
  uv run --offline --frozen scripts/79_vicar_registration.py "$condition"
  uv run --offline --frozen scripts/78_online_nuclear_audit.py "$condition"
done
uv run --offline --frozen scripts/77_online_nuclear.py verify-prefixes
uv run --offline --frozen scripts/78_online_nuclear_audit.py adjust
uv run --frozen scripts/81_vicar_phase_registration.py
uv run --offline --frozen scripts/78_online_nuclear_audit.py bp-phase
uv run --offline --frozen scripts/80_online_nuclear_figure.py
uv run --offline --frozen scripts/82_nuclear_inputs.py
uv run --offline --frozen pytest -q
```
